"""Planned camera sampling, auxiliary exposure tracking and compact tensor saves."""
from contextlib import contextmanager
import json
import os
from pathlib import Path

def make_sampler_class(tud, orig_random_sampler, sampling_plan, base_stems: set[str], update_stems: set[str], records: dict):
    class TrackedOrPlannedSampler(tud.Sampler):
        def __init__(self, data_source, replacement=False, num_samples=None, generator=None):
            if not hasattr(data_source, "cameras_info"):
                raise RuntimeError("Expected OffloadSceneDataset with .cameras_info attribute")
            infos = data_source.cameras_info
            self.stems = [Path(c.image_name).stem for c in infos]
            if len(set(self.stems)) != len(self.stems):
                raise ValueError("Duplicate camera stems in OffloadSceneDataset.cameras_info")
            stem_to_idx = {stem: i for i, stem in enumerate(self.stems)}
            if sampling_plan is not None:
                flat_stems = [Path(n).stem for batch in sampling_plan["batches"] for n in batch]
                missing = [s for s in flat_stems if s not in stem_to_idx]
                if missing:
                    raise KeyError(f"Planned cameras absent from dataset: {missing[:5]}")
                self.planned_indices = [stem_to_idx[s] for s in flat_stems]
                self._inner = None
            else:
                self.planned_indices = None
                self._inner = orig_random_sampler(
                    data_source, replacement=replacement, num_samples=num_samples, generator=generator
                )

        def __iter__(self):
            source_iter = iter(self.planned_indices) if self.planned_indices is not None else iter(self._inner)
            for idx in source_iter:
                stem = self.stems[idx]
                records["consumed"] += 1
                if stem in update_stems:
                    records["update"] += 1
                elif stem in base_stems:
                    records["base"] += 1
                else:
                    raise ValueError(f"Sampled camera stem outside BASE/UPDATE training pools: {stem}")
                yield idx

        def __len__(self):
            return len(self.planned_indices) if self.planned_indices is not None else len(self._inner)

    return TrackedOrPlannedSampler


@contextmanager
def compact_save_and_lncc_tracker(
    GaussianModelCLMOffload,
    CityGSMVSRuntime,
    CityGSMVSData,
    base_stems: set[str],
    update_stems: set[str],
    aux_records: dict,
    allow_empty_pairs: bool = False,
):
    """1) Save compact [N, C] contiguous CPU tensors instead of the full 65M pinned buffer.
    2) Track LNCC auxiliary neighbor camera reads per batch.
    3) In sparse `update_only` mode (cost-volume & depth-importance pruning disabled), allow
       isolated boundary views with `nearest_name == []` so LNCC cleanly skips them while
       keeping strict split/leakage validation on all other references.
    """
    import torch

    orig_save = GaussianModelCLMOffload.save_tensors
    orig_begin = CityGSMVSRuntime.begin_batch
    orig_load_pairs = CityGSMVSData._load_or_create_pairs

    def compact_save_tensors(self, parent_path):
        os.makedirs(parent_path, exist_ok=True)
        n = int(self._xyz.shape[0])
        tensors = {
            "xyz.pt": self._xyz[:n],
            "opacity.pt": self._opacity[:n],
            "scaling.pt": self._scaling[:n],
            "rotation.pt": self._rotation[:n],
            "parameters.pt": self._parameters[:n],
        }
        for fname, val in tensors.items():
            compact = val.detach().cpu().clone(memory_format=torch.contiguous_format)
            assert compact.untyped_storage().nbytes() == compact.numel() * compact.element_size()
            torch.save(compact, os.path.join(parent_path, fname))

    def tracked_begin_batch(self, batched_cameras, iteration):
        res = orig_begin(self, batched_cameras, iteration)
        for ctx in self.contexts.values():
            if ctx.ncc_camera is not None:
                st = Path(ctx.ncc_camera.image_name).stem
                aux_records["total"] += 1
                if st in update_stems:
                    aux_records["update"] += 1
                elif st in base_stems:
                    aux_records["base"] += 1
        return res

    def sparse_safe_load_pairs(self):
        if not allow_empty_pairs or getattr(self.args, "citygsmvs_depth_importance_pruning", False):
            return orig_load_pairs(self)
        pair_path = self.args.citygsmvs_pair_file or os.path.join(self.args.model_path, "multi_view.json")
        pair_path = os.path.abspath(os.path.expanduser(pair_path))
        if not os.path.isfile(pair_path) or self.args.citygsmvs_rebuild_pairs:
            return orig_load_pairs(self)
        pairs = {}
        with open(pair_path, "r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    item = json.loads(line)
                    pairs[item["ref_name"]] = item["nearest_name"]
        training_names = set(self.info_by_name)
        extra_references = sorted(set(pairs) - training_names)
        missing_references = sorted(training_names - set(pairs))
        invalid_neighbours = {
            reference: [name for name in neighbours if name not in training_names or name == reference]
            for reference, neighbours in pairs.items()
            if reference in training_names
            and (any(name not in training_names or name == reference for name in neighbours)
                 or len(neighbours) != len(set(neighbours)))
        }
        if extra_references or missing_references or invalid_neighbours:
            raise ValueError(
                f"CityGSMVS pair file mismatch: extra={len(extra_references)}, "
                f"missing={len(missing_references)}, invalid={len(invalid_neighbours)}"
            )
        empty_refs = sorted(ref for ref in training_names if not pairs[ref])
        if empty_refs:
            print(
                f"[CityGSMVS] sparse subset pair file has {len(empty_refs)} isolated reference(s) "
                f"without <=30deg/200m neighbours (LNCC skipped on those views): {empty_refs}",
                flush=True,
            )
        return pairs

    GaussianModelCLMOffload.save_tensors = compact_save_tensors
    CityGSMVSRuntime.begin_batch = tracked_begin_batch
    CityGSMVSData._load_or_create_pairs = sparse_safe_load_pairs
    try:
        yield
    finally:
        GaussianModelCLMOffload.save_tensors = orig_save
        CityGSMVSRuntime.begin_batch = orig_begin
        CityGSMVSData._load_or_create_pairs = orig_load_pairs

"""Planned camera sampling, auxiliary exposure tracking and compact tensor saves."""
from contextlib import contextmanager
import os
from pathlib import Path


def make_sampler_class(tud, sampling_plan, base_stems: set[str], update_stems: set[str], records: dict):
    class PlannedSampler(tud.Sampler):
        def __init__(self, data_source, replacement=False, num_samples=None, generator=None):
            if not hasattr(data_source, "cameras_info"):
                raise RuntimeError("Expected OffloadSceneDataset with .cameras_info attribute")
            infos = data_source.cameras_info
            self.stems = [Path(c.image_name).stem for c in infos]
            if len(set(self.stems)) != len(self.stems):
                raise ValueError("Duplicate camera stems in OffloadSceneDataset.cameras_info")
            stem_to_idx = {stem: i for i, stem in enumerate(self.stems)}
            flat_stems = [Path(n).stem for batch in sampling_plan["batches"] for n in batch]
            missing = [s for s in flat_stems if s not in stem_to_idx]
            if missing:
                raise KeyError(f"Planned cameras absent from dataset: {missing[:5]}")
            self.planned_indices = [stem_to_idx[s] for s in flat_stems]

        def __iter__(self):
            for idx in self.planned_indices:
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
            return len(self.planned_indices)

    return PlannedSampler


@contextmanager
def compact_save_and_lncc_tracker(
    GaussianModelCLMOffload,
    CityGSMVSRuntime,
    base_stems: set[str],
    update_stems: set[str],
    aux_records: dict,
):
    """Save compact CPU tensors and count LNCC auxiliary camera reads per batch."""
    import torch

    orig_save = GaussianModelCLMOffload.save_tensors
    orig_begin = CityGSMVSRuntime.begin_batch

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

    GaussianModelCLMOffload.save_tensors = compact_save_tensors
    CityGSMVSRuntime.begin_batch = tracked_begin_batch
    try:
        yield
    finally:
        GaussianModelCLMOffload.save_tensors = orig_save
        CityGSMVSRuntime.begin_batch = orig_begin

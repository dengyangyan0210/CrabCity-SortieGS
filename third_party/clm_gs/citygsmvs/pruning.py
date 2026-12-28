"""Depth-conditioned, auditable importance pruning for flat CLM Gaussians."""

from __future__ import annotations

from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time

import torch
from gsplat import fully_fused_projection, isect_offset_encode, isect_tiles

from strategies.base_engine import TILE_SIZE
from utils.general_utils import atomic_torch_save

from .rendering import depth_importance, top_contributor_depths


PRUNING_ALGORITHM = "flat_gaussian_alpha_T_mvs_depth_importance"
PRUNING_STATE_FILENAME = "depth_importance_pruning_state.json"
SCREEN_RADIUS_AUDIT_THRESHOLD_PIXELS = 20.0
ON_DEMAND_DEPTH_SOURCE = "on_demand"
TRAINING_CACHE_GLOBAL_DEPTH_SOURCE = "training_cache_global"
FIXED_BASELINE_MODE = "fixed"
PAIR_DISTANCE_BASELINE_MODE = "pair_distance"


def _depth_source(args):
    return getattr(
        args, "citygsmvs_prune_depth_source", ON_DEMAND_DEPTH_SOURCE
    )


def _baseline_mode(args):
    return getattr(args, "citygsmvs_prune_baseline_mode", FIXED_BASELINE_MODE)


def resolve_prune_baseline(args, camera, context) -> float:
    """Return the positive metric baseline used by one pruning view."""
    mode = _baseline_mode(args)
    if mode == FIXED_BASELINE_MODE:
        baseline = float(args.citygsmvs_prune_baseline)
    elif mode == PAIR_DISTANCE_BASELINE_MODE:
        source = None if context is None else context.cost_camera
        if source is None:
            raise RuntimeError(
                "Pair-distance depth-importance pruning requires the source "
                "camera selected for on-demand MVS inference."
            )
        reference_center = torch.as_tensor(camera.camera_center).detach()
        source_center = torch.as_tensor(
            source.camera_center,
            device=reference_center.device,
            dtype=reference_center.dtype,
        ).detach()
        baseline = float(
            torch.linalg.vector_norm(reference_center - source_center).item()
        )
    else:
        raise RuntimeError(
            f"Unsupported CityGSMVS pruning baseline mode: {mode!r}."
        )
    if not math.isfinite(baseline) or baseline <= 0.0:
        raise RuntimeError(
            "Depth-importance pruning baseline must be finite and positive, "
            f"got {baseline!r} in mode {mode!r}."
        )
    return baseline


def _pruning_config(args):
    """Return the score/schedule contract that must survive a resume."""
    return {
        "algorithm": PRUNING_ALGORITHM,
        "depth_source": _depth_source(args),
        "iterations": [int(value) for value in args.citygsmvs_prune_iterations],
        "base_fraction": float(args.citygsmvs_prune_percent),
        "decay": float(args.citygsmvs_prune_decay),
        "baseline_mode": _baseline_mode(args),
        "baseline": float(args.citygsmvs_prune_baseline),
        "sigma_pixel_scale": float(args.citygsmvs_prune_sigma_pixel_scale),
        "radius_pixel_scale": float(args.citygsmvs_prune_radius_pixel_scale),
        "max_views": int(args.citygsmvs_prune_max_views),
        "dry_run": bool(args.citygsmvs_prune_dry_run),
    }


def _normalized_checkpoint_pruning_config(config):
    """Migrate pre-depth-source provenance as legacy ``on_demand``.

    Checkpoints emitted by the already-running 30K diagnostic predate the new
    field. They unambiguously used the only then-existing on-demand path. A
    missing field must never be interpreted as ``training_cache_global``.
    """
    if not isinstance(config, dict):
        return config
    normalized = dict(config)
    normalized.setdefault("depth_source", ON_DEMAND_DEPTH_SOURCE)
    normalized.setdefault("baseline_mode", FIXED_BASELINE_MODE)
    return normalized


def _atomic_json_save(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def crossed_milestone(iteration: int, batch_size: int, target: int) -> bool:
    """Use the same half-open batch convention as save/evaluation events."""
    return iteration <= target < iteration + batch_size


def due_prune_event(args, iteration: int):
    """Return ``(schedule_index, nominal_iteration, fraction)`` when due."""
    training_end = int(getattr(args, "iterations", 2**63 - 1))
    matched = [
        (index, int(target))
        for index, target in enumerate(args.citygsmvs_prune_iterations)
        if int(target) <= training_end
        and crossed_milestone(iteration, args.bsz, target)
    ]
    if len(matched) > 1:
        raise RuntimeError(
            "Multiple depth-importance prune targets fall in one training "
            f"batch [{iteration}, {iteration + args.bsz}): "
            f"{[target for _, target in matched]}."
        )
    if not matched:
        return None
    index, target = matched[0]
    return (
        index,
        target,
        float(args.citygsmvs_prune_percent)
        * float(args.citygsmvs_prune_decay) ** index,
    )


def exact_lowest_mask(scores: torch.Tensor, count: int) -> tuple[torch.Tensor, float]:
    """Select exactly ``count`` lowest rows, breaking threshold ties by row id."""
    if scores.ndim != 1:
        raise ValueError(f"Importance scores must be one-dimensional, got {scores.shape}.")
    if not torch.isfinite(scores).all():
        raise ValueError("Importance scores contain NaN or Inf.")
    count = int(count)
    if count < 0 or count > scores.numel():
        raise ValueError(
            f"Requested prune count {count} is outside [0, {scores.numel()}]."
        )
    mask = torch.zeros_like(scores, dtype=torch.bool)
    if count == 0:
        return mask, float("-inf")

    # kthvalue is 1-indexed.  Selecting all rows strictly below the threshold
    # and then the first global ids at the threshold avoids the reference
    # implementation's potentially severe over-pruning when many scores are 0.
    threshold_tensor = torch.kthvalue(scores, count).values
    mask = scores < threshold_tensor
    remaining = count - int(mask.sum().item())
    if remaining:
        ties = torch.nonzero(scores == threshold_tensor, as_tuple=False).flatten()
        mask[ties[:remaining]] = True
    if int(mask.sum().item()) != count:
        raise RuntimeError(
            f"Exact importance selection produced {mask.sum().item()} rows, "
            f"expected {count}."
        )
    return mask, float(threshold_tensor.item())


def _quantiles(values: torch.Tensor, max_samples: int = 1_000_000):
    """Return deterministic, bounded-memory distribution diagnostics."""
    if values.numel() == 0:
        return None
    population_count = int(values.numel())
    stride = max(1, math.ceil(population_count / max_samples))
    sampled = values[::stride]
    if sampled.numel() > max_samples:
        sampled = sampled[:max_samples]
    labels = (
        "q00",
        "q01",
        "q05",
        "q10",
        "q25",
        "q50",
        "q75",
        "q90",
        "q95",
        "q99",
        "q100",
    )
    levels = torch.tensor(
        [0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0],
        dtype=sampled.dtype,
        device=sampled.device,
    )
    result = torch.quantile(sampled, levels).detach().cpu().tolist()
    return {
        "population_count": population_count,
        "sample_count": int(sampled.numel()),
        "sampling": "all" if stride == 1 else "uniform_global_row_stride",
        "stride": stride,
        "values": {label: float(value) for label, value in zip(labels, result)},
    }


def training_cache_global_audit(
    requested_names, cached_iterations, at_iteration: int
):
    """Summarize coverage and staleness of the process-local depth cache."""
    requested_names = [str(name) for name in requested_names]
    at_iteration = int(at_iteration)
    cached = []
    missing = []
    ages = []
    cache_iterations = []
    for name in requested_names:
        cached_iteration = cached_iterations.get(name)
        if cached_iteration is None:
            missing.append(name)
            continue
        cached_iteration = int(cached_iteration)
        age = at_iteration - cached_iteration
        if age < 0:
            raise ValueError(
                "Training refined-depth cache entry comes from the future: "
                f"image='{name}', cached_iteration={cached_iteration}, "
                f"prune_iteration={at_iteration}."
            )
        cached.append(name)
        ages.append(age)
        cache_iterations.append(cached_iteration)

    requested_count = len(requested_names)
    if ages:
        age_tensor = torch.tensor(ages, dtype=torch.float32)
        age_statistics = {
            "minimum": min(ages),
            "maximum": max(ages),
            "mean": float(age_tensor.mean().item()),
            "quantiles": _quantiles(age_tensor),
            "oldest_cached_iteration": min(cache_iterations),
            "newest_cached_iteration": max(cache_iterations),
        }
    else:
        age_statistics = None
    return {
        "enabled": True,
        "diagnostic_only": False,
        "cache_scope": "single_process_global_last_training_depth_by_image",
        "cache_storage": "detached_cpu_float32_contiguous",
        "checkpoint_persisted": False,
        "exact_four_rank_cache_replay": False,
        "reference_depth_lifecycle_compatible": True,
        "reference_rank_local_assignment_replayed": False,
        "safety_deviations": [
            "nonfinite_or_nonpositive_cached_depth_zeroed",
            "min_valid_depth_pixel_ratio_preserved",
            "min_positive_importance_gaussian_ratio_preserved",
            "exact_k_tie_break_preserved",
        ],
        "age_reference_iteration": at_iteration,
        "views_requested": requested_count,
        "cached_views": len(cached),
        "missing_views": len(missing),
        "cached_view_ratio": (
            len(cached) / requested_count if requested_count else 0.0
        ),
        "missing_view_names_sample": missing[:10],
        "age_iterations": age_statistics,
    }


def projected_radius_audit(
    max_projected_radius: torch.Tensor,
    prune_mask: torch.Tensor | None = None,
    threshold_pixels: float = SCREEN_RADIUS_AUDIT_THRESHOLD_PIXELS,
):
    """Summarize projected radii without changing the pruning decision.

    The reference 1222 Residence path has no screen-space pruning rule.  These
    statistics therefore remain diagnostic: they tell us whether the existing
    MVS-importance event happened to select large training-view projections,
    but never add a radius-derived row to ``prune_mask``.
    """
    if max_projected_radius.ndim != 1:
        raise ValueError(
            "Maximum projected radii must be one-dimensional, got "
            f"{tuple(max_projected_radius.shape)}."
        )
    if not torch.isfinite(max_projected_radius).all():
        raise ValueError("Maximum projected radii contain NaN or Inf.")
    if (max_projected_radius < 0).any():
        raise ValueError("Maximum projected radii must be non-negative.")
    if not math.isfinite(threshold_pixels) or threshold_pixels <= 0:
        raise ValueError("Projected-radius audit threshold must be positive.")

    visible = max_projected_radius > 0
    giant = max_projected_radius > float(threshold_pixels)
    gaussian_count = int(max_projected_radius.numel())
    visible_count = int(visible.sum().item())
    giant_count = int(giant.sum().item())
    result = {
        "scope": "all_training_views_projected_during_depth_importance_sweep",
        "enabled": True,
        "diagnostic_only": True,
        "affects_prune_mask": False,
        "threshold_pixels": float(threshold_pixels),
        "gaussians": gaussian_count,
        "gaussians_projected": visible_count,
        "projected_gaussian_ratio": (
            visible_count / gaussian_count if gaussian_count else 0.0
        ),
        "gaussians_above_threshold": giant_count,
        "above_threshold_ratio": (
            giant_count / gaussian_count if gaussian_count else 0.0
        ),
        "maximum_pixels": (
            float(max_projected_radius.max().item()) if gaussian_count else 0.0
        ),
        "quantiles_projected": _quantiles(max_projected_radius[visible]),
    }

    if prune_mask is not None:
        if prune_mask.shape != max_projected_radius.shape:
            raise ValueError(
                "Projected-radius audit prune mask shape does not match radii: "
                f"mask={tuple(prune_mask.shape)}, "
                f"radii={tuple(max_projected_radius.shape)}."
            )
        if prune_mask.dtype != torch.bool:
            raise ValueError("Projected-radius audit prune mask must be boolean.")
        selected_count = int(prune_mask.sum().item())
        selected_giant_count = int((prune_mask & giant).sum().item())
        result.update(
            {
                "selected_by_mvs_importance": selected_count,
                "above_threshold_selected_by_mvs_importance": selected_giant_count,
                "above_threshold_retained": giant_count - selected_giant_count,
                "fraction_of_above_threshold_selected": (
                    selected_giant_count / giant_count if giant_count else 0.0
                ),
                "fraction_of_selected_above_threshold": (
                    selected_giant_count / selected_count if selected_count else 0.0
                ),
            }
        )
    return result


class DepthImportancePruner:
    """Run full-view MVS depth sweeps and mutate a CLM Gaussian model safely."""

    def __init__(
        self,
        scene,
        gaussians,
        runtime,
        args,
        log_file,
        resume_iteration: int = 1,
    ):
        self.scene = scene
        self.gaussians = gaussians
        self.runtime = runtime
        self.args = args
        self.log_file = log_file
        self.completed_targets: set[int] = set()
        self.completed_event_records: dict[int, dict] = {}
        self.last_event_target: int | None = None
        self._restore_checkpoint_state(int(resume_iteration))

    def _restore_checkpoint_state(self, resume_iteration: int):
        """Fail closed when a checkpoint cannot prove past prune mutations."""
        crossed_targets = {
            int(target)
            for target in self.args.citygsmvs_prune_iterations
            if int(target) < resume_iteration
        }
        checkpoint_dir = getattr(self.args, "start_checkpoint", "")
        state_path = (
            Path(checkpoint_dir) / PRUNING_STATE_FILENAME
            if checkpoint_dir
            else None
        )
        if state_path is None or not state_path.is_file():
            if crossed_targets:
                location = str(state_path) if state_path is not None else "<unset>"
                raise FileNotFoundError(
                    "The resume point is past scheduled depth-importance pruning "
                    f"targets {sorted(crossed_targets)}, but no pruning provenance "
                    f"exists at {location}. Refusing to guess whether the checkpoint "
                    "was already pruned."
                )
            return

        try:
            payload = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"Malformed depth-importance pruning state: {state_path}"
            ) from error
        if payload.get("format_version") != 1:
            raise RuntimeError(
                f"Unsupported depth-importance pruning state format in {state_path}."
            )
        expected_config = _pruning_config(self.args)
        checkpoint_config = _normalized_checkpoint_pruning_config(
            payload.get("config")
        )
        if checkpoint_config != expected_config:
            raise RuntimeError(
                "Depth-importance pruning configuration does not match the "
                f"checkpoint provenance in {state_path}."
            )

        records = payload.get("completed_events")
        if not isinstance(records, list):
            raise RuntimeError(
                f"Malformed completed_events in pruning state: {state_path}."
            )
        by_target = {}
        for record in records:
            if not isinstance(record, dict) or not isinstance(
                record.get("nominal_iteration"), int
            ):
                raise RuntimeError(
                    f"Malformed pruning event record in {state_path}: {record!r}."
                )
            target = int(record["nominal_iteration"])
            if target in by_target:
                raise RuntimeError(
                    f"Duplicate pruning event {target} in {state_path}."
                )
            by_target[target] = record

        missing = crossed_targets - set(by_target)
        future = set(by_target) - crossed_targets
        if missing or future:
            raise RuntimeError(
                "Pruning checkpoint provenance is inconsistent with the resume "
                f"iteration {resume_iteration}: missing={sorted(missing)}, "
                f"future={sorted(future)}."
            )
        expected_count = int(self.gaussians._xyz.shape[0])
        if int(payload.get("gaussian_count", -1)) != expected_count:
            raise RuntimeError(
                "Pruning checkpoint provenance Gaussian count does not match the "
                f"restored model: state={payload.get('gaussian_count')}, "
                f"model={expected_count}."
            )
        self.completed_targets = crossed_targets
        self.completed_event_records = {
            target: by_target[target] for target in sorted(crossed_targets)
        }

    def save_checkpoint_state(self, folder):
        """Publish pruning provenance before the checkpoint completion marker."""
        payload = {
            "format_version": 1,
            "config": _pruning_config(self.args),
            "gaussian_count": int(self.gaussians._xyz.shape[0]),
            "completed_events": [
                self.completed_event_records[target]
                for target in sorted(self.completed_event_records)
            ],
        }
        _atomic_json_save(payload, Path(folder) / PRUNING_STATE_FILENAME)

    def _write(self, message: str):
        print(message, flush=True)
        self.log_file.write(message + "\n")
        self.log_file.flush()

    @torch.inference_mode()
    def _project_visible(self, camera, xyz, scales, rotations, opacities):
        """Project once in packed mode and build local tile intersections.

        Packed projection guarantees that every returned row is valid.  This
        avoids re-projecting the selected global rows into an unpacked tensor,
        where gsplat deliberately leaves invalid radius-zero slots.
        """
        width = int(self.args.citygsmvs_image_width)
        height = int(self.args.citygsmvs_image_height)
        projection = fully_fused_projection(
            means=xyz,
            covars=None,
            quats=rotations,
            scales=scales,
            viewmats=camera.world_view_transform.transpose(0, 1).unsqueeze(0),
            Ks=camera.K.unsqueeze(0),
            radius_clip=float(self.args.radius_clip),
            width=width,
            height=height,
            packed=True,
        )
        (
            camera_ids,
            global_ids,
            radii,
            means2d,
            depths,
            conics,
            _,
        ) = projection
        if global_ids.numel() == 0:
            return global_ids.long(), None, radii
        if not torch.all(camera_ids == 0):
            raise RuntimeError("One-view pruning projection returned invalid camera ids.")
        for name, values in (
            ("projected means", means2d),
            ("projected depths", depths),
            ("projected conics", conics),
        ):
            if not torch.isfinite(values).all():
                raise RuntimeError(
                    f"Depth-importance {name} contain NaN or Inf; refusing "
                    "to pass a corrupted projection to the CUDA traversal."
                )
        if not (depths > 0).all():
            raise RuntimeError(
                "Depth-importance packed projection contains a non-positive "
                "camera-space depth, violating gsplat's packed-output contract."
            )
        tile_width = math.ceil(width / float(TILE_SIZE))
        tile_height = math.ceil(height / float(TILE_SIZE))
        _, isect_ids, flatten_ids = isect_tiles(
            means2d=means2d,
            radii=radii,
            depths=depths,
            tile_size=TILE_SIZE,
            tile_width=tile_width,
            tile_height=tile_height,
            packed=True,
            n_cameras=1,
            camera_ids=camera_ids,
            gaussian_ids=global_ids,
        )
        offsets = isect_offset_encode(isect_ids, 1, tile_width, tile_height)
        opacity_rows = opacities.index_select(0, global_ids).squeeze(1).unsqueeze(0)
        local_projection = (
            means2d.unsqueeze(0),
            conics.unsqueeze(0),
            opacity_rows,
            depths.unsqueeze(0),
            offsets,
            flatten_ids,
        )
        return global_ids.long(), local_projection, radii

    @torch.no_grad()
    def _scan(self):
        depth_source = _depth_source(self.args)
        if depth_source not in {
            ON_DEMAND_DEPTH_SOURCE,
            TRAINING_CACHE_GLOBAL_DEPTH_SOURCE,
        }:
            raise RuntimeError(
                f"Unsupported CityGSMVS pruning depth source: {depth_source!r}."
            )
        all_infos = sorted(
            self.runtime.data.camera_infos,
            key=lambda camera: (camera.image_name, camera.uid),
        )
        max_views = int(self.args.citygsmvs_prune_max_views)
        infos = all_infos if max_views < 0 else all_infos[:max_views]
        if not infos:
            raise RuntimeError("No training cameras are available for importance pruning.")

        gaussian_count = int(self.gaussians._xyz.shape[0])
        score = torch.zeros(gaussian_count, dtype=torch.float32, device="cuda")
        consistent_count = torch.zeros(
            gaussian_count, dtype=torch.int64, device="cuda"
        )
        # This is an opt-in audit tensor only.  It is deliberately excluded
        # from the pruning score so the artifact-compatible run keeps the 1222
        # alpha*T*MVS-depth decision rule unchanged.  Keeping it behind the
        # existing tensor-statistics flag also prevents ordinary fidelity runs
        # from paying an extra allocation and scatter kernel per view.
        max_projected_radius = (
            torch.zeros(gaussian_count, dtype=torch.float32, device="cuda")
            if self.args.citygsmvs_prune_save_stats
            else None
        )

        # Parameters do not change during a sweep.  Materialize activations
        # once rather than re-running exp/sigmoid/normalization for every view.
        xyz = self.gaussians._xyz.detach()
        scales = self.gaussians.get_scaling.detach()
        rotations = self.gaussians.get_rotation.detach()
        opacities = self.gaussians.get_opacity.detach()
        for name, values in (
            ("xyz", xyz),
            ("scales", scales),
            ("rotations", rotations),
            ("opacities", opacities),
        ):
            if not torch.isfinite(values).all():
                raise RuntimeError(
                    f"Gaussian {name} contain NaN or Inf; refusing to compute "
                    "depth importance from a corrupted projection."
                )

        valid_views = 0
        views_with_any_valid_depth = 0
        valid_depth_pixels = 0
        projected_rows = 0
        cached_iterations = {}
        effective_baselines = []
        pixels_per_view = (
            int(self.args.citygsmvs_image_width)
            * int(self.args.citygsmvs_image_height)
        )
        min_pixel_ratio = float(
            self.args.citygsmvs_prune_min_valid_pixel_ratio
        )
        # Cost-volume inference is substantially slower than a plain render.
        # Keep long Residence sweeps visibly alive even when one view is slow.
        report_every = max(1, min(25, len(infos) // 20))
        started = time.perf_counter()

        def report_progress(view_index):
            if view_index % report_every == 0 or view_index == len(infos):
                elapsed = time.perf_counter() - started
                cache_progress = (
                    f", cached={len(cached_iterations)}"
                    if depth_source == TRAINING_CACHE_GLOBAL_DEPTH_SOURCE
                    else ""
                )
                self._write(
                    "[DepthImportance] scan "
                    f"{view_index}/{len(infos)} views, valid={valid_views}, "
                    f"elapsed={elapsed:.1f}s{cache_progress}"
                )

        sweep_context = (
            self.runtime.pruning_inference()
            if depth_source == ON_DEMAND_DEPTH_SOURCE
            else nullcontext()
        )
        with sweep_context:
            for view_index, info in enumerate(infos, start=1):
                if depth_source == ON_DEMAND_DEPTH_SOURCE:
                    camera, context = self.runtime.prepare_pruning_view(
                        info.image_name
                    )
                    refined_depth = None
                    valid_depth = None
                    top_depths = None
                else:
                    # This branch intentionally does not load a source camera,
                    # access MASt3R features, compute top-k depths, or execute
                    # the cost regularizer. A miss materializes as an all-zero
                    # target and therefore contributes zero importance.
                    camera = self.runtime.prepare_pruning_camera(
                        info.image_name
                    )
                    context = None
                    refined_depth, valid_depth, cached_iteration = (
                        self.runtime.cached_refined_depth_for_pruning(
                            info.image_name, device=xyz.device
                        )
                    )
                    top_depths = None
                    if cached_iteration is not None:
                        cached_iterations[info.image_name] = cached_iteration
                global_ids, projection, projected_radii = self._project_visible(
                    camera, xyz, scales, rotations, opacities
                )
                if global_ids.numel() == 0:
                    report_progress(view_index)
                    del (
                        camera,
                        context,
                        global_ids,
                        projection,
                        projected_radii,
                        top_depths,
                        refined_depth,
                        valid_depth,
                    )
                    continue
                projected_rows += int(global_ids.numel())
                if max_projected_radius is not None:
                    max_projected_radius.scatter_reduce_(
                        0,
                        global_ids,
                        projected_radii.to(dtype=torch.float32),
                        reduce="amax",
                        include_self=True,
                    )

                (
                    means2d,
                    conics,
                    opacity_rows,
                    depths,
                    offsets,
                    flatten_ids,
                ) = projection
                if depth_source == ON_DEMAND_DEPTH_SOURCE:
                    top_depths = top_contributor_depths(
                        means2d,
                        conics,
                        opacity_rows,
                        depths,
                        offsets,
                        flatten_ids,
                        int(self.args.citygsmvs_image_width),
                        int(self.args.citygsmvs_image_height),
                        TILE_SIZE,
                        int(self.args.citygsmvs_num_depth_samples),
                    )
                    refined_depth, valid_depth = (
                        self.runtime.refined_depth_for_pruning(
                            camera, context, top_depths
                        )
                    )
                this_valid_pixels = int(valid_depth.sum().item())
                if this_valid_pixels > 0:
                    views_with_any_valid_depth += 1
                this_valid_pixel_ratio = this_valid_pixels / pixels_per_view
                if this_valid_pixel_ratio < min_pixel_ratio:
                    # For a cache miss this skips the CUDA traversal, which is
                    # exactly equivalent to scoring its all-zero target.
                    report_progress(view_index)
                    del (
                        camera,
                        context,
                        global_ids,
                        projection,
                        projected_radii,
                        means2d,
                        conics,
                        opacity_rows,
                        depths,
                        offsets,
                        flatten_ids,
                        top_depths,
                        refined_depth,
                        valid_depth,
                    )
                    continue

                effective_baseline = resolve_prune_baseline(
                    self.args, camera, context
                )
                local_score, local_count = depth_importance(
                    means2d,
                    conics,
                    opacity_rows,
                    depths,
                    offsets,
                    flatten_ids,
                    refined_depth,
                    int(self.args.citygsmvs_image_width),
                    int(self.args.citygsmvs_image_height),
                    TILE_SIZE,
                    float(camera.Fx),
                    float(camera.Fy),
                    effective_baseline,
                    float(self.args.citygsmvs_prune_sigma_pixel_scale),
                    float(self.args.citygsmvs_prune_radius_pixel_scale),
                )
                effective_baselines.append(effective_baseline)
                if local_score.shape != global_ids.shape or local_count.shape != global_ids.shape:
                    raise RuntimeError(
                        "Depth-importance kernel returned rows inconsistent with "
                        f"the local projection: ids={global_ids.shape}, "
                        f"score={local_score.shape}, count={local_count.shape}."
                )
                score.index_add_(0, global_ids, local_score)
                consistent_count.index_add_(
                    0, global_ids, local_count.to(dtype=torch.int64)
                )
                valid_views += 1
                valid_depth_pixels += this_valid_pixels

                report_progress(view_index)
                del (
                    camera,
                    context,
                    global_ids,
                    projection,
                    projected_radii,
                    means2d,
                    conics,
                    opacity_rows,
                    depths,
                    offsets,
                    flatten_ids,
                    top_depths,
                    refined_depth,
                    valid_depth,
                    local_score,
                    local_count,
                )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        valid_ratio = valid_views / len(infos)
        valid_pixel_ratio = valid_depth_pixels / (len(infos) * pixels_per_view)
        if depth_source == TRAINING_CACHE_GLOBAL_DEPTH_SOURCE:
            cache_audit = training_cache_global_audit(
                [info.image_name for info in infos],
                cached_iterations,
                int(self.runtime.iteration),
            )
            age_statistics = cache_audit["age_iterations"]
            age_message = (
                "none"
                if age_statistics is None
                else (
                    f"min={age_statistics['minimum']}, "
                    f"mean={age_statistics['mean']:.1f}, "
                    f"max={age_statistics['maximum']}"
                )
            )
            self._write(
                "[DepthImportance] training_cache_global audit: "
                f"cached={cache_audit['cached_views']}/{len(infos)}, "
                f"missing={cache_audit['missing_views']}, ages={age_message}"
            )
        else:
            cache_audit = {
                "enabled": False,
                "diagnostic_only": True,
                "cache_scope": None,
            }
        enforce_valid_view_ratio = depth_source == ON_DEMAND_DEPTH_SOURCE
        if (
            enforce_valid_view_ratio
            and valid_ratio
            < float(self.args.citygsmvs_prune_min_valid_view_ratio)
        ):
            raise RuntimeError(
                "MVS depth coverage is too low for a trustworthy prune: "
                f"valid_views={valid_views}/{len(infos)} ({valid_ratio:.4%}), "
                f"required={self.args.citygsmvs_prune_min_valid_view_ratio:.4%}."
            )
        if valid_pixel_ratio < min_pixel_ratio:
            raise RuntimeError(
                "MVS valid-depth pixel coverage is too low for a trustworthy "
                f"prune: pixels={valid_depth_pixels}/{len(infos) * pixels_per_view} "
                f"({valid_pixel_ratio:.4%}), required={min_pixel_ratio:.4%}."
            )
        if not torch.isfinite(score).all():
            raise RuntimeError("Depth importance contains non-finite scores.")
        if float(score.sum().item()) <= 0.0:
            raise RuntimeError(
                "Depth importance is identically zero; refusing to fall back to "
                "plain visibility pruning."
            )

        observed = consistent_count > 0
        scored = score > 0
        scored_ratio = float(scored.float().mean().item())
        min_scored_ratio = float(
            self.args.citygsmvs_prune_min_scored_gaussian_ratio
        )
        if scored_ratio < min_scored_ratio:
            raise RuntimeError(
                "Too few Gaussians received an MVS depth-importance score; "
                "refusing a row-id-dominated prune: "
                f"scored={int(scored.sum().item())}/{gaussian_count} "
                f"({scored_ratio:.4%}), required={min_scored_ratio:.4%}."
            )
        baseline_tensor = torch.tensor(effective_baselines, dtype=torch.float32)
        scan_summary = {
            "views_requested": len(infos),
            "views_in_training_split": len(all_infos),
            "partial_view_smoke_test": len(infos) != len(all_infos),
            "views_with_any_valid_depth": views_with_any_valid_depth,
            "valid_depth_views": valid_views,
            "valid_depth_view_ratio": valid_ratio,
            "min_valid_depth_view_ratio": float(
                self.args.citygsmvs_prune_min_valid_view_ratio
            ),
            "valid_depth_view_ratio_gate_enforced": enforce_valid_view_ratio,
            "valid_depth_pixels": valid_depth_pixels,
            "valid_depth_pixel_ratio": valid_pixel_ratio,
            "min_valid_depth_pixel_ratio": min_pixel_ratio,
            "projected_gaussian_rows": projected_rows,
            "gaussians_with_consistent_contributors": int(observed.sum().item()),
            "consistent_gaussian_ratio": float(observed.float().mean().item()),
            "gaussians_with_positive_importance": int(scored.sum().item()),
            "positive_importance_gaussian_ratio": scored_ratio,
            "min_positive_importance_gaussian_ratio": min_scored_ratio,
            "zero_importance_gaussians": int((~scored).sum().item()),
            "zero_importance_gaussian_ratio": float((~scored).float().mean().item()),
            "total_consistent_contributors": int(consistent_count.sum().item()),
            "importance_sum": float(score.sum().item()),
            "importance_quantiles_all": _quantiles(score),
            "importance_quantiles_observed": _quantiles(score[observed]),
            "effective_baseline_mode": _baseline_mode(self.args),
            "effective_baseline_views": len(effective_baselines),
            "effective_baseline_m_quantiles": _quantiles(baseline_tensor),
            "training_cache_global_audit": cache_audit,
            "scan_seconds": elapsed,
        }
        return score, consistent_count, max_projected_radius, scan_summary

    def _scan_with_camera_cache_cleanup(self):
        """Run a pruning sweep without leaking sweep cameras into training.

        The camera LRU is only a performance cache.  Clearing it after every
        sweep guarantees that training reloads ordinary tensors even if a
        future pruning path accidentally materializes a camera under a more
        restrictive inference context.  The ``finally`` also covers a failed
        sweep, so retrying in the same process is safe.
        """
        try:
            return self._scan()
        finally:
            self.runtime.data.camera_cache.clear()

    def maybe_prune(self, iteration: int) -> bool:
        self.last_event_target = None
        if not self.args.citygsmvs_depth_importance_pruning:
            return False
        event = due_prune_event(self.args, iteration)
        if event is None:
            return False
        schedule_index, target, fraction = event
        if target in self.completed_targets:
            return False

        before = int(self.gaussians._xyz.shape[0])
        requested = int(math.floor(before * fraction))
        prune_count = min(
            requested,
            max(0, before - int(self.args.citygsmvs_prune_min_keep)),
        )
        if prune_count <= 0:
            raise RuntimeError(
                f"Prune event {target} cannot remove any row while retaining "
                f"{self.args.citygsmvs_prune_min_keep} Gaussians."
            )

        self._write(
            "[DepthImportance] starting MVS-conditioned prune: "
            f"target={target}, loop_iteration={iteration}, schedule_index={schedule_index}, "
            f"fraction={fraction:.6f}, gaussians={before}, requested={prune_count}, "
            f"depth_source={_depth_source(self.args)}"
        )
        (
            score,
            consistent_count,
            max_projected_radius,
            scan_summary,
        ) = self._scan_with_camera_cache_cleanup()
        if score.numel() != before:
            raise RuntimeError(
                f"Gaussian count changed during importance scan: before={before}, "
                f"scores={score.numel()}."
            )
        prune_mask, threshold = exact_lowest_mask(score, prune_count)
        if max_projected_radius is None:
            radius_audit = {
                "enabled": False,
                "diagnostic_only": True,
                "affects_prune_mask": False,
                "enable_with": "--citygsmvs_prune_save_stats",
            }
        else:
            radius_audit = projected_radius_audit(
                max_projected_radius, prune_mask
            )
        zero_score = score == 0
        observed = consistent_count > 0
        selected_zero_count = int((prune_mask & zero_score).sum().item())
        selected_observed_count = int((prune_mask & observed).sum().item())

        event_dir = Path(self.scene.model_path) / "depth_importance_pruning" / f"iteration_{target}"
        event_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "format_version": 1,
            "algorithm": PRUNING_ALGORITHM,
            "nominal_iteration": target,
            "loop_iteration": int(iteration),
            "batch_size": int(self.args.bsz),
            "schedule_index": schedule_index,
            "base_fraction": float(self.args.citygsmvs_prune_percent),
            "decay": float(self.args.citygsmvs_prune_decay),
            "event_fraction": fraction,
            "gaussians_before": before,
            "requested_prune_count": requested,
            "selected_prune_count": prune_count,
            "importance_threshold": threshold,
            "baseline_mode": _baseline_mode(self.args),
            "baseline": float(self.args.citygsmvs_prune_baseline),
            "sigma_pixel_scale": float(self.args.citygsmvs_prune_sigma_pixel_scale),
            "radius_pixel_scale": float(self.args.citygsmvs_prune_radius_pixel_scale),
            "tie_policy": "exact_k_then_global_row_id",
            "threshold_tie_count": int((score == threshold).sum().item()),
            "selected_zero_importance_count": selected_zero_count,
            "selected_zero_importance_ratio": selected_zero_count / prune_count,
            "selected_consistent_contributor_count": selected_observed_count,
            "selected_consistent_contributor_ratio": (
                selected_observed_count / prune_count
            ),
            "depth_source": _depth_source(self.args),
            "depth_source_provenance": (
                {
                    "mode": ON_DEMAND_DEPTH_SOURCE,
                    "description": "fresh_full_view_trained_cost_regularizer_inference",
                    "recomputes_source_features_topk_regularizer": True,
                }
                if _depth_source(self.args) == ON_DEMAND_DEPTH_SOURCE
                else {
                    "mode": TRAINING_CACHE_GLOBAL_DEPTH_SOURCE,
                    "description": "last_raw_training_refined_depth_by_image",
                    "recomputes_source_features_topk_regularizer": False,
                    "diagnostic_only": False,
                    "exact_four_rank_cache_replay": False,
                    "checkpoint_persisted": False,
                }
            ),
            "prune_unit": "flat_explicit_gaussian_row",
            "reference_anchor_group_equivalent": False,
            "training_projected_radius_audit": radius_audit,
            "dry_run": bool(self.args.citygsmvs_prune_dry_run),
            **scan_summary,
        }

        if self.args.citygsmvs_prune_dry_run:
            after = before
            summary["gaussians_after"] = after
            summary["actual_prune_count"] = 0
            summary["actual_prune_fraction"] = 0.0
        else:
            prepared_count = self.gaussians.prepare_structural_prune()
            if prepared_count != before:
                raise RuntimeError(
                    f"CLM prune preparation saw {prepared_count} rows, expected {before}."
                )
            self.gaussians.prune_points(prune_mask)
            after = int(self.gaussians._xyz.shape[0])
            self.gaussians.assert_structural_prune_consistent(after)
            actual = before - after
            if actual != prune_count:
                raise RuntimeError(
                    f"Structural prune removed {actual} rows, expected {prune_count}."
                )
            summary["gaussians_after"] = after
            summary["actual_prune_count"] = actual
            summary["actual_prune_fraction"] = actual / before
            torch.cuda.empty_cache()

        # Save tensor statistics only after the final mutation fields have
        # been added so statistics.pt and summary.json describe one state.
        if self.args.citygsmvs_prune_save_stats:
            if max_projected_radius is None:
                raise RuntimeError(
                    "Projected-radius audit tensor was not collected despite "
                    "citygsmvs_prune_save_stats being enabled."
                )
            atomic_torch_save(
                {
                    "importance": score.detach().cpu(),
                    "consistent_count": consistent_count.detach().cpu(),
                    "training_max_projected_radius": (
                        max_projected_radius.detach().cpu()
                    ),
                    "prune_mask": prune_mask.detach().cpu(),
                    "summary": summary,
                },
                str(event_dir / "statistics.pt"),
            )

        _atomic_json_save(summary, event_dir / "summary.json")
        self.completed_targets.add(target)
        self.completed_event_records[target] = {
            "nominal_iteration": target,
            "loop_iteration": int(iteration),
            "dry_run": bool(self.args.citygsmvs_prune_dry_run),
            "gaussians_before": before,
            "gaussians_after": after,
            "actual_prune_count": int(summary["actual_prune_count"]),
        }
        self.last_event_target = target
        self._write(
            "[DepthImportance] completed MVS-conditioned prune: "
            f"target={target}, before={before}, after={after}, "
            f"removed={before - after}, threshold={threshold:.9g}, "
            f"valid_views={scan_summary['valid_depth_views']}/"
            f"{scan_summary['views_requested']}"
        )
        self.runtime.release_training_depth_cache_after_prune(target)
        return not self.args.citygsmvs_prune_dry_run

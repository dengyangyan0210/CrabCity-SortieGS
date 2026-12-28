"""Publish renderable Gaussian snapshots before topology or opacity changes."""
import json
import os
from pathlib import Path
import shutil
import tempfile


TENSOR_NAMES = ("xyz", "opacity", "scaling", "rotation", "parameters")


def snapshot_targets(iteration, batch_size, milestones):
    """CLM labels a batch by its first exposure, rather than its last."""
    return sorted({int(target) for target in milestones
                   if iteration <= target < iteration + batch_size})


def save_pre_mutation_snapshot(scene, iteration, batch_size, targets, runtime=None):
    """Atomically publish five tensors and a phase/completion manifest.

    The caller must finish all optimizer work before calling, and must call
    before densification, pruning and opacity reset. These are rendering
    weights; the regular post-mutation checkpoints retain optimizer state.
    """
    if not targets:
        return None
    root = Path(scene.model_path) / "saved_tensors_pre_mutation"
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"iteration_{iteration}"
    if destination.exists():
        raise FileExistsError(f"Pre-mutation snapshot already exists: {destination}")
    staging = Path(tempfile.mkdtemp(prefix=f".iteration_{iteration}.", dir=root))
    try:
        scene.gaussians.save_tensors(str(staging))
        files = {f"{name}.pt": (staging / f"{name}.pt").stat().st_size for name in TENSOR_NAMES}
        if not all(files.values()):
            raise ValueError("Cannot publish an empty Gaussian tensor")
        if runtime is not None:
            runtime.save(str(staging))
        metadata = dict(format_version=1, phase="pre_mutation", iteration_label=iteration,
                        scheduled_iterations=targets,
                        processed_exposures=iteration + batch_size - 1,
                        gaussian_count=int(scene.gaussians.get_xyz.shape[0]),
                        auxiliary_state_saved=runtime is not None, tensor_bytes=files)
        (staging / "snapshot.json").write_text(json.dumps(metadata, indent=2) + "\n")
        os.replace(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination

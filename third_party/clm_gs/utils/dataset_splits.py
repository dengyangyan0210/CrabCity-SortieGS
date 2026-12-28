"""Dataset split helpers shared by training and offline preprocessing tools."""

from __future__ import annotations

import math
from pathlib import Path


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def _normalized_image_name(value: str) -> str:
    """Match the basename convention used by the COLMAP camera reader."""

    name = Path(value.strip()).name
    return name.split(".")[0] if name else ""


def load_eval_image_names(
    eval_image_list: str | Path,
    *,
    source_path: str | Path | None = None,
) -> list[str]:
    """Load held-out image names from an image directory or a text manifest.

    Relative paths are resolved below ``source_path``.  A directory is scanned
    recursively for supported RGB files; a manifest contains one image name or
    path per line and may use ``#`` comments.
    """

    path = Path(eval_image_list).expanduser()
    if not path.is_absolute() and source_path is not None:
        path = Path(source_path).expanduser() / path
    path = path.resolve()
    if path.is_dir():
        raw_names = [
            item.name
            for item in sorted(path.rglob("*"))
            if item.is_file() and item.suffix.lower() in _IMAGE_SUFFIXES
        ]
    elif path.is_file():
        raw_names = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if line:
                raw_names.append(line)
    else:
        raise FileNotFoundError(f"Evaluation image list does not exist: {path}")

    names = [_normalized_image_name(name) for name in raw_names]
    names = [name for name in names if name]
    if not names:
        raise ValueError(f"Evaluation image list is empty: {path}")
    if len(names) != len(set(names)):
        raise ValueError(
            "Evaluation image list contains duplicate COLMAP image names after "
            f"basename normalization: {path}"
        )
    return names


def citygs_split_indices(
    num_images: int,
    *,
    split_mode: str,
    eval_image_select_mode: str,
    eval_step: int = 8,
    eval_ratio: float = 0.01,
) -> tuple[list[int], list[int]]:
    """Reproduce CityGaussianV2's COLMAP train/validation index split.

    CityGaussianV2 first orders registered images by COLMAP image id. In ratio
    mode it converts the requested ratio into a stride using

        floor(N / ceil(ratio * N))

    and then selects indices ``0, stride, 2 * stride, ...`` for validation.
    Consequently, the realized validation ratio can be slightly larger than
    the requested ratio. This function intentionally preserves that behavior.
    """

    if num_images <= 0:
        raise ValueError("Cannot split an empty image set.")
    if split_mode not in {"reconstruction", "experiment"}:
        raise ValueError(
            "split_mode must be either 'reconstruction' or 'experiment', "
            f"got {split_mode!r}."
        )
    if eval_image_select_mode not in {"step", "ratio"}:
        raise ValueError(
            "eval_image_select_mode must be either 'step' or 'ratio', "
            f"got {eval_image_select_mode!r}."
        )

    stride = int(eval_step)
    if eval_image_select_mode == "ratio":
        if not 0.0 < float(eval_ratio) < 1.0:
            raise ValueError(
                f"eval_ratio must lie strictly between 0 and 1, got {eval_ratio}."
            )
        requested_eval_images = max(math.ceil(float(eval_ratio) * num_images), 1)
        stride = num_images // requested_eval_images

    if stride <= 0:
        raise ValueError("The evaluation stride must be positive.")
    # A stride of one would withhold every image in experiment mode, leaving
    # no cameras for training or scene normalization.
    if stride == 1 and split_mode == "experiment":
        raise ValueError(
            "The evaluation selection produces a stride <= 1 and would leave "
            "no training images. Reduce eval_ratio or increase eval_step."
        )

    validation_indices = list(range(0, num_images, stride))
    if split_mode == "experiment":
        validation_index_set = set(validation_indices)
        training_indices = [
            index for index in range(num_images) if index not in validation_index_set
        ]
    else:
        training_indices = list(range(num_images))

    return training_indices, validation_indices


def citygs_split_indices_from_names(
    image_names: list[str],
    *,
    split_mode: str,
    eval_image_select_mode: str,
    eval_step: int = 8,
    eval_ratio: float = 0.01,
    eval_image_list: str | Path = "",
    source_path: str | Path | None = None,
) -> tuple[list[int], list[int]]:
    """Select a CityGaussian split, including an explicit filename holdout.

    Step and ratio modes retain the original index-based behavior.  ``list``
    mode matches normalized COLMAP image basenames against either a directory
    of held-out RGB files or a one-name-per-line manifest.
    """

    if eval_image_select_mode != "list":
        return citygs_split_indices(
            len(image_names),
            split_mode=split_mode,
            eval_image_select_mode=eval_image_select_mode,
            eval_step=eval_step,
            eval_ratio=eval_ratio,
        )
    if split_mode != "experiment":
        raise ValueError(
            "Evaluation image-list selection requires split_mode='experiment'."
        )
    if not eval_image_list:
        raise ValueError(
            "Evaluation image-list selection requires --eval_image_list."
        )

    normalized_names = [_normalized_image_name(name) for name in image_names]
    if not normalized_names or any(not name for name in normalized_names):
        raise ValueError("Cannot split an empty or invalid image-name sequence.")
    if len(normalized_names) != len(set(normalized_names)):
        raise ValueError("COLMAP image names are not unique after basename normalization.")

    held_out_names = set(
        load_eval_image_names(eval_image_list, source_path=source_path)
    )
    registered_names = set(normalized_names)
    missing = sorted(held_out_names - registered_names)
    if missing:
        raise ValueError(
            f"Evaluation image list contains {len(missing)} image(s) that are not "
            f"registered by COLMAP; examples={missing[:5]}"
        )

    validation_indices = [
        index
        for index, name in enumerate(normalized_names)
        if name in held_out_names
    ]
    validation_index_set = set(validation_indices)
    training_indices = [
        index
        for index in range(len(normalized_names))
        if index not in validation_index_set
    ]
    if not training_indices:
        raise ValueError("Evaluation image list would withhold every registered image.")
    return training_indices, validation_indices

"""Metric helpers matching the saved-PNG Residence reference evaluator."""

from __future__ import annotations

import numpy as np
import torch

from utils.image_utils import psnr
from utils.loss_utils import ssim


def reference_metric_modes(
    *,
    split: str,
    scheduled_iteration: int,
    iteration_filter,
    raw_enabled: bool,
    color_enabled: bool,
    evaluation_phase: str,
):
    """Return whether raw and GT-fitted reference metrics should run.

    Keeping this policy separate from the metric implementation makes the
    expensive color-correction gate explicit and independently testable.
    """

    compute_reference = (
        split == "test"
        and (raw_enabled or color_enabled)
        and (
            not iteration_filter
            or scheduled_iteration in iteration_filter
        )
    )
    compute_color = (
        compute_reference
        and color_enabled
        and evaluation_phase == "scheduled_pre_mutation"
    )
    return compute_reference, compute_color


def png_roundtrip_tensor(image: torch.Tensor) -> torch.Tensor:
    """Match ``torchvision.save_image`` followed by an 8-bit PNG read.

    ``torch.round`` is deliberately not used because its ties-to-even rule does
    not match save_image's multiply-by-255, add-0.5, uint8 conversion.
    """

    if not torch.is_floating_point(image):
        raise TypeError("PNG metric input must be a floating-point tensor.")
    if not torch.isfinite(image).all():
        raise ValueError("PNG metric input contains NaN or Inf.")
    # Some image loaders expose channel-first views whose strides are not
    # compatible with the ``view`` used by the repository's PSNR helper.
    # Materialize a contiguous tensor without changing the quantized values.
    return (
        torch.floor(image.clamp(0.0, 1.0) * 255.0 + 0.5) / 255.0
    ).contiguous()


def reference_color_correct(
    image: np.ndarray,
    reference: np.ndarray,
    num_iters: int = 5,
    eps: float = 0.5 / 255.0,
    *,
    return_diagnostics: bool = False,
):
    """Apply the reference evaluator's per-image quadratic RGB correction.

    This intentionally follows the historical implementation, including its
    repeated masked least-squares solves. It uses the validation ground truth
    to fit 30 coefficients per image, so its output is a diagnostic metric and
    must not replace the uncorrected score used for model selection.
    """

    image = np.asarray(image, dtype=np.float32)
    reference = np.asarray(reference, dtype=np.float32)
    if image.shape != reference.shape:
        raise ValueError(
            f"Color-correction inputs must have the same shape, got "
            f"{image.shape} and {reference.shape}."
        )
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(
            f"Color correction expects HxWx3 RGB arrays, got {image.shape}."
        )
    if not np.isfinite(image).all() or not np.isfinite(reference).all():
        raise ValueError("Color-correction inputs contain NaN or Inf.")
    if num_iters <= 0:
        raise ValueError("Color-correction iterations must be positive.")

    num_channels = image.shape[-1]
    image_mat = image.reshape(-1, num_channels)
    reference_mat = reference.reshape(-1, num_channels)

    def is_unclipped(values):
        return (values >= eps) & (values <= (1.0 - eps))

    initial_mask = is_unclipped(image_mat)
    mask_counts = []
    ranks = []
    for _ in range(num_iters):
        design_terms = []
        for channel in range(num_channels):
            design_terms.append(
                image_mat[:, channel : channel + 1] * image_mat[:, channel:]
            )
        design_terms.append(image_mat)
        design_terms.append(np.ones_like(image_mat[:, :1]))
        design = np.concatenate(design_terms, axis=-1)

        warp = []
        iteration_counts = []
        iteration_ranks = []
        for channel in range(num_channels):
            target = reference_mat[:, channel]
            mask = (
                initial_mask[:, channel]
                & is_unclipped(image_mat[:, channel])
                & is_unclipped(target)
            )
            count = int(mask.sum())
            if count < design.shape[1]:
                raise ValueError(
                    "Too few unsaturated pixels for reference color correction: "
                    f"channel={channel}, valid={count}, required={design.shape[1]}."
                )
            masked_design = np.where(mask[:, None], design, 0)
            masked_target = np.where(mask, target, 0)
            weights, _, rank, _ = np.linalg.lstsq(
                masked_design, masked_target, rcond=-1
            )
            if not np.isfinite(weights).all():
                raise RuntimeError(
                    f"Non-finite color-correction coefficients for channel {channel}."
                )
            warp.append(weights)
            iteration_counts.append(count)
            iteration_ranks.append(int(rank))

        warp = np.stack(warp, axis=-1)
        image_mat = np.clip(np.matmul(design, warp), 0.0, 1.0)
        mask_counts.append(iteration_counts)
        ranks.append(iteration_ranks)

    corrected = np.reshape(image_mat, image.shape)
    if return_diagnostics:
        return corrected, {
            "mask_counts": mask_counts,
            "ranks": ranks,
            "min_mask_count": min(min(values) for values in mask_counts),
            "min_rank": min(min(values) for values in ranks),
        }
    return corrected


@torch.inference_mode()
def compute_reference_metrics(
    render: torch.Tensor,
    ground_truth: torch.Tensor,
    lpips_vgg,
    *,
    with_color: bool = False,
):
    """Compute per-image metrics with the designated 1222 artifact's rules."""

    if render.ndim == 3:
        render = render.unsqueeze(0)
    if ground_truth.ndim == 3:
        ground_truth = ground_truth.unsqueeze(0)
    if render.shape != ground_truth.shape:
        raise ValueError(
            f"Reference metric tensors must have equal shapes, got "
            f"{tuple(render.shape)} and {tuple(ground_truth.shape)}."
        )
    if render.ndim != 4 or render.shape[0] != 1 or render.shape[1] != 3:
        raise ValueError(
            "Reference metrics require a single RGB image in NCHW format, got "
            f"{tuple(render.shape)}."
        )

    render_png = png_roundtrip_tensor(render.float())
    ground_truth_png = png_roundtrip_tensor(ground_truth.float())
    values = {
        "psnr_png": psnr(render_png, ground_truth_png).mean().double().item(),
        "ssim_png": ssim(render_png, ground_truth_png).mean().double().item(),
        # The historical evaluator supplied [0, 1] PNG tensors to LPIPS-VGG
        # without normalize=True. This is unusual but is required for parity.
        "lpips_vgg_png": lpips_vgg(
            render_png, ground_truth_png, normalize=False
        ).mean().double().item(),
        "psnr_color": None,
        "ssim_color": None,
        "lpips_vgg_color": None,
        "color_min_mask_count": None,
        "color_min_rank": None,
    }
    if not with_color:
        return values

    render_hwc = (
        render_png[0].permute(1, 2, 0).contiguous().cpu().numpy()
    )
    ground_truth_hwc = (
        ground_truth_png[0].permute(1, 2, 0).contiguous().cpu().numpy()
    )
    corrected, diagnostics = reference_color_correct(
        render_hwc,
        ground_truth_hwc,
        return_diagnostics=True,
    )
    corrected_tensor = (
        torch.from_numpy(corrected)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .contiguous()
        .to(device=render.device, dtype=torch.float32)
    )
    values.update(
        {
            "psnr_color": psnr(
                corrected_tensor, ground_truth_png
            ).mean().double().item(),
            "ssim_color": ssim(
                corrected_tensor, ground_truth_png
            ).mean().double().item(),
            "lpips_vgg_color": lpips_vgg(
                corrected_tensor, ground_truth_png, normalize=False
            ).mean().double().item(),
            "color_min_mask_count": diagnostics["min_mask_count"],
            "color_min_rank": diagnostics["min_rank"],
        }
    )
    return values

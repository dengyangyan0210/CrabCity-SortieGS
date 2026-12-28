"""The CityGSMVS loss chain, independent of Gaussian storage/offloading."""

from __future__ import annotations

import math
import numpy as np
import torch
from .timing import cuda_timing
from torch import nn
import torch.nn.functional as F

from utils.general_utils import get_expon_lr_func

from .geometry import (
    image_gradient_weight,
    lncc,
    patch_offsets,
    patch_warp,
    pearson_corrcoef,
    points_from_depth,
    sample_depth,
    smoothness_loss,
)
from .model import DepthSplatFeatureReg
from .schedule import (
    cost_volume_active,
    geometric_multiview_active,
    mono_depth_active,
    refined_depth_supervision_active,
    single_view_active,
)


def camera_projection(camera, width, height, device):
    """Use the training K, rescaled to the requested feature resolution."""
    sx, sy = width / camera.image_width, height / camera.image_height
    intrinsic = torch.eye(4, device=device, dtype=torch.float32)
    intrinsic[0, 0], intrinsic[1, 1] = camera.Fx * sx, camera.Fy * sy
    intrinsic[0, 2], intrinsic[1, 2] = camera.Cx * sx, camera.Cy * sy
    extrinsic = camera.world_view_transform.transpose(0, 1).to(device=device, dtype=torch.float32)
    return intrinsic @ extrinsic


def warp_features(source, source_projection, reference_projection, depth_samples):
    """Warp source features for every per-pixel depth hypothesis."""
    batch, depth_count, height, width = depth_samples.shape
    source_height, source_width = source.shape[-2:]
    projection = source_projection @ torch.inverse(reference_projection)
    rotation, translation = projection[:, :3, :3], projection[:, :3, 3:4]
    y, x = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=depth_samples.device),
        torch.arange(width, dtype=torch.float32, device=depth_samples.device),
        indexing="ij",
    )
    x = x.reshape(-1) * (source_width / width)
    y = y.reshape(-1) * (source_height / height)
    xyz = torch.stack((x, y, torch.ones_like(x)), dim=0).unsqueeze(0).repeat(batch, 1, 1)
    rotated = rotation @ xyz
    projected = rotated.unsqueeze(2).repeat(1, 1, depth_count, 1) * depth_samples.view(
        batch, 1, depth_count, height * width
    ) + translation.view(batch, 3, 1, 1)
    valid = projected[:, 2:] > 1e-2
    projected[:, 0:1][~valid] = source_width
    projected[:, 1:2][~valid] = source_height
    projected[:, 2:3][~valid] = 1
    xy = projected[:, :2] / projected[:, 2:3]
    valid = (
        valid
        & (xy[:, 0:1] >= 0)
        & (xy[:, 0:1] < source_width)
        & (xy[:, 1:2] >= 0)
        & (xy[:, 1:2] < source_height)
    )
    grid = torch.stack(
        (
            xy[:, 0] / ((source_width - 1) / 2.0) - 1.0,
            xy[:, 1] / ((source_height - 1) / 2.0) - 1.0,
        ),
        dim=3,
    )
    warped = F.grid_sample(
        source,
        grid.view(batch, depth_count * height, width, 2),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    return warped.view(batch, source.shape[1], depth_count, height, width), valid.view(
        batch, depth_count, height, width
    )


class CityGSMVSObjective(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        normalization = getattr(args, "citygsmvs_mono_depth_normalization", "none")
        if normalization not in ("none", "target_median"):
            raise ValueError("citygsmvs_mono_depth_normalization must be none or target_median")
        epsilon = getattr(args, "citygsmvs_mono_depth_eps", 1e-6)
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("citygsmvs_mono_depth_eps must be finite and positive")
        stop = getattr(args, "citygsmvs_mono_depth_stop", -1)
        if stop != -1 and stop <= args.citygsmvs_dpt_start:
            raise ValueError("citygsmvs_mono_depth_stop must be -1 or greater than dpt_start")
        self.cost_regularizer = DepthSplatFeatureReg(
            in_channels=1,
            num_depth_samples=args.citygsmvs_num_depth_samples,
            feature_dim=args.citygsmvs_feature_dim,
            base_channels=args.citygsmvs_cost_base_channels,
        )
        self.depth_weight = get_expon_lr_func(
            args.citygsmvs_depth_weight_init,
            args.citygsmvs_depth_weight_final,
            max_steps=args.citygsmvs_dpt_end,
        )

    @staticmethod
    def _valid_rendered_depth(package):
        depth = package["plane_depth"]
        valid = package.get("depth_valid")
        if valid is None:
            valid = torch.ones_like(depth, dtype=torch.bool)
        return valid & torch.isfinite(depth) & (depth > 1e-4)

    def _scale_loss(self, package, iteration):
        if self.args.citygsmvs_disable_scale_loss or iteration <= self.args.citygsmvs_scale_start:
            return package["plane_depth"].new_zeros(())
        visible = package["visibility_filter"]
        if visible is None or not visible.any():
            return package["plane_depth"].new_zeros(())
        visible = visible & torch.isfinite(package["scales"]).all(dim=-1)
        if not visible.any():
            return package["plane_depth"].new_zeros(())
        weight = 10.0 if iteration < 2 * self.args.citygsmvs_single_view_start else 4.0
        return weight * package["scales"][visible].sort(dim=-1).values[:, 0].mean()

    def _normal_loss(self, package, camera, iteration):
        if not single_view_active(self.args, iteration):
            return package["plane_depth"].new_zeros(())
        image = torch.clamp(camera.original_image / 255.0, 0.0, 1.0)
        weight = (1.0 - image_gradient_weight(image)).clamp(0, 1).detach().square()
        value = self.args.citygsmvs_single_view_weight * (
            weight * (package["depth_normal"] - package["rendered_normal"]).abs().sum(0)
        ).mean()
        # The source implementation computes this term inside torch.no_grad().
        # Keep that effective behaviour by default; the opt-in flag is an explicit
        # algorithmic correction rather than part of compatibility mode.
        return value if self.args.citygsmvs_enable_normal_grad else value.detach()

    def _mono_depth_loss(self, package, context, iteration):
        if (
            not mono_depth_active(self.args, iteration)
            or context.mono_inverse_depth is None
        ):
            return package["plane_depth"].new_zeros(())
        target = context.mono_inverse_depth.detach().clone()
        target[~torch.isfinite(target) | (target <= 0)] = 0
        if context.depth_mask is not None:
            target[~context.depth_mask] = 0
        valid = (target > 0) & self._valid_rendered_depth(package)
        if not valid.any():
            return package["plane_depth"].new_zeros(())
        rendered_inverse = package["plane_depth"][valid].reciprocal()
        error = torch.abs(rendered_inverse - target[valid]).mean()
        if getattr(self.args, "citygsmvs_mono_depth_normalization", "none") == "target_median":
            # Use all valid target pixels, independent of predicted coverage.
            # Both median and targets are fixed supervision, never optimized.
            reference = target[target > 0].median().detach()
            error = error / (reference + self.args.citygsmvs_mono_depth_eps)
        return self.depth_weight(iteration) * error

    def _multiview_loss(self, package, nearest_package, camera, context, iteration):
        if (
            not geometric_multiview_active(self.args, iteration)
            or nearest_package is None
            or context.ncc_camera is None
            or context.ncc_gray is None
        ):
            return package["plane_depth"].new_zeros(())
        nearest = context.ncc_camera
        height, width = package["plane_depth"].squeeze().shape
        y, x = torch.meshgrid(
            torch.arange(height, device=package["plane_depth"].device),
            torch.arange(width, device=package["plane_depth"].device),
            indexing="ij",
        )
        pixels = torch.stack((x, y), dim=-1).float()
        points = points_from_depth(camera, package["plane_depth"])
        points_nearest = points @ nearest.world_view_transform[:3, :3] + nearest.world_view_transform[3, :3]
        mapped_depth, depth_valid = sample_depth(nearest, nearest_package["plane_depth"], points_nearest)
        nearest_z = points_nearest[:, 2:3]
        nearest_projectable = (
            torch.isfinite(points_nearest).all(dim=-1)
            & torch.isfinite(nearest_z[:, 0])
            & (nearest_z[:, 0] > 0.1)
        )
        safe_nearest_z = torch.where(
            nearest_projectable[:, None], nearest_z, torch.ones_like(nearest_z)
        )
        points_nearest = points_nearest / safe_nearest_z
        points_nearest = points_nearest * mapped_depth[..., None]
        nearest_rotation = torch.as_tensor(nearest.R, device=points.device, dtype=points.dtype)
        nearest_translation = torch.as_tensor(nearest.T, device=points.device, dtype=points.dtype)
        points_world = (points_nearest - nearest_translation) @ nearest_rotation.transpose(-1, -2)
        points_reference = points_world @ camera.world_view_transform[:3, :3] + camera.world_view_transform[3, :3]
        reference_z = points_reference[:, 2]
        reference_projectable = (
            torch.isfinite(points_reference).all(dim=-1) & (reference_z > 0.1)
        )
        safe_reference_z = torch.where(
            reference_projectable, reference_z, torch.ones_like(reference_z)
        )
        reprojection = torch.stack(
            (
                points_reference[:, 0] * camera.Fx / safe_reference_z + camera.Cx,
                points_reference[:, 1] * camera.Fy / safe_reference_z + camera.Cy,
            ),
            dim=-1,
        )
        pixel_noise = torch.norm(reprojection - pixels.reshape_as(reprojection), dim=-1)

        if iteration < self.args.citygsmvs_multi_view_start * 1.2:
            half_patch, pixel_threshold = self.args.citygsmvs_patch_size + 4, 2.0
        elif iteration < self.args.citygsmvs_multi_view_start * 1.5:
            half_patch, pixel_threshold = self.args.citygsmvs_patch_size + 2, 1.0
        elif iteration < self.args.citygsmvs_multi_view_start * 2:
            half_patch, pixel_threshold = self.args.citygsmvs_patch_size, 1.0
        else:
            half_patch, pixel_threshold = self.args.citygsmvs_patch_size, 1.0
        sample_count = int(self.args.citygsmvs_ncc_samples)

        local_normal_all = package["rendered_normal"].permute(1, 2, 0).reshape(-1, 3)
        local_distance_all = package["rendered_distance"].reshape(-1)
        valid = (
            depth_valid
            & nearest_projectable
            & reference_projectable
            & self._valid_rendered_depth(package).reshape(-1)
            & torch.isfinite(mapped_depth)
            & (mapped_depth > 1e-4)
            & torch.isfinite(pixel_noise)
            & (pixel_noise < pixel_threshold)
            & torch.isfinite(local_normal_all).all(dim=-1)
            & torch.isfinite(local_distance_all)
            & (local_distance_all.abs() > 1e-6)
        )
        if not valid.any():
            return package["plane_depth"].new_zeros(())
        with torch.no_grad():
            # ``nonzero`` preserves the ascending row order produced by the
            # historical ``arange(...)[valid]`` expression without allocating
            # a full-resolution integer ramp.  Evaluate the detached
            # photometric weights only for the eventual sample rather than for
            # every pixel; unary exp is elementwise, so selected values and the
            # NumPy sampling trajectory are unchanged.
            indices = torch.nonzero(valid, as_tuple=False).flatten()
            if indices.numel() > sample_count:
                chosen = np.random.choice(indices.numel(), round(sample_count), replace=False)
                indices = indices[torch.as_tensor(chosen, device=indices.device)]
            selected_weights = torch.exp(-pixel_noise[indices]).detach()
            selected_pixels = pixels.reshape(-1, 2)[indices]
            offsets = patch_offsets(half_patch, selected_pixels.device)
            reference_patch_pixels = selected_pixels[:, None] + offsets.float()
            total_patch_size = (half_patch * 2 + 1) ** 2
            observer = getattr(self.args, "_runtime_timings", None)
            if observer is not None:
                observer.record(lncc_sample_count=indices.numel(),
                                lncc_patch_side=half_patch * 2 + 1)
            reference_grid = reference_patch_pixels.clone()
            reference_grid[:, :, 0] = 2 * reference_grid[:, :, 0] / (width - 1) - 1
            reference_grid[:, :, 1] = 2 * reference_grid[:, :, 1] / (height - 1) - 1
            reference_values = F.grid_sample(
                context.reference_gray.unsqueeze(1),
                reference_grid.view(1, -1, 1, 2),
                align_corners=True,
            ).reshape(-1, total_patch_size)
            ref_to_nearest_rotation = (
                nearest.world_view_transform[:3, :3].transpose(-1, -2)
                @ camera.world_view_transform[:3, :3]
            )
            ref_to_nearest_translation = (
                -ref_to_nearest_rotation @ camera.world_view_transform[3, :3]
                + nearest.world_view_transform[3, :3]
            )

        local_normal = local_normal_all[indices]
        local_distance = local_distance_all[indices]
        homography = ref_to_nearest_rotation[None] - torch.matmul(
            ref_to_nearest_translation[None, :, None].expand(local_distance.shape[0], 3, 1),
            local_normal[:, None, :],
        ) / local_distance[:, None, None]
        homography = nearest.get_k()[None] @ homography @ camera.get_inv_k()
        grid = patch_warp(homography, reference_patch_pixels)
        grid[:, :, 0] = 2 * grid[:, :, 0] / (width - 1) - 1
        grid[:, :, 1] = 2 * grid[:, :, 1] / (height - 1) - 1
        nearest_values = F.grid_sample(
            context.ncc_gray[None], grid.reshape(1, -1, 1, 2), align_corners=True
        ).reshape(-1, total_patch_size)
        ncc, ncc_mask = lncc(reference_values, nearest_values)
        accepted = (
            ncc_mask.reshape(-1)
            & torch.isfinite(ncc.reshape(-1))
            & torch.isfinite(selected_weights)
        )
        if not accepted.any():
            return package["plane_depth"].new_zeros(())
        value = self.args.citygsmvs_ncc_weight * (ncc.reshape(-1) * selected_weights)[accepted].mean()
        if observer is not None:
            observer.watch_lncc_backward(value, local_normal, local_distance)
        return value

    def _build_cost_volume(self, camera, source_camera, top_depths, reference_feature, source_feature):
        height, width = top_depths.shape[1:]
        device = top_depths.device
        reference = F.interpolate(
            reference_feature.permute(2, 0, 1).unsqueeze(0).to(
                device=device, dtype=torch.float32, non_blocking=True
            ),
            size=(height, width),
            mode="bilinear",
        )
        source = F.interpolate(
            source_feature.permute(2, 0, 1).unsqueeze(0).to(
                device=device, dtype=torch.float32, non_blocking=True
            ),
            size=(height, width),
            mode="bilinear",
        )
        reference = torch.nan_to_num(reference)
        source = torch.nan_to_num(source)
        with torch.no_grad():
            candidate_valid = torch.isfinite(top_depths) & (top_depths > 1e-4)
            sortable = torch.where(
                candidate_valid,
                top_depths,
                torch.full_like(top_depths, torch.inf),
            )
            depth_samples = torch.sort(sortable, dim=0).values
            sorted_valid = torch.isfinite(depth_samples)
            first_valid = torch.where(
                sorted_valid[0], depth_samples[0], torch.ones_like(depth_samples[0])
            )
            depth_samples = torch.where(
                sorted_valid,
                depth_samples,
                first_valid.unsqueeze(0),
            ).contiguous()
            count = depth_samples.shape[0]
            reference_projection = camera_projection(camera, width, height, top_depths.device).unsqueeze(0)
            source_projection = camera_projection(source_camera, width, height, top_depths.device).unsqueeze(0)
            warped, valid = warp_features(
                source.float(), source_projection.float(), reference_projection.float(), depth_samples.unsqueeze(0)
            )
            warped = warped[0].permute(1, 0, 2, 3)
            valid = valid[0] & sorted_valid
            similarity = F.cosine_similarity(reference.float().expand(count, -1, -1, -1), warped, dim=1)
            similarity = torch.where(valid, torch.nan_to_num(similarity), torch.zeros_like(similarity))
            depth_mask = valid.any(dim=0)
            temperature = 0.05
            masked_similarity = (similarity / temperature).masked_fill(~valid, -1e4)
            depth_before = torch.sum(
                F.softmax(masked_similarity, dim=0) * depth_samples,
                dim=0,
                keepdim=True,
            )
        _, refined = self.cost_regularizer(
            similarity.unsqueeze(0).unsqueeze(0),
            reference,
            depth_samples.unsqueeze(0),
            valid_depth_samples=valid.unsqueeze(0),
        )
        coarse = torch.sum(F.softmax(masked_similarity, dim=0) * depth_samples, dim=0)
        return coarse, refined, depth_before, depth_mask

    def refined_depth_for_pruning(self, camera, context, top_depths):
        """Infer a finite MVS depth target for an importance sweep.

        This deliberately bypasses ``cost_volume_active``: pruning may run at
        or after the point where the training loss window has closed (30K in
        the standard schedules). The caller owns ``inference_mode`` and
        temporarily switches the regularizer to evaluation mode for the
        complete sweep.
        """
        if top_depths is None:
            raise ValueError("Depth-importance pruning requires top-k depths.")
        if (
            context.cost_camera is None
            or context.reference_feature is None
            or context.source_feature is None
        ):
            raise RuntimeError(
                f"Incomplete MVS pruning context for '{context.reference_name}'."
            )
        _, refined, _, valid_cost = self._build_cost_volume(
            camera,
            context.cost_camera,
            top_depths,
            context.reference_feature,
            context.source_feature,
        )
        valid = (
            valid_cost.unsqueeze(0)
            & torch.isfinite(refined)
            & (refined > 1e-4)
        )
        return torch.where(valid, refined, torch.zeros_like(refined)), valid

    def _cost_volume_loss(self, package, camera, context, iteration):
        zero = package["plane_depth"].new_zeros(())
        if (
            not cost_volume_active(self.args, iteration)
            or package["top_depths"] is None
            or context.cost_camera is None
            or context.reference_feature is None
        ):
            return zero, None
        _, refined, _, valid_cost = self._build_cost_volume(
            camera,
            context.cost_camera,
            package["top_depths"].detach(),
            context.reference_feature,
            context.source_feature,
        )
        loss = zero
        if context.mono_inverse_depth is not None:
            mono = context.mono_inverse_depth.clone()
            mono[~torch.isfinite(mono) | (mono <= 0)] = 0
            if context.depth_mask is not None:
                mono[~context.depth_mask] = 0
            valid = valid_cost[None] & (mono > 0) & torch.isfinite(refined) & (refined > 1e-4)
            if valid.any():
                ground_truth_depth = mono[valid].reciprocal()
                loss = loss + 0.1 * torch.abs(ground_truth_depth - refined[valid]).mean()
                image = camera.original_image.unsqueeze(0) / 255.0
                loss = loss + 0.5 * smoothness_loss(refined.unsqueeze(0), image)
        return loss, refined

    def _refined_depth_consistency(self, package, context, refined, iteration):
        if refined is None or not refined_depth_supervision_active(self.args, iteration):
            return package["plane_depth"].new_zeros(())
        valid = (
            self._valid_rendered_depth(package)
            & torch.isfinite(refined)
            & (refined > 1e-4)
        )
        if context.depth_mask is not None:
            valid = valid & context.depth_mask
        if valid.sum() <= 1:
            return package["plane_depth"].new_zeros(())
        rendered_inverse = package["plane_depth"][valid].reciprocal()
        target_inverse = refined[valid].reciprocal().detach()
        correlation = pearson_corrcoef(rendered_inverse, target_inverse)
        value = (1.0 - correlation) * 0.5 * self.depth_weight(iteration)
        return value if torch.isfinite(value) else rendered_inverse.new_zeros(())

    def forward(
        self,
        rgb_loss,
        package,
        nearest_package,
        camera,
        context,
        iteration,
        auxiliary_multiplier=1.0,
        return_refined_depth=False,
    ):
        loss = rgb_loss + self._scale_loss(package, iteration)
        if auxiliary_multiplier <= 0:
            scaled_loss = loss * self.args.lr_scale_loss
            return (scaled_loss, None) if return_refined_depth else scaled_loss

        auxiliary_loss = self._normal_loss(package, camera, iteration)
        auxiliary_loss = auxiliary_loss + self._mono_depth_loss(package, context, iteration)
        with cuda_timing(self.args, "lncc_forward",
                         enabled=geometric_multiview_active(self.args, iteration)):
            multiview_loss = self._multiview_loss(
                package, nearest_package, camera, context, iteration
            )
        auxiliary_loss = auxiliary_loss + multiview_loss
        cost_loss, refined = self._cost_volume_loss(package, camera, context, iteration)
        auxiliary_loss = (
            auxiliary_loss
            + cost_loss
            + self._refined_depth_consistency(package, context, refined, iteration)
        )
        loss = loss + auxiliary_multiplier * auxiliary_loss
        scaled_loss = loss * self.args.lr_scale_loss
        if return_refined_depth:
            # Return the exact raw cost-regularizer output produced by this
            # training forward. Runtime owns the optional detached CPU cache.
            return scaled_loss, refined
        return scaled_loss

"""Geometry rasterization adapters for the gsplat renderer used by CLM-GS."""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint
from clm_kernels import (
    rasterize_depth_importance,
    rasterize_top_contributor_depths,
)
from gsplat import rasterize_to_pixels

from .geometry import camera_rays, normal_from_depth, quaternion_to_matrix


def minimal_auxiliary_package(scales, radii):
    """Package sufficient for the early CityGSMVS scale regularizer."""
    return {
        "rendered_normal": None,
        "rendered_alpha": None,
        "rendered_distance": None,
        "plane_depth": scales.new_zeros(()),
        "depth_valid": torch.zeros((), dtype=torch.bool, device=scales.device),
        "depth_normal": None,
        "visibility_filter": radii.squeeze(0) > 0,
        "scales": scales,
        "top_depths": None,
    }


GEOMETRY_CHUNK_SIZE = 262144


def _gaussian_geometry_chunk(means3d, scales, rotations, view, camera_center):
    """Original plane formula, evaluated on a bounded number of rows."""
    rotation_matrices = quaternion_to_matrix(rotations)
    smallest_axis = scales.argmin(dim=-1)[..., None, None].expand(-1, 3, 1)
    normal_world = rotation_matrices.gather(2, smallest_axis).squeeze(2)
    towards_camera = camera_center - means3d
    sign = torch.where((normal_world * towards_camera).sum(-1, keepdim=True) < 0, -1.0, 1.0)
    normal_world = normal_world * sign
    normal_camera = normal_world @ view[:3, :3]
    points_camera = means3d @ view[:3, :3] + view[3, :3]
    distance = torch.abs((normal_camera * points_camera).sum(-1, keepdim=True))
    return torch.cat((normal_camera, torch.ones_like(distance), distance), dim=-1)


def gaussian_geometry(means3d, scales, rotations, camera, *, chunk_size=GEOMETRY_CHUNK_SIZE):
    """Return the unchanged five-channel planes with bounded intermediates.

    The old all-at-once path held an N x 3 x 3 rotation matrix plus its
    autograd intermediates for millions of Gaussians. Chunking alone does
    not bound the saved backward tensors, so differentiable chunks also
    use activation checkpointing. Only this deterministic plane formula
    is recomputed; rasterization and random patch sampling run once.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("geometry chunk_size must be a positive integer")
    view = camera.world_view_transform
    camera_center = torch.inverse(view.transpose(0, 1))[:3, 3]
    count = means3d.shape[0]
    if count <= chunk_size:
        return _gaussian_geometry_chunk(means3d, scales, rotations, view, camera_center)

    needs_grad = torch.is_grad_enabled() and any(
        value.requires_grad for value in (means3d, scales, rotations, view)
    )
    if not needs_grad:
        # No list + cat: the source view needs just one final N x 5 buffer.
        result = means3d.new_empty((count, 5))
        for start in range(0, count, chunk_size):
            end = min(start + chunk_size, count)
            result[start:end] = _gaussian_geometry_chunk(
                means3d[start:end], scales[start:end], rotations[start:end], view, camera_center
            )
        return result

    chunks = []
    for start in range(0, count, chunk_size):
        end = min(start + chunk_size, count)
        chunks.append(checkpoint(
            _gaussian_geometry_chunk,
            means3d[start:end], scales[start:end], rotations[start:end], view, camera_center,
            use_reentrant=False,
            preserve_rng_state=False,  # The plane formula contains no random operations.
        ))
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def top_contributor_depths(
    means2d,
    conics,
    opacities,
    depths,
    isect_offsets,
    flatten_ids,
    image_width,
    image_height,
    tile_size,
    top_k=8,
):
    """Recover per-pixel top-k depths ranked by gsplat's ``alpha * T`` weight.

    Candidate selection is fused into a CUDA tile traversal. Each pixel keeps
    only ``top_k`` weights and depths in registers, so memory is O(KHW) rather
    than O(number of Gaussian-pixel contributors).
    """
    if means2d.shape[0] != 1:
        raise ValueError("CityGSMVS top-depth rendering expects one camera per microbatch")
    return rasterize_top_contributor_depths(
        means2d.contiguous(),
        conics.contiguous(),
        opacities.contiguous(),
        depths.contiguous(),
        isect_offsets.contiguous(),
        flatten_ids.contiguous(),
        image_width,
        image_height,
        tile_size,
        top_k,
    )[0]


@torch.no_grad()
def depth_importance(
    means2d,
    conics,
    opacities,
    depths,
    isect_offsets,
    flatten_ids,
    refined_depth,
    image_width,
    image_height,
    tile_size,
    focal_x,
    focal_y,
    baseline,
    sigma_pixel_scale=1.0,
    radius_pixel_scale=7.0,
):
    """Accumulate the reference ``alpha*T`` MVS-depth score per local row."""
    if means2d.shape[0] != 1:
        raise ValueError("Depth-importance pruning expects one camera per sweep step")
    if refined_depth.ndim == 2:
        refined_depth = refined_depth.unsqueeze(0)
    return rasterize_depth_importance(
        means2d.contiguous(),
        conics.contiguous(),
        opacities.contiguous(),
        depths.contiguous(),
        isect_offsets.contiguous(),
        flatten_ids.contiguous(),
        refined_depth.to(dtype=torch.float32).contiguous(),
        image_width,
        image_height,
        tile_size,
        focal_x,
        focal_y,
        baseline,
        sigma_pixel_scale,
        radius_pixel_scale,
    )


def render_auxiliary_maps(
    means3d,
    scales,
    rotations,
    opacities,
    camera,
    means2d,
    radii,
    depths,
    conics,
    isect_offsets,
    flatten_ids,
    image_width,
    image_height,
    tile_size,
    *,
    render_top_depths=False,
    top_k=8,
):
    """Rasterize CityGSMVS plane maps using the existing gsplat intersections."""
    geometry = gaussian_geometry(means3d, scales, rotations, camera).unsqueeze(0)
    backgrounds = torch.zeros((1, 5), device=means3d.device, dtype=means3d.dtype)
    all_map, _ = rasterize_to_pixels(
        means2d=means2d,
        conics=conics,
        colors=geometry,
        opacities=opacities,
        image_width=image_width,
        image_height=image_height,
        tile_size=tile_size,
        isect_offsets=isect_offsets,
        flatten_ids=flatten_ids,
        backgrounds=backgrounds,
    )
    all_map = all_map[0].permute(2, 0, 1).contiguous()
    rendered_normal = all_map[:3]
    rendered_alpha = all_map[3:4]
    rendered_distance = all_map[4:5]
    rays = camera_rays(camera, device=all_map.device, dtype=all_map.dtype).permute(2, 0, 1)
    denominator = -((rendered_normal * rays).sum(0, keepdim=True))
    depth_valid = (
        torch.isfinite(rendered_distance)
        & torch.isfinite(denominator)
        & (rendered_alpha > 1e-4)
        & (rendered_distance > 0)
        & (denominator.abs() > 1e-6)
    )
    safe_denominator = torch.where(depth_valid, denominator, torch.ones_like(denominator))
    candidate_depth = rendered_distance / safe_denominator
    depth_valid = depth_valid & torch.isfinite(candidate_depth) & (candidate_depth > 1e-4)
    # Replacing the denominator before division is important: masking an inf
    # afterwards still produces NaN gradients for reciprocal/division ops.
    plane_depth = torch.where(depth_valid, candidate_depth, torch.zeros_like(candidate_depth))
    depth_normal = normal_from_depth(camera, plane_depth) * rendered_alpha.detach()
    candidates = None
    if render_top_depths:
        candidates = top_contributor_depths(
            means2d,
            conics,
            opacities,
            depths,
            isect_offsets,
            flatten_ids,
            image_width,
            image_height,
            tile_size,
            top_k,
        )
    return {
        "rendered_normal": rendered_normal,
        "rendered_alpha": rendered_alpha,
        "rendered_distance": rendered_distance,
        "plane_depth": plane_depth,
        "depth_valid": depth_valid.detach(),
        "depth_normal": depth_normal,
        "visibility_filter": radii.squeeze(0) > 0,
        "scales": scales,
        "top_depths": candidates,
    }

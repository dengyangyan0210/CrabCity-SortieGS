"""Geometry and image operators used by the CityGSMVS objective.

The formulas intentionally mirror the operators in the original CityGSMVS
training code.  They are kept independent of the Gaussian storage strategy so
the same objective can run with no-offload, naive-offload, and CLM-offload.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    """Convert normalized (w, x, y, z) quaternions to rotation matrices."""
    q = F.normalize(quaternions, p=2, dim=-1)
    w, x, y, z = q.unbind(-1)
    two_s = 2.0
    return torch.stack(
        (
            1 - two_s * (y * y + z * z),
            two_s * (x * y - z * w),
            two_s * (x * z + y * w),
            two_s * (x * y + z * w),
            1 - two_s * (x * x + z * z),
            two_s * (y * z - x * w),
            two_s * (x * z - y * w),
            two_s * (y * z + x * w),
            1 - two_s * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def camera_rays(camera, *, device=None, dtype=torch.float32) -> torch.Tensor:
    """Return unnormalised camera-space rays with shape ``[H, W, 3]``."""
    device = device or camera.world_view_transform.device
    y, x = torch.meshgrid(
        torch.arange(camera.image_height, device=device, dtype=dtype),
        torch.arange(camera.image_width, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack(
        ((x - camera.Cx) / camera.Fx, (y - camera.Cy) / camera.Fy, torch.ones_like(x)),
        dim=-1,
    )


def points_from_depth(camera, depth: torch.Tensor) -> torch.Tensor:
    """Back-project a depth map and transform the points to world space."""
    depth_2d = depth.squeeze()
    points_cam = (camera_rays(camera, device=depth.device, dtype=depth.dtype) * depth_2d[..., None]).reshape(-1, 3)
    rotation = torch.as_tensor(camera.R, device=depth.device, dtype=depth.dtype)
    translation = torch.as_tensor(camera.T, device=depth.device, dtype=depth.dtype)
    return (points_cam - translation) @ rotation.transpose(-1, -2)


def sample_depth(camera, depth: torch.Tensor, points_camera: torch.Tensor):
    """Sample ``depth`` at projected camera-space points (CityGSMVS convention)."""
    height, width = camera.image_height, camera.image_width
    z = points_camera[:, 2]
    projectable = torch.isfinite(points_camera).all(dim=-1) & (z > 0.1)
    safe_z = torch.where(projectable, z, torch.ones_like(z))
    uv = torch.stack(
        (
            points_camera[:, 0] * camera.Fx / safe_z + camera.Cx,
            points_camera[:, 1] * camera.Fy / safe_z + camera.Cy,
        ),
        dim=-1,
    )
    valid = (
        projectable
        & torch.isfinite(uv).all(dim=-1)
        & (uv[:, 0] > 0)
        & (uv[:, 0] < width)
        & (uv[:, 1] > 0)
        & (uv[:, 1] < height)
    )
    grid = uv.clone()
    grid[:, 0] = grid[:, 0] / ((width - 1) / 2.0) - 1.0
    grid[:, 1] = grid[:, 1] / ((height - 1) / 2.0) - 1.0
    sampled = F.grid_sample(
        depth.reshape(1, 1, height, width),
        grid.reshape(1, -1, 1, 2),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )[0, 0, :, 0]
    return sampled, valid


def normal_from_depth(camera, depth: torch.Tensor) -> torch.Tensor:
    """Compute central-difference camera-space normals from a depth map."""
    xyz = camera_rays(camera, device=depth.device, dtype=depth.dtype) * depth.squeeze()[..., None]
    bottom = xyz[2:, 1:-1]
    top = xyz[:-2, 1:-1]
    right = xyz[1:-1, 2:]
    left = xyz[1:-1, :-2]
    normal = torch.cross(right - left, top - bottom, dim=-1)
    normal = F.normalize(normal, p=2, dim=-1)
    return F.pad(normal.permute(2, 0, 1), (1, 1, 1, 1), mode="constant")


def image_gradient_weight(image: torch.Tensor) -> torch.Tensor:
    """Return the normalized central-difference edge map used by CityGSMVS."""
    bottom = image[:, 2:, 1:-1]
    top = image[:, :-2, 1:-1]
    right = image[:, 1:-1, 2:]
    left = image[:, 1:-1, :-2]
    grad_x = torch.mean(torch.abs(right - left), 0, keepdim=True)
    grad_y = torch.mean(torch.abs(top - bottom), 0, keepdim=True)
    grad = torch.cat((grad_x, grad_y), dim=0).amax(dim=0)
    grad = (grad - grad.min()) / (grad.max() - grad.min()).clamp_min(1e-8)
    return F.pad(grad[None, None], (1, 1, 1, 1), mode="constant", value=1.0).squeeze()


def patch_offsets(half_size: int, device) -> torch.Tensor:
    offsets = torch.arange(-half_size, half_size + 1, device=device)
    # This order matches the original implementation.
    return torch.stack(torch.meshgrid(offsets, offsets, indexing="xy")[::-1], dim=-1).view(1, -1, 2)


def patch_warp(homography: torch.Tensor, uv: torch.Tensor) -> torch.Tensor:
    batch, points = uv.shape[:2]
    ones = torch.ones((batch, points, 1), device=uv.device, dtype=uv.dtype)
    homogeneous_uv = torch.cat((uv, ones), dim=-1)
    projected = torch.einsum("bik,bpk->bpi", homography.reshape(batch, 3, 3), homogeneous_uv)
    denominator = projected[..., 2:]
    usable = torch.isfinite(denominator) & (denominator.abs() > 1e-8)
    safe_denominator = torch.where(usable, denominator, torch.ones_like(denominator))
    warped = projected[..., :2] / safe_denominator
    return torch.where(usable.expand_as(warped), warped, torch.full_like(warped, 1e6))


def lncc(reference: torch.Tensor, neighbour: torch.Tensor):
    """Local normalized cross correlation used by the plane-induced NCC loss."""
    batch, total_patch_size = neighbour.shape
    patch_size = int(total_patch_size**0.5)
    ref_neighbour = (reference * neighbour).view(batch, 1, patch_size, patch_size)
    reference = reference.view(batch, 1, patch_size, patch_size)
    neighbour = neighbour.view(batch, 1, patch_size, patch_size)
    kernel = torch.ones(1, 1, patch_size, patch_size, device=reference.device, dtype=reference.dtype)
    def centre_sum(value):
        # The historical code padded the convolution to an SxS output and
        # retained only its centre.  At that centre the SxS kernel covers the
        # complete SxS patch, so a valid convolution produces the identical
        # scalar directly.  This avoids materialising five [N, 1, S, S]
        # tensors for the 102,400-patch Residence fidelity configuration.
        return F.conv2d(value, kernel, padding=0).reshape(batch, 1)

    ref_sum = centre_sum(reference)
    neighbour_sum = centre_sum(neighbour)
    ref2_sum = centre_sum(reference.square())
    neighbour2_sum = centre_sum(neighbour.square())
    cross_sum = centre_sum(ref_neighbour)
    ref_avg = ref_sum / total_patch_size
    neighbour_avg = neighbour_sum / total_patch_size
    cross = cross_sum - neighbour_avg * ref_sum
    ref_var = ref2_sum - ref_avg * ref_sum
    neighbour_var = neighbour2_sum - neighbour_avg * neighbour_sum
    ncc = 1.0 - cross.square() / (ref_var * neighbour_var + 1e-8)
    ncc = ncc.clamp(0.0, 2.0).mean(dim=1, keepdim=True)
    return ncc, ncc < 0.9


def gradient_x(image: torch.Tensor) -> torch.Tensor:
    return image[:, :, :, :-1] - image[:, :, :, 1:]


def gradient_y(image: torch.Tensor) -> torch.Tensor:
    return image[:, :, :-1, :] - image[:, :, 1:, :]


def smoothness_loss(depth: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    depth_grad_x, depth_grad_y = gradient_x(depth), gradient_y(depth)
    image_grad_x, image_grad_y = gradient_x(image), gradient_y(image)
    weight_x = torch.exp(-torch.mean(torch.abs(image_grad_x), 1, keepdim=True))
    weight_y = torch.exp(-torch.mean(torch.abs(image_grad_y), 1, keepdim=True))
    return (torch.abs(depth_grad_x * weight_x).mean() + torch.abs(depth_grad_y * weight_y).mean())


def pearson_corrcoef(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Scalar Pearson correlation without depending on torchmetrics."""
    x_centered = x - x.mean()
    y_centered = y - y.mean()
    denominator = torch.sqrt(x_centered.square().sum() * y_centered.square().sum())
    # Match torchmetrics' undefined constant-input behaviour. The objective
    # explicitly drops non-finite Pearson terms, as the source code does.
    return (x_centered * y_centered).sum() / denominator

#
# Copyright (C) 2023, Inria GRAPHDECO research group
# Copyright (C) 2025, New York University
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE file.
#
# Original 3D Gaussian Splatting code from:
# https://github.com/graphdeco-inria/gaussian-splatting
#
# CLM-GS modifications by NYU Systems Group
# https://github.com/nyu-systems/CLM-GS
#

import torch
from torch import nn
import numpy as np
from utils.graphics_utils import getWorld2View2, getProjectionMatrixFromIntrinsics
from utils.general_utils import get_args, get_log_file
import utils.general_utils as utils
import time
import math

SPACE_SORT_KEY_DIM = -1


def set_space_sort_key_dim(dim):
    global SPACE_SORT_KEY_DIM
    # import pdb; pdb.set_trace()
    SPACE_SORT_KEY_DIM = dim


def get_space_sort_key_dim():
    global SPACE_SORT_KEY_DIM
    if SPACE_SORT_KEY_DIM == -1:
        raise ValueError(
            "SPACE_SORT_KEY_DIM is not set. Please set it using set_space_sort_key_dim(dim)."
        )
    return SPACE_SORT_KEY_DIM


class Camera(nn.Module):
    def __init__(
        self,
        colmap_id,
        R,
        T,
        FoVx,
        FoVy,
        image,
        gt_alpha_mask,
        image_name,
        uid,
        fx=None,
        fy=None,
        cx=None,
        cy=None,
        image_path=None,
        depth_params=None,
        trans=np.array([0.0, 0.0, 0.0]),
        scale=1.0,
        offload=False,
    ):
        super(Camera, self).__init__()

        self.uid = uid
        self.dataset_uid = uid
        self.colmap_id = colmap_id
        self.R = R
        self.T = T
        self.FoVx = FoVx
        self.FoVy = FoVy
        self.image_name = image_name
        self.image_path = image_path
        self.depth_params = depth_params
        self.device = "cpu" if offload else "cuda"

        args = get_args()
        log_file = get_log_file()

        if args.time_image_loading:
            start_time = time.time()

        # Single GPU mode - always load
        # load to cpu
        self.original_image_backup = image.contiguous()
        self.image_width = self.original_image_backup.shape[2]
        self.image_height = self.original_image_backup.shape[1]
        # Dataset readers have already scaled COLMAP intrinsics to the input
        # RGB resolution. Raw decoding can crop the right/bottom edges, which
        # does not shift or rescale the principal point.
        self.native_Fx, self.native_Fy = fx, fy
        self.native_Cx, self.native_Cy = cx, cy
        # Old saved namespaces do not have the mode field; reproduce their K.
        # Fresh runs receive the parser's explicit default of "colmap".
        self.camera_intrinsics_mode = getattr(args, "camera_intrinsics_mode", "centered")
        if self.camera_intrinsics_mode not in ("colmap", "centered"):
            raise ValueError("camera_intrinsics_mode must be colmap or centered")
        self.Fx = self.image_width / (2 * math.tan(self.FoVx * 0.5))
        self.Fy = self.image_height / (2 * math.tan(self.FoVy * 0.5))
        self.Cx = self.image_width / 2.0
        self.Cy = self.image_height / 2.0
        if self.camera_intrinsics_mode == "colmap":
            self.Fx = float(fx) if fx is not None else self.Fx
            self.Fy = float(fy) if fy is not None else self.Fy
            self.Cx = float(cx) if cx is not None else self.Cx
            self.Cy = float(cy) if cy is not None else self.Cy
        if (not all(math.isfinite(v) for v in (self.Fx, self.Fy, self.Cx, self.Cy))
                or self.Fx <= 0 or self.Fy <= 0):
            raise ValueError(f"Invalid camera intrinsics for {image_name}")
        self.FoVx = 2 * math.atan(self.image_width / (2 * self.Fx))
        self.FoVy = 2 * math.atan(self.image_height / (2 * self.Fy))
        self.ncc_scale = 1.0
        self.monodepthmap = None
        self.depth_mask = None
        self.depth_reliable = True

        if args.time_image_loading:
            log_file.write(f"Image processing in {time.time() - start_time} seconds\n")

        self.zfar = 100.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        self.world_view_transform = (
            torch.tensor(getWorld2View2(R, T, trans, scale))
            .transpose(0, 1)
            .to(self.device)
        )
        self.world_view_transform_backup = self.world_view_transform.clone().detach()
        self.projection_matrix = (
            getProjectionMatrixFromIntrinsics(
                self.znear, self.zfar, self.Fx, self.Fy, self.Cx, self.Cy,
                self.image_width, self.image_height,
            )
            .transpose(0, 1)
            .to(self.device)
        )
        self.full_proj_transform = (
            self.world_view_transform.unsqueeze(0).bmm(
                self.projection_matrix.unsqueeze(0)
            )
        ).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
        self.camera_center_cpu = self.camera_center.cpu().tolist()  # [x,y,z]

        # self.K = self.create_k_on_gpu()

    def create_k_on_gpu(self):
        # Set up rasterization configuration
        image_width = int(self.image_width)
        image_height = int(self.image_height)
        K = torch.tensor(
            [
                [self.Fx, 0, self.Cx],
                [0, self.Fy, self.Cy],
                [0, 0, 1],
            ],
            device="cuda",
        )
        return K

    def get_camera2world(self):
        return self.world_view_transform_backup.t().inverse()

    def get_calib_matrix_nerf(self, scale=1.0):
        intrinsic = torch.tensor(
            [[self.Fx / scale, 0, self.Cx / scale], [0, self.Fy / scale, self.Cy / scale], [0, 0, 1]],
            dtype=torch.float32,
        )
        return intrinsic, self.world_view_transform.transpose(0, 1).contiguous()

    def get_rays(self, scale=1.0):
        width, height = int(self.image_width / scale), int(self.image_height / scale)
        x, y = torch.meshgrid(
            torch.arange(width, device=self.world_view_transform.device),
            torch.arange(height, device=self.world_view_transform.device),
            indexing="xy",
        )
        return torch.stack(
            ((x - self.Cx / scale) / self.Fx * scale, (y - self.Cy / scale) / self.Fy * scale, torch.ones_like(x)),
            dim=-1,
        ).float()

    def get_k(self, scale=1.0):
        return torch.tensor(
            [[self.Fx / scale, 0, self.Cx / scale], [0, self.Fy / scale, self.Cy / scale], [0, 0, 1]],
            device=self.world_view_transform.device,
            dtype=torch.float32,
        )

    def get_inv_k(self, scale=1.0):
        return torch.tensor(
            [[scale / self.Fx, 0, -self.Cx / self.Fx], [0, scale / self.Fy, -self.Cy / self.Fy], [0, 0, 1]],
            device=self.world_view_transform.device,
            dtype=torch.float32,
        )

    def update(self, dx, dy, dz):
        # Update the position of this camera pose. TODO: support updating rotation of camera pose.
        with torch.no_grad():
            c2w = self.get_camera2world()
            c2w[0, 3] += dx
            c2w[1, 3] += dy
            c2w[2, 3] += dz

            t_prime = c2w[:3, 3]
            self.T = (-c2w[:3, :3].t() @ t_prime).cpu().numpy()
            # import pdb; pdb.set_trace()

            self.world_view_transform = (
                torch.tensor(getWorld2View2(self.R, self.T, self.trans, self.scale))
                .transpose(0, 1)
                .to(self.device)
            )
            self.projection_matrix = (
                getProjectionMatrixFromIntrinsics(
                    self.znear, self.zfar, self.Fx, self.Fy, self.Cx, self.Cy,
                    self.image_width, self.image_height,
                )
                .transpose(0, 1)
                .to(self.device)
            )
            self.full_proj_transform = (
                self.world_view_transform.unsqueeze(0).bmm(
                    self.projection_matrix.unsqueeze(0)
                )
            ).squeeze(0)
            self.camera_center = self.world_view_transform.inverse()[3, :3]


class MiniCam:
    def __init__(
        self,
        width,
        height,
        fovy,
        fovx,
        znear,
        zfar,
        world_view_transform,
        full_proj_transform,
    ):
        self.image_width = width
        self.image_height = height
        self.FoVy = fovy
        self.FoVx = fovx
        self.znear = znear
        self.zfar = zfar
        self.world_view_transform = world_view_transform
        self.full_proj_transform = full_proj_transform
        view_inv = torch.inverse(self.world_view_transform)
        self.camera_center = view_inv[3][:3]

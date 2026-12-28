import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
from utils.system_utils import mkdir_p
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from plyfile import PlyData, PlyElement
from utils.graphics_utils import BasicPointCloud
import utils.general_utils as utils
from optimizer import UnifiedAdam
import numba.cuda

from strategies.base_gaussian_model import BaseGaussianModel


_CHECKPOINT_OPTIMIZER_FORMAT = "clm_unified_adam_v1"


def _clone_checkpoint_value_to_cpu(value, *, copy_cpu_tensors=True):
    """Detach tensors, compact views, and optionally borrow compact CPU storage.

    Borrowing is only safe for a synchronous save after all optimizer work has
    finished. It avoids duplicating the two large CPU Adam moment tensors.
    """
    if torch.is_tensor(value):
        value = value.detach()
        # In particular, do not serialize a small view into the very large CLM
        # preallocation buffer: torch.save preserves the complete backing storage.
        if value.device.type != "cpu":
            return value.cpu()
        compact = (value.is_contiguous() and value.storage_offset() == 0
                   and value.untyped_storage().nbytes() == value.numel() * value.element_size())
        if not copy_cpu_tensors and compact:
            return value
        return value.clone(memory_format=torch.contiguous_format)
    if isinstance(value, dict):
        return {
            key: _clone_checkpoint_value_to_cpu(item, copy_cpu_tensors=copy_cpu_tensors)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_clone_checkpoint_value_to_cpu(item, copy_cpu_tensors=copy_cpu_tensors) for item in value]
    if isinstance(value, tuple):
        return tuple(_clone_checkpoint_value_to_cpu(item, copy_cpu_tensors=copy_cpu_tensors) for item in value)
    return value


class GaussianModelCLMOffload(BaseGaussianModel):
    """Gaussian model for xyzosr offload mode - xyz/opacity/scaling/rotation on GPU, features in CPU pinned memory"""

    def _get_device(self):
        return "cuda"

    @torch.no_grad()
    def capture(self, *, copy_cpu_tensors=True):
        """Capture CLM state; synchronous disk saves may borrow CPU Adam storage."""
        def capture_value(value):
            return _clone_checkpoint_value_to_cpu(value, copy_cpu_tensors=copy_cpu_tensors)

        optimizer_state = None
        if self.optimizer is not None:
            optimizer_state = capture_value(
                {
                    "format": _CHECKPOINT_OPTIMIZER_FORMAT,
                    "gpu_adam": self.optimizer.gpu_adam.state_dict(),
                    "cpu_adam": self.optimizer.cpu_adam.state_dict(),
                    # FusedCPUAdam keeps the per-column rates outside its
                    # ordinary Optimizer state_dict.
                    "columns_lr": self.optimizer.cpu_adam.columns_lr,
                    "reference_densification_stats": {
                        "format_version": 1,
                        "enabled": bool(
                            getattr(
                                self.args,
                                "flat_reference_densification_statistics",
                                False,
                            )
                        ),
                        "opacity_accum": self.opacity_accum,
                        "opacity_denom": self.opacity_denom,
                    },
                }
            )

        return (
            self.active_sh_degree,
            capture_value(self._xyz),
            capture_value(self._features_dc),
            capture_value(self._features_rest),
            capture_value(self._scaling),
            capture_value(self._rotation),
            capture_value(self._opacity),
            capture_value(self.max_radii2D),
            capture_value(self.xyz_gradient_accum),
            capture_value(self.denom),
            optimizer_state,
            self.spatial_lr_scale,
        )

    @torch.no_grad()
    def restore(self, model_args, training_args):
        """Restore CLM parameters and both halves of UnifiedAdam."""
        if not isinstance(model_args, (tuple, list)) or len(model_args) != 12:
            raise ValueError(
                "Invalid CLM checkpoint: expected the 12-field Gaussian checkpoint tuple"
            )

        (
            active_sh_degree,
            xyz,
            features_dc,
            features_rest,
            scaling,
            rotation,
            opacity,
            max_radii2D,
            xyz_gradient_accum,
            denom,
            optimizer_state,
            spatial_lr_scale,
        ) = model_args

        point_count = int(xyz.shape[0])
        tensors_by_name = {
            "features_dc": features_dc,
            "features_rest": features_rest,
            "scaling": scaling,
            "rotation": rotation,
            "opacity": opacity,
            "max_radii2D": max_radii2D,
            "xyz_gradient_accum": xyz_gradient_accum,
            "denom": denom,
        }
        for name, tensor in tensors_by_name.items():
            if int(tensor.shape[0]) != point_count:
                raise ValueError(
                    f"Invalid CLM checkpoint: {name} has {tensor.shape[0]} rows, "
                    f"expected {point_count}"
                )

        if (
            self.parameters_buffer.ndim != 2
            or self.parameters_buffer.shape[0] < point_count
        ):
            capacity = (
                int(self.parameters_buffer.shape[0])
                if self.parameters_buffer.ndim == 2
                else 0
            )
            raise RuntimeError(
                "CLM checkpoint contains "
                f"{point_count:,} Gaussians, but prealloc_capacity is only "
                f"{capacity:,}. Restart with --prealloc_capacity at least {point_count}."
            )

        features_dc = features_dc.reshape(point_count, -1)
        features_rest = features_rest.reshape(point_count, -1)
        feature_dims = [int(features_dc.shape[1]), int(features_rest.shape[1])]
        if feature_dims != [3, 45]:
            raise ValueError(
                "Invalid CLM checkpoint: expected feature dimensions [3, 45], "
                f"got {feature_dims}"
            )

        # Reuse the buffers allocated while Scene was initialized. Allocating a
        # second pair would transiently duplicate tens of GiB of pinned memory.
        self.parameters_buffer[:point_count, :3].copy_(features_dc)
        self.parameters_buffer[:point_count, 3:48].copy_(features_rest)
        self._parameters = nn.Parameter(
            self.parameters_buffer[:point_count].requires_grad_(True)
        )
        self._features_dc, self._features_rest = torch.split(
            self._parameters, feature_dims, dim=1
        )

        def cuda_parameter(tensor):
            return nn.Parameter(
                tensor.detach().to(device=self.device, dtype=torch.float32)
                .contiguous()
                .requires_grad_(True)
            )

        self._xyz = cuda_parameter(xyz)
        self._scaling = cuda_parameter(scaling)
        self._rotation = cuda_parameter(rotation)
        self._opacity = cuda_parameter(opacity)
        self.active_sh_degree = int(active_sh_degree)
        self.spatial_lr_scale = float(spatial_lr_scale)
        self.param_dims = torch.tensor(
            feature_dims, dtype=torch.int, device=self.device
        )
        self.sum_visible_count_in_one_batch = torch.zeros(
            point_count, dtype=torch.float32, device=self.device
        )

        # Rebuild the optimizers against the newly created Parameter objects
        # before loading their state dictionaries.
        self.training_setup(training_args)
        self.max_radii2D = max_radii2D.detach().to(self.device).contiguous()
        self.xyz_gradient_accum = (
            xyz_gradient_accum.detach().to(self.device).contiguous()
        )
        self.denom = denom.detach().to(self.device).contiguous()

        saved_reference_stats = (
            optimizer_state.get("reference_densification_stats")
            if isinstance(optimizer_state, dict)
            else None
        )
        saved_reference_stats_enabled = (
            isinstance(saved_reference_stats, dict)
            and saved_reference_stats.get("format_version") == 1
            and saved_reference_stats.get("enabled") is True
        )
        current_reference_stats_enabled = bool(
            getattr(self.args, "flat_reference_densification_statistics", False)
        )
        future_topology_events = (
            not bool(
                getattr(self.args, "disable_auto_densification", False)
            )
            and int(getattr(self.args, "start_iteration", 1))
            <= int(getattr(training_args, "densify_until_iter", -1))
        )
        if (
            saved_reference_stats_enabled != current_reference_stats_enabled
            and future_topology_events
        ):
            raise ValueError(
                "CLM checkpoint reference densification-statistics mode does "
                "not match the current run while future topology events "
                "remain. Resume with the checkpoint's original mode or "
                "restart from iteration 1."
            )
        if saved_reference_stats_enabled and current_reference_stats_enabled:
            for name in ("opacity_accum", "opacity_denom"):
                value = saved_reference_stats.get(name)
                if not torch.is_tensor(value) or tuple(value.shape) != (
                    point_count,
                    1,
                ):
                    raise ValueError(
                        "Invalid CLM checkpoint reference densification "
                        f"statistic {name!r}; expected [{point_count}, 1]."
                    )
                setattr(
                    self,
                    name,
                    value.detach().to(self.device).contiguous(),
                )

        if optimizer_state is None:
            return
        if not isinstance(optimizer_state, dict):
            raise ValueError(
                "Invalid CLM checkpoint: UnifiedAdam state must be a dictionary"
            )
        if optimizer_state.get("format") != _CHECKPOINT_OPTIMIZER_FORMAT:
            raise ValueError(
                "Invalid CLM checkpoint: unsupported UnifiedAdam state format "
                f"{optimizer_state.get('format')!r}"
            )

        self.optimizer.gpu_adam.load_state_dict(optimizer_state["gpu_adam"])
        self.optimizer.cpu_adam.load_state_dict(optimizer_state["cpu_adam"])
        saved_columns_lr = optimizer_state["columns_lr"].to(
            dtype=self.optimizer.cpu_adam.columns_lr.dtype,
            device=self.optimizer.cpu_adam.columns_lr.device,
        )
        if saved_columns_lr.shape != self.optimizer.cpu_adam.columns_lr.shape:
            raise ValueError(
                "Invalid CLM checkpoint: columns_lr shape changed from "
                f"{tuple(saved_columns_lr.shape)} to "
                f"{tuple(self.optimizer.cpu_adam.columns_lr.shape)}"
            )
        self.optimizer.cpu_adam.columns_lr.copy_(saved_columns_lr)
        self.optimizer.columns_lr = self.optimizer.cpu_adam.columns_lr
        self.optimizer.param_groups = (
            self.optimizer.gpu_adam.param_groups
            + self.optimizer.cpu_adam.param_groups
        )
        self.optimizer.state = (
            self.optimizer.gpu_adam.state | self.optimizer.cpu_adam.state
        )

    def create_from_pcd(
        self,
        pcd: BasicPointCloud,
        spatial_lr_scale: float,
        subsample_ratio: float = 1.0,
    ):
        log_file = utils.get_log_file()
        self.spatial_lr_scale = spatial_lr_scale

        # Allocate pinned buffers for features
        parameters_buffer_array = numba.cuda.pinned_array(
            (self.args.prealloc_capacity, 48), dtype=np.float32
        )
        self.parameters_buffer = torch.from_numpy(parameters_buffer_array)
        assert self.parameters_buffer.is_pinned()
        if not self.only_for_rendering:
            parameters_grad_buffer_array = numba.cuda.pinned_array(
                (self.args.prealloc_capacity, 48), dtype=np.float32
            )
            parameters_grad_buffer_array.fill(0)
            self.parameters_grad_buffer = torch.from_numpy(parameters_grad_buffer_array)
            assert self.parameters_grad_buffer.is_pinned()

        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().to("cuda")
        fused_point_cloud = fused_point_cloud.contiguous()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().to("cpu"))
        features = (
            torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2))
            .float()
            .to("cpu")
        )
        features[:, :3, 0] = fused_color
        features[:, 3:, 1:] = 0.0

        N = fused_point_cloud.shape[0]
        print("Number of points before initialization : ", N)

        dist2 = torch.clamp_min(
            distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()),
            0.0000001,
        )
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3).to("cuda")

        if subsample_ratio != 1.0:
            assert subsample_ratio > 0 and subsample_ratio < 1
            sub_N = int(N * subsample_ratio)
            print("Subsample ratio: ", subsample_ratio)
            print("Number of points after subsampling : ", sub_N)

            perm_generator = torch.Generator()
            perm_generator.manual_seed(1)
            subsampled_set_gpu, _ = torch.randperm(N)[:sub_N].sort()
            subsampled_set_cpu = subsampled_set_gpu.to("cpu")
            fused_point_cloud = fused_point_cloud[subsampled_set_gpu]
            features = features[subsampled_set_cpu]
            scales = scales[subsampled_set_gpu]
            N = sub_N

        rots = torch.zeros((N, 4), device="cuda")
        rots[:, 0] = 1

        opacities = inverse_sigmoid(
            0.1 * torch.ones((N, 1), dtype=torch.float, device="cuda")
        )

        # xyz, opacity, scaling, rotation on GPU
        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))

        # features in CPU pinned memory as concatenated parameter
        features_dc = (
            features[:, :, 0:1].transpose(1, 2).contiguous().view(N, -1)
        )  # (N, 1, 3) -> (N, 3)
        features_rest = (
            features[:, :, 1:].transpose(1, 2).contiguous().view(N, -1)
        )  # (N, 15, 3) -> (N, 45)
        dims = [features_dc.shape[1], features_rest.shape[1]]
        torch.cat((features_dc, features_rest), dim=1, out=self.parameters_buffer[:N])

        self._parameters = nn.Parameter(self.parameters_buffer[:N].requires_grad_(True))
        self._features_dc, self._features_rest = torch.split(
            self._parameters, dims, dim=1
        )
        self.max_radii2D = torch.zeros((N), device="cuda")
        self.sum_visible_count_in_one_batch = torch.zeros((N), device="cuda")

        self.param_dims = torch.tensor(dims, dtype=torch.int, device="cuda")

    def all_parameters(self):
        return [
            self._xyz,
            self._opacity,
            self._scaling,
            self._rotation,
            self._parameters,
        ]

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros(
            (self.get_xyz.shape[0], 1), device=self.device
        )
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device=self.device)
        self.opacity_accum = torch.zeros(
            (self.get_xyz.shape[0], 1), device=self.device
        )
        self.opacity_denom = torch.zeros(
            (self.get_xyz.shape[0], 1), device=self.device
        )

        args = utils.get_args()
        log_file = utils.get_log_file()

        l = [
            {
                "params": [self._xyz],
                "lr": training_args.position_lr_init
                * self.spatial_lr_scale
                * args.lr_scale_pos_and_scale,
                "name": "xyz",
            },
            {
                "params": [self._opacity],
                "lr": training_args.opacity_lr,
                "name": "opacity",
            },
            {
                "params": [self._scaling],
                "lr": training_args.scaling_lr * args.lr_scale_pos_and_scale,
                "name": "scaling",
            },
            {
                "params": [self._rotation],
                "lr": training_args.rotation_lr,
                "name": "rotation",
            },
            {
                "params": [self._parameters],  # concatenated shs
                "lr": training_args.feature_lr,
                "name": "parameters",
            },
        ]
        column_sizes = [3, 45]
        column_lrs = [training_args.feature_lr, training_args.feature_lr / 20.0]

        self.optimizer = UnifiedAdam(
            l,
            column_sizes,
            column_lrs,
            lr=0.0,
            bias_correction=True,  # This True is required.
            betas=(0.9, 0.999),
            eps=1e-15,
            weight_decay=0,
            amsgrad=False,
            adamw_mode=False,
            fp32_optimizer_states=True,
            fused=True,
            sparse=self.args.sparse_adam,
        )

        # Scale learning rates according to bsz.
        bsz = args.bsz
        for param_group in self.optimizer.param_groups:
            if training_args.lr_scale_mode == "linear":
                lr_scale = bsz
                param_group["lr"] *= lr_scale
            elif training_args.lr_scale_mode == "sqrt":
                lr_scale = np.sqrt(bsz)
                param_group["lr"] *= lr_scale
                if "eps" in param_group:  # Adam
                    param_group["eps"] /= lr_scale
                    param_group["betas"] = [beta**bsz for beta in param_group["betas"]]
                    log_file.write(
                        param_group["name"]
                        + " betas: "
                        + str(param_group["betas"])
                        + "\n"
                    )
            elif training_args.lr_scale_mode in ("accumu", "batch_mean"):
                lr_scale = 1
            else:
                assert (
                    False
                ), f"lr_scale_mode {training_args.lr_scale_mode} not supported."

        # Update columns_lr for UnifiedAdam
        if training_args.lr_scale_mode == "linear":
            lr_scale = bsz
            self.optimizer.columns_lr *= lr_scale
        elif training_args.lr_scale_mode == "sqrt":
            lr_scale = np.sqrt(bsz)
            self.optimizer.columns_lr *= lr_scale

        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=training_args.position_lr_init
            * self.spatial_lr_scale
            * lr_scale
            * args.lr_scale_pos_and_scale,
            lr_final=training_args.position_lr_final
            * self.spatial_lr_scale
            * lr_scale
            * args.lr_scale_pos_and_scale,
            lr_delay_mult=training_args.position_lr_delay_mult,
            max_steps=training_args.position_lr_max_steps,
        )
        self.xyz_second_stage_scheduler_args = None
        second_stage_start = getattr(
            training_args, "position_lr_second_stage_start", -1
        )
        if second_stage_start >= 0:
            self.xyz_second_stage_scheduler_args = get_expon_lr_func(
                lr_init=getattr(training_args, "position_lr_second_stage_init", 0.000064)
                * self.spatial_lr_scale
                * lr_scale
                * args.lr_scale_pos_and_scale,
                lr_final=getattr(training_args, "position_lr_second_stage_final", 0.00000064)
                * self.spatial_lr_scale
                * lr_scale
                * args.lr_scale_pos_and_scale,
                max_steps=getattr(
                    training_args, "position_lr_second_stage_max_steps", 30_000
                ),
            )
        self.position_lr_second_stage_start = second_stage_start
        self.scaling_lr_second_stage = getattr(
            training_args, "scaling_lr_second_stage", -1.0
        )
        if self.scaling_lr_second_stage > 0:
            self.scaling_lr_second_stage *= (
                lr_scale * args.lr_scale_pos_and_scale
            )
        self.optimizer_lr_scale = lr_scale

        utils.check_initial_gpu_memory_usage("after training_setup")

    def update_learning_rate(self, iteration):
        """Learning rate scheduling per step"""
        second_stage = (
            self.xyz_second_stage_scheduler_args is not None
            and iteration >= self.position_lr_second_stage_start
        )
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                if second_stage:
                    lr = self.xyz_second_stage_scheduler_args(
                        iteration - self.position_lr_second_stage_start
                    )
                else:
                    lr = self.xyz_scheduler_args(iteration)
                param_group["lr"] = lr
            elif (
                second_stage
                and param_group["name"] == "scaling"
                and self.scaling_lr_second_stage > 0
            ):
                param_group["lr"] = self.scaling_lr_second_stage
        return next(
            group["lr"]
            for group in self.optimizer.param_groups
            if group["name"] == "xyz"
        )

    def save_tensors(self, parent_path):
        mkdir_p(parent_path)

        torch.save(self._xyz, os.path.join(parent_path, "xyz.pt"))
        torch.save(self._opacity, os.path.join(parent_path, "opacity.pt"))
        torch.save(self._scaling, os.path.join(parent_path, "scaling.pt"))
        torch.save(self._rotation, os.path.join(parent_path, "rotation.pt"))
        torch.save(self._parameters, os.path.join(parent_path, "parameters.pt"))

    def load_tensors(self, parent_path):
        _xyz = torch.load(os.path.join(parent_path, "xyz.pt"), map_location="cpu")
        _opacity = torch.load(
            os.path.join(parent_path, "opacity.pt"), map_location="cpu"
        )
        _scaling = torch.load(
            os.path.join(parent_path, "scaling.pt"), map_location="cpu"
        )
        _rotation = torch.load(
            os.path.join(parent_path, "rotation.pt"), map_location="cpu"
        )
        _features = torch.load(
            os.path.join(parent_path, "parameters.pt"), map_location="cpu"
        )

        N = _xyz.shape[0]
        print("Number of points before initialization : ", N)

        # Allocate pinned buffer
        parameters_buffer_array = numba.cuda.pinned_array(
            (self.args.prealloc_capacity, 48), dtype=np.float32
        )
        self.parameters_buffer = torch.from_numpy(parameters_buffer_array)
        assert self.parameters_buffer.is_pinned()
        if not self.only_for_rendering:
            parameters_grad_buffer_array = numba.cuda.pinned_array(
                (self.args.prealloc_capacity, 48), dtype=np.float32
            )
            parameters_grad_buffer_array.fill(0)
            self.parameters_grad_buffer = torch.from_numpy(parameters_grad_buffer_array)
            assert self.parameters_grad_buffer.is_pinned()

        # xyz, opacity, scaling, rotation on GPU
        self._xyz = nn.Parameter(_xyz.to("cuda").requires_grad_(True))
        self._opacity = nn.Parameter(_opacity.to("cuda").requires_grad_(True))
        self._scaling = nn.Parameter(_scaling.to("cuda").requires_grad_(True))
        self._rotation = nn.Parameter(_rotation.to("cuda").requires_grad_(True))

        # features in pinned memory
        self.parameters_buffer[:N].copy_(_features)
        self._parameters = nn.Parameter(self.parameters_buffer[:N].requires_grad_(True))
        self._features_dc, self._features_rest = torch.split(
            self._parameters, [3, 45], dim=1
        )

        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")
        self.active_sh_degree = self.max_sh_degree

    def save_sub_plys(self, path, n_split, split_size):
        args = utils.get_args()
        _xyz = _features_dc = _features_rest = _opacity = _scaling = _rotation = None
        utils.log_cpu_memory_usage("start save_ply")
        _xyz = self._xyz
        _features_dc = self._features_dc
        _features_rest = self._features_rest
        _opacity = self._opacity
        _scaling = self._scaling
        _rotation = self._rotation

        for i in range(n_split):
            assert path.endswith(".ply")
            this_path = (
                path[:-4] + "_rk" + str(i) + "_ws" + str(n_split) + ".ply"
            )  # TODO: modify the file_name.
            mkdir_p(os.path.dirname(this_path))

            start = i * split_size
            end = min((i + 1) * split_size, _xyz.shape[0])

            xyz = _xyz.detach()[start:end].cpu().numpy()
            normals = np.zeros_like(xyz)
            f_dc = (
                _features_dc.detach()[start:end]
                .contiguous()
                .view(-1, 1, 3)
                .transpose(1, 2)
                .flatten(start_dim=1)
                .contiguous()
                .cpu()
                .numpy()
            )
            f_rest = (
                _features_rest.detach()[start:end]
                .contiguous()
                .view(-1, 15, 3)
                .transpose(1, 2)
                .flatten(start_dim=1)
                .contiguous()
                .cpu()
                .numpy()
            )
            opacities = _opacity.detach()[start:end].cpu().numpy()
            scale = _scaling.detach()[start:end].cpu().numpy()
            rotation = _rotation.detach()[start:end].cpu().numpy()

            utils.log_cpu_memory_usage(
                f"[{i/n_split}] after change gpu tensor to cpu numpy"
            )

            dtype_full = [
                (attribute, "f4") for attribute in self.construct_list_of_attributes()
            ]

            attributes = np.concatenate(
                (xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1
            )
            del xyz, normals, f_dc, f_rest, opacities, scale, rotation
            dtype_full = np.dtype(dtype_full)
            if attributes.dtype != np.float32 or not attributes.flags.c_contiguous:
                attributes = np.ascontiguousarray(attributes, dtype=np.float32)
            if attributes.shape[1] * attributes.dtype.itemsize != dtype_full.itemsize:
                raise RuntimeError(
                    "PLY attribute layout does not match the structured dtype: "
                    f"shape={attributes.shape}, itemsize={dtype_full.itemsize}"
                )
            elements = attributes.view(dtype_full).reshape(-1)
            el = PlyElement.describe(elements, "vertex")

            utils.log_cpu_memory_usage(
                f"[{i/n_split}] after change numpy to plyelement before writing ply file"
            )
            PlyData([el]).write(this_path)

        utils.log_cpu_memory_usage("finish write ply file")
        # remark: max_radii2D, xyz_gradient_accum and denom are not saved here; they are save elsewhere.

    def load_raw_ply(self, path):
        print("Loading ", path)
        plydata = PlyData.read(path)

        xyz = np.stack(
            (
                np.asarray(plydata.elements[0]["x"]),
                np.asarray(plydata.elements[0]["y"]),
                np.asarray(plydata.elements[0]["z"]),
            ),
            axis=1,
        )
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [
            p.name
            for p in plydata.elements[0].properties
            if p.name.startswith("f_rest_")
        ]
        extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split("_")[-1]))
        assert len(extra_f_names) == 3 * (self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape(
            (features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1)
        )

        scale_names = [
            p.name
            for p in plydata.elements[0].properties
            if p.name.startswith("scale_")
        ]
        scale_names = sorted(scale_names, key=lambda x: int(x.split("_")[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [
            p.name for p in plydata.elements[0].properties if p.name.startswith("rot")
        ]
        rot_names = sorted(rot_names, key=lambda x: int(x.split("_")[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        args = utils.get_args()

        if args.drop_initial_3dgs_p > 0.0:
            # drop each point with probability args.drop_initial_3dgs_p
            drop_mask = np.random.rand(xyz.shape[0]) > args.drop_initial_3dgs_p
            xyz = xyz[drop_mask]
            features_dc = features_dc[drop_mask]
            features_extra = features_extra[drop_mask]
            scales = scales[drop_mask]
            rots = rots[drop_mask]
            opacities = opacities[drop_mask]

        return xyz, features_dc, features_extra, opacities, scales, rots

    def one_file_load_ply(self, folder):
        path = os.path.join(folder, "point_cloud.ply")
        xyz, features_dc, features_extra, opacities, scales, rots = self.load_raw_ply(
            path
        )
        N = xyz.shape[0]

        _xyz = torch.from_numpy(xyz)
        _opacity = torch.from_numpy(opacities)
        _scaling = torch.from_numpy(scales)
        _rotation = torch.from_numpy(rots)
        _features_dc = torch.from_numpy(features_dc)
        _features_rest = torch.from_numpy(features_extra)

        self.parameters_buffer = torch.empty(0)
        self.parameters_grad_buffer = torch.zeros(0)

        if _features_dc.ndim == 3:
            _features_dc = _features_dc.permute(0, 2, 1).reshape(N, -1)
        if _features_rest.ndim == 3:
            _features_rest = _features_rest.permute(0, 2, 1).reshape(N, -1)

        parameters_buffer_array = numba.cuda.pinned_array(
            (self.args.prealloc_capacity, 48), dtype=np.float32
        )
        self.parameters_buffer = torch.from_numpy(parameters_buffer_array)
        assert self.parameters_buffer.is_pinned()
        if not self.only_for_rendering:
            parameters_grad_buffer_array = numba.cuda.pinned_array(
                (self.args.prealloc_capacity, 48), dtype=np.float32
            )
            parameters_grad_buffer_array.fill(0)
            self.parameters_grad_buffer = torch.from_numpy(parameters_grad_buffer_array)
            assert self.parameters_grad_buffer.is_pinned()

        # self.parameters_buffer = torch.empty((self.args.prealloc_capacity, 48), dtype=torch.float, pin_memory=True)
        # self.parameters_grad_buffer = torch.zeros((self.args.prealloc_capacity, 48), dtype=torch.float, pin_memory=True)

        self.parameters_buffer[:N] = torch.cat((_features_dc, _features_rest), dim=1)

        self._parameters = nn.Parameter(self.parameters_buffer[:N].requires_grad_(True))

        self._xyz = nn.Parameter(
            _xyz.to(torch.float).to(self.device).requires_grad_(True)
        )
        self._opacity = nn.Parameter(
            _opacity.to(torch.float).to(self.device).requires_grad_(True)
        )
        self._scaling = nn.Parameter(
            _scaling.to(torch.float).to(self.device).requires_grad_(True)
        )
        self._rotation = nn.Parameter(
            _rotation.to(torch.float).to(self.device).requires_grad_(True)
        )

        self.active_sh_degree = self.max_sh_degree

    def load_ply(self, path):
        self.one_file_load_ply(path)

    def reset_opacity(self):
        utils.LOG_FILE.write("Resetting opacity to 0.01\n")
        opacities_new = inverse_sigmoid(
            torch.min(self.get_opacity, torch.ones_like(self.get_opacity) * 0.01)
        )
        optimizable_tensors = self.replace_tensor_to_unified_adam(
            opacities_new, "opacity"
        )
        self._opacity = optimizable_tensors["opacity"]

    def replace_tensor_to_unified_adam(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                assert group["params"][
                    0
                ].is_cuda, "Not implemented for parameters on cpu yet."
                stored_state = self.optimizer.gpu_adam.state.get(
                    group["params"][0], None
                )
                assert stored_state is not None, "UnifiedAdam is a stateful optimizer."
                if "exp_avg" not in stored_state:
                    stored_state["momentum_buffer"] = torch.zeros_like(tensor)
                else:
                    stored_state["exp_avg"] = torch.zeros_like(tensor)
                    stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.gpu_adam.state[group["params"][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.gpu_adam.state[group["params"][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def _prune_unified_adam(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["params"][0].is_cuda:
                stored_state = self.optimizer.gpu_adam.state.get(
                    group["params"][0], None
                )
                mask = mask.to(group["params"][0].device.type)
                assert stored_state is not None, "Unified adam is a stateful optimizer."

                if "exp_avg" not in stored_state:
                    stored_state["momentum_buffer"] = stored_state["momentum_buffer"][
                        mask
                    ]
                else:
                    stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                    stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.gpu_adam.state[group["params"][0]]

                group["params"][0] = nn.Parameter(
                    (group["params"][0][mask].requires_grad_(True))
                )

                self.optimizer.gpu_adam.state[group["params"][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]

            else:
                stored_state = self.optimizer.cpu_adam.state.get(
                    group["params"][0], None
                )
                mask = mask.to(group["params"][0].device.type)
                assert stored_state is not None, "Unified adam is a stateful optimizer."

                if "exp_avg" not in stored_state:
                    stored_state["momentum_buffer"] = stored_state["momentum_buffer"][
                        mask
                    ]
                else:
                    stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                    stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.cpu_adam.state[group["params"][0]]

                assert mask.dim() == 1
                self.parameters_buffer[: torch.sum(mask)] = group["params"][0][mask]
                group["params"][0] = nn.Parameter(
                    (self.parameters_buffer[: torch.sum(mask)].requires_grad_(True))
                )

                self.optimizer.cpu_adam.state[group["params"][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]

        self.optimizer.state = (
            self.optimizer.gpu_adam.state | self.optimizer.cpu_adam.state
        )
        return optimizable_tensors

    def prepare_structural_prune(self):
        """Quiesce CLM's split CPU/GPU state before changing Gaussian rows."""
        old_count = int(self._xyz.shape[0])
        torch.cuda.synchronize()
        self.optimizer.zero_grad(set_to_none=True)
        for parameter in self.all_parameters():
            parameter.grad = None
        if self.parameters_grad_buffer.numel() > 0:
            self.parameters_grad_buffer[:old_count].zero_()
        if hasattr(self, "signal_tensor_pinned"):
            self.signal_tensor_pinned.zero_()
        return old_count

    def assert_structural_prune_consistent(self, expected_count):
        """Fail early if a parameter, statistic, or Adam state kept stale rows."""
        expected_count = int(expected_count)
        named_rows = {
            "xyz": self._xyz,
            "opacity": self._opacity,
            "scaling": self._scaling,
            "rotation": self._rotation,
            "parameters": self._parameters,
            "features_dc": self._features_dc,
            "features_rest": self._features_rest,
            "xyz_gradient_accum": self.xyz_gradient_accum,
            "denom": self.denom,
            "opacity_accum": self.opacity_accum,
            "opacity_denom": self.opacity_denom,
            "max_radii2D": self.max_radii2D,
            "sum_visible_count_in_one_batch": self.sum_visible_count_in_one_batch,
        }
        stale = {
            name: int(tensor.shape[0])
            for name, tensor in named_rows.items()
            if tensor.ndim == 0 or int(tensor.shape[0]) != expected_count
        }
        if stale:
            raise RuntimeError(
                "CLM structural prune left inconsistent Gaussian rows: "
                f"expected={expected_count}, actual={stale}"
            )

        for group in self.optimizer.param_groups:
            parameter = group["params"][0]
            if int(parameter.shape[0]) != expected_count:
                raise RuntimeError(
                    f"Optimizer parameter '{group['name']}' has "
                    f"{parameter.shape[0]} rows after prune; expected "
                    f"{expected_count}."
                )
            adam = (
                self.optimizer.gpu_adam
                if parameter.is_cuda
                else self.optimizer.cpu_adam
            )
            state = adam.state.get(parameter)
            if state is None:
                raise RuntimeError(
                    f"Missing Adam state for '{group['name']}' after prune."
                )
            for state_name in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
                value = state.get(state_name)
                if value is not None and (
                    value.ndim == 0 or int(value.shape[0]) != expected_count
                ):
                    raise RuntimeError(
                        f"Adam state {group['name']}.{state_name} has "
                        f"{tuple(value.shape)} after prune; expected first "
                        f"dimension {expected_count}."
                    )

        if self.parameters_grad_buffer.numel() > 0:
            # The pinned buffer retains preallocated capacity by design, but
            # every address that could be reused as a new global row must be
            # clean before the next offloaded batch.
            if torch.count_nonzero(
                self.parameters_grad_buffer[:expected_count]
            ).item() != 0:
                raise RuntimeError(
                    "Pinned CLM gradient rows are non-zero after structural prune."
                )

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_unified_adam(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._parameters = optimizable_tensors["parameters"]
        dims = [3, 45]
        self._features_dc, self._features_rest = torch.split(
            self._parameters, dims, dim=1
        )

        assert self._xyz.is_cuda
        assert self._opacity.is_cuda
        assert self._scaling.is_cuda
        assert self._rotation.is_cuda
        assert self._parameters.is_pinned()
        assert self._features_dc.is_pinned()
        assert self._features_rest.is_pinned()

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.opacity_accum = self.opacity_accum[valid_points_mask]
        self.opacity_denom = self.opacity_denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]
        self.sum_visible_count_in_one_batch = self.sum_visible_count_in_one_batch[
            valid_points_mask
        ]

    def cat_tensors_to_unified_adam(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if tensors_dict[group["name"]] is None:
                continue
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]

            if group["params"][0].is_cuda:
                stored_state = self.optimizer.gpu_adam.state.get(
                    group["params"][0], None
                )

                assert stored_state is not None, "Unified adam is a stateful optimizer."
                # Update optimizer states.
                if "exp_avg" not in stored_state:
                    stored_state["momentum_buffer"] = torch.cat(
                        (
                            stored_state["momentum_buffer"],
                            torch.zeros_like(extension_tensor),
                        ),
                        dim=0,
                    )
                else:
                    stored_state["exp_avg"] = torch.cat(
                        (stored_state["exp_avg"], torch.zeros_like(extension_tensor)),
                        dim=0,
                    )
                    stored_state["exp_avg_sq"] = torch.cat(
                        (
                            stored_state["exp_avg_sq"],
                            torch.zeros_like(extension_tensor),
                        ),
                        dim=0,
                    )

                del self.optimizer.gpu_adam.state[group["params"][0]]

                # Update parameters.
                group["params"][0] = nn.Parameter(
                    torch.cat(
                        (group["params"][0], extension_tensor), dim=0
                    ).requires_grad_(True)
                )
                self.optimizer.gpu_adam.state[group["params"][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]

            else:
                stored_state = self.optimizer.cpu_adam.state.get(
                    group["params"][0], None
                )

                assert stored_state is not None, "Unified adam is a stateful optimizer."
                # Update optimizer states.
                if "exp_avg" not in stored_state:
                    stored_state["momentum_buffer"] = torch.cat(
                        (
                            stored_state["momentum_buffer"],
                            torch.zeros_like(extension_tensor),
                        ),
                        dim=0,
                    )
                else:
                    stored_state["exp_avg"] = torch.cat(
                        (stored_state["exp_avg"], torch.zeros_like(extension_tensor)),
                        dim=0,
                    )
                    stored_state["exp_avg_sq"] = torch.cat(
                        (
                            stored_state["exp_avg_sq"],
                            torch.zeros_like(extension_tensor),
                        ),
                        dim=0,
                    )

                del self.optimizer.cpu_adam.state[group["params"][0]]

                # Update parameters.
                N = group["params"][0].shape[0]
                N_ext = extension_tensor.shape[0]
                self.parameters_buffer[N : (N + N_ext)] = extension_tensor
                group["params"][0] = nn.Parameter(
                    self.parameters_buffer[: (N + N_ext)].requires_grad_(True)
                )
                self.optimizer.cpu_adam.state[group["params"][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]

        self.optimizer.state = (
            self.optimizer.gpu_adam.state | self.optimizer.cpu_adam.state
        )
        return optimizable_tensors

    def densification_postfix(
        self,
        new_xyz,
        new_features_dc,
        new_features_rest,
        new_opacities,
        new_scaling,
        new_rotation,
        new_parameters=None,
    ):
        d = {
            "xyz": new_xyz,
            "f_dc": new_features_dc,
            "f_rest": new_features_rest,
            "opacity": new_opacities,
            "scaling": new_scaling,
            "rotation": new_rotation,
            "parameters": new_parameters,
        }
        optimizable_tensors = self.cat_tensors_to_unified_adam(d)

        self._xyz = optimizable_tensors["xyz"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]
        self._parameters = optimizable_tensors["parameters"]
        dims = [3, 45]
        self._features_dc, self._features_rest = torch.split(
            self._parameters, dims, dim=1
        )

        assert self._xyz.is_cuda
        assert self._opacity.is_cuda
        assert self._scaling.is_cuda
        assert self._rotation.is_cuda
        assert self._parameters.is_pinned()
        assert self._features_dc.is_pinned()
        assert self._features_rest.is_pinned()

        if getattr(self.args, "flat_reference_densification_statistics", False):
            old_count = int(self.xyz_gradient_accum.shape[0])
            new_count = int(self.get_xyz.shape[0])
            if new_count < old_count:
                raise RuntimeError(
                    "Densification postfix unexpectedly reduced Gaussian rows."
                )
            added = new_count - old_count
            self.xyz_gradient_accum = torch.cat(
                [
                    self.xyz_gradient_accum,
                    torch.zeros((added, 1), device=self.device),
                ],
                dim=0,
            )
            self.denom = torch.cat(
                [self.denom, torch.zeros((added, 1), device=self.device)],
                dim=0,
            )
            self.opacity_accum = torch.cat(
                [
                    self.opacity_accum,
                    torch.zeros((added, 1), device=self.device),
                ],
                dim=0,
            )
            self.opacity_denom = torch.cat(
                [
                    self.opacity_denom,
                    torch.zeros((added, 1), device=self.device),
                ],
                dim=0,
            )
            self.max_radii2D = torch.cat(
                [self.max_radii2D, torch.zeros(added, device=self.device)],
                dim=0,
            )
        else:
            self.xyz_gradient_accum = torch.zeros(
                (self.get_xyz.shape[0], 1), device=self.device
            )
            self.denom = torch.zeros(
                (self.get_xyz.shape[0], 1), device=self.device
            )
            self.opacity_accum = torch.zeros(
                (self.get_xyz.shape[0], 1), device=self.device
            )
            self.opacity_denom = torch.zeros(
                (self.get_xyz.shape[0], 1), device=self.device
            )
            self.max_radii2D = torch.zeros(
                (self.get_xyz.shape[0]), device=self.device
            )
        self.sum_visible_count_in_one_batch = torch.zeros(
            (self.get_xyz.shape[0]), device=self.device
        )

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        # Extract points that satisfy the gradient condition
        padded_grad = torch.zeros((n_init_points), device=self.device)
        padded_grad[: grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values
            > self.percent_dense * scene_extent,
        )

        stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device=self.device)
        samples = torch.normal(mean=means, std=stds)

        utils.get_log_file().write(
            "Number of split gaussians: {}\n".format(selected_pts_mask.sum().item())
        )

        selected_pts_mask_cpu = selected_pts_mask.cpu()
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[
            selected_pts_mask
        ].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(
            self.get_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N)
        )
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_opacities = self._opacity[selected_pts_mask].repeat(N, 1)
        new_parameters = self._parameters[selected_pts_mask_cpu].repeat(N, 1)

        self.densification_postfix(
            new_xyz,
            None,
            None,
            new_opacities,
            new_scaling,
            new_rotation,
            new_parameters,
        )

        prune_filter = torch.cat(
            (
                selected_pts_mask,
                torch.zeros(
                    N * selected_pts_mask.sum(), device=self.device, dtype=bool
                ),
            )
        )
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        # Extract points that satisfy the gradient condition
        selected_pts_mask = torch.where(
            torch.norm(grads, dim=-1) >= grad_threshold, True, False
        )
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values
            <= self.percent_dense * scene_extent,
        )

        utils.get_log_file().write(
            "Number of cloned gaussians: {}\n".format(selected_pts_mask.sum().item())
        )

        selected_pts_mask_cpu = selected_pts_mask.cpu()
        new_xyz = self._xyz[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]
        new_parameters = self._parameters[selected_pts_mask_cpu]

        self.densification_postfix(
            new_xyz,
            None,
            None,
            new_opacities,
            new_scaling,
            new_rotation,
            new_parameters,
        )

    def gsplat_add_densification_stats_exact_filter(
        self,
        viewspace_point_tensor_grad,
        radii,
        send2gpu_final_filter_indices,
        width,
        height,
    ):
        self.max_radii2D[send2gpu_final_filter_indices] = torch.max(
            self.max_radii2D[send2gpu_final_filter_indices], radii
        )
        grad = viewspace_point_tensor_grad  # (N, 2)
        # Normalize the gradients to [-1, 1] screen size
        grad[:, 0] *= width * 0.5
        grad[:, 1] *= height * 0.5
        if getattr(self.args, "flat_reference_densification_statistics", False):
            # After geometric multi-view supervision starts, CLM renders the
            # union of Gaussians projected into the reference and neighbouring
            # cameras. Rows visible only in the neighbour have radius zero in
            # this training camera and must not mature the reference-camera
            # statistics. The source anchor path likewise increments its
            # visit/offset counters only for the current camera's visible rows.
            visible = radii > 0
            indices = send2gpu_final_filter_indices[visible].long()
            visible_grad = torch.norm(grad[visible], dim=-1, keepdim=True)
            self.xyz_gradient_accum.index_add_(0, indices, visible_grad)
            self.denom.index_add_(
                0,
                indices,
                torch.ones_like(visible_grad),
            )
            visible_opacity = torch.sigmoid(
                self._opacity.detach()[indices]
            )
            self.opacity_accum.index_add_(0, indices, visible_opacity)
            self.opacity_denom.index_add_(
                0,
                indices,
                torch.ones_like(visible_opacity),
            )
        else:
            # Preserve the legacy flat-CLM controller byte-for-byte outside
            # the opt-in reference-statistics profile.
            self.xyz_gradient_accum[send2gpu_final_filter_indices] += torch.norm(
                grad, dim=-1, keepdim=True
            )
            self.denom[send2gpu_final_filter_indices] += 1

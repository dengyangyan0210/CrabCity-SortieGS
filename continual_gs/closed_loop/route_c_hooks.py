#!/usr/bin/env python3
"""Route C Statistical-Equivalent Acceleration Hooks (`route_c_hooks.py`)
for `CityGS-MVS + CLM-GS`.

Combines 3 complementary mechanisms on top of Route A + Route B:
  1. Pillar C1 — Post-Densification GPU-Resident Mixed-Precision SH Engine (`iter > densify_until + bsz`):
     Once all 16 topology densification events finish at `iter 1800` (`94%` of the 30k horizon has
     strictly fixed Gaussian count `N ~ 28.8M`), promotes:
       - `f_dc` (`[N, 3]` `float32` master + `float32` Adam moments), updated every batch on GDDR6X;
       - `f_rest` (`[N, 45]` `float32` master + `bfloat16` Adam moments), updated every `sh_rest_interval`
         batches (`K=1, 2, 4`) via fused CUDA kernels (`fast_sh_gpu_ext.py`).
     Completely eliminates post-`1800` `CPUAdam`, PCIe H2D/D2H SH transfers, `comm_stream` waits,
     and `order_calculation` (`28.8M` `ffs` sort + `115 MB` per-batch `cudaHostAlloc` pinned copy).
  2. Pillar C2 — GPU-Native LNCC Pixel Sampling & Per-Camera Cached Ray/Intrinsic Tensors:
     Replaces single-threaded CPU `np.random.choice(800_000, 16384, replace=False)` + H2D copy in
     `CityGSMVSObjective._multiview_loss` with GPU-native uniform random top-k sampling (`~0.08 ms`),
     and caches immutable per-camera GPU `camera_rays`, `R`, `T`, `K`, `inv_K`, and `pixels_hw2`.
  3. Pillar C3 — Optional Sub-Pixel Distant Gaussian Clipping (`--radius-clip`, e.g. `0.5` px):
     Handled via `build_train_argv` in `run_closed_loop_worker.py`.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import time
import torch
import torch.nn.functional as F

from continual_gs.closed_loop.fast_sh_gpu_ext import get_fast_sh_gpu_ext


def _sync_gpu_sh_to_cpu_pinned(model) -> None:
    if not getattr(model, "_rc_sh_promoted", False):
        return
    with torch.no_grad():
        torch.cuda.synchronize()
        n = int(model._xyz.shape[0])
        model._parameters[:n, :3].copy_(model._rc_fdc_gpu[:n].detach().cpu())
        model._parameters[:n, 3:48].copy_(model._rc_frest_gpu[:n].detach().cpu())


def _promote_sh_to_gpu(model, state_stats: dict, max_gaussians: int) -> bool:
    if getattr(model, "_rc_sh_promoted", False):
        return True
    if getattr(model, "_rc_sh_promotion_skipped", False):
        return False

    n = int(model._xyz.shape[0])
    if n <= 0 or n > max_gaussians:
        model._rc_sh_promotion_skipped = True
        state_stats["gpu_sh_promoted"] = False
        state_stats["gpu_sh_skip_reason"] = f"n={n} > max={max_gaussians}"
        return False

    with torch.no_grad():
        c_adam = model.optimizer.cpu_adam
        p_cpu = model._parameters
        c_state = c_adam.state.get(p_cpu, {})
        step_0 = int(c_state.get("step", 0))
        cg = c_adam.param_groups[0]
        b1, b2 = float(cg["betas"][0]), float(cg["betas"][1])
        eps = float(cg["eps"])
        fdc_lr = float(model.optimizer.columns_lr[0].item())
        frest_lr = float(model.optimizer.columns_lr[1].item())

        # Release dead post-densification accumulators on GPU (~0.64 GiB)
        dev = model._xyz.device
        z1 = torch.zeros((1, 1), device=dev, dtype=torch.float32)
        z1d = torch.zeros((1,), device=dev, dtype=torch.float32)
        model.xyz_gradient_accum = z1
        model.denom = z1
        model.opacity_accum = z1
        model.opacity_denom = z1
        model.max_radii2D = z1d
        model.sum_visible_count_in_one_batch = z1d
        if hasattr(model, "gdags_abs_accum"):
            model.gdags_abs_accum = z1
        torch.cuda.empty_cache()

        model._rc_fdc_gpu = p_cpu[:n, :3].detach().to(device=dev, dtype=torch.float32).contiguous()
        model._rc_fdc_grad = torch.zeros((n, 3), device=dev, dtype=torch.float32)
        if "exp_avg" in c_state:
            model._rc_fdc_m = c_state["exp_avg"][:n, :3].detach().to(device=dev, dtype=torch.float32).contiguous()
            model._rc_fdc_v = c_state["exp_avg_sq"][:n, :3].detach().to(device=dev, dtype=torch.float32).contiguous()
        else:
            model._rc_fdc_m = torch.zeros((n, 3), device=dev, dtype=torch.float32)
            model._rc_fdc_v = torch.zeros((n, 3), device=dev, dtype=torch.float32)

        model._rc_frest_gpu = p_cpu[:n, 3:48].detach().to(device=dev, dtype=torch.float32).contiguous()
        if "exp_avg" in c_state:
            model._rc_frest_m_bf16 = c_state["exp_avg"][:n, 3:48].detach().to(device=dev, dtype=torch.bfloat16).contiguous()
            model._rc_frest_v_bf16 = c_state["exp_avg_sq"][:n, 3:48].detach().to(device=dev, dtype=torch.bfloat16).contiguous()
            # Free 11+ GiB of idle CPU Adam moments
            c_state["exp_avg"] = torch.empty((0, 48), dtype=torch.float32)
            c_state["exp_avg_sq"] = torch.empty((0, 48), dtype=torch.float32)
        else:
            model._rc_frest_m_bf16 = torch.zeros((n, 45), device=dev, dtype=torch.bfloat16)
            model._rc_frest_v_bf16 = torch.zeros((n, 45), device=dev, dtype=torch.bfloat16)

        model._rc_vis_mask = torch.zeros((n,), device=dev, dtype=torch.bool)
        model._rc_slot_map = torch.empty((n,), device=dev, dtype=torch.int32)
        model._rc_fdc_step = step_0
        model._rc_frest_step = step_0
        model._rc_post_batches = 0
        model._rc_adam_cfg = (b1, b2, eps, fdc_lr, frest_lr)
        model._rc_sh_promoted = True

        state_stats["gpu_sh_promoted"] = True
        state_stats["gpu_sh_promoted_gaussians"] = n
        state_stats["gpu_sh_initial_step"] = step_0
        print(
            f"[RouteC-GPUSH] Promoted N={n:,} SHs to GDDR6X at step={step_0} "
            f"(f_dc=fp32+fp32_adam, f_rest=fp32_master+bf16_adam; 0 CPUAdam / 0 PCIe SH swap henceforth)",
            flush=True,
        )
    return True


@contextmanager
def route_c_acceleration_hooks(
    model_class,
    clm_pkg,
    engine,
    citygsmvs_rendering,
    citygsmvs_geometry,
    citygsmvs_objective_mod,
    utils,
    state: dict | None = None,
    enable_gpu_sh: bool = True,
    sh_rest_interval: int = 2,
    enable_gpu_lncc: bool = True,
    max_gpu_sh_gaussians: int = 32_500_000,
):
    sh_rest_interval = max(int(sh_rest_interval), 1)
    sh_ext = get_fast_sh_gpu_ext() if enable_gpu_sh else None

    orig_train_batch = engine.clm_offload_train_one_batch
    orig_pkg_train_batch = getattr(clm_pkg, "clm_offload_train_one_batch", orig_train_batch)
    orig_eval_cam = engine.clm_offload_eval_one_cam
    orig_pkg_eval_cam = getattr(clm_pkg, "clm_offload_eval_one_cam", orig_eval_cam)

    orig_save_tensors = getattr(model_class, "save_tensors")
    save_inherited = "save_tensors" not in model_class.__dict__
    orig_capture = getattr(model_class, "capture")
    capture_inherited = "capture" not in model_class.__dict__

    orig_geom_rays = citygsmvs_geometry.camera_rays
    orig_rend_rays = citygsmvs_rendering.camera_rays
    orig_geom_pts = citygsmvs_geometry.points_from_depth
    orig_obj_pts = citygsmvs_objective_mod.points_from_depth
    ObjCls = citygsmvs_objective_mod.CityGSMVSObjective
    orig_mv_loss = ObjCls._multiview_loss

    hook_enter_ts = time.perf_counter()
    promote_ts_box = [None]
    rc_stats = {
        "enable_gpu_sh": bool(enable_gpu_sh),
        "sh_rest_interval": sh_rest_interval,
        "enable_gpu_lncc": bool(enable_gpu_lncc),
        "gpu_sh_promoted": False,
        "gpu_sh_batches": 0,
        "gpu_frest_updates": 0,
        "gpu_lncc_calls": 0,
        "pre_promote_wall_s": None,
        "post_promote_wall_s": None,
        "post_promote_ms_per_batch": None,
    }
    if state is not None:
        state["route_c_stats"] = rc_stats

    pixel_grid_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}
    patch_offset_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
    ray_intrinsics_cache: dict[tuple, torch.Tensor] = {}

    def fast_camera_rays(camera, *, device=None, dtype=torch.float32):
        dev = torch.device(device or camera.world_view_transform.device)
        if dev.type != "cuda":
            return orig_geom_rays(camera, device=dev, dtype=dtype)
        r_key = (
            int(camera.image_height),
            int(camera.image_width),
            round(float(camera.Fx), 4),
            round(float(camera.Fy), 4),
            round(float(camera.Cx), 4),
            round(float(camera.Cy), 4),
            dev,
            dtype,
        )
        cached = ray_intrinsics_cache.get(r_key)
        if cached is not None:
            return cached
        rays = orig_geom_rays(camera, device=dev, dtype=dtype)
        if len(ray_intrinsics_cache) >= 12:
            ray_intrinsics_cache.pop(next(iter(ray_intrinsics_cache)))
        ray_intrinsics_cache[r_key] = rays
        return rays

    def _cam_rt_gpu(camera, dev: torch.device, dtype: torch.dtype):
        r_g = getattr(camera, "_rc_R_gpu", None)
        t_g = getattr(camera, "_rc_T_gpu", None)
        if r_g is None or r_g.device != dev or r_g.dtype != dtype:
            r_g = torch.as_tensor(camera.R, device=dev, dtype=dtype).contiguous()
            t_g = torch.as_tensor(camera.T, device=dev, dtype=dtype).contiguous()
            camera._rc_R_gpu = r_g
            camera._rc_T_gpu = t_g
        return r_g, t_g

    def _cam_k_invk_gpu(camera, dev: torch.device):
        k_g = getattr(camera, "_rc_K_f32", None)
        ik_g = getattr(camera, "_rc_invK_f32", None)
        if k_g is None or k_g.device != dev:
            k_g = camera.get_k().to(device=dev, dtype=torch.float32).contiguous()
            ik_g = camera.get_inv_k().to(device=dev, dtype=torch.float32).contiguous()
            camera._rc_K_f32 = k_g
            camera._rc_invK_f32 = ik_g
        return k_g, ik_g

    def fast_points_from_depth(camera, depth: torch.Tensor) -> torch.Tensor:
        depth_2d = depth.squeeze()
        rays = fast_camera_rays(camera, device=depth.device, dtype=depth.dtype)
        points_cam = (rays * depth_2d[..., None]).reshape(-1, 3)
        r_g, t_g = _cam_rt_gpu(camera, depth.device, depth.dtype)
        return (points_cam - t_g) @ r_g.transpose(-1, -2)

    def fast_multiview_loss(self, package, nearest_package, camera, context, iteration):
        if not enable_gpu_lncc:
            return orig_mv_loss(self, package, nearest_package, camera, context, iteration)
        if (
            not citygsmvs_objective_mod.geometric_multiview_active(self.args, iteration)
            or nearest_package is None
            or context.ncc_camera is None
            or context.ncc_gray is None
        ):
            return package["plane_depth"].new_zeros(())

        rc_stats["gpu_lncc_calls"] += 1
        nearest = context.ncc_camera
        p_depth = package["plane_depth"]
        dev = p_depth.device
        height, width = p_depth.squeeze().shape

        g_key = (int(height), int(width), dev)
        pixels_flat = pixel_grid_cache.get(g_key)
        if pixels_flat is None:
            y, x = torch.meshgrid(
                torch.arange(height, device=dev, dtype=torch.float32),
                torch.arange(width, device=dev, dtype=torch.float32),
                indexing="ij",
            )
            pixels_flat = torch.stack((x, y), dim=-1).reshape(-1, 2).contiguous()
            pixel_grid_cache[g_key] = pixels_flat

        points = fast_points_from_depth(camera, p_depth)
        points_nearest = points @ nearest.world_view_transform[:3, :3] + nearest.world_view_transform[3, :3]
        mapped_depth, depth_valid = citygsmvs_objective_mod.sample_depth(
            nearest, nearest_package["plane_depth"], points_nearest
        )
        nearest_z = points_nearest[:, 2:3]
        nearest_projectable = (
            torch.isfinite(points_nearest).all(dim=-1)
            & torch.isfinite(nearest_z[:, 0])
            & (nearest_z[:, 0] > 0.1)
        )
        safe_nearest_z = torch.where(nearest_projectable[:, None], nearest_z, torch.ones_like(nearest_z))
        points_nearest = (points_nearest / safe_nearest_z) * mapped_depth[..., None]

        nr_rot, nr_trans = _cam_rt_gpu(nearest, points.device, points.dtype)
        points_world = (points_nearest - nr_trans) @ nr_rot.transpose(-1, -2)
        points_reference = points_world @ camera.world_view_transform[:3, :3] + camera.world_view_transform[3, :3]
        reference_z = points_reference[:, 2]
        reference_projectable = torch.isfinite(points_reference).all(dim=-1) & (reference_z > 0.1)
        safe_reference_z = torch.where(reference_projectable, reference_z, torch.ones_like(reference_z))
        reprojection = torch.stack(
            (
                points_reference[:, 0] * camera.Fx / safe_reference_z + camera.Cx,
                points_reference[:, 1] * camera.Fy / safe_reference_z + camera.Cy,
            ),
            dim=-1,
        )
        pixel_noise = torch.norm(reprojection - pixels_flat, dim=-1)

        if iteration < self.args.citygsmvs_multi_view_start * 1.2:
            half_patch, pixel_threshold = self.args.citygsmvs_patch_size + 4, 2.0
        elif iteration < self.args.citygsmvs_multi_view_start * 1.5:
            half_patch, pixel_threshold = self.args.citygsmvs_patch_size + 2, 1.0
        else:
            half_patch, pixel_threshold = self.args.citygsmvs_patch_size, 1.0
        sample_count = round(float(self.args.citygsmvs_ncc_samples))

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
            return p_depth.new_zeros(())

        with torch.no_grad():
            indices = torch.nonzero(valid, as_tuple=False).flatten()
            n_valid = int(indices.numel())
            if n_valid > sample_count:
                perm_idx = torch.topk(
                    torch.empty((n_valid,), device=dev, dtype=torch.float32).uniform_(),
                    sample_count,
                    sorted=False,
                ).indices
                indices = indices.index_select(0, perm_idx)

            selected_weights = torch.exp(-pixel_noise.index_select(0, indices)).detach()
            selected_pixels = pixels_flat.index_select(0, indices)
            po_key = (int(half_patch), dev)
            offsets = patch_offset_cache.get(po_key)
            if offsets is None:
                offsets = citygsmvs_objective_mod.patch_offsets(half_patch, dev).float().contiguous()
                patch_offset_cache[po_key] = offsets
            reference_patch_pixels = selected_pixels[:, None] + offsets
            total_patch_size = (half_patch * 2 + 1) ** 2
            observer = getattr(self.args, "_runtime_timings", None)
            if observer is not None:
                observer.record(lncc_sample_count=int(indices.numel()), lncc_patch_side=half_patch * 2 + 1)

            reference_grid = reference_patch_pixels.clone()
            reference_grid[:, :, 0] = 2.0 * reference_grid[:, :, 0] / (width - 1) - 1.0
            reference_grid[:, :, 1] = 2.0 * reference_grid[:, :, 1] / (height - 1) - 1.0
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

        local_normal = local_normal_all.index_select(0, indices)
        local_distance = local_distance_all.index_select(0, indices)
        homography = ref_to_nearest_rotation[None] - torch.matmul(
            ref_to_nearest_translation[None, :, None].expand(local_distance.shape[0], 3, 1),
            local_normal[:, None, :],
        ) / local_distance[:, None, None]
        k_near, _ = _cam_k_invk_gpu(nearest, dev)
        _, invk_ref = _cam_k_invk_gpu(camera, dev)
        homography = k_near[None] @ homography @ invk_ref
        grid = citygsmvs_objective_mod.patch_warp(homography, reference_patch_pixels)
        grid[:, :, 0] = 2.0 * grid[:, :, 0] / (width - 1) - 1.0
        grid[:, :, 1] = 2.0 * grid[:, :, 1] / (height - 1) - 1.0
        nearest_values = F.grid_sample(
            context.ncc_gray[None], grid.reshape(1, -1, 1, 2), align_corners=True
        ).reshape(-1, total_patch_size)
        ncc, ncc_mask = citygsmvs_objective_mod.lncc(reference_values, nearest_values)
        accepted = ncc_mask.reshape(-1) & torch.isfinite(ncc.reshape(-1)) & torch.isfinite(selected_weights)
        if not accepted.any():
            return p_depth.new_zeros(())
        value = self.args.citygsmvs_ncc_weight * (ncc.reshape(-1) * selected_weights)[accepted].mean()
        if observer is not None:
            observer.watch_lncc_backward(value, local_normal, local_distance)
        return value

    def hooked_train_one_batch(
        gaussians,
        scene,
        batched_cameras,
        parameters_grad_buffer,
        background,
        pipe_args,
        comm_stream,
        perm_generator,
        citygsmvs_runtime=None,
    ):
        args = utils.get_args()
        iteration = utils.get_cur_iter()
        # Keep standard CLM offload during densification window + 1 finalization batch (`iters 1..1804`)
        if (
            not enable_gpu_sh
            or args.disable_auto_densification
            or iteration <= int(args.densify_until_iter) + int(args.bsz)
        ):
            return orig_train_batch(
                gaussians,
                scene,
                batched_cameras,
                parameters_grad_buffer,
                background,
                pipe_args,
                comm_stream,
                perm_generator,
                citygsmvs_runtime=citygsmvs_runtime,
            )

        was_promoted = getattr(gaussians, "_rc_sh_promoted", False)
        if not _promote_sh_to_gpu(gaussians, rc_stats, max_gpu_sh_gaussians):
            return orig_train_batch(
                gaussians,
                scene,
                batched_cameras,
                parameters_grad_buffer,
                background,
                pipe_args,
                comm_stream,
                perm_generator,
                citygsmvs_runtime=citygsmvs_runtime,
            )
        if not was_promoted and promote_ts_box[0] is None:
            torch.cuda.synchronize()
            now_ts = time.perf_counter()
            promote_ts_box[0] = now_ts
            rc_stats["pre_promote_wall_s"] = round(now_ts - hook_enter_ts, 2)

        rc_stats["gpu_sh_batches"] += 1
        gaussians._rc_post_batches += 1
        do_frest = (gaussians._rc_post_batches % sh_rest_interval) == 0

        bsz = len(batched_cameras)
        n_gaussians = int(gaussians._xyz.shape[0])
        observer = getattr(args, "_runtime_timings", None)
        filter_token = observer.cuda_start("filter_order") if observer is not None else None
        if observer is not None:
            observer.record(
                gaussians=n_gaussians,
                train_images=[camera.image_name for camera in batched_cameras],
                cpu_adam_serialized=False,
                cpu_adam_includes_signal_wait=False,
                route_c_gpu_sh=True,
                route_c_frest_updated=bool(do_frest),
            )
            observer.cuda_memory("update_begin", reset_peak=True)

        with torch.no_grad():
            xyz_gpu = gaussians.get_xyz
            opacity_gpu_origin = gaussians.get_opacity
            scaling_gpu_origin = gaussians.get_scaling
            rotation_gpu_origin = gaussians.get_rotation

            filter_cameras = list(batched_cameras)
            if citygsmvs_runtime is not None:
                for camera in batched_cameras:
                    nearest = citygsmvs_runtime.ncc_camera(camera)
                    if nearest is not None:
                        filter_cameras.append(nearest)

            raw_filters, _, _ = engine.calculate_filters(
                filter_cameras,
                xyz_gpu,
                opacity_gpu_origin,
                scaling_gpu_origin,
                rotation_gpu_origin,
            )
            filters = list(raw_filters[:bsz])
            del opacity_gpu_origin, scaling_gpu_origin, rotation_gpu_origin, raw_filters

            vis_mask = gaussians._rc_vis_mask
            vis_mask.zero_()
            for f in filters:
                vis_mask.index_fill_(0, f, True)

            slot_map = gaussians._rc_slot_map
            if do_frest:
                touched_rows = torch.nonzero(vis_mask, as_tuple=False).flatten()
                m_touched = int(touched_rows.numel())
                slot_map.index_copy_(
                    0,
                    touched_rows,
                    torch.arange(m_touched, device=xyz_gpu.device, dtype=torch.int32),
                )
                frest_grad_compact = None
            else:
                m_touched = 0
                touched_rows = None
                frest_grad_compact = vis_mask  # unused placeholder tensor reference

        if observer is not None:
            observer.cuda_end(filter_token)
            observer.record(visible_per_view=[int(f.shape[0]) for f in filters])

        ordered_cams = list(range(bsz))
        sparsity = [int(filters[i].shape[0]) / float(n_gaussians) for i in range(bsz)]
        losses = []

        for micro_idx in range(bsz):
            this_filter = filters[micro_idx]
            this_len = int(this_filter.shape[0])
            cam = batched_cameras[micro_idx]

            filtered_xyz_gpu = gaussians._xyz.detach().index_select(0, this_filter).requires_grad_(True)
            _filtered_opacity_gpu = gaussians._opacity.detach().index_select(0, this_filter).requires_grad_(True)
            _filtered_scaling_gpu = gaussians._scaling.detach().index_select(0, this_filter).requires_grad_(True)
            _filtered_rotation_gpu = gaussians._rotation.detach().index_select(0, this_filter).requires_grad_(True)

            filtered_opacity_gpu = gaussians.opacity_activation(_filtered_opacity_gpu)
            filtered_scaling_gpu = gaussians.scaling_activation(_filtered_scaling_gpu)
            filtered_rotation_gpu = gaussians.rotation_activation(_filtered_rotation_gpu)

            nearest_package = None
            if citygsmvs_runtime is not None:
                nearest_camera = citygsmvs_runtime.ncc_camera(cam)
                if nearest_camera is not None:
                    if observer is not None:
                        observer.add("neighbor_views", 1)
                    with engine.render_memory_scope(args, "neighbor_render", nearest_camera, this_len), \
                            torch.no_grad(), engine.cuda_timing(args, "neighbor_render"):
                        source_package = engine.pipeline_forward_geometry_one_step(
                            filtered_opacity_gpu.detach(),
                            filtered_scaling_gpu.detach(),
                            filtered_rotation_gpu.detach(),
                            filtered_xyz_gpu.detach(),
                            nearest_camera,
                        )
                    nearest_package = {key: source_package[key] for key in ("plane_depth", "depth_valid")}
                    del source_package

            bt_notify = getattr(engine, "_bt_notify_microbatch", None)
            forward_token = observer.cuda_start("reference_render") if observer is not None else None
            if bt_notify is not None:
                bt_notify(this_filter, cam)
                with torch.no_grad():
                    filtered_shs = sh_ext.gather_sh48_forward(
                        gaussians._rc_fdc_gpu, gaussians._rc_frest_gpu, this_filter
                    )
                with engine.render_memory_scope(args, "reference_render", cam, this_len):
                    (
                        rendered_image,
                        batched_means2D,
                        batched_radiis,
                        batched_colors_detached,
                        dirs,
                        render_package,
                    ) = engine.pipeline_forward_one_step_shs_inplace(
                        filtered_opacity_gpu,
                        filtered_scaling_gpu,
                        filtered_rotation_gpu,
                        filtered_xyz_gpu,
                        filtered_shs,
                        cam,
                        scene,
                        gaussians,
                        background,
                        pipe_args,
                        citygsmvs_runtime=citygsmvs_runtime,
                    )
            else:
                # Low-VRAM path: evaluate no-grad SH colors first and immediately free `filtered_shs`
                # (~1.2 GiB at 6.5M visible Gaussians) BEFORE `isect_tiles`, rasterization, auxiliary
                # depth/normal rendering, LNCC, and `loss.backward()`, then re-gather after backward.
                with engine.render_memory_scope(args, "reference_render", cam, this_len):
                    viewmat = cam.world_view_transform.transpose(0, 1)
                    image_width = int(utils.get_img_width())
                    image_height = int(utils.get_img_height())
                    batched_radiis, batched_means2D, batched_depths, batched_conics, _ = (
                        engine.fully_fused_projection(
                            means=filtered_xyz_gpu,
                            covars=None,
                            quats=filtered_rotation_gpu,
                            scales=filtered_scaling_gpu,
                            viewmats=viewmat.unsqueeze(0),
                            Ks=cam.K.unsqueeze(0),
                            width=image_width,
                            height=image_height,
                            packed=False,
                        )
                    )
                    batched_means2D.retain_grad()
                    with torch.no_grad():
                        batched_colors_origin = torch.empty(
                            (1, this_len, 3), device=filtered_xyz_gpu.device, dtype=torch.float32
                        )
                        cam_pos = cam.camtoworlds[:, None, :3, 3]
                        chunk_mod = getattr(engine, "_rc_chunk_sh_modulator", None)
                        sh_chunk = 262_144 if chunk_mod is not None else 1_048_576
                        for s0 in range(0, this_len, sh_chunk):
                            s1 = min(s0 + sh_chunk, this_len)
                            dirs_c = filtered_xyz_gpu[None, s0:s1, :] - cam_pos
                            shs_c = sh_ext.gather_sh48_forward(
                                gaussians._rc_fdc_gpu, gaussians._rc_frest_gpu, this_filter[s0:s1]
                            ).reshape(1, s1 - s0, 16, 3)
                            if chunk_mod is not None:
                                shs_c = chunk_mod["fwd"](gaussians, cam, this_filter[s0:s1], shs_c)
                            batched_colors_origin[:, s0:s1, :] = engine.spherical_harmonics(
                                degrees_to_use=gaussians.active_sh_degree,
                                dirs=dirs_c,
                                coeffs=shs_c,
                            )
                            del dirs_c, shs_c
                    batched_colors_detached = batched_colors_origin.detach().requires_grad_()
                    del batched_colors_origin
                    batched_colors = torch.clamp_min(batched_colors_detached + 0.5, 0.0)
                    batched_opacities = filtered_opacity_gpu.squeeze(1).unsqueeze(0)

                    tile_width = math.ceil(image_width / float(engine.TILE_SIZE))
                    tile_height = math.ceil(image_height / float(engine.TILE_SIZE))
                    _, isect_ids, flatten_ids = engine.isect_tiles(
                        means2d=batched_means2D,
                        radii=batched_radiis,
                        depths=batched_depths,
                        tile_size=engine.TILE_SIZE,
                        tile_width=tile_width,
                        tile_height=tile_height,
                        packed=False,
                    )
                    isect_offsets = engine.isect_offset_encode(isect_ids, 1, tile_width, tile_height)
                    del isect_ids, _

                    backgrounds = background.repeat(1, 1) if background is not None else None
                    rendered_image, _ = engine.rasterize_to_pixels(
                        means2d=batched_means2D,
                        conics=batched_conics,
                        colors=batched_colors,
                        opacities=batched_opacities,
                        image_width=image_width,
                        image_height=image_height,
                        tile_size=engine.TILE_SIZE,
                        isect_offsets=isect_offsets,
                        flatten_ids=flatten_ids,
                        backgrounds=backgrounds,
                    )
                    rendered_image = rendered_image.squeeze(0).permute(2, 0, 1).contiguous()
                    if citygsmvs_runtime is not None:
                        if citygsmvs_runtime.needs_auxiliary(cam):
                            render_package = engine.render_auxiliary_maps(
                                filtered_xyz_gpu,
                                filtered_scaling_gpu,
                                filtered_rotation_gpu,
                                batched_opacities,
                                cam,
                                batched_means2D,
                                batched_radiis,
                                batched_depths,
                                batched_conics,
                                isect_offsets,
                                flatten_ids,
                                image_width,
                                image_height,
                                engine.TILE_SIZE,
                                render_top_depths=citygsmvs_runtime.needs_top_depths(cam),
                                top_k=citygsmvs_runtime.args.citygsmvs_num_depth_samples,
                            )
                        else:
                            render_package = engine.minimal_auxiliary_package(
                                filtered_scaling_gpu, batched_radiis
                            )
                    else:
                        render_package = None
                    del (
                        batched_depths,
                        batched_conics,
                        batched_colors,
                        batched_opacities,
                        isect_offsets,
                        flatten_ids,
                    )
                dirs = None
                filtered_shs = None
            if observer is not None:
                observer.cuda_end(forward_token)

            loss = engine.torch_compiled_loss(rendered_image, cam.original_image)
            if citygsmvs_runtime is not None:
                loss = citygsmvs_runtime.loss(loss, render_package, nearest_package, cam)
            # Drop forward references before backward so autograd frees map buffers mid-graph
            del (
                rendered_image,
                render_package,
                nearest_package,
                filtered_opacity_gpu,
                filtered_scaling_gpu,
                filtered_rotation_gpu,
            )

            backward_token = observer.cuda_start("backward_total") if observer is not None else None
            loss.backward()
            losses.append(loss.detach())
            del loss

            if dirs is not None:
                # Fallback path when external `_bt_notify_microbatch` hook is present
                shs_grad = torch.zeros((this_len, 48), device=filtered_xyz_gpu.device, dtype=torch.float32)
                v_dirs = engine.spherical_harmonics_bwd_inplace(
                    degrees_to_use=gaussians.active_sh_degree,
                    dirs=dirs,
                    coeffs=filtered_shs.reshape(1, -1, 16, 3),
                    v_coeffs=shs_grad,
                    v_colors=batched_colors_detached.grad,
                )
                del filtered_shs
                dirs.backward(v_dirs)
                if observer is not None:
                    observer.cuda_end(backward_token)

                with torch.no_grad():
                    if micro_idx == 0:
                        gaussians._xyz.grad = torch.zeros_like(gaussians._xyz)
                        gaussians._opacity.grad = torch.zeros_like(gaussians._opacity)
                        gaussians._scaling.grad = torch.zeros_like(gaussians._scaling)
                        gaussians._rotation.grad = torch.zeros_like(gaussians._rotation)
                        if do_frest:
                            frest_grad_compact = torch.zeros(
                                (m_touched, 45), device=filtered_xyz_gpu.device, dtype=torch.float32
                            )
                    gaussians._xyz.grad.scatter_add_(0, this_filter.unsqueeze(1).expand(-1, 3), filtered_xyz_gpu.grad)
                    gaussians._opacity.grad.scatter_add_(0, this_filter.unsqueeze(1), _filtered_opacity_gpu.grad)
                    gaussians._scaling.grad.scatter_add_(0, this_filter.unsqueeze(1).expand(-1, 3), _filtered_scaling_gpu.grad)
                    gaussians._rotation.grad.scatter_add_(0, this_filter.unsqueeze(1).expand(-1, 4), _filtered_rotation_gpu.grad)
                    sh_ext.scatter_add_sh_grads(
                        shs_grad,
                        this_filter,
                        gaussians._rc_fdc_grad,
                        frest_grad_compact,
                        slot_map,
                        do_frest,
                    )
                del dirs, v_dirs, shs_grad
            else:
                # Chunked SH backward (`1M` Gaussians/chunk -> ~0.39 GiB peak instead of ~2.35 GiB)
                with torch.no_grad():
                    if micro_idx == 0:
                        gaussians._xyz.grad = torch.zeros_like(gaussians._xyz)
                        gaussians._opacity.grad = torch.zeros_like(gaussians._opacity)
                        gaussians._scaling.grad = torch.zeros_like(gaussians._scaling)
                        gaussians._rotation.grad = torch.zeros_like(gaussians._rotation)
                        if do_frest:
                            frest_grad_compact = torch.zeros(
                                (m_touched, 45), device=filtered_xyz_gpu.device, dtype=torch.float32
                            )
                    cam_pos = cam.camtoworlds[:, None, :3, 3]
                    chunk_mod = getattr(engine, "_rc_chunk_sh_modulator", None)
                    sh_chunk = 262_144 if chunk_mod is not None else 1_048_576
                    shs_grad_buf = torch.empty(
                        (min(max(this_len, 1), sh_chunk), 48),
                        device=filtered_xyz_gpu.device,
                        dtype=torch.float32,
                    )
                    xyz_det = filtered_xyz_gpu.detach()
                    v_colors_all = batched_colors_detached.grad
                    if chunk_mod is not None:
                        chunk_mod["bwd_begin"](gaussians, cam, this_filter)
                    for s0 in range(0, this_len, sh_chunk):
                        s1 = min(s0 + sh_chunk, this_len)
                        m_c = s1 - s0
                        sub_f = this_filter[s0:s1]
                        dirs_c = (xyz_det[None, s0:s1, :] - cam_pos).contiguous()
                        shs_c = sh_ext.gather_sh48_forward(
                            gaussians._rc_fdc_gpu, gaussians._rc_frest_gpu, sub_f
                        )
                        mod_ctx = None
                        if chunk_mod is not None:
                            shs_c, mod_ctx = chunk_mod["bwd_prep"](gaussians, cam, sub_f, shs_c)
                        g_c = shs_grad_buf[:m_c]
                        g_c.zero_()
                        v_col_c = v_colors_all[:, s0:s1, :].contiguous()
                        v_dirs_c = engine.spherical_harmonics_bwd_inplace(
                            degrees_to_use=gaussians.active_sh_degree,
                            dirs=dirs_c,
                            coeffs=shs_c.reshape(1, m_c, 16, 3),
                            v_coeffs=g_c,
                            v_colors=v_col_c,
                        )
                        if mod_ctx is not None:
                            chunk_mod["bwd_post"](gaussians, cam, sub_f, g_c, shs_c, mod_ctx)
                        filtered_xyz_gpu.grad[s0:s1].add_(v_dirs_c.squeeze(0))
                        sh_ext.scatter_add_sh_grads(
                            g_c,
                            sub_f,
                            gaussians._rc_fdc_grad,
                            frest_grad_compact,
                            slot_map,
                            do_frest,
                        )
                        del dirs_c, shs_c, v_col_c, v_dirs_c, mod_ctx
                    if chunk_mod is not None:
                        chunk_mod["bwd_end"](gaussians, cam)
                    del shs_grad_buf, xyz_det, v_colors_all
                    if observer is not None:
                        observer.cuda_end(backward_token)
                    gaussians._xyz.grad.scatter_add_(0, this_filter.unsqueeze(1).expand(-1, 3), filtered_xyz_gpu.grad)
                    gaussians._opacity.grad.scatter_add_(0, this_filter.unsqueeze(1), _filtered_opacity_gpu.grad)
                    gaussians._scaling.grad.scatter_add_(0, this_filter.unsqueeze(1).expand(-1, 3), _filtered_scaling_gpu.grad)
                    gaussians._rotation.grad.scatter_add_(0, this_filter.unsqueeze(1).expand(-1, 4), _filtered_rotation_gpu.grad)

            batched_means2D.grad = None
            del (
                batched_means2D,
                batched_radiis,
                batched_colors_detached,
                filtered_xyz_gpu,
                _filtered_opacity_gpu,
                _filtered_scaling_gpu,
                _filtered_rotation_gpu,
            )

        adam_token = observer.cuda_start("gpu_adam") if observer is not None else None
        inv_bsz = 1.0 / float(args.bsz)
        for param in gaussians.all_parameters()[:4]:
            if param.grad is not None:
                param.grad.mul_(inv_bsz)

        if not args.stop_update_param:
            gaussians.optimizer.gpu_adam.step(visibility=vis_mask)
            b1, b2, eps, fdc_lr, frest_lr = gaussians._rc_adam_cfg

            gaussians._rc_fdc_step += 1
            t_dc = gaussians._rc_fdc_step
            bc1_dc = 1.0 - (b1 ** t_dc)
            bc2_inv_dc = 1.0 / math.sqrt(max(1.0 - (b2 ** t_dc), 1e-16))
            sh_ext.fdc_selective_adam_inplace_zero(
                gaussians._rc_fdc_gpu,
                gaussians._rc_fdc_grad,
                gaussians._rc_fdc_m,
                gaussians._rc_fdc_v,
                vis_mask,
                -fdc_lr / bc1_dc,
                b1,
                b2,
                bc2_inv_dc,
                eps,
                inv_bsz,
            )

            if do_frest and touched_rows is not None and touched_rows.numel() > 0:
                rc_stats["gpu_frest_updates"] += 1
                gaussians._rc_frest_step += 1
                t_fr = gaussians._rc_frest_step
                bc1_fr = 1.0 - (b1 ** t_fr)
                bc2_inv_fr = 1.0 / math.sqrt(max(1.0 - (b2 ** t_fr), 1e-16))
                sh_ext.frest_bf16_selective_adam(
                    gaussians._rc_frest_gpu,
                    frest_grad_compact,
                    gaussians._rc_frest_m_bf16,
                    gaussians._rc_frest_v_bf16,
                    touched_rows,
                    -frest_lr / bc1_fr,
                    b1,
                    b2,
                    bc2_inv_fr,
                    eps,
                    inv_bsz,
                )

        gaussians.optimizer.gpu_adam.zero_grad(set_to_none=True)
        del touched_rows, frest_grad_compact
        if observer is not None:
            observer.cuda_end(adam_token)
            if getattr(observer, "active", False):
                torch.cuda.synchronize()
                observer.cuda_memory("update_end")
        return losses, ordered_cams, sparsity

    def _record_post_promote_end():
        if promote_ts_box[0] is not None and rc_stats["gpu_sh_batches"] > 0 and rc_stats["post_promote_wall_s"] is None:
            torch.cuda.synchronize()
            post_s = time.perf_counter() - promote_ts_box[0]
            rc_stats["post_promote_wall_s"] = round(post_s, 2)
            rc_stats["post_promote_ms_per_batch"] = round(1000.0 * post_s / float(rc_stats["gpu_sh_batches"]), 2)

    def hooked_save_tensors(model, parent_path):
        _record_post_promote_end()
        _sync_gpu_sh_to_cpu_pinned(model)
        return orig_save_tensors(model, parent_path)

    def hooked_capture(model, *c_args, **c_kwargs):
        _sync_gpu_sh_to_cpu_pinned(model)
        return orig_capture(model, *c_args, **c_kwargs)

    def hooked_eval_one_cam(camera, gaussians, *e_args, **e_kwargs):
        _sync_gpu_sh_to_cpu_pinned(gaussians)
        return orig_eval_cam(camera, gaussians, *e_args, **e_kwargs)

    setattr(model_class, "save_tensors", hooked_save_tensors)
    setattr(model_class, "capture", hooked_capture)
    engine.clm_offload_train_one_batch = hooked_train_one_batch
    clm_pkg.clm_offload_train_one_batch = hooked_train_one_batch
    engine.clm_offload_eval_one_cam = hooked_eval_one_cam
    clm_pkg.clm_offload_eval_one_cam = hooked_eval_one_cam
    citygsmvs_geometry.camera_rays = fast_camera_rays
    citygsmvs_rendering.camera_rays = fast_camera_rays
    citygsmvs_geometry.points_from_depth = fast_points_from_depth
    citygsmvs_objective_mod.points_from_depth = fast_points_from_depth
    ObjCls._multiview_loss = fast_multiview_loss
    try:
        yield rc_stats
    finally:
        if save_inherited:
            delattr(model_class, "save_tensors")
        else:
            setattr(model_class, "save_tensors", orig_save_tensors)
        if capture_inherited:
            delattr(model_class, "capture")
        else:
            setattr(model_class, "capture", orig_capture)
        engine.clm_offload_train_one_batch = orig_train_batch
        clm_pkg.clm_offload_train_one_batch = orig_pkg_train_batch
        engine.clm_offload_eval_one_cam = orig_eval_cam
        clm_pkg.clm_offload_eval_one_cam = orig_pkg_eval_cam
        citygsmvs_geometry.camera_rays = orig_geom_rays
        citygsmvs_rendering.camera_rays = orig_rend_rays
        citygsmvs_geometry.points_from_depth = orig_geom_pts
        citygsmvs_objective_mod.points_from_depth = orig_obj_pts
        ObjCls._multiview_loss = orig_mv_loss

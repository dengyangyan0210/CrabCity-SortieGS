#!/usr/bin/env python3
"""Prepare depth priors and inject Gaussian seeds into the BASE model."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time
import torch
import torch.nn.functional as F


def precompute_update_modulated_inv_depths(
    update_names: list[str],
    colmap_source: Path,
    da2_dir: Path,
    decoded_dir: Path,
    images_dir: Path,
    device: torch.device,
    point_max_error: float = 1.7,
    conf_min: float = 0.05,
    storage_dtype: torch.dtype = torch.float32,
    smooth_global_fallback: bool = False,
    max_depth_by_name: dict[str, float] | None = None,
    default_max_depth: float = 250.0,
    cache_dir: Path | None = None,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Precompute Stage-1 Manifold Bilaterally Modulated inverse depths `1 / Z_hat(u)`
    (`[1, H, W]` CPU tensors) for the requested training views on 1 GPU, with optional
    `mmap=True` disk caching (`~113s -> ~0.04s`).
    """
    import numpy as np
    from PIL import Image
    from continual_gs.bilateral_scale_modulation import (
        BilateralModulationConfig,
        bilateral_modulate_depth,
        read_colmap_sparse_anchors,
    )

    t0 = time.perf_counter()
    cache_pt = None
    cache_meta = None
    if cache_dir is not None:
        scales_bytes = (da2_dir / "scales.json").read_bytes()
        pts_bin = Path(colmap_source) / "sparse/0/points3D.bin"
        pts_sig = f"{pts_bin.stat().st_size}:{pts_bin.stat().st_mtime_ns}" if pts_bin.is_file() else "none"
        h = hashlib.sha256(b"stage1-modulated-inv-depths-v1")
        h.update(scales_bytes)
        h.update(f"|{Path(colmap_source).resolve()}|{pts_sig}|{point_max_error:.6f}|{conf_min:.6f}".encode("utf-8"))
        h.update(f"|{storage_dtype}|{bool(smooth_global_fallback)}|{default_max_depth:.4f}|".encode("utf-8"))
        h.update("\n".join(update_names).encode("utf-8"))
        if max_depth_by_name is not None:
            h.update(json.dumps(sorted(max_depth_by_name.items()), separators=(",", ":")).encode("utf-8"))
        key = h.hexdigest()[:16]
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_pt = cache_dir / f"mod_inv_depths_{key}.pt"
        cache_meta = cache_dir / f"mod_inv_depths_{key}.json"
        if cache_pt.is_file() and cache_meta.is_file():
            meta_obj = json.loads(cache_meta.read_text())
            payload_t = torch.load(cache_pt, map_location="cpu", mmap=True, weights_only=True)
            if isinstance(payload_t, torch.Tensor):
                stems = meta_obj["stems"]
                inv_depths_by_stem = {stem: payload_t[i] for i, stem in enumerate(stems)}
            else:
                inv_depths_by_stem = payload_t
            elapsed = time.perf_counter() - t0
            stats = dict(meta_obj["stats"])
            stats["precompute_seconds"] = round(elapsed, 3)
            stats["from_disk_cache"] = True
            print(
                f"[ModulatedDepthHook] Loaded {len(inv_depths_by_stem)} cached Stage-1 modulated inverse depths "
                f"in {elapsed:.3f}s ({cache_pt.name})",
                flush=True,
            )
            return inv_depths_by_stem, stats

    mod_cfg = BilateralModulationConfig()
    scales_map = json.loads((da2_dir / "scales.json").read_text())
    inv_dir = da2_dir / "inverse_depths"
    anchors_by_name = read_colmap_sparse_anchors(colmap_source, update_names, point_max_error)

    inv_depths_by_stem: dict[str, torch.Tensor] = {}
    valid_ratios: list[float] = []

    with torch.no_grad():
        for name in update_names:
            stem = Path(name).stem
            inv_path = inv_dir / f"{name}.npy"
            if not inv_path.is_file():
                inv_path = inv_dir / f"{stem}.npy"
            inv_raw = np.load(inv_path, allow_pickle=False).astype(np.float32)
            H, W = int(inv_raw.shape[0]), int(inv_raw.shape[1])

            raw_ds = decoded_dir / "dataset_raw" / f"{name}.raw"
            raw_flat = decoded_dir / f"{stem}.raw"
            if raw_ds.is_file():
                rgb_u8 = np.fromfile(raw_ds, dtype=np.uint8).reshape(H, W, -1)[..., :3]
            elif raw_flat.is_file():
                rgb_u8 = np.fromfile(raw_flat, dtype=np.uint8).reshape(H, W, 3)
            else:
                with Image.open(images_dir / name) as im:
                    rgb_u8 = np.array(im.convert("RGB"), dtype=np.uint8, copy=True)

            rgb_t = torch.from_numpy(rgb_u8).to(device=device, dtype=torch.float32) / 255.0
            luma_t = 0.299 * rgb_t[..., 0] + 0.587 * rgb_t[..., 1] + 0.114 * rgb_t[..., 2]

            sc_entry = scales_map.get(name, scales_map.get(stem))
            if sc_entry is None or float(sc_entry.get("scale", 0.0)) <= 0.0:
                inv_depths_by_stem[stem] = torch.zeros((1, H, W), dtype=storage_dtype)
                valid_ratios.append(0.0)
                continue

            s0, b0 = float(sc_entry["scale"]), float(sc_entry.get("offset", 0.0))
            anc = anchors_by_name[name]
            cam_w, cam_h = anc["cam_size"]
            uv_np = anc["xy"] * np.array([W / cam_w, H / cam_h], dtype=np.float32)
            z_np, err_np, sup_np = anc["z"], anc["err"], anc["support"]
            in_b = (
                np.isfinite(uv_np).all(axis=1)
                & np.isfinite(z_np)
                & (z_np > 0)
                & (uv_np[:, 0] >= 0)
                & (uv_np[:, 0] < W)
                & (uv_np[:, 1] >= 0)
                & (uv_np[:, 1] < H)
            )
            uv_np, z_np, err_np, sup_np = uv_np[in_b], z_np[in_b], err_np[in_b], sup_np[in_b]
            c_np = np.minimum(sup_np.astype(np.float32), 10.0) / (1.0 + (err_np / 1.5) ** 2)

            mod = bilateral_modulate_depth(
                torch.from_numpy(inv_raw).to(device=device),
                luma_t,
                s0,
                b0,
                torch.from_numpy(uv_np).to(device=device),
                torch.from_numpy(z_np).to(device=device),
                torch.from_numpy(c_np).to(device=device),
                cfg=mod_cfg,
            )
            z_hat = mod["z_modulated"]
            conf_w = mod["confidence"].clamp(0.0, 1.0)
            if smooth_global_fallback:
                z_glob = mod["z_global"]
                valid = (
                    mod["valid_global"]
                    & torch.isfinite(z_hat)
                    & torch.isfinite(z_glob)
                    & (z_hat > 0.1)
                    & (z_glob > 0.1)
                )
                inv_hat = z_hat.clamp_min(0.1).reciprocal()
                inv_glob = z_glob.clamp_min(0.1).reciprocal()
                inv_blend = conf_w * inv_hat + (1.0 - conf_w) * inv_glob
                inv_mod = torch.where(valid, inv_blend, torch.zeros_like(z_hat))
            else:
                z_max = float(
                    max_depth_by_name.get(name, default_max_depth)
                    if max_depth_by_name is not None
                    else default_max_depth
                )
                valid = (
                    mod["valid_global"]
                    & torch.isfinite(z_hat)
                    & (z_hat > 0.1)
                    & (z_hat < z_max)
                    & (conf_w >= float(conf_min))
                )
                inv_mod = torch.where(valid, z_hat.clamp_min(0.1).reciprocal(), torch.zeros_like(z_hat))
            inv_depths_by_stem[stem] = inv_mod.unsqueeze(0).to(device="cpu", dtype=storage_dtype).contiguous()
            valid_ratios.append(float(valid.float().mean().item()))

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    stats = {
        "modulated_view_count": len(inv_depths_by_stem),
        "storage_dtype": str(storage_dtype),
        "conf_min": float(conf_min),
        "smooth_global_fallback": bool(smooth_global_fallback),
        "mean_valid_pixel_fraction": round(sum(valid_ratios) / max(len(valid_ratios), 1), 4),
        "precompute_seconds": round(elapsed, 2),
        "from_disk_cache": False,
    }
    if cache_pt is not None and cache_meta is not None:
        stems = list(inv_depths_by_stem.keys())
        shapes = {tuple(inv_depths_by_stem[s].shape) for s in stems}
        tmp_pt = cache_pt.with_suffix(f".pt.tmp.{os.getpid()}")
        tmp_meta = cache_meta.with_suffix(f".json.tmp.{os.getpid()}")
        if len(shapes) == 1 and len(stems) > 0:
            stacked = torch.stack([inv_depths_by_stem[s] for s in stems], dim=0).contiguous()
            torch.save(stacked, tmp_pt)
        else:
            torch.save(inv_depths_by_stem, tmp_pt)
        tmp_meta.write_text(json.dumps({"stems": stems, "stats": stats}, indent=2) + "\n")
        tmp_pt.replace(cache_pt)
        tmp_meta.replace(cache_meta)
    print(
        f"[ModulatedDepthHook] Precomputed {len(inv_depths_by_stem)} Stage-1 modulated inverse depths "
        f"in {elapsed:.2f}s (mean valid={100.0 * stats['mean_valid_pixel_fraction']:.1f}%)",
        flush=True,
    )
    return inv_depths_by_stem, stats


@contextmanager
def modulated_mono_depth_hook(
    data_class,
    update_inv_depths: dict[str, torch.Tensor],
    base_stems: set[str],
    state: dict,
):
    """Provide calibrated inverse depths for both BASE and UPDATE training views."""
    orig_depth = data_class._depth
    state.setdefault(
        "mono_depth_queries",
        {"base_modulated": 0, "update_modulated": 0, "invalid_skipped": 0},
    )

    def hooked_depth(self, reference_name):
        if reference_name in self.depth_cache:
            value = self.depth_cache.pop(reference_name)
            self.depth_cache[reference_name] = value
            return value

        if reference_name in getattr(self, "invalid_depth_names", set()):
            state["mono_depth_queries"]["invalid_skipped"] += 1
            value = (None, None)
        else:
            stem = Path(reference_name).stem
            if stem in update_inv_depths:
                if stem in base_stems:
                    state["mono_depth_queries"]["base_modulated"] += 1
                else:
                    state["mono_depth_queries"]["update_modulated"] += 1
                inv_t = update_inv_depths[stem]
                if inv_t.dtype != torch.float32:
                    inv_t = inv_t.to(dtype=torch.float32)
                target_h = int(self.args.citygsmvs_image_height)
                target_w = int(self.args.citygsmvs_image_width)
                if tuple(inv_t.shape[-2:]) != (target_h, target_w):
                    inv_t = (
                        F.interpolate(inv_t.unsqueeze(0), size=(target_h, target_w), mode="nearest")
                        .squeeze(0)
                        .contiguous()
                    )
                else:
                    inv_t = inv_t.contiguous()
                value = (inv_t, None)
            else:
                raise KeyError(f"Camera stem '{stem}' ('{reference_name}') not in modulated depth map dictionary")

        self._lru_put(self.depth_cache, reference_name, value, self.args.citygsmvs_depth_cache_size)
        return value

    data_class._depth = hooked_depth
    try:
        yield
    finally:
        data_class._depth = orig_depth


def prepare_seed_tensors_from_ply(seed_ply: Path, seed_opacity: float = 0.55) -> dict:
    """Load Stage-2 `.ply` seeds and compute KNN scales + DC SH in raw parameter space."""
    import numpy as np
    import open3d as o3d
    from scipy.spatial import cKDTree

    pcd = o3d.io.read_point_cloud(str(seed_ply))
    xyz_np = np.asarray(pcd.points, dtype=np.float32)
    rgb_np = np.asarray(pcd.colors, dtype=np.float32)
    m = int(xyz_np.shape[0])
    if m == 0:
        raise ValueError(f"Empty seed point cloud: {seed_ply}")

    tree = cKDTree(xyz_np)
    dists, _ = tree.query(xyz_np, k=4, workers=8)
    knn_scale = np.clip(np.sqrt(np.mean(np.square(dists[:, 1:4]), axis=1)), 0.20, 0.85).astype(np.float32)

    SH_C0 = 0.28209479177387814
    params_np = np.zeros((m, 48), dtype=np.float32)
    params_np[:, :3] = (rgb_np - 0.5) / SH_C0

    a = float(seed_opacity)
    logit_op = float(np.log(a / (1.0 - a)))

    return {
        "count": m,
        "xyz_np": xyz_np,
        "log_scale_np": np.log(knn_scale)[:, None].repeat(3, axis=1).astype(np.float32),
        "logit_opacity": logit_op,
        "params_np": params_np,
    }


def _append_seeds_to_loaded_model(model, seed_pack: dict) -> tuple[int, int]:
    """Append Stage-2 seeds directly onto `model` parameters right after `load_tensors`,
    BEFORE `training_setup` instantiates `UnifiedAdam` (which lazily allocates Adam state
    only on the first `.step()`).
    """
    from torch import nn

    n_base = int(model._xyz.shape[0])
    m = int(seed_pack["count"])
    n_tot = n_base + m
    dev = model._xyz.device

    new_xyz = torch.from_numpy(seed_pack["xyz_np"]).to(device=dev, dtype=torch.float32).contiguous()
    new_op = torch.full((m, 1), float(seed_pack["logit_opacity"]), device=dev, dtype=torch.float32)
    new_sc = torch.from_numpy(seed_pack["log_scale_np"]).to(device=dev, dtype=torch.float32).contiguous()
    new_rot = torch.zeros((m, 4), device=dev, dtype=torch.float32)
    new_rot[:, 0] = 1.0
    new_params = torch.from_numpy(seed_pack["params_np"]).to(device="cpu", dtype=torch.float32).contiguous()

    model._xyz = nn.Parameter(torch.cat([model._xyz.detach(), new_xyz], dim=0).requires_grad_(True))
    model._opacity = nn.Parameter(torch.cat([model._opacity.detach(), new_op], dim=0).requires_grad_(True))
    model._scaling = nn.Parameter(torch.cat([model._scaling.detach(), new_sc], dim=0).requires_grad_(True))
    model._rotation = nn.Parameter(torch.cat([model._rotation.detach(), new_rot], dim=0).requires_grad_(True))

    if hasattr(model, "parameters_buffer") and model.parameters_buffer.numel() > 0:
        if int(model.parameters_buffer.shape[0]) < n_tot:
            raise RuntimeError(f"prealloc_capacity {model.parameters_buffer.shape[0]} < {n_tot}")
        model.parameters_buffer[n_base:n_tot].copy_(new_params)
        model._parameters = nn.Parameter(model.parameters_buffer[:n_tot].requires_grad_(True))
    else:
        model._parameters = nn.Parameter(
            torch.cat([model._parameters.detach(), new_params], dim=0).requires_grad_(True)
        )
    model._features_dc, model._features_rest = torch.split(model._parameters, [3, 45], dim=1)
    model.max_radii2D = torch.zeros((n_tot,), device=dev)
    if hasattr(model, "sum_visible_count_in_one_batch"):
        model.sum_visible_count_in_one_batch = torch.zeros((n_tot,), device=dev)
    return n_base, n_tot


def _assert_row_counts_consistent(
    model, expected_n: int, require_adam_state: bool = True
):
    """Fast O(1) row-alignment check across GPU/CPU parameters and UnifiedAdam states."""
    expected_n = int(expected_n)
    for attr in ("_xyz", "_opacity", "_scaling", "_rotation", "_parameters", "xyz_gradient_accum", "denom"):
        t = getattr(model, attr, None)
        if t is not None and int(t.shape[0]) != expected_n:
            raise RuntimeError(f"Row mismatch on model.{attr}: {int(t.shape[0])} != {expected_n}")
    for group in model.optimizer.param_groups:
        p = group["params"][0]
        if int(p.shape[0]) != expected_n:
            raise RuntimeError(f"Optimizer group '{group['name']}' param rows {int(p.shape[0])} != {expected_n}")
        adam = model.optimizer.gpu_adam if p.is_cuda else model.optimizer.cpu_adam
        st = adam.state.get(p)
        if st is None:
            if require_adam_state:
                raise RuntimeError(f"Missing Adam state for '{group['name']}'")
            continue
        for k in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
            v = st.get(k)
            if v is not None and int(v.shape[0]) != expected_n:
                raise RuntimeError(f"Adam state {group['name']}.{k} rows {int(v.shape[0])} != {expected_n}")

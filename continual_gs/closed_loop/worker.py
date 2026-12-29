"""Geometry update with depth-guided seeds, closed-form plasticity and co-visibility replay."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np
from PIL import Image
import torch
import torch.utils.data as tud

from continual_gs.utils.data_tools import read_names
from continual_gs.utils.lidar_sfm import read_views
from continual_gs.plasticity.plasticity_net import NSPConfig
from continual_gs.stitching.covis_stitch import (
    StitchConfig, build_covis_lncc_table, covis_lncc_hook,
    load_training_colmap_tracks, make_covis_replay_plan,
)
from .training_hooks import compact_save_and_lncc_tracker, make_sampler_class
from .grow_hooks import modulated_mono_depth_hook, prepare_seed_tensors_from_ply
from .route_c_hooks import route_c_acceleration_hooks
from continual_gs.closed_loop.fast_cpu_adam_ext import install_fast_cpu_adam
from continual_gs.closed_loop.fast_train_hooks import fast_lossless_train_hooks
from continual_gs.closed_loop.nsp_grow_hooks import nsp_grow_hooks


def load_depth_priors(path, names):
    """Losslessly restore the modulated FP16 inverse depths from row-wise uint16 differences."""
    result = {}
    stems = {Path(n).stem for n in names}
    with np.load(path, allow_pickle=False) as archive:
        if len(stems) != len(names) or stems != set(archive.files):
            raise ValueError("Depth priors must cover exactly the joint training split")
        for stem in stems:
            delta = archive[stem]
            if delta.dtype != np.uint16 or delta.ndim != 3 or delta.shape[0] != 1:
                raise ValueError(f"Invalid encoded depth map for {stem}")
            bits = np.cumsum(delta, axis=-1, dtype=np.uint16)
            result[stem] = torch.from_numpy(bits.view(np.float16))
    return result


def decode_training_images(images_dir, decoded, names):
    raw = decoded / "dataset_raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = raw / f"{Path(name).stem}.raw"
        with Image.open(images_dir / name) as image:
            if not path.exists() or path.stat().st_size != image.width * image.height * 3:
                path.write_bytes(image.convert("RGB").tobytes())


def build_train_argv(backbone, output, initial, capacity, iters, inp):
    return [
        str(backbone / "train.py"),
        "--source_path", str(inp["source"]),
        "--images", str(inp["images"]),
        "--model_path", str(output),
        "--decode_dataset_path", str(inp["decoded"]),
        "--split_mode", "experiment",
        "--eval_image_select_mode", "list",
        "--eval_image_list", str(inp["eval_list"]),
        "--llffhold", "9",
        "--eval",
        "--camera_intrinsics_mode", "colmap",
        "--clm_offload",
        "--experimental_citygsmvs_cpu_adam_overlap",
        "--sparse_adam",
        "--prealloc_capacity", str(capacity),
        "--comm_stream_priority", "-1",
        "--grid_size_H", "32",
        "--grid_size_D", "128",
        "--reorder_by_min_sparsity_at_end",
        "--dataset_cache_and_stream_mode", "load_from_disk_on_demand",
        "--num_workers", "0",
        "--sharing_strategy", "default",
        "--initial_point_cloud_downsampled_ratio", "1.0",
        "--gpu", "0",
        "--sh_degree", "3",
        "--radius_clip", "0",
        "--iterations", str(iters),
        "--bsz", "4",
        "--log_interval", "250",
        "--runtime_timing_interval", "500",
        "--runtime_timing_momentum_rows", "8192",
        "--cpu_adam_denormal_mode", "on",
        "--test_iterations", str(iters + 100000),
        "--pre_mutation_save_iterations", str(iters),
        "--num_save_images_during_eval", "0",
        "--position_lr_init", "0.0000016",
        "--position_lr_final", "0.000000016",
        "--position_lr_delay_mult", "0.01",
        "--position_lr_max_steps", "30000",
        "--feature_lr", "0.0025",
        "--opacity_lr", "0.05",
        "--scaling_lr", "0.005",
        "--rotation_lr", "0.001",
        "--lr_scale_loss", "1.0",
        "--lr_scale_pos_and_scale", "1.0",
        "--lr_scale_mode", "sqrt",
        "--lambda_dssim", "0.2",
        "--percent_dense", "0.001",
        "--densify_from_iter", "200",
        "--densify_until_iter", "1800",
        "--densification_interval", "100",
        "--densify_grad_threshold", "0.0002",
        "--opacity_reset_interval", str(max(30000,iters)+4),
        "--min_opacity", "0.005",
        "--exact_filter",
        "--citygsmvs",
        "--citygsmvs_disable_cost_volume",
        "--citygsmvs_pair_file", str(inp["pair_file"]),
        "--citygsmvs_depth_dir", str(inp["depth_dir"]),
        "--citygsmvs_depth_scale_file", str(inp["scale_file"]),
        "--citygsmvs_depth_scale_min_ratio", "0.01",
        "--citygsmvs_depth_scale_max_ratio", "5.0",
        "--citygsmvs_multi_view_num", "8",
        "--citygsmvs_multi_view_max_angle", "30",
        "--citygsmvs_multi_view_min_distance", "0.01",
        "--citygsmvs_multi_view_max_distance", "200",
        "--citygsmvs_scale_start", "0",
        "--citygsmvs_single_view_start", "1800",
        "--citygsmvs_single_view_weight", "0.015",
        "--citygsmvs_dpt_start", "200",
        "--citygsmvs_dpt_end", "9000",
        "--citygsmvs_mono_depth_stop", "24000",
        "--citygsmvs_mono_depth_normalization", "target_median",
        "--citygsmvs_mono_depth_eps", "0.000001",
        "--citygsmvs_multi_view_start", "6000",
        "--citygsmvs_depth_weight_init", "50",
        "--citygsmvs_depth_weight_final", "1",
        "--citygsmvs_patch_size", "3",
        "--citygsmvs_aux_views_per_batch", "1",
        "--citygsmvs_ncc_samples", "16384",
        "--citygsmvs_ncc_weight", "0.15",
        "--citygsmvs_gray_cache_size", "-1",
        "--citygsmvs_gray_cache_storage", "uint8",
        "--citygsmvs_camera_cache_size", "1878",
        "--citygsmvs_depth_cache_size", "2048",
        "--max_num_images_to_evaluate", "1000000000",
        "--save_tensors",
        "--end2end_time",
        "--load_pt_path", str(initial),
    ]


def run_continual_worker(*, scene_dir, initial_checkpoint, seed_ply, clm_backbone_root,
                         output_dir, gate_config, quota, prealloc_capacity, gate_mode="analytic"):
    """Run in a dedicated process. CLM sets global state and uses the first visible GPU."""
    out_dir = output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    iters = quota["phase1_iters"]
    proto_dir = scene_dir / "manifests/update_gauu_ratio01_citygsmvs_100k_v2"
    inputs = scene_dir / "training"
    images = scene_dir / "dataset/images_4"
    source = scene_dir / "dataset/aligned_source"
    joint = read_names(proto_dir / "joint_train.txt")
    base = read_names(proto_dir / "base_train.txt")
    update = read_names(proto_dir / "update_train.txt")
    forbidden = set(read_names(proto_dir / "eval.txt"))
    tracks_dir = inputs / "tracks"
    stitch_cfg = StitchConfig(alpha_unif=0.80, tau_cov=0.20, gamma_cov=0.65,
                              opt_baseline_m=40.0, max_baseline_m=175.0, max_b_slots_for_u=1,
                              base_keep_native_ncc=True, wide_stitch_until_iter=round(22000 * iters / 30000))
    tracks = load_training_colmap_tracks(tracks_dir, set(joint), forbidden)
    plan, _ = make_covis_replay_plan(
        proto_dir, tracks_dir, 100 * quota["phase1_base"] / iters, total_views=iters,
        batch_size=4, seed=0, cfg=stitch_cfg, base_quota_override=quota["phase1_base"],
        preloaded_tracks=tracks)
    (out_dir / "sampling_plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    lncc_table, _ = build_covis_lncc_table(
        base, update, tracks_dir, fallback_pair_file=inputs / "multi_view_joint.json",
        forbidden_eval_names=forbidden, cfg=stitch_cfg, preloaded_tracks=tracks)
    del tracks
    decoded = out_dir / "decoded"
    inp = dict(source=source, images=images, decoded=decoded, eval_list=proto_dir / "eval.txt",
               pair_file=inputs / "multi_view_joint.json", depth_dir=inputs, scale_file=inputs / "scales.json")
    argv = build_train_argv(clm_backbone_root, out_dir, initial_checkpoint, prealloc_capacity, iters, inp)
    (out_dir / "command.txt").write_text(" ".join(argv) + "\n")
    sys.path.insert(0, str(clm_backbone_root))
    install_fast_cpu_adam(clm_backbone_root)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    import utils.general_utils as native_utils
    import strategies.clm_offload as clm_pkg
    from strategies.clm_offload import GaussianModelCLMOffload, engine
    from citygsmvs import (
        geometry as citygsmvs_geometry,
        objective as citygsmvs_objective_mod,
        rendering as citygsmvs_rendering,
    )
    from citygsmvs.data import CityGSMVSData
    from citygsmvs.runtime import CityGSMVSRuntime

    print("Decoding training RGB and loading depth priors", flush=True)
    decode_training_images(images, decoded, joint)
    inv = load_depth_priors(inputs / "depth_priors.npz", joint)
    seed_pack = prepare_seed_tensors_from_ply(seed_ply, seed_opacity=0.55)
    base_views = read_views(source / "sparse/0", images, proto_dir / "base_train.txt")
    expected_events = [i for i in range(1, iters, 4)
                       if 200 < i < 1800 and any(j % 100 == 0 for j in range(i, i+4))]
    state = {"events": []}
    sampler_records = {"consumed": 0, "base": 0, "update": 0}
    aux_records = {"total": 0, "base": 0, "update": 0}
    base_stems = {Path(n).stem for n in base}
    update_stems = {Path(n).stem for n in update}
    old_sampler, old_argv, old_cwd = tud.RandomSampler, sys.argv, os.getcwd()
    try:
        tud.RandomSampler = make_sampler_class(tud, old_sampler, plan, base_stems, update_stems, sampler_records)
        sys.argv = argv
        os.chdir(clm_backbone_root)
        model = GaussianModelCLMOffload
        with ExitStack() as stack:
            stack.enter_context(compact_save_and_lncc_tracker(
                model, CityGSMVSRuntime, CityGSMVSData, base_stems, update_stems, aux_records,
                allow_empty_pairs=False))
            stack.enter_context(fast_lossless_train_hooks(
                model, engine, citygsmvs_rendering, CityGSMVSData, native_utils, state=state,
                decouple_neighbor_filter=True, unchunk_geometry=True))
            stack.enter_context(route_c_acceleration_hooks(
                model, clm_pkg, engine, citygsmvs_rendering, citygsmvs_geometry,
                citygsmvs_objective_mod, native_utils, state=state, enable_gpu_sh=True,
                sh_rest_interval=1, enable_gpu_lncc=True, max_gpu_sh_gaussians=30_800_000))
            stack.enter_context(covis_lncc_hook(
                CityGSMVSData, lncc_table_by_stem=lncc_table, base_stems=base_stems,
                update_stems=update_stems, state=state, wide_stitch_until_iter=stitch_cfg.wide_stitch_until_iter))
            stack.enter_context(modulated_mono_depth_hook(
                CityGSMVSData, update_inv_depths=inv, base_stems=base_stems, state=state, skip_base=False))
            stack.enter_context(nsp_grow_hooks(
                model, engine, native_utils, base_stems=base_stems, update_stems=update_stems,
                seed_pack=seed_pack, expected_events=expected_events, state=state,
                cfg=NSPConfig(**gate_config), base_views=base_views,
                citygsmvs_rendering=citygsmvs_rendering, save_net_dir=out_dir,
                gate_mode=gate_mode, gate_seed=None if gate_mode == "mlp" else 0))
            runpy.run_path(str(clm_backbone_root / "train.py"), run_name="__main__")
    finally:
        tud.RandomSampler, sys.argv = old_sampler, old_argv
        os.chdir(old_cwd)
    torch.cuda.synchronize()
    if sampler_records["consumed"] != iters or sampler_records["base"] != quota["phase1_base"]:
        raise RuntimeError(f"Unexpected camera exposures: {sampler_records}")
    snap = out_dir / "saved_tensors_pre_mutation" / f"iteration_{iters-3}"
    for name in ("xyz", "opacity", "rotation", "scaling", "parameters"):
        if not (snap / f"{name}.pt").is_file():
            raise FileNotFoundError(snap / f"{name}.pt")
    diag = state.get("nsp_final_diagnostics")
    if diag is not None and diag["gate_mode"] != gate_mode:
        raise RuntimeError("The executed gate differs from the requested gate")
    if gate_mode == "analytic":
        if iters > 1804 and not diag:
            raise RuntimeError("Missing final gate diagnostics")
        if state.get("gate_train_steps", 0) or state.get("nsp_param_count", 0):
            raise RuntimeError("The closed-form gate must run without a network")
    report = dict(gate_mode=gate_mode, gate=gate_config, gate_diagnostics=diag,
                  primary=sampler_records, auxiliary=aux_records)
    (out_dir / "geometry_stats.json").write_text(json.dumps(report, indent=2) + "\n")
    return snap

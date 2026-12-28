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

from argparse import ArgumentParser, Namespace
import sys
import os
import utils.general_utils as utils


class GroupParams:
    pass


class ParamGroup:
    def __init__(self, parser: ArgumentParser, name: str, fill_none=False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if shorthand:
                if t == bool:
                    group.add_argument(
                        "--" + key, ("-" + key[0:1]), default=value, action="store_true"
                    )
                else:
                    group.add_argument(
                        "--" + key, ("-" + key[0:1]), default=value, type=t
                    )
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                elif t == list:
                    type_to_use = int
                    if len(value) > 0:
                        type_to_use = type(value[0])
                    group.add_argument(
                        "--" + key, default=value, nargs="+", type=type_to_use
                    )
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group


class AuxiliaryParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        # ====================================================================
        # OFFLOADING CONFIGURATION
        # ====================================================================
        # There are two main offloading modes:
        # 1. NAIVE OFFLOAD: Simple baseline that loads ALL parameters to GPU,
        #    processes all cameras, then offloads ALL gradients back to CPU
        # 2. CLM OFFLOAD: Advanced retention-based offload with
        #    selective loading and overlapped communication/computation
        # ====================================================================

        # --- No Offload (GPU Baseline) ---
        self.no_offload = False  # Enable no offload mode

        # --- NAIVE Offload ---
        self.naive_offload = False  # Enable naive offload mode

        # --- CLM Offload ---
        self.clm_offload = (
            False  # Enable final offload mode (required for pipelined_offload)
        )
        self.prealloc_capacity = -1  # Pre-allocated capacity for parameters
        # --- CLM Offload Advanced Flags (you might not need to change these) ---
        self.comm_stream_priority = (
            -1
        )  # by default, use -1 as the priority of the stream
        self.grid_size_H = (
            32  # Grid size for height dimension (used in filtering/spatial hashing)
        )
        self.grid_size_D = 128  # Grid size for depth dimension
        self.reorder_by_min_sparsity_at_end = (
            True  # Reorder Gaussians by minimum sparsity at end of training
        )
        # Remove the uncontrolled RNG inside fast_tsp during reproducibility
        # experiments.  The default keeps the original timed heuristic.
        self.deterministic_microbatch_order = False
        # Run the native CPU Adam update only after the GPU work and pinned
        # gradient transfers have completed.  CityGSMVS already defaults to
        # this conservative mode; this flag also forces it for ordinary CLM.
        self.serialize_cpu_adam = False

        # --- Shared Offload Optimization Flags (used by both modes) ---
        self.sparse_adam = (
            False  # Use sparse Adam optimizer (only update visible Gaussians)
        )

        # ====================================================================
        # MEMORY MANAGEMENT
        # ====================================================================

        # ====================================================================
        # DATA LOADING & DATASET
        # ====================================================================
        self.dataset_cache_and_stream_mode = (
            "load_from_disk_on_demand"  # or "load_from_cpuram_on_demand"
        )
        self.decode_dataset_path = ""  # Path for decoded dataset storage
        self.multiprocesses_decode_dataset_to_disk = True
        self.num_workers = 0  # Number of worker threads for data loading
        self.sharing_strategy = "default"  # PyTorch multiprocessing sharing strategy: "default" ("file_descriptor"), or "file_system"
        self.llffhold = 8  # LLFF dataset hold-out value
        # ``auto`` preserves CLM-GS's legacy --eval + filename-order split.
        # Explicit reconstruction/experiment modes use CityGaussianV2's
        # COLMAP-image-id ordering and evaluation selection semantics.
        self.split_mode = "auto"
        self.eval_image_select_mode = "step"
        self.eval_ratio = 0.01
        # Optional directory of held-out RGBs or one-name-per-line manifest.
        # Use with ``--split_mode experiment --eval_image_select_mode list``.
        self.eval_image_list = ""
        # Use calibration at the decoded image resolution. The centered mode
        # is only for reproducing checkpoints trained before this correction.
        self.camera_intrinsics_mode = "colmap"

        self.initial_point_cloud_downsampled_ratio = 1.0
        # ====================================================================
        # MODEL I/O
        # ====================================================================
        self.load_ply_path = ""  # Path to load pre-trained PLY file
        self.load_ply_max = 1_000_000  # Maximum number of points to load from PLY
        self.load_pt_path = ""  # Path to load PyTorch checkpoint
        self.dense_ply_file = ""  # Path to dense PLY file
        self.start_checkpoint = ""  # Checkpoint to resume training from
        self.auto_start_checkpoint = (
            False  # Automatically find and load latest checkpoint
        )

        # ====================================================================
        # LOGGING & MONITORING
        # ====================================================================
        self.log_folder = "/tmp/gaussian_splatting"  # Folder for logging outputs
        self.log_interval = 250  # Iteration interval for logging
        self.quiet = False  # Suppress verbose output
        # Observer only: no optimizer/FTZ changes, zero disables all timings.
        self.runtime_timing_interval = 0
        self.runtime_timing_momentum_rows = 8192
        # Explicit on/off controls FTZ+DAZ inside CLM's native OpenMP workers.
        self.cpu_adam_denormal_mode = "inherit"

        # ====================================================================
        # TRAINING CONTROL & EVALUATION
        # ====================================================================
        self.test_iterations = [
            7_000,
            30_000,
        ]  # Iterations at which to run test evaluation
        self.save_iterations = []  # Iterations at which to save model
        self.pre_mutation_save_iterations = []  # Extra rendering snapshots before densify/prune/reset
        self.checkpoint_iterations = []  # Iterations at which to save checkpoints
        self.checkpoint_keep_last = 0  # 0: keep all completed checkpoints

        # ====================================================================
        # DEBUGGING & PROFILING
        # ====================================================================
        self.debug_from = -1  # Start debugging from this iteration
        self.detect_anomaly = False  # Enable PyTorch anomaly detection

        # ====================================================================
        # HARDWARE & DEVICE
        # ====================================================================
        self.gpu = 0  # GPU device ID to use

        # ====================================================================
        # DATASET-SPECIFIC FLAGS
        # ====================================================================
        self.matrixcity_ocean_mask = (
            False  # Enable ocean masking for MatrixCity dataset
        )

        # ====================================================================
        # EXPERIMENTAL / ADVANCED FLAGS
        # ====================================================================
        self.packed = False  # Use packed representation

        self.num_save_images_during_eval = 0
        # Optional experiment-owned fixed-view renderer; empty preserves the
        # original training path without importing TensorBoard.
        self.tensorboard_visualizer = ""
        self.tensorboard_interval = 200
        self.tensorboard_views = 2
        self.tensorboard_view_mode = "fixed"
        # SSIM and a reference-compatible (all-channel MSE) PSNR are cheap and
        # are always reported by train.py.  LPIPS-Alex is opt-in because it
        # adds a network forward for every validation image.
        self.eval_lpips = False
        # Exact comparison path for the designated 1222 Residence artifact:
        # clamp + torchvision-compatible 8-bit PNG quantization, followed by
        # PSNR/SSIM and LPIPS-VGG with normalize=False. Color correction is an
        # explicitly separate GT-fitted diagnostic and must not replace raw
        # model-selection metrics.
        self.eval_reference_metrics = False
        self.eval_reference_color = False
        # Empty means every scheduled test evaluation. A non-empty list keeps
        # the expensive reference path sparse (normally 40K and 100K).
        self.eval_reference_metric_iterations = []

        # ====================================================================
        # CITYGSMVS OBJECTIVE (CLM-GS framework adapter)
        # ====================================================================
        self.citygsmvs = False
        # Explicit opt-in to the original CLM-GS CPU/GPU overlap.  CityGSMVS
        # remains serialized by default until this mode has been validated on
        # the current host.
        self.experimental_citygsmvs_cpu_adam_overlap = False
        self.citygsmvs_feature_dir = ""
        self.citygsmvs_pair_file = ""
        self.citygsmvs_rebuild_pairs = False
        self.citygsmvs_feature_cache_size = 8
        self.citygsmvs_camera_cache_size = 16
        # Keep the historical 2x-camera float32 cache by default.  ``-1``
        # retains every active training image; uint8 storage can make that
        # practical for medium-sized scenes without changing returned values.
        self.citygsmvs_gray_cache_size = 0
        self.citygsmvs_gray_cache_storage = "float32"
        self.citygsmvs_depth_cache_size = 32
        self.citygsmvs_depth_dir = "depths"
        self.citygsmvs_depth_scale_file = ""
        self.citygsmvs_depth_scale_min_ratio = 0.01
        self.citygsmvs_depth_scale_max_ratio = 5.0
        self.citygsmvs_multi_view_num = 8
        self.citygsmvs_multi_view_max_angle = 30.0
        self.citygsmvs_multi_view_min_distance = 0.01
        self.citygsmvs_multi_view_max_distance = 1.5
        self.citygsmvs_feature_dim = 24
        self.citygsmvs_num_depth_samples = 8
        self.citygsmvs_cost_base_channels = 16
        self.citygsmvs_scale_start = 0
        self.citygsmvs_single_view_weight = 0.015
        # Match the effective schedule in the executable CityGSMVS training
        # path.  The direct monocular loss updates Gaussians from 10k to 15k.
        # In parallel, the cost regularizer warms up from 10k using detached
        # top-8 Gaussian depths; only its detached refined depth starts
        # supervising Gaussians after 15k.  Geometric LNCC starts after 30k.
        self.citygsmvs_single_view_start = 10_000
        self.citygsmvs_multi_view_start = 30_000
        self.citygsmvs_dpt_start = 10_000
        self.citygsmvs_dpt_end = 30_000
        # Separate the direct-mono window from the depth-weight decay horizon.
        # -1 retains the source-compatible dpt_start + 5000 stopping point.
        self.citygsmvs_mono_depth_stop = -1
        self.citygsmvs_mono_depth_normalization = "none"
        self.citygsmvs_mono_depth_eps = 1e-6
        self.citygsmvs_cost_start = 10_000
        self.citygsmvs_refined_depth_start = 15_000
        self.citygsmvs_cost_end = 30_000
        self.citygsmvs_depth_weight_init = 0.5
        self.citygsmvs_depth_weight_final = 0.01
        self.citygsmvs_patch_size = 3
        # 0 keeps source-compatible supervision on every image in the CLM
        # batch.  A positive value evaluates the expensive geometry/depth
        # chain on only that many (randomly sampled) batch views and rescales
        # it to keep the expected auxiliary gradient unchanged.
        self.citygsmvs_aux_views_per_batch = 0
        self.citygsmvs_ncc_samples = 102_400
        self.citygsmvs_ncc_weight = 0.15
        self.citygsmvs_cost_lr_init = 0.01
        self.citygsmvs_cost_lr_final = 0.005
        self.citygsmvs_cost_lr_max_steps = 30_000
        self.citygsmvs_cost_grad_clip = 10.0
        self.citygsmvs_enable_normal_grad = False
        self.citygsmvs_disable_scale_loss = False
        self.citygsmvs_disable_single_view = False
        self.citygsmvs_disable_multi_view = False
        self.citygsmvs_disable_mono_depth = False
        self.citygsmvs_disable_cost_volume = False

        # Depth-conditioned importance pruning.  This is opt-in because a
        # milestone sweep evaluates every training view and is intentionally
        # more expensive than the ordinary training batches. The generic
        # defaults follow the later 1222 source defaults (10%, 7%, 4.9% at
        # 20k/25k/30k). Historical artifacts can carry different arguments;
        # Residence-jianzhi-1_7_07_3iter is exposed by the launch script as a
        # separate 20k/30k/40k, 30%-base profile. Both adapt anchor importance
        # to this repository's flat, one-row-per-Gaussian representation.
        self.citygsmvs_depth_importance_pruning = False
        # ``on_demand`` recomputes the trained cost-volume target for every
        # pruning view. ``training_cache_global`` uses the last refined depth
        # actually produced for each view during training.  The latter is the
        # closest single-process equivalent of the source implementation's
        # stale rank-local Camera cache, but it is not an exact four-rank replay.
        self.citygsmvs_prune_depth_source = "on_demand"
        self.citygsmvs_prune_iterations = [20_000, 25_000, 30_000]
        self.citygsmvs_prune_percent = 0.1
        self.citygsmvs_prune_decay = 0.7
        # ``fixed`` preserves the source-compatible scalar baseline below.
        # ``pair_distance`` uses the metric camera-centre distance of each
        # reference/source feature pair during an on-demand pruning sweep.
        self.citygsmvs_prune_baseline_mode = "fixed"
        self.citygsmvs_prune_baseline = 0.1
        self.citygsmvs_prune_sigma_pixel_scale = 1.0
        self.citygsmvs_prune_radius_pixel_scale = 7.0
        self.citygsmvs_prune_min_valid_view_ratio = 0.99
        # A view with less than this fraction of finite, positive refined
        # depth pixels is not considered usable.  The aggregate coverage is
        # checked against the same floor after the sweep.
        self.citygsmvs_prune_min_valid_pixel_ratio = 0.01
        # Refuse to turn a failed MVS sweep into deterministic row-id pruning.
        # Smoke tests that intentionally scan only a few views may set this to
        # zero, but full-view experiments should keep the safety gate enabled.
        self.citygsmvs_prune_min_scored_gaussian_ratio = 0.05
        self.citygsmvs_prune_min_keep = 1_000
        # -1 scans the complete training split.  A positive value exists only
        # for bounded smoke tests and is reported prominently in the audit log.
        self.citygsmvs_prune_max_views = -1
        self.citygsmvs_prune_save_stats = False
        self.citygsmvs_prune_dry_run = False

        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        return g


class ModelParams(ParamGroup):
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self.radius_clip = 0.0
        self._source_path = ""
        self._model_path = "/tmp/gaussian_splatting"
        self._images = "images"
        self._white_background = False
        self.eval = False
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g


class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.debug = False
        super().__init__(parser, "Pipeline Parameters")


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000
        # Optional second-stage position schedule.  This makes it possible to
        # reproduce coarse-to-refine runs without serializing and reloading a
        # multi-GiB checkpoint merely to restart the learning-rate schedule.
        # A negative start disables the second stage.
        self.position_lr_second_stage_start = -1
        self.position_lr_second_stage_init = 0.000064
        self.position_lr_second_stage_final = 0.00000064
        self.position_lr_second_stage_max_steps = 30_000
        # A negative value keeps the original scaling learning rate.
        self.scaling_lr_second_stage = -1.0
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.lr_scale_loss = 1.0
        self.lr_scale_pos_and_scale = 1.0
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0.2
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        # A separate cutoff prevents a late opacity reset when topology updates
        # intentionally continue beyond the usual flat-3DGS densification
        # window.  -1 preserves the historical behavior (reset through
        # densify_until_iter); 0 disables periodic resets.
        self.opacity_reset_until_iter = -1
        # The stock flat-3DGS controller also removes rows whose world-space
        # scale exceeds 0.1 * scene extent after the first opacity-reset
        # interval.  Anchor adjust in the Residence reference has no such rule;
        # its Gaussian-level compatibility profile disables it explicitly.
        self.disable_flat_size_pruning = False
        # Gaussian-level analogue of the source anchor statistics: gradient
        # observations must mature past 40 before clone/split, opacity
        # observations past 80 before ordinary low-opacity pruning, and only
        # mature counters are cleared at each 100-camera topology event.
        # This currently requires CLM offload, the Residence training path.
        self.flat_reference_densification_statistics = False
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002
        self.disable_auto_densification = False
        self.random_background = False
        self.min_opacity = 0.005
        # batch_mean keeps the configured Adam hyperparameters and applies one
        # update to the mean camera gradient, matching ordinary DDP training.
        self.lr_scale_mode = "sqrt"  # linear, sqrt, accumu, or batch_mean

        # Dataset and Model save
        self.bsz = 1  # batch size.
        self.multiprocesses_image_loading = False  # Disable multiprocess image loading by default to avoid out of shared memory
        self.num_train_cameras = -1
        self.num_test_cameras = -1

        self.exact_filter = True
        self.log_cpu_adam_trailing_overhead = False
        self.cpu_adam_trailing_overhead = {
            "step": 1,
            "from_default_stream": 0.0,
            "from_comm_stream": 0.0,
        }

        self.max_num_images_to_evaluate = int(
            1e9
        )  # maximum number of images to evaluate during testing.
        super().__init__(parser, "Optimization Parameters")


class BenchmarkParams(ParamGroup):
    def __init__(self, parser):
        self.enable_timer = False  # Log running time from python side.
        self.end2end_time = True  # Log end2end training time.
        self.check_gpu_memory = False  # check gpu memory usage.
        self.check_cpu_memory = False  # check cpu memory usage.
        self.log_memory_summary = False
        self.trace_cuda_mem = False

        super().__init__(parser, "Benchmark Parameters")


class DebugParams(ParamGroup):
    def __init__(self, parser):
        self.stop_update_param = (
            False  # stop updating parameters. No optimizer.step() will be called.
        )
        self.time_image_loading = False  # Log image loading time.

        self.nsys_profile = False  # profile with nsys.
        self.nsys_profile_start_iter = 1  # profile with nsys start iteration.
        self.nsys_profile_end_iter = 1000000  # profile with nsys end iteration.
        self.drop_initial_3dgs_p = 0.0  # profile with nsys.
        self.drop_duplicate_gaussians_coeff = 1.0
        self.do_not_save = False  # Do not save model
        self.reset_each_iter = False  # Reset max memory for  each iteration
        self.save_tensors = False  # Save model parameters as .pt file

        self.reinit_ply = False

        super().__init__(parser, "Debug Parameters")


def get_combined_args(parser: ArgumentParser, auto_find_cfg_args_path=False):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        if auto_find_cfg_args_path:
            if hasattr(args_cmdline, "load_ply_path"):
                path = args_cmdline.load_ply_path
                while not os.path.exists(
                    os.path.join(path, "cfg_args")
                ) and os.path.exists(path):
                    path = os.path.join(path, "..")
                cfgfilepath = os.path.join(path, "cfg_args")
        else:
            cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k, v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)


def print_all_args(args, log_file):
    # print all arguments in a readable format, each argument in a line.
    log_file.write("arguments:\n")
    log_file.write("-" * 30 + "\n")
    for arg in vars(args):
        log_file.write("{}: {}\n".format(arg, getattr(args, arg)))
    log_file.write("-" * 30 + "\n\n")
    log_file.write("bsz: " + str(args.bsz) + "\n")


def find_latest_checkpoint(log_folder):
    checkpoint_folder = os.path.join(log_folder, "checkpoints")
    if os.path.isdir(checkpoint_folder):
        complete_checkpoints = []
        for name in os.listdir(checkpoint_folder):
            folder = os.path.join(checkpoint_folder, name)
            if not name.isdigit() or not os.path.isdir(folder):
                continue
            if os.path.isfile(os.path.join(folder, "chkpnt.pth")):
                complete_checkpoints.append((int(name), folder))
        if complete_checkpoints:
            complete_checkpoints.sort(reverse=True)
            return complete_checkpoints[0][1]
    return ""


def init_args(args):

    assert (
        sum([args.clm_offload, args.naive_offload, args.no_offload]) == 1
    ), "Exactly one of clm_offload, naive_offload, or no_offload must be True"

    if getattr(args, "experimental_citygsmvs_cpu_adam_overlap", False):
        if getattr(args, "serialize_cpu_adam", False):
            raise ValueError(
                "--experimental_citygsmvs_cpu_adam_overlap conflicts with "
                "--serialize_cpu_adam."
            )
        if not args.citygsmvs or not args.clm_offload:
            raise ValueError(
                "--experimental_citygsmvs_cpu_adam_overlap requires both "
                "--citygsmvs and --clm_offload."
            )

    if args.split_mode not in {"auto", "reconstruction", "experiment"}:
        raise ValueError(
            "--split_mode must be one of: auto, reconstruction, experiment."
        )
    if args.eval_image_select_mode not in {"step", "ratio", "list"}:
        raise ValueError(
            "--eval_image_select_mode must be one of: step, ratio, list."
        )
    eval_image_list = getattr(args, "eval_image_list", "")
    if args.eval_image_select_mode == "list":
        if args.split_mode != "experiment":
            raise ValueError(
                "--eval_image_select_mode list requires --split_mode experiment."
            )
        if not eval_image_list:
            raise ValueError(
                "--eval_image_select_mode list requires --eval_image_list."
            )
    elif eval_image_list:
        raise ValueError(
            "--eval_image_list requires --eval_image_select_mode list."
        )
    position_lr_second_stage_start = getattr(
        args, "position_lr_second_stage_start", -1
    )
    if position_lr_second_stage_start >= 0:
        assert position_lr_second_stage_start < args.iterations, (
            "--position_lr_second_stage_start must be smaller than --iterations."
        )
        assert getattr(args, "position_lr_second_stage_init", 0) > 0, (
            "--position_lr_second_stage_init must be positive."
        )
        assert getattr(args, "position_lr_second_stage_final", 0) > 0, (
            "--position_lr_second_stage_final must be positive."
        )
        assert getattr(args, "position_lr_second_stage_max_steps", 0) > 0, (
            "--position_lr_second_stage_max_steps must be positive."
        )
        scaling_lr_second_stage = getattr(args, "scaling_lr_second_stage", -1.0)
        assert scaling_lr_second_stage == -1.0 or scaling_lr_second_stage > 0, (
            "--scaling_lr_second_stage must be -1 (disabled) or positive."
        )
    if not 0.0 < args.eval_ratio < 1.0:
        raise ValueError("--eval_ratio must lie strictly between 0 and 1.")
    if getattr(args, "max_num_images_to_evaluate", 1) <= 0:
        raise ValueError("--max_num_images_to_evaluate must be positive.")
    if getattr(args, "runtime_timing_interval", 0) < 0:
        raise ValueError("--runtime_timing_interval must be nonnegative.")
    if getattr(args, "runtime_timing_momentum_rows", 8192) <= 0:
        raise ValueError("--runtime_timing_momentum_rows must be positive.")
    if getattr(args, "runtime_timing_interval", 0) and not args.clm_offload:
        raise ValueError("--runtime_timing_interval currently requires --clm_offload.")
    denormal_mode = getattr(args, "cpu_adam_denormal_mode", "inherit")
    if denormal_mode not in ("inherit", "off", "on"):
        raise ValueError("--cpu_adam_denormal_mode must be inherit, off or on.")
    if denormal_mode != "inherit" and not args.clm_offload:
        raise ValueError("--cpu_adam_denormal_mode currently requires --clm_offload.")
    if getattr(args, "opacity_reset_until_iter", -1) < -1:
        raise ValueError(
            "--opacity_reset_until_iter must be -1 (follow densification), "
            "0 (disabled), or a positive iteration."
        )
    if (
        getattr(args, "flat_reference_densification_statistics", False)
        and not args.clm_offload
    ):
        raise ValueError(
            "--flat_reference_densification_statistics currently requires "
            "--clm_offload."
        )
    if (
        getattr(args, "flat_reference_densification_statistics", False)
        and not getattr(args, "disable_flat_size_pruning", False)
    ):
        raise ValueError(
            "--flat_reference_densification_statistics requires "
            "--disable_flat_size_pruning: preserved cross-event radii are "
            "incompatible with CLM's legacy size-prune assertion, and the "
            "reference anchor path has no size prune."
        )
    if (
        getattr(args, "flat_reference_densification_statistics", False)
        and getattr(args, "opacity_reset_until_iter", -1) != 0
    ):
        raise ValueError(
            "--flat_reference_densification_statistics requires "
            "--opacity_reset_until_iter 0: the reference anchor path does "
            "not reset opacity, and carrying opacity statistics across a "
            "flat opacity reset has no reference-equivalent meaning."
        )
    if (
        getattr(args, "flat_reference_densification_statistics", False)
        and int(getattr(args, "densification_interval", 100)) != 100
    ):
        raise ValueError(
            "--flat_reference_densification_statistics requires "
            "--densification_interval 100: the strict >40/>80 maturity "
            "thresholds come from the reference 100-camera update interval."
        )
    if getattr(args, "lr_scale_mode", "sqrt") not in {
        "linear",
        "sqrt",
        "accumu",
        "batch_mean",
    }:
        raise ValueError(
            "--lr_scale_mode must be linear, sqrt, accumu, or batch_mean."
        )
    if getattr(args, "camera_intrinsics_mode", "colmap") not in {"colmap", "centered"}:
        raise ValueError("--camera_intrinsics_mode must be colmap or centered.")
    reference_metric_iterations = getattr(
        args, "eval_reference_metric_iterations", []
    )
    if any(value <= 0 for value in reference_metric_iterations):
        raise ValueError(
            "--eval_reference_metric_iterations values must be positive."
        )
    if len(set(reference_metric_iterations)) != len(reference_metric_iterations):
        raise ValueError(
            "--eval_reference_metric_iterations values must be unique."
        )
    reference_metric_iterations.sort()
    if args.split_mode == "experiment":
        # CityGaussianV2's experiment mode is the explicit equivalent of the
        # legacy CLM-GS --eval flag: validation cameras are withheld from train.
        args.eval = True
    elif args.split_mode == "reconstruction":
        if args.eval:
            raise ValueError(
                "--split_mode reconstruction conflicts with --eval; use "
                "--split_mode experiment for a held-out validation set."
            )
        args.eval = False

    if getattr(args, "citygsmvs_depth_importance_pruning", False) and not args.citygsmvs:
        raise ValueError(
            "--citygsmvs_depth_importance_pruning requires --citygsmvs; "
            "the pruning depth must come from the trained cost regularizer."
        )

    prune_depth_source = getattr(
        args, "citygsmvs_prune_depth_source", "on_demand"
    )
    if prune_depth_source not in {"on_demand", "training_cache_global"}:
        raise ValueError(
            "--citygsmvs_prune_depth_source must be one of: on_demand, "
            "training_cache_global."
        )

    if args.citygsmvs:
        assert args.citygsmvs_num_depth_samples == 8, (
            "Compatibility mode requires the source CityGSMVS top-8 depth candidates."
        )
        assert args.citygsmvs_aux_views_per_batch >= 0, (
            "--citygsmvs_aux_views_per_batch must be 0 (all views) or a positive integer."
        )
        assert 0 <= args.citygsmvs_depth_scale_min_ratio < args.citygsmvs_depth_scale_max_ratio, (
            "CityGSMVS depth-scale ratios must satisfy 0 <= min < max."
        )
        assert args.citygsmvs_ncc_samples > 0, "--citygsmvs_ncc_samples must be positive."
        assert args.citygsmvs_cost_grad_clip >= 0, (
            "--citygsmvs_cost_grad_clip must be non-negative (0 disables clipping)."
        )
        assert args.citygsmvs_cost_start < args.citygsmvs_cost_end, (
            "--citygsmvs_cost_start must be smaller than --citygsmvs_cost_end."
        )
        assert (
            args.citygsmvs_cost_start
            <= args.citygsmvs_refined_depth_start
            < args.citygsmvs_cost_end
        ), (
            "--citygsmvs_refined_depth_start must lie in the active cost-volume window."
        )
        cost_stage_is_reached = args.citygsmvs_cost_start < min(
            args.citygsmvs_cost_end, args.iterations
        )
        if cost_stage_is_reached and not args.citygsmvs_disable_cost_volume:
            feature_index = os.path.join(
                os.path.abspath(os.path.expanduser(args.citygsmvs_feature_dir)),
                "index.json",
            )
            assert args.citygsmvs_feature_dir and os.path.isfile(feature_index), (
                "CityGSMVS cost-volume training needs an extracted MASt3R feature directory "
                "containing index.json. Run tools/extract_mast3r_features.py first, or use "
                "--citygsmvs_disable_cost_volume for an explicit ablation."
            )

        if args.citygsmvs_depth_importance_pruning:
            if not args.clm_offload:
                raise ValueError(
                    "--citygsmvs_depth_importance_pruning currently requires "
                    "--clm_offload so Gaussian rows and both GPU/CPU Adam states "
                    "can be pruned atomically."
                )
            if args.citygsmvs_disable_cost_volume:
                raise ValueError(
                    "Depth-conditioned pruning requires the trained CityGSMVS "
                    "cost regularizer; it conflicts with "
                    "--citygsmvs_disable_cost_volume."
                )
            if not args.citygsmvs_prune_iterations:
                raise ValueError("--citygsmvs_prune_iterations must not be empty.")
            if any(value <= 0 for value in args.citygsmvs_prune_iterations):
                raise ValueError("CityGSMVS prune iterations must be positive.")
            if len(set(args.citygsmvs_prune_iterations)) != len(
                args.citygsmvs_prune_iterations
            ):
                raise ValueError("CityGSMVS prune iterations must be unique.")
            if not 0.0 < args.citygsmvs_prune_percent < 1.0:
                raise ValueError("--citygsmvs_prune_percent must lie in (0, 1).")
            if not 0.0 < args.citygsmvs_prune_decay <= 1.0:
                raise ValueError("--citygsmvs_prune_decay must lie in (0, 1].")
            if args.citygsmvs_prune_baseline_mode not in {
                "fixed",
                "pair_distance",
            }:
                raise ValueError(
                    "--citygsmvs_prune_baseline_mode must be one of: "
                    "fixed, pair_distance."
                )
            if (
                args.citygsmvs_prune_baseline_mode == "pair_distance"
                and prune_depth_source != "on_demand"
            ):
                raise ValueError(
                    "--citygsmvs_prune_baseline_mode pair_distance requires "
                    "--citygsmvs_prune_depth_source on_demand so the selected "
                    "source camera is available."
                )
            if args.citygsmvs_prune_baseline <= 0:
                raise ValueError("--citygsmvs_prune_baseline must be positive.")
            if args.citygsmvs_prune_sigma_pixel_scale <= 0:
                raise ValueError(
                    "--citygsmvs_prune_sigma_pixel_scale must be positive."
                )
            if args.citygsmvs_prune_radius_pixel_scale <= 0:
                raise ValueError(
                    "--citygsmvs_prune_radius_pixel_scale must be positive."
                )
            if not 0.0 <= args.citygsmvs_prune_min_valid_view_ratio <= 1.0:
                raise ValueError(
                    "--citygsmvs_prune_min_valid_view_ratio must lie in [0, 1]."
                )
            if not 0.0 <= args.citygsmvs_prune_min_valid_pixel_ratio <= 1.0:
                raise ValueError(
                    "--citygsmvs_prune_min_valid_pixel_ratio must lie in [0, 1]."
                )
            if not 0.0 <= args.citygsmvs_prune_min_scored_gaussian_ratio <= 1.0:
                raise ValueError(
                    "--citygsmvs_prune_min_scored_gaussian_ratio must lie in [0, 1]."
                )
            if args.citygsmvs_prune_min_keep < 1:
                raise ValueError("--citygsmvs_prune_min_keep must be positive.")
            if args.citygsmvs_prune_max_views == 0 or args.citygsmvs_prune_max_views < -1:
                raise ValueError(
                    "--citygsmvs_prune_max_views must be -1 or a positive integer."
                )
            # A milestone beyond the requested training horizon is harmless,
            # but sorting here makes the decay index and resume behaviour
            # deterministic.
            args.citygsmvs_prune_iterations.sort()

    # Logging are saved with where model is saved.
    args.log_folder = args.model_path

    if args.auto_start_checkpoint:
        args.start_checkpoint = find_latest_checkpoint(args.log_folder)

    # sort test_iterations
    args.test_iterations.sort()
    args.save_iterations.sort()
    args.pre_mutation_save_iterations.sort()
    if len(args.save_iterations) > 0 and args.iterations not in args.save_iterations:
        args.save_iterations.append(args.iterations)
    args.checkpoint_iterations.sort()

    # Set up global args
    utils.set_args(args)

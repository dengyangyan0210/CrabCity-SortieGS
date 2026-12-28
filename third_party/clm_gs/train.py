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

import os
import sys
import json
import gc
import psutil
import runpy
import time

# import faulthandler

# faulthandler_log = open("fault.log", "w")
# faulthandler.enable(file=faulthandler_log, all_threads=True)

import torch
import torch.multiprocessing
from torch.cuda import nvtx
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm
import torchvision

from argparse import ArgumentParser
from arguments import (
    AuxiliaryParams,
    ModelParams,
    PipelineParams,
    OptimizationParams,
    BenchmarkParams,
    DebugParams,
    print_all_args,
    init_args,
)

from scene import Scene, OffloadSceneDataset, custom_collate_fn
from strategies.naive_offload import (
    GaussianModelNaiveOffload,
    naive_offload_train_one_batch,
    naive_offload_eval_one_cam,
)
from strategies.clm_offload import (
    GaussianModelCLMOffload,
    clm_offload_train_one_batch,
    clm_offload_eval_one_cam,
)
from strategies.clm_offload.engine import should_serialize_cpu_adam
from strategies.no_offload import (
    GaussianModelNoOffload,
    baseline_accumGrads_impl,
    baseline_accumGrads_micro_step,
)

from utils.general_utils import safe_state, prepare_output_and_logger
import utils.general_utils as utils
from utils.timer import Timer, End2endTimer
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim
from utils.reference_metrics import compute_reference_metrics, reference_metric_modes
from utils.model_snapshot import snapshot_targets, save_pre_mutation_snapshot

from densification import gsplat_densification
from citygsmvs import CityGSMVSRuntime
from citygsmvs.pruning import DepthImportancePruner
from citygsmvs.timing import RuntimeTimings, host_timing
from citygsmvs import cpu_adam_runtime


_EVAL_LPIPS_MODELS = {}


def _get_eval_lpips_model(net="alex"):
    """Lazily construct one frozen LPIPS network on the active CUDA device."""
    if net not in {"alex", "vgg"}:
        raise ValueError(f"Unsupported LPIPS network: {net}")
    if net not in _EVAL_LPIPS_MODELS:
        try:
            import lpips
        except ImportError as exc:
            raise RuntimeError(
                "LPIPS evaluation requires the 'lpips' Python package."
            ) from exc
        model = lpips.LPIPS(net=net, verbose=False).cuda().eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        _EVAL_LPIPS_MODELS[net] = model
    return _EVAL_LPIPS_MODELS[net]


def training(dataset_args, opt_args, pipe_args, args, log_file):
    """
    Main training loop for Gaussian Splatting with parameter offloading.
    """

    # ============================================================================
    # STAGE 1: INITIALIZATION
    # ============================================================================

    # FIXME: add support for load_from_cpuram_on_demand
    assert args.dataset_cache_and_stream_mode in [
        "load_from_disk_on_demand"
    ], f"Only load_from_disk_on_demand is supported for now, but got {args.dataset_cache_and_stream_mode}"
    # Compile/load the matching CPU-only wrapper/kernel before optimizer creation
    # and checkpoint restore, without changing the shared installed extension.
    cpu_adam_runtime.initialize(args)
    # ------------------------------------------------------------------------
    # 1.1: Setup auxiliary tools and GPU configuration
    # ------------------------------------------------------------------------
    gc.disable()  # Disable Python GC for better performance control

    torch.cuda.set_device(args.gpu)
    timers = Timer(args)
    utils.set_timers(timers)
    prepare_output_and_logger(dataset_args)
    utils.log_cpu_memory_usage("at the beginning of training")
    start_from_this_iteration = 1

    # Configure multiprocessing sharing strategy if needed
    if args.sharing_strategy != "default":
        torch.multiprocessing.set_sharing_strategy(args.sharing_strategy)

    # ------------------------------------------------------------------------
    # 1.2: Initialize scene and gaussian model
    # ------------------------------------------------------------------------
    # Select the appropriate Gaussian model based on offload strategy
    if args.naive_offload:
        gaussians = GaussianModelNaiveOffload(sh_degree=dataset_args.sh_degree)
        utils.print_rank_0("Using GaussianModelNaiveOffload")
        log_file.write("Using GaussianModelNaiveOffload\n")
    elif args.clm_offload:
        # Automatically calculate prealloc_capacity if not specified
        if args.prealloc_capacity == -1:
            # Get available CPU memory in bytes
            available_memory = psutil.virtual_memory().available

            # Calculate capacity using formula: (remaining CPU memory × 0.7) / (48 × 4 × 4 bytes)
            # 48 = spherical harmonic coefficients, 4 = bytes per float32, 4 = (param + grad + 2 optimizer states)
            args.prealloc_capacity = (
                int((available_memory * 0.7) / (48 * 4 * 4)) // 16 * 16
            )  # round to the nearest multiple of 16

            utils.print_rank_0(
                f"Auto-calculated prealloc_capacity: {args.prealloc_capacity:,} Gaussians ({available_memory / (1024**3):.2f} GB available CPU memory)"
            )
            log_file.write(
                f"Auto-calculated prealloc_capacity: {args.prealloc_capacity:,} Gaussians ({available_memory / (1024**3):.2f} GB available CPU memory)\n"
            )
        gaussians = GaussianModelCLMOffload(sh_degree=dataset_args.sh_degree)
        utils.print_rank_0("Using GaussianModelCLMOffload")
        log_file.write("Using GaussianModelCLMOffload\n")
    elif args.no_offload:
        gaussians = GaussianModelNoOffload(sh_degree=dataset_args.sh_degree)
        utils.print_rank_0("Using GaussianModelNoOffload (no offload, GPU-only)")
        log_file.write("Using GaussianModelNoOffload (no offload, GPU-only)\n")
    else:
        raise ValueError(
            f"Invalid offload configuration: naive_offload={args.naive_offload}, clm_offload={args.clm_offload}, no_offload={args.no_offload}"
        )

    with torch.no_grad():
        scene = Scene(args, gaussians)
        gaussians.training_setup(opt_args)

        # Restore from checkpoint if specified
        if args.start_checkpoint != "":
            model_params, start_from_this_iteration = utils.load_checkpoint(args)
            # Restore-time compatibility checks need the checkpoint's actual
            # next iteration (not the parser's implicit iteration-1 default).
            args.start_iteration = int(start_from_this_iteration)
            gaussians.restore(model_params, opt_args)
            utils.print_rank_0(
                "Restored from checkpoint: {}".format(args.start_checkpoint)
            )
            log_file.write(
                "Restored from checkpoint: {}\n".format(args.start_checkpoint)
            )
            # Parameters and optimizer state have now been rebound into the CLM
            # model. Do not retain the multi-GiB deserialized container for the
            # remainder of training.
            del model_params

        scene.log_scene_info_to_file(log_file, "Scene Info Before Training")
    # Runtime resume policy needs the exact next iteration without loading the
    # multi-GiB Gaussian checkpoint a second time.
    args.start_iteration = int(start_from_this_iteration)
    utils.check_initial_gpu_memory_usage("after init and before training loop")
    citygsmvs_runtime = CityGSMVSRuntime(scene, args) if args.citygsmvs else None
    depth_importance_pruner = (
        DepthImportancePruner(
            scene,
            gaussians,
            citygsmvs_runtime,
            args,
            log_file,
            resume_iteration=start_from_this_iteration,
        )
        if args.citygsmvs_depth_importance_pruning
        else None
    )
    serialize_cpu_adam = args.clm_offload and should_serialize_cpu_adam(
        args, citygsmvs_runtime
    )
    if serialize_cpu_adam:
        message = (
            "Using serialized CPU Adam: CUDA compute and GPU-to-CPU gradient "
            "transfers finish before the native optimizer update."
        )
        utils.print_rank_0(message)
        log_file.write(message + "\n")
    elif args.clm_offload and citygsmvs_runtime is not None:
        message = (
            "WARNING: EXPERIMENTAL CityGSMVS CPU Adam overlap enabled: the "
            "native OpenMP optimizer runs concurrently with CUDA work."
        )
        utils.print_rank_0(message)
        log_file.write(message + "\n")

    # ------------------------------------------------------------------------
    # 1.3: Initialize data loader
    # ------------------------------------------------------------------------
    train_dataset = OffloadSceneDataset(scene.getTrainCamerasInfo())
    train_sampler = (
        RandomSampler(
            train_dataset,
            replacement=True,
            num_samples=opt_args.iterations * args.bsz,
        )
        if args.citygsmvs
        else None
    )
    dataloader = DataLoader(
        train_dataset,
        batch_size=args.bsz,
        # Forking a worker after CUDA initialization can corrupt the inherited
        # driver state.  Honour the existing --num_workers option; GauUv2 runs
        # use its safe default of zero.
        num_workers=args.num_workers,
        # The active CityGSMVS source path samples cameras with replacement.
        # Keep CLM-GS's epoch-wise shuffle for ordinary CLM training.
        shuffle=train_sampler is None,
        sampler=train_sampler,
        drop_last=True,  # Drop incomplete batches
        persistent_workers=args.num_workers > 0,
        pin_memory=True,  # Enable faster GPU transfers
        collate_fn=custom_collate_fn,
    )
    dataloader_iter = iter(dataloader)

    # ------------------------------------------------------------------------
    # 1.4: Initialize background and CUDA streams
    # ------------------------------------------------------------------------
    background = None
    bg_color = [1, 1, 1] if dataset_args.white_background else None

    if bg_color is not None:
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # Dedicated stream for CPU↔GPU communication (overlapped with compute)
    comm_stream = torch.cuda.Stream(device=args.gpu, priority=args.comm_stream_priority)

    # ------------------------------------------------------------------------
    # 1.5: Initialize training loop state
    # ------------------------------------------------------------------------
    end2end_timers = End2endTimer(args)
    end2end_timers.start()
    progress_bar = tqdm(range(1, opt_args.iterations + 1), desc="Training progress")
    progress_bar.update(start_from_this_iteration - 1)
    num_trained_batches = 0
    runtime_timings = None
    if args.runtime_timing_interval > 0:
        runtime_timings = RuntimeTimings(args, start_from_this_iteration)
        args._runtime_timings = runtime_timings
        print(f"[Runtime] sampled stage timings: {runtime_timings.path}; "
              f"interval={args.runtime_timing_interval} exposures; "
              f"CPUAdam denormal_mode={args.cpu_adam_denormal_mode}.", flush=True)

    # Random number generator for camera ordering in retention-based offloading
    perm_generator = torch.Generator(device="cuda")
    perm_generator.manual_seed(1)

    # Training state variables
    ema_loss_for_log = 0
    visualizer = None
    if args.tensorboard_visualizer:
        visualizer_class = runpy.run_path(args.tensorboard_visualizer)["TrainingVisualizer"]
        visualizer = visualizer_class(scene, args)
    means3D_all = None  # Handle to means3D on GPU (for densification)
    send2gpu_filter = None  # Handle to send2gpu_filter on GPU
    send2gpu_filter_cpu = None  # Handle to send2gpu_filter on CPU
    # ============================================================================
    # STAGE 2: MAIN TRAINING LOOP
    # ============================================================================
    for iteration in range(
        start_from_this_iteration, opt_args.iterations + 1, args.bsz
    ):
        # # rewrite the checking iterations
        # ------------------------------------------------------------------------
        # 2.1: Iteration setup and profiling
        # ------------------------------------------------------------------------
        # Optional: trace CUDA memory usage for debugging
        if args.trace_cuda_mem:
            if (iteration % args.log_interval) == 1 or (
                iteration % args.densification_interval
            ) == 0:
                torch.cuda.memory._record_memory_history()
                log_file.write(
                    "[ITER {}] Tracing cuda memory usage.\n".format(iteration)
                )

        # Update progress bar and iteration state
        if iteration // args.bsz % 30 == 0:
            progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
        progress_bar.update(args.bsz)
        utils.set_cur_iter(iteration)
        gaussians.update_learning_rate(iteration)  # Learning rate scheduling
        num_trained_batches += 1

        # Optional: reset memory tracking for per-iteration profiling
        if args.reset_each_iter:
            torch.cuda.reset_max_memory_cached()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.reset_max_memory_allocated()

        # Start timing this iteration
        if runtime_timings is not None:
            runtime_timings.begin_batch(iteration)
        timers.clear()
        timers.start("[iteration end2end]")

        # Optional: NSight Systems profiling
        if args.nsys_profile:
            if iteration == args.nsys_profile_start_iter:
                torch.cuda.cudart().cudaProfilerStart()
            if (
                iteration == args.nsys_profile_end_iter
                or iteration == opt_args.iterations
            ):
                torch.cuda.cudart().cudaProfilerStop()
            if (
                iteration >= args.nsys_profile_start_iter
                and iteration < args.nsys_profile_end_iter
            ):
                nvtx.range_push(f"iteration[{iteration},{iteration+args.bsz})")

        # Gradually increase spherical harmonics degree (every 1000 iterations)
        if utils.check_update_at_this_iter(iteration, args.bsz, 1000, 0):
            gaussians.oneupSHdegree()

        # ------------------------------------------------------------------------
        # 2.2: Load training data (camera images)
        # ------------------------------------------------------------------------
        timers.start("dataloader: load the next image from disk and decode")
        try:
            batched_cameras = next(dataloader_iter)
        except StopIteration:
            # Reached end of dataset, restart from beginning
            dataloader_iter = iter(dataloader)
            batched_cameras = next(dataloader_iter)
        timers.stop("dataloader: load the next image from disk and decode")

        # Assign unique IDs within the batch (for tracking)
        # TODO: camera.uid should be the id within a batch. Currently we use a postfix as workaround.
        for uid, c in enumerate(batched_cameras):
            c.uid = uid

        # ------------------------------------------------------------------------
        # 2.3: Transfer camera matrices to GPU
        # ------------------------------------------------------------------------
        timers.start("send cam matrices to gpu")
        # Transfer world-view and projection transforms
        for camera in batched_cameras:
            camera.world_view_transform = camera.world_view_transform.cuda()
            camera.full_proj_transform = camera.full_proj_transform.cuda()

        # Create camera intrinsics (K matrix) and compute camera-to-world transforms
        batched_world_view_transform = []
        for camera in batched_cameras:
            camera.K = camera.create_k_on_gpu()
            batched_world_view_transform.append(
                camera.world_view_transform.transpose(0, 1)
            )

        # Batch process: compute inverse transforms for all cameras
        batched_world_view_transform = torch.stack(batched_world_view_transform)
        batched_world_view_transform_inverse = torch.inverse(
            batched_world_view_transform
        )
        batched_world_view_transform_inverse = torch.unbind(
            batched_world_view_transform_inverse, dim=0
        )

        # Store camera-to-world transforms (for view direction computation)
        for camera, wvt in zip(batched_cameras, batched_world_view_transform_inverse):
            camera.camtoworlds = wvt.unsqueeze(0)
        # TODO: maybe we can save them on GPU during initialization. After all, they do not take up lots of memory.
        timers.stop("send cam matrices to gpu")

        # ------------------------------------------------------------------------
        # 2.4: Load ground-truth images to GPU
        # ------------------------------------------------------------------------
        with torch.no_grad():
            timers.start("load_cameras")
            for camera in batched_cameras:
                camera.original_image = camera.original_image_backup.cuda()
            timers.stop("load_cameras")
        if citygsmvs_runtime is not None:
            with host_timing(args, "citygsmvs_prepare"):
                citygsmvs_runtime.begin_batch(batched_cameras, iteration)
        # ------------------------------------------------------------------------
        # 2.5: Forward/Backward Pass - Choose offloading strategy
        # ------------------------------------------------------------------------
        if args.naive_offload:
            # BASELINE: Simple bulk parameter transfer strategy
            # Load all params → process all cameras → offload all gradients
            N = gaussians._xyz.shape[0]

            losses, visibility = naive_offload_train_one_batch(
                gaussians,
                scene,
                batched_cameras,
                background,
                sparse_adam=args.sparse_adam,
                citygsmvs_runtime=citygsmvs_runtime,
            )
            batched_screenspace_pkg = {}

            # Aggregate and log losses
            timers.start("sync_loss_and_log")
            batched_losses = torch.stack(losses)
            batched_loss_cpu = batched_losses.cpu().numpy()

            # Exponential moving average for smoother loss tracking
            ema_loss_for_log = (
                batched_loss_cpu.mean()
                if ema_loss_for_log is None
                else 0.6 * ema_loss_for_log + 0.4 * batched_loss_cpu.mean()
            )

            # Update dataset statistics (for adaptive sampling)
            train_dataset.update_losses(batched_loss_cpu)

            # Log iteration results
            batched_loss_cpu = [round(loss, 6) for loss in batched_loss_cpu]
            log_string = "iteration[{},{}), loss: {} image: {}\n".format(
                iteration,
                iteration + args.bsz,
                batched_loss_cpu,
                [viewpoint_cam.image_name for viewpoint_cam in batched_cameras],
            )
            log_file.write(log_string)

        elif args.clm_offload:
            # OPTIMIZED: Retention-based parameter offloading with overlapped comm/compute
            # Selective loading → retention across cameras → concurrent CPU Adam
            assert args.bsz > 1, "Pipelined offload requires batch size > 1"

            N = gaussians._xyz.shape[0]

            losses, ordered_cams, sparsity = clm_offload_train_one_batch(
                gaussians,
                scene,
                batched_cameras,
                gaussians.parameters_grad_buffer,
                background,
                pipe_args,
                comm_stream,
                perm_generator,
                citygsmvs_runtime=citygsmvs_runtime,
            )

            batched_screenspace_pkg = {}
            # Reorder cameras to match the optimized processing order
            batched_cameras = [batched_cameras[i] for i in ordered_cams]

            # Aggregate and log losses
            timers.start("sync_loss_and_log")
            batched_losses = torch.stack(losses)
            batched_loss_cpu = batched_losses.cpu().numpy()

            # Exponential moving average for smoother loss tracking
            ema_loss_for_log = (
                batched_loss_cpu.mean()
                if ema_loss_for_log is None
                else 0.6 * ema_loss_for_log + 0.4 * batched_loss_cpu.mean()
            )

            # Update dataset statistics (for adaptive sampling)
            train_dataset.update_losses(batched_loss_cpu)

            # Log iteration results (including sparsity metric)
            batched_loss_cpu = [round(loss, 6) for loss in batched_loss_cpu]
            log_string = "iteration[{},{}), loss: {} sparsity: {} image: {}\n".format(
                iteration,
                iteration + args.bsz,
                batched_loss_cpu,
                sparsity,  # Measures parameter reuse efficiency
                [viewpoint_cam.image_name for viewpoint_cam in batched_cameras],
            )
            log_file.write(log_string)

        elif args.no_offload:  # This is GPU baseline.
            losses, visibility = baseline_accumGrads_impl(
                gaussians,
                scene,
                batched_cameras,
                background,
                sparse_adam=args.sparse_adam,
                citygsmvs_runtime=citygsmvs_runtime,
            )
            batched_screenspace_pkg = {}

            batched_loss = torch.stack(losses)
            batched_loss_cpu = batched_loss.cpu().numpy()
            ema_loss_for_log = (
                batched_loss_cpu.mean()
                if ema_loss_for_log is None
                else 0.6 * ema_loss_for_log + 0.4 * batched_loss_cpu.mean()
            )
            # Update Epoch Statistics
            train_dataset.update_losses(batched_loss_cpu)
            # Logging
            batched_loss_cpu = [round(loss, 6) for loss in batched_loss_cpu]
            log_string = "iteration[{},{}) loss: {} image: {}\n".format(
                iteration,
                iteration + args.bsz,
                batched_loss_cpu,
                [viewpoint_cam.image_name for viewpoint_cam in batched_cameras],
            )
            log_file.write(log_string)
        else:
            raise ValueError("Invalid configuration")

        if citygsmvs_runtime is not None:
            citygsmvs_runtime.finish_batch()

        if runtime_timings is not None and runtime_timings.active:
            runtime_timings.record(
                train_update_ms=1000 * (time.perf_counter() - runtime_timings.started),
                images=[camera.image_name for camera in batched_cameras],
                loss_per_view=[float(value) for value in batched_loss_cpu],
            )

        with torch.no_grad():
            # ------------------------------------------------------------------------
            # 2.6: Periodic evaluation on validation set
            # ------------------------------------------------------------------------
            end2end_timers.stop()
            evaluated_target = training_report(
                iteration,
                l1_loss,
                args.test_iterations,
                scene,
                pipe_args,
                background,
            )
            end2end_timers.start()

            # Match the weights just evaluated, BEFORE any topology/opacity
            # mutation. In CLM the optimizer step has already completed inside
            # the engine; a final-batch reset otherwise destroys the export
            # with no remaining training steps to recover its opacity.
            pre_mutation_snapshot = None
            targets = snapshot_targets(
                iteration, args.bsz, args.pre_mutation_save_iterations
            )
            if targets and not args.do_not_save:
                end2end_timers.stop()
                pre_mutation_snapshot = save_pre_mutation_snapshot(
                    scene, iteration, args.bsz, targets, citygsmvs_runtime
                )
                message = f"[ITER {iteration}] Saved pre-mutation Gaussians: {pre_mutation_snapshot}"
                utils.print_rank_0(message)
                log_file.write(message + "\n")
                if visualizer is not None and getattr(visualizer, "view_mode", "fixed") != "current_train":
                    visualizer.log(iteration, background, ema_loss_for_log)
                end2end_timers.start()

            if visualizer is not None and getattr(visualizer, "view_mode", "fixed") == "current_train":
                visualizer.log(iteration, background, ema_loss_for_log,
                               training_cameras=batched_cameras)

            # ------------------------------------------------------------------------
            # 2.7: Adaptive densification (add/split/prune gaussians)
            # ------------------------------------------------------------------------
            gsplat_densification(iteration, scene, gaussians, batched_screenspace_pkg)

            # The reference implementation applies its scheduled importance
            # prune after ordinary densification and before publishing a model
            # or checkpoint.  At this point CLM's split GPU/CPU Adam update and
            # all CUDA streams have completed, so changing global row ids is
            # safe.  The pruner returns True only when it actually mutates rows.
            importance_pruned = (
                depth_importance_pruner.maybe_prune(iteration)
                if depth_importance_pruner is not None
                else False
            )

            # Perform actual densification at specified intervals
            if (
                not args.disable_auto_densification
                and iteration <= args.densify_until_iter
                and iteration > args.densify_from_iter
                and utils.check_update_at_this_iter(
                    iteration, args.bsz, args.densification_interval, 0
                )
            ):
                # Invalidate cached data (gaussians may be added/removed)
                means3D_all = None
                send2gpu_filter = None
                send2gpu_filter_cpu = None
            if importance_pruned:
                means3D_all = None
                send2gpu_filter = None
                send2gpu_filter_cpu = None
                # When the nominal pruning milestone was scheduled for EVAL,
                # record an immediate post-mutation measurement as a separate
                # phase.  This avoids conflating the pre-prune metric with the
                # model/checkpoint published later in the same batch.
                if evaluated_target == depth_importance_pruner.last_event_target:
                    end2end_timers.stop()
                    training_report(
                        iteration,
                        l1_loss,
                        args.test_iterations,
                        scene,
                        pipe_args,
                        background,
                        forced_scheduled_iteration=evaluated_target,
                        evaluation_phase="post_prune",
                    )
                    end2end_timers.start()

            # ------------------------------------------------------------------------
            # 2.8: Free temporary activation states
            # ------------------------------------------------------------------------
            batched_screenspace_pkg = None
            batched_image = None
            batched_compute_locally = None

            # ------------------------------------------------------------------------
            # 2.9: Save trained gaussians (if at save iteration)
            # ------------------------------------------------------------------------
            if any(
                [
                    iteration <= save_iteration < iteration + args.bsz
                    for save_iteration in args.save_iterations
                ]
            ):
                utils.print_rank_0("\n[ITER {}] Saving End2end".format(iteration))
                end2end_timers.stop()
                # Report work performed in this process. Using the absolute
                # iteration makes resumed runs claim impossible throughput
                # (for example 12009 / 268 s instead of 2008 / 268 s).
                end2end_timers.print_time(log_file, num_trained_batches * args.bsz)

                if not args.do_not_save:
                    utils.print_rank_0("\n[ITER {}] Saving Gaussians".format(iteration))
                    log_file.write("[ITER {}] Saving Gaussians\n".format(iteration))

                    if args.save_tensors:
                        # Save as PyTorch tensors (.pt format) for faster loading
                        utils.print_rank_0(
                            "NOTE: Saving model as .pt files instead of .ply file."
                        )
                        scene.save_tensors(iteration)
                    else:
                        # Save as PLY point cloud (standard format)
                        scene.save(iteration)
                    if citygsmvs_runtime is not None:
                        citygsmvs_runtime.save(
                            os.path.join(scene.model_path, "citygsmvs", f"iteration_{iteration}")
                        )

                end2end_timers.start()

            # ------------------------------------------------------------------------
            # 2.10: Save training checkpoint (for resuming)
            # ------------------------------------------------------------------------
            if any(
                [
                    iteration <= checkpoint_iteration < iteration + args.bsz
                    for checkpoint_iteration in args.checkpoint_iterations
                ]
            ):
                end2end_timers.stop()
                utils.print_rank_0("\n[ITER {}] Saving Checkpoint".format(iteration))
                log_file.write("[ITER {}] Saving Checkpoint\n".format(iteration))

                save_folder = scene.model_path + "/checkpoints/" + str(iteration) + "/"
                os.makedirs(save_folder, exist_ok=True)
                # Save the auxiliary state first; atomically publishing
                # chkpnt.pth last makes that file the completion marker used by
                # --auto_start_checkpoint.
                if citygsmvs_runtime is not None:
                    citygsmvs_runtime.save(save_folder)
                if depth_importance_pruner is not None:
                    depth_importance_pruner.save_checkpoint_state(save_folder)
                utils.atomic_torch_save(
                    (
                        # The CLM engine has finished its CPU/GPU optimizer
                        # work. Borrow compact CPU Adam state until this
                        # synchronous save returns, instead of cloning it all.
                        gaussians.capture(copy_cpu_tensors=False)
                        if args.clm_offload else gaussians.capture(),
                        iteration + args.bsz,
                    ),  # Model state + iteration number
                    save_folder + "/chkpnt.pth",
                )
                utils.prune_completed_checkpoints(
                    os.path.join(scene.model_path, "checkpoints"), args.checkpoint_keep_last
                )
                end2end_timers.start()

            # ------------------------------------------------------------------------
            # 2.11: Optimizer step (for non-overlapped strategies only)
            # ------------------------------------------------------------------------
            # Note: For clm_offload and naive_offload, optimizer step
            # is performed inside their respective engine implementations
            if (
                iteration < opt_args.iterations
                and not args.clm_offload
                and not args.naive_offload
            ):
                timers.start("optimizer_step")

                # Scale gradients by batch size (unless using gradient accumulation mode)
                torch.cuda.nvtx.range_push("scale grad")
                if args.lr_scale_mode != "accumu":
                    for param in gaussians.all_parameters():
                        if param.grad is not None:
                            param.grad /= args.bsz
                torch.cuda.nvtx.range_pop()

                # Apply optimizer update
                if not args.stop_update_param:
                    torch.cuda.nvtx.range_push("optimizer step")
                    if args.sparse_adam:
                        # Sparse Adam: only update parameters that received gradients
                        if args.naive_offload:
                            sparse_indices = (
                                torch.nonzero(visibility.squeeze())
                                .flatten()
                                .to(torch.int32)
                            )
                            sparse_indices = sparse_indices.to("cpu")
                            gaussians.optimizer.sparse_step(
                                sparse_indices=sparse_indices
                            )
                        elif args.clm_offload:
                            gaussians.optimizer.step(visibility=visibility)
                        else:
                            raise ValueError("Invalid offload value")
                        del visibility
                    else:
                        # Dense Adam: update all parameters
                        gaussians.optimizer.step()
                    torch.cuda.nvtx.range_pop()

                # Clear gradients for next iteration
                torch.cuda.nvtx.range_push("zero_grad")
                gaussians.optimizer.zero_grad(set_to_none=True)
                torch.cuda.nvtx.range_pop()
                timers.stop("optimizer_step")
                utils.check_initial_gpu_memory_usage("after optimizer step")

                # Clear gradient buffer for offloading strategies
                if args.clm_offload:
                    timers.start("zero out grads")
                    gaussians.parameters_grad_buffer[:N, :].zero_()
                    timers.stop("zero out grads")

        # ------------------------------------------------------------------------
        # 2.12: Iteration cleanup
        # ------------------------------------------------------------------------
        torch.cuda.synchronize()  # Ensure all GPU operations are complete

        if (visualizer is not None and pre_mutation_snapshot is None
                and getattr(visualizer, "view_mode", "fixed") != "current_train"):
            visualizer.log(iteration, background, ema_loss_for_log)

        # Release camera image memory
        for viewpoint_cam in batched_cameras:
            viewpoint_cam.original_image = None

        # End profiling range if active
        if args.nsys_profile:
            if (
                iteration >= args.nsys_profile_start_iter
                and iteration < args.nsys_profile_end_iter
            ):
                nvtx.range_pop()

        # Print timing statistics
        if utils.check_enable_python_timer():
            timers.stop("[iteration end2end]")
            timers.printTimers(iteration, mode="sum")

        # Dump CUDA memory trace if enabled
        if args.trace_cuda_mem:
            if (iteration % args.log_interval) == 1 or (
                iteration % args.densification_interval
            ) == 0:
                dump_name = args.model_path + f"/trace_dump/iter={iteration}"
                torch.cuda.memory._dump_snapshot(filename=dump_name)
                torch.cuda.memory._record_memory_history(enabled=None)

        utils.memory_report("at the end of the iteration")
        log_file.flush()

        if runtime_timings is not None:
            runtime_timings.finish_batch(gaussians)

    # ============================================================================
    # STAGE 3: POST-TRAINING CLEANUP AND REPORTING
    # ============================================================================

    # Clean up CUDA resources
    if visualizer is not None:
        visualizer.close()
    del comm_stream

    # Print final timing statistics
    if opt_args.iterations not in args.save_iterations:
        end2end_timers.print_time(log_file, num_trained_batches * args.bsz)

    # Log peak memory usage
    log_file.write(
        "Max Memory usage: {} GB.\n".format(
            torch.cuda.max_memory_allocated() / 1024 / 1024 / 1024
        )
    )

    # Close progress bar and clean up scene
    progress_bar.close()
    scene.clean_up()

    # Stop profiler if active
    if args.nsys_profile:
        torch.cuda.cudart().cudaProfilerStop()

    # Log CPU Adam trailing overhead statistics (if measured)
    if args.log_cpu_adam_trailing_overhead:
        # Calculate average overhead (excluding first 3 warmup iterations)
        average_cpu_adam_trailing_from_default_stream = args.cpu_adam_trailing_overhead[
            "from_default_stream"
        ] / (args.cpu_adam_trailing_overhead["step"] - 3)
        average_cpu_adam_trailing_from_comm_stream = args.cpu_adam_trailing_overhead[
            "from_comm_stream"
        ] / (args.cpu_adam_trailing_overhead["step"] - 3)

        # Trailing overhead: time spent waiting for CPU Adam to finish after GPU is done
        log_file.write(
            "CPU Adam trailing [from default stream]: {} ms.\n".format(
                average_cpu_adam_trailing_from_default_stream
            )
        )
        log_file.write(
            "CPU Adam trailing [from comm stream]: {} ms.\n".format(
                average_cpu_adam_trailing_from_comm_stream
            )
        )


def training_report(
    iteration,
    l1_loss,
    testing_iterations,
    scene: Scene,
    pipe_args,
    background,
    forced_scheduled_iteration=None,
    evaluation_phase="scheduled_pre_mutation",
):
    args = utils.get_args()
    log_file = utils.get_log_file()
    scheduled_iteration = None
    # Report test and samples of training set
    if forced_scheduled_iteration is None:
        while len(testing_iterations) > 0 and iteration > testing_iterations[0]:
            testing_iterations.pop(0)
        should_evaluate = len(testing_iterations) > 0 and utils.check_update_at_this_iter(
            iteration, utils.get_args().bsz, testing_iterations[0], 0
        )
    else:
        should_evaluate = True
    if should_evaluate:
        scheduled_iteration = (
            testing_iterations.pop(0)
            if forced_scheduled_iteration is None
            else int(forced_scheduled_iteration)
        )
        utils.print_rank_0(
            "\n[ITER {}] Start Testing ({})".format(iteration, evaluation_phase)
        )

        # CLM-GS evaluates cameras through OffloadSceneDataset, which consumes
        # CameraInfo objects.  When --eval is disabled, Scene intentionally leaves
        # test_cameras_info as None; do not treat that training-only configuration
        # as an error at a scheduled reporting iteration.
        validation_configs = []
        test_cameras_info = scene.getTestCamerasInfo()
        if test_cameras_info is not None and len(test_cameras_info) > 0:
            validation_configs.append(
                {
                    "name": "test",
                    "cameras_info": test_cameras_info,
                    "num_cameras": len(test_cameras_info),
                }
            )
        else:
            skip_message = (
                "[ITER {}] Skipping test evaluation: no test cameras are available "
                "(enable --eval or use --split_mode experiment to create a "
                "hold-out split).".format(iteration)
            )
            utils.print_rank_0(skip_message)
            log_file.write(skip_message + "\n")

        train_cameras_info = scene.getTrainCamerasInfo()
        if train_cameras_info is not None and len(train_cameras_info) > 0:
            validation_configs.append(
                {
                    "name": "train",
                    "cameras_info": train_cameras_info,
                    "num_cameras": max(len(train_cameras_info) // args.llffhold, 1),
                }
            )
        else:
            skip_message = (
                "[ITER {}] Skipping train evaluation: no training cameras are "
                "available.".format(iteration)
            )
            utils.print_rank_0(skip_message)
            log_file.write(skip_message + "\n")

        # init workload division strategy
        for config in validation_configs:
            # Dataset is offloaded to disk
            l1_test = 0.0
            l1_ref_test = 0.0
            psnr_legacy_test = 0.0
            psnr_ref_test = 0.0
            ssim_test = 0.0
            lpips_test = 0.0
            reference_metric_sums = {
                "psnr_png": 0.0,
                "ssim_png": 0.0,
                "lpips_vgg_png": 0.0,
                "psnr_color": 0.0,
                "ssim_color": 0.0,
                "lpips_vgg_color": 0.0,
            }
            per_view_records = []
            compute_lpips = args.eval_lpips and config["name"] == "test"
            lpips_model = (
                _get_eval_lpips_model("alex") if compute_lpips else None
            )
            # The archived comparable renders are pre-mutation. The GT-fitted
            # quadratic diagnostic is extremely expensive at full resolution
            # and has no historical post-prune counterpart, so do not repeat
            # it for the diagnostic post-prune report. Raw PNG/VGG metrics are
            # still computed for both phases.
            compute_reference, compute_reference_color = reference_metric_modes(
                split=config["name"],
                scheduled_iteration=scheduled_iteration,
                iteration_filter=args.eval_reference_metric_iterations,
                raw_enabled=args.eval_reference_metrics,
                color_enabled=args.eval_reference_color,
                evaluation_phase=evaluation_phase,
            )
            reference_lpips_model = (
                _get_eval_lpips_model("vgg") if compute_reference else None
            )

            # TODO: if not divisible by world size
            num_cameras = min(config["num_cameras"], args.max_num_images_to_evaluate)
            eval_dataset = OffloadSceneDataset(config["cameras_info"])
            # Evaluation happens after CUDA is initialized.  Keep it in the
            # main process so no forked worker inherits a live CUDA context.
            dataloader = DataLoader(
                eval_dataset,
                batch_size=1,
                # shuffle=True,
                num_workers=0,
                pin_memory=True,
                collate_fn=custom_collate_fn,
            )
            dataloader_iter = iter(dataloader)

            for idx in range(1, num_cameras + 1, 1):
                num_camera_to_load = min(1, num_cameras - idx + 1)
                # FIXME: may have problems when bsz > 1
                try:
                    batched_cameras = next(dataloader_iter)
                except StopIteration:
                    dataloader_iter = iter(dataloader)
                    batched_cameras = next(dataloader_iter)
                # batched_cameras = eval_dataset.get_batched_cameras(
                #     num_camera_to_load
                # )
                # Load ground-truth images to GPU
                for camera in batched_cameras:
                    camera.original_image = camera.original_image_backup.cuda()

                batched_image = []
                for cam_id, camera in enumerate(batched_cameras):
                    # FIXME: quick workaround for verifying the correctness
                    camera.world_view_transform = camera.world_view_transform.cuda()
                    camera.full_proj_transform = camera.full_proj_transform.cuda()
                    camera.K = camera.create_k_on_gpu()
                    camera.camtoworlds = torch.inverse(
                        camera.world_view_transform.transpose(0, 1)
                    ).unsqueeze(0)

                    if args.naive_offload:
                        rendered_image = naive_offload_eval_one_cam(
                            camera=camera,
                            gaussians=scene.gaussians,
                            background=background,
                            scene=scene,
                        )
                        batched_image.append(rendered_image)

                    elif args.clm_offload:
                        rendered_image = clm_offload_eval_one_cam(
                            camera=camera,
                            gaussians=scene.gaussians,
                            background=background,
                            scene=scene,
                        )
                        batched_image.append(rendered_image)

                    elif args.no_offload:
                        rendered_image, _, _, _, _ = baseline_accumGrads_micro_step(
                            means3D=scene.gaussians.get_xyz,
                            opacities=scene.gaussians.get_opacity,
                            scales=scene.gaussians.get_scaling,
                            rotations=scene.gaussians.get_rotation,
                            shs=scene.gaussians.get_features,
                            sh_degree=scene.gaussians.active_sh_degree,
                            camera=camera,
                            background=background,
                            mode="eval",
                        )
                        batched_image.append(rendered_image)
                    else:
                        raise ValueError("Invalid offload value")

                for camera_id, (image, gt_camera) in enumerate(
                    zip(batched_image, batched_cameras)
                ):
                    if (
                        image is None or len(image.shape) == 0
                    ):  # The image is not rendered locally.
                        image = torch.zeros(
                            gt_camera.original_image.shape,
                            device="cuda",
                            dtype=torch.float32,
                        )

                    # Preserve the existing online evaluator conventions. The
                    # designated Residence artifact used a third convention:
                    # saved, clamped 8-bit PNGs. That exact path is reported in
                    # separate *_png fields below when explicitly requested.
                    image_raw = image
                    gt_image_raw = gt_camera.original_image / 255.0
                    image = torch.clamp(image_raw, 0.0, 1.0)
                    gt_image = torch.clamp(gt_image_raw, 0.0, 1.0)

                    if idx + camera_id < num_cameras + 1:
                        l1_legacy_value = (
                            l1_loss(image, gt_image).mean().double().item()
                        )
                        l1_ref_value = (
                            l1_loss(image_raw, gt_image_raw).mean().double().item()
                        )
                        psnr_legacy_value = (
                            psnr(image, gt_image).mean().double().item()
                        )
                        image_raw_batch = image_raw.unsqueeze(0)
                        gt_image_raw_batch = gt_image_raw.unsqueeze(0)
                        mse = torch.mean(
                            (image_raw_batch - gt_image_raw_batch) ** 2
                        )
                        psnr_ref_value = (
                            -10.0
                            * torch.log10(
                                mse.clamp_min(torch.finfo(mse.dtype).tiny)
                            )
                        ).double().item()
                        ssim_value = (
                            ssim(image_raw_batch, gt_image_raw_batch).double().item()
                        )
                        lpips_value = None
                        if lpips_model is not None:
                            lpips_value = (
                                lpips_model(
                                    image.unsqueeze(0),
                                    gt_image_raw_batch,
                                    normalize=True,
                                )
                                .mean()
                                .double()
                                .item()
                            )
                        reference_values = None
                        if reference_lpips_model is not None:
                            reference_values = compute_reference_metrics(
                                image_raw_batch,
                                gt_image_raw_batch,
                                reference_lpips_model,
                                with_color=compute_reference_color,
                            )
                        l1_test += l1_legacy_value
                        l1_ref_test += l1_ref_value
                        psnr_legacy_test += psnr_legacy_value
                        psnr_ref_test += psnr_ref_value
                        ssim_test += ssim_value
                        if lpips_value is not None:
                            lpips_test += lpips_value
                        if reference_values is not None:
                            for metric_name in (
                                "psnr_png",
                                "ssim_png",
                                "lpips_vgg_png",
                            ):
                                reference_metric_sums[metric_name] += (
                                    reference_values[metric_name]
                                )
                            if compute_reference_color:
                                for metric_name in (
                                    "psnr_color",
                                    "ssim_color",
                                    "lpips_vgg_color",
                                ):
                                    reference_metric_sums[metric_name] += (
                                        reference_values[metric_name]
                                    )
                        per_view_records.append(
                            {
                                "iteration": iteration,
                                "scheduled_iteration": scheduled_iteration,
                                "evaluation_phase": evaluation_phase,
                                "split": config["name"],
                                "image_name": gt_camera.image_name,
                                "l1_legacy": l1_legacy_value,
                                "l1_ref": l1_ref_value,
                                "psnr_legacy": psnr_legacy_value,
                                "psnr_ref": psnr_ref_value,
                                "ssim": ssim_value,
                                "lpips_alex": lpips_value,
                                "psnr_png": (
                                    reference_values["psnr_png"]
                                    if reference_values is not None
                                    else None
                                ),
                                "ssim_png": (
                                    reference_values["ssim_png"]
                                    if reference_values is not None
                                    else None
                                ),
                                "lpips_vgg_png": (
                                    reference_values["lpips_vgg_png"]
                                    if reference_values is not None
                                    else None
                                ),
                                "psnr_color": (
                                    reference_values["psnr_color"]
                                    if reference_values is not None
                                    else None
                                ),
                                "ssim_color": (
                                    reference_values["ssim_color"]
                                    if reference_values is not None
                                    else None
                                ),
                                "lpips_vgg_color": (
                                    reference_values["lpips_vgg_color"]
                                    if reference_values is not None
                                    else None
                                ),
                                "color_min_mask_count": (
                                    reference_values["color_min_mask_count"]
                                    if reference_values is not None
                                    else None
                                ),
                                "color_min_rank": (
                                    reference_values["color_min_rank"]
                                    if reference_values is not None
                                    else None
                                ),
                            }
                        )

                    # Save rendered and ground-truth images
                    if idx <= args.num_save_images_during_eval:
                        # Create output directories for train/test
                        save_dir = os.path.join(args.model_path, config["name"])
                        os.makedirs(save_dir, exist_ok=True)

                        # Get the original image name (without extension)
                        img_name = gt_camera.image_name.replace("/", "_")

                        # Create filenames: {iteration}_{original_name}_render.png and {iteration}_{original_name}_gt.png
                        phase_suffix = (
                            ""
                            if evaluation_phase == "scheduled_pre_mutation"
                            else f"_{evaluation_phase}"
                        )
                        render_filename = (
                            f"{iteration:06d}{phase_suffix}_{img_name}_render.png"
                        )
                        gt_filename = (
                            f"{iteration:06d}{phase_suffix}_{img_name}_gt.png"
                        )

                        # Save rendered image
                        torchvision.utils.save_image(
                            image, os.path.join(save_dir, render_filename)
                        )

                        # Save ground-truth image
                        torchvision.utils.save_image(
                            gt_image, os.path.join(save_dir, gt_filename)
                        )

                    gt_camera.original_image = None

            l1_test /= num_cameras
            l1_ref_test /= num_cameras
            psnr_legacy_test /= num_cameras
            psnr_ref_test /= num_cameras
            ssim_test /= num_cameras
            lpips_value = lpips_test / num_cameras if compute_lpips else None
            reference_averages = {
                metric_name: (
                    metric_sum / num_cameras if compute_reference else None
                )
                for metric_name, metric_sum in reference_metric_sums.items()
            }
            if compute_reference and not compute_reference_color:
                for metric_name in (
                    "psnr_color",
                    "ssim_color",
                    "lpips_vgg_color",
                ):
                    reference_averages[metric_name] = None
            metric_record = {
                "iteration": iteration,
                "scheduled_iteration": scheduled_iteration,
                "evaluation_phase": evaluation_phase,
                "split": config["name"],
                "num_images": num_cameras,
                "l1_legacy": l1_test,
                "l1_ref": l1_ref_test,
                "psnr_legacy": psnr_legacy_test,
                "psnr_ref": psnr_ref_test,
                "ssim": ssim_test,
                "lpips_alex": lpips_value,
                **reference_averages,
                "reference_png_rounding": (
                    "torchvision_uint8_half_up" if compute_reference else None
                ),
                "reference_lpips": (
                    "vgg_normalize_false" if compute_reference else None
                ),
                "color_correct_iters": (
                    5 if compute_reference_color else None
                ),
                "color_correct_eps": (
                    0.5 / 255.0
                    if compute_reference_color
                    else None
                ),
                "num_gaussians": int(scene.gaussians.get_xyz.shape[0]),
            }
            metric_message = (
                "\n[ITER {iteration}] Evaluating {split} ({evaluation_phase}): "
                "L1 {l1_legacy:.6f} "
                "PSNR {psnr_legacy:.6f} L1_REF {l1_ref:.6f} "
                "PSNR_REF {psnr_ref:.6f} SSIM_REF {ssim:.6f}"
            ).format(**metric_record)
            if lpips_value is not None:
                metric_message += " LPIPS_ALEX {:.6f}".format(lpips_value)
            if compute_reference:
                metric_message += (
                    " PSNR_PNG {psnr_png:.6f} SSIM_PNG {ssim_png:.6f} "
                    "LPIPS_VGG_PNG {lpips_vgg_png:.6f}"
                ).format(**reference_averages)
                if compute_reference_color:
                    metric_message += (
                        " PSNR_COLOR {psnr_color:.6f} "
                        "SSIM_COLOR {ssim_color:.6f} "
                        "LPIPS_VGG_COLOR {lpips_vgg_color:.6f}"
                    ).format(**reference_averages)
            utils.print_rank_0(metric_message)
            log_file.write(metric_message.lstrip("\n") + "\n")
            log_file.flush()
            with open(
                os.path.join(args.model_path, "eval_metrics.jsonl"),
                "a",
                encoding="utf-8",
            ) as metrics_file:
                metrics_file.write(json.dumps(metric_record, sort_keys=True) + "\n")
                metrics_file.flush()
            with open(
                os.path.join(args.model_path, "eval_per_view_metrics.jsonl"),
                "a",
                encoding="utf-8",
            ) as per_view_file:
                for per_view_record in per_view_records:
                    per_view_file.write(
                        json.dumps(per_view_record, sort_keys=True) + "\n"
                    )
                per_view_file.flush()

            # Exact reference metrics are test-only. Release the larger VGG
            # trunk before the subsequent train-split render sweep instead of
            # retaining it until every validation config has completed. The
            # post-prune test report recreates it lazily when needed.
            if compute_reference:
                del reference_lpips_model
                released_model = _EVAL_LPIPS_MODELS.pop("vgg", None)
                if released_model is not None:
                    del released_model
                    utils.print_rank_0(
                        "[EVAL] Released LPIPS-VGG after test evaluation."
                    )
                torch.cuda.empty_cache()
        torch.cuda.empty_cache()

    return scheduled_iteration


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(
        description="Training script parameters",
        allow_abbrev=False,
    )
    ap = AuxiliaryParams(parser)
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    bench_p = BenchmarkParams(parser)
    debug_p = DebugParams(parser)
    args = parser.parse_args(sys.argv[1:])

    ## Prepare arguments.
    # Check arguments
    init_args(args)

    args = utils.get_args()

    # create log folder
    os.makedirs(args.log_folder, exist_ok=True)
    os.makedirs(args.model_path, exist_ok=True)
    with open(args.log_folder + "/args.json", "w") as f:
        json.dump(vars(args), f)
    # A fresh run replaces its metric stream just like python.log.  Resumed
    # training appends so earlier scheduled evaluations remain available.
    if not args.start_checkpoint:
        for metric_filename in (
            "eval_metrics.jsonl",
            "eval_per_view_metrics.jsonl",
        ):
            open(
                os.path.join(args.model_path, metric_filename),
                "w",
                encoding="utf-8",
            ).close()

    # create cuda trace dump folder
    if args.trace_cuda_mem:
        os.makedirs(os.path.join(args.model_path, "trace_dump"))

    # Initialize system state (RNG)
    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # Initialize log file and print all args
    log_file = open(
        args.log_folder + "/python.log",
        "a" if args.start_checkpoint else "w",
    )
    utils.set_log_file(log_file)
    print_all_args(args, log_file)

    p = psutil.Process()
    log_file.write(
        f"Initial pinned memory: {p.memory_info().shared / 1024 / 1024 / 1024} GB\n"
    )

    training(lp.extract(args), op.extract(args), pp.extract(args), args, log_file)

    # All done
    utils.print_rank_0("\nTraining complete.")

# clm_offload, naive_offload, no_offload

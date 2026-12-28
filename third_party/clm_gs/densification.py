import torch
import utils.general_utils as utils


def reference_flat_growth_grads(
    gradient_sum, gradient_observations, min_observations=40.0
):
    """Gate Gaussian growth with the source anchor offset maturity rule."""
    if gradient_sum.shape != gradient_observations.shape:
        raise ValueError("Gradient sums and observations must have equal shapes.")
    if gradient_sum.ndim != 2 or gradient_sum.shape[1] != 1:
        raise ValueError("Reference growth statistics must have shape [N, 1].")
    mature = gradient_observations.squeeze(1) > float(min_observations)
    grads = gradient_sum / gradient_observations
    grads = torch.where(torch.isfinite(grads), grads, torch.zeros_like(grads))
    grads[~mature] = 0
    return grads, mature


def reference_flat_opacity_prune_mask(
    opacity_sum,
    opacity_observations,
    min_opacity,
    min_observations=80.0,
):
    """Apply the source anchor visibility gate to one flat Gaussian row."""
    if opacity_sum.shape != opacity_observations.shape:
        raise ValueError("Opacity sums and observations must have equal shapes.")
    if opacity_sum.ndim != 2 or opacity_sum.shape[1] != 1:
        raise ValueError("Reference opacity statistics must have shape [N, 1].")
    mature = opacity_observations.squeeze(1) > float(min_observations)
    prune = (
        opacity_sum.squeeze(1)
        < float(min_opacity) * opacity_observations.squeeze(1)
    ) & mature
    return prune, mature


def opacity_reset_is_active(iteration, args):
    """Return whether this batch contains an allowed opacity-reset milestone.

    Densification and opacity-reset lifetimes are intentionally independent.
    This matters for flat-Gaussian adapters of anchor models: anchor topology
    may keep updating late without having an equivalent opacity reset.
    """

    batch_size = max(int(args.bsz), 1)
    interval = int(args.opacity_reset_interval)
    if interval <= 0:
        raise ValueError("opacity_reset_interval must be positive")
    # ``check_update_at_this_iter`` matches a nominal event anywhere inside the
    # camera batch. Apply the cutoff to that event, not merely to the batch's
    # starting iteration; otherwise a reset may cross the cutoff by bsz-1.
    event_iteration = iteration + ((-iteration) % interval)
    if event_iteration >= iteration + batch_size:
        return False
    reset_until = getattr(args, "opacity_reset_until_iter", -1)
    if reset_until < 0:
        reset_until = args.densify_until_iter
    return (
        event_iteration <= args.densify_until_iter
        and event_iteration <= reset_until
    )


def flat_size_pruning_threshold(iteration, args):
    """Return the stock flat-3DGS size-prune threshold, if enabled.

    Despite the historical argument name, the effective CLM rule is a
    world-scale prune because densification postfix resets ``max_radii2D``
    before the mask is evaluated.  The anchor reference has neither rule.
    """

    if getattr(args, "disable_flat_size_pruning", False):
        return None
    return 20 if iteration > args.opacity_reset_interval else None


def gsplat_densification(iteration, scene, gaussians, batched_screenspace_pkg):
    args = utils.get_args()
    timers = utils.get_timers()
    log_file = utils.get_log_file()

    # Densification
    if not args.disable_auto_densification and iteration <= args.densify_until_iter:
        # Keep track of max radii in image-space for pruning
        timers.start("densification")

        if iteration > args.densify_from_iter and utils.check_update_at_this_iter(
            iteration, args.bsz, args.densification_interval, 0
        ):
            assert (
                args.stop_update_param == False
            ), "stop_update_param must be false for densification; because it is a flag for debugging."

            gaussians.optimizer.zero_grad(
                set_to_none=True
            )  # free old tensors' grads before densification

            timers.start("densify_and_prune")
            size_threshold = flat_size_pruning_threshold(iteration, args)
            gaussians.densify_and_prune(
                args.densify_grad_threshold,
                args.min_opacity,
                scene.cameras_extent,
                size_threshold,
            )
            timers.stop("densify_and_prune")

            utils.check_memory_usage(
                log_file, args, iteration, gaussians, before_densification_stop=True
            )

            utils.inc_densify_iter()

        if opacity_reset_is_active(iteration, args):
            timers.start("reset_opacity")
            gaussians.reset_opacity()
            timers.stop("reset_opacity")

        timers.stop("densification")
    else:
        if iteration > args.densify_from_iter and utils.check_update_at_this_iter(
            iteration, args.bsz, args.densification_interval, 0
        ):
            utils.check_memory_usage(
                log_file, args, iteration, gaussians, before_densification_stop=False
            )


def update_densification_stats_offload_accum_grads(
    scene,
    gaussians,
    image_height,
    image_width,
    send2gpu_final_filter_indices,
    means2d_grad,
    radii,
):
    iteration = utils.get_cur_iter()
    args = utils.get_args()
    timers = utils.get_timers()
    log_file = utils.get_log_file()

    assert (
        radii.shape[0] == send2gpu_final_filter_indices.shape[0]
    ), f"radii.shape[0]={radii.shape[0]}, send2gpu_final_filter_indices.shape[0]={send2gpu_final_filter_indices.shape[0]}"
    assert (
        send2gpu_final_filter_indices.shape[0] == means2d_grad.shape[0]
    ), f"send2gpu_final_filter_indices.shape[0]={send2gpu_final_filter_indices.shape[0]}, means2d_grad.shape[0]={means2d_grad.shape[0]}"

    # Densification
    if not args.disable_auto_densification and iteration <= args.densify_until_iter:
        # Keep track of max radii in image-space for pruning
        # timers.start("densification")

        # timers.start("densification_update_stats")
        gaussians.gsplat_add_densification_stats_exact_filter(
            means2d_grad,
            radii,
            send2gpu_final_filter_indices,
            image_width,
            image_height,
        )
        # timers.stop("densification_update_stats")

        # timers.stop("densification")
    else:
        if iteration > args.densify_from_iter and utils.check_update_at_this_iter(
            iteration, args.bsz, args.densification_interval, 0
        ):
            utils.check_memory_usage(
                log_file, args, iteration, gaussians, before_densification_stop=False
            )


def update_densification_stats_baseline_accum_grads(
    scene,
    gaussians,
    image_height,
    image_width,
    means2d_grad,
    radii,
    visibility,
):
    iteration = utils.get_cur_iter()
    args = utils.get_args()
    timers = utils.get_timers()
    log_file = utils.get_log_file()

    # Densification
    if not args.disable_auto_densification and iteration <= args.densify_until_iter:
        # Keep track of max radii in image-space for pruning
        # timers.start("densification")

        # timers.start("densification_update_stats")
        radii = radii.squeeze(0)
        visibility_filter = radii > 0

        gaussians.max_radii2D[visibility_filter] = torch.max(
            gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
        )
        gaussians.gsplat_add_densification_stats(
            means2d_grad.squeeze(0),
            visibility_filter,
            visibility_filter,
            image_width,
            image_height,
        )
        # timers.stop("densification_update_stats")

        # timers.stop("densification")
    else:
        if iteration > args.densify_from_iter and utils.check_update_at_this_iter(
            iteration, args.bsz, args.densification_interval, 0
        ):
            utils.check_memory_usage(
                log_file, args, iteration, gaussians, before_densification_stop=False
            )

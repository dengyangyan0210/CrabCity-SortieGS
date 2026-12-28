"""Single source of truth for the staged CityGSMVS supervision schedule."""

from __future__ import annotations


def single_view_active(args, iteration: int) -> bool:
    return (
        not args.citygsmvs_disable_single_view
        and iteration > args.citygsmvs_single_view_start
    )


def mono_depth_active(args, iteration: int) -> bool:
    stop = getattr(args, "citygsmvs_mono_depth_stop", -1)
    if stop == -1:
        stop = args.citygsmvs_dpt_start + 5_000
    return (
        not args.citygsmvs_disable_mono_depth
        and args.citygsmvs_dpt_start < iteration < stop
    )


def cost_volume_active(args, iteration: int) -> bool:
    """Whether top-8 cost construction and cost-regularizer training are active."""
    return (
        not args.citygsmvs_disable_cost_volume
        and args.citygsmvs_cost_start < iteration < args.citygsmvs_cost_end
    )


def refined_depth_supervision_active(args, iteration: int) -> bool:
    """Whether detached cost-volume depth is allowed to supervise Gaussians."""
    return (
        cost_volume_active(args, iteration)
        and iteration > args.citygsmvs_refined_depth_start
    )


def geometric_multiview_active(args, iteration: int) -> bool:
    """Whether the rendered-neighbour geometry/LNCC stage is active."""
    return (
        not args.citygsmvs_disable_multi_view
        and iteration > args.citygsmvs_multi_view_start
    )

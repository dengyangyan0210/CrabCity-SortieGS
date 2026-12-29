#!/usr/bin/env python3
"""Per-Gaussian stability, refinement demand and densification scores."""
from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class NSPConfig:
    # Continual variational trade-off: historical stability weight & entropy temperature
    lambda_stab: float = 0.95
    tau_ent: float = 0.20
    # Bi-directional geometric Adam step modulation (`gamma_geo_min` brake -> `gamma_pos_max` accelerator)
    gamma_geo_min: float = 0.25
    gamma_pos_max: float = 3.50
    gamma_cov_max: float = 1.15
    # Bi-directional topological densification gain (`eta_topo_max > 1` reinvests freed capacity into UPDATE)
    eta_topo_max: float = 1.00
    # Natural unconsolidated plasticity drive for 0-iter seeds & newly spawned primitives (`1 - is_hist`)
    unconsolidated_prior: float = 0.75
    # Online running EMA smoothing factor for per-primitive view statistics
    ema_alpha: float = 0.25
    # Native 3DGS densification threshold reference scale
    grad_threshold: float = 0.0002


@torch.no_grad()
def compute_nsp_potentials(
    is_hist: torch.Tensor,
    op0: torch.Tensor,
    cnt_u: torch.Tensor,
    rad_b: torch.Tensor,
    rad_u: torch.Tensor,
    ema_gu: torch.Tensor,
    ema_au: torch.Tensor,
    ema_ab: torch.Tensor,
    grad_threshold: float = 0.0002,
    unconsolidated_prior: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute dimensionless historical stability potential `Omega_B >= 0` and
    Nyquist-calibrated incremental geometric reshaping demand `S_U >= 0`.
    """
    tau_g = max(float(grad_threshold), 1e-8)
    hist_f = is_hist.float()
    op0_f = op0.float().clamp(0.0, 1.0)
    cu = cnt_u.float()
    rb = rad_b.float().clamp_min(0.0)
    ru = rad_u.float().clamp_min(0.0)
    gu = ema_gu.float().clamp_min(0.0)
    au = ema_au.float().clamp_min(0.0)
    ab = ema_ab.float().clamp_min(0.0)

    # Historical spatial resolution adequacy: 1.0 in Pure_B (ru=0), ~0.5 at equal GSD,
    # and drops smoothly toward 0 when UPDATE resolves a coarse horizon splat much closer (ru >> rb).
    res_share_b = (rb + 1.0) / (rb + ru + 1.0)
    omega_b = hist_f * op0_f * res_share_b

    # Nyquist frequency coverage of BASE relative to UPDATE in [0, 1]
    kappa_nyquist = (rb / (ru + 1.0)).clamp(0.0, 1.0)

    # GDAGS directional-cancellation-aware effective drive on UPDATE
    coh_u = (gu / (au + 1e-8)).clamp(0.0, 1.0)
    w_u = 0.8 + 25.0 * (1.0 - coh_u).pow(15)
    eff_drive_u = torch.maximum(au, gu * w_u)

    # Deduct steady-state BASE texture/foliage noise only up to BASE's Nyquist coverage
    excess_u = torch.relu(eff_drive_u - hist_f * kappa_nyquist * ab)
    s_u_obs = torch.where(cu > 0, (excess_u / tau_g).clamp(0.0, 6.0), torch.zeros_like(au))
    s_u = (s_u_obs + (1.0 - hist_f) * float(unconsolidated_prior)).clamp(0.0, 6.0)
    return omega_b, s_u


@torch.no_grad()
def gdags_pool_scores(
    grad_accum: torch.Tensor,
    abs_accum: torch.Tensor,
    denom: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute native GDAGS `(d_clone, d_split)` for a single pool (`U` or `B`)."""
    d = denom.squeeze(-1)
    has_obs = d > 0
    df = d.clamp_min(1).float()
    g = torch.where(has_obs, grad_accum.squeeze(-1) / df, torch.zeros_like(df))
    a = torch.where(has_obs, abs_accum.squeeze(-1) / df, torch.zeros_like(df))
    c = torch.where(has_obs, ((g + 1e-12) / (a + 1e-12)).clamp(0.0, 1.0), torch.ones_like(df))
    w = torch.where(has_obs, 0.8 + 25.0 * (1.0 - c).pow(15), torch.ones_like(df))
    d_clone = torch.where(has_obs, g / w, torch.zeros_like(df))
    d_split = torch.where(has_obs, g * w, torch.zeros_like(df))
    return d_clone, d_split


@torch.no_grad()
def compute_nsp_densification_scores(
    p: torch.Tensor,
    win_grad_u: torch.Tensor,
    win_abs_u: torch.Tensor,
    win_denom_u: torch.Tensor,
    win_grad_b: torch.Tensor,
    win_abs_b: torch.Tensor,
    win_denom_b: torch.Tensor,
    eta_topo_max: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth, branch-free, quota-invariant bi-directional GDAGS score modulation:
        d_hat = (eta_topo_max * p_i) * ( has_U * d_U + w_B_only * d_B )
    """
    eta = float(eta_topo_max) * p.clamp(0.0, 1.0)
    du_clone, du_split = gdags_pool_scores(win_grad_u, win_abs_u, win_denom_u)
    db_clone, db_split = gdags_pool_scores(win_grad_b, win_abs_b, win_denom_b)

    nu = win_denom_u.squeeze(-1).float()
    nb = win_denom_b.squeeze(-1).float()
    has_u = nu / (nu + 1e-6)
    w_b_only = (1.0 - has_u) * (nb / (nb + 2.0))

    d_clone = eta * (has_u * du_clone + w_b_only * db_clone)
    d_split = eta * (has_u * du_split + w_b_only * db_split)
    return d_clone, d_split

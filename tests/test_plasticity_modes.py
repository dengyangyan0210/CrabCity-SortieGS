"""Exercise all three NSP controls through the real hook lifecycle with CPU stand-ins for CUDA."""
from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from torch import nn
from continual_gs.plasticity.plasticity_net import (
    NSPConfig, build_nsp_features, compute_nsp_potentials, compute_nsp_variational_loss,
)
from continual_gs.closed_loop import nsp_grow_hooks as hooks

class MockSplitAdam:
    def __init__(self, param_groups):
        self.param_groups = param_groups
        # Real PyTorch / SelectiveAdam starts with empty state until first step()!
        self.state = {}

    def step(self):
        for g in self.param_groups:
            p = g["params"][0]
            if p not in self.state:
                self.state[p] = {
                    "exp_avg": torch.zeros_like(p),
                    "exp_avg_sq": torch.zeros_like(p),
                }


class MockUnifiedAdam:
    def __init__(self, gpu_groups, cpu_groups):
        self.gpu_adam = MockSplitAdam(gpu_groups)
        self.cpu_adam = MockSplitAdam(cpu_groups)
        self.param_groups = gpu_groups + cpu_groups
        self.state = {}

    def step(self):
        self.gpu_adam.step()
        self.cpu_adam.step()
        self.state = self.gpu_adam.state | self.cpu_adam.state


class MockOffloadModel:
    def __init__(self, n_base: int, device: torch.device):
        self.n_base_init = n_base
        self.device = device
        self.percent_dense = 0.001
        self.parameters_buffer = torch.zeros((1000, 48), dtype=torch.float32)

    def load_tensors(self, parent_path=None):
        n_base = self.n_base_init
        self._xyz = nn.Parameter(torch.zeros((n_base, 3), device=self.device))
        self._opacity = nn.Parameter(torch.zeros((n_base, 1), device=self.device))
        self._scaling = nn.Parameter(torch.full((n_base, 3), 0.7, device=self.device))
        self._rotation = nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]] * n_base, device=self.device))
        self._parameters = nn.Parameter(self.parameters_buffer[:n_base].requires_grad_(True))
        self._features_dc, self._features_rest = torch.split(self._parameters, [3, 45], dim=1)
        self.max_radii2D = torch.zeros((n_base,), device=self.device)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_opacity(self):
        return torch.sigmoid(self._opacity)

    @property
    def get_scaling(self):
        return torch.exp(self._scaling)

    def training_setup(self, training_args=None):
        n = int(self._xyz.shape[0])
        self.xyz_gradient_accum = torch.zeros((n, 1), device=self.device)
        self.denom = torch.zeros((n, 1), device=self.device)
        gpu_g = [
            {"name": "xyz", "params": [self._xyz]},
            {"name": "opacity", "params": [self._opacity]},
            {"name": "scaling", "params": [self._scaling]},
            {"name": "rotation", "params": [self._rotation]},
        ]
        cpu_g = [{"name": "parameters", "params": [self._parameters]}]
        self.optimizer = MockUnifiedAdam(gpu_g, cpu_g)

    def densification_postfix(self, new_xyz, f_dc, f_rest, new_op, new_sc, new_rot, new_params):
        ext = {
            "xyz": new_xyz,
            "opacity": new_op,
            "scaling": new_sc,
            "rotation": new_rot,
            "parameters": new_params,
        }
        for g in self.optimizer.param_groups:
            old_p = g["params"][0]
            adam = self.optimizer.gpu_adam if old_p.is_cuda else self.optimizer.cpu_adam
            st = adam.state.pop(old_p)
            e = ext[g["name"]]
            st["exp_avg"] = torch.cat([st["exp_avg"], torch.zeros_like(e)], dim=0)
            st["exp_avg_sq"] = torch.cat([st["exp_avg_sq"], torch.zeros_like(e)], dim=0)
            new_p = nn.Parameter(torch.cat([old_p.detach(), e], dim=0).requires_grad_(True))
            g["params"][0] = new_p
            adam.state[new_p] = st
            setattr(self, "_" + g["name"], new_p)
        self.optimizer.state = self.optimizer.gpu_adam.state | self.optimizer.cpu_adam.state
        n = int(self._xyz.shape[0])
        self.xyz_gradient_accum = torch.zeros((n, 1), device=self.device)
        self.denom = torch.zeros((n, 1), device=self.device)

    def prune_points(self, mask):
        keep = ~mask
        for g in self.optimizer.param_groups:
            old_p = g["params"][0]
            adam = self.optimizer.gpu_adam if old_p.is_cuda else self.optimizer.cpu_adam
            st = adam.state.pop(old_p)
            k = keep if old_p.is_cuda else keep.cpu()
            st["exp_avg"] = st["exp_avg"][k]
            st["exp_avg_sq"] = st["exp_avg_sq"][k]
            new_p = nn.Parameter(old_p.detach()[k].requires_grad_(True))
            g["params"][0] = new_p
            adam.state[new_p] = st
            setattr(self, "_" + g["name"], new_p)
        self.optimizer.state = self.optimizer.gpu_adam.state | self.optimizer.cpu_adam.state
        self.xyz_gradient_accum = self.xyz_gradient_accum[keep]
        self.denom = self.denom[keep]

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        sel = (grads.squeeze(-1) >= grad_threshold) & (
            self.get_scaling.max(dim=1).values <= self.percent_dense * scene_extent
        )
        if not bool(sel.any()):
            return
        self.densification_postfix(
            self._xyz[sel],
            None,
            None,
            self._opacity[sel],
            self._scaling[sel],
            self._rotation[sel],
            self._parameters[sel.cpu()],
        )

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        raise AssertionError("Native split should be overridden by excess_grow_hooks")

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom.clamp_min(1)
        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)
        prune_mask = (self.get_opacity < min_opacity).squeeze(-1)
        if bool(prune_mask.any()):
            self.prune_points(prune_mask)


class TestNSPControls(unittest.TestCase):
    def test_conditional_minimizer(self):
        # The feature stores the footprint ratio, but the potentials use both radii.
        cfg = NSPConfig(tau_ent=.2, lambda_stab=.95)
        one = torch.ones(2)
        radius = torch.tensor([1., 10.])
        grad = cfg.grad_threshold * one
        hist, opacity = one.bool(), .8 * one
        z = build_nsp_features(hist, opacity, one, one, radius, radius, grad, grad, grad, one)
        torch.testing.assert_close(z[0], z[1])
        omega, demand = compute_nsp_potentials(hist, opacity, one, radius, radius, grad, grad, grad)
        target = (demand - cfg.lambda_stab * omega) / cfg.tau_ent
        torch.testing.assert_close(target.sigmoid(), torch.tensor([.4917, .1771]), atol=5e-5, rtol=0)
        logit = target.mean().requires_grad_()
        loss = compute_nsp_variational_loss(logit.expand(2), omega, demand, cfg)
        loss.backward()
        self.assertAlmostEqual(logit.grad.item(), 0., places=6)
        self.assertGreater(abs(logit.sigmoid() - target.sigmoid().mean()).item(), .02)

    def exercise(self, mode):
        cfg = NSPConfig(lambda_stab=.95, tau_ent=.2, gamma_geo_min=.25, gamma_pos_max=3.5,
                        gamma_cov_max=1.15, unconsolidated_prior=.75)
        args = SimpleNamespace(disable_auto_densification=False, densify_until_iter=32, prealloc_capacity=0)
        utils = SimpleNamespace(get_args=lambda: args, get_cur_iter=lambda: step, get_log_file=io.StringIO)
        engine = SimpleNamespace(pipeline_forward_one_step_shs_inplace=Mock(), rasterize_to_pixels=Mock(),
                                 update_densification_stats_offload_accum_grads=Mock())
        ext = Mock()
        state = {}
        rng_state = torch.random.get_rng_state()
        with redirect_stdout(io.StringIO()), \
                patch("continual_gs.plasticity.plasticity_adam_ext.get_plasticity_adam_ext", return_value=ext), \
                patch.object(hooks, "densify_and_split_long_axis"), \
                patch.object(hooks, "compute_nsp_densification_scores",
                             wraps=hooks.compute_nsp_densification_scores) as scores, \
                hooks.nsp_grow_hooks(MockOffloadModel, engine, utils, set(), set(), None, [29], state,
                                     cfg=cfg, gate_mode=mode, gate_seed=0):
            model = MockOffloadModel(3, torch.device("cpu"))
            model.load_tensors()
            model.training_setup()
            adam = model.optimizer.gpu_adam
            for group in adam.param_groups:
                group.update(lr=1.e-3, eps=1.e-8, betas=(.9, .999))
                p = group["params"][0]
                p.grad = torch.ones_like(p)
                adam.state[p] = {}
            # Historical, co-visible with fallback BASE gradient, and an unseen seed.
            model.nsp_is_hist[2] = False
            model.nsp_cnt_b[:2] = 1
            model.nsp_online_cnt_b[0] = 1
            model.nsp_rad_b[1] = 3.
            model.nsp_rad_u[1] = 2.
            model.nsp_cnt_u[1] = 1
            model.nsp_ema_au[1] = cfg.grad_threshold
            model.nsp_ema_gu[1] = cfg.grad_threshold
            model.nsp_win_denom_u[1] = 1
            model.nsp_win_grad_u[1] = model.nsp_win_abs_u[1] = 1.e-5
            mask = torch.ones(3, dtype=torch.bool)
            step = 1
            adam.step(visibility=mask)
            first = model.nsp_live_p.clone()
            calls = ext.plasticity_selective_adam_update.call_args_list
            self.assertEqual(len(calls), 3)
            if mode == "analytic":
                expected = torch.sigmoid(torch.tensor([-.95 * .5, 1. - .35 - .95 * .5 * 4/6, .75]) / .2)
                torch.testing.assert_close(first, expected.half())
                self.assertEqual(calls[0].args[10:13], (.25, 3.25, True))
                self.assertAlmostEqual(calls[1].args[11], .9)
                self.assertFalse(calls[1].args[12])
            if mode == "none":
                self.assertTrue(torch.all(first == 1))
                self.assertTrue(all(call.args[10:12] == (1., 0.) for call in calls))
            model.nsp_ema_au[1] = 0
            model.nsp_ema_gu[1] = 0
            for step in range(5, 29, 4):
                adam.step(visibility=mask)
                torch.testing.assert_close(model.nsp_live_p, first)
            step = 29
            adam.step(visibility=mask)
            if mode == "analytic":
                self.assertLess(model.nsp_live_p[1].item(), .5)
            model.densify_and_prune(1., .005, 1., None)
            torch.testing.assert_close(scores.call_args.args[0].half(), model.nsp_live_p)
            if mode == "none":
                self.assertEqual(scores.call_args.kwargs["eta_topo_max"], 1.)
            step = 33
            adam.step(visibility=mask)
            self.assertIsNone(model.nsp_is_hist)
            self.assertIs(model.nsp_cached_p, calls[-1].args[5])
            self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_state))
            diag = state["nsp_final_diagnostics"]
            self.assertEqual(diag["gate_mode"], mode)
            self.assertEqual("in_dim" in diag["gate_config"], mode == "mlp")
            self.assertEqual(diag["gate_active_steps"], 8)
            self.assertEqual(diag["gate_train_steps"], 8 if mode == "mlp" else 0)
            self.assertEqual(diag["gate_params"], 1393 if mode == "mlp" else 0)

    def test_matched_hooks(self):
        # Restore only the mocked module. AdamW imports its own modules lazily.
        if "clm_kernels" in sys.modules:
            self.addCleanup(sys.modules.__setitem__, "clm_kernels", sys.modules["clm_kernels"])
        else:
            self.addCleanup(sys.modules.pop, "clm_kernels")
        sys.modules["clm_kernels"] = SimpleNamespace(selective_adam_update=Mock())
        for mode in ("none", "analytic", "mlp"):
            with self.subTest(mode=mode):
                self.exercise(mode)


if __name__ == "__main__":
    unittest.main()

"""Training-lifecycle adapter between CityGSMVS and the three CLM-GS engines."""

from __future__ import annotations

from contextlib import contextmanager
import os
import torch

from utils.general_utils import atomic_torch_save, get_expon_lr_func

from .data import CityGSMVSData
from .objective import CityGSMVSObjective
from .schedule import (
    cost_volume_active,
    geometric_multiview_active,
    mono_depth_active,
    single_view_active,
)


_STATE_FORMAT_VERSION = 2
_COST_GRADIENT_SEMANTICS = "camera_batch_mean"
_ON_DEMAND_DEPTH_SOURCE = "on_demand"
_TRAINING_CACHE_GLOBAL_DEPTH_SOURCE = "training_cache_global"


class CityGSMVSRuntime:
    def __init__(self, scene, args):
        self.args = args
        # Intentionally process-local and memory-only. Persisting all Residence
        # maps needs a large, versioned sidecar and is not implemented here.
        self._training_refined_depth_cache = {}
        # Fail before loading features or allocating the regularizer on GPU.
        self._validate_training_cache_resume()
        # Data code needs the effective decoded dimensions chosen by CLM-GS.
        from utils import general_utils as utils

        args.citygsmvs_image_height = int(utils.get_img_height())
        args.citygsmvs_image_width = int(utils.get_img_width())
        self.data = CityGSMVSData(scene.getTrainCamerasInfo(), args)
        self.objective = CityGSMVSObjective(args).cuda()
        self.optimizer = torch.optim.Adam(
            self.objective.cost_regularizer.parameters(),
            lr=args.citygsmvs_cost_lr_init,
            eps=1e-15,
        )
        self.lr_schedule = get_expon_lr_func(
            args.citygsmvs_cost_lr_init,
            args.citygsmvs_cost_lr_final,
            lr_delay_mult=0.2,
            max_steps=args.citygsmvs_cost_lr_max_steps,
        )
        self.contexts = {}
        self.iteration = 0
        self._active_names = set()
        self._active_camera_ids = set()
        self._auxiliary_multiplier = 1.0
        self._restore_if_available()

        if self.training_depth_cache_enabled:
            print(
                "[CityGSMVS] compatibility pruning depth source "
                "training_cache_global enabled: retaining the latest raw "
                "training refined-depth map per image in CPU float32 memory. "
                "This is a single-process cache, is not checkpointed, and is "
                "not an exact replay of the original four-rank cache state.",
                flush=True,
            )

    @property
    def pruning_depth_source(self):
        return getattr(
            self.args, "citygsmvs_prune_depth_source", _ON_DEMAND_DEPTH_SOURCE
        )

    @property
    def training_depth_cache_enabled(self):
        return (
            self.pruning_depth_source
            == _TRAINING_CACHE_GLOBAL_DEPTH_SOURCE
            and bool(
                getattr(
                    self.args,
                    "citygsmvs_depth_importance_pruning",
                    False,
                )
            )
        )

    def _validate_training_cache_resume(self):
        """Reject a resume that would need a non-persisted cached target."""
        if (
            not self.training_depth_cache_enabled
            or not getattr(self.args, "start_checkpoint", "")
        ):
            return
        resume_iteration = int(getattr(self.args, "start_iteration", 1))
        training_end = int(getattr(self.args, "iterations", 2**63 - 1))
        future_targets = [
            int(target)
            for target in self.args.citygsmvs_prune_iterations
            if resume_iteration <= int(target) <= training_end
        ]
        if future_targets:
            raise RuntimeError(
                "Cannot resume with --citygsmvs_prune_depth_source "
                "training_cache_global while future pruning targets remain "
                f"({future_targets}): training refined-depth maps are "
                "process-local and no checkpoint sidecar is implemented. "
                "Start the compatibility run from iteration 1 or use on_demand."
            )

    def _in_budget_training_cache_targets(self):
        training_end = int(getattr(self.args, "iterations", 2**63 - 1))
        return sorted(
            int(target)
            for target in getattr(self.args, "citygsmvs_prune_iterations", [])
            if int(target) <= training_end
        )

    def release_training_depth_cache_after_prune(self, completed_target):
        """Release the multi-GiB CPU cache after its final in-budget event."""
        if not self.training_depth_cache_enabled:
            return None
        completed_target = int(completed_target)
        if any(
            target > completed_target
            for target in self._in_budget_training_cache_targets()
        ):
            return None
        entry_count = len(self._training_refined_depth_cache)
        byte_count = sum(
            int(depth.numel() * depth.element_size())
            for depth, _ in self._training_refined_depth_cache.values()
        )
        self._training_refined_depth_cache.clear()
        print(
            "[CityGSMVS] released training refined-depth cache after final "
            f"in-budget prune {completed_target}: entries={entry_count}, "
            f"bytes={byte_count}",
            flush=True,
        )
        return {"entries": entry_count, "bytes": byte_count}

    def _restore_if_available(self):
        if not self.args.start_checkpoint:
            return
        state_path = os.path.join(self.args.start_checkpoint, "citygsmvs_state.pt")
        if not os.path.isfile(state_path):
            message = (
                "CityGSMVS checkpoint is missing its trained cost-regularizer "
                f"state: {state_path}."
            )
            resume_iteration = int(getattr(self.args, "start_iteration", 1))
            training_end = int(getattr(self.args, "iterations", 2**63 - 1))
            future_pruning = (
                self.args.citygsmvs_depth_importance_pruning
                and any(
                    resume_iteration <= int(target) <= training_end
                    for target in self.args.citygsmvs_prune_iterations
                )
            )
            future_cost_training = (
                not self.args.citygsmvs_disable_cost_volume
                and resume_iteration
                <= min(int(self.args.citygsmvs_cost_end), training_end)
            )
            if future_pruning or future_cost_training:
                raise FileNotFoundError(
                    message
                    + " Refusing to continue while a future cost-volume update "
                    "or depth-conditioned pruning event still needs that trained "
                    "regularizer."
                )
            print(
                "WARNING: "
                + message
                + " No future cost-volume/pruning event uses it, so the restored "
                "Gaussian training may continue.",
                flush=True,
            )
            return

        # Older runs stored the scheduled learning rate as np.float64 in
        # Adam's param_groups, which PyTorch 2.6 rejects in weights-only mode.
        # The state lives beside an explicitly selected, already trusted
        # training checkpoint, just like chkpnt.pth.
        state = torch.load(state_path, map_location="cuda", weights_only=False)
        if not isinstance(state, dict) or not {"model", "optimizer"} <= set(state):
            raise RuntimeError(
                f"Malformed CityGSMVS checkpoint state: {state_path}; expected "
                "both model and optimizer entries."
            )

        format_version = int(state.get("format_version", 1))
        gradient_semantics = state.get("cost_gradient_semantics")
        compatible_optimizer = (
            format_version == _STATE_FORMAT_VERSION
            and gradient_semantics == _COST_GRADIENT_SEMANTICS
        )
        resume_iteration = int(getattr(self.args, "start_iteration", 1))
        training_end = int(getattr(self.args, "iterations", 2**63 - 1))
        future_cost_training = (
            not self.args.citygsmvs_disable_cost_volume
            and resume_iteration
            < min(int(self.args.citygsmvs_cost_end), training_end)
        )
        if not compatible_optimizer and future_cost_training:
            raise RuntimeError(
                "CityGSMVS checkpoint predates the camera-batch-mean cost "
                "optimizer state format (or declares an unknown gradient "
                f"semantic): {state_path}. Its Adam moments were accumulated "
                "under summed-gradient training and cannot be mixed safely "
                "with the corrected /bsz updates. Start a fresh aligned run, "
                "or resume only after the cost-volume training window has "
                "closed."
            )
        self.objective.cost_regularizer.load_state_dict(state["model"], strict=True)
        if compatible_optimizer:
            self.optimizer.load_state_dict(state["optimizer"])
        else:
            # The trained regularizer remains valid for later inference and
            # depth-conditioned pruning. Its legacy Adam moments are irrelevant
            # once no future cost-volume optimizer step can occur.
            print(
                "WARNING: Loaded the CityGSMVS cost-regularizer weights but "
                "discarded an incompatible legacy optimizer state because the "
                "cost-volume training window has already closed.",
                flush=True,
            )

    def begin_batch(self, cameras, iteration):
        self.iteration = iteration
        self.optimizer.zero_grad(set_to_none=True)
        learning_rate = float(self.lr_schedule(iteration))
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

        requested = int(self.args.citygsmvs_aux_views_per_batch)
        if requested <= 0 or requested >= len(cameras):
            selected = list(cameras)
        else:
            # The CityGSMVS data loader samples with replacement, so taking a
            # fixed number of entries from each already-random batch is an
            # unbiased view sample. Preserve insertion order while avoiding a
            # duplicate image consuming more than one supervision slot.
            selected = []
            selected_names = set()
            for camera in cameras:
                if camera.image_name not in selected_names:
                    selected.append(camera)
                    selected_names.add(camera.image_name)
                if len(selected) == requested:
                    break
        self._active_names = {camera.image_name for camera in selected}
        self._active_camera_ids = {id(camera) for camera in selected}
        self._auxiliary_multiplier = len(cameras) / max(len(selected), 1)
        self.contexts = self.data.prepare_batch(
            cameras,
            iteration,
            active_names=self._active_names,
        )

    def finish_batch(self):
        if (
            not self.args.stop_update_param
            and any(parameter.grad is not None for parameter in self.objective.cost_regularizer.parameters())
        ):
            # The Residence reference run all-reduced this network separately
            # and then divided its gradients by the number of cameras in the
            # batch. The Gaussian optimizer follows the same batch-mean
            # convention in the CLM engine. Keep the independently-owned cost
            # optimizer on that convention too; otherwise its effective
            # gradient (and whether it hits clipping) changes with ``bsz``.
            parameters = list(self.objective.cost_regularizer.parameters())
            batch_size = max(int(self.args.bsz), 1)
            for parameter in parameters:
                if parameter.grad is not None:
                    parameter.grad.div_(batch_size)
            clip = float(self.args.citygsmvs_cost_grad_clip)
            if clip > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    parameters,
                    max_norm=clip,
                    error_if_nonfinite=False,
                )
                if torch.isfinite(grad_norm):
                    self.optimizer.step()
                else:
                    print(
                        f"[CityGSMVS] skipped non-finite cost-regularizer update "
                        f"at iteration {self.iteration}"
                    )
            else:
                self.optimizer.step()
        self.contexts = {}
        self._active_names = set()
        self._active_camera_ids = set()

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        atomic_torch_save(
            {
                "format_version": _STATE_FORMAT_VERSION,
                "cost_gradient_semantics": _COST_GRADIENT_SEMANTICS,
                "model": self.objective.cost_regularizer.state_dict(),
                "optimizer": self.optimizer.state_dict(),
            },
            os.path.join(folder, "citygsmvs_state.pt"),
        )

    def context(self, camera):
        return self.contexts[camera.image_name]

    @contextmanager
    def pruning_inference(self):
        """Temporarily freeze the cost regularizer for a milestone sweep.

        Pruning reuses the training camera LRU.  ``inference_mode`` would mark
        tensors materialized while loading those cameras as inference tensors;
        a later NCC training batch cannot save such a camera transform for
        backward.  ``no_grad`` retains the intended memory/gradient behavior
        without making cached tensors illegal to use in autograd.
        """
        was_training = self.objective.cost_regularizer.training
        self.objective.cost_regularizer.eval()
        try:
            with torch.no_grad():
                yield
        finally:
            self.objective.cost_regularizer.train(was_training)

    def prepare_pruning_view(self, reference_name):
        return self.data.prepare_pruning_view(reference_name)

    def prepare_pruning_camera(self, reference_name):
        return self.data.prepare_pruning_camera(reference_name)

    def refined_depth_for_pruning(self, camera, context, top_depths):
        return self.objective.refined_depth_for_pruning(
            camera, context, top_depths
        )

    def _cache_training_refined_depth(self, image_name, refined_depth, iteration):
        """Store the last raw depth actually emitted by a training forward."""
        if (
            not self.training_depth_cache_enabled
            or refined_depth is None
        ):
            return False
        targets = self._in_budget_training_cache_targets()
        if not targets or int(iteration) > targets[-1]:
            return False
        if refined_depth.ndim != 3 or refined_depth.shape[0] != 1:
            raise RuntimeError(
                "Training refined depth must have shape [1, H, W], got "
                f"{tuple(refined_depth.shape)} for '{image_name}'."
            )
        expected_shape = (
            1,
            int(self.args.citygsmvs_image_height),
            int(self.args.citygsmvs_image_width),
        )
        if tuple(refined_depth.shape) != expected_shape:
            raise RuntimeError(
                "Training refined-depth shape does not match the pruning "
                f"resolution: got={tuple(refined_depth.shape)}, "
                f"expected={expected_shape}, image='{image_name}'."
            )
        # clone() also makes CPU-unit-test inputs independent of later caller
        # mutation; CUDA inputs have already copied during cpu().
        cached = (
            refined_depth.detach()
            .to(device="cpu", dtype=torch.float32)
            .contiguous()
            .clone()
        )
        self._training_refined_depth_cache[str(image_name)] = (
            cached,
            int(iteration),
        )
        return True

    def cached_refined_depth_for_pruning(self, image_name, device="cuda"):
        """Materialize a cached target; a miss is an all-zero contribution."""
        shape = (
            1,
            int(self.args.citygsmvs_image_height),
            int(self.args.citygsmvs_image_width),
        )
        entry = self._training_refined_depth_cache.get(str(image_name))
        if entry is None:
            target = torch.zeros(shape, dtype=torch.float32, device=device)
            return target, torch.zeros_like(target, dtype=torch.bool), None

        cached, cached_iteration = entry
        if (
            cached.device.type != "cpu"
            or cached.dtype != torch.float32
            or not cached.is_contiguous()
            or tuple(cached.shape) != shape
        ):
            raise RuntimeError(
                "Malformed training refined-depth cache entry for "
                f"'{image_name}': device={cached.device}, dtype={cached.dtype}, "
                f"shape={tuple(cached.shape)}, contiguous={cached.is_contiguous()}."
            )
        raw = cached.to(device=device)
        valid = torch.isfinite(raw) & (raw > 1e-4)
        target = torch.where(valid, raw, torch.zeros_like(raw))
        return target, valid, int(cached_iteration)

    def ncc_camera(self, camera):
        if not self.is_auxiliary_camera(camera):
            return None
        return self.context(camera).ncc_camera

    def is_auxiliary_camera(self, camera):
        # RandomSampler samples with replacement, so the same image can occur
        # twice in one batch. Object identity prevents one selected occurrence
        # from accidentally activating every duplicate occurrence.
        return id(camera) in self._active_camera_ids

    def needs_auxiliary(self, camera):
        if not self.is_auxiliary_camera(camera):
            return False
        return (
            single_view_active(self.args, self.iteration)
            or geometric_multiview_active(self.args, self.iteration)
            or mono_depth_active(self.args, self.iteration)
            or self.needs_top_depths(camera)
        )

    def needs_top_depths(self, camera):
        return (
            self.is_auxiliary_camera(camera)
            and cost_volume_active(self.args, self.iteration)
        )

    def loss(self, rgb_loss, package, nearest_package, camera):
        objective_args = (
            rgb_loss,
            package,
            nearest_package,
            camera,
            self.context(camera),
            self.iteration,
        )
        auxiliary_multiplier = (
            self._auxiliary_multiplier if self.is_auxiliary_camera(camera) else 0.0
        )
        if not self.training_depth_cache_enabled:
            # Preserve the original objective call and return path exactly for
            # the default on-demand mode.
            return self.objective(
                *objective_args,
                auxiliary_multiplier=auxiliary_multiplier,
            )

        loss, refined_depth = self.objective(
            *objective_args,
            auxiliary_multiplier=auxiliary_multiplier,
            return_refined_depth=True,
        )
        self._cache_training_refined_depth(
            camera.image_name, refined_depth, self.iteration
        )
        return loss

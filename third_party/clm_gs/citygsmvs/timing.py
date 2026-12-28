"""Sampled timings, collected after the existing batch CUDA synchronization.

LNCC backward is an event span ending at its private normal/distance inputs,
before the shared geometry rasterizer backward. It is contained in
backward_total and can include interleaved autograd work on the same stream.
"""
from contextlib import contextmanager
import json
from pathlib import Path
import time

import torch


def momentum_sample(optimizer, parameter, count):
    result = {}
    for name in ("exp_avg", "exp_avg_sq"):
        value = optimizer.state.get(parameter, {}).get(name)
        if value is None or not len(value):
            continue
        # Consume neither the training nor NumPy RNG. Integer bits also work
        # when the caller happens to have FTZ/DAZ enabled.
        ids = torch.linspace(0, len(value) - 1, min(count, len(value)),
                             dtype=torch.int64, device=value.device)
        bits = value.detach()[ids].contiguous().view(torch.int32).bitwise_and(0x7fffffff)
        result[name] = dict(
            rows=len(ids), coefficients=bits.numel(),
            subnormal_fraction=float(((bits > 0) & (bits < 0x00800000)).double().mean()),
            zero_fraction=float((bits == 0).double().mean()),
            nonfinite_count=int((bits >= 0x7f800000).sum()),
        )
    return result


class RuntimeTimings:
    def __init__(self, args, first_iteration):
        self.args = args
        self.first_iteration = first_iteration
        self.path = Path(args.model_path) / "runtime_timings.jsonl"
        self.active = False
        self._lncc_hook_groups = []

    def clear_backward_hooks(self):
        """Release also hooks whose branch was discarded or never backpropagated."""
        for handles in self._lncc_hook_groups:
            for handle in handles:
                handle.remove()
            handles.clear()
        self._lncc_hook_groups.clear()

    def begin_batch(self, iteration):
        self.clear_backward_hooks()
        bsz = self.args.bsz
        warmup = iteration < self.first_iteration + 8 * bsz
        self.active = warmup or (iteration - 1) % self.args.runtime_timing_interval < bsz
        self.row = dict(format_version=1, iteration=iteration,
                        step=iteration + bsz - 1, batch_size=bsz, resume_warmup=warmup,
                        cpu_adam_denormal_mode=getattr(self.args, "cpu_adam_denormal_mode", "inherit"))
        for option in ("test_iterations", "save_iterations", "checkpoint_iterations",
                       "pre_mutation_save_iterations"):
            due = any(iteration <= target < iteration + bsz
                      for target in getattr(self.args, option, []))
            self.row[option + "_due"] = due
            self.active |= due
        for name, interval, enabled in (
            ("tensorboard", getattr(self.args, "tensorboard_interval", 0),
             bool(getattr(self.args, "tensorboard_visualizer", ""))),
            ("structure", getattr(self.args, "densification_interval", 0),
             not getattr(self.args, "disable_auto_densification", False)
             and iteration <= getattr(self.args, "densify_until_iter", 0)),
        ):
            self.row[name + "_due"] = bool(enabled and interval > 0
                and iteration + (-iteration) % interval < iteration + bsz)
        self.row["lncc_stage_active"] = bool(getattr(self.args, "citygsmvs", False)
            and not self.args.citygsmvs_disable_multi_view
            and iteration > self.args.citygsmvs_multi_view_start)
        self.events = []
        self.started = time.perf_counter()
        for field in ("cpu_adam_ms", "cpu_adam_sync_wait_ms", "neighbor_render_gpu_ms",
                      "lncc_forward_gpu_ms", "lncc_backward_gpu_ms", "backward_total_gpu_ms"):
            self.row[field] = 0.0
        self.row.update(lncc_sample_count=0, lncc_patch_side=0, neighbor_views=0,
                        lncc_backward_views=0, cuda_memory_samples=[])

    def cuda_memory(self, stage, *, reset_peak=False, **context):
        """Read allocator counters without synchronizing the CUDA stream."""
        if not self.active:
            return
        if reset_peak:
            torch.cuda.reset_peak_memory_stats()
        sample = dict(stage=stage, allocated_bytes=torch.cuda.memory_allocated(),
                      reserved_bytes=torch.cuda.memory_reserved(),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(), **context)
        self.row["cuda_memory_samples"].append(sample)
        self.row["cuda_peak_allocated_bytes"] = max(
            self.row.get("cuda_peak_allocated_bytes", 0), sample["peak_allocated_bytes"]
        )

    def add(self, name, value):
        if self.active:
            self.row[name] = self.row.get(name, 0.0) + value

    def record(self, **values):
        if self.active:
            self.row.update(values)

    def cuda_start(self, name):
        if not self.active:
            return None
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        return name, start, end, time.perf_counter()

    def cuda_end(self, token):
        if token is not None:
            name, start, end, host_start = token
            end.record()
            self.events.append((name, start, end))
            self.add(name + "_host_ms", 1000 * (time.perf_counter() - host_start))

    def watch_lncc_backward(self, loss, normal, distance):
        if not self.active or not loss.requires_grad:
            return
        inputs = tuple(value for value in (normal, distance) if value.requires_grad)
        if not inputs:
            return
        self.add("lncc_backward_views", 1)
        state = {}
        handles = []

        def begin(gradient):
            state["token"] = self.cuda_start("lncc_backward")

        def end(gradients):
            try:
                self.cuda_end(state.pop("token", None))
            finally:
                # register_multi_grad_hook captures its inputs' grad_fns in
                # closures installed on those same nodes. With train.py's
                # gc.disable(), leaving the hooks installed retains old
                # renderer leaves and their GPU gradients after backward.
                # Remove them as soon as both private LNCC inputs are done.
                for handle in handles:
                    handle.remove()
                handles.clear()

        handles.append(loss.register_hook(begin))
        # Both private inputs are used only by this LNCC branch. The callback
        # waits for both gradients, including an unused input reported as None.
        handles.append(torch.autograd.graph.register_multi_grad_hook(inputs, end))
        self._lncc_hook_groups.append(handles)

    def finish_batch(self, gaussians):
        self.clear_backward_hooks()
        if not self.active:
            return
        self.row["batch_total_ms"] = 1000 * (time.perf_counter() - self.started)
        self.row["housekeeping_ms"] = (self.row["batch_total_ms"]
                                       - self.row.get("train_update_ms", 0))
        for name, start, end in self.events:
            self.add(name + "_gpu_ms", start.elapsed_time(end))
        self.row["lncc_gpu_ms"] = (self.row["lncc_forward_gpu_ms"]
                                   + self.row["lncc_backward_gpu_ms"])
        self.row["gaussians_after"] = len(gaussians._xyz)
        observer_start = time.perf_counter()
        self.row["moments"] = momentum_sample(
            gaussians.optimizer.cpu_adam, gaussians._parameters,
            self.args.runtime_timing_momentum_rows,
        )
        self.row["momentum_observer_ms"] = 1000 * (time.perf_counter() - observer_start)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as stream:
            stream.write(json.dumps(self.row, allow_nan=False) + "\n")
        print(
            f"[Runtime] step={self.row['step']} "
            f"update={self.row.get('train_update_ms', 0):.1f}ms "
            f"CPUAdam={self.row['cpu_adam_ms']:.1f}ms "
            f"neighbor={self.row['neighbor_render_gpu_ms']:.1f}ms "
            f"LNCC_fwd={self.row['lncc_forward_gpu_ms']:.1f}ms "
            f"LNCC_bwd={self.row['lncc_backward_gpu_ms']:.1f}ms "
            f"backward_total={self.row['backward_total_gpu_ms']:.1f}ms "
            f"denormal={self.row['cpu_adam_denormal_mode']}"
            + (f" worker_checks={int(self.row['cpu_adam_thread_checks'])} "
               f"mode_mismatches={int(self.row['cpu_adam_mode_mismatches'])}"
               if 'cpu_adam_thread_checks' in self.row else "")
            + (f" peak_alloc={self.row['cuda_peak_allocated_bytes'] / 2**30:.2f}GiB"
               if 'cuda_peak_allocated_bytes' in self.row else ""),
            flush=True,
        )


@contextmanager
def render_memory_scope(args, stage, camera, selected_gaussians):
    """Capture the offending view even when it is outside a sampled batch."""
    observer = getattr(args, "_runtime_timings", None)
    context = dict(camera=str(camera.image_name), selected_gaussians=int(selected_gaussians))
    if observer is not None:
        observer.cuda_memory(stage + "_begin", **context)
    try:
        yield
    except torch.OutOfMemoryError:
        # These allocator queries do not allocate another tensor or synchronize.
        report = dict(stage=stage, **context,
                      iteration=getattr(observer, "row", {}).get("iteration"),
                      allocated_bytes=torch.cuda.memory_allocated(),
                      reserved_bytes=torch.cuda.memory_reserved(),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated())
        path = Path(args.model_path) / "oom_context.json"
        try:
            path.write_text(json.dumps(report, indent=2) + "\n")
        except OSError:
            pass  # Preserve the original CUDA exception even if the log disk is full.
        print(f"[CUDA OOM context] {json.dumps(report)}", flush=True)
        raise
    else:
        if observer is not None:
            observer.cuda_memory(stage + "_end", **context)


@contextmanager
def cuda_timing(args, name, enabled=True):
    observer = getattr(args, "_runtime_timings", None) if enabled else None
    token = observer.cuda_start(name) if observer is not None else None
    try:
        yield
    finally:
        if observer is not None:
            observer.cuda_end(token)


@contextmanager
def host_timing(args, name):
    observer = getattr(args, "_runtime_timings", None)
    started = time.perf_counter() if observer is not None and observer.active else None
    try:
        yield
    finally:
        if started is not None:
            observer.add(name + "_ms", 1000 * (time.perf_counter() - started))

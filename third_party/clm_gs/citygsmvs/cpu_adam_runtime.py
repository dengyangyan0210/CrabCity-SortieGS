"""Load the matching local CPU Adam wrapper/kernel without replacing site-packages."""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys


MODES = {"inherit": -1, "off": 0, "on": 1}


def load_extension():
    import cpu_adam
    if getattr(cpu_adam, "_citygsmvs_runtime_ready", False):
        return cpu_adam._C
    from torch.utils.cpp_extension import load
    root = Path(__file__).resolve().parents[1] / "submodules/cpu-adam"
    digest = hashlib.sha256(b"citygsmvs-cpu-adam-runtime-v1")
    for path in sorted((root / "csrc").glob("*")) + [root / "cpu_adam/__init__.py"]:
        if path.is_file():
            digest.update(path.read_bytes())
    name = "citygsmvs_cpu_adam_" + digest.hexdigest()[:12]
    os.environ.setdefault("MAX_JOBS", "1")
    extension = load(
        name=name,
        sources=[str(root / "csrc" / n) for n in ("cpu_adam.cpp", "cpu_adam_impl.cpp")],
        extra_cflags=["-O3", "-std=c++17", "-D__AVX256__", "-march=native",
                      "-fopenmp", "-D__DISABLE_CUDA__", "-Wno-reorder"],
        extra_ldflags=["-fopenmp"], with_cuda=False, verbose=False,
    )
    # This environment also contains CPU Adam variants with row-LR arguments.
    # Bind the repository wrapper to its own extension so the APIs always match.
    module_name = "_citygsmvs_local_cpu_adam"
    spec = importlib.util.spec_from_file_location(
        module_name, root / "cpu_adam/__init__.py",
        submodule_search_locations=[str(root / "cpu_adam")],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    sys.modules[module_name + "._C"] = extension
    spec.loader.exec_module(module)
    cpu_adam._C = extension
    cpu_adam.CPUAdam = module.CPUAdam
    cpu_adam.FusedCPUAdam = module.FusedCPUAdam
    cpu_adam._citygsmvs_runtime_ready = True
    return extension


def initialize(args):
    """Run before constructing optimizers, including any checkpoint restore."""
    mode = getattr(args, "cpu_adam_denormal_mode", "inherit")
    if mode not in MODES:
        raise ValueError("--cpu_adam_denormal_mode must be inherit, off or on")
    if mode != "inherit":
        extension = load_extension()
        print(f"[CPUAdam] denormal_mode={mode}; OpenMP worker FTZ/DAZ control; "
              f"extension={extension.__file__}", flush=True)


def configure(optimizer, mode="inherit", measure=False):
    import cpu_adam
    if not getattr(cpu_adam, "_citygsmvs_runtime_ready", False):
        if mode != "inherit":
            raise RuntimeError("Initialize the CityGSMVS CPU Adam runtime before constructing optimizers")
        return False
    cpu_adam._C.set_runtime_options(optimizer.opt_id, MODES[mode], measure)
    return True


def stats(optimizer):
    import cpu_adam
    values = cpu_adam._C.get_runtime_stats(optimizer.opt_id)
    return dict(zip(("cpu_adam_compute_ms", "cpu_adam_signal_wait_ms",
                     "cpu_adam_thread_checks", "cpu_adam_mode_mismatches"), values))

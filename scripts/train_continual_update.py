#!/usr/bin/env python3
"""Train a closed-form plasticity update and consolidate appearance with Chrono-Solar."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MANIFEST = json.loads((ROOT / "configs/crabcity_benchmark_manifest.json").read_text())
SCENES = {s["name"]: s for s in MANIFEST["scenes"]}
DEFAULTS = MANIFEST["default_method_config"]


def exposure_plan(n_base, n_update, budget, passes, base_quota=None):
    if min(n_base, n_update, budget) <= 0 or budget % 4 or passes < 0:
        raise ValueError("Require nonempty training splits, a positive multiple of four views and nonnegative passes")
    base = round(budget * n_base / (n_base + n_update)) if base_quota is None else base_quota
    if not 0 <= base <= budget:
        raise ValueError("Invalid BASE exposure quota")
    return dict(phase1_iters=budget, phase1_base=base, phase1_update=budget-base,
                phase2_mm_passes=passes, phase2_base=passes*n_base, phase2_update=passes*n_update)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=SCENES, default="Gymnasium")
    p.add_argument("--dataset-root", type=Path, default=Path(os.getenv("CRABCITY_ROOT", "data/CrabCity")))
    p.add_argument("--initial-checkpoint", type=Path, required=True)
    p.add_argument("--seed-ply", type=Path, help="Override the released 300k depth-guided seeds")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--clm-backbone-root", type=Path, default=ROOT / "third_party/clm_gs")
    p.add_argument("--enable-chrono-solar", action="store_true", default=True)
    p.add_argument("--no-chrono-solar", dest="enable_chrono_solar", action="store_false")
    p.add_argument("--chrono-mm-passes", type=int, default=DEFAULTS["chrono_mm_passes"])
    p.add_argument("--total-budget", type=int, default=DEFAULTS["primary_exposure_budget"], help="Primary views before appearance consolidation")
    p.add_argument("--prealloc-capacity", type=int, default=65_000_000)
    p.add_argument("--gate", choices=("analytic", "mlp", "none"), default=DEFAULTS["gate_mode"],
                   help="Use closed-form plasticity by default. mlp and none are ablation modes.")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="Show the release schedule without loading data or CUDA")
    args = p.parse_args(argv)
    scene = (args.dataset_root / args.scene).resolve()
    out = args.output_dir.resolve()
    splits = SCENES[args.scene]["splits"]
    cfg = dict(DEFAULTS["stage3_gate_config"])
    if args.gate == "mlp":
        archive = ROOT / "configs" / MANIFEST["checkpoint_archive"]["manifest"]
        cfg = json.loads(archive.read_text())["default_method_config"]["stage3_gate_config"]
    if args.enable_chrono_solar and args.chrono_mm_passes < 1:
        p.error("--chrono-mm-passes must be positive")
    try:
        reference = SCENES[args.scene]["primary_exposures"]
        base_quota = reference["base"] if args.total_budget == sum(reference.values()) else None
        quota = exposure_plan(splits["base_train"], splits["update_train"], args.total_budget,
                              args.chrono_mm_passes if args.enable_chrono_solar else 0, base_quota)
    except ValueError as e:
        p.error(str(e))
    cap = SCENES[args.scene]["max_sortie_frames"]
    if args.gate == "none":
        cfg.update(gamma_geo_min=1., gamma_pos_max=1., gamma_cov_max=1., eta_topo_max=1.)
    print(json.dumps(dict(scene=args.scene, gate=args.gate, config=cfg, quota=quota,
                          max_sortie_frames=cap)), flush=True)
    if args.dry_run:
        return

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("MKL_NUM_THREADS", "8")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    inputs = scene / "training"
    seeds = (args.seed_ply or inputs / "seeds.ply").resolve()
    proto = scene / "manifests/update_gauu_ratio01_citygsmvs_100k_v2"
    sparse = scene / "dataset/aligned_source/sparse/0"
    initial = args.initial_checkpoint.resolve()
    for path in [seeds, inputs / "depth_priors.npz", inputs / "scales.json",
                 inputs / "multi_view_joint.json", inputs / "tracks/images.bin",
                 sparse / "images.bin", sparse / "cameras.bin", args.clm_backbone_root / "citygsmvs/runtime.py",
                 *(initial / f"{n}.pt" for n in ("xyz", "scaling", "opacity", "rotation", "parameters"))]:
        if not path.is_file():
            p.error(f"Missing input: {path}")
    if out.exists() and any(out.iterdir()):
        p.error(f"Use a new or empty output directory: {out}")
    from continual_gs.utils.data_tools import read_names
    base, update, joint, held_out = [read_names(proto / f"{name}.txt")
                                    for name in ("base_train", "update_train", "joint_train", "eval")]
    if ((len(base), len(update)) != (splits["base_train"], splits["update_train"])
            or len(set(base + update)) != len(base) + len(update)
            or set(base + update) != set(joint) or set(joint).intersection(held_out)):
        p.error("Invalid or overlapping training and evaluation splits")
    if not args.enable_chrono_solar:
        from continual_gs.closed_loop.worker import run_continual_worker
        run_continual_worker(scene_dir=scene, initial_checkpoint=initial, seed_ply=seeds,
                             clm_backbone_root=args.clm_backbone_root.resolve(), output_dir=out,
                             gate_config=cfg, quota=quota, prealloc_capacity=args.prealloc_capacity,
                             gate_mode=args.gate)
        return

    # Release the geometry worker's CUDA context before allocating the appearance pyramid.
    cmd = sys.argv[1:] if argv is None else argv
    subprocess.run([sys.executable, str(Path(__file__).resolve()), *cmd, "--no-chrono-solar"], check=True)
    from continual_gs.closed_loop.chrono_solar_hooks import run_phase2_chrono_mm_consolidation
    snap = out / "saved_tensors_pre_mutation" / f"iteration_{args.total_budget-3}"
    stats = run_phase2_chrono_mm_consolidation(
        pre_snap_dir=snap, final_snap_dir=snap, chrono_save_path=out / "chrono_solar_pyramid.pt",
        sparse_dir=sparse, images_dir=scene / "dataset/images_4", base_train_names=base,
        update_train_names=update, quota=quota, warm_W34=None, seed=42, max_sortie_frames=cap)
    (out / "chrono_mm_stats.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()

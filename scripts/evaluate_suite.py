#!/usr/bin/env python3
"""Evaluate the released Chrono-Solar checkpoint or score an existing triangle mesh."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCENES = {s["name"]: s for s in json.loads(
    (ROOT / "configs/crabcity_benchmark_manifest.json").read_text())["scenes"]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=SCENES, default="Gymnasium")
    p.add_argument("--dataset-root", type=Path, default=Path(os.getenv("CRABCITY_ROOT", "data/CrabCity")))
    p.add_argument("--checkpoint", type=Path, help="Directory containing xyz.pt and the other four tensors")
    p.add_argument("--chrono-pyramid", type=Path)
    p.add_argument("--mesh", type=Path, help="Use an existing native-frame mesh instead of TSDF extraction")
    p.add_argument("--mesh-scope", choices=("full", "both"), default="both",
                   help="Score the full scene alone or also run the registered UPDATE-ROI protocol")
    p.add_argument("--roi-crop", type=Path)
    p.add_argument("--depth-root", type=Path, help="Directory of per-view LiDAR <stem>_depth.npy maps in metres")
    p.add_argument("--metrics", nargs="+", choices=("rgb", "mesh", "depth"), default=["rgb", "mesh"])
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    scene = args.dataset_root / args.scene
    proto = scene / "manifests/update_gauu_ratio01_citygsmvs_100k_v2"
    lidar = scene / "lidar_gt"
    gt = lidar / f"{args.scene}_lidar_gt_035m_sfm.ply"
    crop = lidar / "full_scene_crop.json"
    if args.roi_crop and args.mesh_scope == "full":
        p.error("--roi-crop requires --mesh-scope both")
    roi = (args.roi_crop or lidar / "update_roi_crop.json") if args.mesh_scope == "both" else None
    ckpt = args.checkpoint
    out = args.output_dir
    required = []
    if set(args.metrics) != {"mesh"} or not args.mesh:
        if ckpt is None:
            p.error("--checkpoint is required unless scoring an existing mesh only")
        required.extend(ckpt / f"{name}.pt" for name in ("xyz", "rotation", "scaling", "opacity", "parameters"))
    if "rgb" in args.metrics:
        pyr = args.chrono_pyramid or ckpt.parent.parent / "chrono_solar_pyramid.pt"
        required.append(pyr)
    if "mesh" in args.metrics:
        required.extend([gt, crop, args.mesh or scene / "training/multi_view_joint.json"])
        if roi is not None:
            required.append(roi)
    if "depth" in args.metrics and (not args.depth_root or not args.depth_root.is_dir()):
        p.error("--metrics depth requires --depth-root with per-view LiDAR maps")
    for path in required:
        if not path.is_file():
            p.error(f"Missing input: {path}")
    out.mkdir(parents=True, exist_ok=True)
    summary = {"scene": args.scene, "checkpoint": str(ckpt) if ckpt else None}
    if "rgb" in args.metrics:
        from continual_gs.closed_loop.evaluate_chrono_rgb import evaluate_chrono_rgb
        summary["rgb"] = evaluate_chrono_rgb(
            label=f"{args.scene}_continual_30k", checkpoint=ckpt, chrono_pyramid_path=pyr,
            aligned_source=scene / "dataset/aligned_source", images_dir=scene / "dataset/images_4",
            protocol_dir=proto, coverage_mask_dir=scene / "coverage_masks", output_dir=out, gpu=args.gpu)
    if "depth" in args.metrics:
        from continual_gs.mesh_eval.extract_mesh import evaluate_depth
        summary["depth"] = evaluate_depth(ckpt, scene, args.depth_root)
    if "mesh" in args.metrics:
        mesh = args.mesh
        if mesh is None:
            from continual_gs.mesh_eval.extract_mesh import extract_mesh
            mesh = extract_mesh(ckpt, scene, out)
        from continual_gs.mesh_eval.evaluate_prf1 import evaluate_mesh
        summary["mesh"] = evaluate_mesh(mesh, gt, crop, roi, SCENES[args.scene]["tau_meters"])
        print("Mesh metrics (%)", summary["mesh"], flush=True)
    dest = out / "summary_metrics.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp.replace(dest)
    print(f"Saved {dest}")


if __name__ == "__main__":
    main()

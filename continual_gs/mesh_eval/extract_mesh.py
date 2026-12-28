"""Joint-training-view plane-depth TSDF and held-out expected-depth evaluation."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from continual_gs.utils.data_tools import read_names
from continual_gs.utils.lidar_sfm import read_views
from .depth_consistency import build_plan, fuse_with_consistency


def ensure_min_neighbours_pair_file(
    pair_path: Path,
    sparse_dir: Path,
    train_list_path: Path,
    min_neighbours: int = 3,
    out_pair_path: Path | None = None,
) -> Path:
    """Ensure every training reference in `pair_path` has at least `min_neighbours`
    training-only neighbours (`<= 8` total). Leaves `>= min_neighbours` references
    untouched and tops up rare turnaround/edge cameras strictly from `train_list_path`
    using progressive `(angle_deg, distance_sfm)` tiers so zero held-out `eval` views
    ever enter.
    """
    rows = [json.loads(line) for line in pair_path.read_text().splitlines() if line.strip()]
    min_len = min((len(r["nearest_name"]) for r in rows), default=0)
    if min_len >= min_neighbours:
        return pair_path

    train_names = [x.strip() for x in train_list_path.read_text().splitlines() if x.strip()]
    views_map = {v["name"]: v for v in read_views(sparse_dir, None, train_list_path)}
    stem_to_name = {Path(n).name.split(".")[0]: n for n in train_names}
    ordered_stems = [Path(n).name.split(".")[0] for n in train_names]
    poses = np.stack([views_map[stem_to_name[s]]["T_w2c"] for s in ordered_stems]).astype(np.float64)
    rots, trans = poses[:, :3, :3], poses[:, :3, 3]
    centres = -np.einsum("nji,nj->ni", rots, trans)
    rays = rots[:, 2, :]
    rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
    stem_to_idx = {s: i for i, s in enumerate(ordered_stems)}

    new_rows = []
    topped = []
    for r in rows:
        ref = r["ref_name"]
        ref_stem = Path(ref).name.split(".")[0]
        use_ext = ("." in ref)
        cur = list(r["nearest_name"])
        if len(cur) < min_neighbours:
            i = stem_to_idx[ref_stem]
            dist = np.linalg.norm(centres - centres[i], axis=1)
            ang = np.degrees(np.arccos(np.clip(rays @ rays[i], -1.0, 1.0)))
            order = np.lexsort((ang, dist))
            existing_stems = {Path(x).name.split(".")[0] for x in cur} | {ref_stem}
            for min_d, max_ang, max_dist in (
                (0.01, 45.0, 300.0),
                (0.01, 60.0, 450.0),
                (0.01, 90.0, 800.0),
                (0.0, 180.1, 1e9),
            ):
                for j in order:
                    s_cand = ordered_stems[int(j)]
                    if s_cand in existing_stems:
                        continue
                    if dist[j] >= min_d and ang[j] <= max_ang and dist[j] <= max_dist:
                        cur.append(stem_to_name[s_cand] if use_ext else s_cand)
                        existing_stems.add(s_cand)
                        if len(cur) >= min_neighbours:
                            break
                if len(cur) >= min_neighbours:
                    break
            r = {"ref_name": ref, "nearest_name": cur[:8]}
            topped.append((ref, len(cur[:8])))
        new_rows.append(r)

    dst = out_pair_path if out_pair_path is not None else pair_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + f".tmp.{os.getpid()}")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in new_rows))
    tmp.replace(dst)
    print(
        f"[Pairs-TopUp] Topped up {len(topped)} turnaround camera(s) to >={min_neighbours} "
        f"training-only neighbours -> {dst.name}: {topped[:5]}",
        flush=True,
    )
    return dst


def make_camera(view, *, device="cuda"):
    """Adapt the recorded K/T to the upstream projection-based camera API.

    Upstream to_cam_open3d uses pixel center (W-1)/2. Encoding the recorded
    principal point in projection preserves the exact CLM camera calibration.
    """
    import torch

    width, height = view["width"], view["height"]
    intrinsic = torch.as_tensor(view["K"], dtype=torch.float32, device=device)
    world_to_camera = torch.as_tensor(view["T_w2c"], dtype=torch.float32, device=device).T.contiguous()
    projection = torch.zeros((4, 4), device=device)
    projection[0, 0] = 2 * intrinsic[0, 0] / width
    projection[1, 1] = 2 * intrinsic[1, 1] / height
    projection[0, 2] = 2 * (intrinsic[0, 2] - (width-1)/2) / width
    projection[1, 2] = 2 * (intrinsic[1, 2] - (height-1)/2) / height
    projection[2, 2], projection[2, 3], projection[3, 2] = 100/99.99, -1/99.99, 1
    return SimpleNamespace(width=width, height=height, intrinsic=intrinsic,
                           world_to_camera=world_to_camera, world_view_transform=world_to_camera,
                           projection=projection.T.contiguous())


def native_camera(view, *, device='cuda'):
    calibrated = view
    camera = make_camera(calibrated, device=device)
    camera.image_width, camera.image_height = view['width'], view['height']
    camera.Fx, camera.Fy = float(view['K'][0, 0]), float(view['K'][1, 1])
    camera.Cx, camera.Cy = float(calibrated['K'][0, 2]), float(calibrated['K'][1, 2])
    camera.R, camera.T = np.asarray(view['T_w2c'])[:3, :3].T, np.asarray(view['T_w2c'])[:3, 3]
    camera.create_k_on_gpu = lambda: camera.intrinsic
    return camera


def load_geometry(checkpoint):
    import torch

    result = {}
    expected_count = None
    names = {"xyz": ("means", 3), "rotation": ("quats", 4),
             "scaling": ("scales", 3), "opacity": ("opacities", 1)}
    for filename, (key, columns) in names.items():
        path = checkpoint / f"{filename}.pt"
        raw = torch.load(path, map_location="cpu", mmap=True, weights_only=True).detach()
        if expected_count is None:
            expected_count = len(raw)
        if tuple(raw.shape) != (expected_count, columns) or raw.dtype != torch.float32:
            raise ValueError(f"Unexpected tensor shape/dtype: {path}: {raw.shape}, {raw.dtype}")
        for chunk in raw.split(262144):
            if not torch.isfinite(chunk).all().item():
                raise ValueError(f"Non-finite checkpoint geometry: {path}")
        values = raw.to("cuda")
        # These activations are BaseGaussianModel.setup_functions in CLM-GS.
        if filename == "rotation":
            if not (values.norm(dim=1) > 1e-12).all().item():
                raise ValueError("Checkpoint contains a zero rotation quaternion")
            values = torch.nn.functional.normalize(values, dim=1)
        elif filename == "scaling":
            values = torch.exp(values)
        elif filename == "opacity":
            values = torch.sigmoid(values).squeeze(1)
        if not torch.isfinite(values).all().item():
            raise ValueError(f"Non-finite activated checkpoint geometry: {path}")
        result[key] = values.contiguous()
    # Required by gsplat's interface, but replaced by camera Z in ED mode.
    result["colors"] = torch.zeros((expected_count, 1), dtype=torch.float32, device="cuda")
    return result


def scene_views(scene, split):
    protocol = scene / "manifests/update_gauu_ratio01_citygsmvs_100k_v2"
    sparse = scene / "dataset/aligned_source/sparse/0"
    names = read_names(protocol / f"{split}.txt")
    views = read_views(sparse, scene / "dataset/images_4", protocol / f"{split}.txt")
    return protocol, sparse, names, {v["name"]: v for v in views}


@torch.inference_mode()
def evaluate_depth(checkpoint, scene, depth_root):
    """Mean of per-view MAE in metres. Missing predictions count as zero depth."""
    from gsplat import rasterization
    from continual_gs.utils.eval_helpers import load_update_masks

    protocol, _, _, views = scene_views(scene, "eval")
    geometry = load_geometry(checkpoint)
    result = {}
    for split in ("base_eval", "update_eval"):
        names = read_names(protocol / f"{split}.txt")
        masks = load_update_masks(scene / "coverage_masks", names) if split == "update_eval" else {}
        scores = {"whole": []}
        for name in names:
            v = views[name]
            gt = np.load(depth_root / f"{Path(name).stem}_depth.npy", allow_pickle=False)
            measured = np.isfinite(gt) & (gt > 0)
            if not measured.any():
                raise ValueError(f"Empty LiDAR reference for {name}")
            out, alpha, _ = rasterization(
                **geometry, viewmats=torch.as_tensor(v["T_w2c"], dtype=torch.float32, device="cuda")[None],
                Ks=torch.as_tensor(v["K"], dtype=torch.float32, device="cuda")[None],
                width=v["width"], height=v["height"], near_plane=0.01, far_plane=1e10,
                radius_clip=0.0, eps2d=0.3, packed=True, tile_size=16, backgrounds=None,
                sh_degree=None, render_mode="ED", rasterize_mode="classic")
            pred = out[0, ..., 0].cpu().numpy()
            a = alpha[0, ..., 0].cpu().numpy()
            valid = np.isfinite(pred) & (pred > 0) & np.isfinite(a) & (a > 1e-6)
            err = np.abs(np.where(valid, pred, 0.0).astype(np.float64) - gt)
            scores["whole"].append(err[measured].mean())
            for key, mask in masks.get(name, {}).items():
                if mask.any() and (mask & measured).any():
                    scores.setdefault(key, []).append(err[mask & measured].mean())
        result[split] = {key: {"mae_m": float(np.mean(values)), "views": len(values)}
                         for key, values in scores.items()}
    return result


@torch.inference_mode()
def extract_mesh(checkpoint, scene, output):
    import open3d as o3d
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "third_party/clm_gs"))
    import utils.general_utils as native_utils
    from strategies.base_engine import calculate_filters, pipeline_forward_geometry_one_step

    protocol, sparse, names, views = scene_views(scene, "joint_train")
    if set(names).intersection(read_names(protocol / "eval.txt")):
        raise ValueError("Held-out cameras found in joint training list")
    pair_file = ensure_min_neighbours_pair_file(
        scene / "training/multi_view_joint.json", sparse, protocol / "joint_train.txt",
        out_pair_path=output / "multi_view_joint_min3.json")
    config = dict(camera_intrinsics_mode="colmap", radius_clip=0.0, white_background=False)
    plan = build_plan(views, names, names, config, pair_file=pair_file, neighbours=8,
                      min_consistent=2, max_reprojection_px=1.0, min_z=0.1, chunk_rows=128)
    native_utils.set_args(SimpleNamespace(**config))
    geometry = load_geometry(checkpoint)
    del geometry["colors"]

    def render_depth(name):
        cam = native_camera(views[name])
        native_utils.set_img_size(cam.image_height, cam.image_width)
        filters, _, _ = calculate_filters([cam], geometry["means"], geometry["opacities"],
                                         geometry["scales"], geometry["quats"])
        ids = filters[0]
        package = pipeline_forward_geometry_one_step(
            geometry["opacities"][ids, None], geometry["scales"][ids],
            geometry["quats"][ids], geometry["means"][ids], cam)
        depth = package["plane_depth"]
        valid = package["depth_valid"] & torch.isfinite(depth) & (depth > 1e-4)
        return torch.where(valid, depth, 0.0).float().cpu()

    def release_geometry():
        geometry.clear()
        torch.cuda.empty_cache()

    def integrate(maps):
        tsdf = o3d.pipelines.integration
        volume = tsdf.ScalableTSDFVolume(voxel_length=0.5, sdf_trunc=1.5,
                                          color_type=tsdf.TSDFVolumeColorType.RGB8)
        for name, depth in zip(names, maps, strict=True):
            # Match the reference CUDA projection. CPU rounding changes the
            # OfficeBuilding intrinsics by one float32 ULP and alters TSDF vertices.
            cam = native_camera(views[name])
            w, h = cam.width, cam.height
            ndc = torch.tensor([[w/2, 0, 0, (w-1)/2], [0, h/2, 0, (h-1)/2], [0, 0, 0, 1]],
                               dtype=torch.float32, device=cam.projection.device)
            K = (cam.projection @ ndc.T)[:3, :3].T.cpu().numpy()
            intrinsics = o3d.camera.PinholeCameraIntrinsic(w, h, K[0,0], K[1,1], K[0,2], K[1,2])
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(np.zeros((h, w, 3), np.uint8)),
                o3d.geometry.Image(np.ascontiguousarray(depth.numpy().reshape(h, w))),
                depth_scale=1.0, depth_trunc=250.0, convert_rgb_to_intensity=False)
            volume.integrate(rgbd, intrinsics, cam.world_to_camera.T.cpu().numpy())
        return volume.extract_triangle_mesh()

    mesh, report = fuse_with_consistency(render_depth, release_geometry, integrate, views, plan, output)
    (output / "depth_consistency.json").write_text(json.dumps(report, indent=2) + "\n")
    labels, counts, _ = mesh.cluster_connected_triangles()
    if not len(counts):
        raise ValueError("Empty TSDF mesh")
    threshold = max(50, sorted(counts, reverse=True)[min(len(counts), 50) - 1])
    mesh.remove_triangles_by_mask(np.asarray(counts)[np.asarray(labels)] < threshold)
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    if not len(mesh.triangles):
        raise ValueError("No triangles after component filtering")
    mesh.compute_vertex_normals()
    mesh.vertex_colors = o3d.utility.Vector3dVector()
    dest = output / "mesh.ply"
    if not o3d.io.write_triangle_mesh(str(dest), mesh):
        raise OSError(f"Could not write {dest}")
    return dest

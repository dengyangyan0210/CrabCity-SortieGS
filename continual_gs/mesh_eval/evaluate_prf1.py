"""Native full-scene and CityGaussianV2-registered UPDATE-ROI surface metrics."""
from pathlib import Path
import copy

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
import trimesh

SAMPLING_SEED = 20260819


def score_crop(pred, gt, crop, tau, dtype=np.float32):
    vol = o3d.visualization.read_selection_polygon_volume(str(crop))

    def points(cloud):
        cropped = vol.crop_point_cloud(cloud).voxel_down_sample(tau / 2)
        return np.asarray(cropped.points, dtype=dtype)

    ref = points(gt)
    if not len(ref):
        raise ValueError(f"Empty LiDAR crop: {crop}")
    pts = points(pred)

    def hit_rate(src, dst):
        if not len(src) or not len(dst):
            return 0.0
        d, _ = cKDTree(dst).query(src, distance_upper_bound=4 * tau, workers=8)
        return 100.0 * float((d < tau).mean())

    p = hit_rate(pts, ref)
    r = hit_rate(ref, pts)
    return {"precision_pct": round(p, 2), "recall_pct": round(r, 2),
            "f1_pct": round(2 * p * r / max(p + r, 1e-8), 2),
            "gt_voxels": len(ref), "pred_voxels": len(pts)}


def evaluate_mesh(mesh_path: Path, gt_path: Path, full_crop: Path, roi_crop: Path | None, tau: float):
    """Use the fixed, unrounded scene tolerance for both evaluation volumes."""
    for path in (mesh_path, gt_path, full_crop, roi_crop):
        if path is not None and not path.is_file():
            raise FileNotFoundError(path)
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("Expected a positive tolerance in metres")
    mesh = trimesh.load_mesh(str(mesh_path))
    count = len(mesh.vertices) + len(mesh.faces)
    if not len(mesh.faces):
        raise ValueError(f"No triangles in {mesh_path}")
    sampled, _ = trimesh.sample.sample_surface(mesh, count, seed=SAMPLING_SEED)
    xyz = np.vstack([np.asarray(mesh.vertices, dtype=np.float32), sampled.astype(np.float32)])
    del mesh, sampled
    pred = o3d.geometry.PointCloud()
    pred.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    del xyz
    gt = o3d.io.read_point_cloud(str(gt_path))
    if not len(gt.points):
        raise ValueError(f"No LiDAR points in {gt_path}")
    full = score_crop(pred, gt, full_crop, tau)
    del pred
    full["alignment"] = "identity"
    print("Full-scene metrics (%)", full, flush=True)
    metrics = {"mesh_path": str(mesh_path), "sampling_seed": SAMPLING_SEED,
               "tau_meters": tau, "full": full}
    if roi_crop is not None:
        metrics["update_roi"] = evaluate_registered_roi(mesh_path, gt, roi_crop, tau)
    return metrics


def evaluate_registered_roi(mesh_path, gt, roi_crop, tau):
    """Reproduce the separately reported ROI protocol. See THIRD_PARTY_NOTICES.md."""
    mesh = trimesh.load_mesh(str(mesh_path))
    requested = len(mesh.vertices) + len(mesh.faces)
    print(f"ROI: sampling {requested} surface points", flush=True)
    sampled, _ = trimesh.sample.sample_surface_even(mesh, requested, seed=SAMPLING_SEED)
    del mesh
    pred = o3d.geometry.PointCloud()
    pred.points = o3d.utility.Vector3dVector(np.ascontiguousarray(sampled, dtype=np.float64))
    del sampled
    volume = o3d.visualization.read_selection_polygon_volume(str(roi_crop))
    registration = o3d.pipelines.registration

    def downsample(cloud, voxel):
        cropped = volume.crop_point_cloud(cloud)
        if not len(cropped.points):
            raise ValueError(f"Empty registration crop: {roi_crop}")
        if voxel:
            return cropped.voxel_down_sample(voxel)
        return cropped.uniform_down_sample(max(1, round(len(cropped.points) / 4_000_000)))

    transform = np.eye(4)
    for voxel, distance in [(tau, 80 * tau), (tau / 2, 20 * tau), (None, 2 * tau)]:
        print(f"ROI: point-to-point ICP, correspondence threshold {distance:.6f} m", flush=True)
        aligned = copy.deepcopy(pred).transform(transform)
        # Retain the original positional criteria arguments (relative fitness and relative RMSE).
        result = registration.registration_icp(
            downsample(aligned, voxel), downsample(gt, voxel), distance, np.eye(4),
            registration.TransformationEstimationPointToPoint(with_scaling=True),
            registration.ICPConvergenceCriteria(1e-6, 20))
        transform = result.transformation @ transform
        del aligned, result
    roi = score_crop(pred.transform(transform), gt, roi_crop, tau, dtype=np.float64)
    roi.update(alignment="three-stage similarity ICP", transform=transform.tolist())
    return roi

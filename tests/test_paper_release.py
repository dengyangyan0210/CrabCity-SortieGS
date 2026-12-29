"""Regression tests for the benchmark, training CLI and BASE weights."""
import contextlib
import inspect
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from continual_gs.closed_loop.chrono_solar_hooks import run_phase2_chrono_mm_consolidation
from continual_gs.closed_loop.worker import load_depth_priors, run_continual_worker
from continual_gs.plasticity.closed_form import NSPConfig
from scripts import train_continual_update as train
from scripts import release_files
from scripts import evaluate_suite as evaluate


class PaperRelease(unittest.TestCase):
    def test_gate_config(self):
        cfg = NSPConfig(**train.MANIFEST["default_method_config"]["stage3_gate_config"])
        self.assertEqual(cfg, NSPConfig())

    def test_reference_and_all_dry_runs(self):
        scenes = train.SCENES
        self.assertEqual(len(scenes), 6)
        scores = [s["continual_30k_metrics"]["Full_Mesh_F1_pct"] for s in scenes.values()]
        self.assertEqual(round(sum(scores)/len(scores), 2), 46.18)
        gym = scenes["Gymnasium"]["continual_30k_metrics"]
        self.assertEqual((gym["gaussian_count"], gym["Full_Mesh_F1_pct"]), (26114315, 57.12))
        for key, scene in scenes.items():
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                train.main(["--scene", key, "--initial-checkpoint", "init", "--output-dir", "out", "--dry-run"])
            run = json.loads(buf.getvalue())
            q = run["quota"]
            self.assertEqual(run["gate"], "analytic")
            self.assertEqual(run["config"]["lambda_stab"], .95)
            self.assertEqual(run["config"]["tau_ent"], .2)
            self.assertEqual(run["max_sortie_frames"], 0 if key=="Gymnasium" else 168)
            self.assertEqual(q["phase1_iters"], 30000)
            self.assertEqual(q["phase1_base"], scene["primary_exposures"]["base"])
            self.assertEqual(q["phase1_base"] + q["phase1_update"], 30000)
            self.assertEqual(q["phase2_base"], 5 * scene["splits"]["base_train"])
            self.assertEqual(q["phase2_update"], 5 * scene["splits"]["update_train"])

    def test_base_checkpoints(self):
        self.assertEqual(release_files.BENCHMARK, train.MANIFEST)
        expected = {f"{sc}/initial_100k/iteration_99997/{name}.pt" for sc in train.SCENES
                    for name in ("xyz", "opacity", "rotation", "scaling", "parameters", "citygsmvs_state")}
        self.assertEqual(set(release_files.CHECKPOINTS), expected)

    def test_closed_form_results_match_training_defaults(self):
        ref = json.loads((train.ROOT / "configs/closed_form_results.json").read_text())
        self.assertEqual(set(ref["scenes"]), set(train.SCENES))
        self.assertEqual((ref["gate"], ref["gate_params"], ref["gate_train_steps"]), ("analytic", 0, 0))
        for scene, scores in ref["scenes"].items():
            with self.subTest(scene=scene):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    train.main(["--scene", scene, "--initial-checkpoint", "init", "--output-dir", "out", "--dry-run"])
                run = json.loads(buf.getvalue())
                self.assertEqual(run["gate"], ref["gate"])
                self.assertEqual(run["config"], ref["gate_config"])
                self.assertEqual(run["max_sortie_frames"], scores["max_sortie_frames"])
                self.assertEqual(run["quota"]["phase2_mm_passes"], ref["chrono_passes"])
                for subset in ("base", "update"):
                    self.assertEqual(run["quota"]["phase1_" + subset], scores["primary_exposures"][subset])
                current = train.SCENES[scene]["continual_30k_metrics"]
                self.assertEqual(current["gaussian_count"], scores["gaussian_count"])
                self.assertEqual(current["Full_Mesh_F1_pct"], scores["Native_F1_pct"])
                self.assertEqual(current["time_s"], scores["Time_s"])
                for key in ("B_PSNR", "U_PSNR", "Overall_PSNR", "Overall_SSIM", "Overall_LPIPS"):
                    self.assertEqual(current[key], round(scores[key], 2 if key.endswith("PSNR") else 3))
                self.assertEqual(scores["Gaussians_M"], scores["gaussian_count"] / 1e6)
        for k, value in ref["macro_mean"].items():
            self.assertAlmostEqual(value, sum(s[k] for s in ref["scenes"].values()) / len(ref["scenes"]))
        mean = ref["macro_mean"]
        self.assertEqual(round(mean["Native_F1_pct"], 2), train.MANIFEST["mean_full_mesh_f1_pct"])
        self.assertEqual(round(mean["Overall_PSNR"], 2), 27.13)
        self.assertEqual(round(mean["Time_s"]), 2431)

    def test_lossless_prior_read(self):
        bits = np.array([[[1000, 500, 65500, 1]]], dtype=np.uint16)
        delta = bits.copy()
        delta[..., 1:] -= bits[..., :-1]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"depth_priors.npz"
            np.savez_compressed(path, frame=delta)
            actual = load_depth_priors(path, ["frame.JPG"])["frame"].numpy().view(np.uint16)
            np.testing.assert_array_equal(bits, actual)
            with self.assertRaises(ValueError):
                load_depth_priors(path, ["held_out.JPG"])

    def test_train_calls_actual_signatures(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            scene = d/"Gymnasium"
            for name in ("training/seeds.ply", "training/tracks/images.bin", "training/depth_priors.npz",
                         "training/multi_view_joint.json", "training/scales.json",
                         "dataset/aligned_source/sparse/0/images.bin", "dataset/aligned_source/sparse/0/cameras.bin"):
                path = scene/name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.touch()
            for name in ("xyz", "rotation", "scaling", "opacity", "parameters"):
                (d/f"{name}.pt").touch()
            proto = scene/"manifests/update_gauu_ratio01_citygsmvs_100k_v2"
            proto.mkdir(parents=True)
            b = [f"b{i}.jpg" for i in range(1448)]
            u = [f"u{i}.jpg" for i in range(430)]
            for key, names in dict(base_train=b, update_train=u, joint_train=b+u, eval=["test.jpg"]).items():
                (proto/f"{key}.txt").write_text("\n".join(names))
            out = d/"output"
            args = ["--initial-checkpoint", str(d), "--dataset-root", str(d), "--output-dir", str(out)]
            with patch.object(train.multiprocessing, "get_context") as launch, patch(
                "continual_gs.closed_loop.chrono_solar_hooks.run_phase2_chrono_mm_consolidation",
                return_value={}) as mm:
                worker = launch.return_value.Process.return_value
                worker.start.side_effect = out.mkdir
                worker.exitcode = 0
                train.main(args)
                launch.assert_called_once_with("spawn")
                worker.join.assert_called_once_with()
                task = launch.return_value.Process.call_args.kwargs
                self.assertIs(task["target"], run_continual_worker)
                inspect.signature(run_continual_worker).bind(**task["kwargs"])
                self.assertEqual(task["kwargs"]["seed_ply"], scene/"training/seeds.ply")
                self.assertEqual(task["kwargs"]["gate_config"], train.DEFAULTS["stage3_gate_config"])
                self.assertEqual(task["kwargs"]["quota"], mm.call_args.kwargs["quota"])
                inspect.signature(run_phase2_chrono_mm_consolidation).bind(**mm.call_args.kwargs)
                self.assertEqual(mm.call_args.kwargs["pre_snap_dir"].name, "iteration_29997")
                self.assertEqual(mm.call_args.kwargs["quota"]["phase2_base"], 7240)
                self.assertEqual(mm.call_args.kwargs["max_sortie_frames"], 0)

    def test_evaluation_requires_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            for name in ("xyz", "rotation", "scaling", "opacity", "parameters"):
                (d/f"{name}.pt").touch()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                evaluate.main(["--checkpoint", str(d), "--chrono-pyramid", str(d/"missing.pt"),
                               "--metrics", "rgb", "--output-dir", folder])
            self.assertFalse((d/"summary_metrics.json").exists())

    def test_mesh_only_entrypoint(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            gt = d/"Gymnasium/lidar_gt"
            gt.mkdir(parents=True)
            for name in ("Gymnasium_lidar_gt_035m_sfm.ply", "full_scene_crop.json", "update_roi_crop.json"):
                (gt/name).touch()
            mesh = d/"mesh.ply"
            mesh.touch()
            mock = {"full":{"f1_pct": 81.25}, "update_roi":{"f1_pct": 72.0}}
            with patch("continual_gs.mesh_eval.evaluate_prf1.evaluate_mesh", return_value=mock) as scorer:
                evaluate.main(["--dataset-root", folder, "--metrics", "mesh", "--mesh", str(mesh),
                               "--output-dir", folder])
                scorer.assert_called_once()
            self.assertEqual(json.loads((d/"summary_metrics.json").read_text())["mesh"], mock)

    def test_default_scores_rgb_and_mesh(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            for name in ("xyz", "rotation", "scaling", "opacity", "parameters", "chrono_solar_pyramid"):
                (d/f"{name}.pt").touch()
            for name in ("training/multi_view_joint.json", "lidar_gt/Gymnasium_lidar_gt_035m_sfm.ply",
                         "lidar_gt/full_scene_crop.json", "lidar_gt/update_roi_crop.json"):
                path = d/"Gymnasium"/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            with patch("continual_gs.closed_loop.evaluate_chrono_rgb.evaluate_chrono_rgb", return_value={}) as rgb, \
                 patch("continual_gs.mesh_eval.extract_mesh.extract_mesh", return_value=d/"mesh.ply") as extract, \
                 patch("continual_gs.mesh_eval.evaluate_prf1.evaluate_mesh", return_value={}) as score:
                evaluate.main(["--dataset-root", folder, "--checkpoint", folder,
                               "--chrono-pyramid", str(d/"chrono_solar_pyramid.pt"), "--output-dir", folder])
                for function in (rgb, extract, score):
                    function.assert_called_once()

    def test_full_mesh_identity_on_real_triangle(self):
        import open3d as o3d
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            gt = d/"Gymnasium/lidar_gt"
            gt.mkdir(parents=True)
            vertices = o3d.utility.Vector3dVector([[0, 0, 0], [0.05, 0, 0], [0, 0.05, 0]])
            mesh = o3d.geometry.TriangleMesh(vertices, o3d.utility.Vector3iVector([[0, 1, 2]]))
            o3d.io.write_triangle_mesh(str(d/"mesh.ply"), mesh)
            o3d.io.write_point_cloud(str(gt/"Gymnasium_lidar_gt_035m_sfm.ply"), o3d.geometry.PointCloud(vertices))
            (gt/"full_scene_crop.json").write_text(json.dumps({
                "class_name": "SelectionPolygonVolume", "version_major": 1, "version_minor": 0,
                "orthogonal_axis": "Z", "axis_min": -1, "axis_max": 1,
                "bounding_polygon": [[-1,-1,0], [1,-1,0], [1,1,0], [-1,1,0]]}))
            evaluate.main(["--dataset-root", folder, "--metrics", "mesh", "--mesh-scope", "full",
                           "--mesh", str(d/"mesh.ply"), "--output-dir", folder])
            result = json.loads((d/"summary_metrics.json").read_text())["mesh"]
            self.assertNotIn("update_roi", result)
            self.assertEqual(result["full"]["alignment"], "identity")
            self.assertEqual(result["full"]["f1_pct"], 100.0)

    def test_release_mask_index(self):
        from scripts.release_files import scene_inputs
        with tempfile.TemporaryDirectory() as folder:
            split = Path(folder)/"update_eval.txt"
            for scene in train.SCENES.values():
                n = scene["splits"]["update_eval"]
                split.write_text("".join(f"frame_{i}.JPG\n" for i in range(n)))
                inputs = scene_inputs(scene["name"], split)
                self.assertEqual(len(inputs), n + 5)
                self.assertIn(scene["name"]+"/coverage_masks/masks/frame_0.npz", inputs)
                split.write_text("frame.JPG\n" * n)
                with self.assertRaises(ValueError):
                    scene_inputs(scene["name"], split)

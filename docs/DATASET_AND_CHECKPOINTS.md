# CrabCity Dataset (`.ply` LiDAR GT) & Pre-Trained Checkpoints Guide

<div align="center">
  <h2>CrabCity: An Aerial-LiDAR Dataset for Continual 3D Gaussian Splatting</h2>
  <p><i>Capture Once. Revisit. Update.</i></p>
  <video controls autoplay loop muted playsinline width="100%" poster="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/resolve/main/assets/CrabCity_Promo_poster.jpg">
    <source src="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/resolve/main/assets/CrabCity_Promo_1080p_web.mp4" type="video/mp4">
    Your browser does not support the HTML5 video tag.
  </video>
  <p>
    <sub>🎬 <b>CrabCity Benchmark Overview</b> — Auto-playing muted for browser compliance; click 🔊 on the player bar to enable the instrumental soundtrack, or <a href="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/resolve/main/assets/CrabCity_Promo_1080p_web.mp4">direct-link / download HD MP4</a>.</sub>
  </p>
</div>

## Access

Request access on this page and wait for manual approval. The [model repository](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints) has its own approval process. See the [code and commands](https://github.com/dengyangyan0210/CrabCity-ContinualGS) for installation, downloads and evaluation.

The six scenes are `Gymnasium`, `OfficeBuilding`, `Residentialbuilding`, `campus`, `park` and `forest`. The [benchmark manifest](https://github.com/dengyangyan0210/CrabCity-ContinualGS/blob/main/configs/crabcity_benchmark_manifest.json) records train/evaluation counts, scene tolerances and 8-D Bi-Dir NSP-Net results. The six-scene mean full-scene Mesh F1 is **46.22%**. The updated Gymnasium checkpoint has **26,541,693 Gaussians** and **57.18% full-scene Mesh F1**.

## Scene layout

```text
<scene>/
  dataset/
    <scene>_images_4.tar                 Extract inside dataset/ to create images_4/
    aligned_source/sparse/0/             COLMAP intrinsics and poses
  manifests/
    base_gauu_ratio01/
    update_gauu_ratio01_citygsmvs_100k_v2/
      base_train.txt, update_train.txt, joint_train.txt
      base_eval.txt, update_eval.txt, eval.txt
  training/
    seeds.ply                            300,000 depth-guided seeds
    tracks/images.bin                    Training-only joint point observations
    multi_view_joint.json                Training-only neighbour lists
    scales.json                          Monocular depth scale and offset records
    depth_priors.npz                     Modulated FP16 inverse depths by image stem
  coverage_masks/masks/<stem>.npz         UPDATE evaluation regions
  lidar_gt/
    <scene>_lidar_gt_035m_sfm.ply         Pre-aligned 0.35 m LiDAR surface
    full_scene_crop.json
    update_roi_crop.json
```

The loader reconstructs FP16 inverse depths losslessly by cumulatively summing the stored unsigned 16-bit differences along each row and reinterpreting the result as FP16. Training uses the joint observation file for co-visibility and the aligned COLMAP model for camera poses. The masks are used only for held-out RGB and optional depth scoring.

## Checkpoints

```text
<scene>/
  initial_100k/iteration_99997/
  continual_30k/
    saved_tensors_pre_mutation/iteration_29997/
    plasticity_net.pt                    Learned 8-D gate, configuration and diagnostics
    chrono_solar_pyramid.pt
    chrono_mm_stats.json
```

Each iteration directory contains `xyz.pt`, `opacity.pt`, `rotation.pt`, `scaling.pt` and `parameters.pt`. Keep the updated tensors and appearance pyramid from the same release. Verify both downloads with `python scripts/package_and_verify_release.py --mode verify --scenes Gymnasium` after extracting the RGB archive.

## Evaluation

The full-scene mesh score uses native coordinates with no registration. The Update-ROI column uses separate even surface sampling and three-stage similarity ICP. Both apply the same scene-specific tolerance. The LiDAR release includes the downsampled geometry and crop files only. Raw survey files and per-view LiDAR depth maps are excluded. The public default reports RGB and mesh scores. Depth MAE additionally requires the original per-view depth maps.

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

Request access on the [dataset page](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS) and the [checkpoint page](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints). Both requests require manual approval. The [training and evaluation guide](https://github.com/dengyangyan0210/CrabCity-ContinualGS#run-gymnasium) gives the commands.

The six scenes are `Gymnasium`, `OfficeBuilding`, `Residentialbuilding`, `campus`, `park` and `forest`. The [current benchmark manifest](https://github.com/dengyangyan0210/CrabCity-ContinualGS/blob/main/configs/crabcity_benchmark_manifest.json) covers the closed-form gate and Chrono-Solar. Across these scenes the mean overall PSNR is **27.13 dB**, mean full-scene mesh F1 is **46.18%** and mean update time is **2,431 s**. The Gymnasium closed-form run has **26,114,315 Gaussians** and **57.12% full-scene mesh F1**.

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

## Training the current method

Download the dataset and `initial_100k/iteration_99997` for each scene. The default analytic gate needs no network weights. The training command writes `geometry_stats.json`, `saved_tensors_pre_mutation/iteration_29997/`, `chrono_solar_pyramid.pt` and `chrono_mm_stats.json` under your output directory. Evaluate the tensors and pyramid from that run together.

## Downloadable checkpoints

The Hub archive contains the shared BASE checkpoints and the previous 8-D MLP updates. See the [archived manifest](https://github.com/dengyangyan0210/CrabCity-ContinualGS/blob/main/configs/archived_mlp_manifest.json) for the matching scores.

```text
<scene>/
  initial_100k/iteration_99997/
  continual_30k/
    saved_tensors_pre_mutation/iteration_29997/
    plasticity_net.pt                    Learned 8-D gate, configuration and diagnostics
    chrono_solar_pyramid.pt
    chrono_mm_stats.json
```

Each iteration directory contains `xyz.pt`, `opacity.pt`, `rotation.pt`, `scaling.pt` and `parameters.pt`. Keep the updated tensors and appearance pyramid from the same release. The archive verifier expects the complete scene download, including the archived `continual_30k` model. To verify it, run the following after extracting the images and setting the paths in the training guide.

```bash
hf download yangyan0210/CrabCity-ContinualGS-Checkpoints --include 'Gymnasium/continual_30k/*' --local-dir "$CHECKPOINT_ROOT"
python scripts/package_and_verify_release.py --mode verify --scenes Gymnasium
```

The verification step checks the archive hashes. A local closed-form training run has its own output directory and does not require this additional download.

## Evaluation

The full-scene mesh score uses native coordinates with no registration. The Update-ROI column uses separate even surface sampling and three-stage similarity ICP. Both apply the same scene-specific tolerance. The LiDAR release includes the downsampled geometry and crop files only. Raw survey files and per-view LiDAR depth maps are excluded. The public default reports RGB and mesh scores. Depth MAE additionally requires the original per-view depth maps.

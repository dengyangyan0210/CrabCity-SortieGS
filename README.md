# CrabCity-ContinualGS: Large-Scale Continual 3D Gaussian Splatting for Multi-Sortie Aerial Mapping

[![GitHub Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github)](https://github.com/dengyangyan0210/CrabCity-ContinualGS)
[![Dataset](https://img.shields.io/badge/Dataset-CrabCity_6_Scenes-FFD21E?logo=huggingface)](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-BASE_and_archived_MLP-007EC6?logo=huggingface)](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**SortieGS** updates a pretrained aerial 3D Gaussian Splatting model from additional UAV flights. This repository contains the PyTorch/CUDA implementation and evaluation tools for the six-scene **CrabCity** benchmark.

**Current method** · Closed-form plasticity and Chrono-Solar give **27.13 dB overall PSNR**, **46.18% full-scene mesh F1** and a mean update time of **2,431 s**.

**Checkpoints** · Start from the shared `initial_100k` weights to [train the closed-form update](#train-the-closed-form-update). The downloadable `continual_30k` weights belong to the [archived 8-D MLP runs](docs/ARCHIVED_MLP.md). Closed-form updates are currently available by training locally. Access to the data and checkpoint repositories requires separate manual approval.

<div align="center">
  <a href="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS">
    <img src="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/resolve/main/assets/CrabCity_Promo_poster.jpg" width="100%" alt="CrabCity Promotional Video">
  </a>
  <p>
    <sub>🎬 <b><a href="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS">Watch Auto-Playing Benchmark Overview on Hugging Face Dataset Homepage</a></b> (or <a href="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/resolve/main/assets/CrabCity_Promo_1080p_web.mp4">open direct 1080p HD MP4 stream</a>).</sub>
  </p>
</div>

---

## How SortieGS updates a scene

1. **Depth-guided seeding.** Bilaterally calibrated depth and a Beer–Lambert occupancy deficit identify underrepresented surfaces. The training inputs include 300,000 seed Gaussians per scene.
2. **Closed-form plasticity.** Projected radii and image gradients from BASE and UPDATE views determine historical stability $\Omega_{i,B}$ and refinement demand $S_{i,U}$. The [default gate](continual_gs/closed_loop/nsp_grow_hooks.py) evaluates $p_i=\sigma((S_{i,U}-0.95\Omega_{i,B})/0.20)$ directly. It scales geometry updates and the cloning and splitting scores. The first 450 batches collect statistics during densification. The remaining geometry updates use cached gates.
3. **Chrono-Solar.** Five passes over the training views adjust shared color and time-dependent appearance with geometry and opacity fixed. Gymnasium uses uncapped sorties. Each other scene uses a 168-frame cap.

The [benchmark manifest](configs/crabcity_benchmark_manifest.json) specifies training quotas, gate settings, scene splits, mesh tolerances and per-scene results. The [plasticity functions](continual_gs/plasticity/plasticity_net.py) define the statistics used by the analytic gate and the learned control.

## Six-scene comparison

| Method | B PSNR ↑ | U PSNR ↑ | Overall PSNR ↑ | SSIM ↑ | LPIPS ↓ | Full mesh F1 (%) ↑ | Time (s) ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| BASE (100k) | 26.56 | 18.25 | 24.40 | 0.754 | 0.310 | 43.52 | — |
| Joint retraining (100k) | 26.48 | 26.53 | 26.48 | 0.827 | 0.264 | 46.37 | 19793 |
| SkyAnchor (30k) | 24.36 | 23.50 | 24.11 | 0.755 | 0.304 | 3.37 | 11939 |
| CL-Splats (30k) | 25.67 | 17.12 | 23.45 | 0.738 | 0.321 | 42.99 | 2695 |
| On-the-Fly GS (30k) | 25.95 | 25.18 | 25.73 | 0.820 | 0.283 | 3.97 | 22876 |
| Baseline (30k) | 26.75 | 24.85 | 26.22 | 0.816 | 0.264 | 44.34 | 3717 |
| SortieGS (ours, 30k) | 27.52 | 26.09 | 27.13 | 0.828 | 0.252 | 46.18 | 2431 |

B and U denote held-out BASE and UPDATE views. Overall PSNR (dB), SSIM and LPIPS average all held-out images within each scene. Each scene has equal weight. The 30k budget counts primary camera exposures. SortieGS uses batches of four, followed by five Chrono-Solar passes.

Compared with the incremental baseline, SortieGS gained 0.90 dB overall and 1.84 percentage points in full-scene mesh F1. Recorded mean update time was 34.6% lower. Differences use the means before rounding. Each configuration ran once per scene. Timings include appearance consolidation where applicable and exclude data preparation, evaluation and mesh extraction. Hardware and execution paths can affect these measurements.

### Closed-form results by scene

The [per-scene scores](configs/closed_form_results.json) include the two mesh protocols and separate timings for geometry and appearance. The table reports full-scene F1 in the original coordinate frame.

| Scene | B PSNR | U PSNR | Overall PSNR | SSIM | LPIPS | Full mesh F1 (%) | #GS (M) | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gymnasium | 28.26 | 26.49 | 27.86 | 0.885 | 0.207 | 57.12 | 26.11 | 2058 |
| OfficeBuilding | 30.13 | 29.64 | 30.06 | 0.902 | 0.171 | 50.68 | 22.83 | 1575 |
| Residentialbuilding | 28.02 | 25.28 | 27.06 | 0.868 | 0.203 | 44.52 | 38.25 | 4602 |
| campus | 30.17 | 28.87 | 29.83 | 0.902 | 0.186 | 52.33 | 22.33 | 1609 |
| park | 27.76 | 26.65 | 27.48 | 0.840 | 0.305 | 39.95 | 23.74 | 1848 |
| forest | 20.78 | 19.62 | 20.48 | 0.571 | 0.440 | 32.49 | 35.12 | 2892 |
| Mean | 27.52 | 26.09 | 27.13 | 0.828 | 0.252 | 46.18 | 28.06 | 2431 |

## CrabCity

Both the [dataset](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS) and [checkpoints](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints) require manual approval. Request access on each page and sign in with the approved account. The six scenes contain 9,674 calibrated UAV images and pre-aligned, 0.35 m voxel-downsampled LiDAR geometry. See the [data guide](docs/DATASET_AND_CHECKPOINTS.md) for file layout and access instructions.

| Scene | `BASE` Train / Eval | `UPDATE` Train / Eval | Shared / New Sparse (%) | Surveyed DSM (`B` / `U` / `New` $\text{km}^2$) | Metric $\tau$ (m) | RGB + SfM Size | LiDAR GT (`.ply`) | Scene Link |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gymnasium** | 1,448 / 181 | 430 / 54 | 36.6 / 63.4 | 1.331 / 0.813 / 0.073 | 0.3446 | 2.98 GiB | 0.69 GiB (`30.9M` pts) | [HF Dataset](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/tree/main/Gymnasium) |
| **OfficeBuilding** | 948 / 119 | 176 / 22 | 31.1 / 68.9 | 1.056 / 0.435 / 0.024 | 0.3420 | 1.82 GiB | 0.67 GiB (`30.2M` pts) | [HF Dataset](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/tree/main/OfficeBuilding) |
| **Residential** (`Residentialbuilding`) | 700 / 88 | 374 / 47 | 17.9 / 82.1 | 1.484 / 0.935 / 0.154 | 0.3448 | 1.66 GiB | 1.05 GiB (`46.8M` pts) | [HF Dataset](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/tree/main/Residentialbuilding) |
| **Campus** (`campus`) | 750 / 94 | 267 / 34 | 32.4 / 67.6 | 0.736 / 0.596 / 0.157 | 0.3579 | 1.53 GiB | 0.39 GiB (`17.4M` pts) | [HF Dataset](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/tree/main/campus) |
| **Wetland Park** (`park`) | 1,367 / 171 | 447 / 56 | 28.3 / 71.7 | 1.219 / 0.607 / 0.125 | 0.3473 | 2.85 GiB | 0.80 GiB (`35.8M` pts) | [HF Dataset](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/tree/main/park) |
| **Forest** (`forest`) | 1,250 / 157 | 439 / 55 | 20.6 / 79.4 | 0.809 / 0.451 / 0.227 | 0.3429 | 1.77 GiB | 1.09 GiB (`48.7M` pts) | [HF Dataset](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/tree/main/forest) |
| **Total (6 Scenes)** | **6,463 / 810** | **2,133 / 268** | — | **6.635 / 3.837 / 0.760** | — | **12.61 GiB** | **4.69 GiB (`209.8M` pts)** | **[Hugging Face Hub](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS)** |

**Full-scene F1** uses the native metric frame (T = I), mesh vertices and V + F area-weighted samples. **Update-ROI F1** follows the separate CityGaussianV2 mesh protocol with V + F evenly spaced surface samples and three-stage similarity ICP inside the crop. Both use seed 20260819, voxel size τ/2 and a strict distance threshold of τ. The benchmark manifest gives unrounded per-scene tolerances in metres. The two columns use different registration and sampling procedures.

## Installation

Use Linux, Python 3.10, an NVIDIA GPU, a C++ compiler and a CUDA toolkit matching the PyTorch build. The reference setup uses PyTorch 2.7.1 with CUDA 11.8, a 24 GiB GPU and 128 GiB of host RAM. Mesh evaluation needs substantial host memory and temporary disk space. The pinned gsplat revision and CLM extensions are required for the CityGS-MVS backend.

```bash
conda env create -f environment.yml
conda activate continual_gs
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install --no-build-isolation ./third_party/clm_gs/submodules/simple-knn
python -m pip install --no-build-isolation ./third_party/clm_gs/submodules/clm_kernels
python -m pip install --no-build-isolation ./third_party/clm_gs/submodules/cpu-adam
python -m unittest discover -s tests
```

## Run Gymnasium

After approval, download the training inputs and the shared BASE checkpoint. The commands below use the current closed-form method.

```bash
hf auth login
export CRABCITY_ROOT=./data/CrabCity
export CHECKPOINT_ROOT=./checkpoints
hf download yangyan0210/CrabCity-ContinualGS --repo-type dataset --include 'Gymnasium/*' --local-dir "$CRABCITY_ROOT"
hf download yangyan0210/CrabCity-ContinualGS-Checkpoints --include 'Gymnasium/initial_100k/*' --local-dir "$CHECKPOINT_ROOT"
tar -xf "$CRABCITY_ROOT/Gymnasium/dataset/Gymnasium_images_4.tar" -C "$CRABCITY_ROOT/Gymnasium/dataset"
```

### Train the closed-form update

```bash
RUN=./outputs/Gymnasium/analytic_30k
python scripts/train_continual_update.py --scene Gymnasium \
  --initial-checkpoint "$CHECKPOINT_ROOT/Gymnasium/initial_100k/iteration_99997" \
  --gate analytic --output-dir "$RUN" --gpu 0
```

Use a new output directory for each run. Add `--dry-run` to inspect the schedule without loading tensors. The default `--gate analytic` has zero learned gate parameters and zero gate training steps. See `geometry_stats.json` for the executed mode and diagnostics. Only `--gate mlp` produces `plasticity_net.pt`. The `--gate none` control uses unscaled geometry updates and densification scores with the same replay schedule.

### Evaluate a trained update

```bash
python scripts/evaluate_suite.py --scene Gymnasium \
  --checkpoint "$RUN/saved_tensors_pre_mutation/iteration_29997" \
  --chrono-pyramid "$RUN/chrono_solar_pyramid.pt" \
  --metrics rgb mesh --output-dir ./eval_results/Gymnasium --gpu 0
```

The default run scores RGB, renders plane depth from joint training views, applies cross-view depth consistency, fuses a TSDF and reports both mesh scores in `summary_metrics.json`. Look for `mesh.full.f1_pct` and `mesh.update_roi.f1_pct`. Use `--metrics rgb` for RGB alone or `--metrics mesh --mesh-scope full` to reproduce the full-scene score without ROI registration. Missing required inputs cause an error. An existing triangle mesh can also be scored directly.

```bash
python scripts/evaluate_suite.py --scene Gymnasium --metrics mesh \
  --mesh ./eval_results/Gymnasium/mesh.ply --output-dir ./eval_results/mesh_only
```

Per-view LiDAR depth maps are excluded from the public dataset. To reproduce depth MAE with those references, supply `--metrics depth --depth-root PATH`, where PATH contains `<image_stem>_depth.npy` in metres for each held-out image. The downsampled mesh reference cannot recover that metric.

## Run all six scenes

Download the data for all six scenes and the six `initial_100k` checkpoints. Extract each image archive as above. The script trains and evaluates one scene at a time.

```bash
GATE=analytic OUTPUT_ROOT=./outputs/analytic GPU=0 bash scripts/run_all_6scenes.sh
```

To run a control, select `GATE=mlp` or `GATE=none` and use a different `OUTPUT_ROOT`. The [data guide](docs/DATASET_AND_CHECKPOINTS.md) covers file layout and verification of the old checkpoint archive.

## Acknowledgements and license

The continual learning modules are released under the [MIT License](LICENSE). The bundled [CityGS-MVS backend](third_party/clm_gs/SOURCE_PROVENANCE.json) builds on [CLM-GS](https://github.com/nyu-systems/CLM-GS) and retains its [research license](third_party/clm_gs/LICENSE.txt). Mesh evaluation uses the [Tanks and Temples protocol via CityGaussianV2](continual_gs/mesh_eval/THIRD_PARTY_NOTICES.md). We also use [gsplat](https://github.com/nerfstudio-project/gsplat), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and [Improved-GS](https://github.com/XiaoBin2001/Improved-GS).

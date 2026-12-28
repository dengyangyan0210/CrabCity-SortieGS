# CrabCity-ContinualGS: Large-Scale Continual 3D Gaussian Splatting for Multi-Sortie Aerial Mapping

[![GitHub Code](https://img.shields.io/badge/Code-GitHub-181717?logo=github)](https://github.com/dengyangyan0210/CrabCity-ContinualGS)
[![Dataset](https://img.shields.io/badge/Dataset-CrabCity_6_Scenes-FFD21E?logo=huggingface)](https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-12_Pretrained_Models-007EC6?logo=huggingface)](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official open-source PyTorch/CUDA implementation, **CrabCity** 6-scene UAV + Airborne LiDAR continual mapping benchmark, and pre-trained 3DGS checkpoints (`Initial 100k` & `Updated 30k`) for large-scale continual urban 3D Gaussian Splatting.

<div align="center">
  <a href="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS">
    <img src="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/resolve/main/assets/CrabCity_Promo_poster.jpg" width="100%" alt="CrabCity Promotional Video">
  </a>
  <p>
    <sub>🎬 <b><a href="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS">Watch Auto-Playing Benchmark Overview on Hugging Face Dataset Homepage</a></b> (or <a href="https://huggingface.co/datasets/yangyan0210/CrabCity-ContinualGS/resolve/main/assets/CrabCity_Promo_1080p_web.mp4">open direct 1080p HD MP4 stream</a>).</sub>
  </p>
</div>

---

## Paper release

**8-D Bi-Dir NSP-Net + Chrono-Solar** achieves **46.22% mean full-scene Mesh F1** across the six CrabCity scenes. On Gymnasium, the released update has **26,541,693 Gaussians** and **57.18% full-scene Mesh F1**. The [benchmark manifest](configs/crabcity_benchmark_manifest.json) records the exact counts, view quotas, tolerances and results.

1. **Depth-guided seeding** uses bilaterally modulated depth and a Beer–Lambert occupancy deficit to initialize 300,000 Gaussians. The dataset includes the training priors and seeds for this step.
2. **Bi-Dir NSP-Net** maps eight per-Gaussian features to a plasticity gate using a shared 8 → 32 → 32 → 1 MLP with 1,393 parameters. Inputs encode historical opacity, UPDATE exposure share and support, 3D scale, footprint change, UPDATE gradient intensity and coherence, and the cross-session gradient ratio. The gate adjusts geometric Adam steps and densification scores. The stability weight is 0.95 and entropy temperature is 0.20.
3. **Chrono-Solar** fixes geometry and consolidates the shared color and a two-scale appearance pyramid using five passes over training images. Held-out images are used for scoring only.

The geometry update uses 30,000 primary camera exposures in batches of four. Gymnasium uses 23,119 BASE and 6,881 UPDATE exposures, followed by 9,390 appearance exposures. Each updated model includes `continual_30k/plasticity_net.pt` with the learned gate, configuration and diagnostics after 450 online steps. Its first linear layer has shape `[32, 8]`. Rendering uses the final Gaussian tensors and appearance pyramid.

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

## Checkpoints and results

PSNR is in dB. Overall RGB scores average held-out views. Each scene contributes equally to the mean full-scene F1. Sizes include the Chrono-Solar pyramid for updated models.

| Scene | Checkpoint Stage | #GS (M) | B PSNR↑ | U PSNR↑ | `U_Shared / U_Pure`↑ | Overall PSNR / SSIM / LPIPS | Full Mesh F1↑ `[T=I]` | Update-ROI F1↑ | LiDAR `U` MAE↓ (m) | Size (GiB) | Checkpoint Link |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gymnasium** | `Initial (100k)` | 25.86 | 27.00 | 19.35 | 20.59 / 17.91 | 25.24 / 0.823 / 0.259 | 53.78% | 52.51% | 3.209 | 10.00 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/Gymnasium/initial_100k) |
| **Gymnasium** | **8-D + Chrono-Solar** | **26.54** | **28.24** | **26.49** | 27.34 / 25.89 | **27.84 / 0.885 / 0.207** | **57.18%** | 60.93% | 2.326 | 14.12 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/Gymnasium/continual_30k) |
| **OfficeBuilding** | `Initial (100k)` | 21.17 | 29.26 | 22.10 | 23.85 / 19.37 | 28.14 / 0.861 / 0.214 | 49.73% | 53.23% | 1.817 | 4.65 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/OfficeBuilding/initial_100k) |
| **OfficeBuilding** | **8-D + Chrono-Solar** | **23.52** | **30.14** | **29.64** | 30.56 / 28.78 | **30.06 / 0.902 / 0.170** | **50.79%** | 55.54% | 1.377 | 9.54 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/OfficeBuilding/continual_30k) |
| **Residential** | `Initial (100k)` | 33.76 | 27.24 | 15.60 | 19.79 / 15.37 | 23.19 / 0.729 / 0.298 | 40.48% | 45.87% | 4.701 | 10.33 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/Residentialbuilding/initial_100k) |
| **Residentialbuilding** | **8-D + Chrono-Solar** | **38.82** | **28.01** | **25.27** | 27.29 / 25.60 | **27.06 / 0.868 / 0.203** | **44.52%** | 53.28% | 1.805 | 14.18 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/Residentialbuilding/continual_30k) |
| **Campus** | `Initial (100k)` | 16.23 | 29.12 | 20.64 | 21.67 / 19.39 | 26.87 / 0.831 / 0.251 | 50.16% | 51.42% | 1.608 | 3.57 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/campus/initial_100k) |
| **campus** | **8-D + Chrono-Solar** | **22.66** | **30.17** | **28.88** | 29.35 / 28.37 | **29.83 / 0.902 / 0.186** | **52.36%** | 58.27% | 1.244 | 9.28 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/campus/continual_30k) |
| **Wetland Park** | `Initial (100k)` | 17.68 | 26.71 | 19.58 | 20.17 / 18.30 | 24.95 / 0.775 / 0.358 | 40.11% | 31.38% | 3.274 | 3.89 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/park/initial_100k) |
| **park** | **8-D + Chrono-Solar** | **24.00** | **27.75** | **26.64** | 26.75 / 25.54 | **27.48 / 0.840 / 0.306** | **40.00%** | 30.81% | 1.771 | 11.19 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/park/continual_30k) |
| **Forest** | `Initial (100k)` | 34.91 | 20.02 | 12.24 | 16.50 / 10.27 | 18.00 / 0.506 / 0.480 | 26.85% | 28.14% | 14.307 | 7.67 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/forest/initial_100k) |
| **forest** | **8-D + Chrono-Solar** | **36.17** | **20.78** | **19.62** | 20.73 / 19.31 | **20.48 / 0.571 / 0.440** | **32.46%** | 35.07% | 2.260 | 12.39 | [Download](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints/tree/main/forest/continual_30k) |

**Full-scene F1** uses the native metric frame (T = I), mesh vertices and V + F area-weighted samples. **Update-ROI F1** follows the separate CityGaussianV2 mesh protocol with V + F evenly spaced surface samples and three-stage similarity ICP inside the crop. Both use seed 20260819, voxel size τ/2 and a strict distance threshold of τ. The manifest gives unrounded per-scene tolerances in metres. The two columns use different registration and sampling procedures.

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

After approval, download a scene and unpack its images. The integrity check compares SHA-256 digests, so a stale checkpoint with the same filename will fail.

```bash
hf auth login
export CRABCITY_ROOT=./data/CrabCity
export CHECKPOINT_ROOT=./checkpoints
hf download yangyan0210/CrabCity-ContinualGS --repo-type dataset --include 'Gymnasium/*' --local-dir "$CRABCITY_ROOT"
hf download yangyan0210/CrabCity-ContinualGS-Checkpoints --include 'Gymnasium/*' --local-dir "$CHECKPOINT_ROOT"
tar -xf "$CRABCITY_ROOT/Gymnasium/dataset/Gymnasium_images_4.tar" -C "$CRABCITY_ROOT/Gymnasium/dataset"
python scripts/package_and_verify_release.py --mode verify --scenes Gymnasium
```

### Evaluate the released update

```bash
RUN="$CHECKPOINT_ROOT/Gymnasium/continual_30k"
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

### Train the update

```bash
python scripts/train_continual_update.py --scene Gymnasium \
  --initial-checkpoint "$CHECKPOINT_ROOT/Gymnasium/initial_100k/iteration_99997" \
  --output-dir ./outputs/Gymnasium/continual_30k --gpu 0
```

Use a new output directory. Add `--dry-run` to print the exact schedule without loading tensors. The default run writes `saved_tensors_pre_mutation/iteration_29997`, `chrono_solar_pyramid.pt` and `chrono_mm_stats.json`. Set `RUN=./outputs/Gymnasium/continual_30k` to evaluate that output. For all six scenes, download both repositories without the include filter, unpack each scene's archive, then run `bash scripts/run_all_6scenes.sh`.

## Acknowledgements and license

The continual learning modules are released under the [MIT License](LICENSE). The bundled [CityGS-MVS backend](third_party/clm_gs/SOURCE_PROVENANCE.json) builds on [CLM-GS](https://github.com/nyu-systems/CLM-GS) and retains its [research license](third_party/clm_gs/LICENSE.txt). Mesh evaluation uses the [Tanks and Temples protocol via CityGaussianV2](continual_gs/mesh_eval/THIRD_PARTY_NOTICES.md). We also use [gsplat](https://github.com/nerfstudio-project/gsplat), [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and [Improved-GS](https://github.com/XiaoBin2001/Improved-GS).

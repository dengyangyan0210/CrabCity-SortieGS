# Archived 8-D MLP checkpoints

The [Hugging Face checkpoint archive](https://huggingface.co/yangyan0210/CrabCity-ContinualGS-Checkpoints) contains six shared BASE models and six updates trained with Bi-Dir NSP-Net. Access requires manual approval. See the [archive manifest](../configs/archived_mlp_manifest.json) and [file checksums](../configs/checkpoint_sha256.json).

The learned gate has 1,393 parameters and an 8 → 32 → 32 → 1 architecture. Each archived updated model includes `continual_30k/plasticity_net.pt` with the gate parameters and diagnostics after 450 optimization steps. The mean full-scene mesh F1 for these updates is **46.22%**. Gymnasium has 26,541,693 Gaussians and 57.18% full-scene mesh F1.

Use `--gate mlp` to train this control. To evaluate a downloaded update, set `RUN="$CHECKPOINT_ROOT/Gymnasium/continual_30k"` and use the evaluation command in the [main guide](../README.md#evaluate-a-trained-update). Choose a separate evaluation directory for each run. Keep both the final Gaussian tensors and the appearance pyramid from the same model.

## Downloadable models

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

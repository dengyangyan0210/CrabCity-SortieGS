#!/usr/bin/env bash
set -euo pipefail

CRABCITY_ROOT="${CRABCITY_ROOT:-./data/CrabCity}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-./checkpoints}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs}"
GPU="${GPU:-0}"

if [[ "${GATE:-analytic}" != analytic ]]; then
    echo "Only closed-form plasticity is supported. Unset GATE to run SortieGS." >&2
    exit 2
fi

SCENES=(Gymnasium OfficeBuilding Residentialbuilding campus park forest)

for SCENE in "${SCENES[@]}"; do
    echo "============================================================"
    echo "[ContinualGS] Running 30k closed-form update on ${SCENE} (GPU ${GPU})"
    echo "============================================================"
    python scripts/train_continual_update.py \
        --scene "${SCENE}" \
        --dataset-root "${CRABCITY_ROOT}" \
        --initial-checkpoint "${CHECKPOINT_ROOT}/${SCENE}/initial_100k/iteration_99997" \
        --output-dir "${OUTPUT_ROOT}/${SCENE}_continual_30k" \
        --total-budget 30000 \
        --gpu "${GPU}"

    python scripts/evaluate_suite.py \
        --scene "${SCENE}" \
        --dataset-root "${CRABCITY_ROOT}" \
        --checkpoint "${OUTPUT_ROOT}/${SCENE}_continual_30k/saved_tensors_pre_mutation/iteration_29997" \
        --chrono-pyramid "${OUTPUT_ROOT}/${SCENE}_continual_30k/chrono_solar_pyramid.pt" \
        --roi-crop "configs/update_roi_crops/${SCENE}_update_roi_crop.json" \
        --output-dir "${OUTPUT_ROOT}/${SCENE}_continual_30k" \
        --gpu "${GPU}"
done

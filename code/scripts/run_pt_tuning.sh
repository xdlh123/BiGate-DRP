#!/bin/bash
BASE_DIR="/path/to/project/pre_train"
cd "$BASE_DIR" || { echo "FAIL: cannot cd to $BASE_DIR"; exit 1; }

LR_VALUES=(5e-6 1e-5 2e-5 5e-5 1e-4)
LOG_FILE="$BASE_DIR/logs/pt_tuning.log"
mkdir -p "$BASE_DIR/logs"

echo "========================================" | tee -a "$LOG_FILE"
echo "PT Hyperparameter Tuning Started: $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

for lr in "${LR_VALUES[@]}"; do
    RUN_NAME="pt_tuning_lr${lr}"
    echo "--- [$(date)] Running pt_lr=${lr} (run_name=${RUN_NAME}) ---" | tee -a "$LOG_FILE"

    python scripts/train.py \
        --run_name "$RUN_NAME" \
        --split-mode drug \
        --cold-start True \
        --baseline pt \
        --seed 42 \
        --pt-lr "$lr" 2>&1 | tee -a "$LOG_FILE"

    EXIT_CODE=${PIPESTATUS[0]}
    echo "[$(date)] pt_lr=${lr} finished with exit code ${EXIT_CODE}" | tee -a "$LOG_FILE"
done

echo "========================================" | tee -a "$LOG_FILE"
echo "PT Tuning Complete: $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

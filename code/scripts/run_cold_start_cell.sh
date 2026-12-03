#!/bin/bash
# cold_start_cell multi-seed experiment
# 6 configs x 5 seeds = 30 runs
BASE_DIR="/path/to/project/pre_train"
cd "$BASE_DIR" || exit 1
mkdir -p "$BASE_DIR/logs"

LOG_FILE="$BASE_DIR/logs/cold_start_cell.log"
> "$LOG_FILE"

SEEDS=(42 43 44 45 46)

echo "========================================" | tee -a "$LOG_FILE"
echo "Cold-Start Cell Multi-Seed Started: $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

run_experiment() {
    local BASELINE=$1
    local CS_CELL=$2
    local SEED=$3
    local DESC=$4
    local RUN_NAME="cs_cell_${DESC}_s${SEED}"

    echo "--- [$(date)] $RUN_NAME ---" | tee -a "$LOG_FILE"

    CMD="python scripts/train.py         --run_name $RUN_NAME         --split-mode cell         --cold-start True         --seed $SEED"

    if [ "$BASELINE" != "none" ]; then
        CMD="$CMD --baseline $BASELINE"
    fi
    if [ "$CS_CELL" = "True" ]; then
        CMD="$CMD --cold-start-cell True"
    fi

    eval "$CMD" 2>&1 | tee -a "$LOG_FILE"
    local EXIT_CODE=${PIPESTATUS[0]}
    echo "[$(date)] $RUN_NAME finished with exit code $EXIT_CODE" | tee -a "$LOG_FILE"
}

# 1. Graph with cold_start_cell=True
for s in "${SEEDS[@]}"; do run_experiment "none" "True" "$s" "graph_csT"; done

# 2. Graph with cold_start_cell=False
for s in "${SEEDS[@]}"; do run_experiment "none" "False" "$s" "graph_csF"; done

# 3-5. Baselines
for s in "${SEEDS[@]}"; do run_experiment "mlp" "False" "$s" "mlp"; done
for s in "${SEEDS[@]}"; do run_experiment "pt" "False" "$s" "pt"; done
for s in "${SEEDS[@]}"; do run_experiment "concat" "False" "$s" "concat"; done

echo "========================================" | tee -a "$LOG_FILE"
echo "Cold-Start Cell Complete: $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

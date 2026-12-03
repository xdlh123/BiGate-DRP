#!/bin/bash
# Cold-start cell continuation script
# Skips runs that already have results.json
BASE_DIR="/path/to/project/pre_train"
cd "$BASE_DIR" || exit 1
LOG_FILE="$BASE_DIR/logs/cold_start_cell_continue.log"

echo "========================================" | tee -a "$LOG_FILE"
echo "Cold-Start Cell Continued: $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

run_experiment() {
    local BASELINE=$1
    local CS_CELL=$2
    local SEED=$3
    local DESC=$4
    local RUN_NAME="cs_cell_${DESC}_s${SEED}"
    local RESULT_FILE="runs/${RUN_NAME}/results.json"

    if [ -f "$RESULT_FILE" ]; then
        echo "[SKIP] $RUN_NAME already has results.json" | tee -a "$LOG_FILE"
        return
    fi

    echo "--- [$(date)] $RUN_NAME ---" | tee -a "$LOG_FILE"
    CMD="python scripts/train.py --run_name $RUN_NAME --split-mode cell --cold-start True --seed $SEED"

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

SEEDS=(42 43 44 45 46)

# 1. Graph csF (s42,s43 done, s44-s46 remaining)
for s in "${SEEDS[@]}"; do run_experiment "none" "False" "$s" "graph_csF"; done

# 2. MLP
for s in "${SEEDS[@]}"; do run_experiment "mlp" "False" "$s" "mlp"; done

# 3. PT
for s in "${SEEDS[@]}"; do run_experiment "pt" "False" "$s" "pt"; done

# 4. Concat
for s in "${SEEDS[@]}"; do run_experiment "concat" "False" "$s" "concat"; done

echo "========================================" | tee -a "$LOG_FILE"
echo "Cold-Start Cell Continue Complete: $(date)" | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"

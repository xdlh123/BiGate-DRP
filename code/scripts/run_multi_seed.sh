#!/bin/bash
#===============================================================================
# run_multi_seed.sh
# Cold-start drug multi-seed experiment runner
# Runs all 5 methods × 5 seeds for cold_start_drug=True, split_mode=drug
# 实验设计:
#   - 种子: 42, 43, 44, 45, 46 (5 seeds)
#   - 方法: none (完整模型), mlp, pt, graph, concat
#   - 共 5×5=25 个实验, 顺序执行
#   - 每个实验预计 0.5h~3h, 总计约 30h
#===============================================================================

cd /path/to/project/pre_train
mkdir -p logs/multi_seed

SEEDS=(42 43 44 45 46)
BASELINES=(none mlp pt graph concat)
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

echo "================================================"
echo "Multi-seed cold_start_drug experiment"
echo "Started at: $(date)"
echo "Seeds: ${SEEDS[*]}"
echo "Baselines: ${BASELINES[*]}"
echo "Total runs: $(( ${#SEEDS[@]} * ${#BASELINES[@]} ))"
echo "================================================"

TOTAL=$(( ${#SEEDS[@]} * ${#BASELINES[@]} ))
RUN=0
FAILED=0

for SEED in "${SEEDS[@]}"; do
  for BL in "${BASELINES[@]}"; do
    RUN=$((RUN + 1))
    LOG="logs/multi_seed/seed${SEED}_bl_${BL}_${TIMESTAMP}.log"
    echo ""
    echo "========================================================================"
    echo "[$RUN/$TOTAL] seed=${SEED}, baseline=${BL}"
    echo "  Log: ${LOG}"
    echo "  Start: $(date)"
    echo "========================================================================"

    RUN_NAME="multiseed_s${SEED}_${BL}"

    # Run with timeout (6h per run)
    timeout 21600 python3 -u scripts/train.py \
      --run_name "${RUN_NAME}" \
      --seed ${SEED} \
      --split-mode drug \
      --cold-start True \
      --baseline ${BL} \
      > "${LOG}" 2>&1

    EXIT_CODE=$?
    if [ $EXIT_CODE -eq 0 ]; then
      echo "  [OK] Finished at $(date)"
    elif [ $EXIT_CODE -eq 124 ]; then
      echo "  [TIMEOUT] Exceeded 6h limit at $(date)"
      FAILED=$((FAILED + 1))
    else
      echo "  [FAIL] Exit code ${EXIT_CODE} at $(date)"
      FAILED=$((FAILED + 1))
    fi
  done
done

echo ""
echo "================================================"
echo "All runs completed!"
echo "Finished at: $(date)"
echo "Total: ${RUN}, Failed: ${FAILED}"
echo "================================================"

# Extract final metrics from all logs
echo ""
echo "====== Final Metrics Summary ======"
echo "Seed | Baseline | Best Val PCC | Test MSE | Test R2 | Test PCC"
echo "-----|----------|-------------|----------|---------|---------"
for SEED in "${SEEDS[@]}"; do
  for BL in "${BASELINES[@]}"; do
    LOGFILE=$(ls logs/multi_seed/seed${SEED}_bl_${BL}_*.log 2>/dev/null | head -1)
    if [ -n "$LOGFILE" ]; then
      # Extract test metrics
      TEST_LINE=$(grep -o "'test_mse': [0-9.]*\|'test_r2': [0-9.-]*\|'test_pcc': [0-9.-]*\|'best_val_pcc': [0-9.-]*" "$LOGFILE" | tail -4 | tr '\n' ' ')
      echo "s${SEED} | ${BL} | ${TEST_LINE:-N/A}"
    else
      echo "s${SEED} | ${BL} | NO LOG"
    fi
  done
done


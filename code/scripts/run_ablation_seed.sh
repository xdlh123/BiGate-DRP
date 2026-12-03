#!/bin/bash
# ============================================================
# Ablation experiments — random_pair split, seed=42 fixed
# Sequential launcher: Baseline → Dual-Stream → Uncertainty → Dual+Unc
# ============================================================
cd /path/to/project/pre_train
LOG_DIR="logs/ablation_seed_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG_DIR"

EXPERIMENTS=(
  "Baseline:--split-mode random_pair"
  "Dual-Stream:--split-mode random_pair --use-dual-stream True"
  "Uncertainty:--split-mode random_pair --use-uncertainty True"
  "Dual+Unc:--split-mode random_pair --use-dual-stream True --use-uncertainty True"
)

echo "Starting ablation experiments at $(date)"
echo "============================================"

for exp in "${EXPERIMENTS[@]}"; do
    IFS=":" read -r name args <<< "$exp"
    echo ""
    echo "============================================"
    echo "[$(date +%H:%M:%S)] Launching: $name"
    echo "  Args: $args"
    echo "============================================"
    
    LOGFILE="$LOG_DIR/${name}.log"
    cmd="python3 -u scripts/train.py $args --run_name ablation_seed_${name} 2>&1"
    echo "  Running: $cmd"
    eval "$cmd" | tee "$LOGFILE"
    
    echo ""
    echo "[$(date +%H:%M:%S)] $name completed (exit code: $?)"
done

echo ""
echo "============================================"
echo "All experiments completed at $(date)"
echo "Logs: $LOG_DIR"
echo "============================================"

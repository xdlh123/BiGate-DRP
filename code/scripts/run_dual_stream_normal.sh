#!/bin/bash
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"
LOG_DIR="logs/dual_stream_normal"
mkdir -p "$LOG_DIR"

echo "========================================================"
echo "正常模式实验 (cold_start_drug=False)"  
echo "========================================================"

run_exp() {
    local dual_stream=$1
    local uncertainty=$2
    local label=$3
    local tag=""
    [ "$dual_stream" = "True" ] && tag="${tag}_ds"
    [ "$uncertainty" = "True" ] && tag="${tag}_unc"
    [ -z "$tag" ] && tag="_baseline"
    local log_file="$LOG_DIR/exp${tag}.log"
    echo "━━━ 实验: $label (ds=$dual_stream, unc=$uncertainty) ━━━"
    echo "  → 日志: $log_file"
    python -u scripts/train.py \
        --use-dual-stream "$dual_stream" \
        --use-uncertainty "$uncertainty" \
        --cold-start False \
        2>&1 | tee "$log_file"
    local rc=$?
    echo "  [完成] exit code: $rc"
    return $rc
}

run_exp "False" "False" "Baseline 对照 (正常模式)"
echo "----------------------------------------"
run_exp "True" "False" "仅双流解耦融合 (正常模式)"
echo "----------------------------------------"
run_exp "False" "True" "仅不确定性输出头 (正常模式)"
echo "----------------------------------------"
run_exp "True" "True" "双流+不确定性 (正常模式)"
echo "----------------------------------------"

echo ""
echo "=== 结果汇总 ==="
for log in "$LOG_DIR"/*.log; do
    if [ -f "$log" ]; then
        exp_name=$(basename "$log" .log)
        r2=$(grep -oP 'test_r2:\s*[\d.]+' "$log" 2>/dev/null | tail -1 | grep -oP '[\d.]+')
        pcc=$(grep -oP 'test_pcc:\s*[\d.]+' "$log" 2>/dev/null | tail -1 | grep -oP '[\d.]+')
        echo "  $exp_name:  R²=$r2,  PCC=$pcc"
    fi
done
echo "全部完成! $(date)"

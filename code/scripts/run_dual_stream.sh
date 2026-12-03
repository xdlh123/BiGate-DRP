#!/bin/bash
# ============================================================
# 双流解耦融合 + 不确定性输出头 实验
#
# 用法:
#   bash scripts/run_dual_stream.sh                    # 运行所有实验
#   bash scripts/run_dual_stream.sh --dry-run          # 仅打印命令, 不执行
#
# 实验设计:
#   1. baseline (use_dual_stream=False, use_uncertainty=False) — 对照
#   2. dual_stream_only  (use_dual_stream=True)                — 仅双流
#   3. uncertainty_only  (use_uncertainty=True)                — 仅不确定性
#   4. dual+uncertain    (两者全开)                            — 完整方案
# ============================================================

set -e

DRY_RUN=false
for arg in "$@"; do
    [ "$arg" = "--dry-run" ] && DRY_RUN=true
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

LOG_DIR="logs/dual_stream"
mkdir -p "$LOG_DIR"

echo "========================================================"
echo "双流解耦融合 + 不确定性输出头 实验"
echo "项目目录: $PROJECT_DIR"
echo "日志目录: $LOG_DIR"
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================================"
echo ""

run_exp() {
    local dual_stream=$1
    local uncertainty=$2
    local label=$3

    local tag=""
    [ "$dual_stream" = "True" ] && tag="${tag}_ds"
    [ "$uncertainty" = "True" ] && tag="${tag}_unc"
    [ -z "$tag" ] && tag="_baseline"

    local log_file="$LOG_DIR/exp${tag}.log"

    echo ""
    echo "━━━ 实验: $label (ds=$dual_stream, unc=$uncertainty) ━━━"
    echo "  → 日志: $log_file"
    echo ""

    if [ "$DRY_RUN" = true ]; then
        echo "  [DRY-RUN] python -u scripts/train.py \\"
        echo "      --use-dual-stream $dual_stream \\"
        echo "      --use-uncertainty $uncertainty \\"
        echo "      2>&1 | tee $log_file"
        return
    fi

    python -u scripts/train.py \
        --use-dual-stream "$dual_stream" \
        --use-uncertainty "$uncertainty" \
        2>&1 | tee "$log_file"

    local exit_code=$?
    if [ $exit_code -ne 0 ]; then
        echo "  [ERROR] 实验失败 (exit code: $exit_code)"
    else
        echo "  [完成] 实验成功"
    fi
    echo ""
    return $exit_code
}

# ============================================================
# 实验序列
# ============================================================

echo "实验序列:"
echo "  1. Baseline 对照          (ds=False, unc=False)"
echo "  2. 仅双流解耦融合           (ds=True,  unc=False)"
echo "  3. 仅不确定性输出头         (ds=False, unc=True)"
echo "  4. 双流 + 不确定性 (完整)   (ds=True,  unc=True)"
echo ""

# 1. Baseline
run_exp "False" "False" "Baseline 对照"
echo "----------------------------------------"

# 2. Dual-stream only
run_exp "True" "False" "仅双流解耦融合"
echo "----------------------------------------"

# 3. Uncertainty only
run_exp "False" "True" "仅不确定性输出头"
echo "----------------------------------------"

# 4. Full
run_exp "True" "True" "双流 + 不确定性 (完整方案)"
echo "----------------------------------------"

echo ""
echo "========================================================"
echo "所有实验完成! $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================================"
echo ""
echo "运行目录:"
ls -1d runs/run_*_drug_cs*/ 2>/dev/null || echo "  (无匹配目录)"
echo ""
echo "日志目录: $LOG_DIR"
ls -1 "$LOG_DIR"/
echo ""

# 汇总 R² 结果
echo "=== 结果汇总 (R²) ==="
for log in "$LOG_DIR"/*.log; do
    if [ -f "$log" ]; then
        exp_name=$(basename "$log" .log)
        r2=$(grep -oP 'test_r2:\s*[\d.]+' "$log" 2>/dev/null | tail -1 | grep -oP '[\d.]+')
        pcc=$(grep -oP 'test_pcc:\s*[\d.]+' "$log" 2>/dev/null | tail -1 | grep -oP '[\d.]+')
        echo "  $exp_name:  R²=$r2,  PCC=$pcc"
    fi
done

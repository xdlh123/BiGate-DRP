#!/bin/bash
# ============================================================
# 冷启动实验批量运行脚本
# 用途: 依次运行 cold_start=True 和 cold_start=False 实验
# 用法:
#   bash scripts/run_experiments.sh                    # 运行所有实验
#   bash scripts/run_experiments.sh --dry-run          # 仅打印命令, 不执行
#   bash scripts/run_experiments.sh --no-analyze       # 训练后不运行分析
#   bash scripts/run_experiments.sh --skip-cs-false    # 只跑 cold_start=True
#   bash scripts/run_experiments.sh --skip-cs-true     # 只跑 cold_start=False
# ============================================================

set -e  # 出错立即退出

DRY_RUN=false
NO_ANALYZE=false
SKIP_CS_TRUE=false
SKIP_CS_FALSE=false

for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=true ;;
        --no-analyze) NO_ANALYZE=true ;;
        --skip-cs-true) SKIP_CS_TRUE=true ;;
        --skip-cs-false) SKIP_CS_FALSE=true ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_DIR"

echo "========================================================"
echo "冷启动实验 — 批量运行"
echo "项目目录: $PROJECT_DIR"
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================================"
echo ""

run_experiment() {
    local cold_start_val=$1
    local label=$2
    local exp_name="cold_start_${cold_start_val}"

    echo ""
    echo "━━━ 实验: $label (cold_start_drug=$cold_start_val) ━━━"
    echo ""

    if [ "$DRY_RUN" = true ]; then
        echo "  [DRY-RUN] python scripts/train.py --cold-start $cold_start_val"
        echo "  [DRY-RUN] python scripts/analyze_cold_start.py ... (将在训练后运行)"
        return
    fi

    # 运行训练
    echo "  [训练] cold_start_drug=$cold_start_val"
    python scripts/train.py --cold-start "$cold_start_val"
    TRAIN_EXIT=$?

    if [ $TRAIN_EXIT -ne 0 ]; then
        echo "  [ERROR] 训练失败 (exit code: $TRAIN_EXIT), 跳过分析"
        return $TRAIN_EXIT
    fi

    # 找到最新的 run 目录 (按时间戳降序)
    LATEST_RUN=$(ls -1d runs/run_*_drug_cs* 2>/dev/null | sort -t '_' -k2 -r | head -1)

    if [ -z "$LATEST_RUN" ]; then
        echo "  [WARN] 未找到 run 目录, 尝试查找最近创建的 runs/run_* 目录"
        LATEST_RUN=$(ls -1dt runs/run_* 2>/dev/null | head -1)
    fi

    if [ -z "$LATEST_RUN" ]; then
        echo "  [ERROR] 未找到任何 run 目录!"
        return 1
    fi

    echo "  [运行目录] $LATEST_RUN"

    # 分析
    if [ "$NO_ANALYZE" = false ]; then
        echo "  [分析] 运行分析..."
        python scripts/analyze_cold_start.py --run_dir "$LATEST_RUN"
    else
        echo "  [跳过] 分析已禁用 (--no-analyze)"
    fi

    echo ""
    echo "━━━ 实验完成: $label ━━━"
    echo ""
}

# ============================================================
# 实验序列
# ============================================================

if [ "$SKIP_CS_TRUE" = false ]; then
    run_experiment True "冷启动模式 (cold_start=True)"
    echo "----------------------------------------"
else
    echo "[跳过] cold_start=True 实验"
fi

if [ "$SKIP_CS_FALSE" = false ]; then
    run_experiment False "非冷启动模式 (cold_start=False)"
else
    echo "[跳过] cold_start=False 实验"
fi

echo ""
echo "========================================================"
echo "所有实验完成! $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================================"
echo ""
echo "运行目录:"
ls -1d runs/run_*_drug_cs* 2>/dev/null || echo "  (无匹配目录)"
echo ""

# 汇总结果 (如果存在)
echo "=== 结果汇总 ==="
for f in runs/run_*_drug_cs*/cold_start_analysis.json; do
    if [ -f "$f" ]; then
        run_name=$(echo "$f" | cut -d/ -f2)
        echo ""
        echo "--- $run_name ---"
        python -c "
import json
with open('$f') as fp:
    d = json.load(fp)
o = d['overall']
pd = d['per_drug']
mse_vals = [v['mse'] for v in pd.values()]
r2_vals = [v['r2'] for v in pd.values()]
print(f'  整体: MSE={o[\"mse\"]:.4f}, PCC={o[\"pcc\"]:.4f}, R²={o[\"r2\"]:.4f}')
print(f'  逐药: MSE={d[\"mean_drug_mse\"]:.4f}±{d[\"std_drug_mse\"]:.4f}')
print(f'  最差5 MSE: {sorted(mse_vals, reverse=True)[:5]}')
print(f'  最好5 R²:  {sorted(r2_vals, reverse=True)[:5]}')
print(f'  测试药物: {d[\"n_test_drugs\"]}, 测试样本: {d[\"n_test_pairs\"]}')
"
    fi
done

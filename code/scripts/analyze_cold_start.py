"""
冷启动分析脚本 — 逐药物评估测试集性能

用法:
  python scripts/analyze_cold_start.py --run_dir runs/run_20260708_drug_csT

输出:
  - 每个测试药物的 MSE / RMSE / MAE / PCC / R²
  - 汇总统计 (均值 ± 标准差)
  - 冷启动 vs. 非冷启动药物的指标分布
  - 保存结果至 runs/<run_name>/cold_start_analysis.json
"""
import sys, os, json, argparse, csv
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import (
    PROJECT_DIR, DATA_RAW_DIR, CHECKPOINTS_DIR, RUNS_DIR,
    MODEL_CONFIG, TRAIN_CONFIG, DEVICE,
)
from data.loader import load_csv_matrix, load_npy_matrix
from models.model import DualBranchModel
from utils.metrics import compute_metrics


def load_reverse_drug_mapping():
    """加载 drug_idx → drug_id 的反向映射。"""
    fp_ids_path = DATA_RAW_DIR / "drug_fp_ids.npy"
    if not fp_ids_path.exists():
        return None
    fp_ids = load_npy_matrix(fp_ids_path).astype(int)
    return {i: int(did) for i, did in enumerate(fp_ids)}


def load_cell_id_mapping():
    """加载 cell_idx → cell_id 的映射。"""
    # 从 driver_transcriptomics.csv 的第一列获取 cell_id 列表
    csv_path = DATA_RAW_DIR / "driver_transcriptomics.csv"
    if not csv_path.exists():
        return None
    cell_ids = []
    with open(str(csv_path), 'r') as f:
        reader = csv.reader(f)
        next(reader)  # 跳过表头
        for row in reader:
            if row:
                cell_ids.append(row[0].strip())
    return {i: cid for i, cid in enumerate(cell_ids)}


@torch.no_grad()
def evaluate_by_drug(model, data_module, drug_idx_to_id, device):
    """
    逐药物评估测试集。

    Returns:
        drug_results: {drug_id: {"preds": [...], "targets": [...], "count": N}}
        all_preds: [N_test] 所有预测
        all_targets: [N_test] 所有标签
        pair_info: [(drug_id, cell_id, pred, target), ...]
    """
    model.eval()

    # 全量数据
    full_omics = {k: v.to(device) for k, v in data_module.get_omics_tensor("driver").items()}
    full_fps = {k: v.to(device) for k, v in data_module.get_fp_tensor().items()}
    full_smiles = data_module.smiles_list
    full_gene = data_module.gene_embeds.to(device)
    full_A = data_module.A_big.to(device)
    adj_cg = data_module.adj_cg.to(device) if data_module.adj_cg is not None else None
    adj_dg = data_module.adj_dg.to(device) if data_module.adj_dg is not None else None

    # 重建测试集 DataLoader
    from scripts.train import DrugPairDataset, collate_pairs
    test_dataset = DrugPairDataset(data_module.pairs, data_module.test_idx)
    test_loader = DataLoader(
        test_dataset, batch_size=TRAIN_CONFIG["batch_size"],
        shuffle=False, collate_fn=collate_pairs, num_workers=0,
    )

    drug_results = {}
    pair_info = []
    all_preds, all_targets = [], []

    for drug_idx, cell_idx, ic50_target in test_loader:
        drug_idx = drug_idx.to(device)
        cell_idx = cell_idx.to(device)
        ic50_target = ic50_target.to(device)

        batch = {
            "omics": full_omics,
            "fingerprints": full_fps,
            "gene_embeds": full_gene,
            "smiles": full_smiles,
            "A_big": full_A,
            "adj_cg": adj_cg,
            "adj_dg": adj_dg,
            "cell_idx": cell_idx,
            "drug_idx": drug_idx,
            "ic50": ic50_target,
        }

        output = model(batch)
        preds = output["ic50_pred"].cpu().numpy()
        targets = ic50_target.cpu().numpy()
        drug_idxs_np = drug_idx.cpu().numpy()

        all_preds.append(preds)
        all_targets.append(targets)

        for i in range(len(preds)):
            d_idx = int(drug_idxs_np[i])
            d_id = drug_idx_to_id.get(d_idx, d_idx)

            if d_id not in drug_results:
                drug_results[d_id] = {"preds": [], "targets": [], "count": 0}
            drug_results[d_id]["preds"].append(float(preds[i]))
            drug_results[d_id]["targets"].append(float(targets[i]))
            drug_results[d_id]["count"] += 1
            pair_info.append((d_id, int(cell_idx[i].cpu().numpy()), float(preds[i]), float(targets[i])))

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    return drug_results, all_preds, all_targets, pair_info


def compute_drug_metrics(drug_results):
    """对每个药物计算指标。"""
    per_drug = {}
    for d_id, data in drug_results.items():
        preds = np.array(data["preds"])
        targets = np.array(data["targets"])
        metrics = compute_metrics(targets, preds)
        per_drug[d_id] = {
            "count": data["count"],
            "mse": round(metrics.get("mse", 0), 6),
            "rmse": round(metrics.get("rmse", 0), 6),
            "mae": round(metrics.get("mae", 0), 6),
            "pcc": round(metrics.get("pcc", 0), 6),
            "r2": round(metrics.get("r2", 0), 6),
        }
    return per_drug


def print_results(per_drug, overall_metrics, split_info, drug_idx_to_id, n_total):
    """打印逐药物分析结果。"""
    print("\n" + "=" * 70)
    print("冷启动分析 — 逐药物测试指标")
    print("=" * 70)

    # 整体指标
    print(f"\n[整体测试集]")
    print(f"  MSE={overall_metrics.get('mse', 0):.4f}, RMSE={overall_metrics.get('rmse', 0):.4f}")
    print(f"  MAE={overall_metrics.get('mae', 0):.4f}, PCC={overall_metrics.get('pcc', 0):.4f}")
    print(f"  R²={overall_metrics.get('r2', 0):.4f}, 样本数={n_total}")

    # 数据划分信息
    if split_info:
        print(f"\n[数据划分]")
        print(f"  训练药物: {split_info.get('train', '?')} 个")
        print(f"  验证药物: {split_info.get('val', '?')} 个")
        print(f"  测试药物: {split_info.get('test', '?')} 个")

    # 逐药物表格
    print(f"\n{'=' * 70}")
    print(f"{'Drug ID':>8} | {'样本数':>6} | {'MSE':>8} | {'RMSE':>8} | {'MAE':>8} | {'PCC':>8} | {'R²':>8}")
    print(f"{'-' * 8}-+-{'-' * 6}-+-{'-' * 8}-+-{'-' * 8}-+-{'-' * 8}-+-{'-' * 8}-+-{'-' * 8}")

    mse_list, pcc_list, r2_list = [], [], []
    for d_id in sorted(per_drug.keys(), key=lambda x: per_drug[x]["mse"], reverse=True):
        m = per_drug[d_id]
        print(f"{d_id:>8} | {m['count']:>6} | {m['mse']:>8.4f} | {m['rmse']:>8.4f} | "
              f"{m['mae']:>8.4f} | {m['pcc']:>8.4f} | {m['r2']:>8.4f}")
        mse_list.append(m['mse'])
        pcc_list.append(m['pcc'])
        r2_list.append(m['r2'])

    # 分布统计
    print(f"\n{'=' * 70}")
    print("分布统计 (所有测试药物):")
    print(f"  MSE:  均值={np.mean(mse_list):.4f} ± {np.std(mse_list):.4f}")
    print(f"  PCC:  均值={np.mean(pcc_list):.4f} ± {np.std(pcc_list):.4f}")
    print(f"  R²:   均值={np.mean(r2_list):.4f} ± {np.std(r2_list):.4f}")

    # 最好/最差的5个
    sorted_by_mse = sorted(per_drug.items(), key=lambda x: x[1]['mse'])
    print(f"\n[效果最好的 5 个药物]")
    for d_id, m in sorted_by_mse[:5]:
        print(f"  Drug {d_id}: MSE={m['mse']:.4f}, PCC={m['pcc']:.4f}, 样本数={m['count']}")

    print(f"\n[效果最差的 5 个药物]")
    for d_id, m in sorted_by_mse[-5:]:
        print(f"  Drug {d_id}: MSE={m['mse']:.4f}, PCC={m['pcc']:.4f}, 样本数={m['count']}")


def main():
    parser = argparse.ArgumentParser(description="冷启动逐药物分析")
    parser.add_argument("--run_dir", type=str, required=True,
                        help="运行目录路径 (runs/run_xxx)")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="checkpoint 路径 (默认 run_dir 下的 best.pth)")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        print(f"[ERROR] 运行目录不存在: {run_dir}")
        return

    # 确定 checkpoint 路径
    if args.ckpt:
        ckpt_path = Path(args.ckpt)
    else:
        # 从 run_name 推测 checkpoint 目录
        run_name = run_dir.name
        ckpt_path = CHECKPOINTS_DIR / run_name / "best.pth"

    if not ckpt_path.exists():
        print(f"[ERROR] Checkpoint 不存在: {ckpt_path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print(f"加载 checkpoint: {ckpt_path}")

    # 加载 checkpoint
    checkpoint = torch.load(ckpt_path, map_location=device)

    # 从 checkpoint 恢复配置或使用当前配置
    if "config" in checkpoint:
        config = checkpoint["config"]
        print(f"使用 checkpoint 中的配置 (split_mode: {config.get('split_mode', 'N/A')})")
    else:
        config = MODEL_CONFIG
        print(f"使用当前 config.py 配置")

    # 初始化数据模块
    from scripts.train import DualBranchDataModule
    data_module = DualBranchDataModule(config, TRAIN_CONFIG)

    # 加载模型
    model = DualBranchModel(
        config=config,
        omics_dims=data_module.omics_dims,
        fp_dims=data_module.fp_dims,
        n_genes=data_module.N_g,
        n_cells=data_module.N_c,
        n_drugs=data_module.N_d,
    ).to(device)

    # 加载预计算嵌入
    if hasattr(model.pt_branch, 'cell_encoder') and hasattr(model.pt_branch.cell_encoder, 'load_precomputed'):
        model.pt_branch.cell_encoder.load_precomputed(data_module.data_dir)
    if hasattr(model.pt_branch, 'drug_encoder') and hasattr(model.pt_branch.drug_encoder, 'load_precomputed'):
        model.pt_branch.drug_encoder.load_precomputed(data_module.data_dir)

    # 恢复权重
    sd = checkpoint["model_state_dict"]
    keys_to_pop = [k for k in sd if "_pe_cached" in k]
    for k in keys_to_pop:
        sd.pop(k)
    model.load_state_dict(sd, strict=False)
    print(f"模型权重加载成功")

    # 反向映射
    drug_idx_to_id = load_reverse_drug_mapping()
    print(f"药物映射: {len(drug_idx_to_id) if drug_idx_to_id else 0} 个")

    # 逐药物评估
    print("\n开始逐药物评估...")
    drug_results, all_preds, all_targets, pair_info = evaluate_by_drug(
        model, data_module, drug_idx_to_id or {}, device
    )

    # 计算指标
    overall_metrics = compute_metrics(all_targets, all_preds)
    per_drug = compute_drug_metrics(drug_results)

    # 获取划分信息
    split_info = getattr(data_module, "group_splits", None)
    if split_info is not None:
        split_counts = {
            "train": len(split_info["train"]),
            "val": len(split_info["val"]),
            "test": len(split_info["test"]),
        }
    else:
        split_counts = None

    # 打印结果
    print_results(per_drug, overall_metrics, split_counts, drug_idx_to_id, len(all_targets))

    # 保存结果
    overall_metrics["count"] = len(all_targets)
    results = {
        "overall": {k: float(v) if isinstance(v, (np.floating, np.integer)) else v
                     for k, v in overall_metrics.items()},
        "per_drug": per_drug,
        "split_info": split_counts,
        "n_test_pairs": len(all_targets),
        "n_test_drugs": len(per_drug),
        "mean_drug_mse": float(np.mean([v["mse"] for v in per_drug.values()])),
        "std_drug_mse": float(np.std([v["mse"] for v in per_drug.values()])),
    }

    out_path = run_dir / "cold_start_analysis.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n分析结果已保存至 {out_path}")


if __name__ == "__main__":
    main()

"""
工具函数集
"""
import torch
import numpy as np
from scipy.stats import pearsonr


def compute_metrics(y_true, y_pred):
    """计算回归指标。"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    pcc, p_val = pearsonr(y_true, y_pred) if len(y_true) > 1 else (0.0, 1.0)
    r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)

    # Spearman rank correlation
    from scipy.stats import spearmanr
    sccoef, _ = spearmanr(y_true, y_pred) if len(y_true) > 1 else (0.0, 1.0)

    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'pcc': pcc,
        'p_val': p_val,
        'r2': r2,
        'sccoef': sccoef,
    }


def count_parameters(model):
    """统计模型参数量。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total': total, 'trainable': trainable}


def print_model_summary(model):
    """打印模型摘要。"""
    params = count_parameters(model)
    print(f"\n模型参数量:")
    print(f"  总参数量: {params['total']:,}")
    print(f"  可训练:   {params['trainable']:,}")

    # 子模块参数量
    print(f"\n子模块拆分:")
    for name, module in model.named_children():
        p = sum(p.numel() for p in module.parameters())
        print(f"  {name}: {p:,} 参数 ({p/max(params['trainable'],1)*100:.1f}%)")


def save_predictions(predictions, targets, output_path, drug_ids, cell_ids):
    """保存预测结果到 CSV。"""
    import csv
    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['drug_id', 'cell_id', 'true_ic50', 'pred_ic50'])
        for i in range(len(predictions)):
            writer.writerow([drug_ids[i], cell_ids[i], targets[i], predictions[i]])

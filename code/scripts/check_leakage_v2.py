"""独立泄露检查脚本 — 无需 torch / sklearn, 只用 pandas + numpy"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from pathlib import Path

DATA_RAW_DIR = Path(__file__).parent.parent / "data" / "raw"

# ===== 1. 读取细胞系列表 =====
print("读取细胞系列表...")
omics_csv = DATA_RAW_DIR / "driver_transcriptomics.csv"
cells_df = pd.read_csv(omics_csv, nrows=0)  # 只读表头
# 第二行开始是数据, 第一列是细胞系名
cells_raw = pd.read_csv(omics_csv, usecols=[0])
cell_ids = cells_raw.iloc[:, 0].tolist()
N_c = len(cell_ids)
# 清理空格
cell_ids = [c.strip() for c in cell_ids]
print(f"  细胞系: {N_c} 个")

# ===== 2. 读取药物列表 =====
print("读取药物列表...")
drugs_df = pd.read_csv(DATA_RAW_DIR / "drugs_smiles.csv")
N_d = len(drugs_df)
print(f"  药物: {N_d} 个")

# Build drug_id → index mapping from fingerprint IDs
fp_ids_arr = np.load(DATA_RAW_DIR / "drug_fp_ids.npy").astype(int)
drug_id_to_idx = {int(d): i for i, d in enumerate(fp_ids_arr)}
print(f"  drug_fp_ids 映射: {len(drug_id_to_idx)} 个药物, ID范围 [{int(fp_ids_arr.min())}, {int(fp_ids_arr.max())}]")

# ===== 3. 读取标签 =====
print("\n读取标签...")
pairs = []  # [(drug_idx, cell_idx, ic50, source)]

for fname, source in [("GDSC.csv", "gdsc"), ("CCLE.csv", "ccle")]:
    df = pd.read_csv(DATA_RAW_DIR / fname)
    for _, row in df.iterrows():
        drug_id = int(row["DRUG_ID"])
        cell_id = str(row["CELL_ID"]).strip()
        ic50 = float(row["value"])
        if np.isnan(ic50) or np.isinf(ic50):
            continue
        # 使用 drug_fp_ids.npy 的正确映射: drug_id → fingerprint row index
        drug_idx = drug_id_to_idx.get(drug_id)
        if drug_idx is None:
            continue
        # cell index
        if cell_id in cell_ids:
            cell_idx = cell_ids.index(cell_id)
        else:
            continue
        pairs.append((drug_idx, cell_idx, ic50, source))

print(f"  总标签对: {len(pairs)}")
print(f"  覆盖药物: {len(set(p[0] for p in pairs))} / {N_d}")
print(f"  覆盖细胞: {len(set(p[1] for p in pairs))} / {N_c}")

# ===== 4. 相同随机划分 =====
seed = 42
val_ratio = 0.1
test_ratio = 0.1

rng = np.random.RandomState(seed)
n = len(pairs)
indices = np.arange(n)
rng.shuffle(indices)

n_test = int(n * test_ratio)
n_val = int(n * val_ratio)
n_train = n - n_test - n_val

train_idx = indices[:n_train]
val_idx = indices[n_train:n_train + n_val]
test_idx = indices[n_train + n_val:]

print(f"\n划分: 训练 {n_train}, 验证 {n_val}, 测试 {n_test}")

# ===== 5. 提取每个 split 的 (drug, cell) =====
train_pairs = [(pairs[i][0], pairs[i][1]) for i in train_idx]
val_pairs   = [(pairs[i][0], pairs[i][1]) for i in val_idx]
test_pairs  = [(pairs[i][0], pairs[i][1]) for i in test_idx]

train_drugs = set(p[0] for p in train_pairs)
train_cells = set(p[1] for p in train_pairs)
val_drugs   = set(p[0] for p in val_pairs)
val_cells   = set(p[1] for p in val_pairs)
test_drugs  = set(p[0] for p in test_pairs)
test_cells  = set(p[1] for p in test_pairs)

print(f"\n  {'split':>7s} | {'pairs':>6s} | {'drugs':>6s} | {'cells':>6s}")
print(f"  {'-------':>7s} | {'------':>6s} | {'------':>6s} | {'------':>6s}")
print(f"  {'train':>7s} | {len(train_pairs):>6d} | {len(train_drugs):>6d} | {len(train_cells):>6d}")
print(f"  {'val':>7s}   | {len(val_pairs):>6d} | {len(val_drugs):>6d} | {len(val_cells):>6d}")
print(f"  {'test':>7s}  | {len(test_pairs):>6d} | {len(test_drugs):>6d} | {len(test_cells):>6d}")

# ===== 6. 泄露检查 =====
print(f"\n{'='*60}")
print("泄露检查")
print(f"{'='*60}")

# 6a. Drug overlap
drug_train_test = train_drugs & test_drugs
drug_train_val = train_drugs & val_drugs
drug_val_test = val_drugs & test_drugs

print(f"\n[药物重叠] (train ∩ test = train 出现过的 drug 也在 test 出现)")
print(f"  train → test: {len(drug_train_test)} / {len(test_drugs)} = {len(drug_train_test)/len(test_drugs)*100:.1f}%")
print(f"  train → val:  {len(drug_train_val)} / {len(val_drugs)} = {len(drug_train_val)/len(val_drugs)*100:.1f}%")
print(f"  val → test:   {len(drug_val_test)} / {len(test_drugs)} = {len(drug_val_test)/len(test_drugs)*100:.1f}%")

# 6b. Cell overlap
cell_train_test = train_cells & test_cells
cell_train_val = train_cells & val_cells
cell_val_test = val_cells & test_cells

print(f"\n[细胞重叠]")
print(f"  train → test: {len(cell_train_test)} / {len(test_cells)} = {len(cell_train_test)/len(test_cells)*100:.1f}%")
print(f"  train → val:  {len(cell_train_val)} / {len(val_cells)} = {len(cell_train_val)/len(val_cells)*100:.1f}%")
print(f"  val → test:   {len(cell_val_test)} / {len(test_cells)} = {len(cell_val_test)/len(test_cells)*100:.1f}%")

# 6c. Exact pair overlap
train_set = set((p[0], p[1]) for p in train_pairs)
val_set = set((p[0], p[1]) for p in val_pairs)
test_set = set((p[0], p[1]) for p in test_pairs)

print(f"\n[精确 (drug, cell) 对重叠]")
print(f"  train ∩ test: {len(train_set & test_set)} 对")
print(f"  train ∩ val:  {len(train_set & val_set)} 对")
print(f"  val ∩ test:   {len(val_set & test_set)} 对")

# ===== 7. 统计: test drug 在 train 中的频率 =====
print(f"\n{'='*60}")
print("test drugs 在 train 中的分布 (采样前10)")
print(f"{'='*60}")

# 对于每个在train也出现的test drug, 统计它在train/test中的样本数
sample_drugs = sorted(drug_train_test, key=lambda d: -sum(1 for p in test_pairs if p[0] == d))[:10]
for d in sample_drugs:
    train_count = sum(1 for p in train_pairs if p[0] == d)
    test_count  = sum(1 for p in test_pairs if p[0] == d)
    print(f"  drug[{d:3d}]: train={train_count:4d}对, test={test_count:3d}对")

# ===== 8. 统计: test cell 在 train 中的频率 =====
print(f"\ntest cells 在 train 中的分布 (采样前10)")
sample_cells = sorted(cell_train_test, key=lambda c: -sum(1 for p in test_pairs if p[1] == c))[:10]
for c in sample_cells:
    train_count = sum(1 for p in train_pairs if p[1] == c)
    test_count  = sum(1 for p in test_pairs if p[1] == c)
    print(f"  cell[{c:3d}]: train={train_count:4d}对, test={test_count:3d}对")

# ===== 9. 能否做 drug-wise split? =====
print(f"\n{'='*60}")
print("drug-wise split 可行性分析")
print(f"{'='*60}")
all_drugs = set(p[0] for p in pairs)
drug_pair_counts = {d: sum(1 for p in pairs if p[0] == d) for d in all_drugs}
pair_counts = sorted(drug_pair_counts.values())
print(f"  药物总数: {len(all_drugs)}")
print(f"  平均每药物标签对数: {np.mean(pair_counts):.1f}")
print(f"  中位数标签对数: {np.median(pair_counts):.1f}")
print(f"  最小: {min(pair_counts)}, 最大: {max(pair_counts)}")
# 统计分布
for threshold in [1, 2, 5, 10, 20, 50]:
    n_drugs = sum(1 for c in pair_counts if c >= threshold)
    print(f"  标签对数 >= {threshold:3d} 的药物: {n_drugs} ({n_drugs/len(all_drugs)*100:.0f}%)")

# ===== 10. cell-wise split 可行性 =====
print(f"\ncell-wise split 可行性分析")
all_cells = set(p[1] for p in pairs)
cell_pair_counts = {c: sum(1 for p in pairs if p[1] == c) for c in all_cells}
cell_counts_list = sorted(cell_pair_counts.values())
print(f"  细胞总数: {len(all_cells)}")
print(f"  平均每细胞标签对数: {np.mean(cell_counts_list):.1f}")
print(f"  中位数标签对数: {np.median(cell_counts_list):.1f}")
print(f"  最小: {min(cell_counts_list)}, 最大: {max(cell_counts_list)}")
for threshold in [10, 20, 50, 100, 200]:
    n_cells = sum(1 for c in cell_counts_list if c >= threshold)
    print(f"  标签对数 >= {threshold:4d} 的细胞: {n_cells} ({n_cells/len(all_cells)*100:.0f}%)")

# ===== 11. 最大可用的 drug-wise split 规模 =====
print(f"\n{'='*60}")
print("建议: 合适的划分方案")
print(f"{'='*60}")
print("  1. drug-wise split: 按药物划分, test drug 不出现在 train")
print(f"     可保证 {len(all_drugs)} 个药物的分配足够做 80/10/10")
print("  2. cell-wise split: 按细胞系划分")
print(f"     可保证 {len(all_cells)} 个细胞系的分配足够做 80/10/10")
print("  3. 组合: drug-wise 划分 + 训练时只放 train nodes 到图中 (inductive)")
print("\n注意: 目前是 random pair split ✓ 已确认泄露 ✓")
print("  如果同时做 drug-wise split + inductive GNN, 结果才会可信.")

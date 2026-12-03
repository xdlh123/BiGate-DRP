"""诊断: 数据划分泄露检查"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from scripts.train import DualBranchDataModule
from config import MODEL_CONFIG, TRAIN_CONFIG

data = DualBranchDataModule(MODEL_CONFIG, TRAIN_CONFIG)

# 看每个 split 的 (drug, cell) 分布
train_pairs = [data.pairs[i] for i in data.train_idx]
val_pairs   = [data.pairs[i] for i in data.val_idx]
test_pairs  = [data.pairs[i] for i in data.test_idx]

train_drugs = set(p[0] for p in train_pairs)
train_cells = set(p[1] for p in train_pairs)
val_drugs   = set(p[0] for p in val_pairs)
val_cells   = set(p[1] for p in val_pairs)
test_drugs  = set(p[0] for p in test_pairs)
test_cells  = set(p[1] for p in test_pairs)

print(f"总 pairs: {len(data.pairs)}")
print(f"总药物: {data.N_d}")
print(f"总细胞: {data.N_c}")
print()
print(f"  split  |  pairs | drugs | cells")
print(f"  -------|--------|-------|------")
print(f"  train  | {len(train_pairs):6d} | {len(train_drugs):5d} | {len(train_cells):5d}")
print(f"  val    | {len(val_pairs):6d} | {len(val_drugs):5d} | {len(val_cells):5d}")
print(f"  test   | {len(test_pairs):6d} | {len(test_drugs):5d} | {len(test_cells):5d}")

# 泄露检查: drug/cell 在多个 split 重叠
drug_train_test = train_drugs & test_drugs
cell_train_test = train_cells & test_cells
print(f"\n=== 重叠泄露 ===")
print(f"train/test 都出现的药物: {len(drug_train_test)}/{len(test_drugs)} ({(len(drug_train_test)/len(test_drugs)*100):.0f}%)")
print(f"train/test 都出现的细胞: {len(cell_train_test)}/{len(test_cells)} ({(len(cell_train_test)/len(test_cells)*100):.0f}%)")

# 看看同一个 (drug,cell) pair 有没有同时出现在 train 和 test
train_set = set((p[0], p[1]) for p in train_pairs)
test_set  = set((p[0], p[1]) for p in test_pairs)
overlap_pairs = train_set & test_set
print(f"\ntrain/test 完全相同的 (drug,cell) 对: {len(overlap_pairs)} 个")

# 演示: test 中的某个 drug, 去 train 里找有哪些 cell 配过
print("\n=== test drugs 在 train 中出现的频率 ===")
sample_drugs = list(test_drugs & train_drugs)[:5]
for d in sample_drugs:
    train_count = sum(1 for p in train_pairs if p[0] == d)
    test_count  = sum(1 for p in test_pairs if p[0] == d)
    print(f"  drug[{d}]: train中有{train_count}对, test中有{test_count}对")

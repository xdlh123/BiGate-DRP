# -*- coding: utf-8 -*-
"""在已完成的 run 上重算测试集指标。

SWA 的权重平均只在训练结束时于内存里做，没有落盘，所以本脚本载入 best.pth
（= 验证集最优那一轮的原始权重）直接评估，得到"不掺 SWA"的指标，
用来和 results.json 里的（含 SWA）指标对比。

用法:
  python3 scripts/eval_no_swa.py --run p5_s42_pat100 --seed 42
  python3 scripts/eval_no_swa.py --run p5_s42_pat100 --seed 42 --ckpt best_ema.pth
"""
import sys
import os
import json
import argparse

PRE = "/path/to/project/pre_train"
sys.path.insert(0, os.path.join(PRE, "scripts"))
sys.path.insert(0, PRE)

import torch
import train as T
from config import MODEL_CONFIG, TRAIN_CONFIG

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--ckpt", default="best.pth")
ap.add_argument("--tag", default="")
a = ap.parse_args()

TRAIN_CONFIG["split_mode"] = "shared_random"
TRAIN_CONFIG["seed"] = a.seed
TRAIN_CONFIG["use_swa"] = False

ck_path = os.path.join(PRE, "checkpoints", a.run, a.ckpt)
if not os.path.exists(ck_path):
    raise SystemExit("checkpoint 不存在: %s" % ck_path)

print("[1/3] 构建数据（split_mode=shared_random, seed=%d）..." % a.seed)
dm = T.DualBranchDataModule(MODEL_CONFIG, TRAIN_CONFIG)
print("      测试集大小: %d （应为 28527）" % len(dm.test_idx))

te = T.DrugPairDataset(dm.pairs, dm.test_idx)
loader = T.DataLoader(te, batch_size=TRAIN_CONFIG["batch_size"], shuffle=False,
                      collate_fn=T.collate_pairs, num_workers=0, pin_memory=True)

print("[2/3] 构建模型并载入 %s ..." % a.ckpt)
model = T.DualBranchModel(
    config=MODEL_CONFIG,
    omics_dims=dm.omics_dims,
    fp_dims=dm.fp_dims,
    n_genes=dm.N_g,
    n_cells=dm.N_c,
    n_drugs=dm.N_d,
).to(T.device)
ce = getattr(model.pt_branch, "cell_encoder", None)
if ce is not None and hasattr(ce, "load_precomputed"):
    ce.load_precomputed(dm.data_dir)

ck = torch.load(ck_path, map_location=T.device)
sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
# 位置编码缓存不参与加载，forward 时自动重建（与 train.py 一致）
for k in [k for k in sd if "_pe_cached" in k]:
    sd.pop(k)
_r = model.load_state_dict(sd, strict=False)
_bad_miss = [k for k in _r.missing_keys if "_pe_cached" not in k]
_bad_unexp = [k for k in _r.unexpected_keys if "_pe_cached" not in k]
if _bad_miss or _bad_unexp:
    raise SystemExit("权重不匹配 -> missing=%s unexpected=%s" % (_bad_miss, _bad_unexp))
print("      权重载入成功（除 _pe_cached 缓存外全部匹配）")
model.eval()

print("[3/3] 测试集评估（无 SWA）...")
m = T.evaluate(model, loader, dm)

def _j(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


out = {k: _j(v) for k, v in m.items()}
print(json.dumps(out, ensure_ascii=False, indent=2))

tag = a.tag or (a.run + "__" + a.ckpt.replace(".pth", "") + "_noSWA")
res_dir = os.path.join(PRE, "runs", a.run)
os.makedirs(res_dir, exist_ok=True)
dst = os.path.join(res_dir, "eval_%s.json" % tag)
json.dump({"run": a.run, "ckpt": a.ckpt, "swa": False, "seed": a.seed,
           "test_size": len(dm.test_idx), "test_metrics": out},
          open(dst, "w"), ensure_ascii=False, indent=2)
print("[saved] %s" % dst)

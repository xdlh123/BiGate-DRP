"""
NaN 诊断脚本: 逐层检测 NaN 来源
用法: python scripts/diag_nan.py
"""
import sys, os, warnings, csv, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import (
    PROJECT_DIR, DATA_RAW_DIR, CHECKPOINTS_DIR, RUNS_DIR,
    DATA_FILES, FINGERPRINT_FILES, FINGERPRINT_DIMS,
    MODEL_CONFIG, TRAIN_CONFIG, DEVICE,
)
from data.loader import load_csv_matrix, load_npy_matrix, load_label_csv
from models.model import DualBranchModel
from models.sim_graph import merge_block_diagonal, build_cell_sim_graph, build_drug_sim_graph, build_gene_sim_graph

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
print(f"Data dir: {DATA_RAW_DIR}")

# ================================================================
# 1. 检查输入数据中是否有 NaN
# ================================================================
print("\n" + "=" * 60)
print("1. 检查输入数据 NaN/Inf")
print("=" * 60)

has_nan = False

# --- omics ---
for prefix in ["driver", "cpv"]:
    for modal in ["transcriptomics", "proteomics", "methylation", "crisprcas9"]:
        path = DATA_RAW_DIR / f"{prefix}_{modal}.csv"
        if path.exists():
            data, cells, genes = load_csv_matrix(path)
            n_nan = int(np.isnan(data).sum())
            n_inf = int(np.isinf(data).sum())
            info = f"  {prefix}_{modal}: shape={data.shape}"
            if n_nan > 0 or n_inf > 0:
                print(f"  ❌ {info}, NaN={n_nan}, Inf={n_inf}, "
                      f"range=[{np.nanmin(data):.4f}, {np.nanmax(data):.4f}]")
                has_nan = True
            else:
                print(f"  ✅ {info}, range=[{data.min():.4f}, {data.max():.4f}]")

# --- fingerprints ---
for name, path in FINGERPRINT_FILES.items():
    p = Path(path)
    if p.exists():
        fp = np.load(str(p), allow_pickle=True).astype(np.float32)
        n_nan = int(np.isnan(fp).sum()); n_inf = int(np.isinf(fp).sum())
        info = f"  fp_{name}: shape={fp.shape}"
        if n_nan > 0 or n_inf > 0:
            print(f"  ❌ {info}, NaN={n_nan}, Inf={n_inf}")
            has_nan = True
        else:
            print(f"  ✅ {info}, range=[{fp.min():.6f}, {fp.max():.6f}]")

# --- A_big ---
A_path = DATA_RAW_DIR / "A_big.npy"
if A_path.exists():
    A = np.load(str(A_path), allow_pickle=True).astype(np.float32)
    n_nan = int(np.isnan(A).sum()); n_inf = int(np.isinf(A).sum())
    info = f"  A_big: shape={A.shape}"
    if n_nan > 0 or n_inf > 0:
        print(f"  ❌ {info}, NaN={n_nan}, Inf={n_inf}")
        has_nan = True
    else:
        print(f"  ✅ {info}, range=[{A.min():.8f}, {A.max():.8f}], "
              f"nnz={int((A>1e-6).sum())}")

# --- labels ---
for fname in ["GDSC.csv", "CCLE.csv"]:
    p = DATA_RAW_DIR / fname
    if p.exists():
        vals = []
        with open(str(p)) as f:
            rdr = csv.DictReader(f)
            for row in rdr:
                try:
                    v = float(row['value'])
                    if np.isnan(v) or np.isinf(v):
                        v = 0.0
                    vals.append(v)
                except:
                    vals.append(0.0)
        vals = np.array(vals, dtype=np.float32)
        n_nan = int(np.isnan(vals).sum()); n_inf = int(np.isinf(vals).sum())
        info = f"  {fname}: {len(vals)} labels"
        if n_nan > 0 or n_inf > 0:
            print(f"  ❌ {info}, NaN={n_nan}, Inf={n_inf}")
            has_nan = True
        else:
            print(f"  ✅ {info}, range=[{vals.min():.4f}, {vals.max():.4f}]")

if not has_nan:
    print("\n  ✅ 所有输入数据不含 NaN!")
else:
    print(f"\n  ❌ 发现 NaN! 需清洗后才能训练")

# ================================================================
# 2. 构造一个 Mini DataModule 准备数据
# ================================================================
print("\n" + "=" * 60)
print("2. 加载数据...")
print("=" * 60)

omics_data = {}
cell_ids = None
omics_dims = {}
for perspective in ["driver", "susceptibility"]:
    prefix = "driver" if perspective == "driver" else "cpv"
    omics_persp = {}
    for modal in ["transcriptomics", "proteomics", "methylation", "crisprcas9"]:
        path = DATA_RAW_DIR / f"{prefix}_{modal}.csv"
        if path.exists():
            data, cells, genes = load_csv_matrix(path)
            omics_persp[modal] = data
            if cell_ids is None:
                cell_ids = cells
            print(f"  {prefix}_{modal}: {data.shape}")
    omics_data[perspective] = omics_persp

N_c = len(cell_ids) if cell_ids else 0
first_key = list(omics_data.keys())[0]
omics_dims = {k: v.shape[1] for k, v in omics_data[first_key].items()}

fingerprints = {}
fp_dims = {}
for name, path in FINGERPRINT_FILES.items():
    path = Path(path)
    if path.exists():
        fp = np.load(str(path), allow_pickle=True).astype(np.float32)
        fp = np.nan_to_num(fp, nan=0.0, posinf=0.0, neginf=0.0)
        fp = np.clip(fp, -1e4, 1e4)
        fingerprints[name] = fp
        fp_dims[name] = fp.shape[1]
N_d = fingerprints[list(fingerprints.keys())[0]].shape[0]

for gn in ["driver_genes.npy", "matched_genes.npy"]:
    p = DATA_RAW_DIR / gn
    if p.exists():
        gene_ids = np.load(str(p), allow_pickle=True)
        N_g = len(gene_ids)
        break
else:
    N_g = 5000

print(f"  N_c={N_c}, N_d={N_d}, N_g={N_g}")

rng = np.random.RandomState(42)
gene_embeds = rng.randn(N_g, 256).astype(np.float32)
gene_embeds = gene_embeds / (np.linalg.norm(gene_embeds, axis=1, keepdims=True) + 1e-8)
gene_embeds = torch.from_numpy(gene_embeds).float()

A_big_path = DATA_RAW_DIR / "A_big.npy"
if A_big_path.exists():
    A_big = torch.from_numpy(np.load(str(A_big_path), allow_pickle=True).astype(np.float32)).float()
else:
    print("  重新构建 A_big...")
    omics_feats = {k: v for k, v in omics_data.get("driver", {}).items()}
    adj_cell = build_cell_sim_graph(omics_feats, method=MODEL_CONFIG["graph"]["cell_sim_method"], k=MODEL_CONFIG["graph"]["k_cell"])
    adj_drug = build_drug_sim_graph(fingerprints, method=MODEL_CONFIG["graph"]["drug_sim_method"], k=MODEL_CONFIG["graph"]["k_drug"])
    adj_gene = build_gene_sim_graph(gene_embeds, method=MODEL_CONFIG["graph"]["gene_sim_method"], k=MODEL_CONFIG["graph"]["k_gene"])
    A_big_np = merge_block_diagonal(adj_cell, adj_drug, adj_gene, normalize="sym")
    A_big = torch.from_numpy(A_big_np).float()

# adj_cg / adj_dg
adj_cg = adj_dg = None
for p, key in [(DATA_FILES["adj"]["driver"]["cg"], "cg"), (DATA_FILES["adj"]["driver"]["dg"], "dg")]:
    p = Path(p)
    if p.exists():
        mat = np.load(str(p), allow_pickle=True).astype(np.float32)
        n_nan = int(np.isnan(mat).sum())
        if n_nan > 0:
            print(f"  ❌ adj_{key} contains {n_nan} NaN! Fixing...")
            mat = np.nan_to_num(mat, nan=0.0)
        if key == "cg":
            adj_cg = torch.from_numpy(mat).float()
        else:
            adj_dg = torch.from_numpy(mat).float()

# 标签对
pairs = []
# Load drug_id → fingerprint index mapping
fp_ids_arr = np.load(DATA_RAW_DIR / "drug_fp_ids.npy").astype(int)
drug_id_to_idx = {int(d): i for i, d in enumerate(fp_ids_arr)}

for fname in ["GDSC.csv", "CCLE.csv"]:
    p = DATA_RAW_DIR / fname
    if p.exists():
        label_data = load_label_csv(p)
        for (drug_id, cell_id), val in label_data["labels"].items():
            try:
                c_idx = cell_ids.index(cell_id) if cell_id in cell_ids else -1
                d_idx = drug_id_to_idx.get(int(drug_id))
            except:
                continue
            if d_idx is not None and c_idx >= 0 and d_idx < N_d:
                pairs.append((d_idx, c_idx, float(val)))
print(f"  Pairs: {len(pairs)} (sample: {pairs[:3]})")

# SMILES
smiles_list = []
smiles_path = DATA_RAW_DIR / "drugs_smiles.csv"
if smiles_path.exists():
    with open(str(smiles_path), 'r') as f:
        import csv as _csv
        rdr = _csv.reader(f)
        next(rdr)
        smiles_list = [row[1].strip() for row in rdr if len(row) > 1]
else:
    smiles_list = [None] * N_d

# ================================================================
# 3. Trace forward pass
# ================================================================
print("\n" + "=" * 60)
print("3. Forward pass NaN trace")
print("=" * 60)

def see(t, name):
    if isinstance(t, torch.Tensor):
        if t.numel() == 0:
            print(f"  ⚠️  {name}: EMPTY tensor, shape={list(t.shape)}")
            return True
        nan_cnt = int(torch.isnan(t).sum())
        inf_cnt = int(torch.isinf(t).sum())
        if nan_cnt > 0 or inf_cnt > 0:
            print(f"  ❌ {name}: NaN={nan_cnt}, Inf={inf_cnt}, "
                  f"shape={list(t.shape)}, min={t.min():.4f}, max={t.max():.4f}")
            return True
    return False

model = DualBranchModel(
    config=MODEL_CONFIG,
    omics_dims=omics_dims,
    fp_dims=fp_dims,
    n_genes=N_g,
    n_cells=N_c,
    n_drugs=N_d,
).to(device)
model.set_stage(1)
model.train()

full_omics = {k: torch.from_numpy(v).float().to(device) for k, v in omics_data.get("driver", {}).items()}
full_fps = {k: torch.from_numpy(v).float().to(device) for k, v in fingerprints.items()}
full_gene = gene_embeds.to(device)
full_A = A_big.to(device)
adj_cg_d = adj_cg.to(device) if adj_cg is not None else None
adj_dg_d = adj_dg.to(device) if adj_dg is not None else None

# Prepare batch
bs = min(64, len(pairs))
cell_idx = torch.tensor([p[1] for p in pairs[:bs]], dtype=torch.long, device=device)
drug_idx = torch.tensor([p[0] for p in pairs[:bs]], dtype=torch.long, device=device)
ic50_tgt = torch.tensor([p[2] for p in pairs[:bs]], dtype=torch.float32, device=device)

print(f"\nBatch size: {bs}")
found_nan = False

with torch.no_grad():
    print("\n  --- Input check ---")
    for k,v in full_omics.items(): found_nan |= see(v, f"omics/{k}")
    for k,v in full_fps.items(): found_nan |= see(v, f"fp/{k}")
    found_nan |= see(full_gene, "gene_embeds")
    found_nan |= see(full_A, "A_big")
    if adj_cg_d is not None: found_nan |= see(adj_cg_d, "adj_cg")
    if adj_dg_d is not None: found_nan |= see(adj_dg_d, "adj_dg")
    found_nan |= see(ic50_tgt, "ic50_target")

    print("\n  --- 1. GraphInitEncoder ---")
    x_init = model.graph_init(full_omics, full_fps, full_gene)
    found_nan |= see(x_init, "x_init")

    N_c2, N_d2, N_g2 = model.N_c, model.N_d, model.N_g
    print(f"\n  --- 2. GSL (optional) ---")
    if model.gsl is not None:
        try:
            (Ac, Ad, Ag), aux_gsl = model.gsl(
                full_A[:N_c2, :N_c2],
                full_A[N_c2:N_c2+N_d2, N_c2:N_c2+N_d2],
                full_A[N_c2+N_d2:, N_c2+N_d2:],
                hard=False
            )
            found_nan |= see(Ac, "GSL/A_cell")
            found_nan |= see(Ad, "GSL/A_drug")
            found_nan |= see(Ag, "GSL/A_gene")
            A_opt = torch.zeros(model.N_total, model.N_total, device=device)
            A_opt[:N_c2,:N_c2] = Ac
            A_opt[N_c2:N_c2+N_d2, N_c2:N_c2+N_d2] = Ad
            A_opt[N_c2+N_d2:, N_c2+N_d2:] = Ag
            A_input = A_opt
            found_nan |= see(A_input, "GSL/A_input_merged")
            print(f"    alphas: cell={aux_gsl.get('alpha_cell',0):.4f}, "
                  f"drug={aux_gsl.get('alpha_drug',0):.4f}, "
                  f"gene={aux_gsl.get('alpha_gene',0):.4f}")
        except Exception as e:
            print(f"  ❌ GSL crashed: {e}")
            A_input = full_A
    else:
        A_input = full_A

    print("\n  --- 3. Laplacian PE ---")
    from models.gps_encoder import laplacian_positional_encoding
    try:
        pe = laplacian_positional_encoding(A_input, MODEL_CONFIG["gps"]["pe_dim"])
        found_nan |= see(pe, "laplacian_pe")
        pe_norm = pe.norm(dim=1).mean().item()
        print(f"    PE norm (mean): {pe_norm:.6f}")
    except Exception as e:
        print(f"  ❌ Laplacian PE crashed: {e}")
        import traceback; traceback.print_exc()

    print("\n  --- 4. GPSEncoder ---")
    try:
        node_types = torch.cat([
            torch.zeros(model.N_c, dtype=torch.long, device=device),
            torch.ones(model.N_d, dtype=torch.long, device=device),
            torch.full((model.N_g,), 2, dtype=torch.long, device=device),
        ])
        H_graph = model.gps(x_init, node_types, A_input)
        found_nan |= see(H_graph, "H_graph")
        h_c_graph_b = H_graph[:N_c2][cell_idx]
        h_d_graph_b = H_graph[N_c2:N_c2+N_d2][drug_idx]
        found_nan |= see(h_c_graph_b, "graph/cell_batch")
        found_nan |= see(h_d_graph_b, "graph/drug_batch")
        print(f"    H_graph grad_fn: {H_graph.grad_fn}")
    except Exception as e:
        print(f"  ❌ GPS crashed: {e}")
        import traceback; traceback.print_exc()
        h_c_graph_b = torch.zeros(bs, model.hidden_dim, device=device)
        h_d_graph_b = torch.zeros(bs, model.hidden_dim, device=device)

    print("\n  --- 5. Pretrained Branch ---")
    try:
        pt_out = model.pt_branch(full_omics, full_fps, smiles_list, full_gene, adj_cg_d, adj_dg_d)
        for k,v in pt_out.items():
            if isinstance(v, torch.Tensor): found_nan |= see(v, f"pt/{k}")
        h_cell_pt_b = pt_out["cell"][cell_idx]
        h_drug_pt_b = pt_out["drug"][drug_idx]
        found_nan |= see(h_cell_pt_b, "pt/cell_batch")
        found_nan |= see(h_drug_pt_b, "pt/drug_batch")
    except Exception as e:
        print(f"  ❌ PT branch crashed: {e}")
        import traceback; traceback.print_exc()
        h_cell_pt_b = torch.zeros(bs, model.hidden_dim, device=device)
        h_drug_pt_b = torch.zeros(bs, model.hidden_dim, device=device)

    print("\n  --- 6. CrossAttn Fusion ---")
    try:
        h_cf, h_df, aux_fus = model.fusion(h_c_graph_b, h_d_graph_b, h_cell_pt_b, h_drug_pt_b)
        found_nan |= see(h_cf, "fused/cell")
        found_nan |= see(h_df, "fused/drug")
    except Exception as e:
        print(f"  ❌ Fusion crashed: {e}")
        h_cf = h_df = torch.zeros(bs, model.hidden_dim, device=device)

    print("\n  --- 7. IC50 Predictor ---")
    try:
        pred = model.predictor(h_cf, h_df)
        found_nan |= see(pred, "ic50_pred")
    except Exception as e:
        print(f"  ❌ Predictor crashed: {e}")
        pred = torch.zeros(bs, 1, device=device)

    print("\n  --- 8. Loss ---")
    try:
        mse = F.mse_loss(pred.squeeze(), ic50_tgt)
        found_nan |= see(mse, "mse_loss")
        print(f"    MSE = {mse.item():.6f}")
        if mse.item() > 100:
            print(f"    ⚠️  MSE unusually large! pred range=[{pred.min():.4f},{pred.max():.4f}], "
                  f"target range=[{ic50_tgt.min():.4f},{ic50_tgt.max():.4f}]")
    except Exception as e:
        print(f"  ❌ Loss crashed: {e}")

print("\n" + "=" * 60)
if found_nan:
    print("❌ 前向传播中发现 NaN! 查看上面的 ❌ 标记定位来源。")
    print("\n可能原因:")
    print("  1. CSV 数据中有 NaN → 检查第 1 步输出")
    print("  2. Laplacian 特征分解数值不稳定 → 检查 PE 是否 NaN")
    print("  3. GSL Gumbel-Softmax 溢出 → 检查 GSL 输出是否 NaN")
    print("  4. GPS 注意力 Softmax 溢出")
else:
    print("✅ 前向传播没有 NaN!")
print("=" * 60)

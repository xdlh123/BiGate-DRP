"""快速诊断: 逐模块耗时分析 (前向 + 反向)"""
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from scripts.train import DualBranchDataModule, DrugPairDataset, collate_pairs
from torch.utils.data import DataLoader
from models.model import DualBranchModel
from config import MODEL_CONFIG, TRAIN_CONFIG

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

bs = TRAIN_CONFIG["stage1"]["batch_size"]

# 1. 数据加载
t0 = time.time()
data = DualBranchDataModule(MODEL_CONFIG, TRAIN_CONFIG)
print(f'数据加载: {time.time()-t0:.1f}s')

train_ds = DrugPairDataset(data.pairs, data.train_idx)
loader = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=collate_pairs, num_workers=0)

# 2. 模型创建
t0 = time.time()
model = DualBranchModel(MODEL_CONFIG, data.omics_dims, data.fp_dims,
                        data.N_g, data.N_c, data.N_d).to(device)
print(f'模型创建: {time.time()-t0:.1f}s')

# 将全部数据移到 GPU
full_omics = {k: v.to(device) for k, v in data.get_omics_tensor("driver").items()}
full_fps = {k: v.to(device) for k, v in data.get_fp_tensor().items()}
full_smiles = data.smiles_list
full_gene = data.gene_embeds.to(device)
full_A = data.A_big.to(device)
adj_cg = data.adj_cg.to(device) if data.adj_cg is not None else None
adj_dg = data.adj_dg.to(device) if data.adj_dg is not None else None

# 预热: 第一次前向 (含 PE 计算 + GSL)
model.train()
drug_idx, cell_idx, ic50_target = next(iter(loader))
drug_idx, cell_idx, ic50_target = drug_idx.to(device), cell_idx.to(device), ic50_target.to(device)

batch = {
    "omics": full_omics, "fingerprints": full_fps, "gene_embeds": full_gene,
    "smiles": full_smiles, "A_big": full_A, "adj_cg": adj_cg, "adj_dg": adj_dg,
    "cell_idx": cell_idx, "drug_idx": drug_idx, "ic50": ic50_target,
}
output = model(batch)
loss = model.compute_total_loss(output)
loss.backward()
print(f'预热完成 (含 PE 缓存 + GSL 初始化)')

# 预计算 PT 缓存
with torch.no_grad():
    pt_out = model.pt_branch(full_omics, full_fps, full_smiles, full_gene, adj_cg, adj_dg)
    pt_out_cached = {k: v.cpu() for k, v in pt_out.items() if isinstance(v, torch.Tensor)}

# =============================================================
# 详细逐模块耗时 (有 PT 缓存)
# =============================================================
print('\n' + '='*60)
print(f'逐模块耗时 (batch_size={bs}, PT缓存, {MODEL_CONFIG["gps"]["num_layers"]}层GPS)')
print('='*60)

model.zero_grad()
drug_idx2, cell_idx2, ic50_target2 = next(iter(loader))
drug_idx2, cell_idx2, ic50_target2 = drug_idx2.to(device), cell_idx2.to(device), ic50_target2.to(device)
batch2 = {**batch, "cell_idx": cell_idx2, "drug_idx": drug_idx2, "ic50": ic50_target2,
          "pt_out_cached": pt_out_cached}

torch.cuda.synchronize()
t0 = time.time()

# 1. Graph init
torch.cuda.synchronize()
t_init = time.time()
x_init = model.graph_init(full_omics, full_fps, full_gene)
torch.cuda.synchronize()
t_init = time.time() - t_init

# 2. GSL (有缓存, 走 else 分支)
t_gsl = time.time()
A_input = model._gsl_cached_A_input
t_gsl = time.time() - t_gsl

# 3. GPS encoder
t_gps = time.time()
pe = model._pe_cached.to(device)
node_types = torch.cat([
    torch.zeros(model.N_c, dtype=torch.long, device=device),
    torch.ones(model.N_d, dtype=torch.long, device=device),
    torch.full((model.N_g,), 2, dtype=torch.long, device=device),
])
H_graph = model.gps(x_init, node_types, A_input, pe=pe)
torch.cuda.synchronize()
t_gps = time.time() - t_gps

# 4. Indexing
t_idx = time.time()
h_c_graph_b = H_graph[:model.N_c][cell_idx2]
h_d_graph_b = H_graph[model.N_c:model.N_c+model.N_d][drug_idx2]

# PT branch (from cache)
cached = batch2["pt_out_cached"]
h_cell_pt_b = cached["cell"].to(device)[cell_idx2]
h_drug_pt_b = cached["drug"].to(device)[drug_idx2]
torch.cuda.synchronize()
t_idx = time.time() - t_idx

# 5. Fusion
t_fuse = time.time()
h_c_fused, h_d_fused, aux_fusion = model.fusion(
    h_c_graph_b, h_d_graph_b, h_cell_pt_b, h_drug_pt_b,
)
torch.cuda.synchronize()
t_fuse = time.time() - t_fuse

# 6. Predictor
t_pred = time.time()
ic50_pred = model.predictor(h_c_fused, h_d_fused)
torch.cuda.synchronize()
t_pred = time.time() - t_pred

# 7. Loss
t_loss = time.time()
loss2 = model.compute_total_loss({
    "losses": {"mse": torch.nn.functional.mse_loss(ic50_pred, ic50_target2)}
})
torch.cuda.synchronize()
t_loss = time.time() - t_loss

# 8. Backward
t_bwd = time.time()
loss2.backward()
torch.cuda.synchronize()
t_bwd = time.time() - t_bwd

torch.cuda.synchronize()
t_total = time.time() - t0

print(f'  1. graph_init:     {t_init*1000:7.2f}ms')
print(f'  2. GSL (缓存):     {t_gsl*1000:7.2f}ms')
print(f'  3. GPS encoder:    {t_gps*1000:7.2f}ms')
print(f'  4. Index + PT cp:  {t_idx*1000:7.2f}ms')
print(f'  5. Fusion:         {t_fuse*1000:7.2f}ms')
print(f'  6. Predictor:      {t_pred*1000:7.2f}ms')
print(f'  7. Loss:           {t_loss*1000:7.2f}ms')
print(f'  8. Backward:       {t_bwd*1000:7.2f}ms')
print(f'  -----------------------------------------------')
print(f'  合计:              {t_total*1000:7.2f}ms')

# =============================================================
# 模型信息
# =============================================================
print('\n' + '='*60)
print('模型信息')
print('='*60)
print(f'  总参数量: {sum(p.numel() for p in model.parameters()):,}')
print(f'  可训练参数量 (Stage 1): {sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
print(f'  N_c: {data.N_c}, N_d: {data.N_d}, N_g: {data.N_g}')
print(f'  总节点: {data.N_c + data.N_d + data.N_g}')

# 估算每 epoch 时间
n_batches = len(train_ds) // bs
print(f'\n--- 每 epoch 预计耗时 ---')
print(f'  批次数: {n_batches}')
print(f'  每 epoch: {n_batches * t_total/60:.0f} 秒 ({n_batches * t_total/3600:.1f} 小时)')
print(f'\n完成!')

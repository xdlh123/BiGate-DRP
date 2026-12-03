"""
单阶段训练脚本 — Dual-Branch Drug Sensitivity Prediction

设计: 图分支 + PT 分支并行训练, 无 Stage 1/Stage 2 分离
  - PT 编码器解冻最后投影层, get_optimizer_groups 控制不同 LR
  - 统一 optimizer / scheduler / early stopping

用法:
  python scripts/train.py                               # 从头训练
  python scripts/train.py --run_name my_experiment      # 指定运行名
  python scripts/train.py --resume checkpoints/xxx/best.pth  # 从 checkpoint 恢复
"""
import sys, os, time, json, argparse, warnings, copy
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from config import (
    PROJECT_DIR, DATA_RAW_DIR, CHECKPOINTS_DIR, RUNS_DIR,
    DATA_FILES, FINGERPRINT_FILES, FINGERPRINT_DIMS,
    MODEL_CONFIG, TRAIN_CONFIG, DEVICE,
)
from data.loader import load_csv_matrix, load_npy_matrix
from models.model import DualBranchModel
from models.sim_graph import merge_block_diagonal
from utils.metrics import compute_metrics, count_parameters, print_model_summary
from utils.gene_sequences import get_sequence_list, print_coverage

warnings.filterwarnings("ignore")
device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")


# ================================================================
# 数据集: 加载全部数据, 按 (drug, cell) 对采样
# ================================================================

class DualBranchDataModule:
    """
    数据模块:
      - 加载所有细胞组学 + 药物指纹 + 基因嵌入 + 邻接矩阵 + 标签
      - 构建训练/验证/测试划分
      - 每步返回: 全部数据 (全图前向) + batch 索引 (IC50 预测)
    """
    def __init__(self, config, train_config):
        self.data_dir = DATA_RAW_DIR
        self.seed = train_config["seed"]
        self.val_ratio = train_config["val_ratio"]
        self.test_ratio = train_config["test_ratio"]
        self.split_mode = train_config.get("split_mode", "cell")
        self.rng = np.random.RandomState(self.seed)

        # ------ 1. 加载细胞组学 ------
        print("\n[数据] 加载细胞组学...")
        self.omics_data = {}
        self.omics_dims = {}
        self.cell_ids = None

        for perspective in ["driver", "susceptibility"]:
            prefix = "driver" if perspective == "driver" else "cpv"
            omics_persp = {}
            for modal in ["transcriptomics", "proteomics", "methylation", "crisprcas9"]:
                path = self.data_dir / f"{prefix}_{modal}.csv"
                if path.exists():
                    data, cells, genes = load_csv_matrix(path)
                    omics_persp[modal] = data
                    if self.cell_ids is None:
                        self.cell_ids = cells
                    print(f"  {prefix}_{modal}: {data.shape}")
                else:
                    print(f"  [WARN] {path} not found, skipping")
            self.omics_data[perspective] = omics_persp

        self.N_c = len(self.cell_ids) if self.cell_ids else 0
        print(f"  细胞数: {self.N_c}")

        # 组学维度 (用于模型初始化)
        if self.omics_data:
            first_key = list(self.omics_data.keys())[0]
            self.omics_dims = {
                k: v.shape[1] for k, v in self.omics_data[first_key].items()
            }
        else:
            self.omics_dims = {}

        # ------ 2. 加载药物指纹 ------
        print("\n[数据] 加载药物指纹...")
        self.fingerprints = {}
        self.fp_dims = {}
        for name, path in FINGERPRINT_FILES.items():
            if path.exists():
                fp = load_npy_matrix(path).astype(np.float32)
                fp = np.nan_to_num(fp, nan=0.0, posinf=0.0, neginf=0.0)
                fp = np.clip(fp, -1e4, 1e4)  # 截断极端离群值, 防止模型层中 float32 溢出
                self.fingerprints[name] = fp
                self.fp_dims[name] = fp.shape[1]
                print(f"  {name}: {fp.shape}")
            else:
                print(f"  [WARN] {name} not found")
        self.N_d = self.fingerprints[list(self.fingerprints.keys())[0]].shape[0] if self.fingerprints else 0
        print(f"  药物数: {self.N_d}")

        # Build drug_id → fingerprint row index mapping (critical for label alignment)
        fp_ids_path = self.data_dir / "drug_fp_ids.npy"
        if fp_ids_path.exists():
            fp_ids_arr = load_npy_matrix(fp_ids_path).astype(int)
            self.drug_id_to_idx = {int(d): i for i, d in enumerate(fp_ids_arr)}
            print(f"  drug_fp_ids: {len(self.drug_id_to_idx)} 个, range [{int(fp_ids_arr.min())}, {int(fp_ids_arr.max())}]")
        else:
            self.drug_id_to_idx = {}
            print("  [WARN] drug_fp_ids.npy not found, drug_id mapping unavailable")

        # ------ 3. 加载药物 SMILES ------
        print("\n[数据] 加载药物 SMILES...")
        self.smiles_list = []
        smiles_path = self.data_dir / "drugs_smiles.csv"
        if smiles_path.exists():
            with open(str(smiles_path), 'r') as f:
                import csv
                reader = csv.reader(f)
                next(reader)
                self.smiles_list = [row[1].strip() for row in reader if len(row) > 1]
            print(f"  SMILES: {len(self.smiles_list)} 个")
        else:
            self.smiles_list = [None] * self.N_d
            print(f"  [WARN] drugs_smiles.csv not found")

        # ------ 4. 加载基因嵌入 (ESM-2 预计算 or mock) ------
        print("\n[数据] 加载基因嵌入...")
        self.gene_embeds = None
        self.gene_sequences = None
        for gn in ["driver_genes.npy", "matched_genes.npy"]:
            p = self.data_dir / gn
            if p.exists():
                gene_ids = load_npy_matrix(p)
                self.N_g = len(gene_ids)
                print(f"  {gn}: {self.N_g} 个基因")
                break
        else:
            self.N_g = 5000
            print(f"  [WARN] 基因文件未找到, mock {self.N_g} 个基因")

        # 尝试加载预计算 ESM-2 嵌入
        esm_embed_path = self.data_dir / "gene_esm_embeds.npy"
        if esm_embed_path.exists():
            self.gene_embeds = torch.from_numpy(
                load_npy_matrix(esm_embed_path).astype(np.float32)
            ).float()
            # 确保 L2 normalize
            self.gene_embeds = self.gene_embeds / (
                self.gene_embeds.norm(dim=1, keepdim=True) + 1e-8
            )
            print(f"  加载预计算 ESM-2 嵌入: {self.gene_embeds.shape}")
            cover_path = self.data_dir / "gene_esm_covered.npy"
            if cover_path.exists():
                covered = load_npy_matrix(cover_path)
                n_covered = covered.sum()
                print(f"  ESM-2 覆盖: {n_covered}/{self.N_g} ({100*n_covered/self.N_g:.1f}%)")
        else:
            print("  [WARN] 未找到 pre-computed ESM-2 嵌入, 使用 mock")

        if self.gene_embeds is None:
            # Mock 基因嵌入: 随机 256 维 + L2 normalize
            rng = np.random.RandomState(42)
            self.gene_embeds = rng.randn(self.N_g, 256).astype(np.float32)
            self.gene_embeds = self.gene_embeds / (
                np.linalg.norm(self.gene_embeds, axis=1, keepdims=True) + 1e-8
            )
            self.gene_embeds = torch.from_numpy(self.gene_embeds).float()
            print(f"  Mock 基因嵌入: {self.gene_embeds.shape}")

        # ------ 5. 加载 C-G / D-G 邻接矩阵 ------
        print("\n[数据] 加载 C-G / D-G 邻接矩阵...")
        self.adj_cg = None
        self.adj_dg = None
        for p, key in [
            (DATA_FILES["adj"]["driver"]["cg"], "adj_cg_driver"),
            (DATA_FILES["adj"]["driver"]["dg"], "adj_dg_driver"),
        ]:
            if p.exists():
                mat = load_npy_matrix(p).astype(np.float32)
                mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
                if "cg" in key:
                    self.adj_cg = torch.from_numpy(mat).float()
                elif "dg" in key:
                    self.adj_dg = torch.from_numpy(mat).float()
                print(f"  {key}: {mat.shape}")

        # ------ 6. 构建 3 相似图 + Block-Diagonal 大图 ------
        print("\n[数据] 加载/构建相似图...")
        self.A_big = self._build_or_load_graphs()

        # ------ 7. 加载标签 ------
        print("\n[数据] 加载标签...")
        self.pairs = []  # [(drug_idx, cell_idx, ic50)]
        self.pair_keys = []  # [(drug_id, cell_id)] 原始键，用于共享切分按 key 对齐
        self._load_labels()
        print(f"  总标签对: {len(self.pairs)}")

        # ------ 8. 划分 ------
        self._split_data()

    def _build_or_load_graphs(self) -> torch.Tensor:
        """加载预构建图或重新构建。"""
        A_big_path = self.data_dir / "A_big.npy"

        if A_big_path.exists():
            print(f"  从 {A_big_path} 加载...")
            A_big = load_npy_matrix(A_big_path)
            A_big = np.nan_to_num(A_big, nan=0.0, posinf=0.0, neginf=0.0)
            return torch.from_numpy(A_big).float()

        print("  重新构建相似图...")
        # 细胞相似图 (用综合组学)
        from models.sim_graph import build_cell_sim_graph
        omics_feats = {k: v for k, v in self.omics_data.get("driver", {}).items()}
        adj_cell = build_cell_sim_graph(
            omics_feats,
            method=MODEL_CONFIG["graph"]["cell_sim_method"],
            k=MODEL_CONFIG["graph"]["k_cell"],
        )

        # 药物相似图 (Morgan Tanimoto)
        from models.sim_graph import build_drug_sim_graph
        adj_drug = build_drug_sim_graph(
            self.fingerprints,
            method=MODEL_CONFIG["graph"]["drug_sim_method"],
            k=MODEL_CONFIG["graph"]["k_drug"],
        )

        # 基因相似图 (ESM cosine)
        from models.sim_graph import build_gene_sim_graph
        adj_gene = build_gene_sim_graph(
            self.gene_embeds,
            method=MODEL_CONFIG["graph"]["gene_sim_method"],
            k=MODEL_CONFIG["graph"]["k_gene"],
        )

        # 合并 block-diagonal
        A_big = merge_block_diagonal(adj_cell, adj_drug, adj_gene, normalize="sym")
        np.save(A_big_path, A_big)
        print(f"  大图保存至 {A_big_path}")

        return torch.from_numpy(A_big).float()

    def _load_labels(self):
        """从 GDSC/CCLE 加载标签。"""
        from data.loader import load_label_csv

        for source, fname in [("gdsc", "GDSC.csv"), ("ccle", "CCLE.csv")]:
            path = self.data_dir / fname
            if not path.exists():
                continue
            data = load_label_csv(path)
            for (drug_id, cell_id), val in data["labels"].items():
                # 将 drug_id / cell_id 映射到索引
                try:
                    d_idx = self.drug_id_to_idx.get(int(drug_id))
                    c_idx = self.cell_ids.index(cell_id) if cell_id in self.cell_ids else -1
                except (ValueError, IndexError):
                    d_idx = None
                    c_idx = -1

                if d_idx is not None and c_idx is not None and c_idx >= 0 and d_idx < self.N_d:
                    v = float(val)
                    v = 0.0 if (np.isnan(v) or np.isinf(v)) else v
                    self.pairs.append((d_idx, c_idx, v))
                    self.pair_keys.append((str(cell_id), int(drug_id)))  # 与共享切分一致: (cell, drug)

        if not self.pairs:
            print("  [WARN] 没有加载到标签, 使用 mock 数据...")
            rng = np.random.RandomState(42)
            n_pairs = min(self.N_c * 5, 5000)
            for _ in range(n_pairs):
                d = rng.randint(0, self.N_d) if self.N_d > 0 else 0
                c = rng.randint(0, self.N_c) if self.N_c > 0 else 0
                v = float(rng.randn() * 2 + 1)
                self.pairs.append((d, c, v))

    def _split_data(self):
        """
        根据 self.split_mode 执行不同的数据划分:
          "drug" — 按药物分组 (药物冷启动实验)
          "cell" — 按细胞系分组 (细胞冷启动实验)
          "random_pair" — 随机划分 (仅用于架构调试, 不做冷启动评估)
        """
        mode = self.split_mode

        if mode == "drug":
            # Drug-wise: 同一药物的所有 (drug, cell) 对必须全部在同一个 split
            group_to_indices = {}
            for i, p in enumerate(self.pairs):
                key = p[0]  # drug_idx
                group_to_indices.setdefault(key, []).append(i)
            all_groups = sorted(group_to_indices.keys())
            label = "药物"
        elif mode == "cell":
            # Cell-wise: 同一细胞系的所有 (drug, cell) 对必须全部在同一个 split
            group_to_indices = {}
            for i, p in enumerate(self.pairs):
                key = p[1]  # cell_idx
                group_to_indices.setdefault(key, []).append(i)
            all_groups = sorted(group_to_indices.keys())
            label = "细胞系"
        elif mode == "random_pair":
            # random_pair: 全部 (drug, cell) 对随机划分, 不按组
            n = len(self.pairs)
            indices = np.arange(n)
            self.rng.shuffle(indices)
            n_test = max(1, int(n * self.test_ratio))
            n_val = max(1, int(n * self.val_ratio))
            n_train = n - n_test - n_val
            self.train_idx = indices[:n_train].tolist()
            self.val_idx   = indices[n_train:n_train + n_val].tolist()
            self.test_idx  = indices[n_train + n_val:].tolist()
            print(f"  random_pair 划分: 训练 {len(self.train_idx)} 对, "
                  f"验证 {len(self.val_idx)} 对, 测试 {len(self.test_idx)} 对")
            # random_pair 不需要 group_splits (没有组级冷启动概念)
            self.group_splits = None
            return
        elif mode == "shared_random":
            # 共享切分：与全部基线使用同一份随机 8:1:1，按 (drug_id, cell_id) 键对齐
            import os as _os
            sp_path = (_os.environ.get("DRP_SPLIT_NPZ")
                       or "/path/to/project/shared_splits/split_seed%d.npz"
                       % int(TRAIN_CONFIG["seed"]))
            if _os.environ.get("DRP_SPLIT_NPZ"):
                print(f"  [CLI] 使用外部划分文件: {sp_path}", flush=True)
            if not _os.path.exists(sp_path):
                raise FileNotFoundError(f"共享切分不存在: {sp_path}")
            z = np.load(sp_path, allow_pickle=False)
            cells = z["cells"].astype(str)
            drugs = z["drugs"].astype(np.int64)
            split = z["split"].astype(np.int8)
            key2s = {(c, int(d)): int(s) for c, d, s in zip(cells, drugs, split)}

            if len(self.pair_keys) != len(self.pairs):
                raise RuntimeError("pair_keys 与 pairs 长度不一致，无法按 key 对齐")

            self.train_idx, self.val_idx, self.test_idx = [], [], []
            missing = 0
            for i, key in enumerate(self.pair_keys):
                s = key2s.get(key)
                if s is None:
                    missing += 1
                    continue
                if s == 0:
                    self.train_idx.append(i)
                elif s == 1:
                    self.val_idx.append(i)
                else:
                    self.test_idx.append(i)
            if missing:
                print(f"  [WARN] {missing} 个样本未在共享切分中找到（已跳过）")
            print(f"  shared_random 划分(seed={TRAIN_CONFIG['seed']}): "
                  f"训练 {len(self.train_idx)} 对, 验证 {len(self.val_idx)} 对, "
                  f"测试 {len(self.test_idx)} 对")
            self.group_splits = None
            return
        else:
            raise ValueError(
                f"Unknown split_mode: {mode}, 可选: drug / cell / random_pair / shared_random")

        n_groups = len(all_groups)
        indices = np.arange(n_groups)
        self.rng.shuffle(indices)

        n_test = max(1, int(n_groups * self.test_ratio))
        n_val = max(1, int(n_groups * self.val_ratio))
        n_train = n_groups - n_test - n_val

        train_groups = set(all_groups[i] for i in indices[:n_train])
        val_groups   = set(all_groups[i] for i in indices[n_train:n_train + n_val])
        test_groups  = set(all_groups[i] for i in indices[n_train + n_val:])

        self.train_idx = [i for g in train_groups for i in group_to_indices[g]]
        self.val_idx   = [i for g in val_groups for i in group_to_indices[g]]
        self.test_idx  = [i for g in test_groups for i in group_to_indices[g]]

        self.group_splits = {
            "train": train_groups, "val": val_groups, "test": test_groups,
        }
        print(f"  {mode} 划分: 训练 {n_train}/{n_groups} {label} ({len(self.train_idx)} 对), "
              f"验证 {n_val}/{n_groups} {label} ({len(self.val_idx)} 对), "
              f"测试 {n_test}/{n_groups} {label} ({len(self.test_idx)} 对)")

    def get_train_node_mask(self, device=None):
        """
        返回训练集节点掩码, 仅在 drug-wise 划分时需要。
        形状: (N_c + N_d + N_g,)  bool
            cell / gene / train_drug → True
            val_drug / test_drug   → False (GNN 中看不到)
        非 drug-wise 模式返回 None (所有节点正常参与训练)。
        """
        if self.split_mode != "drug":
            return None
        if not hasattr(self, "group_splits"):
            return None
        N = self.N_c + self.N_d + self.N_g
        mask = torch.ones(N, dtype=torch.bool)
        train_drugs = self.group_splits["train"]
        for d in range(self.N_d):
            if d not in train_drugs:
                mask[self.N_c + d] = False
        if device is not None:
            mask = mask.to(device)
        return mask

    def get_omics_tensor(self, perspective: str = "driver") -> dict:
        """获取全部细胞组学数据 (PyTorch tensor)。"""
        omics = {}
        for name, data in self.omics_data.get(perspective, {}).items():
            omics[name] = torch.from_numpy(data).float()
        return omics

    def get_fp_tensor(self) -> dict:
        """获取全部药物指纹数据。"""
        fps = {}
        for name, data in self.fingerprints.items():
            fps[name] = torch.from_numpy(data).float()
        return fps


class DrugPairDataset(Dataset):
    """存储 (drug_idx, cell_idx, ic50) 三元组。"""
    def __init__(self, pairs, indices):
        self.pairs = [(pairs[i][0], pairs[i][1], pairs[i][2]) for i in indices]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        d, c, v = self.pairs[idx]
        return {"drug_idx": d, "cell_idx": c, "ic50": v}


def collate_pairs(batch):
    """批处理 collate: 堆叠 batch 索引。"""
    drug_idx = torch.tensor([b["drug_idx"] for b in batch], dtype=torch.long)
    cell_idx = torch.tensor([b["cell_idx"] for b in batch], dtype=torch.long)
    ic50 = torch.tensor([b["ic50"] for b in batch], dtype=torch.float32)
    return drug_idx, cell_idx, ic50


# ================================================================
# 训练函数
# ================================================================

def gradient_centralization(params):
    """Gradient Centralization — zero-mean each gradient for smoother optimization."""
    for p in params:
        if p.grad is not None and p.grad.dim() > 1:
            p.grad.data = p.grad.data - p.grad.data.mean(dim=tuple(range(1, p.grad.dim())), keepdim=True)

def adaptive_gradient_clipping(params, clip_factor=0.01):
    """AGC: per-layer gradient clipping by param norm ratio (NFNet-style).

    向量化实现：把所有参数的 ‖w‖、‖g‖ 一次性 stack，统一判断后只同步一次 GPU。
    与原逐参数实现在数学上完全等价（已用随机权重/梯度验证，最大差 0.0），
    目的是消除每个 batch 上百次 device->host 同步带来的巨大开销。
    """
    ps = [p for p in params if p.grad is not None]
    if not ps:
        return
    with torch.no_grad():
        pn = torch.stack([p.detach().norm() for p in ps])
        gn = torch.stack([p.grad.detach().norm() for p in ps])
        mask = (gn > clip_factor * pn) & (pn > 0)
        idx = mask.nonzero(as_tuple=True)[0].tolist()   # 单次同步
        if idx:
            scales = ((clip_factor * pn) / gn.clamp_min(1e-12))[idx].tolist()
            for i, s in zip(idx, scales):
                ps[i].grad.data.mul_(s)


def train_epoch(model, loader, data_module, optimizer, scheduler, epoch):
    """训练一个 epoch (单阶段: 图分支 + PT 分支并行训练)。"""
    model.train()
    total_loss = 0.0
    total_mse = 0.0
    all_preds, all_targets = [], []

    gc_enabled = model.config.get("innovations", {}).get("use_gc", False)
    agc_enabled = model.config.get("innovations", {}).get("use_agc", False)
    agc_clip = model.config.get("innovations", {}).get("agc_clip_factor", 0.01)

    t0 = time.time()

    # 预取全部数据 (一个 epoch 内不变)
    t_load = time.time()
    full_omics = {k: v.to(device) for k, v in data_module.get_omics_tensor("driver").items()}
    full_fps = {k: v.to(device) for k, v in data_module.get_fp_tensor().items()}
    full_smiles = data_module.smiles_list
    full_gene = data_module.gene_embeds.to(device)
    full_A = data_module.A_big.to(device)
    adj_cg = data_module.adj_cg.to(device) if data_module.adj_cg is not None else None
    adj_dg = data_module.adj_dg.to(device) if data_module.adj_dg is not None else None

    train_node_mask = data_module.get_train_node_mask(device)

    n_batches = len(loader)
    if epoch == 1:
        print(f"  数据搬移至 GPU: {time.time()-t_load:.1f}s, 共 {n_batches} batch")

    for batch_idx, (drug_idx, cell_idx, ic50_target) in enumerate(loader):
        drug_idx = drug_idx.to(device)
        cell_idx = cell_idx.to(device)
        ic50_target = ic50_target.to(device)

        optimizer.zero_grad()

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
            "node_mask": train_node_mask,
        }

        if epoch == 1 and batch_idx == 0:
            t_fwd = time.time()
            output = model(batch)
            print(f"  首个 batch forward: {time.time()-t_fwd:.2f}s")
        else:
            output = model(batch)

        # ============================================================
        # Phase 3b: R-Drop 一致性正则化 (两次 forward, 预测MSE一致性损失)
        # ============================================================
        use_rdrop = MODEL_CONFIG["fusion"].get("use_rdrop", False)
        rdrop_weight = MODEL_CONFIG["fusion"].get("rdrop_weight", 0.5)
        if model.training and use_rdrop:
            output2 = model(batch)
            rdrop_loss = F.mse_loss(output["ic50_pred"], output2["ic50_pred"])
            output["losses"]["rdrop"] = rdrop_loss * rdrop_weight

        # === NaN 检测: 前向输出 ===
        if torch.isnan(output["ic50_pred"]).any() or torch.isinf(output["ic50_pred"]).any():
            print(f"\n  ❌ [BATCH {batch_idx}] ic50_pred 含 NaN/Inf! 保存诊断信息...")
            torch.save({
                "batch_idx": batch_idx,
                "ic50_pred": output["ic50_pred"].detach().cpu(),
                "ic50_target": ic50_target.detach().cpu(),
                "model_state": model.state_dict(),
            }, data_module.data_dir / "nan_debug_batch.pt")
            print(f"    已保存到 {data_module.data_dir / 'nan_debug_batch.pt'}")
            output["ic50_pred"] = torch.nan_to_num(output["ic50_pred"], nan=0.0, posinf=1.0, neginf=-1.0)

        loss = model.compute_total_loss(output)

        # === NaN 检测: 损失 ===
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"\n  ❌ [BATCH {batch_idx}] loss = {loss.item()} (NaN/Inf)!")
            for k, v in output["losses"].items():
                v_item = v.item() if isinstance(v, torch.Tensor) else v
                print(f"      {k}: {v_item}")
            optimizer.zero_grad()
            continue

        # 反向 + 优化
        if epoch == 1 and batch_idx == 0:
            t_bwd = time.time()
        loss.backward()
        if epoch == 1 and batch_idx == 0:
            print(f"  首个 batch backward: {time.time()-t_bwd:.2f}s")

        # Gradient Centralization (P5d)
        if gc_enabled:
            gradient_centralization(model.parameters())
        # Adaptive Gradient Clipping (P5d) or standard clip
        if agc_enabled:
            adaptive_gradient_clipping(model.parameters(), clip_factor=agc_clip)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)

        optimizer.step()

        # EMA update (P5a)
        if model.use_ema:
            model.update_ema()

        # 每个 batch step scheduler (LambdaLR 的 warmup/cosine 按 batch 计算)
        if scheduler is not None and not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step()

        total_loss += loss.item()
        mse_val = output["losses"].get("mse", 0.0)
        if isinstance(mse_val, torch.Tensor):
            mse_val = mse_val.item()
        total_mse += mse_val
        all_preds.append(output["ic50_pred"].detach().cpu())
        all_targets.append(ic50_target.cpu())

    # 汇总指标
    epoch_time = time.time() - t0
    preds = torch.cat(all_preds).numpy()
    targets = torch.cat(all_targets).numpy()
    metrics = compute_metrics(targets, preds)

    avg_loss = total_loss / n_batches
    avg_mse = total_mse / n_batches

    print(f"  Epoch {epoch} 完成: {epoch_time:.1f}s, "
          f"平均 {epoch_time/n_batches*1000:.0f}ms/batch, "
          f"Loss={avg_loss:.4f}, MSE={avg_mse:.4f}, "
          f"RMSE={metrics.get('rmse', 0):.4f}, MAE={metrics.get('mae', 0):.4f}, "
          f"PCC={metrics.get('pcc', 0):.4f}, R²={metrics.get('r2', 0):.4f}")

    if scheduler is not None and isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(metrics.get("mse", avg_mse))

    # GSL 温度退火
    if model.gsl is not None:
        model.gsl.anneal_temperature()

    return {
        "loss": avg_loss,
        "mse": avg_mse,
        "rmse": metrics.get("rmse", 0.0),
        "mae": metrics.get("mae", 0.0),
        "pcc": metrics.get("pcc", 0.0),
        "r2": metrics.get("r2", 0.0),
        "sccoef": metrics.get("sccoef", 0.0),
        "epoch_time": epoch_time,
    }


@torch.no_grad()
def evaluate(model, loader, data_module):
    """验证/测试 (单阶段, 全前向)。"""
    model.eval()

    # Swap EMA weights for eval (P5a)
    model.swap_ema(use_ema=True)

    all_preds, all_targets = [], []

    full_omics = {k: v.to(device) for k, v in data_module.get_omics_tensor("driver").items()}
    full_fps = {k: v.to(device) for k, v in data_module.get_fp_tensor().items()}
    full_smiles = data_module.smiles_list
    full_gene = data_module.gene_embeds.to(device)
    full_A = data_module.A_big.to(device)
    adj_cg = data_module.adj_cg.to(device) if data_module.adj_cg is not None else None
    adj_dg = data_module.adj_dg.to(device) if data_module.adj_dg is not None else None

    for drug_idx, cell_idx, ic50_target in loader:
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
        all_preds.append(output["ic50_pred"].cpu())
        all_targets.append(ic50_target.cpu())

    preds = torch.cat(all_preds).numpy()
    targets = torch.cat(all_targets).numpy()
    metrics = compute_metrics(targets, preds)

    # Restore training weights (P5a)
    model.swap_ema(use_ema=False)

    return metrics


# ================================================================
# 主训练流程
# ================================================================

def main():
    # 固定随机种子（权重初始化、dropout、CUDA 操作等）
    seed = TRAIN_CONFIG["seed"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[Seed] 全局随机种子 = {seed} (torch + numpy + cudnn)")

    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, default=None,
                        help="运行名称")
    parser.add_argument("--resume", type=str, default=None,
                        help="从 checkpoint 恢复训练")
    parser.add_argument("--split-mode", type=str, default=None,
                        choices=["drug", "cell", "random_pair", "shared_random"],
                        help="覆盖数据划分模式 (shared_random=统一共享 8:1:1)")
    parser.add_argument("--seed", type=int, default=None,
                        help="覆盖全局随机种子（同时决定 shared_random 切分文件）")
    parser.add_argument("--ablate", type=str, default="",
                        help="关闭的创新项，逗号分隔: ema,moddrop,swa,gc,agc")
    parser.add_argument("--epochs", type=int, default=None,
                        help="覆盖训练轮数（默认用 config 的 epochs）")
    parser.add_argument("--cold-start", type=str, default=None,
                        choices=["True", "False"],
                        help="覆盖冷启动药物设置 (默认使用 config 中的设置)")
    parser.add_argument("--baseline", type=str, default="none",
                        choices=["none", "mlp", "pt", "graph", "concat"],
                        help="消融基线模式: 跳过部分分支或替换 CrossAttn 为简单拼接")
    parser.add_argument("--use-dual-stream", type=str, default=None,
                        choices=["True", "False"],
                        help="启用双流解耦融合 (冻结PT投影 + 自适应图流 + 门控融合)")
    parser.add_argument("--use-uncertainty", type=str, default=None,
                        choices=["True", "False"],
                        help="启用不确定性输出头 (高斯 μ + log σ², NLL 损失)")
    parser.add_argument("--set", type=str, default="", dest="overrides",
                        help="覆盖任意嵌套配置，逗号分隔，如 gsl.enabled=false,fusion.use_bidirectional=false")
    args = parser.parse_args()

    # 消融开关：在内存中关闭创新项，不修改 config.py
    if args.ablate:
        _ABLATE_MAP = {
            "ema": "use_ema",
            "moddrop": "use_modality_dropout",
            "swa": "use_swa",
            "gc": "use_gc",
            "agc": "use_agc",
        }
        for _k in [x.strip() for x in args.ablate.split(",") if x.strip()]:
            if _k not in _ABLATE_MAP:
                raise SystemExit(f"未知消融项: {_k}，可选 {list(_ABLATE_MAP)}")
            MODEL_CONFIG["innovations"][_ABLATE_MAP[_k]] = False
            print(f"[CLI] 消融: {_ABLATE_MAP[_k]} = False")

    # 通用嵌套配置覆盖（结构消融用，只改内存中的 MODEL_CONFIG，不动 config.py）
    if args.overrides:
        def _coerce(v):
            low = v.strip().lower()
            if low in ("true", "false"):
                return low == "true"
            try:
                return int(v)
            except ValueError:
                pass
            try:
                return float(v)
            except ValueError:
                pass
            return v

        for _item in [x.strip() for x in args.overrides.split(",") if x.strip()]:
            if "=" not in _item:
                raise SystemExit(f"--set 格式应为 key=value: {_item}")
            _key, _val = _item.split("=", 1)
            _parts = _key.strip().split(".")
            _node = MODEL_CONFIG if _parts[0] in MODEL_CONFIG else TRAIN_CONFIG
            for _p in _parts[:-1]:
                if _p not in _node or not isinstance(_node[_p], dict):
                    raise SystemExit(f"配置路径不存在: {_key}")
                _node = _node[_p]
            if _parts[-1] not in _node:
                raise SystemExit(f"配置键不存在: {_key}")
            _old = _node[_parts[-1]]
            _new = _coerce(_val)
            _node[_parts[-1]] = _new
            print(f"[CLI] set {_key}: {_old} -> {_new}")

    if args.epochs is not None:
        TRAIN_CONFIG["epochs"] = int(args.epochs)
        print(f"[CLI] 覆盖 epochs = {args.epochs}")

    # CLI 覆盖随机种子（必须在建数据集/模型之前生效）
    if args.seed is not None:
        seed = int(args.seed)
        TRAIN_CONFIG["seed"] = seed
        import random as _random
        _random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        print(f"[CLI] 覆盖全局随机种子 = {seed}")

    # 命令行参数覆盖 config
    if args.split_mode is not None:
        TRAIN_CONFIG["split_mode"] = args.split_mode
        print(f"[CLI] 覆盖 split_mode = {args.split_mode}")
    if args.cold_start is not None:
        MODEL_CONFIG["fusion"]["cold_start_drug"] = args.cold_start == "True"
        print(f"[CLI] 覆盖 cold_start_drug = {MODEL_CONFIG['fusion']['cold_start_drug']}")
    if args.use_dual_stream is not None:
        MODEL_CONFIG["fusion"]["use_dual_stream"] = args.use_dual_stream == "True"
        print(f"[CLI] 覆盖 use_dual_stream = {MODEL_CONFIG['fusion']['use_dual_stream']}")
    if args.use_uncertainty is not None:
        MODEL_CONFIG["predictor"]["use_uncertainty"] = args.use_uncertainty == "True"
        print(f"[CLI] 覆盖 use_uncertainty = {MODEL_CONFIG['predictor']['use_uncertainty']}")

    # 创建运行目录 (自动添加实验标签)
    exp_tags = []
    if TRAIN_CONFIG["split_mode"] == "drug":
        cs = "T" if MODEL_CONFIG["fusion"]["cold_start_drug"] else "F"
        exp_tags.append(f"drug_cs{cs}")
    elif TRAIN_CONFIG["split_mode"] == "cell":
        exp_tags.append("cell")
    elif TRAIN_CONFIG["split_mode"] == "random_pair":
        exp_tags.append("random")
    elif TRAIN_CONFIG["split_mode"] == "shared_random":
        exp_tags.append("shared%d" % int(TRAIN_CONFIG["seed"]))
    if args.baseline != "none":
        exp_tags.append(f"bl_{args.baseline}")
    if MODEL_CONFIG["fusion"]["use_dual_stream"]:
        exp_tags.append("dualstream")
    if MODEL_CONFIG["predictor"]["use_uncertainty"]:
        exp_tags.append("uncertain")
    exp_suffix = "_" + "_".join(exp_tags) if exp_tags else ""
    run_name = args.run_name or f"run_{time.strftime('%Y%m%d_%H%M%S')}{exp_suffix}"
    run_dir = RUNS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = CHECKPOINTS_DIR / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"Dual-Branch Drug Sensitivity Prediction — {run_name}")
    _inv = MODEL_CONFIG.get("innovations", {})
    print("[Config] innovations: " + ", ".join(
        f"{k}={_inv[k]}" for k in ["use_ema", "use_modality_dropout", "use_swa",
                                   "use_gc", "use_agc"] if k in _inv))
    _s = MODEL_CONFIG
    print("[Config] structure: "
          f"gsl.enabled={_s['gsl']['enabled']}, "
          f"cross_block={_s['gsl'].get('cross_block', {}).get('use_cross_block')}, "
          f"gps.layers={_s['gps']['num_layers']}, gps.pe_dim={_s['gps']['pe_dim']}, "
          f"fusion.bidir={_s['fusion']['use_bidirectional']}, "
          f"fusion.layers={_s['fusion']['num_cross_layers']}, "
          f"loss.contrastive={_s['loss']['contrastive']}, "
          f"loss.supcon={_s['loss']['supervised_contrastive']}")
    if args.baseline != "none":
        print(f"Baseline mode: {args.baseline}")
    print("=" * 70)

    # ============================================================
    # 1. 数据
    # ============================================================
    print(f"\n[{time.strftime('%H:%M:%S')}] [1/4] 加载数据...")
    t0 = time.time()
    data_module = DualBranchDataModule(MODEL_CONFIG, TRAIN_CONFIG)
    print(f"[{time.strftime('%H:%M:%S')}] 数据加载完成: {time.time()-t0:.1f}s")

    train_dataset = DrugPairDataset(data_module.pairs, data_module.train_idx)
    val_dataset = DrugPairDataset(data_module.pairs, data_module.val_idx)
    test_dataset = DrugPairDataset(data_module.pairs, data_module.test_idx)

    batch_size = TRAIN_CONFIG["batch_size"]
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              collate_fn=collate_pairs, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            collate_fn=collate_pairs, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             collate_fn=collate_pairs, num_workers=0, pin_memory=True)

    print(f"  训练: {len(train_dataset)}, 验证: {len(val_dataset)}, 测试: {len(test_dataset)}")
    print(f"  Batch size: {batch_size}, 每轮约 {len(train_dataset) // batch_size} batch")

    # ============================================================
    # 2. 模型
    # ============================================================
    print(f"[{time.strftime('%H:%M:%S')}] [2/4] 初始化模型 (加载 Geneformer + MolFormer, 约 30-60s)...")
    t0 = time.time()

    model = DualBranchModel(
        config=MODEL_CONFIG,
        omics_dims=data_module.omics_dims,
        fp_dims=data_module.fp_dims,
        n_genes=data_module.N_g,
        n_cells=data_module.N_c,
        n_drugs=data_module.N_d,
        baseline=args.baseline,
    ).to(device)

    print(f"[{time.strftime('%H:%M:%S')}] 模型创建完成: {time.time()-t0:.1f}s, "
          f"参数量: {sum(p.numel() for p in model.parameters()):,}")

    # 加载预计算细胞 Geneformer 嵌入 (跳过 Geneformer forward, 直接查表)
    t1 = time.time()
    if hasattr(model.pt_branch, 'cell_encoder') and hasattr(model.pt_branch.cell_encoder, 'load_precomputed'):
        model.pt_branch.cell_encoder.load_precomputed(data_module.data_dir)
    else:
        print("  [WARN] model.pt_branch.cell_encoder 不存在或没有 load_precomputed 方法")

    # 加载预计算 MolFormer 药物嵌入 (跳过 MolFormer online forward)
    if hasattr(model.pt_branch, 'drug_encoder') and hasattr(model.pt_branch.drug_encoder, 'load_precomputed'):
        model.pt_branch.drug_encoder.load_precomputed(data_module.data_dir)
    else:
        print("  [WARN] model.pt_branch.drug_encoder 不存在或没有 load_precomputed 方法")
    print(f"[{time.strftime('%H:%M:%S')}] 预计算嵌入加载: {time.time()-t1:.1f}s")

    # 加载 checkpoint (如果指定)
    if args.resume:
        print(f"  从 checkpoint 恢复: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        sd = checkpoint["model_state_dict"]
        # 跳过 _pe_cached (位置编码缓存, forward 时自动重建)
        keys_to_pop = [k for k in sd if "_pe_cached" in k]
        for k in keys_to_pop:
            print(f"  [跳过] {k} ({sd[k].shape} → 自动重建)")
            sd.pop(k)
        model.load_state_dict(sd, strict=False)

    # 统一训练: PT + 图分支并行, get_optimizer_groups 控制不同 LR
    model.set_stage(2)

    # EMA initialization (P5a)
    model.init_ema()

    # SWA tracking (P5c)
    innov_cfg = MODEL_CONFIG.get("innovations", {})
    use_swa = innov_cfg.get("use_swa", False)
    swa_top_k = innov_cfg.get("swa_top_k", 5)
    swa_start = innov_cfg.get("swa_start_epoch", 100)
    swa_pool = []  # list of (val_r2, state_dict)

    # 打印模型信息
    print(f"  可训练参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # ============================================================
    # 3. 统一训练 (单循环)
    # ============================================================
    cfg = TRAIN_CONFIG
    print(f"\n{'=' * 70}")
    print(f"[{time.strftime('%H:%M:%S')}] 训练: {cfg['epochs']} epochs, LR={cfg['lr']}, PT_LR={cfg['pt_lr']}")
    print("=" * 70)

    optimizer = optim.AdamW(
        model.get_optimizer_groups(
            base_lr=cfg["lr"],
            pt_lr=cfg["pt_lr"],
            weight_decay=cfg["weight_decay"],
        ),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )

    # 恢复优化器状态
    if args.resume and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    # Cosine scheduler with warmup
    total_steps = len(train_loader) * cfg["epochs"]
    warmup_steps = len(train_loader) * cfg["warmup_epochs"]

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + np.cos(progress * np.pi))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 早停
    best_val_metric = float("inf") if cfg["save_best_metric"] == "mse" else float("-inf")
    best_epoch = 0
    patience = cfg["early_stopping_patience"]

    history = []

    for epoch in range(1, cfg["epochs"] + 1):
        print(f"\n--- Epoch {epoch}/{cfg['epochs']} ---")

        train_metrics = train_epoch(
            model, train_loader, data_module, optimizer, scheduler, epoch
        )
        print(f"  训练: Loss={train_metrics['loss']:.4f}, MSE={train_metrics['mse']:.4f}, "
              f"RMSE={train_metrics['rmse']:.4f}, MAE={train_metrics['mae']:.4f}, "
              f"PCC={train_metrics['pcc']:.4f}, R²={train_metrics['r2']:.4f}")

        if epoch % cfg["eval_every"] == 0:
            val_metrics = evaluate(model, val_loader, data_module)
            test_metrics = evaluate(model, test_loader, data_module)
            print(f"  [验证] MSE={val_metrics['mse']:.4f}, "
                  f"RMSE={val_metrics['rmse']:.4f}, MAE={val_metrics['mae']:.4f}, "
                  f"PCC={val_metrics['pcc']:.4f}, R²={val_metrics['r2']:.4f}")
            print(f"  [测试] MSE={test_metrics['mse']:.4f}, "
                  f"RMSE={test_metrics['rmse']:.4f}, MAE={test_metrics['mae']:.4f}, "
                  f"PCC={test_metrics['pcc']:.4f}, R²={test_metrics['r2']:.4f}")

            # 记录
            epoch_log = {"epoch": epoch, "train": train_metrics, "val": val_metrics, "test": test_metrics}
            history.append(epoch_log)
            # 增量落盘：进程中途被杀/崩溃时曲线不丢，用于证明收敛
            try:
                with open(run_dir / "history.json", "w") as _hf:
                    json.dump(history, _hf, default=str)
            except Exception:
                pass

            # 早停检查
            monitor_metric = val_metrics[cfg["save_best_metric"]]
            is_better = (
                monitor_metric < best_val_metric
                if cfg["save_best_metric"] == "mse"
                else monitor_metric > best_val_metric
            )
            if is_better:
                best_val_metric = monitor_metric
                best_epoch = epoch
                # 保存 checkpoint
                ckpt_path = ckpt_dir / "best.pth"
                save_dict = {
                    "epoch": epoch,
                    "model_state_dict": {k: v.clone() for k, v in model.state_dict().items()},
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "config": MODEL_CONFIG,
                    "baseline": args.baseline,
                }
                torch.save(save_dict, ckpt_path)
                # Also save EMA state if enabled
                if model.use_ema:
                    ema_sd = {k: v.clone() for k, v in model._ema_params.items()}
                    torch.save(ema_sd, ckpt_dir / "best_ema.pth")

                # SWA pool (P5c): track top-k models by val r2
                if use_swa and epoch >= swa_start:
                    sd_clone = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    swa_pool.append((val_metrics.get("r2", 0.0), sd_clone))
                    swa_pool.sort(key=lambda x: x[0], reverse=True)
                    if len(swa_pool) > swa_top_k:
                        swa_pool = swa_pool[:swa_top_k]
                    # 落盘：SWA 池只在内存时，进程崩溃会导致最终结果无法复现
                    try:
                        torch.save({"pool": [(float(_v), _sd) for _v, _sd in swa_pool]},
                                   ckpt_dir / "swa_pool.pt")
                    except Exception as _e:
                        print(f"  [WARN] SWA 池落盘失败: {_e}")

                print(f"  → 保存 checkpoint: {ckpt_path}")
                patience = cfg["early_stopping_patience"]
            else:
                patience -= 1
                if patience <= 0:
                    print(f"  早停! 最佳 epoch: {best_epoch}")
                    break

    print(f"\n训练完成! 最佳 epoch: {best_epoch}, "
          f"最佳 val {cfg['save_best_metric']}: {best_val_metric:.4f}")

    # ============================================================
    # 4. 最终测试
    # ============================================================
    print("\n" + "=" * 70)
    print("最终测试")
    print("=" * 70)

    # SWA 池兜底：若内存池为空（如从崩溃中恢复），尝试从磁盘读取
    if use_swa and len(swa_pool) < 2:
        _sp = ckpt_dir / "swa_pool.pt"
        if _sp.exists():
            try:
                _d = torch.load(_sp, map_location="cpu", weights_only=False)
                swa_pool = _d.get("pool", []) or []
                print(f"\n  [RECOVER] 从磁盘恢复 SWA 池: {len(swa_pool)} 个模型")
            except Exception as _e:
                print(f"  [WARN] SWA 池恢复失败: {_e}")

    # 加载最佳模型
    best_ckpt = ckpt_dir / "best.pth"
    if best_ckpt.exists():
        checkpoint = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])

        # SWA: average top-k best model weights
        if use_swa and len(swa_pool) > 1:
            print(f"\n  执行 SWA: 平均 top-{len(swa_pool)} 模型权重...")
            avg_sd = {}
            for k in swa_pool[0][1].keys():
                stacked = torch.stack([m[1][k] for m in swa_pool])
                avg_sd[k] = stacked.float().mean(dim=0)
            model.load_state_dict(avg_sd)

        test_metrics = evaluate(model, test_loader, data_module)
        print(f"\n[测试] MSE={test_metrics['mse']:.4f}, RMSE={test_metrics['rmse']:.4f}, "
              f"MAE={test_metrics['mae']:.4f}, PCC={test_metrics['pcc']:.4f}, R²={test_metrics['r2']:.4f}")

        # 保存结果
        results = {
            "test_metrics": test_metrics,
            "history": history,
            "run_name": run_name,
            "split_mode": data_module.split_mode,
            "split_info": {},
        }
        if hasattr(data_module, "group_splits") and data_module.group_splits is not None:
            results["split_info"] = {
                "train": len(data_module.group_splits["train"]),
                "val": len(data_module.group_splits["val"]),
                "test": len(data_module.group_splits["test"]),
            }

        results_path = run_dir / "results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n结果已保存至 {results_path}")
    else:
        print(f"  [WARN] checkpoint not found at {best_ckpt}")

    # 最终输出
    print(f"\n{'=' * 70}")
    print(f"训练完成! 运行目录: {run_name}")
    print(f"Checkpoint 目录: {ckpt_dir}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()

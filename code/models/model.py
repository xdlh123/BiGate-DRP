"""
Dual-Branch Drug Sensitivity Prediction Model

架构:
  ┌────────────────────────────────────────────────────────┐
  │                    Graph Branch                         │
  │  Block-Diagonal Graph → GSL → GPS Graph Transformer    │
  └──────────────┬─────────────────────────────────────────┘
                  │ Q
                  ▼
  ┌────────────────────────────────────────────────────────┐
  │         Cross-Attention Fusion (双向)                   │
  │  Q=Graph, K/V=Pretrained  +  Q=PT, K/V=Graph          │
  └──────────────┬─────────────────────────────────────────┘
                  ▼
  ┌────────────────────────────────────────────────────────┐
  │              IC50 Predictor (MLP)                      │
  │          fused_cell + fused_drug → IC50                │
  └────────────────────────────────────────────────────────┘

  ┌────────────────────────────────────────────────────────┐
  │                  Pretrained Branch                      │
  │  Cell: Geneformer/ESM-2/DNABERT → MultiOmicsFusion    │
  │  Drug: MolFormer + 10 fingerprints                     │
  │  Gene: ESM-2 embeddings → C-G/D-G aggregation →       │
  │        enhance cell/drug representations               │
  └──────────────┬─────────────────────────────────────────┘
                  │ K/V

损失:
  - MSE (IC50 预测)
  - Dual-Branch Contrastive (图分支 ↔ PT 分支)
  - GSL Sparsity Loss (图结构学习正则化)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

from models.sim_graph import BlockDiagonalGraph
from models.gsl import MultiBlockGSL, CrossBlockGSL
from models.gps_encoder import GPSEncoder, laplacian_positional_encoding, dense_to_sparse
from models.pretrained_branch import (
    CellOmicsEncoder,
    GeneEmbeddingEncoder,
    DrugEncoder,
    GeneAggregation,
)
from models.fusion_v2 import (
    CrossAttnFusion,
    DeepCrossAttnFusion,
    BiInteractionLayer,
    IC50Predictor,
    UncertaintyHead,
    DualStreamDecoupledFusion,
    DualBranchContrastiveLoss,
    SupervisedContrastiveLoss,
    AuxiliaryLoss,
)
from models.drug_encoder_v2 import DrugMultiModalEncoderV2
from models.encoders import MultiOmicsFusion


# ================================================================
# 图分支初始特征编码器
# ================================================================


def _sparsify_block_diagonal(A, N_c, N_d, N_g, k_cell, k_drug, k_gene):
    """GSL 产生稠密邻接 → top-k 稀疏化 (避免 GPS 处理 4200 万边 OOM)。"""
    device = A.device

    def _topk(block, k):
        N = block.shape[0]
        k = min(k, N)
        vals, idxs = block.topk(k, dim=-1)
        out = torch.zeros_like(block)
        rows = torch.arange(N, device=device).unsqueeze(1).expand(-1, k)
        out[rows, idxs] = vals
        return out

    A_cell = _topk(A[:N_c, :N_c], k_cell)
    A_drug = _topk(A[N_c:N_c + N_d, N_c:N_c + N_d], k_drug)
    A_gene = _topk(A[N_c + N_d:, N_c + N_d:], k_gene)

    out = torch.zeros_like(A)
    out[:N_c, :N_c] = A_cell
    out[N_c:N_c + N_d, N_c:N_c + N_d] = A_drug
    out[N_c + N_d:, N_c + N_d:] = A_gene
    return out


class GraphInitEncoder(nn.Module):
    """
    为图分支的 3 种节点类型生成初始特征。

    Cell:  多组学 → MLP → hidden_dim
    Drug:  10指纹 → DrugMultiModalEncoderV2 → hidden_dim
    Gene:  预计算嵌入 → Linear → hidden_dim
    """
    def __init__(self, hidden_dim: int, dropout: float,
                 cell_dim: int, gene_dim: int, fp_dims: dict):
        super().__init__()

        # Cell: 拼接多组学 → 投影
        self.cell_init = nn.Sequential(
            nn.Linear(cell_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

        # Drug: 使用 DrugMultiModalEncoderV2 (10指纹动态注意力)
        self.drug_init = DrugMultiModalEncoderV2(fp_dims, hidden_dim)

        # Gene: 预计算嵌入 → hidden_dim
        self.gene_init = nn.Sequential(
            nn.Linear(gene_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(
        self,
        omics_dict: dict,
        fp_dict: dict,
        gene_embeds: torch.Tensor,
    ) -> torch.Tensor:
        """
        Returns:
            x_init: [N_c + N_d + N_g, hidden_dim]
        """
        # Cell: 拼接多组学 → 投影
        cell_feat = torch.cat(list(omics_dict.values()), dim=-1)
        h_cell = self.cell_init(cell_feat)

        # Drug: 10指纹动态注意力
        h_drug = self.drug_init(fp_dict)[0]

        # Gene: 预计算嵌入投影
        if gene_embeds.dim() == 2:
            h_gene = self.gene_init(gene_embeds)
        else:
            h_gene = self.gene_init.weight

        return torch.cat([h_cell, h_drug, h_gene], dim=0)


# ================================================================
# 预训练分支 (封装 3 个 PT 编码器)
# ================================================================

class PretrainedBranch(nn.Module):
    """
    预训练分支:
      - Cell omics → CellOmicsEncoder (Geneformer)
      - Drug data → DrugEncoder (MolFormer + fingerprints)
      - Gene embeddings → GeneEmbeddingEncoder (ESM-2)
      - C-G / D-G aggregation → enhanced cell/drug features
    """
    def __init__(self, config: dict, omics_dims: dict, fp_dims: dict, n_genes: int,
                 gene_embed_dim: int = 256):
        super().__init__()
        self.hidden_dim = config["hidden_dim"]
        h = self.hidden_dim

        omics_names = list(omics_dims.keys())
        if config["pretrained"]["cell_omics"]["backbone"] == "geneformer":
            # 投影到 hidden_dim 时增加中间维度
            pt_cfg = config["pretrained"]["cell_omics"]
            self.cell_encoder = CellOmicsEncoder(
                omics_dims, h,
                backbone="geneformer",
                freeze=pt_cfg["freeze"],
                mock_dim=config["pretrained"]["mock"]["encoder_dim"],
            )
        else:
            self.cell_encoder = CellOmicsEncoder(
                omics_dims, h,
                backbone="mock",
                mock_dim=config["pretrained"]["mock"]["encoder_dim"],
            )

        # 药物编码: MolFormer + 10指纹 → DrugEncoder (内部带门控融合)
        self.drug_encoder = DrugEncoder(
            fp_dims, h,
            backbone=config["pretrained"]["drug"]["backbone"],
            freeze=config["pretrained"]["drug"]["freeze"],
            dropout=config["dropout"],
        )

        # 基因编码: ESM-2 (mock)
        self.gene_encoder = GeneEmbeddingEncoder(
            n_genes, h,
            backbone=config["pretrained"]["gene"]["backbone"],
            freeze=config["pretrained"]["gene"]["freeze"],
        )

        # 预计算基因嵌入 → hidden_dim 投影 (替代 self.gene_encoder 的 mock 嵌入)
        self.gene_embed_proj = nn.Linear(gene_embed_dim, self.hidden_dim)

        # C-G / D-G 聚合
        self.gene_agg = GeneAggregation(
            h,
            method=config["aggregation"]["method"],
            dropout=config["aggregation"].get("cg_dropout", 0.1),
        )

    def forward(
        self,
        omics_dict: dict,
        fp_dict: dict,
        smiles_list: list,
        gene_embeds: torch.Tensor,
        adj_cg: torch.Tensor,
        adj_dg: torch.Tensor,
    ) -> dict:
        """
        Returns:
            {
                "cell": [N_c, d] PT分支细胞特征,
                "drug": [N_d, d] PT分支药物特征,
                "gene": [N_g, d] 基因嵌入,
                "aux": {...},
            }
        """
        # 细胞: 多组学 → Geneformer → 模态融合
        h_cell_pt, aux_cell = self.cell_encoder(omics_dict)

        # 药物: MolFormer + 指纹
        h_drug_pt, aux_drug = self.drug_encoder(fp_dict, smiles_list)

        # 基因: 预计算 ESM-2 嵌入 → 投影到 hidden_dim
        if gene_embeds.dim() == 2:
            h_gene_pt = self.gene_embed_proj(gene_embeds)
        else:
            # Fallback: mock 嵌入表
            h_gene_pt = self.gene_encoder()

        # C-G / D-G 聚合: 增强细胞/药物表示
        if adj_cg is not None and adj_dg is not None:
            h_cell_pt, h_drug_pt = self.gene_agg(
                h_cell_pt, h_drug_pt, h_gene_pt, adj_cg, adj_dg
            )

        aux = {**aux_cell, **aux_drug}
        return {
            "cell": h_cell_pt,
            "drug": h_drug_pt,
            "gene": h_gene_pt,
            "aux": aux,
        }


# ================================================================
# 完整 Dual-Branch 模型
# ================================================================

class DualBranchModel(nn.Module):
    """
    完整模型: Graph Branch + Pretrained Branch → Fusion → Predictor

    两阶段训练:
      Stage 1: 冻结 PT, 训练 Graph + Fusion + Predictor
      Stage 2: 解冻 PT 最后几层, 联合微调
    """
    def __init__(
        self,
        config: dict,
        omics_dims: dict,
        fp_dims: dict,
        n_genes: int,
        n_cells: int,
        n_drugs: int = None,
        gene_embed_dim: int = 256,
        adj_cell: torch.Tensor = None,
        adj_drug: torch.Tensor = None,
        adj_gene: torch.Tensor = None,
        baseline: str = "none",
    ):
        super().__init__()
        self.config = config
        self.hidden_dim = config["hidden_dim"]
        self.baseline = baseline
        self.stage = 1  # 默认 Stage 1

        # ============= P5 innovations config =============
        innov_cfg = config.get("innovations", {})
        self.use_ema = innov_cfg.get("use_ema", False)
        self.ema_decay = innov_cfg.get("ema_decay", 0.999)
        self.use_modality_dropout = innov_cfg.get("use_modality_dropout", False)
        self.modality_dropout_prob = innov_cfg.get("modality_dropout_prob", 0.15)

        # EMA shadow parameters
        self._ema_params = {} if self.use_ema else None

        self.N_c = n_cells
        self.N_d = n_drugs if n_drugs is not None else fp_dims[list(fp_dims.keys())[0]]  # fallback
        self.N_g = n_genes
        self.N_total = self.N_c + self.N_d + self.N_g

        # ============================================================
        # 1. 图分支
        # ============================================================

        # 1a. 初始特征编码 (为3种节点生成初始嵌入)
        cell_dim = sum(omics_dims.values())
        self.graph_init = GraphInitEncoder(
            hidden_dim=config["hidden_dim"],
            dropout=config["dropout"],
            cell_dim=cell_dim,
            gene_dim=gene_embed_dim,
            fp_dims=fp_dims,
        )

        # 1b. Block-Diagonal 图容器 (可选, 从外部传入子图时使用)
        if adj_cell is not None:
            self.block_graph = BlockDiagonalGraph(
                torch.from_numpy(adj_cell) if not isinstance(adj_cell, torch.Tensor) else adj_cell,
                torch.from_numpy(adj_drug) if not isinstance(adj_drug, torch.Tensor) else adj_drug,
                torch.from_numpy(adj_gene) if not isinstance(adj_gene, torch.Tensor) else adj_gene,
            )

        # 1c. GSL (可选)
        gsl_cfg = config["gsl"]
        if gsl_cfg["enabled"]:
            self.gsl = MultiBlockGSL(
                self.N_c, self.N_d, self.N_g,
                alpha_init=gsl_cfg["alpha_init"],
                tau_init=gsl_cfg["tau_init"],
                sparsity_reg=gsl_cfg["sparsity_reg"],
            )
        else:
            self.gsl = None

        # Phase 3c: Cross-block GSL (学习 cell↔drug 跨块边)
        cross_cfg = gsl_cfg.get("cross_block", {})
        self.use_cross_block_gsl = cross_cfg.get("use_cross_block", False)
        if self.use_cross_block_gsl:
            self.cross_block_gsl = CrossBlockGSL(
                hidden_dim=self.hidden_dim,
                k=cross_cfg.get("k_cross", 5),
                chunk_size=cross_cfg.get("chunk_size", 2000),
            )
        else:
            self.cross_block_gsl = None

        # 1d. GPS Graph Transformer
        gps_cfg = config["gps"]
        self.pe_dim = gps_cfg["pe_dim"]

        self.gps = GPSEncoder(
            hidden_dim=self.hidden_dim,
            num_layers=gps_cfg["num_layers"],
            num_heads=gps_cfg["num_heads"],
            dropout=config["dropout"],
            pe_dim=self.pe_dim,
            use_type_embed=gps_cfg["use_type_embed"],
            ffn_hidden_mult=gps_cfg["ffn_hidden_mult"],
            use_global_attn=gps_cfg.get("use_global_attn", True),
        )

        # 配置边 Dropout 率
        edge_dp = gps_cfg.get("edge_dropout", 0.0)
        self.gps.edge_dropout_rate = edge_dp

        # PE 缓存: 第一次前向从固定图 A_big 计算 Laplacian PE 后缓存,
        # 后续 forward 直接复用, 避免每个 batch 都做 O(N³) 的 torch.linalg.eigh
        self.register_buffer('_pe_cached', torch.empty(0))

        # GSL 缓存: 间隔更新, 中间 batch 复用缓存图结构
        self._gsl_step_counter = 0
        self._gsl_cached_A_input = None
        self._gsl_cached_sparse = None   # (edge_index, edge_weight) 跳过 dense_to_sparse
        self._gsl_cached_aux = None
        self.gsl_interval = config["gsl"].get("update_interval", 5)

        # ============================================================
        # 2. 预训练分支
        # ============================================================
        self.pt_branch = PretrainedBranch(config, omics_dims, fp_dims, n_genes, gene_embed_dim)

        # ============================================================
        # 3. 交叉注意力融合 + 双流解耦融合
        # ============================================================
        fusion_cfg = config["fusion"]
        self.use_dual_stream = fusion_cfg.get("use_dual_stream", False)

        if self.use_dual_stream:
            # 双流解耦融合: 冻结PT流 + 自适应图流
            self.fusion = DualStreamDecoupledFusion(
                hidden_dim=self.hidden_dim,
                num_heads=fusion_cfg["num_heads"],
                dropout=fusion_cfg["cross_dropout"],
                bidirectional=fusion_cfg["use_bidirectional"],
                cold_start_drug=fusion_cfg.get("cold_start_drug", True),
            )
        else:
            # 多层 DeepFusion 或 标准 CrossAttnFusion
            num_layers = fusion_cfg.get("num_cross_layers", 1)
            if num_layers > 1:
                self.fusion = DeepCrossAttnFusion(
                    hidden_dim=self.hidden_dim,
                    num_heads=fusion_cfg["num_heads"],
                    num_layers=num_layers,
                    dropout=fusion_cfg["cross_dropout"],
                    bidirectional=fusion_cfg["use_bidirectional"],
                    cold_start_drug=fusion_cfg.get("cold_start_drug", True),
                )
            else:
                self.fusion = CrossAttnFusion(
                    hidden_dim=self.hidden_dim,
                    num_heads=fusion_cfg["num_heads"],
                    dropout=fusion_cfg["cross_dropout"],
                    bidirectional=fusion_cfg["use_bidirectional"],
                    cold_start_drug=fusion_cfg.get("cold_start_drug", True),
                )

        # Phase 3a: 双向特征交互层 (Bi-Interaction)
        self.use_bi_interaction = fusion_cfg.get("use_bi_interaction", False)
        if self.use_bi_interaction:
            self.bi_interaction = BiInteractionLayer(
                hidden_dim=self.hidden_dim,
                dropout=fusion_cfg["cross_dropout"],
            )

        # ============================================================
        # 4. IC50 预测器 (支持不确定性头)
        # ============================================================
        pred_cfg = config["predictor"]
        self.use_uncertainty = pred_cfg.get("use_uncertainty", False)

        if self.use_uncertainty:
            # 高斯不确定性预测头 (μ + log σ²)
            if baseline == "none":
                fusion_out_dim = self.hidden_dim * 2 if fusion_cfg["use_bidirectional"] else self.hidden_dim
                self.predictor = UncertaintyHead(
                    input_dim=fusion_out_dim * 2,
                    hidden_dims=pred_cfg["hidden_layers"],
                    dropout=pred_cfg["pred_dropout"],
                )
            else:
                # 基线模式使用标准预测头
                self.predictor = IC50Predictor(
                    input_dim=self.hidden_dim * 2,
                    hidden_dims=pred_cfg["hidden_layers"],
                    dropout=pred_cfg["pred_dropout"],
                )
        elif baseline == "none":
            fusion_out_dim = self.hidden_dim * 2 if fusion_cfg["use_bidirectional"] else self.hidden_dim
            self.predictor = IC50Predictor(
                input_dim=fusion_out_dim * 2,  # cell + drug
                hidden_dims=pred_cfg["hidden_layers"],
                dropout=pred_cfg["pred_dropout"],
            )
        elif baseline == "mlp":
            # 仅药物 PT 特征 → predictor (cell 输入置零)
            self.predictor = IC50Predictor(
                input_dim=self.hidden_dim * 2,
                hidden_dims=pred_cfg["hidden_layers"],
                dropout=pred_cfg["pred_dropout"],
            )
        elif baseline == "pt":
            # 细胞 + 药物 PT 特征拼接
            self.predictor = IC50Predictor(
                input_dim=self.hidden_dim * 2,
                hidden_dims=pred_cfg["hidden_layers"],
                dropout=pred_cfg["pred_dropout"],
            )
        elif baseline == "graph":
            # 细胞 + 药物图特征拼接
            self.predictor = IC50Predictor(
                input_dim=self.hidden_dim * 2,
                hidden_dims=pred_cfg["hidden_layers"],
                dropout=pred_cfg["pred_dropout"],
            )
        elif baseline == "concat":
            # 图分支 + PT 分支全部 4 个特征拼接
            self.predictor = IC50Predictor(
                input_dim=self.hidden_dim * 4,
                hidden_dims=pred_cfg["hidden_layers"],
                dropout=pred_cfg["pred_dropout"],
            )
        else:
            raise ValueError(f"Unknown baseline: {baseline}")

        # 分支级归一化：PT 分支与图分支输出尺度差异极大，直接拼接会让
        # 预测头陷入优化停滞（训练集 R² 长期停在均值附近）。此处对进入
        # 预测头的每个分支特征分别做 LayerNorm，保证各基线可比较。
        if baseline in ("pt", "concat", "mlp"):
            self.base_norm = nn.ModuleDict({
                "cg": nn.LayerNorm(self.hidden_dim),
                "cp": nn.LayerNorm(self.hidden_dim),
                "dg": nn.LayerNorm(self.hidden_dim),
                "dp": nn.LayerNorm(self.hidden_dim),
            })
        else:
            self.base_norm = None

        # ============================================================
        # 5. 损失模块
        # ============================================================
        self.contrast_loss = DualBranchContrastiveLoss(
            temperature=config["loss"]["contrastive_temp"],
            learnable=True,
        )
        self.supcon_loss = SupervisedContrastiveLoss(
            temperature=config["loss"].get("supcon_temp", 0.07),
            n_bins=config["loss"].get("supcon_bins", 5),
        )
        self.aux_loss = AuxiliaryLoss(
            hidden_dim=self.hidden_dim,
            n_genes=n_genes,
            use_expr_recon=False,
            use_gene_contrast=False,
        )

    def set_stage(self, stage: int):
        """切换训练阶段, 控制参数冻结/解冻。"""
        self.stage = stage

        if stage == 1:
            # 冻结 PT 分支所有参数
            for name, param in self.pt_branch.named_parameters():
                param.requires_grad = False

            # Phase 4: MolGNN 可学习 — 解冻 drug_encoder 的全部参数
            # (MolGNN + fp_fusion + fusion_gate 均需从 Stage 1 开始训练)
            if hasattr(self.pt_branch.drug_encoder, 'mol_gnn') and \
               self.pt_branch.drug_encoder.mol_gnn is not None:
                for name, param in self.pt_branch.drug_encoder.named_parameters():
                    param.requires_grad = True

            # 图分支 + 融合 + 预测器 可训练 (双流融合的冻结投影层保持冻结)
            for name, param in self.graph_init.named_parameters():
                param.requires_grad = True
            for name, param in self.gps.named_parameters():
                param.requires_grad = True
            if self.gsl is not None:
                for name, param in self.gsl.named_parameters():
                    param.requires_grad = True
            if self.cross_block_gsl is not None:
                for name, param in self.cross_block_gsl.named_parameters():
                    param.requires_grad = True
            for name, param in self.fusion.named_parameters():
                if self.use_dual_stream and "stream_A" in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
            for name, param in self.predictor.named_parameters():
                param.requires_grad = True

        elif stage == 2:
            # 解冻 PT 分支的最后几层
            # 以 CellOmicsEncoder 为例: 解冻 adapter 和 proj 层
            for name, param in self.pt_branch.named_parameters():
                # MolGNN 全程可训练 (Phase 4)
                if "drug_encoder" in name:
                    param.requires_grad = True
                # 只解冻投影层和适配器层, 保持 PT backbone 冻结
                elif any(k in name for k in ["proj", "adapter", "fp_encoder"]):
                    param.requires_grad = True
                elif "gene_agg" in name:
                    param.requires_grad = True
                elif "gene_embed_proj" in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False

            # 注意: MolFormer / Geneformer backbone 本身保持冻结
            # 实际的 "unfreeze last 2 layers" 需要在每个 PT 模型内部实现
            # 这里在外层统一控制投影层

            # 其他部分全部可训练 (双流融合的冻结投影层保持冻结)
            for name, param in self.graph_init.named_parameters():
                param.requires_grad = True
            for name, param in self.gps.named_parameters():
                param.requires_grad = True
            if self.gsl is not None:
                for name, param in self.gsl.named_parameters():
                    param.requires_grad = True
            if self.cross_block_gsl is not None:
                for name, param in self.cross_block_gsl.named_parameters():
                    param.requires_grad = True
            for name, param in self.fusion.named_parameters():
                if self.use_dual_stream and "stream_A" in name:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
            for name, param in self.predictor.named_parameters():
                param.requires_grad = True

    def get_optimizer_groups(self, base_lr=1e-3, pt_lr=1e-4, weight_decay=1e-5) -> list:
        """返回优化器参数组 (支持不同 LR)。"""
        groups = [
            # 图分支
            {"params": self.graph_init.parameters(), "lr": base_lr, "weight_decay": weight_decay},
            {"params": self.gps.parameters(), "lr": base_lr, "weight_decay": weight_decay},
        ]

        if self.gsl is not None:
            groups.append({"params": self.gsl.parameters(), "lr": base_lr, "weight_decay": weight_decay})
        if self.cross_block_gsl is not None:
            groups.append({"params": self.cross_block_gsl.parameters(), "lr": base_lr, "weight_decay": weight_decay})

        # 融合 + 预测器 + 对比损失 (含可学习温度)
        groups.append({"params": self.fusion.parameters(), "lr": base_lr, "weight_decay": weight_decay})
        if hasattr(self.contrast_loss, 'temperature') and isinstance(self.contrast_loss.temperature, nn.Parameter):
            groups.append({"params": [self.contrast_loss.temperature], "lr": base_lr, "weight_decay": 0})
        groups.append({"params": self.predictor.parameters(), "lr": base_lr, "weight_decay": weight_decay})

        # 双流融合的额外参数 (如门控网络)
        if self.use_dual_stream:
            # stream_A 的投影层是冻结的, 不加入优化器
            # gate 网络已包含在 fusion.parameters() 中
            pass

        # PT 分支: MolGNN 使用 base_lr, 其余 PT 参数使用 pt_lr
        pt_params_molgnn = []
        pt_params_rest = []
        for name, param in self.pt_branch.named_parameters():
            if param.requires_grad:
                if "drug_encoder.mol_gnn" in name:
                    pt_params_molgnn.append(param)
                elif "drug_encoder.fp_fusion" in name or "drug_encoder.fusion_gate" in name:
                    pt_params_molgnn.append(param)
                else:
                    pt_params_rest.append(param)
        if pt_params_molgnn:
            groups.append({"params": pt_params_molgnn, "lr": base_lr, "weight_decay": weight_decay})
        if pt_params_rest:
            groups.append({"params": pt_params_rest, "lr": pt_lr, "weight_decay": weight_decay})

        return groups

    def compute_total_loss(self, output: dict) -> torch.Tensor:
        """Compute total loss as weighted sum of all individual losses.

        Args:
            output: dict from forward(), must contain "losses" dict.

        Returns:
            Scalar loss tensor.
        """
        losses = output.get("losses", {})
        if not losses:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        total = torch.stack([v for v in losses.values() if isinstance(v, torch.Tensor)]).sum()
        return total

    # ============================================================
    # P5 innovations: EMA
    # ============================================================

    def init_ema(self):
        """Initialize EMA shadow parameters (call after optimizer creation)."""
        if not self.use_ema:
            return
        for name, param in self.named_parameters():
            if param.requires_grad:
                self._ema_params[name] = param.data.clone().detach()

    def update_ema(self):
        """Update EMA shadow parameters after each optimizer step."""
        if not self.use_ema:
            return
        decay = self.ema_decay
        with torch.no_grad():
            for name, param in self.named_parameters():
                if param.requires_grad:
                    self._ema_params[name].mul_(decay).add_(param.data, alpha=1.0 - decay)

    def swap_ema(self, use_ema: bool = True):
        """Swap model parameters with EMA parameters. Call with use_ema=False to restore.
        Returns list of swapped param names so caller can restore them.
        """
        if not self.use_ema or not self._ema_params:
            return []
        swapped = []
        with torch.no_grad():
            for name, param in self.named_parameters():
                if name in self._ema_params:
                    if use_ema:
                        # Save current → swap in EMA
                        tmp = param.data.clone()
                        param.data.copy_(self._ema_params[name])
                        self._ema_params[name] = tmp
                    else:
                        # Restore original (EMA was stored in _ema_params during swap)
                        param.data.copy_(self._ema_params[name])
                        self._ema_params[name] = param.data.clone()
                    swapped.append(name)
        return swapped

    def forward(self, batch: dict) -> dict:
        """
        Args:
            batch: {
                "omics": {"transcriptomics": [N_c, d_t], ...},  # 全部细胞
                "fingerprints": {"morgan": [N_d, 2048], ...},   # 全部药物
                "gene_embeds": [N_g, d],                         # 基因嵌入
                "smiles": [N_d],                                 # SMILES 列表
                "A_big": [N_total, N_total],                     # Block-diagonal 大图
                "adj_cg": [N_c, N_g],                            # Cell-Gene 关联
                "adj_dg": [N_d, N_g],                            # Drug-Gene 关联
                "cell_idx": [B],                                 # batch 细胞索引
                "drug_idx": [B],                                 # batch 药物索引
                "ic50": [B],                                     # IC50 标签
            }
        Returns:
            {
                "ic50_pred": [B],
                "h_cell_fused": [B, d],
                "h_drug_fused": [B, d],
                "h_cell_graph": [B, d],
                "h_drug_graph": [B, d],
                "h_cell_pt": [B, d],
                "h_drug_pt": [B, d],
                "h_gene": [N_g, d],
                "losses": {...},
                "aux": {...},
            }
        """
        device = next(self.parameters()).device

        omics_dict = batch["omics"]

        # P5_new: 组学模态 Dropout — 训练时随机丢弃整个模态通道
        if self.training and self.use_modality_dropout:
            p = self.modality_dropout_prob
            omics_dict = {}
            for k, v in batch["omics"].items():
                if torch.rand(1, device=device).item() < p:
                    omics_dict[k] = torch.zeros_like(v)
                else:
                    omics_dict[k] = v / (1.0 - p)  # scale for unbiased expectation
        fp_dict = batch["fingerprints"]
        smiles_list = batch.get("smiles", None)
        gene_embeds = batch["gene_embeds"]
        adj_cg = batch.get("adj_cg", None)
        adj_dg = batch.get("adj_dg", None)
        A_big = batch["A_big"]
        cell_idx = batch["cell_idx"]
        drug_idx = batch["drug_idx"]
        ic50_target = batch.get("ic50", None)

        # ============================================================
        # 图分支 forward (mlp / pt 基线跳过)
        # ============================================================
        h_c_graph_b = None
        h_d_graph_b = None
        h_g_graph = None
        aux_gsl = {}

        use_graph_branch = self.baseline not in ("mlp", "pt")

        if use_graph_branch:
            # 1. 初始特征编码
            x_init = self.graph_init(omics_dict, fp_dict, gene_embeds)

            # 训练时屏蔽非训练节点 (inductive GNN, 杜绝 transductive 泄露)
            node_mask = batch.get("node_mask", None)
            if node_mask is not None and self.training:
                x_init = x_init * node_mask.unsqueeze(-1).float()

            # 2. node_type 张量
            device = x_init.device
            node_types = torch.cat([
                torch.zeros(self.N_c, dtype=torch.long, device=device),
                torch.ones(self.N_d, dtype=torch.long, device=device),
                torch.full((self.N_g,), 2, dtype=torch.long, device=device),
            ])

            # 3. GSL (可选): 优化邻接矩阵 (间隔更新, 中间 batch 复用缓存)
            if self.gsl is not None and self.training:
                N_c, N_d, N_g = self.N_c, self.N_d, self.N_g

                with torch.cuda.amp.autocast(enabled=False):
                    if self._gsl_cached_A_input is None or \
                       self._gsl_step_counter % self.gsl_interval == 0:
                        A_cell_fixed = A_big[:N_c, :N_c]
                        A_drug_fixed = A_big[N_c:N_c+N_d, N_c:N_c+N_d]
                        A_gene_fixed = A_big[N_c+N_d:, N_c+N_d:]

                        (A_cell_opt, A_drug_opt, A_gene_opt), aux_gsl = self.gsl(
                            A_cell_fixed, A_drug_fixed, A_gene_fixed, hard=not self.training
                        )

                        A_opt = torch.zeros(self.N_total, self.N_total, device=device)
                        A_opt[:N_c, :N_c] = A_cell_opt
                        A_opt[N_c:N_c+N_d, N_c:N_c+N_d] = A_drug_opt
                        A_opt[N_c+N_d:, N_c+N_d:] = A_gene_opt

                        A_input = _sparsify_block_diagonal(
                            A_opt, N_c, N_d, N_g,
                            self.config["graph"]["k_cell"],
                            self.config["graph"]["k_drug"],
                            self.config["graph"]["k_gene"],
                        )
                        self._gsl_cached_A_input = A_input.detach()
                        ei, ew = dense_to_sparse(A_input.detach())
                        self._gsl_cached_sparse = (ei, ew)
                        self._gsl_cached_aux = aux_gsl
                    else:
                        A_input = self._gsl_cached_A_input
                        aux_gsl = self._gsl_cached_aux

                self._gsl_step_counter += 1
            else:
                A_input = A_big

            # 4. GPS 编码: Laplacian 位置编码 (基于固定图 A_big, 非 GSL 修改后)
            if self._pe_cached.numel() == 0:
                pe_tensor = laplacian_positional_encoding(A_big, self.pe_dim)
                self._pe_cached = pe_tensor.cpu()
            pe = self._pe_cached.to(device)

            # 提取邻接矩阵 → 边索引/权重 (优先复用 GSL 缓存)
            if self.gsl is not None and self.training \
               and self._gsl_cached_sparse is not None \
               and self._gsl_step_counter % self.gsl_interval != 0:
                ei, ew = self._gsl_cached_sparse
            else:
                ei, ew = dense_to_sparse(A_input.detach().clone())

            # Phase 3c: Cross-block GSL — 追加可微 cell↔drug 跨块边
            if self.use_cross_block_gsl and self.training:
                cross_ei, cross_ew = self.cross_block_gsl(
                    x_init[:self.N_c], x_init[self.N_c:self.N_c+self.N_d],
                    offset_cell=0, offset_drug=self.N_c,
                )
                if node_mask is not None:
                    valid = node_mask.to(cross_ei.device)
                    keep = valid[cross_ei[0]] & valid[cross_ei[1]]
                    cross_ei = cross_ei[:, keep]
                    cross_ew = cross_ew[keep]
                ei = torch.cat([ei.to(cross_ei.device), cross_ei], dim=1)
                ew = torch.cat([ew.to(cross_ew.device), cross_ew])
                aux_gsl["cross_edges"] = cross_ei.shape[1]
            else:
                aux_gsl.setdefault("cross_edges", 0)

            if node_mask is not None and self.training:
                valid = node_mask.to(device)
                keep = valid[ei[0]] & valid[ei[1]]
                ei = ei[:, keep]
                ew = ew[keep]

            H_graph = self.gps(x_init, node_types, None, pe=pe,
                                edge_index=ei, edge_weight=ew)

            # 5. 拆分并提取 batch 对应节点
            h_c_graph = H_graph[:self.N_c]
            h_d_graph = H_graph[self.N_c:self.N_c+self.N_d]
            h_g_graph = H_graph[self.N_c+self.N_d:]

            h_c_graph_b = h_c_graph[cell_idx]
            h_d_graph_b = h_d_graph[drug_idx]

        # ============================================================
        # 预训练分支 forward (支持缓存; graph 基线跳过)
        # ============================================================
        h_cell_pt_b = None
        h_drug_pt_b = None
        h_gene_pt = None
        aux_pt = {}

        use_pt_branch = self.baseline != "graph"

        if use_pt_branch:
            use_cached_pt = "pt_out_cached" in batch and batch["pt_out_cached"] is not None

            if use_cached_pt:
                cached = batch["pt_out_cached"]
                h_cell_pt = cached["cell"].to(device)
                h_drug_pt = cached["drug"].to(device)
                h_gene_pt  = cached["gene"].to(device)
                aux_pt = cached.get("aux", {})
            else:
                pt_out = self.pt_branch(
                    omics_dict, fp_dict, smiles_list, gene_embeds, adj_cg, adj_dg
                )
                h_cell_pt = pt_out["cell"]
                h_drug_pt = pt_out["drug"]
                h_gene_pt  = pt_out["gene"]
                aux_pt = pt_out["aux"]

            h_cell_pt_b = h_cell_pt[cell_idx]
            h_drug_pt_b = h_drug_pt[drug_idx]

        # ============================================================
        # P3a: 双向特征交互 (Bi-Interaction) — 在交叉注意力之前增强图特征
        # ============================================================
        if self.use_bi_interaction and self.baseline == "none":
            h_c_graph_b = self.bi_interaction(h_c_graph_b, h_cell_pt_b)
            h_d_graph_b = self.bi_interaction(h_d_graph_b, h_drug_pt_b)

        # ============================================================
        # 基线感知的融合 + IC50 预测
        # ============================================================
        aux_fusion = {}

        if self.baseline == "none":
            # 完整模型: CrossAttn 融合 (或双流解耦融合)
            h_c_fused, h_d_fused, aux_fusion = self.fusion(
                h_c_graph_b, h_d_graph_b,
                h_cell_pt_b, h_drug_pt_b,
            )

            # 不确定性预测头或标准预测头
            if self.use_uncertainty:
                mu, log_var = self.predictor(h_c_fused, h_d_fused)
                ic50_pred = mu
            else:
                ic50_pred = self.predictor(h_c_fused, h_d_fused)

        elif self.baseline == "mlp":
            # 仅药物 PT 特征 (MLP baseline)
            ic50_pred = self.predictor(
                torch.zeros_like(h_drug_pt_b), self.base_norm["dp"](h_drug_pt_b)
            )
            h_c_fused = h_d_fused = None

        elif self.baseline == "pt":
            # 仅 PT 分支特征 (Pretrained-only baseline)
            ic50_pred = self.predictor(
                self.base_norm["cp"](h_cell_pt_b), self.base_norm["dp"](h_drug_pt_b)
            )
            h_c_fused = h_d_fused = None

        elif self.baseline == "graph":
            # 仅图分支特征 (Graph-only baseline)
            ic50_pred = self.predictor(h_c_graph_b, h_d_graph_b)
            h_c_fused = h_d_fused = None

        elif self.baseline == "concat":
            # 双分支简单拼接 (无 CrossAttn)：细胞侧/药物侧各自拼接两分支特征
            cell_cat = torch.cat(
                [self.base_norm["cg"](h_c_graph_b), self.base_norm["cp"](h_cell_pt_b)], dim=-1)
            drug_cat = torch.cat(
                [self.base_norm["dg"](h_d_graph_b), self.base_norm["dp"](h_drug_pt_b)], dim=-1)
            ic50_pred = self.predictor(cell_cat, drug_cat)
            h_c_fused = h_d_fused = None

        # ============================================================
        # 损失计算
        # ============================================================
        losses = {}

        # 1. 主损失: NLL (不确定性头) 或 MSE (标准头)
        if ic50_target is not None:
            if self.use_uncertainty and self.baseline == "none":
                # NLL for Gaussian uncertainty head
                losses["nll"] = UncertaintyHead.nll_loss(mu, log_var, ic50_target)
                losses["mse"] = F.mse_loss(mu, ic50_target)  # 监控用
            else:
                losses["mse"] = F.mse_loss(ic50_pred, ic50_target)

        # 2. 双流对齐正则化损失
        if self.use_dual_stream and use_graph_branch and use_pt_branch and "hB_cell" in aux_fusion:
            align_loss_cell = F.mse_loss(aux_fusion["hB_cell"], aux_fusion["hA_cell"])
            align_loss_drug = F.mse_loss(aux_fusion["hB_drug"], aux_fusion["hA_drug"])
            losses["alignment"] = (align_loss_cell + align_loss_drug) * 0.5
            losses["alignment"] = losses["alignment"] * self.config["fusion"].get("alignment_weight", 0.1)

        # 3. 跨分支对比损失 (仅当两个分支都有输出且训练时)
        if self.training and use_graph_branch and use_pt_branch:
            loss_contrast, aux_contrast = self.contrast_loss(
                h_c_graph_b, h_cell_pt_b,
                h_d_graph_b, h_drug_pt_b,
            )
            losses["contrast"] = loss_contrast * self.config["loss"]["contrastive"]

        # 3b. 监督式对比损失 (SupCon) — 仅 baseline=none, 有 ic50_target
        if (self.training and self.baseline == "none" and ic50_target is not None
            and self.config["loss"].get("supervised_contrastive", 0.0) > 0):
            # 使用融合后的特征
            supcon_feat = torch.cat([h_c_fused, h_d_fused], dim=-1)
            loss_supcon = self.supcon_loss(supcon_feat.detach(), ic50_target)
            losses["supcon"] = loss_supcon * self.config["loss"]["supervised_contrastive"]

        # 4. GSL 稀疏度损失 (仅当使用图分支且训练时)
        if self.gsl is not None and self.training and use_graph_branch:
            N_c, N_d, N_g = self.N_c, self.N_d, self.N_g
            losses["gsl_sparsity"] = self.gsl.get_sparsity_loss(
                (A_big[:N_c, :N_c], A_big[N_c:N_c+N_d, N_c:N_c+N_d], A_big[N_c+N_d:, N_c+N_d:])
            )

        # ============================================================
        # 返回
        # ============================================================
        output = {
            "ic50_pred": ic50_pred,
            "losses": losses,
        }
        # 不确定性预测头的输出 (仅 baseline=="none" 时有效)
        if self.use_uncertainty and self.baseline == "none" and ic50_target is not None:
            output["uncertainty"] = torch.sqrt(torch.exp(log_var.detach()))
        # 双流融合的对齐信息
        if self.use_dual_stream and "hB_cell" in aux_fusion:
            output["alpha_cell"] = aux_fusion["alpha_cell"].detach()
            output["alpha_drug"] = aux_fusion["alpha_drug"].detach()
        # 仅当实际可用时添加调试张量 (baseline 会跳过部分分支)
        if h_c_fused is not None:
            output["h_cell_fused"] = h_c_fused
            output["h_drug_fused"] = h_d_fused
        if h_c_graph_b is not None:
            output["h_cell_graph"] = h_c_graph_b
            output["h_drug_graph"] = h_d_graph_b
        if h_cell_pt_b is not None:
            output["h_cell_pt"] = h_cell_pt_b
            output["h_drug_pt"] = h_drug_pt_b
        if h_gene_pt is not None:
            output["h_gene"] = h_gene_pt
        if aux_pt or aux_gsl or aux_fusion:
            output["aux"] = {**aux_gsl, **aux_pt, **aux_fusion}

        return output

"""
双分支融合模块 v2 (Dual-Branch Fusion)

组件:
  1. CrossAttnFusion — 图分支 Q, PT 分支 K/V 的交叉注意力融合
  2. DeepCrossAttnFusion — 多层堆叠交叉注意力融合 (DeepFusion)
  3. IC50Predictor  — 融合细胞+药物特征 → IC50 的 MLP 预测器
  4. DualBranchContrastiveLoss — 图分支 ↔ PT 分支的跨分支对比损失
  5. AuxiliaryLoss — 辅助损失 (基因重构、模态对齐等)
  6. UncertaintyHead — 高斯不确定性输出头
  7. DualStreamDecoupledFusion — 双流解耦融合
  8. BiInteractionLayer — 双向特征交互层 (P3a)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ================================================================
# 1. 双分支交叉注意力融合
# ================================================================

class CrossAttnFusion(nn.Module):
    """
    双分支交叉注意力融合。

    核心设计:
      Q  = 图分支特征 (Graph Branch Features)
      K/V = 预训练分支特征 (Pretrained Branch Features)

    双向融合:
      - forward:     Q=graph,  K/V=PT    →  PT-enhanced graph features
      - bidirectional=True: 额外反向融合  →  graph-enhanced PT features

    输出: 双向融合特征拼接 [fused_cell, fused_drug]
    """
    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
        bidirectional: bool = True,
        cold_start_drug: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.bidirectional = bidirectional
        self.cold_start_drug = cold_start_drug

        # 前向交叉注意力: Q=graph, K/V=PT
        self.cross_g2p = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )

        if bidirectional:
            # 反向交叉注意力: Q=PT, K/V=graph
            self.cross_p2g = nn.MultiheadAttention(
                hidden_dim, num_heads, dropout=dropout, batch_first=True
            )

        # 门控融合权重
        self.gate_fwd = nn.Linear(hidden_dim * 2, 1)
        if bidirectional:
            self.gate_bwd = nn.Linear(hidden_dim * 2, 1)

        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h_cell_graph: torch.Tensor,
        h_drug_graph: torch.Tensor,
        h_cell_pt: torch.Tensor,
        h_drug_pt: torch.Tensor,
    ) -> tuple:
        """
        Args:
            h_cell_graph: [B, d] 图分支细胞特征
            h_drug_graph: [B, d] 图分支药物特征
            h_cell_pt: [B, d] PT 分支细胞特征
            h_drug_pt: [B, d] PT 分支药物特征
        Returns:
            h_cell_fused: [B, d] 融合后的细胞特征
            h_drug_fused: [B, d] 融合后的药物特征
            aux: dict (注意力权重, 门控系数)
        """
        B = h_cell_graph.shape[0]
        device = h_cell_graph.device

        # ---- 细胞交叉注意力 ----
        h_cell_p2g, attn_c = self.cross_g2p(
            h_cell_graph.unsqueeze(1),
            h_cell_pt.unsqueeze(1),
            h_cell_pt.unsqueeze(1),
        )
        h_cell_p2g = h_cell_p2g.squeeze(1)

        gate_c = torch.sigmoid(self.gate_fwd(
            torch.cat([h_cell_graph, h_cell_p2g], dim=-1)
        ))
        h_cell_fused = gate_c * h_cell_graph + (1 - gate_c) * h_cell_p2g
        h_cell_fused = self.norm(self.dropout(h_cell_fused))

        # ---- 药物交叉注意力 ----
        if self.cold_start_drug:
            h_drug_fused = h_drug_pt
            attn_d = None
            gate_d = None
            h_drug_p2g = None
        else:
            h_drug_p2g, attn_d = self.cross_g2p(
                h_drug_graph.unsqueeze(1),
                h_drug_pt.unsqueeze(1),
                h_drug_pt.unsqueeze(1),
            )
            h_drug_p2g = h_drug_p2g.squeeze(1)

            gate_d = torch.sigmoid(self.gate_fwd(
                torch.cat([h_drug_graph, h_drug_p2g], dim=-1)
            ))
            h_drug_fused = gate_d * h_drug_graph + (1 - gate_d) * h_drug_p2g
            h_drug_fused = self.norm(self.dropout(h_drug_fused))

        # ---- (可选) 反向融合: PT ← graph ----
        if self.bidirectional:
            h_cell_g2p, _ = self.cross_p2g(
                h_cell_pt.unsqueeze(1),
                h_cell_graph.unsqueeze(1),
                h_cell_graph.unsqueeze(1),
            )
            h_cell_g2p = h_cell_g2p.squeeze(1)
            gate_c2 = torch.sigmoid(self.gate_bwd(
                torch.cat([h_cell_pt, h_cell_g2p], dim=-1)
            ))
            h_cell_bwd = gate_c2 * h_cell_pt + (1 - gate_c2) * h_cell_g2p
            h_cell_bwd = self.norm(self.dropout(h_cell_bwd))

            h_cell_fused = torch.cat([h_cell_fused, h_cell_bwd], dim=-1)

            if self.cold_start_drug:
                h_drug_fused = torch.cat([h_drug_fused, h_drug_pt], dim=-1)
                h_drug_bwd = None
                gate_d2 = None
            else:
                h_drug_g2p, _ = self.cross_p2g(
                    h_drug_pt.unsqueeze(1),
                    h_drug_graph.unsqueeze(1),
                    h_drug_graph.unsqueeze(1),
                )
                h_drug_g2p = h_drug_g2p.squeeze(1)
                gate_d2 = torch.sigmoid(self.gate_bwd(
                    torch.cat([h_drug_pt, h_drug_g2p], dim=-1)
                ))
                h_drug_bwd = gate_d2 * h_drug_pt + (1 - gate_d2) * h_drug_g2p
                h_drug_bwd = self.norm(self.dropout(h_drug_bwd))
                h_drug_fused = torch.cat([h_drug_fused, h_drug_bwd], dim=-1)

        aux = {
            "attn_cell": attn_c,
            "attn_drug": attn_d,
            "gate_cell_fwd": gate_c,
            "gate_drug_fwd": gate_d,
        }

        return h_cell_fused, h_drug_fused, aux


# ================================================================
# 1b. 多层堆叠交叉注意力融合 (DeepFusion)
# ================================================================

class _CrossAttnLayer(nn.Module):
    """
    单层双向交叉注意力, DeepCrossAttnFusion 的构建块.

    每层:
      1. 前向: Q=图分支, K/V=PT分支 → 门控融合 + 残差 + LayerNorm → h_graph_new
      2. 反向: Q=PT分支, K/V=图分支 → 门控融合 + 残差 + LayerNorm → h_pt_new
    """
    def __init__(self, hidden_dim: int, num_heads: int, dropout: float, bidirectional: bool):
        super().__init__()
        self.bidirectional = bidirectional

        self.cross_g2p = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.gate_fwd = nn.Linear(hidden_dim * 2, 1)
        self.norm_fwd = nn.LayerNorm(hidden_dim)

        if bidirectional:
            self.cross_p2g = nn.MultiheadAttention(
                hidden_dim, num_heads, dropout=dropout, batch_first=True,
            )
            self.gate_bwd = nn.Linear(hidden_dim * 2, 1)
            self.norm_bwd = nn.LayerNorm(hidden_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, h_graph: torch.Tensor, h_pt: torch.Tensor) -> tuple:
        # ---- 前向: graph ← PT ----
        attn_out, attn_w = self.cross_g2p(
            h_graph.unsqueeze(1), h_pt.unsqueeze(1), h_pt.unsqueeze(1),
        )
        attn_out = attn_out.squeeze(1)

        gate_fwd = torch.sigmoid(self.gate_fwd(
            torch.cat([h_graph, attn_out], dim=-1)
        ))
        h_fwd = gate_fwd * h_graph + (1 - gate_fwd) * attn_out
        h_fwd = self.norm_fwd(self.dropout(h_fwd) + h_graph)

        if not self.bidirectional:
            return h_fwd, h_pt

        # ---- 反向: PT ← graph ----
        attn_out2, _ = self.cross_p2g(
            h_pt.unsqueeze(1), h_graph.unsqueeze(1), h_graph.unsqueeze(1),
        )
        attn_out2 = attn_out2.squeeze(1)

        gate_bwd = torch.sigmoid(self.gate_bwd(
            torch.cat([h_pt, attn_out2], dim=-1)
        ))
        h_bwd = gate_bwd * h_pt + (1 - gate_bwd) * attn_out2
        h_bwd = self.norm_bwd(self.dropout(h_bwd) + h_pt)

        return h_fwd, h_bwd


class DeepCrossAttnFusion(nn.Module):
    """
    多层堆叠交叉注意力融合 (Deep Cross-Attention Fusion).

    将单层 CrossAttnFusion 扩展为 L 层堆叠:
      每层包含双向交叉注意力 (g→p 和 p→g),
      门控融合 + 残差连接 + LayerNorm.

    相比单层, 多层允许图分支和 PT 分支的信息多轮交互,
    实现更充分的特征融合.
    """
    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        bidirectional: bool = True,
        cold_start_drug: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.cold_start_drug = cold_start_drug
        self.fusion_out_dim = hidden_dim * 2 if bidirectional else hidden_dim

        self.layers = nn.ModuleList([
            _CrossAttnLayer(hidden_dim, num_heads, dropout, bidirectional)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        h_cell_graph: torch.Tensor,
        h_drug_graph: torch.Tensor,
        h_cell_pt: torch.Tensor,
        h_drug_pt: torch.Tensor,
    ) -> tuple:
        # ---- 细胞: 堆叠 L 层 ----
        h_c_g, h_c_p = h_cell_graph, h_cell_pt
        for layer in self.layers:
            h_c_g, h_c_p = layer(h_c_g, h_c_p)

        if self.bidirectional:
            h_cell_fused = torch.cat([h_c_g, h_c_p], dim=-1)
        else:
            h_cell_fused = h_c_g

        # ---- 药物 ----
        if self.cold_start_drug:
            h_drug_fused = h_drug_pt
            if self.bidirectional:
                h_drug_fused = torch.cat([h_drug_fused, h_drug_pt], dim=-1)
        else:
            h_d_g, h_d_p = h_drug_graph, h_drug_pt
            for layer in self.layers:
                h_d_g, h_d_p = layer(h_d_g, h_d_p)
            if self.bidirectional:
                h_drug_fused = torch.cat([h_d_g, h_d_p], dim=-1)
            else:
                h_drug_fused = h_d_g

        aux = {}

        return h_cell_fused, h_drug_fused, aux


# ================================================================
# 2. IC50 预测器
# ================================================================

class IC50Predictor(nn.Module):
    """
    IC50 预测 MLP.

    输入: [c_fused, d_fused] (来自 CrossAttnFusion / DeepCrossAttnFusion 的输出)
    中间层: 逐层降维 + LayerNorm + Dropout + ReLU
    输出: IC50 标量值

    两阶段支持:
      当 stage == 1 时, 预测器学习率保持 1e-3 (与 graph 分支同)
    """
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dims: list = None,
        dropout: float = 0.2,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h),
                nn.LayerNorm(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 1))

        self.mlp = nn.Sequential(*layers)

    def forward(self, h_cell: torch.Tensor, h_drug: torch.Tensor) -> torch.Tensor:
        x = torch.cat([h_cell, h_drug], dim=-1)
        return self.mlp(x).squeeze(-1)


# ================================================================
# 2b. 双向特征交互层 (Bi-Interaction, P3a)
# ================================================================

class BiInteractionLayer(nn.Module):
    """
    双向特征交互层 (Phase 3a).

    在交叉注意力融合之前，显式计算图分支 ↔ PT 分支的细粒度特征交互:
      - 元素级乘积 (Hadamard product) — 特征共现信号
      - 绝对差 (|h_graph - h_pt|) — 特征差异信号
      - 拼接 [h_graph, h_pt, h_product, h_diff] → 小 MLP → 门控残差输出

    交叉注意力是"软性交互"（加权求和），BiInteraction 是"硬性交互"
    （显式特征级运算），两者互补。

    用法: 替换图分支特征进入 CrossAttnFusion:
      h_graph = bi_interaction(h_graph, h_pt)
    """
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        # 自适应门控: 混合原始图特征和交互增强特征
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, h_graph: torch.Tensor, h_pt: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h_graph: [B, d] 图分支特征
            h_pt:    [B, d] 预训练分支特征 (与图分支的实体对应)
        Returns:
            h_out:   [B, d] 交互增强特征
        """
        h_prod = h_graph * h_pt                              # 元素级乘积
        h_diff = torch.abs(h_graph - h_pt)                    # 绝对差
        h_cat = torch.cat([h_graph, h_pt, h_prod, h_diff], dim=-1)
        h_new = self.net(h_cat)                               # 交互编码
        gate = torch.sigmoid(self.gate(torch.cat([h_graph, h_pt], dim=-1)))
        return gate * h_graph + (1 - gate) * h_new


# ================================================================
# 3. 双分支对比损失
# ================================================================

class DualBranchContrastiveLoss(nn.Module):
    """
    双分支对比损失.

    对同一生物实体 (细胞/药物):
      - 图分支输出是 anchor
      - PT 分支输出是 positive
      - batch 内不同实体是 negatives

    InfoNCE 公式:
      L = -log( exp(sim(z_g, z_p)/\tau) / \Sigma exp(sim(z_g, z_j)/\tau) )

    支持可学习温度 (learnable=True 时 temperature 为 nn.Parameter).
    """
    def __init__(self, temperature: float = 0.07, learnable: bool = False):
        super().__init__()
        if learnable:
            self.temperature = nn.Parameter(torch.tensor(temperature))
        else:
            self.temperature = temperature

    def forward(
        self,
        h_cell_graph: torch.Tensor,
        h_cell_pt: torch.Tensor,
        h_drug_graph: torch.Tensor,
        h_drug_pt: torch.Tensor,
    ) -> tuple:
        loss_cell = self._info_nce(h_cell_graph, h_cell_pt)
        loss_drug = self._info_nce(h_drug_graph, h_drug_pt)
        total = (loss_cell + loss_drug) / 2
        aux = {"cell_contrast": loss_cell.item(), "drug_contrast": loss_drug.item()}
        return total, aux

    def _info_nce(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        sim = z1 @ z2.T / self.temperature
        labels = torch.arange(z1.size(0), device=z1.device)
        return F.cross_entropy(sim, labels)


# ================================================================
# 3b. 监督式对比损失 (SupCon)
# ================================================================

class SupervisedContrastiveLoss(nn.Module):
    """
    监督式对比损失 (SupCon).

    将 IC50 值离散化为 K 个等频区间 (使用 batch 分位数),
    同一区间内的样本互为正样本.

    损失函数 (per-sample):
      L_i = -1/|P(i)| Σ_{p∈P(i)} log( exp(sim(z_i, z_p)/τ) / Σ_j exp(sim(z_i, z_j)/τ) )

    参考: https://arxiv.org/abs/2004.11362 (SupCon)
    """
    def __init__(self, temperature: float = 0.07, n_bins: int = 5):
        super().__init__()
        self.temperature = temperature
        self.n_bins = n_bins

    def forward(self, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: [B, d] 融合特征 (已归一化或未归一化)
            targets:  [B] IC50 真实值
        Returns:
            loss: 标量 SupCon 损失
        """
        B = features.size(0)
        device = features.device

        # 1. 等频分桶: 使用 batch 分位数确定区间边界
        #    添加微小抖动防止边界样本重复
        bin_edges = torch.quantile(
            targets.view(-1).float(),
            torch.linspace(0, 1, self.n_bins + 1, device=device),
            interpolation="nearest",
        )
        # 去重: 如果所有值相同, bin_edges 会全等, 此时无意义
        if bin_edges.unique().size(0) < 2:
            return torch.tensor(0.0, device=device)

        # 2. 分桶: bucketize 返回 [0, n_bins-1]
        bins = torch.bucketize(targets, bin_edges[1:-1])  # [B]
        bins = bins.clamp(0, self.n_bins - 1)

        # 3. 归一化特征
        z = F.normalize(features, dim=-1)  # [B, d]

        # 4. 相似度矩阵
        sim = z @ z.T / self.temperature  # [B, B]

        # 5. 构建 mask: mask[i, j] = 1 if bins[i] == bins[j] and i != j
        bin_eq = bins.unsqueeze(1) == bins.unsqueeze(0)  # [B, B]
        eye = torch.eye(B, dtype=torch.bool, device=device)
        mask = bin_eq & (~eye)  # 排除自身

        # 6. SupCon 损失
        #    L_i = -1/|P(i)| Σ_{p∈P(i)} log( exp(sim[i,p]) / Σ_j exp(sim[i,j]) )
        #    使用 logsumexp 计算分母, mask 计算分子
        logits = sim  # [B, B]

        # 分母: Σ_j exp(sim[i,j])
        log_denom = torch.logsumexp(logits, dim=-1)  # [B]

        # 分子: 对每个 positive 计算 sim[i,p] - log_denom[i]
        pos_mask = mask.float()  # [B, B]
        pos_count = pos_mask.sum(dim=-1)  # [B], 每个样本的正样本数

        # 处理没有正样本的样本 (pos_count=0 → 贡献为 0)
        pos_logits = logits * pos_mask  # [B, B]
        log_prob = pos_logits - log_denom.unsqueeze(-1)  # [B, B], log(exp(sim)/Σexp)

        # 对正样本取平均, 再对 batch 取平均
        loss = -(log_prob * pos_mask).sum(dim=-1)  # [B]
        loss = loss / pos_count.clamp(min=1)  # [B], 每个样本的正样本平均
        loss = loss.mean()

        return loss


# ================================================================
# 4. 辅助损失 (基因级)
# ================================================================

class AuxiliaryLoss(nn.Module):
    """
    辅助损失: 基因特征只参与辅助任务, 不直接用于 IC50 预测.

    组件:
      1. Gene Expression Reconstruction Loss (可选)
      2. Gene-gene Contrastive Loss (可选)
      3. Modality Alignment Loss (可选)
    """
    def __init__(
        self,
        hidden_dim: int = 256,
        n_genes: int = 5000,
        use_expr_recon: bool = False,
        use_gene_contrast: bool = False,
        n_gene_pairs: int = 10000,
    ):
        super().__init__()
        self.use_expr_recon = use_expr_recon
        self.use_gene_contrast = use_gene_contrast
        self.n_gene_pairs = n_gene_pairs

        if use_expr_recon:
            self.gene_expr_decoder = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.ReLU(),
                nn.Linear(hidden_dim * 2, n_genes),
            )

        if use_gene_contrast:
            self.gene_contrast = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        h_g: torch.Tensor,
        gene_expr: torch.Tensor = None,
        ppi_edges: torch.Tensor = None,
    ) -> tuple:
        loss = 0.0
        aux = {}

        if self.use_expr_recon and gene_expr is not None:
            expr_pred = self.gene_expr_decoder(h_g)
            loss_expr = F.mse_loss(expr_pred, gene_expr.T if gene_expr.dim() == 1 else gene_expr)
            aux["expr_recon"] = loss_expr.item()
            loss = loss + loss_expr

        if self.use_gene_contrast and ppi_edges is not None:
            z_g = F.normalize(self.gene_contrast(h_g), dim=-1)
            src, dst = ppi_edges[:, :self.n_gene_pairs]
            pos_sim = (z_g[src] * z_g[dst]).sum(dim=-1)
            loss_gene_cl = -pos_sim.mean()
            aux["gene_contrast"] = loss_gene_cl.item()
            loss = loss + loss_gene_cl * 0.1

        aux["aux_loss"] = loss.item() if isinstance(loss, torch.Tensor) else 0.0
        return loss, aux


# ================================================================
# 5. 不确定性输出头
# ================================================================

class UncertaintyHead(nn.Module):
    """
    高斯不确定性预测头 (Aleatoric Uncertainty).

    替代 IC50Predictor, 输出均值 \mu 和 log 方差 log \sigma²:
      - \mu: IC50 预测值
      - log \sigma²: 异方差不确定性

    训练损失: NLL (Negative Log-Likelihood):
      L_nll = 0.5 * (exp(-log_var) * (y - \mu)² + log_var)
    """
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dims: list = None,
        dropout: float = 0.2,
        logvar_lower: float = -10.0,
        logvar_upper: float = 5.0,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h),
                nn.LayerNorm(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h
        self.shared_encoder = nn.Sequential(*layers)

        self.mu_head = nn.Linear(prev_dim, 1)
        self.logvar_head = nn.Linear(prev_dim, 1)

        self.logvar_lower = logvar_lower
        self.logvar_upper = logvar_upper

    def forward(self, h_cell: torch.Tensor, h_drug: torch.Tensor) -> tuple:
        x = torch.cat([h_cell, h_drug], dim=-1)
        h = self.shared_encoder(x)
        mu = self.mu_head(h).squeeze(-1)
        log_var = self.logvar_head(h).squeeze(-1)
        log_var = torch.clamp(log_var, self.logvar_lower, self.logvar_upper)
        return mu, log_var

    @staticmethod
    def nll_loss(mu: torch.Tensor, log_var: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        precision = torch.exp(-log_var)
        return 0.5 * (precision * (target - mu).pow(2) + log_var).mean()

    @torch.no_grad()
    def predict(self, h_cell: torch.Tensor, h_drug: torch.Tensor) -> tuple:
        mu, log_var = self.forward(h_cell, h_drug)
        return mu, torch.sqrt(torch.exp(log_var))


# ================================================================
# 6. 双流解耦融合
# ================================================================

class DualStreamDecoupledFusion(nn.Module):
    """
    双流解耦融合 (Dual-Stream Decoupled Fusion).

    Stream A (冻结零样本分支):
      PT 嵌入 → 冻结线性投影 → h_A

    Stream B (图适应分支):
      图特征 + PT 特征 → CrossAttnFusion → h_B

    门控融合:
      h_fused = \alpha ⊙ h_A + (1-\alpha) ⊙ h_B
      \alpha = \sigma(MLP([h_A, h_B, |h_A - h_B|]))

    对齐正则化:
      L_align = ||h_B - h_A||²
    """
    def __init__(
        self,
        hidden_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.1,
        bidirectional: bool = True,
        cold_start_drug: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.fusion_out_dim = hidden_dim * 2 if bidirectional else hidden_dim

        self.stream_A_cell = nn.Linear(hidden_dim, self.fusion_out_dim)
        self.stream_A_drug = nn.Linear(hidden_dim, self.fusion_out_dim)
        for p in self.stream_A_cell.parameters():
            p.requires_grad = False
        for p in self.stream_A_drug.parameters():
            p.requires_grad = False

        self.cross_attn = CrossAttnFusion(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            bidirectional=bidirectional,
            cold_start_drug=cold_start_drug,
        )

        gate_input_dim = self.fusion_out_dim * 3
        self.gate_cell = nn.Sequential(
            nn.Linear(gate_input_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )
        self.gate_drug = nn.Sequential(
            nn.Linear(gate_input_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        h_cell_graph: torch.Tensor,
        h_drug_graph: torch.Tensor,
        h_cell_pt: torch.Tensor,
        h_drug_pt: torch.Tensor,
    ) -> tuple:
        with torch.no_grad():
            hA_cell = self.stream_A_cell(h_cell_pt)
            hA_drug = self.stream_A_drug(h_drug_pt)

        hB_cell, hB_drug, attn_aux = self.cross_attn(
            h_cell_graph, h_drug_graph, h_cell_pt, h_drug_pt,
        )

        gate_in_cell = torch.cat([hA_cell, hB_cell, torch.abs(hA_cell - hB_cell)], dim=-1)
        gate_in_drug = torch.cat([hA_drug, hB_drug, torch.abs(hA_drug - hB_drug)], dim=-1)

        alpha_cell = self.gate_cell(gate_in_cell)
        alpha_drug = self.gate_drug(gate_in_drug)

        h_cell_fused = alpha_cell * hA_cell + (1 - alpha_cell) * hB_cell
        h_drug_fused = alpha_drug * hA_drug + (1 - alpha_drug) * hB_drug

        aux = {
            **attn_aux,
            "hA_cell": hA_cell,
            "hA_drug": hA_drug,
            "hB_cell": hB_cell,
            "hB_drug": hB_drug,
            "alpha_cell": alpha_cell,
            "alpha_drug": alpha_drug,
        }

        return h_cell_fused, h_drug_fused, aux

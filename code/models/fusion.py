"""
协同进化融合层：
  - MoE 路由（双视角协同）
  - 跨图交叉注意力
  - 多尺度对比学习
  - 因果扰动约束
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MoERouter(nn.Module):
    """
    双视角 MoE 路由器。
    对每个细胞系/药物，学习驱动突变视角和易感基因视角的门控系数。
    """
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.router = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
            nn.Softmax(dim=-1),
        )

    def forward(self, h_driver, h_sus):
        """
        Args:
            h_driver: [batch, d] 驱动视角特征
            h_sus: [batch, d] 易感视角特征
        Returns:
            h_fused: [batch, d] 融合特征
            gate: [batch, 2] 门控系数
        """
        gate_input = torch.cat([h_driver, h_sus], dim=-1)
        gate = self.router(gate_input)  # [batch, 2]
        h_fused = gate[:, 0:1] * h_driver + gate[:, 1:2] * h_sus
        return h_fused, gate


class CoAttentionFusionLayer(nn.Module):
    """
    药物-细胞协同注意力。
    对每个药物-细胞对，双向注意力交互。
    """
    def __init__(self, hidden_dim: int, num_heads: int = 8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # 细胞 → 药物 注意力
        self.cell_to_drug_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True, dropout=0.1
        )
        # 药物 → 细胞 注意力
        self.drug_to_cell_attn = nn.MultiheadAttention(
            hidden_dim, num_heads, batch_first=True, dropout=0.1
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, Hc, Hd):
        """
        Args:
            Hc: [N_c, d] 细胞系特征
            Hd: [N_d, d] 药物特征
        Returns:
            Hc_new: [N_c, d] 感知药物后的细胞特征
            Hd_new: [N_d, d] 感知细胞后的药物特征
        """
        # 压缩维度避免 OOM: d → d//2 做注意力
        d = self.hidden_dim
        if Hc.size(0) * Hd.size(0) > 100000:  # 全图场景
            # 用全局池化代替全对注意力
            hd_pool = Hd.mean(dim=0, keepdim=True).expand(Hc.size(0), -1)  # [N_c, d]
            hc_pool = Hc.mean(dim=0, keepdim=True).expand(Hd.size(0), -1)  # [N_d, d]
            Hc_new = Hc + self.norm(hd_pool)
            Hd_new = Hd + self.norm(hc_pool)
        else:
            # batch 场景: 正常注意力
            Hc_exp = Hc.unsqueeze(1)
            Hd_exp = Hd.unsqueeze(0)

            Hd_attn, _ = self.cell_to_drug_attn(
                Hd_exp.expand(Hc.size(0), -1, -1),
                Hc_exp.expand(-1, Hd.size(0), -1),
                Hc_exp.expand(-1, Hd.size(0), -1),
            )
            Hc_new = Hc + self.norm(Hd_attn.mean(dim=1))

            Hc_attn, _ = self.drug_to_cell_attn(
                Hc_exp.expand(-1, Hd.size(0), -1),
                Hd_exp.expand(Hc.size(0), -1, -1),
                Hd_exp.expand(Hc.size(0), -1, -1),
            )
            Hd_new = Hd + self.norm(Hc_attn.mean(dim=0))

        return Hc_new, Hd_new


class ContrastiveLearning(nn.Module):
    """
    多尺度对比学习:
      - 跨图级: 同一细胞/药物在 driver/sus 间对齐
      - 响应级: 相似 IC50 拉近
      - 药物级: 同通路药物拉近
    """
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def info_nce(self, z1, z2, temperature=None):
        """InfoNCE 对比损失。"""
        t = temperature or self.temperature
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)

        sim = z1 @ z2.T / t  # [N, N]
        labels = torch.arange(z1.size(0), device=z1.device)
        loss = F.cross_entropy(sim, labels)
        return loss

    def forward(self, h_c_driver, h_c_sus, h_d_driver, h_d_sus,
                drug_similarity=None, ic50_values=None):
        """
        Args:
            h_c_driver: [N, d] 细胞的 driver 视角特征
            h_c_sus: [N, d] 细胞的 sus 视角特征
            h_d_driver, h_d_sus: 药物的类似特征
            ic50_values: [N] 可选，IC50 值用于响应级对比
        Returns:
            total_loss: 总对比损失
            loss_breakdown: dict 各分量
        """
        device = h_c_driver.device
        losses = {}

        # 1. 跨图级 (细胞 + 药物)
        losses['cross_graph'] = (
            self.info_nce(h_c_driver, h_c_sus) +
            self.info_nce(h_d_driver, h_d_sus)
        ) / 2

        # 2. 响应级 (如果提供了 IC50 值)
        if ic50_values is not None:
            # 将 IC50 离散化为 4 个区间
            ic50_bins = torch.bucketize(
                ic50_values,
                torch.quantile(ic50_values, torch.tensor([0.25, 0.5, 0.75], device=device))
            )
            # 同一 bin 的样本作为正对，不同 bin 为负对
            z = F.normalize(h_c_driver + h_c_sus, dim=-1)
            sim = z @ z.T / self.temperature
            mask = (ic50_bins.unsqueeze(1) == ic50_bins.unsqueeze(0)).float()
            pos = (mask * sim).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            neg = ((1 - mask) * sim).sum(dim=1) / (1 - mask).sum(dim=1).clamp(min=1)
            losses['response'] = (-pos + neg).mean()
        else:
            losses['response'] = torch.tensor(0.0, device=device)

        total_loss = losses['cross_graph'] + losses['response']
        return total_loss, losses


class CausalPerturbationPredictor(nn.Module):
    """
    因果扰动约束模块。
    显式预测药物对基因表达的扰动（Δ_gene）。
    强制模型学到 "药物→基因→细胞响应" 的因果链。
    """
    def __init__(self, hidden_dim: int, num_genes: int):
        super().__init__()
        self.num_genes = num_genes

        # 药物 → Δ_gene 预测
        self.drug_to_genome = nn.Linear(hidden_dim, num_genes)

        # 基因扰动 → IC50 预测器
        self.genome_to_response = nn.Sequential(
            nn.Linear(num_genes + hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

        # 基因级基线表达（可学习）
        self.baseline_expression = nn.Parameter(torch.zeros(num_genes))

    def forward(self, Z_d, h_c, h_g):
        """
        Args:
            Z_d: [batch, d] 药物特征
            h_c: [batch, d] 细胞特征
            h_g: [N_g, d] 基因特征（来自异构图）
        Returns:
            delta_pred: [batch, N_g] 预测的基因表达变化
            ic50_from_causal: [batch] 基于因果链的 IC50 预测
        """
        # 预测药物对每个基因的扰动
        delta_pred = self.drug_to_genome(Z_d)  # [batch, N_g]

        # 用扰动后的基因推断 IC50
        cell_expanded = h_c.unsqueeze(1).expand(-1, self.num_genes, -1)
        h_g_expanded = h_g.unsqueeze(0).expand(Z_d.size(0), -1, -1)
        gene_context = delta_pred.unsqueeze(-1) * h_g_expanded  # [batch, N_g, d]
        gene_context = gene_context.mean(dim=1)  # [batch, d]

        ic50_input = torch.cat([gene_context, h_c], dim=-1)
        ic50_from_causal = self.genome_to_response(ic50_input).squeeze(-1)

        return delta_pred, ic50_from_causal

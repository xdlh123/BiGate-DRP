"""
GSL (Graph Structure Learning) 模块
公式: A_out = α * A_fixed + (1-α) * A_learned

核心设计:
  - 对 block-diagonal 大图的 3 个 block (细胞/药物/基因) 分别做 GSL
  - 每个 block 有独立的 α 和 A_learned
  - Gumbel-Softmax 松弛实现可微的离散结构学习
  - 温度退火: 训练初期探索, 后期趋于离散
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GSLLayer(nn.Module):
    """
    单 block 的 GSL 层。

    学习一个邻接矩阵 A = α * A_fixed + (1-α) * A_learned
    其中 A_learned 通过 Gumbel-Softmax 采样实现稀疏结构学习。
    """
    def __init__(
        self,
        num_nodes: int,
        alpha_init: float = 0.7,
        tau_init: float = 1.0,
        sparsity_reg: float = 0.001,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.sparsity_reg = sparsity_reg

        self.logit_alpha = nn.Parameter(torch.tensor(
            _inverse_sigmoid(alpha_init)
        ))

        mask = 1 - torch.eye(num_nodes)
        self.edge_logits = nn.Parameter(
            torch.randn(num_nodes, num_nodes) * 0.02 * mask
        )
        self.register_buffer("mask", mask)

        self.tau = tau_init
        self.tau_min = 0.2
        self.tau_decay = 0.995

    def get_alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.logit_alpha)

    def anneal_temperature(self):
        """温度退火。"""
        self.tau = max(self.tau * self.tau_decay, self.tau_min)

    def get_gsl_adj(self, A_fixed: torch.Tensor, hard: bool = False) -> torch.Tensor:
        N = self.num_nodes
        device = A_fixed.device

        edge_logits = self.edge_logits * self.mask.to(device)

        gumbel_noise = -torch.log(
            -torch.log(torch.rand_like(edge_logits) + 1e-8) + 1e-8
        )
        A_logit_perturbed = (edge_logits + gumbel_noise) / max(self.tau, 1e-8)

        A_learned_soft = torch.sigmoid(A_logit_perturbed)

        A_learned_soft = (A_learned_soft + A_learned_soft.T) / 2

        if hard:
            A_learned = (A_learned_soft > 0.5).float()
            A_learned = A_learned_soft + (A_learned - A_learned_soft).detach()
        else:
            A_learned = A_learned_soft

        alpha = self.get_alpha()
        A_out = alpha * A_fixed + (1 - alpha) * A_learned

        A_out = A_out + torch.eye(N, device=device) * (1 - A_out.diag().detach() + 1)

        aux = {
            "alpha": alpha.item(),
            "A_learned_sparsity": (A_learned > 0.5).float().mean().item(),
            "edge_changes": (A_learned > 0.5).float().sum().item(),
        }
        return A_out, aux

    def get_sparsity_loss(self, A_fixed: torch.Tensor) -> torch.Tensor:
        return self.sparsity_reg * torch.mean(self.edge_logits ** 2)


class MultiBlockGSL(nn.Module):
    """
    多 block GSL: 对 block-diagonal 大图的每个子图独立做 GSL。
    """
    def __init__(
        self,
        N_c: int,
        N_d: int,
        N_g: int,
        alpha_init: float = 0.5,
        tau_init: float = 1.0,
        sparsity_reg: float = 0.001,
    ):
        super().__init__()
        self.gsl_cell = GSLLayer(N_c, alpha_init, tau_init, sparsity_reg)
        self.gsl_drug = GSLLayer(N_d, alpha_init, tau_init, sparsity_reg)
        self.gsl_gene = GSLLayer(N_g, alpha_init, tau_init, sparsity_reg)

    def forward(
        self,
        A_cell_fixed: torch.Tensor,
        A_drug_fixed: torch.Tensor,
        A_gene_fixed: torch.Tensor,
        hard: bool = False,
    ) -> tuple:
        A_c, aux_c = self.gsl_cell.get_gsl_adj(A_cell_fixed, hard)
        A_d, aux_d = self.gsl_drug.get_gsl_adj(A_drug_fixed, hard)
        A_g, aux_g = self.gsl_gene.get_gsl_adj(A_gene_fixed, hard)

        aux = {
            "alpha_cell": aux_c["alpha"],
            "alpha_drug": aux_d["alpha"],
            "alpha_gene": aux_g["alpha"],
            "sparsity_cell": aux_c["A_learned_sparsity"],
            "sparsity_drug": aux_d["A_learned_sparsity"],
            "sparsity_gene": aux_g["A_learned_sparsity"],
        }
        return (A_c, A_d, A_g), aux

    def get_sparsity_loss(self, A_fixed_tuple) -> torch.Tensor:
        loss = 0
        for gsl, A_fixed in zip(
            [self.gsl_cell, self.gsl_drug, self.gsl_gene],
            A_fixed_tuple
        ):
            loss = loss + gsl.get_sparsity_loss(A_fixed)
        return loss

    def anneal_temperature(self):
        for gsl in [self.gsl_cell, self.gsl_drug, self.gsl_gene]:
            gsl.anneal_temperature()


class CrossBlockGSL(nn.Module):
    """
    Phase 3c: Cross-block Graph Structure Learning.

    在细胞与药物节点之间学习双向跨块边 (cell<->drug).
    使用瓶颈投影 (bottleneck projection) + 分块 top-k 避免 O(N_c x N_d) 显存.

    核心思想:
      - 将细胞和药物特征投影到共享度量空间
      - 在投影空间中计算余弦相似度
      - 使用分块 top-k 找到每个细胞连接的 k 个药物 (以及反之)
      - 边权重 = sigmoid(余弦相似度), 梯度可以回传到投影层和 graph_init 特征

    与 within-block GSL 的区别:
      - Within-block GSL: 直接学习邻接矩阵 logits (O(N^2) 参数)
      - Cross-block GSL: 学习投影函数 + 基于特征的动态相似度 (参数高效 ~16K, 非 O(N^2))
    """

    def __init__(self, hidden_dim: int, k: int = 5, chunk_size: int = 2000):
        super().__init__()
        self.k = k
        self.chunk_size = chunk_size

        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

    def _compute_chunked_topk(
        self, h_a: torch.Tensor, h_b: torch.Tensor
    ) -> tuple:
        N_a, N_b = h_a.shape[0], h_b.shape[0]
        k = min(self.k, N_b)
        device = h_a.device

        all_rows, all_cols, all_vals = [], [], []

        for i in range(0, N_a, self.chunk_size):
            chunk_a = h_a[i:i + self.chunk_size]
            sim = chunk_a @ h_b.T

            vals, idxs = sim.topk(k, dim=1)
            vals = torch.sigmoid(vals)

            rows = torch.arange(i, i + chunk_a.shape[0], device=device)
            rows = rows.unsqueeze(1).expand(-1, k)

            all_rows.append(rows.reshape(-1))
            all_cols.append(idxs.reshape(-1))
            all_vals.append(vals.reshape(-1))

        return (torch.cat(all_rows), torch.cat(all_cols)), torch.cat(all_vals)

    def forward(
        self, h_cell: torch.Tensor, h_drug: torch.Tensor,
        offset_cell: int, offset_drug: int,
    ) -> tuple:
        h_cell_proj = F.normalize(self.proj(h_cell), dim=1)
        h_drug_proj = F.normalize(self.proj(h_drug), dim=1)

        (rows_cd, cols_cd), vals_cd = self._compute_chunked_topk(h_cell_proj, h_drug_proj)
        rows_cd = rows_cd + offset_cell
        cols_cd = cols_cd + offset_drug

        (rows_dc, cols_dc), vals_dc = self._compute_chunked_topk(h_drug_proj, h_cell_proj)
        rows_dc = rows_dc + offset_drug
        cols_dc = cols_dc + offset_cell

        edge_index = torch.stack([
            torch.cat([rows_cd, rows_dc]),
            torch.cat([cols_cd, cols_dc]),
        ])
        edge_weight = torch.cat([vals_cd, vals_dc])

        return edge_index, edge_weight


def _inverse_sigmoid(x: float) -> float:
    """sigmoid 的反函数。"""
    return -torch.log(torch.tensor(1.0 / max(x, 1e-8) - 1.0)).item()

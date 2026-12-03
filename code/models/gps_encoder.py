"""
GPS Graph Transformer — 图分支编码器

GPS = Local MPNN (GATv2) + Global Self-Attention (Transformer)
参考: Rampášek et al., "GPS: Graph Positional Encoding via Random Walk"
      但本实现采用更稳定的 Laplacian PE + GATv2

架构:
  1. 输入投影 + 节点类型嵌入 + Laplacian PE
  2. N 层 GPS Layer:
       - (可选) Local MPNN: GATv2 消息传递 (只在 block 内)
       - Global Self-Attention: 跨所有节点的 Full Attention
       - FFN
  3. 残差读出 + 输出投影
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


def laplacian_positional_encoding(adj: torch.Tensor, pe_dim: int) -> torch.Tensor:
    """
    计算 Laplacian Positional Encoding。

    Args:
        adj: [N, N] 邻接矩阵 (dense)
        pe_dim: PE 维度
    Returns:
        pe: [N, pe_dim] 位置编码
    """
    N = adj.shape[0]
    device = adj.device

    # 度矩阵
    deg = adj.sum(dim=1).clamp(min=1e-8)
    D_inv_sqrt = torch.diag(deg.pow(-0.5))

    # 归一化 Laplacian: L = I - D^{-1/2} A D^{-1/2}
    L = torch.eye(N, device=device) - D_inv_sqrt @ adj @ D_inv_sqrt

    # 特征分解
    try:
        eigvals, eigvecs = torch.linalg.eigh(L)
    except:
        # fallback: 零填充
        return torch.zeros(N, pe_dim, device=device)

    # 取最小的 k 个非零特征值对应的特征向量 (忽略第一个常数分量)
    # 如果 pe_dim >= N, 取所有
    k = min(pe_dim, N - 1)
    pe = eigvecs[:, 1:k+1]  # [N, k]

    if k < pe_dim:
        pe = F.pad(pe, (0, pe_dim - k))

    return pe


def rw_positional_encoding(adj: torch.Tensor, pe_dim: int) -> torch.Tensor:
    """
    Random Walk Positional Encoding (简化的扩散嵌入)。
    """
    N = adj.shape[0]
    device = adj.device
    deg = adj.sum(dim=1, keepdim=True).clamp(min=1e-8)
    P = adj / deg  # 转移概率矩阵

    pe_list = []
    walk = torch.eye(N, device=device)
    for _ in range(pe_dim):
        walk = walk @ P
        pe_list.append(walk.diagonal())

    return torch.stack(pe_list, dim=1)  # [N, pe_dim]


class GPSLayer(nn.Module):
    """
    单层 GPS: Local MPNN + Global Self-Attention + FFN
    """
    def __init__(self, d, num_heads=4, dropout=0.1, ffn_hidden_mult=4,
                 use_global_attn=True):
        super().__init__()
        self.num_heads = num_heads
        self.use_global_attn = use_global_attn

        # --- Local MPNN: GATv2 ---
        self.W_q_local = nn.Linear(d, d)
        self.W_k_local = nn.Linear(d, d)
        self.W_v_local = nn.Linear(d, d)
        self.a_local = nn.Parameter(torch.zeros(1, num_heads, 1))
        nn.init.xavier_uniform_(self.a_local)
        self.attn_drop_local = nn.Dropout(dropout)
        self.out_local = nn.Linear(d, d)

        # --- Global Self-Attention (可选, 关闭省掉 O(N²)) ---
        self.global_attn = nn.MultiheadAttention(
            d, num_heads, dropout=dropout, batch_first=True
        ) if use_global_attn else None

        # --- FFN ---
        self.ffn = nn.Sequential(
            nn.Linear(d, d * ffn_hidden_mult),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d * ffn_hidden_mult, d),
        )

        # --- LayerNorm ---
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d) if use_global_attn else nn.Identity()
        self.norm3 = nn.LayerNorm(d)
        self.dropout = nn.Dropout(dropout)

    def forward_local(self, x, edge_index, edge_weight, block_boundaries):
        """
        Local (intra-block) GATv2 消息传递。

        Args:
            x: [N, d]
            edge_index: [2, E] 边索引
            edge_weight: [E] 边权重
            block_boundaries: [(0, N_c), (N_c, N_c+N_d), (N_c+N_d, N)]
        Returns:
            x_out: [N, d]
        """
        N = x.shape[0]
        device = x.device
        src, dst = edge_index  # [E], [E]
        E = src.shape[0]

        if E == 0:
            return torch.zeros_like(x)

        # QKV
        q_local = self.W_q_local(x)   # [N, d]
        k_local = self.W_k_local(x)
        v_local = self.W_v_local(x)

        # GATv2: a^T LeakyReLU(W_q h_i + W_k h_j)
        # 取源节点和目标节点特征
        q_src = q_local[src]   # [E, d]
        k_dst = k_local[dst]   # [E, d]

        # 多头
        d = x.shape[-1]
        d_head = d // self.num_heads
        q_src = q_src.view(-1, self.num_heads, d_head)   # [E, H, dh]
        k_dst = k_dst.view(-1, self.num_heads, d_head)   # [E, H, dh]

        # GATv2 得分: a^T LeakyReLU(W_q_src + W_k_dst)
        gate = F.leaky_relu(q_src + k_dst)               # [E, H, dh]
        attn = (gate * self.a_local).sum(dim=-1)          # [E, H]

        # 边权重先验注入
        if edge_weight is not None:
            # 安全保护: 确保 edge_weight 为正数后再取 log
            safe_weight = edge_weight.clamp(min=1e-8)
            attn = attn + safe_weight.unsqueeze(-1).log() * 0.1

        # Per-destination softmax (在 block 内部做, 向量化)
        # 之前 Python 嵌套循环 O(E × N_block) 每次启动 CUDA kernel 开销巨大
        # 使用 index_add_ 向量化 O(E + N_block) 每个 block, 消除 5000+ 次小 kernel 启动
        attn_out = torch.zeros(E, self.num_heads, device=device)
        if E > 0:
            for bi, (start, end) in enumerate(block_boundaries):
                mask = (dst >= start) & (dst < end)
                blk_idx = torch.where(mask)[0]
                e_count = blk_idx.shape[0]
                if e_count == 0:
                    continue

                a_blk = attn[blk_idx]        # [E_b, H] — block 内边的注意力分数
                dst_blk = dst[blk_idx]       # [E_b]     — 目标节点全局编号
                dst_local = dst_blk - start   # [E_b]     — block 内节点编号 [0, N_block)
                n_block = end - start

                # 安全断言: 确保索引在有效范围内
                dst_local_min = dst_local.min().item()
                dst_local_max = dst_local.max().item()
                assert dst_local_min >= 0 and dst_local_max < n_block, \
                    f"block[{bi}]({start},{end}): dst_local range [{dst_local_min},{dst_local_max}], n_block={n_block}"

                # 数值稳定性: 减去 block 内全局最大值
                a_max = a_blk.max(dim=0, keepdim=True)[0]  # [1, H]
                a_exp = (a_blk - a_max).exp()               # [E_b, H]

                # 向量化 per-destination sum: 一次 index_add 代替 N_block 次循环
                dest_sum = torch.zeros(n_block, self.num_heads, device=device)
                dest_sum.index_add_(0, dst_local, a_exp)    # [N_block, H]
                # 归一化: 每条边的 a_exp / 目标节点的总 a_exp
                attn_norm = a_exp / (dest_sum[dst_local] + 1e-8)  # [E_b, H]
                attn_out[blk_idx] = attn_norm

        # 消息聚合
        v = v_local[src].view(E, self.num_heads, d_head)  # [E, H, dh]
        msg = v * attn_out.unsqueeze(-1)                    # [E, H, dh]

        # index_add 到目标节点
        out = torch.zeros(N, self.num_heads, d_head, device=device)
        out.index_add_(0, dst, msg)
        out = out.reshape(N, -1)  # [N, d]

        return self.out_local(out)

    def forward(self, x, pe, edge_index, edge_weight, block_boundaries):
        """
        Args:
            x: [N, d] 节点特征
            pe: [N, d] 位置编码
        Returns:
            x: [N, d] 更新后的节点特征
        """
        # --- Branch 1: Local MPNN (block 内) ---
        x_local = self.forward_local(x, edge_index, edge_weight, block_boundaries)
        x = self.norm1(x + self.dropout(x_local))

        # --- Branch 2: Global Self-Attention (可选) ---
        if self.use_global_attn:
            x_pe = x + pe
            x_global, _ = self.global_attn(x_pe, x_pe, x)
            x = self.norm2(x + self.dropout(x_global))

        # --- FFN ---
        x = self.norm3(x + self.dropout(self.ffn(x)))

        return x


class GPSEncoder(nn.Module):
    """
    GPS Graph Transformer 编码器 (完整模型)。
    block-diagonal 大图 → 多层 GPS → 节点嵌入
    """
    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1,
        pe_dim: int = 16,
        use_type_embed: bool = True,
        ffn_hidden_mult: int = 4,
        use_global_attn: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.pe_dim = pe_dim
        self.use_type_embed = use_type_embed

        # 节点类型嵌入 (cell=0, drug=1, gene=2)
        if use_type_embed:
            self.type_embed = nn.Embedding(3, hidden_dim)
        else:
            self.type_embed = None

        # PE 投影
        self.pe_proj = nn.Linear(pe_dim, hidden_dim) if pe_dim > 0 else None

        # 边 Dropout (训练时随机丢弃边, 压制过拟合)
        self.edge_dropout_rate = 0.0

        # GPS 层
        self.layers = nn.ModuleList([
            GPSLayer(hidden_dim, num_heads, dropout, ffn_hidden_mult,
                     use_global_attn=use_global_attn)
            for _ in range(num_layers)
        ])

        # 层间残差权重 (可学习, 缓解过平滑)
        self.skip_weights = nn.Parameter(torch.ones(num_layers + 1) / (num_layers + 1))

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x_init: torch.Tensor,
        node_types: torch.Tensor,
        A: torch.Tensor = None,
        pe: torch.Tensor = None,
        edge_index: torch.Tensor = None,
        edge_weight: torch.Tensor = None,
    ):
        """
        Args:
            x_init: [N, d] 初始节点特征
            node_types: [N] 节点类型 (0=cell, 1=drug, 2=gene)
            A: [N, N] 邻接矩阵 (当 edge_index 为 None 时使用)
            pe: [N, pe_dim] 预计算的 Laplacian PE
            edge_index: [2, E] 预计算的边索引 (跳过 dense_to_sparse)
            edge_weight: [E] 预计算的边权重
        Returns:
            h_out: [N, d] 编码后的节点嵌入
        """
        N = x_init.shape[0]
        device = x_init.device

        # --- 1. 节点特征初始化 ---
        if self.type_embed is not None:
            x = x_init + self.type_embed(node_types)
        else:
            x = x_init

        # --- 2. 位置编码 ---
        if self.pe_proj is not None:
            if pe is not None:
                pe = self.pe_proj(pe.to(device))
            else:
                pe = laplacian_positional_encoding(A.detach(), self.pe_dim)
                pe = self.pe_proj(pe.to(device))
        else:
            pe = torch.zeros(N, self.hidden_dim, device=device)

        # --- 3. 边索引 (使用缓存或从 A 转换) ---
        if edge_index is not None and edge_weight is not None:
            # 使用预计算的稀疏格式 (来自 GSL 缓存, 跳过 dense_to_sparse)
            _edge_index = edge_index.to(device)
            _edge_weight = edge_weight.to(device)
        elif A is not None:
            _edge_index, _edge_weight = dense_to_sparse(A)
            _edge_weight = torch.nan_to_num(_edge_weight, nan=1e-8, posinf=1.0, neginf=0.0).clamp(min=0.0)
        else:
            raise ValueError("GPSEncoder: either A or (edge_index, edge_weight) must be provided")

        # block boundaries
        block_boundaries = _get_block_boundaries(node_types)

        # --- 4. 边 Dropout (训练时随机丢弃边, 压制过拟合) ---
        if self.training and self.edge_dropout_rate > 0.0 and _edge_index.shape[1] > 0:
            keep_prob = 1.0 - self.edge_dropout_rate
            n_edges = _edge_index.shape[1]
            keep_mask = torch.rand(n_edges, device=device) < keep_prob
            _edge_index = _edge_index[:, keep_mask]
            _edge_weight = _edge_weight[keep_mask]

        # --- 5. 多层 GPS ---
        all_outs = [x]
        for layer in self.layers:
            x = layer(x, pe, _edge_index, _edge_weight, block_boundaries)
            all_outs.append(x)

        # --- 5. 可学习残差读出 ---
        skip_weights = F.softmax(self.skip_weights, dim=0)
        x_out = sum(w * h for w, h in zip(skip_weights, all_outs))

        return self.norm(x_out)

    def split_output(self, H, N_c, N_d):
        """将大图输出拆成细胞/药物/基因 3 部分。"""
        return (
            H[:N_c],
            H[N_c:N_c+N_d],
            H[N_c+N_d:],
        )


def dense_to_sparse(A: torch.Tensor, threshold: float = 1e-6):
    """稠密邻接矩阵 → (edge_index, edge_weight)。"""
    device = A.device
    mask = A > threshold
    rows, cols = mask.nonzero(as_tuple=True)
    if len(rows) == 0:
        return torch.zeros(2, 0, device=device, dtype=torch.long), torch.zeros(0, device=device)
    edge_index = torch.stack([rows, cols], dim=0)
    edge_weight = A[rows, cols]
    return edge_index, edge_weight


def _get_block_boundaries(node_types: torch.Tensor):
    """从 node_type 序列推导 block 边界。"""
    boundaries = []
    current_type = node_types[0].item()
    start = 0
    for i in range(1, len(node_types)):
        if node_types[i].item() != current_type:
            boundaries.append((start, i))
            current_type = node_types[i].item()
            start = i
    boundaries.append((start, len(node_types)))
    return boundaries

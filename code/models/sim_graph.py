"""
构建细胞-细胞、药物-药物、基因-基因 3种相似图 + 合并为 Block-Diagonal 大图

架构:
  1. 分别计算3个子图的相似度矩阵
  2. kNN 稀疏化 + 对称归一化
  3. 合并为 block-diagonal 大图 (N_total × N_total)
"""
import torch
import torch.nn as nn
import numpy as np
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics.pairwise import cosine_similarity, pairwise_distances
import torch.nn.functional as F


def build_cell_sim_graph(
    omics_feats: dict,
    gene_feats: torch.Tensor = None,
    method: str = "omics",
    k: int = 30,
    metric: str = "cosine",
    thresh: float = 0.3,
) -> np.ndarray:
    """
    构建细胞-细胞相似图。

    Args:
        omics_feats: {"transcriptomics": [N_cells, d], "proteomics": ..., ...}
        gene_feats: [N_cells, N_genes] 表达矩阵 (用于 transcriptomics 模式)
        method: "transcriptomics" — 只用转录组
                "omics"         — 综合多组学 (各模态平均)
        k: kNN 邻居数
        metric: 相似度度量
        thresh: 边权重过滤阈值
    Returns:
        adj_cell: [N_cells, N_cells] 稀疏相似图
    """
    if method == "transcriptomics" and "transcriptomics" in omics_feats:
        X = omics_feats["transcriptomics"]
    elif method == "omics":
        # 综合多组学: 各模态编码后取平均
        feats = [f for f in omics_feats.values()]
        # 不同模态基因数可能不同 — 维度相同则平均, 否则拼接
        shapes = set(f.shape[1] for f in feats if f.ndim >= 2)
        if len(shapes) == 0:
            raise ValueError(f"所有组学数据维度异常: {[f.shape for f in feats]}")
        if len(shapes) == 1:
            X = np.mean(feats, axis=0)
        else:
            # 维度不同 → 沿特征维拼接
            X = np.concatenate(feats, axis=1)
    else:
        raise ValueError(f"Unknown cell_sim_method: {method}")

    N = X.shape[0]
    return _build_sim_graph(X, N, k, metric, thresh)


def build_drug_sim_graph(
    fingerprints: dict,
    method: str = "morgan",
    k: int = 15,
    metric: str = "tanimoto",
    thresh: float = 0.3,
) -> np.ndarray:
    """
    构建药物-药物相似图。
    默认用 Morgan 指纹的 Tanimoto 相似度，这是药物化学的标准做法。

    Args:
        fingerprints: {"morgan": [N_drugs, 2048], "maccs": [...], ...}
        method: "morgan"   — Morgan 指纹 Tanimoto
                "ensemble" — 综合多种指纹
        k: kNN 邻居数
        metric: 相似度度量
        thresh: 边权重过滤阈值
    Returns:
        adj_drug: [N_drugs, N_drugs]
    """
    if method == "morgan":
        fp = fingerprints["morgan"]
    elif method == "ensemble":
        all_fp = []
        for name, fp_arr in fingerprints.items():
            fp_arr = np.asarray(fp_arr, dtype=np.float32)
            # L2 归一化
            fp_arr = fp_arr / (np.linalg.norm(fp_arr, axis=1, keepdims=True) + 1e-8)
            all_fp.append(fp_arr)
        # 简单拼接后降维或用平均
        fp = np.concatenate(all_fp, axis=1)
    else:
        fp = fingerprints.get(method, fingerprints["morgan"])
        fp = np.asarray(fp, dtype=np.float32)

    # 对二进制指纹使用 Tanimoto，否则用 cosine
    if metric == "tanimoto":
        # Tanimoto = intersection / union for binary vectors
        fp_bin = (fp > 0.5).astype(np.float32)
        dot = fp_bin @ fp_bin.T
        norms = fp_bin.sum(axis=1, keepdims=True)
        sim = dot / (norms + norms.T - dot + 1e-8)
    elif metric == "cosine":
        sim = cosine_similarity(fp)
    else:
        sim = cosine_similarity(fp)

    N = sim.shape[0]
    return _sparsify_graph(sim, N, k, thresh)


def build_gene_sim_graph(
    gene_embeds: torch.Tensor = None,
    ppi_adj: np.ndarray = None,
    method: str = "esm",
    k: int = 20,
    metric: str = "cosine",
    thresh: float = 0.3,
) -> np.ndarray:
    """
    构建基因-基因相似图。

    Args:
        gene_embeds: [N_genes, d] ESM 嵌入 (或 mock 嵌入)
        ppi_adj: [N_genes, N_genes] 已有 PPI 网络 (fallback)
        method: "esm"  — ESM 嵌入 cosine 相似
                "ppi"  — 直接用已有 PPI (从旧 adj_gg)
        k: kNN 邻居数
        metric: 相似度度量
        thresh: 过滤阈值
    Returns:
        adj_gene: [N_genes, N_genes]
    """
    if method == "ppi" and ppi_adj is not None:
        return ppi_adj
    elif method == "esm" and gene_embeds is not None:
        X = gene_embeds.cpu().numpy() if torch.is_tensor(gene_embeds) else gene_embeds
        N = X.shape[0]
        return _build_sim_graph(X, N, k, metric, thresh)
    else:
        raise ValueError(f"gene_sim_method={method} requires gene_embeds or ppi_adj")


def merge_block_diagonal(
    adj_cell: np.ndarray,
    adj_drug: np.ndarray,
    adj_gene: np.ndarray,
    normalize: str = "sym",
) -> np.ndarray:
    """
    将 3 个子图合并为 block-diagonal 大图。
    节点顺序: [cell_0..cell_Nc, drug_0..drug_Nd, gene_0..gene_Ng]

    Args:
        adj_cell: [N_c, N_c]
        adj_drug: [N_d, N_d]
        adj_gene: [N_g, N_g]
        normalize: "sym" — 对称归一化 | "none" — 不归一化
    Returns:
        A_big: [N_c+N_d+N_g, N_c+N_d+N_g]
    """
    N_c, N_d, N_g = adj_cell.shape[0], adj_drug.shape[0], adj_gene.shape[0]
    N_total = N_c + N_d + N_g

    A = np.zeros((N_total, N_total), dtype=np.float32)
    A[:N_c, :N_c] = adj_cell
    A[N_c:N_c+N_d, N_c:N_c+N_d] = adj_drug
    A[N_c+N_d:, N_c+N_d:] = adj_gene

    if normalize == "sym":
        deg = np.maximum(A.sum(axis=1), 1e-8)
        deg_sqrt = np.power(deg, -0.5)
        A = A * deg_sqrt[np.newaxis, :] * deg_sqrt[:, np.newaxis]

    return A


# ============ 内部工具 ============

def _build_sim_graph(X: np.ndarray, N: int, k: int, metric: str, thresh: float) -> np.ndarray:
    """通用相似图构建: 用 kNN 稀疏化。"""
    if metric == "pearson":
        X_centered = X - X.mean(axis=1, keepdims=True)
        sim = cosine_similarity(X_centered)
    elif metric == "cosine":
        sim = cosine_similarity(X)
    else:
        sim = cosine_similarity(X)

    return _sparsify_graph(sim, N, k, thresh)


def _sparsify_graph(sim: np.ndarray, N: int, k: int, thresh: float) -> np.ndarray:
    """kNN + 阈值过滤 稀疏化相似图。"""
    # 清洗 NaN/Inf — 全零行余弦相似度为 0/0 = NaN
    sim = np.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0)

    # kNN 选择邻居
    knn = kneighbors_graph(sim, n_neighbors=min(k, N - 1), mode="connectivity",
                           include_self=False)
    knn_mask = knn.toarray().astype(bool)

    # 对称化
    knn_mask = knn_mask | knn_mask.T

    adj = sim * knn_mask.astype(float)

    # 确保对称
    adj = (adj + adj.T) / 2

    # 阈值过滤
    adj[adj < thresh] = 0.0

    # 自环 (GNN需要)
    adj[np.arange(N), np.arange(N)] = 1.0

    return adj


def to_edge_index(adj: np.ndarray, threshold: float = 1e-6) -> tuple:
    """稠密邻接矩阵 → edge_index [2, E] + edge_weight [E]"""
    if torch.is_tensor(adj):
        adj = adj.cpu().numpy()
    rows, cols = np.where(adj > threshold)
    edge_weight = adj[rows, cols]
    return torch.LongTensor(np.stack([rows, cols])), torch.FloatTensor(edge_weight)


def to_sparse_tensor(adj: np.ndarray) -> torch.Tensor:
    """稠密 → [N, N] 稀疏张量 (COO)"""
    edge_index, edge_weight = to_edge_index(adj)
    N = adj.shape[0]
    return torch.sparse_coo_tensor(edge_index, edge_weight, (N, N))


class BlockDiagonalGraph(nn.Module):
    """
    Block-Diagonal 大图容器。
    管理 3 个子图的合并、拆分、索引映射。
    """
    def __init__(
        self,
        adj_cell: torch.Tensor,   # [N_c, N_c]
        adj_drug: torch.Tensor,   # [N_d, N_d]
        adj_gene: torch.Tensor,   # [N_g, N_g]
    ):
        super().__init__()
        self.N_c = adj_cell.shape[0]
        self.N_d = adj_drug.shape[0]
        self.N_g = adj_gene.shape[0]
        self.N_total = self.N_c + self.N_d + self.N_g

        # 注册为 buffer (不参与梯度)
        self.register_buffer("adj_cell_fixed", adj_cell)
        self.register_buffer("adj_drug_fixed", adj_drug)
        self.register_buffer("adj_gene_fixed", adj_gene)

        # 节点类型索引
        self.register_buffer(
            "node_type",
            torch.cat([
                torch.zeros(self.N_c, dtype=torch.long),
                torch.ones(self.N_d, dtype=torch.long),
                torch.full((self.N_g,), 2, dtype=torch.long),
            ]),
        )

    def get_block(self, name: str) -> torch.Tensor:
        if name == "cell":
            return self.adj_cell_fixed
        elif name == "drug":
            return self.adj_drug_fixed
        elif name == "gene":
            return self.adj_gene_fixed
        raise ValueError(f"Unknown block: {name}")

    def merge(self, adj_cell=None, adj_drug=None, adj_gene=None) -> torch.Tensor:
        """合并 3 个 (可能经 GSL 处理后的) 子图为 block-diagonal 大图。"""
        ac = adj_cell if adj_cell is not None else self.adj_cell_fixed
        ad = adj_drug if adj_drug is not None else self.adj_drug_fixed
        ag = adj_gene if adj_gene is not None else self.adj_gene_fixed

        A = torch.zeros(self.N_total, self.N_total, device=ac.device)
        A[:self.N_c, :self.N_c] = ac
        A[self.N_c:self.N_c+self.N_d, self.N_c:self.N_c+self.N_d] = ad
        A[self.N_c+self.N_d:, self.N_c+self.N_d:] = ag
        return A

    def split(self, H: torch.Tensor) -> tuple:
        """将大图特征拆回 3 个子图。"""
        return (
            H[:self.N_c],
            H[self.N_c:self.N_c+self.N_d],
            H[self.N_c+self.N_d:],
        )

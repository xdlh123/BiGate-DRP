"""
预处理: 构建 3 个相似图 (细胞/药物/基因) + Block-Diagonal 合并
输出: data/raw/cell_sim.npy, drug_sim.npy, gene_sim.npy, A_big.npy
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from config import DATA_RAW_DIR, FINGERPRINT_FILES, FINGERPRINT_DIMS, MODEL_CONFIG
from data.loader import load_csv_matrix, load_npy_matrix
from models.sim_graph import (
    build_cell_sim_graph,
    build_drug_sim_graph,
    build_gene_sim_graph,
    merge_block_diagonal,
)


def load_all_omics() -> dict:
    """加载 driver + sus 双视角组学数据。"""
    omics = {}
    for perspective in ["driver", "susceptibility"]:
        prefix = "driver" if perspective == "driver" else "cpv"
        omics[perspective] = {
            "transcriptomics": load_csv_matrix(DATA_RAW_DIR / f"{prefix}_transcriptomics.csv"),
            "proteomics":      load_csv_matrix(DATA_RAW_DIR / f"{prefix}_proteomics.csv"),
            "methylation":     load_csv_matrix(DATA_RAW_DIR / f"{prefix}_methylation.csv"),
            "crispr":          load_csv_matrix(DATA_RAW_DIR / f"{prefix}_crisprcas9.csv"),
        }
    return omics


def load_all_fingerprints() -> dict:
    """加载 10 种药物指纹。"""
    fps = {}
    for name, path in FINGERPRINT_FILES.items():
        fps[name] = load_npy_matrix(path).astype(np.float32)
    return fps


def load_gene_embeds() -> np.ndarray:
    """加载基因嵌入 (先用 mock 随机嵌入，后续替换为 ESM-2)。"""
    n_genes = load_npy_matrix(DATA_RAW_DIR / "driver_genes.npy").shape[0]
    # mock: 随机 256 维嵌入
    rng = np.random.RandomState(42)
    gene_embeds = rng.randn(n_genes, 256).astype(np.float32)
    gene_embeds = gene_embeds / (np.linalg.norm(gene_embeds, axis=1, keepdims=True) + 1e-8)
    return gene_embeds


def load_ppi_adj() -> np.ndarray:
    """加载已有 PPI 邻接矩阵。"""
    return load_npy_matrix(DATA_RAW_DIR / "adj_gg_driver.npy").astype(np.float32)


def main():
    print("=" * 60)
    print("构建 3 相似图 (细胞/药物/基因) + Block-Diagonal 合并")
    print("=" * 60)

    cfg = MODEL_CONFIG["graph"]

    # 1. 细胞相似图
    print("\n[1/4] 构建细胞-细胞相似图...")
    omics = load_all_omics()
    # driver + sus 拼接 (或选其一)
    # 这里用 driver 视角，后续可做消融
    cell_feats = omics["driver"]
    adj_cell = build_cell_sim_graph(
        cell_feats,
        method=cfg["cell_sim_method"],
        k=cfg["k_cell"],
        metric=cfg["sim_metric"],
        thresh=cfg["topk_thresh"],
    )
    np.save(DATA_RAW_DIR / "cell_sim.npy", adj_cell)
    print(f"  细胞图: {adj_cell.shape}, 边数={np.count_nonzero(adj_cell)}")

    # 2. 药物相似图
    print("\n[2/4] 构建药物-药物相似图...")
    fingerprints = load_all_fingerprints()
    adj_drug = build_drug_sim_graph(
        fingerprints,
        method=cfg["drug_sim_method"],
        k=cfg["k_drug"],
        thresh=cfg["topk_thresh"],
    )
    np.save(DATA_RAW_DIR / "drug_sim.npy", adj_drug)
    print(f"  药物图: {adj_drug.shape}, 边数={np.count_nonzero(adj_drug)}")

    # 3. 基因相似图
    print("\n[3/4] 构建基因-基因相似图...")
    if cfg["gene_sim_method"] == "ppi":
        adj_gene = load_ppi_adj()
    else:
        gene_embeds = load_gene_embeds()
        adj_gene = build_gene_sim_graph(
            torch.from_numpy(gene_embeds),
            method=cfg["gene_sim_method"],
            k=cfg["k_gene"],
            metric="cosine",
            thresh=cfg["topk_thresh"],
        )
    np.save(DATA_RAW_DIR / "gene_sim.npy", adj_gene)
    print(f"  基因图: {adj_gene.shape}, 边数={np.count_nonzero(adj_gene)}")

    # 4. 合并为 Block-Diagonal 大图
    print("\n[4/4] 合并为 Block-Diagonal 大图...")
    A_big = merge_block_diagonal(adj_cell, adj_drug, adj_gene, normalize="sym")
    np.save(DATA_RAW_DIR / "A_big.npy", A_big)
    print(f"  大图: {A_big.shape}, 总边数={np.count_nonzero(A_big)}")

    print("\n完成! 输出文件:")
    for f in ["cell_sim.npy", "drug_sim.npy", "gene_sim.npy", "A_big.npy"]:
        print(f"  {DATA_RAW_DIR / f}")


if __name__ == "__main__":
    main()

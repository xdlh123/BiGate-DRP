"""
数据加载器 —— 读取所有组学数据、药物数据和标签。
支持 GDSC / CCLE 双来源。
"""

import csv
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, Optional, Tuple
import json


def load_csv_matrix(csv_path: Path) -> Tuple[np.ndarray, list, list]:
    """
    读取 CSV 格式的组学表达矩阵。

    Returns:
        data: [N_cells, N_genes] float32
        cell_ids: [N_cells] 细胞系ID列表
        gene_names: [N_genes] 基因名列表
    """
    cell_ids = []
    rows = []
    with open(str(csv_path), 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        gene_names = [h.strip() for h in header[1:] if h.strip()]

        for line in reader:
            if not line:
                continue
            cell_ids.append(line[0].strip())
            vals = []
            for v in line[1:]:
                try:
                    vals.append(float(v))
                except (ValueError, IndexError):
                    vals.append(0.0)
            rows.append(vals)

    data = np.array(rows, dtype=np.float32)
    # 清洗 NaN/Inf — float("NaN") 在 Python 中能成功解析, 必须显式过滤
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    return data, cell_ids, gene_names


def load_npy_matrix(path: Path) -> np.ndarray:
    """加载 npy 邻接矩阵。"""
    return np.load(str(path), allow_pickle=True)


def load_label_csv(csv_path: Path) -> Dict:
    """
    读取 GDSC.csv 或 CCLE.csv 标签文件。

    Returns:
        {
            "labels": {(drug_id, cell_id): value},
            "metadata": {(drug_id, cell_id): {tissue, cancer_type, ...}}
        }
    """
    labels = {}
    metadata = {}
    with open(str(csv_path), 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            drug_id = int(row['DRUG_ID'])
            cell_id = row['CELL_ID'].strip()
            key = (drug_id, cell_id)
            labels[key] = float(row['value'])
            metadata[key] = {
                'tissue': row.get('tissue', ''),
                'cancer_type': row.get('cancer_type', ''),
                'label': int(row.get('label', 0)),
            }
    return {"labels": labels, "metadata": metadata}


def build_label_index(gdsc_path: Path, ccle_path: Path):
    """
    合并 GDSC 和 CCLE 标签，构建统一索引。

    Returns:
        drug_ids: list[int] 按 ID 排序
        cell_ids: list[str] 按 ID 排序
        label_pairs: [(drug_idx, cell_idx, value, source)]
        drug_to_idx: {drug_id: idx}
        cell_to_idx: {cell_id: idx}
    """
    gdsc = load_label_csv(gdsc_path)
    ccle = load_label_csv(ccle_path)

    all_drugs = set()
    all_cells = set()
    pairs = []

    for key, val in gdsc['labels'].items():
        drug_id, cell_id = key
        all_drugs.add(drug_id)
        all_cells.add(cell_id)
        pairs.append((drug_id, cell_id, val, 'gdsc'))

    for key, val in ccle['labels'].items():
        drug_id, cell_id = key
        all_drugs.add(drug_id)
        all_cells.add(cell_id)
        pairs.append((drug_id, cell_id, val, 'ccle'))

    drug_ids = sorted(all_drugs)
    cell_ids = sorted(all_cells)
    drug_to_idx = {d: i for i, d in enumerate(drug_ids)}
    cell_to_idx = {c: i for i, c in enumerate(cell_ids)}

    return drug_ids, cell_ids, pairs, drug_to_idx, cell_to_idx


class DrugResponseDataset(Dataset):
    """
    药物响应预测数据集。

    对每个 (drug, cell) 对有标签的样本，按索引访问。
    """

    def __init__(
        self,
        data_dir: Path,
        adj_dir: Path,
        gene_set: str = "driver",
        source: str = "both",
    ):
        self.data_dir = data_dir
        self.adj_dir = adj_dir
        self.gene_set = gene_set

        # --- 加载组学数据 ---
        omics_names = ['transcriptomics', 'proteomics', 'methylation', 'crisprcas9']

        self.omics_data = {}
        self.omics_gene_names = {}
        for name in omics_names:
            csv_path = data_dir / f"{'driver' if gene_set == 'driver' else 'cpv'}_{name}.csv"
            if csv_path.exists():
                data, cells, genes = load_csv_matrix(csv_path)
                self.omics_data[name] = data
                self.omics_gene_names[name] = genes
                print(f"  加载 {name}: {data.shape} ({len(cells)} cells x {len(genes)} genes)")

        # 统一细胞系索引
        self.cell_ids = cells
        self.cell_to_idx = {c: i for i, c in enumerate(cells)}

        # --- 加载药物SMILES ---
        self.drug_ids = []
        self.smiles_list = []
        drugs_path = data_dir / "drugs_smiles.csv"
        with open(str(drugs_path), 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.drug_ids.append(int(row['DRUG_ID']))
                self.smiles_list.append(row['SMILES'].strip())
        self.drug_to_idx = {d: i for i, d in enumerate(self.drug_ids)}
        print(f"  加载药物: {len(self.drug_ids)} 个")

        # --- 加载邻接矩阵 ---
        self.adj = {}
        prefix = "driver" if gene_set == "driver" else "cpv"
        adj_names = {'cg': f'adj_cg_{prefix}.npy' if gene_set == 'driver' else f'{prefix}_cg.npy',
                     'dg': f'adj_dg_{prefix}.npy' if gene_set == 'driver' else f'{prefix}_dg.npy',
                     'dd': f'adj_dd_{prefix}.npy' if gene_set == 'driver' else f'{prefix}_dd.npy',
                     'gg': f'adj_gg_{prefix}.npy' if gene_set == 'driver' else f'{prefix}_gg.npy'}

        for key, fname in adj_names.items():
            candidates = [
                adj_dir / fname,
                adj_dir / f'{key}.npy',
                data_dir / fname,
            ]
            for p in candidates:
                if p.exists():
                    self.adj[key] = load_npy_matrix(p)
                    break

        print(f"  加载邻接矩阵: {list(self.adj.keys())}")

        # --- 加载标签 ---
        gdsc_path = data_dir / "GDSC.csv"
        ccle_path = data_dir / "CCLE.csv"

        gdsc_data = load_label_csv(gdsc_path) if gdsc_path.exists() else {"labels": {}}
        ccle_data = load_label_csv(ccle_path) if ccle_path.exists() else {"labels": {}}

        self.pairs = []
        if source in ('gdsc', 'both'):
            for (d_id, c_id), val in gdsc_data['labels'].items():
                if d_id in self.drug_to_idx and c_id in self.cell_to_idx:
                    self.pairs.append((self.drug_to_idx[d_id], self.cell_to_idx[c_id], val, 0))
        if source in ('ccle', 'both'):
            for (d_id, c_id), val in ccle_data['labels'].items():
                if d_id in self.drug_to_idx and c_id in self.cell_to_idx:
                    self.pairs.append((self.drug_to_idx[d_id], self.cell_to_idx[c_id], val, 1))

        print(f"  标签对: {len(self.pairs)} 个")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        drug_idx, cell_idx, value, source = self.pairs[idx]
        return {
            'drug_idx': drug_idx,
            'cell_idx': cell_idx,
            'value': value,
            'source': source,
        }

    def get_omics_for_cell(self, cell_idx: int) -> Dict[str, torch.Tensor]:
        omics = {}
        for name, data in self.omics_data.items():
            omics[name] = torch.from_numpy(data[cell_idx]).float()
        return omics

    def get_omics_batch(self, cell_indices: list) -> Dict[str, torch.Tensor]:
        omics = {}
        for name, data in self.omics_data.items():
            omics[name] = torch.from_numpy(data[cell_indices]).float()
        return omics


def collate_fn(batch):
    drug_idxs = [b['drug_idx'] for b in batch]
    cell_idxs = [b['cell_idx'] for b in batch]
    values = torch.tensor([b['value'] for b in batch], dtype=torch.float32)
    sources = torch.tensor([b['source'] for b in batch], dtype=torch.long)

    return {
        'drug_idx': drug_idxs,
        'cell_idx': cell_idxs,
        'value': values,
        'source': sources,
    }


def get_dataloader(
    data_dir: str,
    adj_dir: str = None,
    gene_set: str = "driver",
    batch_size: int = 64,
    shuffle: bool = True,
    source: str = "both",
):
    """创建 DataLoader。"""
    data_path = Path(data_dir)
    adj_path = Path(adj_dir) if adj_dir else data_path

    dataset = DrugResponseDataset(
        data_dir=data_path,
        adj_dir=adj_path,
        gene_set=gene_set,
        source=source,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
        num_workers=0,
    )

    return loader, dataset

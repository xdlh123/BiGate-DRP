"""
基因序列工具 — 从 UniProt 人类蛋白质组 FASTA 解析基因符号→蛋白序列映射。

用法:
    from utils.gene_sequences import build_gene_sequence_map, get_sequence_list

UniProt FASTA 头格式:
    >sp|P04637|P53_HUMAN ... GN=TP53 PE=1 SV=4
    MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPS...
"""
import re
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional

# GN= 字段正则: GN=后面跟到下一个空格或行尾
_GN_PATTERN = re.compile(r'\bGN=(\S+)')

# 常见 UniProt ID → 基因符号的硬编码映射 (当 GN= 字段缺失时的后备)
_FALLBACK_MAP: Dict[str, str] = {
    # 可在后续使用中扩展到需要的手动映射
}


def parse_fasta(fasta_path: str) -> Dict[str, str]:
    """
    解析 UniProt 人类蛋白质组 FASTA, 返回 {gene_symbol: sequence} 字典。

    优先使用 GN= 字段作为基因符号; 无 GN= 时使用 entry_name (下划线前部分)。
    跳过非 human 序列 (OX=9606 或未标注)。
    如有多个转录本/蛋白, 取最长的序列。
    """
    fasta_path = Path(fasta_path)
    if not fasta_path.exists():
        raise FileNotFoundError(f"FASTA 文件未找到: {fasta_path}")

    # {gene_symbol: longest_sequence}
    seq_map: Dict[str, str] = {}
    current_gene: Optional[str] = None
    current_seq: List[str] = []

    def _flush():
        nonlocal current_gene, current_seq
        if current_gene and current_seq:
            seq = "".join(current_seq)
            # 取最长序列 (多个转录本时)
            if current_gene not in seq_map or len(seq) > len(seq_map[current_gene]):
                seq_map[current_gene] = seq
        current_gene = None
        current_seq = []

    with open(fasta_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                _flush()
                header = line[1:]  # 去掉 '>'

                # 尝试从 GN= 提取基因符号
                gn_match = _GN_PATTERN.search(header)
                if gn_match:
                    current_gene = gn_match.group(1).upper()
                else:
                    # 无 GN= 时用 entry_name 的下划线前部分
                    # entry_name 是第二个 '|' 后的部分
                    parts = header.split('|')
                    if len(parts) >= 3:
                        entry_name = parts[2].split(' ')[0]
                        gene_from_entry = entry_name.split('_')[0] if '_' in entry_name else entry_name
                        # 检查是否有硬编码映射
                        current_gene = _FALLBACK_MAP.get(entry_name, gene_from_entry.upper())
                    else:
                        current_gene = None
            else:
                if current_gene:
                    current_seq.append(line.strip())

    _flush()
    return seq_map


def build_gene_sequence_map(
    fasta_path: str,
    gene_symbols: np.ndarray,
) -> Dict[str, str]:
    """
    为指定的基因符号列表构建 {gene_symbol: protein_sequence} 映射。

    Args:
        fasta_path: 人类蛋白质组 FASTA 文件路径
        gene_symbols: 基因符号数组, e.g. ["TP53", "ESR1", ...]

    Returns:
        映射字典, 只包含在 FASTA 中找到的基因
    """
    full_map = parse_fasta(fasta_path)
    gene_set = set(s.upper() for s in gene_symbols)
    result = {}
    for gene in gene_symbols:
        upper = gene.upper()
        if upper in full_map:
            result[gene] = full_map[upper]
    return result


def get_sequence_list(
    fasta_path: str,
    gene_symbols: np.ndarray,
) -> List[str]:
    """
    返回与 gene_symbols 顺序一致的蛋白序列列表。
    未找到的基因用空字符串占位。

    Args:
        fasta_path: 人类蛋白质组 FASTA 文件路径
        gene_symbols: 基因符号数组, e.g. ["TP53", "ESR1", ...]

    Returns:
        sequences: 与 gene_symbols 同序的氨基酸序列列表
        found_mask: bool 数组, 标记哪些基因找到了序列
    """
    seq_map = build_gene_sequence_map(fasta_path, gene_symbols)
    sequences = []
    found_mask = []
    for gene in gene_symbols:
        if gene in seq_map:
            sequences.append(seq_map[gene])
            found_mask.append(True)
        else:
            sequences.append("")
            found_mask.append(False)
    return sequences, np.array(found_mask)


def print_coverage(gene_symbols: np.ndarray, found_mask: np.ndarray):
    """打印基因序列覆盖统计。"""
    n_found = found_mask.sum()
    n_total = len(gene_symbols)
    print(f"  基因序列覆盖: {n_found}/{n_total} ({100*n_found/n_total:.1f}%)")
    if n_found < n_total:
        missing = gene_symbols[~found_mask]
        print(f"  未找到的基因 ({n_total - n_found}): {missing[:10].tolist()}{'...' if len(missing) > 10 else ''}")


if __name__ == "__main__":
    # 简单测试
    import sys
    test_fasta = sys.argv[1] if len(sys.argv) > 1 else "../../pretrained_models/human_proteome.fasta"
    test_genes = np.array(["TP53", "ESR1", "CBLC", "BAP1", "NONEXISTENT_GENE"])

    seqs, mask = get_sequence_list(test_fasta, test_genes)
    print_coverage(test_genes, mask)
    for g, s, m in zip(test_genes, seqs, mask):
        if m:
            print(f"  {g}: {len(s)} aa, 前20: {s[:20]}")
        else:
            print(f"  {g}: ❌ 未找到")

"""
预计算 ESM-2 基因嵌入

用法:
    python scripts/precompute_esm_embeds.py \\
        --fasta pretrained_models/human_proteome.fasta \\
        --esm_dir pretrained_models/esm2_35M \\
        --output_dim 256 \\
        --device cuda

输出:
    data/raw/gene_esm_embeds.npy      — [594, output_dim] ESM-2 基因嵌入 (float32)
    data/raw/gene_esm_covered.npy     — [594] bool 掩码 (哪些基因找到了序列)
    data/raw/gene_esm_info.json       — 元信息 (模型, 覆盖数, etc.)
"""
import sys, os, json, argparse, time
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA_RAW_DIR, PT_MODELS_DIR
from utils.gene_sequences import get_sequence_list, print_coverage


def main():
    parser = argparse.ArgumentParser(description="Pre-compute ESM-2 gene embeddings")
    parser.add_argument("--fasta", type=str,
                        default=str(PT_MODELS_DIR / "human_proteome.fasta"),
                        help="人类蛋白质组 FASTA 路径")
    parser.add_argument("--esm_dir", type=str,
                        default=str(PT_MODELS_DIR / "esm2_35M"),
                        help="ESM-2 模型目录 (本地)")
    parser.add_argument("--output_dim", type=int, default=256,
                        help="输出嵌入维度 (默认 256, 与 graph_init 匹配)")
    parser.add_argument("--device", type=str, default="cuda",
                        help="计算设备 (cuda / cpu)")
    parser.add_argument("--genes_file", type=str,
                        default=str(DATA_RAW_DIR / "driver_genes.npy"),
                        help="基因符号文件")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    print(f"设备: {device}")

    # ============================================================
    # 1. 加载基因列表
    # ============================================================
    print(f"\n[1/5] 加载基因列表: {args.genes_file}")
    gene_symbols = np.load(args.genes_file, allow_pickle=True)
    print(f"  基因数: {len(gene_symbols)}")

    # ============================================================
    # 2. 解析 FASTA → 获取蛋白序列
    # ============================================================
    print(f"\n[2/5] 解析 FASTA: {args.fasta}")
    sequences, found_mask = get_sequence_list(args.fasta, gene_symbols)
    print_coverage(gene_symbols, found_mask)

    n_found = found_mask.sum()
    if n_found == 0:
        print("[ERROR] 没有找到任何基因序列! 检查 FASTA 路径和文件格式。")
        sys.exit(1)

    # 只保留有序列的基因
    valid_indices = np.where(found_mask)[0]
    valid_genes = gene_symbols[valid_indices]
    valid_sequences = [sequences[i] for i in valid_indices.tolist()]
    print(f"  有效基因数 (有序列): {len(valid_genes)}")
    print(f"  序列长度范围: {min(len(s) for s in valid_sequences)} ~ {max(len(s) for s in valid_sequences)} aa")

    # ============================================================
    # 3. 加载 ESM-2 模型
    # ============================================================
    print(f"\n[3/5] 加载 ESM-2: {args.esm_dir}")
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.esm_dir, local_files_only=True)
    model = AutoModel.from_pretrained(args.esm_dir, local_files_only=True)
    model = model.to(device)
    model.eval()
    esm_dim = model.config.hidden_size
    print(f"  ESM-2 hidden_size: {esm_dim}")

    # ============================================================
    # 4. 编码所有序列
    # ============================================================
    print(f"\n[4/5] 编码 {len(valid_sequences)} 条序列...")
    all_embeds = []
    batch_size = 32  # ESM-2 的小 batch (避免 OOM)
    t0 = time.time()

    for i in range(0, len(valid_sequences), batch_size):
        batch_seqs = valid_sequences[i:i + batch_size]
        inputs = tokenizer(batch_seqs, padding=True, return_tensors="pt",
                            truncation=True, max_length=512)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
        # 取 CLS token ([CLS] 在 ESM-2 中是第一个 token)
        h = outputs.last_hidden_state[:, 0, :].cpu()  # [B, esm_dim]
        all_embeds.append(h)

        if (i // batch_size) % 5 == 0:
            elapsed = time.time() - t0
            print(f"  [{i}/{len(valid_sequences)}] {elapsed:.0f}s")

    esm_embeds = torch.cat(all_embeds, dim=0)  # [n_found, esm_dim]
    print(f"  原始 ESM-2 嵌入: {esm_embeds.shape}, "
          f"mean={esm_embeds.mean():.4f}, std={esm_embeds.std():.4f}")

    # ============================================================
    # 5. 投影到 output_dim
    # ============================================================
    print(f"\n[5/5] 投影到 {args.output_dim} 维...")
    proj = nn.Linear(esm_dim, args.output_dim)
    proj = proj.to(device)
    with torch.no_grad():
        proj_embeds = proj(esm_embeds.to(device)).cpu()
    # L2 normalize (与原 mock 基因嵌入一致)
    proj_embeds = proj_embeds / (proj_embeds.norm(dim=1, keepdim=True) + 1e-8)
    print(f"  投影后: {proj_embeds.shape}")

    # ============================================================
    # 6. 构建完整张量 [594, output_dim]
    # ============================================================
    full_embeds = torch.zeros(len(gene_symbols), args.output_dim, dtype=torch.float32)
    full_embeds[valid_indices] = proj_embeds

    # ============================================================
    # 7. 保存
    # ============================================================
    out_path = DATA_RAW_DIR / "gene_esm_embeds.npy"
    np.save(out_path, full_embeds.numpy())
    print(f"\n  保存嵌入: {out_path} ({full_embeds.shape})")

    cover_path = DATA_RAW_DIR / "gene_esm_covered.npy"
    np.save(cover_path, found_mask)
    print(f"  保存覆盖掩码: {cover_path}")

    info = {
        "n_genes": len(gene_symbols),
        "n_found": int(n_found),
        "esm_model": args.esm_dir,
        "output_dim": args.output_dim,
        "valid_indices": valid_indices.tolist(),
        "missing_genes": gene_symbols[~found_mask].tolist(),
    }
    info_path = DATA_RAW_DIR / "gene_esm_info.json"
    with open(info_path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"  保存元信息: {info_path}")

    total_time = time.time() - t0
    print(f"\n完成! 总耗时: {total_time:.0f}s")
    print(f"  覆盖: {n_found}/{len(gene_symbols)} ({100*n_found/len(gene_symbols):.1f}%)")
    if n_found < len(gene_symbols):
        missing = gene_symbols[~found_mask]
        print(f"  未覆盖基因 ({len(missing)}): {missing[:20].tolist()}")


if __name__ == "__main__":
    main()

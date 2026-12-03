"""
预计算细胞多组学 Geneformer 嵌入

用法:
  python scripts/precompute_cell_embeddings.py --device cuda

输出:
  data/cell_{modal}_geneformer_embeds.npy   — [N_cells, 1152] 每模态
  data/cell_geneformer_covered.npy          — [N_cells] bool, 全模态成功标记

设计:
  - 每个模态独立加载 CSV, 通过 Geneformer 编码 (分 batch 避免 OOM)
  - 保存 [N_cells, 1152] 的 mean-pooled 嵌入
  - 训练时直接用这些嵌入, 跳过 Geneformer forward
"""
import sys, os, time, argparse
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from config import (
    PROJECT_DIR, DATA_RAW_DIR, PT_MODELS_DIR, DATA_FILES, MODEL_CONFIG,
)
from data.loader import load_csv_matrix, load_npy_matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda",
                        help="cuda / cpu")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Geneformer batch size (越小越省显存)")
    parser.add_argument("--modality", type=str, default=None,
                        help="指定模态 (默认全跑): transcriptomics / proteomics / methylation / crispr")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print(f"Batch 大小: {args.batch_size}")

    # ============================================================
    # 1. 加载 Geneformer
    # ============================================================
    from transformers import AutoModel

    geneformer_path = str(PT_MODELS_DIR / "Geneformer")
    print(f"\n[1/3] 加载 Geneformer 从 {geneformer_path} ...")
    t0 = time.time()
    pt_model = AutoModel.from_pretrained(geneformer_path, local_files_only=True)
    pt_model = pt_model.to(device)
    pt_model.eval()
    pt_dim = pt_model.config.hidden_size  # 1152
    print(f"  完成: hidden_size={pt_dim}, {time.time()-t0:.1f}s")

    # ============================================================
    # 2. 加载组学数据
    # ============================================================
    print(f"\n[2/3] 加载组学数据...")

    omics_data = {}
    omics_cells = None

    # 只处理 driver perspective (药物敏感性预测主要用 driver)
    perspective = "driver"
    prefix = "driver"
    modalities = ["transcriptomics", "proteomics", "methylation", "crisprcas9"]

    if args.modality:
        requested = args.modality.lower()
        if requested == "crispr":
            modalities = ["crisprcas9"]
        elif requested in ["transcriptomics", "proteomics", "methylation"]:
            modalities = [requested]
        else:
            print(f"[WARN] 未知模态 {requested}, 全跑")

    for modal in modalities:
        path = DATA_RAW_DIR / f"{prefix}_{modal}.csv"
        if not path.exists():
            print(f"  [跳过] {path} 不存在")
            continue
        data, cells, genes = load_csv_matrix(path)
        print(f"  {modal}: {data.shape} (细胞 {len(cells)}, 基因 {len(genes)})")
        omics_data[modal] = data.astype(np.float32)
        if omics_cells is None:
            omics_cells = cells

    if not omics_data:
        print("[ERROR] 没有找到任何组学文件")
        return

    N_cells = len(omics_cells)
    print(f"  总细胞数: {N_cells}")

    # ============================================================
    # 3. 输入投影层 (Geneformer embed dim)
    # ============================================================
    input_projections = torch.nn.ModuleDict({
        name: torch.nn.Linear(1, pt_dim)
        for name in omics_data.keys()
    }).to(device)
    # 用预设初始化 (Linear(1, 1152) 默认 kaiming, 没问题)

    # ============================================================
    # 4. 编码每个模态
    # ============================================================
    print(f"\n[3/3] 编码 {len(omics_data)} 个模态...")

    all_success = np.ones(N_cells, dtype=bool)

    for name, data in omics_data.items():
        print(f"\n  === {name} ({data.shape}) ===")
        t0 = time.time()

        n_genes = data.shape[1]
        embeddings = []  # list of [batch, 1152]

        for start in range(0, N_cells, args.batch_size):
            end = min(start + args.batch_size, N_cells)
            batch_data = data[start:end]  # [B, N_genes]

            # [B, N_genes, 1] → [B, N_genes, pt_dim]
            x = torch.from_numpy(batch_data).to(device).unsqueeze(-1)
            x = input_projections[name](x)  # [B, N_genes, 1152]

            with torch.no_grad():
                try:
                    outputs = pt_model(inputs_embeds=x)
                    h = outputs.last_hidden_state  # [B, N_genes, 1152]
                    h = h.mean(dim=1)  # [B, 1152]
                    embeddings.append(h.cpu())
                except torch.cuda.OutOfMemoryError:
                    print(f"    ❌ OOM at batch [{start}:{end}], 尝试减小 batch_size")
                    all_success[start:end] = False
                    torch.cuda.empty_cache()
                    continue
                except Exception as e:
                    print(f"    ❌ Error at batch [{start}:{end}]: {e}")
                    all_success[start:end] = False
                    continue

            if (start // args.batch_size) % 10 == 0 and start > 0:
                print(f"    {start}/{N_cells} ({100*start//N_cells}%)")

        if embeddings:
            result = torch.cat(embeddings, dim=0).numpy()  # [N_cells, 1152]
            out_path = DATA_RAW_DIR / f"cell_{name}_geneformer_embeds.npy"
            np.save(out_path, result)
            print(f"  ✓ {name} → {out_path}: {result.shape}, {time.time()-t0:.1f}s")
        else:
            print(f"  ✗ {name}: 全部 batch 失败")
            all_success = np.zeros(N_cells, dtype=bool)

    # 保存覆盖标记
    cover_path = DATA_RAW_DIR / "cell_geneformer_covered.npy"
    np.save(cover_path, all_success)
    n_covered = all_success.sum()
    print(f"\n  覆盖: {n_covered}/{N_cells} ({100*n_covered/N_cells:.1f}%)")
    print(f"  覆盖标记 → {cover_path}")

    print(f"\n总计: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

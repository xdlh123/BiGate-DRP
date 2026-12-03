"""
预计算药物 MolFormer 嵌入

用法:
  python scripts/precompute_drug_embeddings.py --device cuda

输出:
  data/raw/drug_molformer_embeds.npy — [N_drugs, 768] MolFormer 嵌入 (pooled, 未投影)

设计:
  - 与 precompute_cell_embeddings.py 对称
  - 批量编码 SMILES, 取 pooler_output (或 last_hidden_state[:,0,:])
  - 保存 [N_drugs, 768] 原始 PT 输出, 训练时通过 DrugEncoder.proj 投影到 hidden_dim
"""
import sys, os, time, argparse
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from config import DATA_RAW_DIR, PT_MODELS_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda",
                        help="cuda / cpu")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="MolFormer batch size (越大越快但耗显存)")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}")
    print(f"Batch 大小: {args.batch_size}")

    # ============================================================
    # 0. transformers 兼容性补丁
    #    MolFormer modeling_molformer.py 调用旧版 API:
    #      create_bidirectional_mask(config=..., inputs_embeds=..., attention_mask=...)
    #    当前 transformers 的 API 是:
    #      create_bidirectional_mask(input_shape, dtype, device=None)
    #    此补丁在 MolFormer 模块加载前注入兼容版本。
    # ============================================================
    from transformers import masking_utils as _mu

    _orig_create_bidirectional_mask = _mu.create_bidirectional_mask

    def _compat_create_bidirectional_mask(input_shape=None, dtype=None, device=None,
                                          config=None, inputs_embeds=None, attention_mask=None):
        """兼容旧版 MolFormer API 的 create_bidirectional_mask 包装。"""
        if inputs_embeds is not None:
            # 旧 API: (config, inputs_embeds, attention_mask)
            input_shape = inputs_embeds.shape[:2]
            dtype = inputs_embeds.dtype
            device = inputs_embeds.device
        # 调用当前版本的实现
        extended_mask = _orig_create_bidirectional_mask(input_shape, dtype, device)
        # 应用 padding mask (如果有)
        if attention_mask is not None:
            extended_mask = extended_mask + (1.0 - attention_mask[:, None, None, :].to(dtype)) * float("-inf")
        return extended_mask

    _mu.create_bidirectional_mask = _compat_create_bidirectional_mask

    # ============================================================
    # 1. 加载 MolFormer
    # ============================================================
    molformer_path = str(PT_MODELS_DIR / "MoLFormer")
    print(f"\n[1/4] 加载 MolFormer 从 {molformer_path} ...")
    t0 = time.time()
    from transformers import AutoModel, AutoTokenizer
    molformer = AutoModel.from_pretrained(
        molformer_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        molformer_path,
        trust_remote_code=True,
        local_files_only=True,
    )
    molformer = molformer.to(device)
    molformer.eval()
    pt_dim = molformer.config.hidden_size  # 768
    has_pooler = hasattr(molformer.config, 'pooler') or hasattr(molformer, 'pooler')
    print(f"  完成: hidden_size={pt_dim}, has_pooler={has_pooler}, {time.time()-t0:.1f}s")

    # ============================================================
    # 2. 加载 SMILES
    # ============================================================
    print(f"\n[2/4] 加载 SMILES...")
    smiles_path = DATA_RAW_DIR / "drugs_smiles.csv"
    if not smiles_path.exists():
        print(f"[ERROR] {smiles_path} 不存在")
        return
    import csv
    drug_ids = []
    smiles_list = []
    with open(str(smiles_path), 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            if len(row) >= 2:
                drug_ids.append(int(row[0].strip()))
                smiles_list.append(row[1].strip())
    N_drugs = len(smiles_list)
    print(f"  药物数: {N_drugs}")
    if N_drugs == 0:
        print("[ERROR] 没有 SMILES 数据")
        return

    # ============================================================
    # 3. 编码 SMILES
    # ============================================================
    print(f"\n[3/4] 编码 {N_drugs} 个 SMILES...")
    t0 = time.time()
    all_embeds = []

    for start in range(0, N_drugs, args.batch_size):
        end = min(start + args.batch_size, N_drugs)
        batch_smiles = smiles_list[start:end]

        inputs = tokenizer(batch_smiles, padding=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            try:
                outputs = molformer(**inputs)
            except torch.cuda.OutOfMemoryError:
                print(f"    ❌ OOM at batch [{start}:{end}], 尝试减小 batch_size")
                torch.cuda.empty_cache()
                return

        # 取 pooled 表示 (与 DrugEncoder.forward 对应)
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            h = outputs.pooler_output  # [B, 768]
        else:
            h = outputs.last_hidden_state[:, 0, :]  # [B, 768]

        all_embeds.append(h.cpu())

        if (start // args.batch_size) % 10 == 0 and start > 0:
            print(f"    {start}/{N_drugs} ({100*start//N_drugs}%)")

    if not all_embeds:
        print("[ERROR] 全部 batch 失败!")
        return

    result = torch.cat(all_embeds, dim=0).numpy()  # [N_drugs, 768]
    print(f"  编码完成: {result.shape}, {time.time()-t0:.1f}s")
    print(f"  统计: mean={result.mean():.4f}, std={result.std():.4f}, "
          f"min={result.min():.4f}, max={result.max():.4f}")

    # ============================================================
    # 4. 保存
    # ============================================================
    print(f"\n[4/4] 保存...")
    out_path = DATA_RAW_DIR / "drug_molformer_embeds.npy"
    np.save(out_path, result)
    print(f"  ✓ {out_path}: {result.shape}")
    print(f"\n总计: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

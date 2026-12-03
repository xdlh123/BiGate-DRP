"""
Dual-Branch Drug Sensitivity Prediction --- 全局配置
架构: 3相似图(GSL+GPS) + 预训练大模型分支 → Cross-Attention融合 → IC50预测
"""
from pathlib import Path

# ============================================================
# 路径配置
# ============================================================
PROJECT_DIR = Path(__file__).parent.resolve()
DATA_RAW_DIR = PROJECT_DIR / "data" / "raw"
CHECKPOINTS_DIR = PROJECT_DIR / "checkpoints"
RUNS_DIR = PROJECT_DIR / "runs"
PT_MODELS_DIR = PROJECT_DIR / "pretrained_models"

# ============================================================
# 数据文件
# ============================================================
DATA_FILES = {
    "driver": {
        "transcriptomics": DATA_RAW_DIR / "driver_transcriptomics.csv",
        "proteomics": DATA_RAW_DIR / "driver_proteomics.csv",
        "methylation": DATA_RAW_DIR / "driver_methylation.csv",
        "crispr": DATA_RAW_DIR / "driver_crisprcas9.csv",
    },
    "susceptibility": {
        "transcriptomics": DATA_RAW_DIR / "cpv_transcriptomics.csv",
        "proteomics": DATA_RAW_DIR / "cpv_proteomics.csv",
        "methylation": DATA_RAW_DIR / "cpv_methylation.csv",
        "crispr": DATA_RAW_DIR / "cpv_crisprcas9.csv",
    },
    "drugs_smiles": DATA_RAW_DIR / "drugs_smiles.csv",
    "gdsc": DATA_RAW_DIR / "GDSC.csv",
    "ccle": DATA_RAW_DIR / "CCLE.csv",
    "adj": {
        "driver": {
            "cg": DATA_RAW_DIR / "adj_cg_driver.npy",
            "dg": DATA_RAW_DIR / "adj_dg_driver.npy",
        },
        "susceptibility": {
            "cg": DATA_RAW_DIR / "cpv_cg.npy",
            "dg": DATA_RAW_DIR / "cpv_dg.npy",
        },
    },
    "genes_driver": DATA_RAW_DIR / "driver_genes.npy",
    "genes_sus": DATA_RAW_DIR / "matched_genes.npy",
    "cell_ids": DATA_RAW_DIR / "cell_line_ids.npy",
    "drug_feat_ids": DATA_RAW_DIR / "drug_feat_ids_v2.npy",
    "drug_fp_ids": DATA_RAW_DIR / "drug_fp_ids.npy",
    "new_drugresponse": DATA_RAW_DIR / "new_drugresponse.csv",
}

FINGERPRINT_FILES = {
    "morgan":        DATA_RAW_DIR / "drug_fp_morgan.npy",
    "maccs":         DATA_RAW_DIR / "drug_fp_maccs.npy",
    "2d_desc":       DATA_RAW_DIR / "drug_fp_2d_desc.npy",
    "rings":         DATA_RAW_DIR / "drug_fp_rings.npy",
    "bonds":         DATA_RAW_DIR / "drug_fp_bonds.npy",
    "graph":         DATA_RAW_DIR / "drug_fp_graph.npy",
    "substructs":    DATA_RAW_DIR / "drug_fp_substructs.npy",
    "multiscale":    DATA_RAW_DIR / "drug_fp_multiscale.npy",
    "pharmacophore": DATA_RAW_DIR / "drug_fp_pharmacophore.npy",
    "shape":         DATA_RAW_DIR / "drug_fp_shape.npy",
}

FINGERPRINT_DIMS = {
    "morgan": 2048,
    "maccs": 166,
    "2d_desc": 208,
    "rings": 32,
    "bonds": 8,
    "graph": 128,
    "substructs": 16,
    "multiscale": 224,
    "pharmacophore": 128,
    "shape": 32,
}

MODEL_CONFIG = {
    "hidden_dim": 128,
    "dropout": 0.25,
    "graph": {
        "cell_sim_method": "omics",
        "drug_sim_method": "morgan",
        "gene_sim_method": "esm",
        "k_cell": 30,
        "k_drug": 15,
        "k_gene": 20,
        "sim_metric": "cosine",
        "topk_thresh": 0.3,
    },
    "gsl": {
        "enabled": True,
        "alpha_init": 0.7,
        "tau_init": 1.0,
        "tau_min": 0.2,
        "tau_decay": 0.995,
        "sparsity_reg": 0.001,
        "update_interval": 5,
        "cross_block": {
            "use_cross_block": True,
            "k_cross": 5,
            "chunk_size": 2000,
        },
    },
    "gps": {
        "num_layers": 2,
        "num_heads": 4,
        "local_mpnn": "gatv2",
        "pe_dim": 16,
        "edge_dropout": 0.15,
        "use_global_attn": False,
        "use_type_embed": True,
        "ffn_hidden_mult": 4,
    },
    "pretrained": {
        "cell_omics": {
            "backbone": "geneformer",
            "freeze": True,
            "geneformer_model": "ctheodoris/Geneformer",
            "proj_dim": 256,
        },
        "gene": {
            "backbone": "mock",
            "esm2_model": "facebook/esm2_t33_650M_UR50D",
            "freeze": True,
            "proj_dim": 256,
        },
        "drug": {
            "backbone": "molformer",
            "molformer_model": "ibm/MoLFormer-XL-both-10pct",
            "freeze": True,
            "proj_dim": 256,
        },
        "mock": {
            "encoder_dim": 512,
            "num_layers": 3,
        },
    },
    "aggregation": {
        "method": "scatter_mean",
        "cg_dropout": 0.2,
        "use_both_perspectives": True,
    },
    "fusion": {
        "method": "cross_attn",
        "num_heads": 4,
        "num_cross_layers": 2,
        "cross_dropout": 0.2,
        "use_bidirectional": True,
        "cold_start_drug": False,
        "use_dual_stream": False,
        "alignment_weight": 0.1,
        "use_bi_interaction": False,
        "use_rdrop": False,
        "rdrop_weight": 0.5,
    },
    "predictor": {
        "hidden_layers": [256, 128],
        "output_dim": 1,
        "pred_dropout": 0.5,
        "use_uncertainty": False,
    },
    "loss": {
        "mse": 1.0,
        "contrastive": 0.05,
        "contrastive_temp": 0.07,
        "supervised_contrastive": 0.05,
        "supcon_temp": 0.07,
        "supcon_bins": 5,
        "sparsity": 0.001,
    },
    "innovations": {
        "use_ema": True,
        "ema_decay": 0.999,
        "use_modality_dropout": True,
        "modality_dropout_prob": 0.15,
        "use_swa": True,
        "swa_top_k": 5,
        "swa_start_epoch": 100,
        "use_gc": True,
        "use_agc": True,
        "agc_clip_factor": 0.01,
    },
}

TRAIN_CONFIG = {
    "split_mode": "drug",
    "val_ratio": 0.1,
    "test_ratio": 0.1,
    "seed": 42,
    "epochs": 400,
    "batch_size": 1024,
    "lr": 1e-3,
    "pt_lr": 2e-5,
    "weight_decay": 5e-4,
    "lr_scheduler": "cosine",
    "warmup_epochs": 10,
    "eval_every": 1,
    "early_stopping_patience": 20,
    "save_best_metric": "r2",
}

DEVICE = "cuda:0"

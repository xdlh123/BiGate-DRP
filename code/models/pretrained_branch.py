import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

PT_MODELS_DIR = Path(__file__).resolve().parent.parent / "pretrained_models"


class CellOmicsEncoder(nn.Module):
    def __init__(self, omics_dims, hidden_dim=256, backbone="mock", freeze=True,
                 mock_dim=512, dropout=0.1, precomputed_dir=None):
        super().__init__()
        self.backbone = backbone
        self.hidden_dim = hidden_dim
        self.omics_names = list(omics_dims.keys())
        self.precomputed_embeds = None
        self._precomputed_dir = precomputed_dir
        if backbone == "mock":
            self.modal_encoders = nn.ModuleDict({name: nn.Sequential(
                nn.Linear(dim, mock_dim), nn.LayerNorm(mock_dim), nn.ReLU(),
                nn.Dropout(dropout), nn.Linear(mock_dim, hidden_dim),
                nn.LayerNorm(hidden_dim)) for name, dim in omics_dims.items()})
        elif backbone == "geneformer":
            self._init_geneformer(omics_dims, hidden_dim, freeze)
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        self.modal_attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4), nn.ReLU(), nn.Linear(hidden_dim // 4, 1))
        self.output_norm = nn.LayerNorm(hidden_dim)

    def load_precomputed(self, data_dir=None):
        if data_dir is None:
            data_dir = self._precomputed_dir
        if data_dir is None:
            return
        data_dir = Path(data_dir)
        self.precomputed_embeds = {}
        for name in self.omics_names:
            path = data_dir / f"cell_{name}_geneformer_embeds.npy"
            if not path.exists():
                print(f"  [WARN] precomputed not found: {path}")
                self.precomputed_embeds = None
                return
            arr = np.load(str(path))
            self.precomputed_embeds[name] = torch.from_numpy(arr).float()
            print(f"  Loaded Geneformer embeds [{name}]: {arr.shape}")
        print(f"  -> Will skip Geneformer forward, using precomputed embeds")

    def _init_geneformer(self, omics_dims, hidden_dim, freeze):
        pt_dim = 1152
        self.pt_model = None
        try:
            from transformers import AutoModel
            pm = str(PT_MODELS_DIR / "Geneformer")
            self.pt_model = AutoModel.from_pretrained(pm, local_files_only=True)
            if freeze:
                for p in self.pt_model.parameters():
                    p.requires_grad = False
            pt_dim = self.pt_model.config.hidden_size
        except Exception as e:
            print(f"[WARN] Geneformer load failed ({e})")
            self.modal_encoders = nn.ModuleDict({name: nn.Linear(dim, hidden_dim)
                for name, dim in omics_dims.items()})
        self.pt_proj = nn.Sequential(
            nn.Linear(pt_dim, hidden_dim * 2), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim))
        self.input_projections = nn.ModuleDict({name: nn.Linear(1, pt_dim)
            for name in self.omics_names})
        self.modal_adapters = nn.ModuleDict({name: nn.Linear(hidden_dim, hidden_dim)
            for name in self.omics_names})

    def forward(self, omics_dict):
        if self.precomputed_embeds is not None and self.backbone == "geneformer":
            z_list = []
            for name in self.omics_names:
                h = self.precomputed_embeds[name].to(omics_dict[name].device)
                z = self.modal_adapters[name](self.pt_proj(h))
                z_list.append(z)
            z_stack = torch.stack(z_list, dim=1)
            attn_w = F.softmax(torch.cat([self.modal_attn(z) for z in z_list], dim=-1), dim=-1)
            return self.output_norm((attn_w.unsqueeze(-1) * z_stack).sum(dim=1)), {"attn_weights": attn_w}
        if self.backbone == "mock":
            z_list = [self.modal_encoders[name](omics_dict[name]) for name in self.omics_names]
        elif hasattr(self, 'pt_model') and self.pt_model is not None:
            z_list = []
            for name in self.omics_names:
                x = self.input_projections[name](omics_dict[name].unsqueeze(-1))
                with torch.no_grad():
                    h = self.pt_model(inputs_embeds=x)
                    h = h.last_hidden_state if hasattr(h, 'last_hidden_state') else h[0]
                z = self.modal_adapters[name](self.pt_proj(h.mean(dim=1)))
                z_list.append(z)
        elif hasattr(self, 'modal_encoders'):
            z_list = [self.modal_encoders[name](omics_dict[name]) for name in self.omics_names]
        z_stack = torch.stack(z_list, dim=1)
        attn_w = F.softmax(torch.cat([self.modal_attn(z) for z in z_list], dim=-1), dim=-1)
        return self.output_norm((attn_w.unsqueeze(-1) * z_stack).sum(dim=1)), {"attn_weights": attn_w}


class GeneEmbeddingEncoder(nn.Module):
    def __init__(self, n_genes, hidden_dim=256, backbone="esm2", freeze=True, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.hidden_dim = hidden_dim
        self.embed = nn.Embedding(n_genes, hidden_dim)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.proj = nn.Identity()
        if backbone == "esm2":
            self._init_esm(freeze, dropout)

    def _init_esm(self, freeze, dropout):
        try:
            from transformers import AutoModel, AutoTokenizer
            esm_path = str(PT_MODELS_DIR / "esm2_35M")
            self.esm_model = AutoModel.from_pretrained(esm_path, local_files_only=True)
            self.tokenizer = AutoTokenizer.from_pretrained(esm_path, local_files_only=True)
            if freeze:
                for p in self.esm_model.parameters(): p.requires_grad = False
            pt_dim = self.esm_model.config.hidden_size
            self.esm_proj = nn.Sequential(
                nn.Linear(pt_dim, hidden_dim * 2), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim))
        except Exception as e:
            print(f"[WARN] ESM-2 init failed ({e}), using mock")

    def forward(self, gene_ids=None, gene_sequences=None):
        if self.backbone == "esm2" and hasattr(self, 'esm_model') and gene_sequences is not None:
            inputs = self.tokenizer(gene_sequences, padding=True, return_tensors="pt", truncation=True)
            device = next(self.esm_model.parameters()).device
            with torch.no_grad():
                h = self.esm_model(**{k: v.to(device) for k, v in inputs.items()})
            return self.esm_proj(h.last_hidden_state[:, 0, :])
        if gene_ids is not None:
            return self.proj(self.embed(gene_ids))
        return self.proj(self.embed.weight)


class DrugEncoder(nn.Module):
    def __init__(self, fp_dims, hidden_dim=256, backbone="mock", freeze=True, dropout=0.1, precomputed_dir=None):
        super().__init__()
        self.backbone = backbone
        self.hidden_dim = hidden_dim
        self.feat_names = list(fp_dims.keys())
        self.precomputed_embeds = None
        self._precomputed_dir = precomputed_dir
        if backbone == "mock":
            from models.drug_encoder_v2 import DrugMultiModalEncoderV2
            self.fp_encoder = DrugMultiModalEncoderV2(fp_dims, hidden_dim)
            self.smiles_proj = nn.Sequential(
                nn.Linear(768, hidden_dim * 2), nn.LayerNorm(hidden_dim * 2),
                nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim))
        elif backbone == "molgnn":
            # Learnable GNN drug encoder (Phase 4) — end-to-end trainable
            from models.mol_gnn import MolGNNEncoder
            self.mol_gnn = MolGNNEncoder(hidden_dim=hidden_dim, dropout=dropout)
            self.fp_fusion = nn.Sequential(
                nn.Linear(sum(fp_dims.values()), hidden_dim), nn.LayerNorm(hidden_dim),
                nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
        else:
            self._init_molformer(hidden_dim, freeze)
            self.fp_fusion = nn.Sequential(
                nn.Linear(sum(fp_dims.values()), hidden_dim), nn.LayerNorm(hidden_dim),
                nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim))
        self.fusion_gate = nn.Linear(hidden_dim * 2, 2)

    def _init_molformer(self, hidden_dim, freeze):
        try:
            from transformers import AutoModel, AutoTokenizer
            mp = str(PT_MODELS_DIR / "MoLFormer")
            self.molformer = AutoModel.from_pretrained(mp, trust_remote_code=True, local_files_only=True)
            self.tokenizer = AutoTokenizer.from_pretrained(mp, trust_remote_code=True, local_files_only=True)
            if freeze:
                for p in self.molformer.parameters(): p.requires_grad = False
            pt_dim = self.molformer.config.hidden_size
        except Exception as e:
            print(f"[WARN] MolFormer init failed ({e}), using mock")
            self.molformer = None
            pt_dim = 768
        self.proj = nn.Sequential(nn.Linear(pt_dim, hidden_dim * 2), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(hidden_dim * 2, hidden_dim))

    def load_precomputed(self, data_dir=None):
        if data_dir is None:
            data_dir = self._precomputed_dir
        if data_dir is None:
            return
        path = Path(data_dir) / "drug_molformer_embeds.npy"
        if not path.exists():
            print(f"  [WARN] precomputed not found: {path}")
            return
        self.precomputed_embeds = torch.from_numpy(np.load(str(path))).float()
        print(f"  Loaded MolFormer embeds: {self.precomputed_embeds.shape}")

    def forward(self, fp_dict, smiles_list=None):
        device = fp_dict[list(fp_dict.keys())[0]].device
        if self.backbone == "molgnn":
            # MolGNN path: learnable GNN — no torch.no_grad()
            fp_concat = torch.cat([fp_dict[k] for k in self.feat_names], dim=-1)
            z_fp = self.fp_fusion(fp_concat)
            if smiles_list is not None and len(smiles_list) > 0:
                z_smiles = self.mol_gnn(smiles_list)
            else:
                z_smiles = torch.zeros(fp_concat.shape[0], self.hidden_dim, device=device)
        elif self.precomputed_embeds is not None:
            z_smiles = self.proj(self.precomputed_embeds.to(device))
            fp_concat = torch.cat([fp_dict[k] for k in self.feat_names], dim=-1)
            z_fp = self.fp_fusion(fp_concat)
        elif self.backbone == "mock":
            z_fp, _ = self.fp_encoder(fp_dict)
            z_smiles = torch.zeros_like(z_fp)
        else:
            if self.molformer is not None and smiles_list is not None:
                inputs = self.tokenizer(smiles_list, padding=True, return_tensors="pt")
                with torch.no_grad():
                    outputs = self.molformer(**{k: v.to(device) for k, v in inputs.items()})
                z_smiles = self.proj(
                    outputs.pooler_output if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None
                    else outputs.last_hidden_state[:, 0, :])
            else:
                z_smiles = torch.zeros(fp_dict[list(fp_dict.keys())[0]].shape[0], self.hidden_dim, device=device)
            fp_concat = torch.cat([fp_dict[k] for k in self.feat_names], dim=-1)
            z_fp = self.fp_fusion(fp_concat)
        gate = torch.sigmoid(self.fusion_gate(torch.cat([z_smiles, z_fp], dim=-1)))
        return gate[:, 0:1] * z_smiles + gate[:, 1:2] * z_fp, {"gate": gate}


class GeneAggregation(nn.Module):
    def __init__(self, hidden_dim, method="scatter_mean", dropout=0.1):
        super().__init__()
        self.method = method
        self.dropout = nn.Dropout(dropout)
        if method == "gated":
            self.gate_c = nn.Linear(hidden_dim * 2, 1)
            self.gate_d = nn.Linear(hidden_dim * 2, 1)
        elif method == "attn":
            self.num_heads = 4
            self.head_dim = hidden_dim // self.num_heads
            # 可学习的 Q 投影 (细胞/药物 → 查询向量)
            self.q_proj_c = nn.Linear(hidden_dim, hidden_dim)
            self.q_proj_d = nn.Linear(hidden_dim, hidden_dim)
            # 可选的 K/V 投影
            self.k_proj = nn.Linear(hidden_dim, hidden_dim)
            self.v_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, h_c, h_d, h_g, adj_cg, adj_dg):
        if self.method == "scatter_mean":
            nc = adj_cg.sum(dim=1, keepdim=True).clamp(min=1e-8)
            nd = adj_dg.sum(dim=1, keepdim=True).clamp(min=1e-8)
            return h_c + self.dropout((adj_cg @ h_g) / nc), h_d + self.dropout((adj_dg @ h_g) / nd)
        elif self.method == "gated":
            gc = (adj_cg @ h_g) / adj_cg.sum(dim=1, keepdim=True).clamp(min=1e-8)
            gd = (adj_dg @ h_g) / adj_dg.sum(dim=1, keepdim=True).clamp(min=1e-8)
            return (h_c + torch.sigmoid(self.gate_c(torch.cat([h_c, gc], -1))) * self.dropout(gc),
                    h_d + torch.sigmoid(self.gate_d(torch.cat([h_d, gd], -1))) * self.dropout(gd))
        elif self.method == "attn":
            # 多头注意力基因聚合: 每个细胞/药物关注其邻居基因
            # h_c: (N_c, d), h_g: (N_g, d), adj_cg: (N_c, N_g) binary mask
            N_c, d = h_c.shape
            N_g = h_g.shape[0]
            h = self.num_heads
            dh = self.head_dim

            # 投影到 Q/K/V 并 reshape 为多头: (N, d) -> (N, h, dh)
            h_c_mh = self.q_proj_c(h_c).view(N_c, h, dh)
            h_d_mh = self.q_proj_d(h_d).view(-1, h, dh)
            h_g_k = self.k_proj(h_g).view(N_g, h, dh)
            h_g_v = self.v_proj(h_g).view(N_g, h, dh)

            # Cell â Gene æ³¨æå
            # scores: (N_c, h, N_g) = (N_c, h, dh) @ (N_g, h, dh)^T
            scores_c = torch.einsum('chd,ghd->chg', h_c_mh, h_g_k) / (dh ** 0.5)
            scores_c = scores_c.masked_fill(adj_cg.unsqueeze(1) == 0, float('-inf'))
            attn_c = F.softmax(scores_c, dim=-1)
            gc = torch.einsum('chg,ghd->chd', attn_c, h_g_v).reshape(N_c, d)

            # Drug â Gene æ³¨æå
            N_d = h_d.shape[0]
            scores_d = torch.einsum('dhd,ghd->dhg', h_d_mh, h_g_k) / (dh ** 0.5)
            scores_d = scores_d.masked_fill(adj_dg.unsqueeze(1) == 0, float('-inf'))
            attn_d = F.softmax(scores_d, dim=-1)
            gd = torch.einsum('dhg,ghd->dhd', attn_d, h_g_v).reshape(N_d, d)

            return h_c + self.dropout(gc), h_d + self.dropout(gd)
        return h_c, h_d

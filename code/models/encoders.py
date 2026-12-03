"""
模态专属自编码器 + 药物多模态编码器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OmicsAutoEncoder(nn.Module):
    """
    组学自编码器：降维 + 重构
    用于转录组/蛋白组/甲基化/CRISPR 各模态
    """
    def __init__(self, input_dim, hidden_dim=256, num_layers=3):
        super().__init__()

        # 编码器
        encoder_layers = []
        input_dim = input_dim.item() if hasattr(input_dim, "item") else input_dim
        hidden_dim = hidden_dim.item() if hasattr(hidden_dim, "item") else hidden_dim
        num_layers = num_layers.item() if hasattr(num_layers, "item") else num_layers
        dims = [input_dim] + [hidden_dim * 2] * (num_layers - 1) + [hidden_dim]
        for i in range(len(dims) - 1):
            encoder_layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims) - 2:
                encoder_layers.append(nn.BatchNorm1d(dims[i+1]))
                encoder_layers.append(nn.ReLU())
                encoder_layers.append(nn.Dropout(0.1))
        self.encoder = nn.Sequential(*encoder_layers)

        # 解码器（用于跨模态重构）
        decoder_layers = []
        dims_rev = [hidden_dim] + [hidden_dim * 2] * (num_layers - 1) + [input_dim]
        for i in range(len(dims_rev) - 1):
            decoder_layers.append(nn.Linear(dims_rev[i], dims_rev[i+1]))
            if i < len(dims_rev) - 2:
                decoder_layers.append(nn.BatchNorm1d(dims_rev[i+1]))
                decoder_layers.append(nn.ReLU())
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        """
        Args:
            x: [batch, input_dim] 原始组学特征
        Returns:
            z: [batch, hidden_dim] 降维嵌入
            x_recon: [batch, input_dim] 重构特征
        """
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return z, x_recon


class DrugMultiModalEncoder(nn.Module):
    """
    药物多模态编码器。
    支持三种编码方案（由 config 控制）:
      - baseline: 仅 Morgan 指纹 MLP
      - advanced: 模拟 MolFormer/GTMP 输出的投影层
      - full: 指纹 + 2D + 3D 交叉注意力融合

    在实际应用中，MolFormer/GTMP/Equiformer
    权重过大无法在普通环境下运行，这里提供接口和
    轻量代理版本用于验证整体架构。
    """
    def __init__(self, config: dict):
        super().__init__()

        d = config.get('hidden_dim', 256)
        fp_dim = config.get('drug_fp_dim', 2048)

        # 指纹编码器
        self.fp_encoder = nn.Sequential(
            nn.Linear(fp_dim, d * 2),
            nn.LayerNorm(d * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
        )

        # 模拟 2D 图像编码器（实质为 MLP 投影）
        self.img_encoder = nn.Sequential(
            nn.Linear(512, d * 2),
            nn.LayerNorm(d * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
        )

        # 模拟 3D 结构编码器
        self.conf_encoder = nn.Sequential(
            nn.Linear(256, d * 2),
            nn.LayerNorm(d * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
        )

        # 跨模态交叉注意力融合
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d, num_heads=4, batch_first=True, dropout=0.1
        )

        # 门控融合
        self.gate_net = nn.Sequential(
            nn.Linear(d * 3, 3),
            nn.Softmax(dim=-1),
        )

        self.output_proj = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, fp_feat, img_feat=None, conf_feat=None):
        """
        Args:
            fp_feat: [batch, fp_dim] Morgan 指纹
            img_feat: [batch, 512] 或 None
            conf_feat: [batch, 256] 或 None
        Returns:
            z_drug: [batch, d] 药物综合嵌入
            aux: dict 各模态嵌入
        """
        # 各模态编码
        z_fp = self.fp_encoder(fp_feat)        # [batch, d]

        if img_feat is not None:
            z_img = self.img_encoder(img_feat)  # [batch, d]
        else:
            z_img = torch.zeros_like(z_fp)

        if conf_feat is not None:
            z_conf = self.conf_encoder(conf_feat)  # [batch, d]
        else:
            z_conf = torch.zeros_like(z_fp)

        # 交叉注意力融合 (三个模态互为 QKV)
        tokens = torch.stack([z_fp, z_img, z_conf], dim=1)  # [batch, 3, d]
        attn_out, _ = self.cross_attn(tokens, tokens, tokens)  # [batch, 3, d]

        # 门控融合: 学习每个模态的贡献权重
        gate_input = torch.cat([z_fp, z_img, z_conf], dim=-1)  # [batch, 3d]
        gate_weights = self.gate_net(gate_input)                # [batch, 3]

        z_fused = (
            gate_weights[:, 0:1] * attn_out[:, 0, :]
            + gate_weights[:, 1:2] * attn_out[:, 1, :]
            + gate_weights[:, 2:3] * attn_out[:, 2, :]
        )

        z_drug = self.norm(self.output_proj(z_fused))

        aux = {
            'z_fp': z_fp,
            'z_img': z_img,
            'z_conf': z_conf,
            'gate_weights': gate_weights,
        }

        return z_drug, aux


class MultiOmicsFusion(nn.Module):
    """
    动态 Dropout + 模态注意力融合层。

    与 MDM-MFL 原第二层基本一致，增加 L_cross 重构。
    """
    def __init__(self, omics_names: list, hidden_dim=256):
        super().__init__()

        self.omics_names = omics_names
        self.num_omics = len(omics_names)
        self.hidden_dim = hidden_dim

        # 可学习的 dropout 概率参数
        self.dropout_logit = nn.Parameter(torch.zeros(1))

        # 模态注意力
        self.modal_attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1),
        )

        # 跨模态重构预测器 (共享主干 + 独立头)
        self.recon_shared = nn.Sequential(
            nn.Linear(hidden_dim * self.num_omics, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.recon_heads = nn.ModuleDict({
            name: nn.Linear(hidden_dim, hidden_dim)
            for name in omics_names
        })

    def forward(self, omics_dict: dict, do_recon: bool = True):
        """
        Args:
            omics_dict: {"transcriptomics": [batch, d], ...}
            do_recon: 是否计算重构损失
        Returns:
            z_fused: [batch, d] 融合特征
            loss_recon: 或 0
            aux: dict
        """
        batch_size = next(iter(omics_dict.values())).size(0)
        device = next(iter(omics_dict.values())).device

        # --- 模态级 dropout ---
        dropout_prob = torch.sigmoid(self.dropout_logit)
        mask = torch.bernoulli(
            (1 - dropout_prob) * torch.ones(self.num_omics, device=device)
        )  # [num_omics]

        # --- 模态注意力 ---
        attn_scores = []
        z_list = []
        for name in self.omics_names:
            z = omics_dict[name]
            score = self.modal_attn(z)  # [batch, 1]
            attn_scores.append(score)
            z_list.append(z)

        attn_weights = torch.softmax(
            torch.cat(attn_scores, dim=1), dim=-1
        )  # [batch, num_omics]

        # 加权融合
        z_fused = sum(
            mask[i].item() * attn_weights[:, i:i+1] * z_list[i]
            for i in range(self.num_omics)
        )

        # --- 跨模态重构损失 ---
        loss_recon = torch.tensor(0.0, device=z_fused.device)
        if do_recon:
            # 用可见模态预测被掩码模态
            visible = torch.cat([
                z_list[i] * mask[i].view(1, 1)  # 掩码为0的模态特征被置0
                for i in range(self.num_omics)
            ], dim=-1)

            h_shared = self.recon_shared(visible)

            for i, name in enumerate(self.omics_names):
                z_pred = self.recon_heads[name](h_shared)
                z_true = z_list[i]
                loss_recon += F.mse_loss(z_pred, z_true.detach())

            loss_recon = loss_recon / self.num_omics

        aux = {
            'dropout_prob': dropout_prob.item(),
            'attn_weights': attn_weights,
            'mask': mask,
        }

        return z_fused, loss_recon, aux

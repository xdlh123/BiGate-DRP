"""
药物多模态编码器 v2
输入: 10 种互补特征 (Morgan/MACCS/2DDesc/Rings/Bonds/Graph/Substructs/MultiScale/Pharm/Shape)
融合: 动态注意力加权 (每种特征学一个权重)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DrugMultiModalEncoderV2(nn.Module):
    """
    药物多模态编码器 v2
    支持任意数量的互补特征，用动态注意力融合。
    """
    def __init__(self, feat_dims: dict, hidden_dim: int = 256):
        """
        Args:
            feat_dims: {"morgan": 2048, "maccs": 166, ...} 每种特征的维度
            hidden_dim: 统一输出维度
        """
        super().__init__()
        self.feat_names = list(feat_dims.keys())
        self.num_feats = len(self.feat_names)
        self.hidden_dim = hidden_dim

        # 每种特征独立的投影头
        self.projectors = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(dim, hidden_dim * 2),
                nn.LayerNorm(hidden_dim * 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
            )
            for name, dim in feat_dims.items()
        })

        # 动态注意力: 学每个特征的重要性权重
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, 1),
        )

        # 跨特征交叉注意力 (可选的，增强特征间交互)
        self.cross_attn = nn.MultiheadAttention(
            hidden_dim, num_heads=4, batch_first=True, dropout=0.05
        )

        # 输出投影
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, feat_dict: dict):
        """
        Args:
            feat_dict: {"morgan": [batch, 2048], "maccs": [batch, 166], ...}
                      所有特征必须有相同的 batch_size
        Returns:
            z_drug: [batch, hidden_dim] 融合后的药物特征
            aux: dict 包含注意力权重等信息
        """
        batch_size = next(iter(feat_dict.values())).size(0)
        device = next(iter(feat_dict.values())).device

        # 1. 各特征独立投影到统一维度
        z_list = []
        proj_feats = {}
        for name in self.feat_names:
            if name in feat_dict:
                z = self.projectors[name](feat_dict[name].to(device))
                z_list.append(z)
                proj_feats[name] = z
            else:
                # 如果缺失，用零填充
                z = torch.zeros(batch_size, self.hidden_dim, device=device)
                z_list.append(z)
                proj_feats[name] = z

        z_stack = torch.stack(z_list, dim=1)  # [batch, num_feats, hidden_dim]

        # 安全保护: 避免极值导致交叉注意力中的 float32 溢出
        z_stack = torch.nan_to_num(z_stack, nan=0.0, posinf=1e4, neginf=-1e4)

        # 2. 跨特征交叉注意力 (增强特征间交互)
        z_attn, _ = self.cross_attn(z_stack, z_stack, z_stack)  # [batch, num_feats, hidden_dim]

        # 3. 动态注意力权重 (基于原始投影特征)
        # 每个特征通过一个小网络学自己的重要性
        attn_scores = []
        for name in self.feat_names:
            # 用原始投影做注意力得分
            score = self.attention(proj_feats[name])  # [batch, 1]
            attn_scores.append(score)
        attn_weights = torch.softmax(torch.cat(attn_scores, dim=-1), dim=-1)  # [batch, num_feats]

        # 4. 加权融合: 用注意力权重对交叉注意力增强后的特征做加权平均
        z_fused = (attn_weights.unsqueeze(-1) * z_attn).sum(dim=1)  # [batch, hidden_dim]

        # 5. 输出投影
        z_drug = self.output_norm(self.output_proj(z_fused))

        aux = {
            'attn_weights': attn_weights,  # [batch, num_feats]
            'z_list': z_list,  # 各特征投影
        }

        return z_drug, aux


class SimpleFusionEncoder(nn.Module):
    """
    简化版: 拼接所有特征 → MLP
    作为对比基线
    """
    def __init__(self, total_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(total_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, x):
        """
        Args:
            x: [batch, total_dim] 拼接后的特征
        Returns:
            z: [batch, hidden_dim]
        """
        return self.encoder(x), {}

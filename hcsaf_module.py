import torch
import torch.nn as nn
import torch.nn.functional as F

class HCSAF_Module(nn.Module):
    """
    Hierarchical Cross-Scale Attention Fusion (HCS-AF) Module.
    长程引导短期跨注意力 + 帧级门控；提供融合特征与分类两种输出。
    """
    def __init__(self, d_model: int, num_heads: int, mlp_dim: int, num_classes: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model

        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=num_heads, dropout=dropout, batch_first=False
        )
        self.norm1 = nn.LayerNorm(d_model)

        self.gate_network = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model),
            nn.Sigmoid()
        )

        # 将分类头拆为 投影层 + 最终分类层，便于导出融合特征
        self.proj_head = nn.Sequential(
            nn.Linear(2 * d_model, mlp_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(mlp_dim, num_classes)

    def fuse_feature(self, short_seq, long_global, frame_global):
        # short_seq: (B, N_short, D); long_global: (B, D); frame_global: (B, D)
        short_seq_t = short_seq.transpose(0, 1)  # (N_short, B, D)
        long_q = long_global.unsqueeze(0)        # (1, B, D)

        refined_short_t, _ = self.cross_attention(query=long_q, key=short_seq_t, value=short_seq_t)
        refined_short = refined_short_t.squeeze(0)                  # (B, D)
        refined_short = self.norm1(refined_short + long_global)     # 残差 + LN

        gate = self.gate_network(frame_global)                      # (B, D)
        gated_short = refined_short * gate
        gated_long = long_global * gate

        fused = torch.cat([gated_short, gated_long], dim=1)         # (B, 2D)
        fusion_feat = self.proj_head(fused)                         # (B, mlp_dim)
        return fusion_feat

    def forward(self, short_seq, long_global, frame_global):
        fusion_feat = self.fuse_feature(short_seq, long_global, frame_global)  # (B, mlp_dim)
        logits = self.cls_head(fusion_feat)                                    # (B, K)
        return logits

    # 兼容：需要直接拿融合特征时调用
    def forward_feature(self, short_seq, long_global, frame_global):
        return self.fuse_feature(short_seq, long_global, frame_global)
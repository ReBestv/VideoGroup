# filepath: e:\machine learn\video\mma_module.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple  # 新增

# 尝试导入 torchvision 的 RAFT-Small
try:
    from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
    _HAS_TV_RAFT = True
except Exception:
    _HAS_TV_RAFT = False

# Enable cuDNN
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

class MMAModule(nn.Module):
    """
    Motion Mismatch Awareness (MMA) Module.
    使用 RAFT-Small 计算光流（可降采样到 flow_hw），与帧特征自运动代理进行对比，输出“不匹配”表征。
    """
    def __init__(self, feature_dim: int, hidden_dim: int, out_dim: int,
                 flow_hw: Optional[Tuple[int, int]] = None):
        """
        flow_hw: (h, w) 若不为 None，则先将 (B,T,C,H,W) 降采样到该分辨率后再计算光流
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.flow_hw = flow_hw
        # RAFT 对最小输入要求：H,W >= 128（因 8x 下采样 + 相关金字塔 >=16）
        self.min_flow_hw = 128

        # RAFT-Small（预训练），仅推理使用
        if _HAS_TV_RAFT:
            try:
                self.flow_model = raft_small(weights=Raft_Small_Weights.DEFAULT).eval()
                for p in self.flow_model.parameters():
                    p.requires_grad = False
            except Exception:
                self.flow_model = None
        else:
            self.flow_model = None

        # 反标准化到 [0,1]（ImageNet 均值方差）
        self.register_buffer("norm_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1))
        self.register_buffer("norm_std",  torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1))

        # 视觉运动序列（光流强度）/ 自运动代理序列（特征余弦距离）
        self.gru_visual = nn.GRU(input_size=1, hidden_size=hidden_dim, batch_first=True)
        self.gru_ego = nn.GRU(input_size=1, hidden_size=hidden_dim, batch_first=True)

        # 不匹配特征投影
        self.mismatch_projector = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim)
        )

    def _downsample_video(self, video_frames: torch.Tensor) -> torch.Tensor:
        """
        video_frames: (B, T, C, H, W) -> 若设置 flow_hw 则降采样到 (B, T, C, h, w)
        """
        if self.flow_hw is None:
            return video_frames
        B, T, C, H, W = video_frames.shape
        x = video_frames.reshape(B * T, C, H, W)
        x = F.interpolate(x, size=self.flow_hw, mode='bilinear', align_corners=False)
        return x.reshape(B, T, C, self.flow_hw[0], self.flow_hw[1])

    def _ensure_min_size(self, v: torch.Tensor) -> torch.Tensor:
        """
        确保用于 RAFT 的输入至少为 (min_flow_hw, min_flow_hw)
        v: (B, T, C, h, w)
        """
        B, T, C, h, w = v.shape
        th, tw = max(h, self.min_flow_hw), max(w, self.min_flow_hw)
        if (h, w) == (th, tw):
            return v
        x = v.reshape(B * T, C, h, w)
        x = F.interpolate(x, size=(th, tw), mode='bilinear', align_corners=False)
        return x.reshape(B, T, C, th, tw)

    def _denormalize_to_01(self, v: torch.Tensor) -> torch.Tensor:
        """
        将 ImageNet 标准化后的张量还原到 [0,1]，并裁剪。
        v: (B, T, C, H, W)
        """
        v = v * self.norm_std + self.norm_mean
        return v.clamp(0.0, 1.0)

    def _compute_flow_magnitude_series(self, v_small_01: torch.Tensor) -> torch.Tensor:
        """
        批量计算相邻帧光流强度均值时间序列。
        v_small_01: (B, T, C, h, w) in [0,1]
        return: (B, T-1, 1)
        """
        B, T, C, h, w = v_small_01.shape
        if T < 2:
            return torch.zeros(B, 0, 1, device=v_small_01.device, dtype=v_small_01.dtype)

        img1 = v_small_01[:, :-1, ...].reshape(-1, C, h, w).contiguous().to(dtype=torch.float32)
        img2 = v_small_01[:, 1:,  ...].reshape(-1, C, h, w).contiguous().to(dtype=torch.float32)

        with torch.no_grad():
            if self.flow_model is not None:
                self.flow_model = self.flow_model.to(v_small_01.device)
                img1 = img1.to(v_small_01.device).contiguous()
                img2 = img2.to(v_small_01.device).contiguous()
                flow = self.flow_model(img1, img2)
                if isinstance(flow, (list, tuple)):
                    flow = flow[-1]
                flow = flow.contiguous()
            else:
                flow = torch.randn(img1.size(0), 2, h, w, device=v_small_01.device)

            # 光流强度 (N, h, w)
            mag = torch.linalg.vector_norm(flow, ord=2, dim=1)
            # 在空间维上取均值（自适应到最后两个维度）
            spatial_dims = tuple(range(1, mag.ndim))  # (1,2)
            mag_mean = mag.mean(dim=spatial_dims)     # (N,)
            series = mag_mean.view(B, T - 1, 1)
        return series

    def forward(self, video_frames: torch.Tensor, frame_features: torch.Tensor) -> torch.Tensor:
        """
        video_frames: (B, T, C, H, W) - 通常已被 ImageNet 标准化
        frame_features: (B, T, D)      - CNN 帧特征
        return: (B, out_dim)
        """
        B, T, D = frame_features.shape

        # 1) 降采样 + 反标准化到 [0,1]
        with torch.no_grad():
            v_small = self._downsample_video(video_frames)     # (B,T,C,h,w) or 原尺寸
            # 仅在使用 RAFT 时强制最小尺寸，避免 “feature maps too small” 报错
            if self.flow_model is not None:
                v_small = self._ensure_min_size(v_small)
            v_small_01 = self._denormalize_to_01(v_small)

        # 2) 视觉运动（光流强度序列，批量计算）
        visual_motion_series = self._compute_flow_magnitude_series(v_small_01)  # (B, T-1, 1)

        # 3) 自运动代理（帧特征余弦距离标量序列）- 不回传到 CNN
        with torch.no_grad():
            ff = frame_features.detach()                        # (B, T, D)
            if T < 2:
                ego_motion_series = torch.zeros(B, 0, 1, device=ff.device, dtype=ff.dtype)
            else:
                f1 = F.normalize(ff[:, :-1, :], p=2, dim=2)     # (B, T-1, D)
                f2 = F.normalize(ff[:, 1:,  :], p=2, dim=2)     # (B, T-1, D)
                cos_sim = (f1 * f2).sum(dim=2)                  # (B, T-1)
                cos_dist = 1.0 - cos_sim
                ego_motion_series = cos_dist.unsqueeze(-1)      # (B, T-1, 1)

        # 4) 双流序列建模
        _, h_visual = self.gru_visual(visual_motion_series)     # (1, B, H)
        _, h_ego = self.gru_ego(ego_motion_series)              # (1, B, H)
        h_visual = h_visual.squeeze(0)                          # (B, H)
        h_ego = h_ego.squeeze(0)                                # (B, H)

        # 5) 不匹配特征与投影
        mismatch_feat = torch.cat([torch.abs(h_visual - h_ego), h_visual * h_ego], dim=1)  # (B, 2H)
        out = self.mismatch_projector(mismatch_feat)             # (B, out_dim)
        return out
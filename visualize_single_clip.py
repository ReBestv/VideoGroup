import os
import math
import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models

# ---------------- 可修改的配置 ----------------
WEIGHTS_PATH = r"./kfold_results/fold1_best.pth"          # 训练得到的权重
VIDEO_PATH   = r"./video_splits_batch/P1/P1Reading/P1Reading_45-50.mp4"
OUT_PATH     = r"./vis_out/2.png"
# 修改为与训练一致的4类
CLASS_NAMES  = ['Base', 'Reading', 'Phone', 'Outward']  # 与训练时顺序一致
# 模型结构参数（需与训练一致）
D_MODEL = 512
NHEAD = 8
NUM_LAYERS = 2
DIM_FEEDFORWARD = 1024
SHORT_WINDOW_SIZE = 4
LONG_WINDOW_SIZE = 16

SEQUENCE_LENGTH = 16   # 均匀采样的帧数
FRAME_SIZE = 224       # 输入尺寸
VIS_FRAMES = 4         # 最多展示的帧数
ALPHA = 0.45           # 叠加透明度
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 归一化参数
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# 关键：有些权重会引用 __main__.Config；提供同名空类并加入白名单，便于安全加载
class Config:
    pass

try:
    import torch.serialization as ts
    if hasattr(ts, "add_safe_globals"):
        ts.add_safe_globals([Config])
except Exception:
    pass

# ---------------- 模型定义 ----------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)  # [max_len, 1, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [seq_len, batch, d_model]
        return x + self.pe[:x.size(0), :]

class FrameAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.attn_fc = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.Tanh(),
            nn.Linear(d_model // 4, 1)
        )

    def forward(self, features):
        # features: [batch, seq_len, d_model]
        attn_scores = self.attn_fc(features)              # [B, S, 1]
        attn_weights = torch.softmax(attn_scores, dim=1)  # [B, S, 1]
        weighted_features = torch.sum(features * attn_weights, dim=1)  # [B, d]
        return weighted_features, attn_weights.squeeze(-1)             # [B,d], [B,S]

class HierarchicalAttentionTransformer(nn.Module):
    def __init__(self, num_classes, d_model, nhead, num_layers,
                 dim_feedforward, short_window_size, long_window_size):
        super().__init__()
        self.d_model = d_model
        self.short_window_size = short_window_size
        self.long_window_size = long_window_size

        try:
            cnn = models.resnet18(weights=None)
        except TypeError:
            cnn = models.resnet18(pretrained=False)
        self.feature_extractor = nn.Sequential(*list(cnn.children())[:-1])  # 去掉FC，保留avgpool
        for p in list(self.feature_extractor.parameters())[:-4]:
            p.requires_grad = False

        self.feature_projection = nn.Linear(512, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        self.short_term_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                       dim_feedforward=dim_feedforward, dropout=0.1,
                                       batch_first=True),
            num_layers=1
        )
        self.long_term_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                       dim_feedforward=dim_feedforward, dropout=0.1,
                                       batch_first=True),
            num_layers=num_layers
        )

        self.attention_pool = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
            nn.Softmax(dim=1)
        )

        self.frame_attention = FrameAttention(d_model)

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(d_model * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def create_sliding_windows(self, features, window_size):
        # features: [B, S, d]
        B, S, D = features.size()
        if S < window_size:
            pad = torch.zeros(B, window_size - S, D, device=features.device)
            features = torch.cat([features, pad], dim=1)
            S = window_size
        windows = []
        for i in range(S - window_size + 1):
            windows.append(features[:, i:i + window_size, :])
        if not windows:
            windows = [features]
        return torch.stack(windows, dim=1)  # [B, num_windows, W, d]

    def forward(self, x):
        # x: [B, S, 3, H, W]
        B, S, C, H, W = x.size()
        x = x.view(B * S, C, H, W)

        feats = self.feature_extractor(x)                  # [B*S, 512, 1, 1]
        feats = feats.view(B, S, -1)                       # [B, S, 512]
        proj = self.feature_projection(feats)              # [B, S, d]
        proj = self.pos_encoder(proj.transpose(0, 1)).transpose(0, 1)

        frame_feat, frame_attn_w = self.frame_attention(proj)  # [B,d], [B,S]

        # 短期
        short_windows = self.create_sliding_windows(proj, self.short_window_size)
        short_batch = short_windows.view(-1, self.short_window_size, self.d_model)
        short_out = self.short_term_transformer(short_batch)      # [*, W, d]
        short_w = self.attention_pool(short_out)                  # [*, W, 1]
        short_feat = torch.sum(short_out * short_w, dim=1)        # [*, d]
        short_feat = short_feat.view(B, -1, self.d_model)         # [B, num_win, d]
        short_w2 = self.attention_pool(short_feat)                # [B, num_win, 1]
        short_final = torch.sum(short_feat * short_w2, dim=1)     # [B, d]

        # 长期
        if S <= self.long_window_size:
            long_in = proj
        else:
            idx = torch.linspace(0, S - 1, self.long_window_size).long()
            long_in = proj[:, idx, :]
        long_out = self.long_term_transformer(long_in)            # [B, *, d]
        long_w = self.attention_pool(long_out)                    # [B, *, 1]
        long_final = torch.sum(long_out * long_w, dim=1)          # [B, d]

        combined = torch.cat([short_final, long_final, frame_feat], dim=1)  # [B, 3d]
        logits = self.classifier(combined)                         # [B, C]
        return logits, {
            "short_attention": short_w2,
            "long_attention": long_w,
            "frame_attention": frame_attn_w
        }

# ---------------- 工具函数 ----------------
def denormalize(img_t: torch.Tensor, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    # img_t: [3,H,W], float
    device = img_t.device
    mean = torch.tensor(mean, device=device).view(3,1,1)
    std  = torch.tensor(std, device=device).view(3,1,1)
    x = img_t * std + mean
    x = (x.clamp(0, 1) * 255.0).byte().cpu().numpy()
    return np.transpose(x, (1,2,0))  # [H,W,3] RGB uint8

def read_video_uniform_frames(path: str, num_frames: int, transform):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"无法打开视频: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total = max(total, 1)
    idxs = np.linspace(0, total - 1, num_frames, dtype=int)

    frames = []
    origs = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            frame = np.zeros((FRAME_SIZE, FRAME_SIZE, 3), dtype=np.uint8)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        origs.append(rgb.copy())
        img = Image.fromarray(rgb)
        frames.append(transform(img))
    cap.release()
    return torch.stack(frames, dim=0), origs  # [T,3,H,W], list[H,W,3]

def load_model(weights_path: str,
               num_classes: int,
               d_model: int, nhead: int, num_layers: int,
               dim_feedforward: int, short_window_size: int,
               long_window_size: int, device: torch.device):
    model = HierarchicalAttentionTransformer(
        num_classes=num_classes, d_model=d_model, nhead=nhead,
        num_layers=num_layers, dim_feedforward=dim_feedforward,
        short_window_size=short_window_size, long_window_size=long_window_size
    ).to(device)

    used = ""
    try:
        ckpt = torch.load(weights_path, map_location=device, weights_only=True)
        used = "weights_only=True"
    except Exception:
        import torch.serialization as ts
        try:
            with ts.safe_globals([Config]):
                ckpt = torch.load(weights_path, map_location=device, weights_only=True)
                used = "weights_only=True + safe_globals([Config])"
        except Exception:
            ckpt = torch.load(weights_path, map_location=device, weights_only=False)
            used = "weights_only=False"

    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        sd = ckpt['model_state_dict']
    elif isinstance(ckpt, dict):
        sd = ckpt
    else:
        sd = ckpt.state_dict()

    model.load_state_dict(sd, strict=True)
    model.eval()
    print(f"已加载权重({used}): {weights_path}")
    return model

def gradcam_on_layer4(model: nn.Module, video_5d: torch.Tensor, target_idx: int, device):
    # video_5d: [1,T,3,H,W]
    model.eval()
    acts = {}
    grads = {}
    layer4 = model.feature_extractor[7]  # ResNet18 layer4

    def fwd_hook(m, i, o):
        acts['v'] = o  # [B*T, C, h, w]
    def bwd_hook(m, gin, gout):
        grads['v'] = gout[0]

    h1 = layer4.register_forward_hook(fwd_hook)
    h2 = layer4.register_full_backward_hook(bwd_hook)

    video_5d = video_5d.to(device)
    model.zero_grad(set_to_none=True)
    logits, _ = model(video_5d)                 # [1,C]
    prob = torch.softmax(logits, dim=1)[0]
    pred_idx = int(prob.argmax().item())
    conf = float(prob[pred_idx].item())
    score = logits[0, target_idx]
    score.backward()

    act = acts['v'].detach()                    # [T, C, h, w] (B=1)
    grad = grads['v'].detach()                  # [T, C, h, w]
    T, C, h, w = act.shape

    weights = grad.mean(dim=(2,3), keepdim=True)   # [T,C,1,1]
    cam = torch.relu((weights * act).sum(dim=1, keepdim=True))  # [T,1,h,w]
    cam = cam.view(T, 1, h, w)
    cam_min = cam.view(T,-1).min(dim=1)[0].view(T,1,1,1)
    cam_max = cam.view(T,-1).max(dim=1)[0].view(T,1,1,1)
    cam = (cam - cam_min) / (cam_max - cam_min + 1e-6)  # [T,1,h,w]

    h1.remove(); h2.remove()
    return cam, pred_idx, conf

def colorize_and_overlay(orig_rgb: np.ndarray, heatmap_01: np.ndarray, alpha: float = ALPHA):
    # orig_rgb: RGB uint8 [H0,W0,3]
    # heatmap_01: float [H,W] or [H0,W0] in [0,1]
    H0, W0, _ = orig_rgb.shape
    hm = heatmap_01
    # 自动缩放热力图到原图尺寸
    if hm.shape[0] != H0 or hm.shape[1] != W0:
        hm = cv2.resize(hm, (W0, H0), interpolation=cv2.INTER_LINEAR)
    hm_u8 = (np.clip(hm, 0.0, 1.0) * 255.0).astype(np.uint8)  # [H0,W0]
    hm_color = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)     # BGR [H0,W0,3]
    base_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(base_bgr, 1.0, hm_color, alpha, 0)
    return hm_color, overlay  # BGR

def save_mosaic(save_path, row_a_imgs, row_b_imgs, row_c_imgs):
    row_a = cv2.hconcat(row_a_imgs)
    row_b = cv2.hconcat(row_b_imgs)
    row_c = cv2.hconcat(row_c_imgs)
    canvas = cv2.vconcat([row_a, row_b, row_c])
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, canvas)

# ---------------- 主流程：可视化单个视频 ----------------
def main():
    if not os.path.isfile(VIDEO_PATH):
        raise FileNotFoundError(f"未找到视频: {VIDEO_PATH}")

    device = torch.device(DEVICE)
    transform = transforms.Compose([
        transforms.Resize((FRAME_SIZE, FRAME_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # 读帧
    seq, orig_list = read_video_uniform_frames(VIDEO_PATH, SEQUENCE_LENGTH, transform)  # [T,3,H,W]
    T, C, H, W = seq.shape
    sample_idx = list(range(T)) if T <= VIS_FRAMES else np.linspace(0, T-1, VIS_FRAMES, dtype=int).tolist()

    # 模型与权重
    model = load_model(
        WEIGHTS_PATH, num_classes=len(CLASS_NAMES),
        d_model=D_MODEL, nhead=NHEAD, num_layers=NUM_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        short_window_size=SHORT_WINDOW_SIZE, long_window_size=LONG_WINDOW_SIZE,
        device=device
    )

    # 先做一次前向获取预测与帧注意力
    with torch.no_grad():
        logits, attn = model(seq.unsqueeze(0).to(device))  # [1,C]
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = int(probs.argmax().item())
        pred_name = CLASS_NAMES[pred_idx]
        pred_conf = float(probs[pred_idx].item())
        frame_attn = attn['frame_attention'][0].detach().cpu().numpy()  # [T]

    # 再做带梯度的前向得到 Grad-CAM（针对预测类别）
    cams, _, _ = gradcam_on_layer4(model, seq.unsqueeze(0), target_idx=pred_idx, device=device)
    cams_up = F.interpolate(cams, size=(H, W), mode='bilinear', align_corners=False).squeeze(1).cpu().numpy()  # [T,H,W]

    # 组装三行拼图
    row_a, row_b, row_c = [], [], []
    for j, idx in enumerate(sample_idx):
        rgb = orig_list[idx]  # RGB uint8
        hm_color, overlay = colorize_and_overlay(rgb, cams_up[idx], alpha=ALPHA)
        # 标注帧注意力
        cv2.putText(overlay, f"attn={frame_attn[idx]:.2f}", (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2, cv2.LINE_AA)
        row_a.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        row_b.append(hm_color)
        row_c.append(overlay)

    save_mosaic(OUT_PATH, row_a, row_b, row_c)
    print(f"预测: {pred_name} (置信度={pred_conf:.3f}) | 可视化已保存: {OUT_PATH}")

if __name__ == "__main__":
    main()
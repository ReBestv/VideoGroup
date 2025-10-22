import os
import math
import argparse
from typing import List

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import numpy as np
from PIL import Image

# 可选：注释掉 matplotlib 相关（仅当你想看注意力可视化时再加）
# import matplotlib.pyplot as plt

# ---------------- Config 与默认参数 ----------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
DEFAULT_CLASS_NAMES = ['Other', 'Reading', 'Phone']

# 关键修复：提供模块级同名类，并加入安全白名单
class Config:
    pass

try:
    import torch.serialization as ts
    if hasattr(ts, "add_safe_globals"):
        ts.add_safe_globals([Config])
except Exception:
    pass

# ---------------- 位置编码 ----------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)  # [max_len, 1, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [seq_len, batch, d_model]
        return x + self.pe[:x.size(0), :]

# ---------------- 帧级注意力 ----------------
class FrameAttention(nn.Module):
    def __init__(self, d_model):
        super(FrameAttention, self).__init__()
        self.attn_fc = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.Tanh(),
            nn.Linear(d_model // 4, 1)
        )

    def forward(self, features):
        # features: [batch, seq_len, d_model]
        attn_scores = self.attn_fc(features)                 # [batch, seq_len, 1]
        attn_weights = torch.softmax(attn_scores, dim=1)     # [batch, seq_len, 1]
        weighted_features = torch.sum(features * attn_weights, dim=1)  # [batch, d_model]
        return weighted_features, attn_weights.squeeze(-1)   # (batch, d_model), (batch, seq_len)

# ---------------- 分层注意力 Transformer（与训练时一致） ----------------
class HierarchicalAttentionTransformer(nn.Module):
    def __init__(self, num_classes, d_model, nhead, num_layers,
                 dim_feedforward, short_window_size, long_window_size):
        super(HierarchicalAttentionTransformer, self).__init__()
        self.d_model = d_model
        self.short_window_size = short_window_size
        self.long_window_size = long_window_size

        # CNN 特征（与训练阶段保持一致以确保能加载权重）
        try:
            cnn = models.resnet18(weights=None)
        except TypeError:
            cnn = models.resnet18(pretrained=False)
        self.feature_extractor = nn.Sequential(*list(cnn.children())[:-1])  # 去掉FC
        for param in list(self.feature_extractor.parameters())[:-4]:
            param.requires_grad = False

        self.feature_projection = nn.Linear(512, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        self.short_term_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=0.1,
                batch_first=True
            ),
            num_layers=1
        )
        self.long_term_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=0.1,
                batch_first=True
            ),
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
        # features: [batch, seq_len, d_model]
        batch_size, seq_len, d_model = features.size()
        if seq_len < window_size:
            padding = torch.zeros(batch_size, window_size - seq_len, d_model, device=features.device)
            features = torch.cat([features, padding], dim=1)
            seq_len = window_size

        windows = []
        for i in range(seq_len - window_size + 1):
            window = features[:, i:i+window_size, :]
            windows.append(window)
        if not windows:
            windows = [features]
        windows = torch.stack(windows, dim=1)  # [batch, num_windows, window, d_model]
        return windows

    def forward(self, x):
        # x: [batch, seq, 3, H, W]
        batch_size, sequence_length, c, h, w = x.size()
        x = x.view(batch_size * sequence_length, c, h, w)

        cnn_features = self.feature_extractor(x)                      # [B*S, 512, 1, 1]
        cnn_features = cnn_features.view(batch_size, sequence_length, -1)  # [B, S, 512]
        projected_features = self.feature_projection(cnn_features)    # [B, S, d]
        projected_features = self.pos_encoder(projected_features.transpose(0, 1)).transpose(0, 1)

        # 帧级注意力
        frame_attn_feature, frame_attn_weights = self.frame_attention(projected_features)

        # 短期
        short_term_windows = self.create_sliding_windows(projected_features, self.short_window_size)
        short_window_batch = short_term_windows.view(-1, self.short_window_size, self.d_model)
        short_term_output = self.short_term_transformer(short_window_batch)
        short_attention_weights = self.attention_pool(short_term_output)
        short_window_features = torch.sum(short_term_output * short_attention_weights, dim=1)
        short_window_features = short_window_features.view(batch_size, -1, self.d_model)
        short_attention_weights_final = self.attention_pool(short_window_features)
        short_term_final = torch.sum(short_window_features * short_attention_weights_final, dim=1)

        # 长期
        if sequence_length <= self.long_window_size:
            long_term_input = projected_features
        else:
            indices = torch.linspace(0, sequence_length - 1, self.long_window_size).long()
            long_term_input = projected_features[:, indices, :]
        long_term_output = self.long_term_transformer(long_term_input)
        long_attention_weights = self.attention_pool(long_term_output)
        long_term_final = torch.sum(long_term_output * long_attention_weights, dim=1)

        # 融合
        combined_features = torch.cat([short_term_final, long_term_final, frame_attn_feature], dim=1)
        output = self.classifier(combined_features)
        return output, {
            'short_attention': short_attention_weights_final,
            'long_attention': long_attention_weights,
            'frame_attention': frame_attn_weights
        }

# ---------------- 单类视频数据集 ----------------
class SingleClassVideoDataset(Dataset):
    def __init__(self, video_dir: str, transform, sequence_length: int, label_index: int):
        super().__init__()
        self.video_dir = video_dir
        self.transform = transform
        self.sequence_length = sequence_length
        self.label_index = label_index

        if not os.path.isdir(video_dir):
            raise FileNotFoundError(f"未找到视频目录: {video_dir}")

        exts = ('.mp4', '.avi', '.mov', '.webm', '.mkv')
        self.files = [os.path.join(video_dir, f) for f in os.listdir(video_dir)
                      if f.lower().endswith(exts)]
        self.files.sort()

        if len(self.files) == 0:
            raise RuntimeError(f"目录中未找到视频文件: {video_dir}")

    def __len__(self):
        return len(self.files)

    def _read_video_uniform_frames(self, path: str, num_frames: int):
        import cv2
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"无法打开视频: {path}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total_frames = max(total_frames, 1)
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                # 用黑帧补齐
                frame = np.zeros((224, 224, 3), dtype=np.uint8)
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if self.transform:
                img = self.transform(img)  # [3, H, W]
            frames.append(img)
        cap.release()
        # [T, 3, H, W]
        return torch.stack(frames, dim=0)

    def __getitem__(self, idx):
        video_path = self.files[idx]
        frames = self._read_video_uniform_frames(video_path, self.sequence_length)
        label = torch.tensor(self.label_index, dtype=torch.long)
        return frames, label, video_path

# ---------------- 评测逻辑 ----------------
def load_model(weights_path: str,
               num_classes: int = 2,
               d_model: int = 512,
               nhead: int = 8,
               num_layers: int = 2,
               dim_feedforward: int = 1024,
               short_window_size: int = 4,
               long_window_size: int = 16,
               device: torch.device = torch.device('cpu')):
    model = HierarchicalAttentionTransformer(
        num_classes=num_classes,
        d_model=d_model,
        nhead=nhead,
        num_layers=num_layers,
        dim_feedforward=dim_feedforward,
        short_window_size=short_window_size,
        long_window_size=long_window_size
    ).to(device)

    used = ""
    try:
        ckpt = torch.load(weights_path, map_location=device, weights_only=True)
        used = "weights_only=True"
    except Exception:
        # 再次尝试：在上下文中添加 safe_globals
        import torch.serialization as ts
        try:
            with ts.safe_globals([Config]):
                ckpt = torch.load(weights_path, map_location=device, weights_only=True)
                used = "weights_only=True + safe_globals([Config])"
        except Exception:
            # 最后手段：不安全加载（仅在你信任权重来源时）
            ckpt = torch.load(weights_path, map_location=device, weights_only=False)
            used = "weights_only=False"

    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        state_dict = ckpt['model_state_dict']
    elif isinstance(ckpt, dict):
        state_dict = ckpt
    else:
        state_dict = ckpt.state_dict()

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"已加载权重: {weights_path} ({used})")
    return model

def evaluate_single_class(model: nn.Module,
                          dataloader: DataLoader,
                          class_names: List[str],
                          target_label_idx: int,
                          device: torch.device):
    total = 0
    correct = 0
    per_class_counts = np.zeros(len(class_names), dtype=int)

    softmax = nn.Softmax(dim=1)

    with torch.no_grad():
        for batch in dataloader:
            sequences, labels, paths = batch
            sequences = sequences.to(device)  # [B, T, 3, H, W]
            outputs, _ = model(sequences)     # [B, C]
            probs = softmax(outputs)          # [B, C]
            confs, preds = torch.max(probs, dim=1)  # [B], [B]

            for i in range(sequences.size(0)):
                total += 1
                pred_idx = int(preds[i].item())
                per_class_counts[pred_idx] += 1
                conf = float(confs[i].item())
                is_ok = (pred_idx == target_label_idx)
                correct += int(is_ok)
                print(f"[{total:04d}] {os.path.basename(paths[i])} -> 预测: {class_names[pred_idx]} "
                      f"(置信度={conf:.3f}) {'✓' if is_ok else '✗'}")

    acc = correct / max(1, total)
    print("\n----------- 汇总 -----------")
    print(f"目标类别: {class_names[target_label_idx]}")
    print(f"样本总数: {total}")
    print(f"预测正确: {correct}")
    print(f"准确率  : {acc:.4f}")
    print("各类别预测计数:")
    for i, name in enumerate(class_names):
        print(f"- {name}: {per_class_counts[i]}")
    return acc

def parse_args():
    parser = argparse.ArgumentParser(description="对单一类别的视频做模型推理与准确率评估")
    parser.add_argument("--weights", type=str, required=True, help="训练好模型的权重文件路径（.pth）")
    parser.add_argument("--video_dir", type=str, required=True, help="单一类别视频所在目录（目录下全是该类视频）")
    parser.add_argument("--class_name", type=str, required=True, help="该目录对应的类别名（需在 class_names 列表中）")
    parser.add_argument("--class_names", type=str, default=",".join(DEFAULT_CLASS_NAMES),
                        help=f"逗号分隔的类别名列表，顺序需与训练一致，默认: {DEFAULT_CLASS_NAMES}")
    parser.add_argument("--sequence_length", type=int, default=16, help="每个视频均匀采样的帧数")
    parser.add_argument("--frame_size", type=int, default=224, help="输入帧尺寸（短边）")
    parser.add_argument("--batch_size", type=int, default=4, help="推理批大小")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader 的工作进程数（Windows 建议 0）")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="运行设备")
    # 模型结构（需与训练时一致）
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dim_feedforward", type=int, default=1024)
    parser.add_argument("--short_window_size", type=int, default=4)
    parser.add_argument("--long_window_size", type=int, default=16)
    return parser.parse_args()

def main():
    # 允许在此处直接修改关键参数；将 OVERRIDE_IN_MAIN 设为 False 则使用命令行参数
    OVERRIDE_IN_MAIN = True
    quick_cfg = {
        "weights": r"hierarchical_transformer.pth",
        "video_dir": r"./video_splits_batch/P2/P2phone",  # 示例路径，按你的数据修改
        "class_name": "Phone",                            # 要评测的单一类别
        "class_names": "Other,Reading,Phone,Outward",             # 与训练时顺序一致
        "sequence_length": 16,
        "frame_size": 224,
        "batch_size": 4,
        "num_workers": 0,
        "device": "auto",
        "d_model": 512,
        "nhead": 8,
        "num_layers": 2,
        "dim_feedforward": 1024,
        "short_window_size": 4,
        "long_window_size": 16,
    }

    if OVERRIDE_IN_MAIN:
        args = argparse.Namespace(
            weights=quick_cfg["weights"],
            video_dir=quick_cfg["video_dir"],
            class_name=quick_cfg["class_name"],
            class_names=",".join(quick_cfg["class_names"]) if isinstance(quick_cfg["class_names"], (list, tuple)) else str(quick_cfg["class_names"]),
            sequence_length=quick_cfg["sequence_length"],
            frame_size=quick_cfg["frame_size"],
            batch_size=quick_cfg["batch_size"],
            num_workers=quick_cfg["num_workers"],
            device=quick_cfg["device"],
            d_model=quick_cfg["d_model"],
            nhead=quick_cfg["nhead"],
            num_layers=quick_cfg["num_layers"],
            dim_feedforward=quick_cfg["dim_feedforward"],
            short_window_size=quick_cfg["short_window_size"],
            long_window_size=quick_cfg["long_window_size"],
        )
    else:
        args = parse_args()

    class_names = [s.strip() for s in args.class_names.split(",") if s.strip()]
    if len(class_names) < 2:
        raise ValueError("class_names 至少应包含两个类别，并与训练时顺序一致。")

    if args.class_name not in class_names:
        raise ValueError(f"class_name '{args.class_name}' 不在 class_names {class_names} 中，请确认顺序与训练一致。")

    target_label_idx = class_names.index(args.class_name)

    # 设备
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # 预处理
    transform = transforms.Compose([
        transforms.Resize((args.frame_size, args.frame_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    # 数据集
    dataset = SingleClassVideoDataset(
        video_dir=args.video_dir,
        transform=transform,
        sequence_length=args.sequence_length,
        label_index=target_label_idx
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    # 模型
    model = load_model(
        weights_path=args.weights,
        num_classes=len(class_names),
        d_model=args.d_model,
        nhead=args.nhead,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        short_window_size=args.short_window_size,
        long_window_size=args.long_window_size,
        device=device
    )

    print(f"设备: {device} | 类别列表: {class_names} | 目标类别: {args.class_name}")
    print(f"视频数: {len(dataset)} | 每视频采样帧数: {args.sequence_length}")
    evaluate_single_class(model, loader, class_names, target_label_idx, device)

if __name__ == "__main__":
    main()
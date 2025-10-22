import os
import math
import random
from PIL import Image
import numpy as np
import cv2
from typing import List, Dict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# ==================== 配置参数 ====================
class Config:
    # 类别顺序决定索引，需与子目录名称一致
    class_names = ['Base','Reading','Phone','Outward']
    num_classes = len(class_names)

    # 数据根目录：内部结构 data_root/Other/*.mp4, data_root/Reading/*.mp4 ...
    data_root = "VideoData/all"   # 修改为你的单一根目录

    # 随机划分
    val_ratio = 0.2               # 验证集比例
    random_seed = 42              # 划分复现

    # 采样与模型
    frame_size = 224
    sequence_length = 16
    d_model = 512
    nhead = 8
    num_layers = 2
    dim_feedforward = 1024
    short_window_size = 4
    long_window_size = 16

    # 训练
    batch_size = 32
    num_epochs = 100
    learning_rate = 1e-4
    weight_decay = 0.01
    grad_clip = 1.0

    # 早停
    early_stop_patience = 10
    early_stop_min_delta = 0.0005

    # DataLoader
    num_workers = 0  # Windows 建议 0~2
    pin_memory = True

    # 其它
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_ckpt = "hierarchical_transformer_randomsplit.pth"
    curve_png = "training_curve.png"
    limit_per_class = None  # 可设为小整数做快速过拟合测试(例如 20)

config = Config()

# ==================== 位置编码 ====================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position*div_term)
        pe[:, 1::2] = torch.cos(position*div_term)
        pe = pe.unsqueeze(0).transpose(0,1)  # [max_len,1,d]
        self.register_buffer('pe', pe)
    def forward(self, x):
        return x + self.pe[:x.size(0)]

# ==================== 帧级注意力 ====================
class FrameAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model//4),
            nn.Tanh(),
            nn.Linear(d_model//4,1)
        )
    def forward(self, features):
        # features: [B,S,d]
        scores = self.fc(features)          # [B,S,1]
        weights = torch.softmax(scores,1)   # [B,S,1]
        pooled = (features*weights).sum(1)  # [B,d]
        return pooled, weights.squeeze(-1)

# ==================== 模型 ====================
class HierarchicalAttentionTransformer(nn.Module):
    def __init__(self, num_classes, d_model, nhead, num_layers,
                 dim_feedforward, short_window_size, long_window_size):
        super().__init__()
        self.d_model = d_model
        self.short_window_size = short_window_size
        self.long_window_size = long_window_size

        try:
            cnn = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        except Exception:
            cnn = models.resnet18(pretrained=True)
        self.feature_extractor = nn.Sequential(*list(cnn.children())[:-1])  # 去掉FC
        for p in list(self.feature_extractor.parameters())[:-4]:
            p.requires_grad = False

        self.feature_projection = nn.Linear(512, d_model)
        self.pos_encoder = PositionalEncoding(d_model)

        self.short_term_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                       dim_feedforward=dim_feedforward,
                                       dropout=0.1, batch_first=True),
            num_layers=1
        )
        self.long_term_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                       dim_feedforward=dim_feedforward,
                                       dropout=0.1, batch_first=True),
            num_layers=num_layers
        )
        self.attention_pool = nn.Sequential(
            nn.Linear(d_model,64),
            nn.Tanh(),
            nn.Linear(64,1),
            nn.Softmax(dim=1)
        )
        self.frame_attention = FrameAttention(d_model)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(d_model*3,256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256,64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64,num_classes)
        )

    def create_sliding_windows(self, feats, window_size):
        # feats: [B,S,d]
        B,S,D = feats.shape
        if S < window_size:
            pad = torch.zeros(B, window_size-S, D, device=feats.device)
            feats = torch.cat([feats, pad], 1)
            S = window_size
        windows = []
        for i in range(S-window_size+1):
            windows.append(feats[:, i:i+window_size, :])
        if not windows:
            windows = [feats]
        return torch.stack(windows,1)  # [B,N,W,d]

    def forward(self, x):
        # x: [B,S,3,H,W]
        B,S,C,H,W = x.shape
        x_ = x.view(B*S,C,H,W)
        f = self.feature_extractor(x_)             # [B*S,512,1,1]
        f = f.view(B,S,512)
        proj = self.feature_projection(f)          # [B,S,d]
        proj = self.pos_encoder(proj.transpose(0,1)).transpose(0,1)

        # 帧级注意力
        frame_feat, frame_w = self.frame_attention(proj)

        # 短期
        short_wins = self.create_sliding_windows(proj, self.short_window_size) # [B,N,W,d]
        short_batch = short_wins.view(-1, self.short_window_size, self.d_model)
        short_out = self.short_term_transformer(short_batch)
        short_alpha = self.attention_pool(short_out)                # [B*N,W,1]
        short_pool = (short_out * short_alpha).sum(1)               # [B*N,d]
        short_pool = short_pool.view(B,-1,self.d_model)             # [B,N,d]
        short_alpha2 = self.attention_pool(short_pool)              # [B,N,1]
        short_final = (short_pool * short_alpha2).sum(1)            # [B,d]

        # 长期
        if S <= self.long_window_size:
            long_in = proj
        else:
            idx = torch.linspace(0, S-1, self.long_window_size).long()
            long_in = proj[:, idx, :]
        long_out = self.long_term_transformer(long_in)
        long_alpha = self.attention_pool(long_out)                  # [B,L,1]
        long_final = (long_out * long_alpha).sum(1)                 # [B,d]

        fused = torch.cat([short_final, long_final, frame_feat],1)  # [B,3d]
        logits = self.classifier(fused)
        return logits, {
            "short_attention": short_alpha2,
            "long_attention": long_alpha,
            "frame_attention": frame_w
        }

# ==================== 数据集（基于样本列表） ====================
class VideoDataset(Dataset):
    def __init__(self, samples: List[Dict], sequence_length, transform):
        self.samples = samples
        self.sequence_length = sequence_length
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def _read_video_uniform(self, path):
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"无法打开视频: {path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total = max(total, 1)
        idxs = np.linspace(0, total-1, self.sequence_length, dtype=int)
        frames = []
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if not ok or frame is None:
                frame = np.zeros((config.frame_size, config.frame_size, 3), dtype=np.uint8)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            frames.append(self.transform(img) if self.transform else transforms.ToTensor()(img))
        cap.release()
        return torch.stack(frames,0)  # [T,3,H,W]

    def __getitem__(self, idx):
        item = self.samples[idx]
        seq = self._read_video_uniform(item["video_path"])
        return seq, item["label"]

# ==================== 数据划分 ====================
def build_random_split():
    random.seed(config.random_seed)
    samples_all = []
    print("扫描数据目录...")
    for class_idx, cls in enumerate(config.class_names):
        cls_dir = os.path.join(config.data_root, cls)
        if not os.path.isdir(cls_dir):
            print(f"[警告] 缺少类别目录: {cls_dir}")
            continue
        files = [f for f in os.listdir(cls_dir)
                 if f.lower().endswith(('.mp4','.avi','.mov','.mkv','.webm'))]
        files.sort()
        if config.limit_per_class:
            files = files[:config.limit_per_class]
        for f in files:
            samples_all.append({
                "video_path": os.path.join(cls_dir, f),
                "label": class_idx
            })
        print(f"  {cls}: {len(files)} 个视频")

    # 分层拆分
    train_samples = []
    val_samples = []
    counts_train = {c:0 for c in config.class_names}
    counts_val = {c:0 for c in config.class_names}

    by_class = {i: [] for i in range(len(config.class_names))}
    for s in samples_all:
        by_class[s["label"]].append(s)
    for label, lst in by_class.items():
        random.shuffle(lst)
        n_total = len(lst)
        n_val = max(1, int(n_total * config.val_ratio)) if n_total > 0 else 0
        val_subset = lst[:n_val]
        train_subset = lst[n_val:]
        for v in val_subset:
            val_samples.append(v)
        for t in train_subset:
            train_samples.append(t)
        counts_train[config.class_names[label]] = len(train_subset)
        counts_val[config.class_names[label]] = len(val_subset)

    print("\n划分结果:")
    for c in config.class_names:
        print(f"  {c}: train={counts_train[c]}  val={counts_val[c]}")
    print(f"总计: train={len(train_samples)}  val={len(val_samples)}\n")
    return train_samples, val_samples

# ==================== 训练函数 ====================
def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler):
    train_losses = []
    val_accuracies = []
    best_acc = 0.0
    best_wts = None
    patience_counter = 0

    for epoch in range(1, config.num_epochs+1):
        model.train()
        running_loss = 0.0
        # 训练一个 epoch
        for seqs, labels in train_loader:
            seqs = seqs.to(config.device)
            labels = labels.to(config.device)
            optimizer.zero_grad()
            outputs, _ = model(seqs)
            loss = criterion(outputs, labels)
            loss.backward()
            if config.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()
            running_loss += loss.item() * seqs.size(0)

        # 计算平均训练损失
        epoch_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_loss)

        # 验证
        model.eval()
        val_preds = []
        val_true = []
        with torch.no_grad():
            for seqs, labels in val_loader:
                seqs = seqs.to(config.device)
                labels = labels.to(config.device)
                outputs, _ = model(seqs)
                _, preds = torch.max(outputs,1)
                val_preds.extend(preds.cpu().numpy())
                val_true.extend(labels.cpu().numpy())
        val_acc = accuracy_score(val_true, val_preds)
        val_accuracies.append(val_acc)

        if scheduler:
            scheduler.step()

        print(f"第{epoch}/{config.num_epochs}轮 | 训练损失: {epoch_loss:.4f} | 验证准确率: {val_acc:.4f}")

        # 早停监控
        if val_acc > best_acc + config.early_stop_min_delta:
            best_acc = val_acc
            best_wts = model.state_dict().copy()
            patience_counter = 0
            print(f"  => 提升, 新最佳准确率: {best_acc:.4f}")
        else:
            patience_counter += 1
            print(f"  无显著提升 ({patience_counter}/{config.early_stop_patience})")
            if patience_counter >= config.early_stop_patience:
                print("  触发早停.")
                break

    if best_wts:
        model.load_state_dict(best_wts)

    # 曲线
    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(train_losses,'-o')
    plt.title("Training Loss")
    plt.subplot(1,2,2)
    plt.plot(val_accuracies,'-o')
    plt.title("Validation Accuracy")
    plt.tight_layout()
    plt.savefig(config.curve_png)
    plt.close()
    print(f"训练曲线已保存 {config.curve_png}")
    return model, best_acc

# ==================== 注意力可视化 ====================
def visualize_attention(model, dataloader, num_examples=3):
    model.eval()
    shown = 0
    with torch.no_grad():
        for seqs, labels in dataloader:
            seqs = seqs.to(config.device)
            outputs, attn = model(seqs)
            batch = seqs.size(0)
            frame_attn = attn["frame_attention"].cpu().numpy()
            for i in range(batch):
                if shown >= num_examples:
                    return
                plt.figure(figsize=(5,3))
                plt.bar(range(len(frame_attn[i])), frame_attn[i])
                plt.title(f"Frame Attention - True:{config.class_names[labels[i].item()]}")
                plt.tight_layout()
                plt.savefig(f"frame_attention_{shown}.png")
                plt.close()
                shown += 1

# ==================== 主流程 ====================
def main():
    print(f"设备: {config.device}")
    print("类别与索引:")
    for i,c in enumerate(config.class_names):
        print(f"  {i}: {c}")

    train_samples, val_samples = build_random_split()
    if len(train_samples)==0 or len(val_samples)==0:
        raise RuntimeError("划分结果为空，检查 data_root / 类别目录 / limit_per_class 设置。")

    transform = transforms.Compose([
        transforms.Resize((config.frame_size, config.frame_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    train_dataset = VideoDataset(train_samples, config.sequence_length, transform)
    val_dataset   = VideoDataset(val_samples,   config.sequence_length, transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory
    )

    model = HierarchicalAttentionTransformer(
        num_classes=config.num_classes,
        d_model=config.d_model,
        nhead=config.nhead,
        num_layers=config.num_layers,
        dim_feedforward=config.dim_feedforward,
        short_window_size=config.short_window_size,
        long_window_size=config.long_window_size
    ).to(config.device)

    print(f"可训练参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.num_epochs)

    print("开始训练...")
    model, best_acc = train_model(model, train_loader, val_loader,
                                  criterion, optimizer, scheduler)
    print(f"最佳验证准确率: {best_acc:.4f}")

    # 保存
    torch.save({
        "model_state_dict": model.state_dict(),
        "class_names": config.class_names,
        "best_accuracy": best_acc,
        "config": {
            "d_model": config.d_model,
            "nhead": config.nhead,
            "num_layers": config.num_layers,
            "short_window": config.short_window_size,
            "long_window": config.long_window_size,
            "sequence_length": config.sequence_length
        }
    }, config.out_ckpt)
    print(f"模型已保存: {config.out_ckpt}")

    # 验证结果
    model.eval()
    all_preds = []
    all_true = []
    with torch.no_grad():
        for seqs, labels in val_loader:
            seqs = seqs.to(config.device)
            labels = labels.to(config.device)
            outputs, _ = model(seqs)
            _, preds = torch.max(outputs,1)
            all_preds.extend(preds.cpu().numpy())
            all_true.extend(labels.cpu().numpy())
    print("\n分类报告:")
    print(classification_report(all_true, all_preds, target_names=config.class_names))

    print("可视化部分注意力权重...")
    visualize_attention(model, val_loader, num_examples=4)
    print("完成。")

if __name__ == "__main__":
    main()
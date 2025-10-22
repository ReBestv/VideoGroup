import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms, models
from torchvision.transforms import InterpolationMode
import os, math, random, re
from PIL import Image
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from tqdm import tqdm
import torch.backends.cudnn as cudnn
from hcsaf_module import HCSAF_Module
from mma_module import MMAModule


# ============ 配置 ============
class Config:
    class_names = ['Base','Reading','Phone','Outward']
    num_classes = len(class_names)
    frame_size = 224
    d_model = 512
    nhead = 8
    num_layers = 2
    dim_feedforward = 1024
    #视频分辨率与长度
    sequence_length = 48
    short_window_size = 8
    long_window_size = 32
    batch_size = 12
    num_epochs = 40
    learning_rate = 1e-4
    weight_decay = 0.03  # 原为0.01
    grad_clip = 1.0
    # 早停
    early_stop_patience = 8
    early_stop_min_delta = 0.001
    # 划分
    split_mode = 'groupkfold'
    n_splits = 5  # 改为5折
    random_seed = 42
    data_root = "VideoData/all"
    # DataLoader
    num_workers = 2
    pin_memory = True
    prefetch_factor = 2
    persistent_workers = True
    # 精度/内存
    amp = True
    channels_last = True
    # 设备与输出目录
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = "kfold_results"
    # 进度条开关（新增）
    show_progress = True

    # 数据增强/时序抖动（若之前未定义，补上默认值）
    use_color_jitter = True
    use_random_erasing = True
    hflip_prob = 0.5
    randcrop_scale = (0.8, 1.0)
    temporal_jitter = True
    temporal_jitter_max = 2

    # 新增：更强的数据增强与细节
    use_randaugment = True
    randaugment_num_ops = 2
    randaugment_magnitude = 12  # 增强幅度提升
    color_jitter_p = 0.8
    random_rotation_deg = 10
    use_random_perspective = True
    perspective_distortion = 0.3
    perspective_p = 0.5
    random_grayscale_p = 0.1
    gaussian_blur_p = 0.2
    gaussian_blur_kernel = (3, 3)

    # MixUp / CutMix（原有）+ 分阶段启用（新增）
    use_mixup_cutmix = True
    mixup_alpha = 0.4
    cutmix_alpha = 0.4
    p_mixup = 0.3
    p_cutmix = 0.2
    mix_warmup_epochs = 0
    mix_off_epoch = 999  # 训练全程都用

    # Label smoothing（新增）
    label_smoothing = 0.1

    # MMA 分支开关与维度（新增）
    mma_enable = True
    mma_hidden_dim = 64
    mma_out_dim = 128
    # 新增：光流降采样目标分辨率（None 表示不降采样）
    mma_flow_hw = (128, 128)
config = Config()
os.makedirs(config.out_dir, exist_ok=True)
random.seed(config.random_seed)
np.random.seed(config.random_seed)
torch.manual_seed(config.random_seed)

# ============ 位置编码 ============
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0,max_len).float().unsqueeze(1)
        div_term = torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))
        pe[:,0::2] = torch.sin(position*div_term)
        pe[:,1::2] = torch.cos(position*div_term)
        pe = pe.unsqueeze(0).transpose(0,1)
        self.register_buffer('pe',pe)
    def forward(self,x):
        return x + self.pe[:x.size(0)]

# ============ 帧级注意力 ============
class FrameAttention(nn.Module):
    def __init__(self,d_model):
        super().__init__()
        self.attn_fc = nn.Sequential(
            nn.Linear(d_model,d_model//4),
            nn.Tanh(),
            nn.Linear(d_model//4,1)
        )
    def forward(self, features):
        scores = self.attn_fc(features)          # [B,S,1]
        weights = torch.softmax(scores,dim=1)    # [B,S,1]
        weighted = (features*weights).sum(1)     # [B,d]
        return weighted, weights.squeeze(-1)

# ============ 模型 ============
class HierarchicalAttentionTransformer(nn.Module):
    def __init__(self,num_classes,d_model,nhead,num_layers,dim_feedforward,short_window_size,long_window_size):
        super().__init__()
        self.d_model = d_model
        self.short_window_size = short_window_size
        self.long_window_size = long_window_size
        try:
            cnn = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        except:
            cnn = models.resnet18(pretrained=True)
        self.feature_extractor = nn.Sequential(*list(cnn.children())[:-1])
        for p in list(self.feature_extractor.parameters())[:-4]:
            p.requires_grad = False
        self.feature_projection = nn.Linear(512,d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.short_term_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                       dim_feedforward=dim_feedforward,
                                       dropout=0.3, batch_first=True),  # Dropout提升
            num_layers=1
        )
        self.long_term_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                       dim_feedforward=dim_feedforward,
                                       dropout=0.3, batch_first=True),  # Dropout提升
            num_layers=num_layers
        )
        self.attention_pool = nn.Sequential(
            nn.Linear(d_model,64),
            nn.Tanh(),
            nn.Linear(64,1),
            nn.Softmax(dim=1)
        )
        self.frame_attention = FrameAttention(d_model)

        # HCSAF 融合模块（保留）
        self.fusion_and_classifier = HCSAF_Module(
            d_model=d_model,
            num_heads=nhead,
            mlp_dim=dim_feedforward,
            num_classes=num_classes,
            dropout=0.1
        )

        # MMA 分支（新增）
        if getattr(config, "mma_enable", True):
            # 这里采用 ResNet 特征维度 512 作为特征序列输入
            self.mma_module = MMAModule(
                feature_dim=512,
                hidden_dim=config.mma_hidden_dim,
                out_dim=config.mma_out_dim,
                flow_hw=getattr(config, "mma_flow_hw", None)  # 传入降采样尺寸
            )
            # 最终分类器：融合(HCSAF的 mlp_dim) + MMA(out_dim)
            self.final_classifier = nn.Linear(dim_feedforward + config.mma_out_dim, num_classes)
        else:
            self.mma_module = None
            self.final_classifier = None

    def create_sliding_windows(self, feats, W):
        B,S,D = feats.shape
        if S < W:
            pad = torch.zeros(B,W-S,D,device=feats.device)
            feats = torch.cat([feats,pad],1)
            S = W
        wins=[]
        for i in range(S-W+1):
            wins.append(feats[:,i:i+W,:])
        if not wins:
            wins=[feats]
        return torch.stack(wins,1)

    def forward(self,x):
        B,S,C,H,W = x.shape
        x_ = x.view(B*S,C,H,W)
        if config.channels_last:
            x_ = x_.contiguous(memory_format=torch.channels_last)
        f = self.feature_extractor(x_).view(B,S,512)     # ResNet 帧特征 (B,T,512)
        proj = self.feature_projection(f)                # -> (B,T,D)
        proj = self.pos_encoder(proj.transpose(0,1)).transpose(0,1)

        frame_feat, frame_w = self.frame_attention(proj)

        short_wins = self.create_sliding_windows(proj,self.short_window_size)
        short_batch = short_wins.view(-1,self.short_window_size,self.d_model)
        short_out = self.short_term_transformer(short_batch)
        short_alpha = self.attention_pool(short_out)
        short_feat = (short_out*short_alpha).sum(1)                   # (B*num_win, D)
        short_feat = short_feat.view(B,-1,self.d_model)               # (B, N_short, D)

        # 二级注意力（保留）
        short_alpha2 = self.attention_pool(short_feat)
        short_final = (short_feat*short_alpha2).sum(1)

        if S <= self.long_window_size:
            long_in = proj
        else:
            idx = torch.linspace(0,S-1,self.long_window_size).long()
            long_in = proj[:,idx,:]
        long_out = self.long_term_transformer(long_in)
        long_alpha = self.attention_pool(long_out)
        long_final = (long_out*long_alpha).sum(1)                      # (B, D)

        if self.mma_module is None:
            # 旧路径：仅 HCSAF，直接得到 logits
            logits = self.fusion_and_classifier(short_seq=short_feat, long_global=long_final, frame_global=frame_feat)
        else:
            # 新路径：HCSAF 输出融合特征 + MMA 不匹配特征 -> 最终分类
            fusion_feat = self.fusion_and_classifier.forward_feature(
                short_seq=short_feat, long_global=long_final, frame_global=frame_feat
            )                                                          # (B, mlp_dim=dim_feedforward)
            # MMA 需要原始帧与帧特征（使用 f: ResNet 512 维）
            mismatch_feat = self.mma_module(video_frames=x, frame_features=f)   # (B, mma_out_dim)
            final_feat = torch.cat([fusion_feat, mismatch_feat], dim=1)         # (B, dim_feedforward+mma_out_dim)
            logits = self.final_classifier(final_feat)

        return logits, {
            "short_attention": short_alpha2,
            "long_attention": long_alpha,
            "frame_attention": frame_w
        }

# ============ 工具 ============
def extract_subject_id(path:str):
    # 假设文件名形如 P1_xxx.mp4 或 S03-action.mp4
    base = os.path.basename(path)
    m = re.match(r'(P\d+|S\d+)', base)
    if m: return m.group(1)
    # 回退：用父目录上一级（若按 Subject/Video.mp4 结构，可改为 os.path.basename(os.path.dirname(path)))
    return base.split('_')[0]

def build_sample_list():
    samples=[]
    for cls_idx, cls in enumerate(config.class_names):
        cls_dir = os.path.join(config.data_root, cls)
        if not os.path.isdir(cls_dir): continue
        for f in os.listdir(cls_dir):
            if f.lower().endswith(('.mp4','.avi','.mov','.mkv','.webm')):
                vp = os.path.join(cls_dir,f)
                subj = extract_subject_id(vp)
                samples.append({
                    "video_path": vp,
                    "label": cls_idx,
                    "subject": subj
                })
    return samples

# ============ 数据集 ============
class VideoDataset(Dataset):
    def __init__(self, samples, sequence_length, transform, train=True):
        self.samples = samples
        self.sequence_length = sequence_length
        self.transform = transform
        self.train = train

    def __len__(self):
        return len(self.samples)

    def _sample_indices(self,total):
        if total <= 0: return [0]*self.sequence_length
        base = np.linspace(0,total-1,self.sequence_length)
        if self.train and config.temporal_jitter:
            jitter = np.random.uniform(-config.temporal_jitter_max,
                                       config.temporal_jitter_max,
                                       size=base.shape)
            base = np.clip(base + jitter,0,total-1)
        return base.astype(int)

    def __getitem__(self,idx):
        import cv2
        item = self.samples[idx]
        vp = item["video_path"]
        label = item["label"]
        cap = cv2.VideoCapture(vp)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        total = max(total,1)
        idxs = self._sample_indices(total)
        frames=[]
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(fi))
            ok, frame = cap.read()
            if not ok:
                frame = np.zeros((config.frame_size,config.frame_size,3),dtype=np.uint8)
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            img = self.transform(img)
            frames.append(img)
        cap.release()
        seq = torch.stack(frames,0) # [T,3,H,W]
        return seq, label

# ============ 数据增强 ============
def build_transforms(train=True):
    if train:
        aug = [
            transforms.RandomResizedCrop(config.frame_size, scale=config.randcrop_scale, ratio=(0.75, 1.33)),
            transforms.RandomHorizontalFlip(p=config.hflip_prob),
        ]
        # RandAugment（可选）
        if getattr(config, "use_randaugment", False):
            aug.append(transforms.RandAugment(num_ops=config.randaugment_num_ops,
                                              magnitude=config.randaugment_magnitude))
        # 轻量几何/颜色增强
        aug += [
            transforms.RandomRotation(degrees=config.random_rotation_deg, interpolation=InterpolationMode.BILINEAR),
        ]
        if getattr(config, "use_random_perspective", True):
            aug.append(transforms.RandomPerspective(distortion_scale=config.perspective_distortion,
                                                    p=config.perspective_p))
        if config.use_color_jitter:
            aug.append(transforms.RandomApply([
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)
            ], p=config.color_jitter_p))
        aug += [
            transforms.RandomGrayscale(p=config.random_grayscale_p),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=config.gaussian_blur_kernel)], 
                                   p=config.gaussian_blur_p),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
        ]
        if config.use_random_erasing:
            aug.append(transforms.RandomErasing(p=0.7, scale=(0.02,0.3), ratio=(0.3,3.3), value='random'))  # 概率提升
        return transforms.Compose(aug)
    else:
        return transforms.Compose([
            transforms.Resize((config.frame_size,config.frame_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

# ============ MixUp / CutMix ============
def rand_bbox(H,W,lam):
    cut_ratio = math.sqrt(1. - lam)
    cut_w = int(W * cut_ratio)
    cut_h = int(H * cut_ratio)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    x1 = np.clip(cx - cut_w//2,0,W)
    y1 = np.clip(cy - cut_h//2,0,H)
    x2 = np.clip(cx + cut_w//2,0,W)
    y2 = np.clip(cy + cut_h//2,0,H)
    return x1,y1,x2,y2

def apply_mixup_cutmix(x, y, p_mixup=None, p_cutmix=None):
    """
    统一返回五个值:
      x_out, y_a, y_b(可能为None), lam(float), mode in ['mixup','cutmix','none']
    """
    if not config.use_mixup_cutmix or x.size(0) < 2:
        return x, y, None, 1.0, 'none'
    # 新增：按传入概率（若为空则用 config）
    p_mix = config.p_mixup if p_mixup is None else p_mixup
    p_cut = config.p_cutmix if p_cutmix is None else p_cutmix

    r = random.random()
    if r < p_mix:
        lam = np.random.beta(config.mixup_alpha, config.mixup_alpha)
        index = torch.randperm(x.size(0), device=x.device)
        mixed_x = lam * x + (1 - lam) * x[index]
        return mixed_x, y, y[index], lam, 'mixup'
    elif r < p_mix + p_cut:
        lam = np.random.beta(config.cutmix_alpha, config.cutmix_alpha)
        index = torch.randperm(x.size(0), device=x.device)
        B, T, C, H, W = x.shape
        x1, y1, x2, y2 = rand_bbox(H, W, lam)
        mixed = x.clone()
        mixed[:, :, :, y1:y2, x1:x2] = x[index, :, :, y1:y2, x1:x2]
        area = (x2 - x1) * (y2 - y1)
        lam_adjust = 1 - area / (H * W)
        return mixed, y, y[index], lam_adjust, 'cutmix'
    else:
        return x, y, None, 1.0, 'none'   # 原来多返回了一个 None

# ============ 训练单折 ============
def train_one_fold(fold_id, train_idx, val_idx, samples):
    train_samples = [samples[i] for i in train_idx]
    val_samples   = [samples[i] for i in val_idx]

    train_ds = VideoDataset(train_samples, config.sequence_length, build_transforms(True), train=True)
    val_ds   = VideoDataset(val_samples, config.sequence_length, build_transforms(False), train=False)

    train_loader = DataLoader(
        train_ds, batch_size=config.batch_size, shuffle=True,
        num_workers=config.num_workers, pin_memory=config.pin_memory,
        prefetch_factor=config.prefetch_factor, persistent_workers=config.persistent_workers,
        drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.batch_size, shuffle=False,
        num_workers=config.num_workers, pin_memory=config.pin_memory,
        prefetch_factor=config.prefetch_factor, persistent_workers=config.persistent_workers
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

    # 使用 label smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.num_epochs)

    # 新API：根据设备创建 GradScaler，并仅在 CUDA 下启用
    device_type = 'cuda' if config.device.type == 'cuda' else 'cpu'
    scaler = torch.amp.GradScaler(device_type, enabled=(config.amp and config.device.type == 'cuda'))

    best_acc = 0.0
    best_wts = None
    patience_counter = 0
    history = {"train_loss":[], "train_acc":[], "val_acc":[]}

    for epoch in range(1, config.num_epochs+1):
        model.train()
        running_loss=0.0; correct=0; total=0

        # 分阶段启用 MixUp/CutMix（新增）
        if epoch <= config.mix_warmup_epochs or epoch >= config.mix_off_epoch:
            ep_p_mix, ep_p_cut = 0.0, 0.0
        else:
            ep_p_mix, ep_p_cut = config.p_mixup, config.p_cutmix

        train_iter = tqdm(train_loader,
                          desc=f"[Fold {fold_id}] Epoch {epoch}/{config.num_epochs} [Train]",
                          leave=False, dynamic_ncols=True) if config.show_progress else train_loader

        for seqs, labels in train_iter:
            seqs = seqs.to(config.device, non_blocking=True)
            labels = labels.to(config.device, non_blocking=True)

            # 传入当轮概率（新增）
            seqs_aug, y_a, y_b, lam, mode = apply_mixup_cutmix(seqs, labels, ep_p_mix, ep_p_cut)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device_type, dtype=torch.float16,
                                enabled=(config.amp and config.device.type == 'cuda')):
                outputs, _ = model(seqs_aug)
                if mode in ('mixup','cutmix'):
                    loss = lam * criterion(outputs, y_a) + (1-lam)*criterion(outputs, y_b)
                else:
                    loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            if config.grad_clip:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            running_loss += loss.item() * seqs.size(0)
            total += labels.size(0)

            # 更新训练进度条后缀
            if config.show_progress:
                cur_loss = running_loss / max(1, total)
                cur_acc = correct / max(1, total)
                train_iter.set_postfix(loss=f"{cur_loss:.4f}", acc=f"{cur_acc:.4f}")

        train_loss = running_loss / total
        train_acc = correct / total
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        # 验证
        model.eval()
        val_preds=[]; val_true=[]

        # 验证进度条（新增）
        val_iter = tqdm(val_loader,
                        desc=f"[Fold {fold_id}] Epoch {epoch}/{config.num_epochs} [Val]",
                        leave=False, dynamic_ncols=True) if config.show_progress else val_loader

        with torch.no_grad():
            for seqs, labels in val_iter:
                seqs = seqs.to(config.device, non_blocking=True)
                labels = labels.to(config.device, non_blocking=True)
                with torch.autocast(device_type=device_type, dtype=torch.float16,
                                    enabled=(config.amp and config.device.type == 'cuda')):
                    outputs,_ = model(seqs)
                pred = outputs.argmax(1)
                val_preds.extend(pred.cpu().numpy())
                val_true.extend(labels.cpu().numpy())

                # 更新验证进度条后缀（新增，显示临时acc）
                if config.show_progress:
                    tmp_acc = (np.array(val_preds) == np.array(val_true)).mean() if val_true else 0.0
                    val_iter.set_postfix(acc=f"{tmp_acc:.4f}")

        val_acc = accuracy_score(val_true,val_preds)
        history["val_acc"].append(val_acc)
        scheduler.step()
        print(f"[Fold {fold_id}] Epoch {epoch}/{config.num_epochs} | TrainLoss {train_loss:.4f} | TrainAcc {train_acc:.4f} | ValAcc {val_acc:.4f}")

        # 早停
        if val_acc > best_acc + config.early_stop_min_delta:
            best_acc = val_acc
            best_wts = model.state_dict().copy()
            patience_counter = 0
            print(f"  * 新最佳: {best_acc:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= config.early_stop_patience:
                print("  * 早停触发")
                break
    if best_wts:
        model.load_state_dict(best_wts)
    # 保存折模型
    torch.save({
        "model_state_dict": model.state_dict(),
        "best_val_acc": best_acc,
        "fold": fold_id,
        "class_names": config.class_names
    }, os.path.join(config.out_dir, f"fold{fold_id}_best.pth"))
    print(f"[Fold {fold_id}] 最佳验证准确率: {best_acc:.4f}")
    return best_acc, history

# ============ 划分策略 ============
def make_folds(samples):
    from collections import defaultdict
    X = np.arange(len(samples))
    y = np.array([s["label"] for s in samples])
    groups = np.array([s["subject"] for s in samples])

    folds=[]
    uniq_subjects = np.unique(groups)
    n_unique = len(uniq_subjects)
    n_eff = max(2, min(config.n_splits, n_unique))  # 至少2折，至多等于受试者数量

    if config.split_mode == 'loso':
        for sid in uniq_subjects:
            val_idx = np.where(groups==sid)[0]
            train_idx = np.where(groups!=sid)[0]
            folds.append((train_idx,val_idx,f"LOSO-{sid}"))
    elif config.split_mode == 'stratified_groupkfold':
        try:
            from sklearn.model_selection import StratifiedGroupKFold
            if n_eff < config.n_splits:
                print(f"受试者数量不足，n_splits 从 {config.n_splits} 下调为 {n_eff}")
            sgkf = StratifiedGroupKFold(n_splits=n_eff, shuffle=True, random_state=config.random_seed)
            for k,(tr,va) in enumerate(sgkf.split(X,y,groups)):
                folds.append((tr,va,f"SGKF-{k}"))
        except Exception:
            print("StratifiedGroupKFold 不可用，退回 GroupKFold")
            from sklearn.model_selection import GroupKFold
            if n_eff < config.n_splits:
                print(f"受试者数量不足，n_splits 从 {config.n_splits} 下调为 {n_eff}")
            gkf = GroupKFold(n_splits=n_eff)
            for k,(tr,va) in enumerate(gkf.split(X,y,groups)):
                folds.append((tr,va,f"GKF-{k}"))
    else:
        from sklearn.model_selection import GroupKFold
        if n_eff < config.n_splits:
            print(f"受试者数量不足，n_splits 从 {config.n_splits} 下调为 {n_eff}")
        gkf = GroupKFold(n_splits=n_eff)
        for k,(tr,va) in enumerate(gkf.split(X,y,groups)):
            folds.append((tr,va,f"GKF-{k}"))
    return folds

# ============ 主函数 ============
def main():
    # cuDNN 与 matmul 优化
    cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision('high')
    except Exception:
        pass

    print(f"设备: {config.device}")
    print("类别映射:")
    for i,c in enumerate(config.class_names): print(f"  {i}: {c}")
    samples = build_sample_list()
    print(f"总样本数: {len(samples)}")
    subj_counts={}
    for s in samples:
        subj_counts[s["subject"]] = subj_counts.get(s["subject"],0)+1
    print("Subject 样本数:", subj_counts)
    folds = make_folds(samples)
    print(f"使用划分模式 {config.split_mode}, 折数: {len(folds)}")

    # 新增：构建 subject 数组供每折展示
    subjects_arr = np.array([s["subject"] for s in samples])

    all_fold_acc=[]
    for k,(tr,va,name) in enumerate(folds,1):
        print(f"\n===== 开始 Fold {k}/{len(folds)} ({name}) =====")
        # 新增：打印每折的训练/验证 Subject 列表与样本数
        train_subjects = sorted(set(subjects_arr[tr]))
        val_subjects   = sorted(set(subjects_arr[va]))
        print(f"  训练集 Subject: {', '.join(train_subjects)} | 样本数: {len(tr)}")
        print(f"  验证集 Subject: {', '.join(val_subjects)} | 样本数: {len(va)}")

        acc,_ = train_one_fold(k, tr, va, samples)
        all_fold_acc.append(acc)

    avg = np.mean(all_fold_acc)
    print("\n====== 汇总 ======")
    for i,a in enumerate(all_fold_acc,1):
        print(f"Fold{i}: {a:.4f}")
    print(f"平均验证准确率: {avg:.4f}")
    with open(os.path.join(config.out_dir,"fold_results.txt"),"w",encoding="utf-8") as f:
        for i,a in enumerate(all_fold_acc,1):
            f.write(f"Fold{i}: {a:.4f}\n")
        f.write(f"Average: {avg:.4f}\n")
    print("结果已保存。")

if __name__ == "__main__":
    main()
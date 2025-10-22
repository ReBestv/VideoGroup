import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms, models
import os, math, random, re
from PIL import Image
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
from tqdm import tqdm  # 新增
# 新增
import torch.backends.cudnn as cudnn
# 旧API(弃用)：from torch.cuda.amp import autocast, GradScaler
# 新API直接使用 torch.autocast 与 torch.amp.GradScaler

# ============ 配置 ============
class Config:
    class_names = ['Base','Reading','Phone','Outward']
    num_classes = len(class_names)
    frame_size = 224
    sequence_length = 16
    d_model = 512
    nhead = 8
    num_layers = 2
    dim_feedforward = 1024
    short_window_size = 4
    long_window_size = 16
    batch_size = 32
    num_epochs = 40
    learning_rate = 1e-4
    weight_decay = 0.01
    grad_clip = 1.0
    # 早停
    early_stop_patience = 8
    early_stop_min_delta = 0.001
    # 划分
    split_mode = 'fixed_subject_val'   # 原为 'groupkfold'，现在固定验证集
    n_splits = 3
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

    # 数据增强/时序抖动（若之前未定义，补上默认值）
    use_color_jitter = True
    use_random_erasing = True
    hflip_prob = 0.5
    randcrop_scale = (0.8, 1.0)
    temporal_jitter = True
    temporal_jitter_max = 2

    # MixUp / CutMix（若之前未定义，补上默认值）
    use_mixup_cutmix = True
    mixup_alpha = 0.4
    cutmix_alpha = 0.4
    p_mixup = 0.3
    p_cutmix = 0.2
    # 进度条开关（新增）
    show_progress = True

    # 新增：固定验证集的 Subject
    val_subject = 'P2'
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
            nn.TransformerEncoderLayer(d_model=d_model,nhead=nhead,
                                       dim_feedforward=dim_feedforward,
                                       dropout=0.1,batch_first=True),
            num_layers=1
        )
        self.long_term_transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=d_model,nhead=nhead,
                                       dim_feedforward=dim_feedforward,
                                       dropout=0.1,batch_first=True),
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
        f = self.feature_extractor(x_).view(B,S,512)
        proj = self.feature_projection(f)
        proj = self.pos_encoder(proj.transpose(0,1)).transpose(0,1)

        frame_feat, frame_w = self.frame_attention(proj)

        short_wins = self.create_sliding_windows(proj,self.short_window_size)
        short_batch = short_wins.view(-1,self.short_window_size,self.d_model)
        short_out = self.short_term_transformer(short_batch)
        short_alpha = self.attention_pool(short_out)
        short_feat = (short_out*short_alpha).sum(1)
        short_feat = short_feat.view(B,-1,self.d_model)
        short_alpha2 = self.attention_pool(short_feat)
        short_final = (short_feat*short_alpha2).sum(1)

        if S <= self.long_window_size:
            long_in = proj
        else:
            idx = torch.linspace(0,S-1,self.long_window_size).long()
            long_in = proj[:,idx,:]
        long_out = self.long_term_transformer(long_in)
        long_alpha = self.attention_pool(long_out)
        long_final = (long_out*long_alpha).sum(1)

        fused = torch.cat([short_final,long_final,frame_feat],1)
        logits = self.classifier(fused)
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
            transforms.RandomResizedCrop(config.frame_size, scale=config.randcrop_scale),
            transforms.RandomHorizontalFlip(p=config.hflip_prob)
        ]
        if config.use_color_jitter:
            aug.append(transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05))
        aug.extend([
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])
        if config.use_random_erasing:
            aug.append(transforms.RandomErasing(p=0.5, scale=(0.02,0.2), ratio=(0.3,3.3), value='random'))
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

def apply_mixup_cutmix(x, y):
    """
    统一返回五个值:
      x_out, y_a, y_b(可能为None), lam(float), mode in ['mixup','cutmix','none']
    """
    if not config.use_mixup_cutmix or x.size(0) < 2:
        return x, y, None, 1.0, 'none'   # 原来多返回了一个 None
    r = random.random()
    if r < config.p_mixup:
        lam = np.random.beta(config.mixup_alpha, config.mixup_alpha)
        index = torch.randperm(x.size(0), device=x.device)
        mixed_x = lam * x + (1 - lam) * x[index]
        return mixed_x, y, y[index], lam, 'mixup'
    elif r < config.p_mixup + config.p_cutmix:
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

    criterion = nn.CrossEntropyLoss()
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
        running_loss=0.0
        correct=0
        total=0

        # 训练进度
        train_iter = tqdm(train_loader,
                          desc=f"[Fold {fold_id}] Epoch {epoch}/{config.num_epochs} [Train]",
                          leave=False, dynamic_ncols=True) if config.show_progress else train_loader

        for seqs, labels in train_iter:
            seqs = seqs.to(config.device, non_blocking=True)
            labels = labels.to(config.device, non_blocking=True)

            seqs_aug, y_a, y_b, lam, mode = apply_mixup_cutmix(seqs, labels)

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

    # ========== 计算并保存该折验证集混淆矩阵 ==========
    model.eval()
    val_preds_best, val_true_best = [], []
    with torch.no_grad():
        for seqs, labels in val_loader:
            seqs = seqs.to(config.device, non_blocking=True)
            labels = labels.to(config.device, non_blocking=True)
            with torch.autocast(device_type=device_type, dtype=torch.float16,
                                enabled=(config.amp and config.device.type == 'cuda')):
                outputs, _ = model(seqs)
            pred = outputs.argmax(1)
            val_preds_best.extend(pred.cpu().numpy())
            val_true_best.extend(labels.cpu().numpy())

    cm = confusion_matrix(val_true_best, val_preds_best, labels=list(range(config.num_classes)))
    print("验证集分类报告：")
    try:
        print(classification_report(val_true_best, val_preds_best, target_names=config.class_names, digits=4))
    except Exception:
        print(classification_report(val_true_best, val_preds_best, digits=4))
    # 保存原始与归一化混淆矩阵
    cm_path = os.path.join(config.out_dir, f"fold{fold_id}_cm.png")
    cmn_path = os.path.join(config.out_dir, f"fold{fold_id}_cm_normalized.png")
    save_confusion_matrix(cm, config.class_names, normalize=False,
                          title=f"Fold {fold_id} Confusion Matrix", out_path=cm_path)
    save_confusion_matrix(cm, config.class_names, normalize=True,
                          title=f"Fold {fold_id} Confusion Matrix (Normalized)", out_path=cmn_path)
    print(f"[Fold {fold_id}] 混淆矩阵已保存：\n  {cm_path}\n  {cmn_path}")
    # =============================================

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
    # 新增：固定验证集=指定 Subject（如 P2）
    if config.split_mode == 'fixed_subject_val':
        val_subj = getattr(config, 'val_subject', None)
        if not val_subj:
            raise ValueError("请在 Config 中设置 val_subject，例如 'P2'")
        val_idx = np.where(groups == val_subj)[0]
        train_idx = np.where(groups != val_subj)[0]
        if len(val_idx) == 0:
            raise ValueError(f"未找到指定验证 Subject={val_subj} 的样本。")
        folds.append((train_idx, val_idx, f"VAL-{val_subj}"))
        return folds
    if config.split_mode == 'loso':
        uniq = np.unique(groups)
        for sid in uniq:
            val_idx = np.where(groups==sid)[0]
            train_idx = np.where(groups!=sid)[0]
            folds.append((train_idx,val_idx,f"LOSO-{sid}"))
    elif config.split_mode == 'stratified_groupkfold':
        try:
            from sklearn.model_selection import StratifiedGroupKFold
            sgkf = StratifiedGroupKFold(n_splits=config.n_splits, shuffle=True, random_state=config.random_seed)
            for k,(tr,va) in enumerate(sgkf.split(X,y,groups)):
                folds.append((tr,va,f"SGKF-{k}"))
        except Exception:
            print("StratifiedGroupKFold 不可用，退回 GroupKFold")
            from sklearn.model_selection import GroupKFold
            gkf = GroupKFold(n_splits=config.n_splits)
            for k,(tr,va) in enumerate(gkf.split(X,y,groups)):
                folds.append((tr,va,f"GKF-{k}"))
    else:
        from sklearn.model_selection import GroupKFold
        gkf = GroupKFold(n_splits=config.n_splits)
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

# 可视化混淆矩阵（保存到文件）
def save_confusion_matrix(cm: np.ndarray, classes, normalize: bool, title: str, out_path: str):
    if normalize:
        row_sum = cm.sum(axis=1, keepdims=True)
        row_sum = np.clip(row_sum, 1, None)
        cm_plot = cm.astype(np.float32) / row_sum
        fmt = ".2f"
    else:
        cm_plot = cm
        fmt = "d"

    fig = plt.figure(figsize=(6,5))
    im = plt.imshow(cm_plot, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes, rotation=45, ha='right')
    plt.yticks(ticks, classes)

    thresh = cm_plot.max() / 2.0 if cm_plot.size > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm_plot[i, j]
            plt.text(j, i, format(val, fmt),
                     ha="center", va="center",
                     color="white" if val > thresh else "black")

    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    main()
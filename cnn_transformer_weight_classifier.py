import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import os
import math
from PIL import Image
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# ==================== 配置参数 ====================
class Config:
    num_classes = 4
    class_names = ['Base','Reading','Phone','Outward']
    frame_size = 224
    sequence_length = 16
    d_model = 512
    nhead = 8
    num_layers = 2
    dim_feedforward = 1024
    short_window_size = 4
    long_window_size = 16
    batch_size = 32
    num_epochs = 100
    learning_rate = 0.0001
    # 早停相关
    early_stop_patience = 10    # 连续多少轮无明显提升则停止
    early_stop_min_delta = 0.0005  # 提升需超过该阈值才计为改进
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
config = Config()

# ==================== 位置编码 ====================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    def forward(self, x):
        return x + self.pe[:x.size(0), :]

# ==================== 可学习的帧级注意力层 ====================
class FrameAttention(nn.Module):
    """
    可学习的软注意力层，为每一帧分配一个权重，实现关键帧选择与加权。
    """
    def __init__(self, d_model):
        super(FrameAttention, self).__init__()
        self.attn_fc = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.Tanh(),
            nn.Linear(d_model // 4, 1)
        )

    def forward(self, features):
        # features: [batch, seq_len, d_model]
        attn_scores = self.attn_fc(features)  # [batch, seq_len, 1]
        attn_weights = torch.softmax(attn_scores, dim=1)  # [batch, seq_len, 1]
        weighted_features = torch.sum(features * attn_weights, dim=1)  # [batch, d_model]
        return weighted_features, attn_weights.squeeze(-1)  # 返回加权特征和权重

# ==================== 分层注意力Transformer ====================
class HierarchicalAttentionTransformer(nn.Module):
    def __init__(self, num_classes, d_model, nhead, num_layers, 
                 dim_feedforward, short_window_size, long_window_size):
        super(HierarchicalAttentionTransformer, self).__init__()
        self.d_model = d_model
        self.short_window_size = short_window_size
        self.long_window_size = long_window_size
        # CNN特征提取器
        cnn = models.resnet18(pretrained=True)
        self.feature_extractor = nn.Sequential(*list(cnn.children())[:-1])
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
        # 新增帧级注意力层
        self.frame_attention = FrameAttention(d_model)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(d_model * 3, 256),  # 拼接短期、长期和关键帧特征
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
    def create_sliding_windows(self, features, window_size):
        batch_size, seq_len, d_model = features.size()
        if seq_len < window_size:
            padding = torch.zeros(batch_size, window_size - seq_len, d_model).to(features.device)
            features = torch.cat([features, padding], dim=1)
            seq_len = window_size
        windows = []
        for i in range(seq_len - window_size + 1):
            window = features[:, i:i+window_size, :]
            windows.append(window)
        if not windows:
            windows = [features]
        windows = torch.stack(windows, dim=1)
        return windows
    def forward(self, x):
        batch_size, sequence_length, c, h, w = x.size()
        x = x.view(batch_size * sequence_length, c, h, w)
        cnn_features = self.feature_extractor(x)
        cnn_features = cnn_features.view(batch_size, sequence_length, -1)
        projected_features = self.feature_projection(cnn_features)
        projected_features = self.pos_encoder(projected_features.transpose(0, 1)).transpose(0, 1)
        # 帧级注意力（关键帧加权）
        frame_attn_feature, frame_attn_weights = self.frame_attention(projected_features)
        # 短期注意力
        short_term_windows = self.create_sliding_windows(
            projected_features, self.short_window_size
        )
        short_window_batch = short_term_windows.view(-1, self.short_window_size, self.d_model)
        short_term_output = self.short_term_transformer(short_window_batch)
        short_attention_weights = self.attention_pool(short_term_output)
        short_window_features = torch.sum(short_term_output * short_attention_weights, dim=1)
        short_window_features = short_window_features.view(batch_size, -1, self.d_model)
        short_attention_weights_final = self.attention_pool(short_window_features)
        short_term_final = torch.sum(short_window_features * short_attention_weights_final, dim=1)
        # 长期注意力
        if sequence_length <= self.long_window_size:
            long_term_input = projected_features
        else:
            indices = torch.linspace(0, sequence_length-1, self.long_window_size).long()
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
            'frame_attention': frame_attn_weights  # 新增关键帧权重输出
        }

# ==================== 数据集类 ====================
class VideoDataset(Dataset):
    def __init__(self, data_dir, transform=None, sequence_length=3):
        self.data_dir = data_dir
        self.transform = transform
        self.sequence_length = sequence_length
        self.samples = []
        for class_idx, class_name in enumerate(config.class_names):
            class_dir = os.path.join(data_dir, class_name)
            if not os.path.exists(class_dir):
                continue
            video_files = [f for f in os.listdir(class_dir)
                           if f.lower().endswith(('.mp4', '.avi', '.mov', '.webm', '.mkv'))]
            for video_file in video_files:
                video_path = os.path.join(class_dir, video_file)
                self.samples.append({
                    'video_path': video_path,
                    'label': class_idx
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        video_path = sample['video_path']
        label = sample['label']

        # 读取视频并均匀采样sequence_length帧
        import cv2
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = np.linspace(0, max(0, total_frames - 1), self.sequence_length, dtype=int)
        frames = []
        for frame_idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                frame = np.zeros((config.frame_size, config.frame_size, 3), dtype=np.uint8)
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if self.transform:
                img = self.transform(img)
            frames.append(img)
        cap.release()
        sequence = torch.stack(frames)
        return sequence, label

# ==================== 训练函数 ====================
def train_model(model, train_loader, val_loader, criterion, optimizer, num_epochs,
                scheduler=None,
                es_patience=10,
                es_min_delta=0.0):
    train_losses = []
    val_accuracies = []
    best_accuracy = 0.0
    best_model_wts = None
    patience_counter = 0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for sequences, labels in train_loader:
            sequences = sequences.to(config.device)
            labels = labels.to(config.device)
            optimizer.zero_grad()
            outputs, _ = model(sequences)
            loss = criterion(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        # 计算该 epoch 训练损失（再次遍历或用累计更精确，这里简单重新遍历以保持原逻辑的可读性）
        with torch.no_grad():
            for sequences, labels in train_loader:
                sequences = sequences.to(config.device)
                labels = labels.to(config.device)
                outputs, _ = model(sequences)
                loss = criterion(outputs, labels)
                running_loss += loss.item() * sequences.size(0)
        epoch_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_loss)

        # 验证
        model.eval()
        val_predictions = []
        val_true_labels = []
        with torch.no_grad():
            for sequences, labels in val_loader:
                sequences = sequences.to(config.device)
                labels = labels.to(config.device)
                outputs, _ = model(sequences)
                _, preds = torch.max(outputs, 1)
                val_predictions.extend(preds.cpu().numpy())
                val_true_labels.extend(labels.cpu().numpy())
        val_accuracy = accuracy_score(val_true_labels, val_predictions)
        val_accuracies.append(val_accuracy)

        if scheduler is not None:
            scheduler.step()

        print(f'第{epoch+1}/{num_epochs}轮 | 训练损失: {epoch_loss:.4f} | 验证准确率: {val_accuracy:.4f}')

        # 早停判定
        if val_accuracy > best_accuracy + es_min_delta:
            best_accuracy = val_accuracy
            best_model_wts = model.state_dict().copy()
            patience_counter = 0
            print(f'  改进: 新最佳验证准确率 {best_accuracy:.4f}')
        else:
            patience_counter += 1
            print(f'  无显著提升 ({patience_counter}/{es_patience})')
            if patience_counter >= es_patience:
                print('  触发早停，提前结束训练。')
                break

    if best_model_wts is not None:
        model.load_state_dict(best_model_wts)

    # 绘制训练曲线
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.subplot(1, 2, 2)
    plt.plot(val_accuracies)
    plt.title('Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.tight_layout()
    plt.savefig('training_curve.png')
    plt.show()
    return model, best_accuracy

# ==================== 注意力可视化函数 ====================
def visualize_attention(model, dataloader, num_examples=3):
    """Visualize hierarchical attention weights for interpretability."""
    model.eval()
    examples_visualized = 0
    with torch.no_grad():
        for sequences, labels in dataloader:
            if examples_visualized >= num_examples:
                break
            sequences = sequences.to(config.device)
            labels = labels.to(config.device)
            outputs, attention_weights = model(sequences)
            for i in range(min(num_examples, sequences.size(0))):
                short_attn = attention_weights['short_attention'][i].cpu().numpy()
                long_attn = attention_weights['long_attention'][i].cpu().numpy()
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
                ax1.bar(range(len(short_attn)), short_attn.flatten())
                ax1.set_title(f'Short-term Attention (Window level)\nTrue: {config.class_names[labels[i]]}')
                ax1.set_xlabel('Window Index')
                ax1.set_ylabel('Attention Weight')
                ax2.bar(range(len(long_attn)), long_attn.flatten())
                ax2.set_title(f'Long-term Attention (Frame level)')
                ax2.set_xlabel('Frame Index')
                ax2.set_ylabel('Attention Weight')
                plt.tight_layout()
                plt.savefig(f'attention_visualization_{examples_visualized}.png')
                plt.show()
                examples_visualized += 1

# ==================== 主函数 ====================
def main():
    print(f"使用设备: {config.device}")
    print(f"模型配置: d_model={config.d_model}, nhead={config.nhead}")
    print(f"分层注意力: short_window={config.short_window_size}, long_window={config.long_window_size}")
    transform = transforms.Compose([
        transforms.Resize((config.frame_size, config.frame_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    train_dir = "VideoData/train"  # 应为你的训练集路径
    val_dir = "VideoData/val"      # 应为你的验证集路径
    train_dataset = VideoDataset(train_dir, transform, config.sequence_length)
    val_dataset = VideoDataset(val_dir, transform, config.sequence_length)
    print(f"训练样本数: {len(train_dataset)}")
    print(f"验证样本数: {len(val_dataset)}")
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, 
                             shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, 
                           shuffle=False, num_workers=2)
    model = HierarchicalAttentionTransformer(
        num_classes=config.num_classes,
        d_model=config.d_model,
        nhead=config.nhead,
        num_layers=config.num_layers,
        dim_feedforward=config.dim_feedforward,
        short_window_size=config.short_window_size,
        long_window_size=config.long_window_size
    ).to(config.device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数量: {total_params:,}")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.learning_rate,
        weight_decay=0.01
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.num_epochs)
    print("开始训练分层注意力Transformer模型...")
    model, best_accuracy = train_model(
        model, train_loader, val_loader, criterion, optimizer, config.num_epochs,
        scheduler=scheduler,
        es_patience=config.early_stop_patience,
        es_min_delta=config.early_stop_min_delta
    )
    print(f"最佳验证准确率: {best_accuracy:.4f}")
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'best_accuracy': best_accuracy
    }, 'hierarchical_transformer_weight.pth')
    print("模型已保存为 'hierarchical_transformer_weight.pth'")
    model.eval()
    all_predictions = []
    all_labels = []
    with torch.no_grad():
        for sequences, labels in val_loader:
            sequences = sequences.to(config.device)
            labels = labels.to(config.device)
            outputs, _ = model(sequences)
            _, preds = torch.max(outputs, 1)
            all_predictions.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    print("\n详细分类报告:")
    print(classification_report(all_labels, all_predictions, 
                              target_names=config.class_names))
    print("\n正在可视化注意力权重...")
    visualize_attention(model, val_loader, num_examples=4)

if __name__ == "__main__":
    main()
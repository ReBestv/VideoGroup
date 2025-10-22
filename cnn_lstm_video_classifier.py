import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import cv2
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ----------------- 配置参数 -----------------
NUM_CLASSES = 4
BATCH_SIZE = 32
EPOCHS = 10
LR = 1e-4
SEQ_LEN = 16  # 每个视频采样帧数
IMG_SIZE = 224
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CLASS_NAMES = ['Base', 'Reading', 'Phone', 'Outward']
label_map = {'Base': 0, 'Reading': 1, 'Phone': 2, 'Outward': 3}

# ----------------- 数据集定义 -----------------
class VideoDataset(Dataset):
    def __init__(self, video_dir, label_map, seq_len=SEQ_LEN, transform=None):
        """
        video_dir: 视频文件夹，每个类别一个子文件夹
        label_map: 类别名到数字的映射
        """
        self.samples = []
        self.labels = []
        self.seq_len = seq_len
        self.transform = transform
        for cls in os.listdir(video_dir):
            cls_path = os.path.join(video_dir, cls)
            if not os.path.isdir(cls_path): continue
            for vid in os.listdir(cls_path):
                if vid.lower().endswith(('.mp4', '.avi', '.mov', '.webm', '.mkv')):
                    self.samples.append(os.path.join(cls_path, vid))
                    self.labels.append(label_map[cls])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        video_path = self.samples[idx]
        label = self.labels[idx]
        frames = self._sample_frames(video_path)
        if self.transform:
            frames = [self.transform(img) for img in frames]
        frames = torch.stack(frames)  # [seq_len, C, H, W]
        return frames, label

    def _sample_frames(self, video_path):
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idxs = np.linspace(0, max(0, total_frames-1), self.seq_len, dtype=int)
        frames = []
        for i in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ret, frame = cap.read()
            if not ret:
                frame = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frames.append(img)
        cap.release()
        return frames

# ----------------- 模型定义 -----------------
class CNNLSTM(nn.Module):
    def __init__(self, cnn_out_dim=512, lstm_hidden=256, num_classes=2):
        super().__init__()
        # 预训练ResNet18，去掉最后的fc
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        modules = list(resnet.children())[:-1]  # 去掉fc
        self.cnn = nn.Sequential(*modules)
        self.cnn_out_dim = cnn_out_dim
        self.lstm = nn.LSTM(input_size=cnn_out_dim, hidden_size=lstm_hidden, batch_first=True)
        self.fc = nn.Linear(lstm_hidden, num_classes)

    def forward(self, x):
        # x: [B, T, C, H, W]
        B, T, C, H, W = x.size()
        x = x.view(B * T, C, H, W)
        with torch.no_grad():
            feats = self.cnn(x).view(B, T, -1)  # [B, T, cnn_out_dim]
        lstm_out, _ = self.lstm(feats)  # [B, T, lstm_hidden]
        out = self.fc(lstm_out[:, -1, :])  # 取最后一帧的输出
        return out

# ----------------- 训练与评估 -----------------
def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total, correct, loss_sum = 0, 0, 0
    for x, y in loader:  # 移除 tqdm
        x, y = x.to(DEVICE), y.to(DEVICE)
        out = model(x)
        loss = criterion(out, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * x.size(0)
        _, pred = torch.max(out, 1)
        total += y.size(0)
        correct += (pred == y).sum().item()
    return loss_sum / total, correct / total

def eval_epoch(model, loader, criterion, return_preds=False):
    model.eval()
    total, correct, loss_sum = 0, 0, 0
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for x, y in loader:  # 移除 tqdm
            x, y = x.to(DEVICE), y.to(DEVICE)
            out = model(x)
            loss = criterion(out, y)
            loss_sum += loss.item() * x.size(0)
            _, pred = torch.max(out, 1)
            total += y.size(0)
            correct += (pred == y).sum().item()
            if return_preds:
                all_labels.extend(y.cpu().numpy())
                all_preds.extend(pred.cpu().numpy())
    if return_preds:
        return loss_sum / total, correct / total, all_labels, all_preds
    return loss_sum / total, correct / total

# ----------------- 可视化函数 -----------------
def plot_acc_curve(train_accs, val_accs):
    """
    Plot accuracy curves for training and validation.
    """
    plt.figure()
    plt.plot(train_accs, label='Train Accuracy')
    plt.plot(val_accs, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Accuracy Curve')
    plt.legend()
    plt.grid()
    plt.show()

def plot_confusion_matrix(labels, preds, class_names):
    """
    Plot confusion matrix for validation set.
    """
    cm = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix on Validation Set")
    plt.show()

# ----------------- 主流程 -----------------
def main():
    print("开始训练CNN+LSTM视频分类模型...")
    # 数据路径
    train_dir = "VideoData/train"
    val_dir = "VideoData/val"
    label_map = {'Base': 0, 'Reading': 1, 'Phone': 2, 'Outward': 3}

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    train_set = VideoDataset(train_dir, label_map, seq_len=SEQ_LEN, transform=transform)
    val_set = VideoDataset(val_dir, label_map, seq_len=SEQ_LEN, transform=transform)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = CNNLSTM(num_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    best_acc = 0
    train_accs = []
    val_accs = []

    print(f"总训练轮数: {EPOCHS}")
    for epoch in range(EPOCHS):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc = eval_epoch(model, val_loader, criterion)
        print(f"第{epoch+1}/{EPOCHS}轮, 损失: {train_loss:.4f}, 验证准确率: {val_acc:.4f}")
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        # if val_acc > best_acc:
        #     best_acc = val_acc
        #     torch.save(model.state_dict(), "best_cnn_lstm.pth")
        #     print("  已保存当前最佳模型！")

    print(f"训练结束，最佳验证准确率: {best_acc:.4f}")

    # --- Accuracy curve ---
    print("绘制训练与验证准确率曲线...")
    plot_acc_curve(train_accs, val_accs)

    # --- Confusion matrix ---
    print("正在评估验证集混淆矩阵...")
    _, _, val_labels, val_preds = eval_epoch(model, val_loader, criterion, return_preds=True)
    plot_confusion_matrix(val_labels, val_preds, CLASS_NAMES)

if __name__ == "__main__":
    main()
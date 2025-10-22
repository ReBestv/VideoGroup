import cv2
import torch
import torchvision.transforms as transforms
from PIL import Image
import os
from resnet_classifier import create_resnet_model, get_transforms

def extract_frames(video_path, interval_seconds=3):
    """按间隔提取视频帧，返回帧图片列表"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频文件: {video_path}")
        return []
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps * interval_seconds)
    frames = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            # 转为PIL Image
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img)
            frames.append(pil_img)
        frame_count += 1
    cap.release()
    return frames

def classify_frames(frames, model, transform, device, class_names):
    """对帧列表进行分类，返回预测结果列表"""
    results = []
    model.eval()
    with torch.no_grad():
        for idx, img in enumerate(frames):
            input_tensor = transform(img).unsqueeze(0).to(device)
            outputs = model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            pred = torch.argmax(probs, dim=1).item()
            confidence = probs[0][pred].item()
            results.append((class_names[pred], confidence))
            print(f"帧{idx+1}: 预测为 {class_names[pred]} (置信度: {confidence:.2f})")
    return results

def video_majority_vote(results, class_names):
    """对所有帧的分类结果进行投票，返回视频整体分类"""
    from collections import Counter
    votes = [r[0] for r in results]
    count = Counter(votes)
    if count:
        final_class = count.most_common(1)[0][0]
        print(f"\n视频整体预测结果：{final_class} (投票: {dict(count)})")
        return final_class
    else:
        print("没有有效帧被分类。")
        return None

def main():
    video_path = "Data/reading.webm"  # 指定你要分类的视频路径
    interval_seconds = 3          # 每隔多少秒抽一帧
    model_path = "best_resnet_classifier.pth"
    class_names = ['Reading', 'Other']

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载模型
    model = create_resnet_model(num_classes=2)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)

    # 预处理
    transform = get_transforms()

    # 抽帧
    frames = extract_frames(video_path, interval_seconds=interval_seconds)
    if not frames:
        print("未提取到任何帧，退出。")
        return

    # 分类
    results = classify_frames(frames, model, transform, device, class_names)

    # 投票决定视频类别
    video_majority_vote(results, class_names)

if __name__ == "__main__":
    main()
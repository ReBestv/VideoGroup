import cv2
import os
from pathlib import Path

def extract_frames_from_video(video_path, output_dir, interval_seconds=3):
    """
    从视频中按指定时间间隔提取帧并保存为图片
    """
    # 创建输出目录
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"错误：无法打开视频文件 {video_path}")
        return
    
    # 获取视频信息
    fps = cap.get(cv2.CAP_PROP_FPS)  # 帧率
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 总帧数
    duration = total_frames / fps  # 视频时长（秒）
    
    video_name = Path(video_path).stem  # 获取视频名（不带扩展名）

    print(f"视频信息：")
    print(f"  帧率: {fps:.2f} FPS")
    print(f"  总帧数: {total_frames}")
    print(f"  时长: {duration:.2f} 秒")
    print(f"  提取间隔: {interval_seconds} 秒")
    
    # 计算每隔多少帧提取一次
    frame_interval = int(fps * interval_seconds)
    
    frame_count = 0
    extracted_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break
        
        # 每隔指定帧数保存一张图片
        if frame_count % frame_interval == 0:
            timestamp = frame_count / fps
            # 修改命名为“原视频名+时间戳”
            output_filename = f"{video_name}_{timestamp:.1f}s.jpg"
            output_path = os.path.join(output_dir, output_filename)
            
            cv2.imwrite(output_path, frame)
            print(f"保存第 {extracted_count + 1} 张图片: {output_filename}")
            extracted_count += 1
        
        frame_count += 1
    
    cap.release()
    print(f"\n提取完成！共保存 {extracted_count} 张图片到 {output_dir}")

def main():
    # 直接在代码中设置参数
    video_file = "Data/cz1.webm"  # 指定视频文件路径
    interval_seconds = 3                # 截取间隔（秒）

    if not os.path.exists(video_file):
        print("错误：视频文件不存在！")
        return

    # 创建输出目录（基于视频文件名）
    video_name = Path(video_file).stem
    output_directory = f"extracted_frames_{video_name}"

    # 提取帧
    extract_frames_from_video(video_file, output_directory, interval_seconds=interval_seconds)

if __name__ == "__main__":
    main()
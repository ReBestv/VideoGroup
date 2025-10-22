# filepath: e:\machine learn\video\video_splitter.py
import cv2
import os
from pathlib import Path

def split_video_by_window(video_path, output_dir, window_seconds=3):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    video_name = Path(video_path).stem

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频文件: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps is None or fps <= 0:
        print(f"警告: 读取到异常 FPS={fps}，使用兜底 30fps")
        fps = 30.0
    duration = total_frames / fps if total_frames > 0 else 0.0

    print(f"处理视频: {video_path}")
    print(f"  总时长: {duration:.2f} 秒, 帧率: {fps:.2f}, 总帧数: {total_frames}")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    window_frames = max(1, int(round(window_seconds * fps)))  # 至少写1帧
    current_frame = 0
    part_idx = 0

    while current_frame < total_frames:
        # 计算本窗口实际要写的帧数
        remaining = total_frames - current_frame
        frames_to_write = min(window_frames, remaining)
        if frames_to_write <= 0:
            break

        # 跳到当前窗口起始帧
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)

        start_sec = current_frame / fps
        end_sec = start_sec + frames_to_write / fps
        # 文件名使用两位小数，避免 189-189 重复
        output_name = f"{video_name}_{start_sec:.2f}-{end_sec:.2f}.mp4"
        output_path = os.path.join(output_dir, output_name)
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frames_written = 0
        for _ in range(frames_to_write):
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            out.write(frame)
            frames_written += 1

        out.release()

        if frames_written == 0:
            # 没有任何帧写入，避免死循环
            print("  本窗口未写入任何帧，终止切分。")
            break

        current_frame += frames_written
        print(f"  保存片段: {output_name} (写入 {frames_written} 帧)")

        part_idx += 1

    cap.release()
    print(f"完成: {video_path}\n")

def batch_split_videos(input_folder, output_folder, window_seconds=3):
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    for file in os.listdir(input_folder):
        if file.lower().endswith(('.mp4', '.avi', '.mov', '.webm', '.mkv')):
            video_path = os.path.join(input_folder, file)
            video_output_dir = os.path.join(output_folder, Path(file).stem)
            split_video_by_window(video_path, video_output_dir, window_seconds=window_seconds)
    print("所有视频处理完成！")

if __name__ == "__main__":
    input_folder = "Data/P4/"  # 原始视频文件夹
    output_folder = "video_splits_batch/P4"  # 所有切割结果的总文件夹
    batch_split_videos(input_folder, output_folder, window_seconds=5)
import os
from pathlib import Path
from typing import Optional

import cv2


def split_single_video(
    video_path: str,
    output_dir: str,
    window_seconds: float = 3.0,
    overlap_seconds: float = 0.0,
    start_offset: float = 0.0,
    end_offset: Optional[float] = None,
    codec: str = "mp4v",
    output_ext: str = "mp4",
    output_prefix: str = "",
) -> None:
    """将单个视频按固定时长切片，可设置重叠、起止偏移与编码参数。"""
    video_path = str(video_path)
    if not os.path.isfile(video_path):
        print(f"找不到视频文件: {video_path}")
        return

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    video_name = Path(video_path).stem
    if not output_prefix:
        output_prefix = video_name

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"无法打开视频: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps is None or fps <= 0:
        print("无法读取有效帧率(FPS)。")
        cap.release()
        return

    duration = total_frames / fps
    print(f"处理视频: {video_path}")
    print(f"  分辨率: {width}x{height}, 帧率: {fps:.3f}, 总帧数: {total_frames}, 时长: {duration:.2f}s")

    # 时间到帧的安全转换
    def sec_to_frame(sec: float) -> int:
        return max(0, min(int(round(sec * fps)), total_frames))

    start_frame = sec_to_frame(start_offset)
    end_frame = sec_to_frame(end_offset if end_offset is not None else duration)

    if start_frame >= end_frame:
        print("起始/结束时间区间无效。")
        cap.release()
        return

    window_frames = max(1, int(round(window_seconds * fps)))
    overlap_frames = max(0, int(round(overlap_seconds * fps)))
    step_frames = max(1, window_frames - overlap_frames)

    fourcc = cv2.VideoWriter_fourcc(*codec)

    part_idx = 0
    current_start = start_frame

    while current_start < end_frame:
        seg_end = min(current_start + window_frames, end_frame)
        frames_to_write = seg_end - current_start
        if frames_to_write <= 0:
            break

        start_sec = current_start / fps
        end_sec = seg_end / fps
        out_name = f"{output_prefix}_{int(start_sec)}-{int(end_sec)}.{output_ext}"
        out_path = os.path.join(output_dir, out_name)

        # 定位到片段起始帧
        cap.set(cv2.CAP_PROP_POS_FRAMES, current_start)

        out = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        if not out.isOpened():
            print(f"无法创建输出文件: {out_path}")
            break

        frames_written = 0
        while frames_written < frames_to_write:
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
            frames_written += 1

        out.release()
        print(f"  保存片段: {out_name}  ({start_sec:.2f}s ~ {end_sec:.2f}s, {frames_written} 帧)")

        # 下一个片段起点
        current_start += step_frames
        part_idx += 1

    cap.release()
    print("完成！")


def main():
    # 关键参数在此处调节
    input_video = r"./data/P1/P1Phone1.mp4"     # 输入视频路径
    output_dir = r"./video_splits_batch/P1Phone1"   # 输出目录
    window_seconds = 5.0                  # 每段时长(秒)
    overlap_seconds = 0.0                 # 段间重叠(秒)，例如1.0表示相邻片段重叠1秒
    start_offset = 0.0                    # 起始偏移(秒)
    end_offset = None                     # 结束偏移(秒)，None表示到视频末尾
    codec = "mp4v"                        # 常见: mp4v(h264替代兼容性一般), XVID(avi)
    output_ext = "mp4"                    # 输出扩展名: mp4/avi 等
    output_prefix = ""                    # 输出文件名前缀，留空默认用源文件名

    split_single_video(
        video_path=input_video,
        output_dir=output_dir,
        window_seconds=window_seconds,
        overlap_seconds=overlap_seconds,
        start_offset=start_offset,
        end_offset=end_offset,
        codec=codec,
        output_ext=output_ext,
        output_prefix=output_prefix,
    )


if __name__ == "__main__":
    main()
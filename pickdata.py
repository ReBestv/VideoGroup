import os
import random
import shutil
import re

def extract_subject_id(filename):
    # 假设文件名形如 P1_xxx.mp4 或 S03-action.mp4
    m = re.match(r'(P\d+|S\d+)', filename)
    if m:
        return m.group(1)
    # 回退：用下划线前缀
    return filename.split('_')[0]

def sample_videos_per_person_per_class(
    src_root="VideoData/all",
    dst_root="VideoData/small_sample",
    n_per_class=1,
    video_exts=('.mp4', '.avi', '.mov', '.mkv', '.webm'),
    seed=42
):
    random.seed(seed)
    if not os.path.exists(dst_root):
        os.makedirs(dst_root)
    class_names = [d for d in os.listdir(src_root) if os.path.isdir(os.path.join(src_root, d))]
    print(f"检测到类别: {class_names}")

    # 统计所有人的编号
    all_subjects = set()
    class_files = {}
    for cls in class_names:
        src_cls_dir = os.path.join(src_root, cls)
        files = [f for f in os.listdir(src_cls_dir) if f.lower().endswith(video_exts)]
        class_files[cls] = files
        for f in files:
            subj = extract_subject_id(f)
            all_subjects.add(subj)
    all_subjects = sorted(list(all_subjects))
    print(f"检测到人员: {all_subjects}")

    for cls in class_names:
        src_cls_dir = os.path.join(src_root, cls)
        dst_cls_dir = os.path.join(dst_root, cls)
        os.makedirs(dst_cls_dir, exist_ok=True)
        files = class_files[cls]
        # 按人员分组
        subj2files = {}
        for f in files:
            subj = extract_subject_id(f)
            subj2files.setdefault(subj, []).append(f)
        for subj in all_subjects:
            subj_files = subj2files.get(subj, [])
            if not subj_files:
                print(f"类别 {cls} 下人员 {subj} 没有视频，跳过。")
                continue
            chosen = random.sample(subj_files, min(n_per_class, len(subj_files)))
            print(f"类别 {cls} 人员 {subj}: 抽取 {len(chosen)} 个视频。")
            for f in chosen:
                src_path = os.path.join(src_cls_dir, f)
                dst_path = os.path.join(dst_cls_dir, f)
                shutil.copy2(src_path, dst_path)
                print(f"  复制: {src_path} -> {dst_path}")

    print("抽取完成。")

if __name__ == "__main__":
    # 可根据需要修改参数
    sample_videos_per_person_per_class(
        src_root="VideoData/all",
        dst_root="VideoData/small_sample",
        n_per_class=1,  # 每个人每类抽取1个视频
        seed=42
    )
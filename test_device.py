import torch

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def main():
    device = get_device()
    if device.type == "cuda":
        gpu_count = torch.cuda.device_count()
        current = torch.cuda.current_device()
        name = torch.cuda.get_device_name(current)
        print(f"当前使用设备: GPU (cuda:{current}) - {name}")
        print(f"可用GPU数量: {gpu_count}")
    else:
        print("当前使用设备: CPU")
    # 进一步验证一次张量放置
    x = torch.randn(1).to(device)
    print(f"张量所在设备: {x.device}")

if __name__ == "__main__":
    main()
import time
import numpy as np
from torch import nn
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def sync() -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def bench(net: nn.Module, side: int, repeats: int = 100) -> None:
    x = torch.randn(1, 3, side, side, device=device)
    for _ in range(10):
        net(x)
    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        net(x)
        sync()  # 包含提交和等待本次前向完成
        times.append((time.perf_counter()-start)*1000)
    peak = torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else None
    print(side, "P50/P95 毫秒", np.percentile(times, [50, 95]),
          "串行张/秒", 1000/np.mean(times), "峰值 MiB", peak)


model = nn.Sequential(nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
                      nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 2)).to(device).eval()
print("设备与参数量", device, sum(p.numel() for p in model.parameters()))
for size in (160, 320):
    bench(model, size)

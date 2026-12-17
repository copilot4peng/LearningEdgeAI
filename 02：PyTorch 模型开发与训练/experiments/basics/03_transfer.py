import time
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

gpu = device.type == "cuda"
x = torch.ones((4, 3, 224, 224), pin_memory=gpu)


def roundtrip() -> torch.Tensor:
    a = x.to(device, non_blocking=gpu)
    return (a * 2).mean(dim=(2, 3)).cpu()  # 只取每通道均值


roundtrip()
if gpu:
    torch.cuda.synchronize()
start = time.perf_counter()
for _ in range(20):
    out = roundtrip()
if gpu:
    torch.cuda.synchronize()
print("平均毫秒", (time.perf_counter() - start) * 50, device, out.shape)
torch.testing.assert_close(out, torch.full_like(out, 2))

import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x = torch.arange(12, device=device, dtype=torch.float32).reshape(3, 4)
crop = x[1:, 1::2]
for name, t in (("原图", x), ("裁剪", crop), ("转置", x.T)):
    print(name, tuple(t.shape), t.stride(), t.storage_offset(), t.is_contiguous())
snapshot = crop.clone()  # 保留修改之前的像素
crop[1, 0] = -1
print("原图与快照", x[2, 1].item(), snapshot[1, 0].item())
assert x[2, 1].item() == -1 and snapshot[1, 0].item() == 9

import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

pixels = torch.randint(0, 256, (2, 4, 5, 3), dtype=torch.uint8)
x = pixels.permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255
y = torch.tensor([0, 2], device=device, dtype=torch.long)
assert x.ndim == 4 and x.size(1) == 3 and x.device == y.device
assert y.dtype == torch.long and y.shape == (len(x),)
print("输入", x.shape, x.dtype, x.device, x.numel() * x.element_size(), "字节")
print("首像素", pixels[0, 0, 0].tolist(), x[0, :, 0, 0].tolist())  # 对齐通道

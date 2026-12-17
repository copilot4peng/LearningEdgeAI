from pathlib import Path
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18
from torch import nn
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

weights = ResNet18_Weights.IMAGENET1K_V1
local = Path("runs/resnet18-f37072fd.pth")
if local.exists():
    net = resnet18(weights=None)
    net.load_state_dict(torch.load(local, map_location="cpu", weights_only=True))
else:
    net = resnet18(weights=weights)  # 首次联网下载到 torch 缓存
x = weights.transforms()(Image.new("RGB", (320, 240), "gray")).unsqueeze(0).to(device)
print("旧分类层", net.fc)
net.fc = nn.Linear(net.fc.in_features, 2)
net.to(device).eval()
with torch.inference_mode():
    print("变换后、输出", x.shape, net(x).shape)
print("分类层参数", sum(p.numel() for p in net.fc.parameters()))

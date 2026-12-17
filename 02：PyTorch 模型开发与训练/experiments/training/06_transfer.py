from pathlib import Path
import sys
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from torch import nn
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

weights = ResNet18_Weights.IMAGENET1K_V1
random_features = "--random" in sys.argv
file = Path("runs/resnet18-f37072fd.pth")
net = resnet18(weights=None if random_features or file.exists() else weights)
if file.exists() and not random_features:
    net.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"))
net.fc = nn.Identity()
net.to(device).eval().requires_grad_(False)


@torch.no_grad()
def extract(split: str) -> tuple:
    data = ImageFolder("runs/parts/" + split, weights.transforms())
    chunks = [(net(x.to(device)), y.to(device)) for x, y in DataLoader(data, 8)]
    return tuple(torch.cat(items) for items in zip(*chunks))


x, y = extract("train")
v, t = extract("val")
torch.manual_seed(7)
head = nn.Linear(x.size(1), 2).to(device)
opt = torch.optim.AdamW(head.parameters(), lr=0.003)
for step in range(30):
    opt.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(head(x), y)
    loss.backward()
    opt.step()
    if step % 5 == 0 or step == 29:
        with torch.no_grad():
            print(step, "更新前损失", loss.item(), "更新后验证准确率",
                  (head(v).argmax(1) == t).float().mean().item())
torch.save({"head": head.state_dict(), "optimizer": opt.state_dict(),
            "random": random_features, "steps": 30}, f"runs/probe_{random_features}.pt")

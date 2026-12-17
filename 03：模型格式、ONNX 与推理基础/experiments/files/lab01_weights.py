from pathlib import Path
import torch
from torch import nn


class TwoWays(nn.Module):
    def __init__(self, before: bool):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([[1., -1.], [2., 1.]]))
        self.b = nn.Parameter(torch.tensor([0.5, -0.5]))
        self.before = before  # 普通 Python 属性不进入默认状态字典

    def forward(self, x):
        mm = x @ self.w
        return torch.relu(mm + self.b) if self.before else torch.relu(mm) + self.b


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
a, b = TwoWays(True).to(device).eval(), TwoWays(False).to(device).eval()
file = Path("runs/files/weights.pt")
file.parent.mkdir(parents=True, exist_ok=True)
torch.save(a.state_dict(), file)
state = torch.load(file, weights_only=True, map_location="cpu")
print("键", list(state), "加载", b.load_state_dict(state, strict=True))
x = torch.tensor([[2., 1.], [-1., 3.]], device=device)
with torch.inference_mode():
    print("模型 A", a(x).tolist(), "模型 B", b(x).tolist())
    print("逐元素差", (a(x)-b(x)).tolist())

from pathlib import Path
from torch import nn
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

folder = Path("runs/basics")
folder.mkdir(parents=True, exist_ok=True)
model = nn.Linear(2, 1).to(device)
opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
x = torch.ones(2, 2, device=device)
opt.zero_grad(set_to_none=True)
model(x).square().mean().backward()
opt.step()
torch.save(model.state_dict(), folder / "weights.pt")
torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
            "next_epoch": 1}, folder / "last.pt")
state = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
other = nn.Linear(2, 1).to(device)
other.load_state_dict(state["model"])
restored = torch.optim.SGD(other.parameters(), lr=1.0, momentum=0.9)
restored.load_state_dict(state["optimizer"])  # 恢复时覆盖初始 lr
with torch.inference_mode():
    torch.testing.assert_close(other.eval()(x), model.eval()(x))
print("输出一致，下一轮", state["next_epoch"], "学习率", restored.param_groups[0]["lr"])

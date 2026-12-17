from pathlib import Path
from torch import nn
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build():
    model = nn.Linear(2, 2).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.2, momentum=0.9)
    sch = torch.optim.lr_scheduler.StepLR(opt, 1, gamma=0.5)
    return model, opt, sch


def step(m, o, s):
    idx = torch.randperm(6)[:3]  # 仅 CPU 随机源决定本轮输入
    x = torch.eye(2)[idx % 2].to(device)
    o.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(m(x), (idx % 2).to(device))
    loss.backward()
    o.step()
    s.step()
    print("索引、损失、下轮 lr", idx.tolist(), loss.item(), s.get_last_lr())


path = Path("runs/restart/last.pt")
path.parent.mkdir(parents=True, exist_ok=True)
a, opt, sch = build()
step(a, opt, sch)
temp = path.with_suffix(".tmp")
torch.save(dict(model=a.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(),
                next_epoch=1, rng=torch.get_rng_state()), temp)
temp.replace(path)
step(a, opt, sch)
b, opt2, sch2 = build()
ck = torch.load(path, weights_only=True, map_location="cpu")
b.load_state_dict(ck["model"])
opt2.load_state_dict(ck["opt"])
sch2.load_state_dict(ck["sch"])
torch.set_rng_state(ck["rng"])
print("从轮次索引恢复", ck["next_epoch"])
step(b, opt2, sch2)
for p, q in zip(a.parameters(), b.parameters()):
    torch.testing.assert_close(p, q)
print("恢复更新与连续更新一致")

from torch import nn
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x = torch.randn(128, 2, device=device)
source = (x[:, 0] > 0).long()
target = (x[:, 0] + 0.7 * x[:, 1] > 0).long()
body = nn.Sequential(nn.Linear(2, 8), nn.Tanh()).to(device)
net = nn.Sequential(body, nn.Linear(8, 2)).to(device)


def update(opt, y: torch.Tensor, steps: int) -> None:
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(net(x), y)
        loss.backward()
        opt.step()


update(torch.optim.SGD(net.parameters(), lr=0.2), source, 30)
net[1] = nn.Linear(8, 2).to(device)
net.zero_grad(set_to_none=True)
body.requires_grad_(False)
opt = torch.optim.SGD(net[1].parameters(), lr=0.1, momentum=0.9)
for phase in ("适配头部", "共同微调"):
    if phase == "共同微调":
        body.requires_grad_(True)
        opt.add_param_group({"params": body.parameters(), "lr": 0.005})
    before = [p.detach().clone() for p in (body[0].weight, net[1].weight)]
    update(opt, target, 15)
    with torch.no_grad():
        print(phase, "层变化", [(p-b).norm().item()
              for p, b in zip((body[0].weight, net[1].weight), before)])

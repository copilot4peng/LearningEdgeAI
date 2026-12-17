from torch import nn
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

backbone = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4)).to(device)
head = nn.Linear(4, 2).to(device)
net = nn.Sequential(backbone, head)
backbone.requires_grad_(False)
opt = torch.optim.SGD(head.parameters(), lr=0.1)
x = torch.randn(8, 3, device=device) + 3
y = torch.arange(8, device=device) % 2
for stage in ("只冻结参数", "同时固定统计", "解冻"):
    net.train()
    net.zero_grad(set_to_none=True)
    if stage == "同时固定统计":
        backbone.eval()
    if stage == "解冻":
        backbone.requires_grad_(True)
        opt.add_param_group({"params": backbone.parameters(), "lr": 0.01})
    w = backbone[0].weight.detach().clone()
    mu = backbone[1].running_mean.clone()
    nn.functional.cross_entropy(net(x), y).backward()
    opt.step()
    print(stage, "权重变化", (backbone[0].weight.detach()-w).norm().item(),
          "均值变化", (backbone[1].running_mean-mu).norm().item())

from torch import nn
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

net = nn.Linear(2, 2, bias=False).to(device)
nn.init.zeros_(net.weight)
opt = torch.optim.SGD(net.parameters(), lr=0.4)
schedule = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
x = torch.eye(2, device=device)
y = torch.arange(2, device=device)
for epoch in range(2):
    opt.zero_grad(set_to_none=True)
    loss = nn.functional.cross_entropy(net(x), y)
    loss.backward()
    print("轮次、损失、梯度", epoch, loss.item(), net.weight.grad.tolist())
    print("本轮学习率", opt.param_groups[0]["lr"])
    opt.step()  # 到这里参数才被改写
    print("更新后", net.weight.tolist())
    schedule.step()

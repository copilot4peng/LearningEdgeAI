from torch import nn
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.fast = nn.Linear(2, 1)
        self.slow = nn.Linear(2, 1)

    def forward(self, x: torch.Tensor, fast: bool) -> torch.Tensor:
        return self.fast(x) if fast else self.slow(x)


net = Router().to(device).eval()
x = torch.ones(1, 2, device=device)
hook = net.register_forward_hook(lambda m, args, out: print("出口", out.shape))
for use_fast in (True, False):
    net.zero_grad(set_to_none=True)  # 清掉上次路径的梯度
    out = net(x, use_fast)
    out.sum().backward()
    print(type(out.grad_fn).__name__, [k for k, p in net.named_parameters() if p.grad is not None])
hook.remove()
with torch.inference_mode():
    print("推理记录梯度", net(x, True).requires_grad)

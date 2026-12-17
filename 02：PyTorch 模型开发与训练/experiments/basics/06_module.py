from torch import nn
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SensorNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("offset", torch.tensor([1., 2.]))
        self.layers = nn.Sequential(nn.Linear(2, 4), nn.ReLU(), nn.Linear(4, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x - self.offset)  # [B,2] 与 [2] 广播


net = SensorNet().to(device)
print("状态", list(net.state_dict()))
print("参数", sum(t.numel() for t in net.parameters()))
print("缓冲区", list(net.named_buffers()))
print("输出", net(torch.ones(3, 2, device=device)).shape)

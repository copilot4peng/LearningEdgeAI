"""与 common.py 同参数、同运算的 PyTorch 基线。"""
import torch
from torch import nn
from experiments.common import W, B


class PairNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.from_numpy(W.copy()))
        self.b = nn.Parameter(torch.from_numpy(B.copy()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x @ self.w + self.b)


def export_pair(net: nn.Module, output, dynamic: bool = True) -> None:
    # 用批次 2 捕获。0 和 1 可能被导出器特殊化。
    example = torch.ones(2, 2, dtype=torch.float32)
    shapes = {"x": {0: torch.export.Dim("batch", min=1, max=16)}} if dynamic else None
    torch.onnx.export(net.cpu().eval(), (example,), str(output), dynamo=True,
                      input_names=["x"], output_names=["y"], opset_version=18,
                      dynamic_shapes=shapes, external_data=False)

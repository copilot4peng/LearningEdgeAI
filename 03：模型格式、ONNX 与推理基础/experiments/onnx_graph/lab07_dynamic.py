from pathlib import Path
import numpy as np
import torch
from torch import nn
import onnxruntime as ort


class ColorMean(nn.Module):
    def forward(self, x):
        return x.mean(dim=(2, 3))


def validate(x):
    if x.ndim != 4:
        raise ValueError("期望 NCHW")
    n, c, h, w = x.shape
    if c != 3 or not (1 <= n <= 8 and 8 <= h <= 256 and 8 <= w <= 256):
        raise ValueError(f"超出服务范围 {x.shape}")


file = Path("runs/dynamic/colors.onnx")
file.parent.mkdir(parents=True, exist_ok=True)
Dim = torch.export.Dim
dims = {0: Dim("batch", min=1, max=8), 2: Dim("height", min=8, max=256),
        3: Dim("width", min=8, max=256)}
net = ColorMean().eval()
torch.onnx.export(net, (torch.zeros(2, 3, 32, 48),), str(file), dynamo=True,
                  opset_version=18, dynamic_shapes={"x": dims}, external_data=False,
                  input_names=["images"], output_names=["colors"])
s = ort.InferenceSession(str(file), providers=["CPUExecutionProvider"])
print("入口", s.get_inputs()[0].shape)
rng = np.random.default_rng(42)
for shape in ((1, 3, 8, 8), (2, 3, 32, 65), (3, 3, 81, 16), (8, 3, 256, 256)):
    x = rng.random(shape, dtype=np.float32)
    validate(x)
    y = s.run(["colors"], {"images": x})[0]
    ref = net(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(y, ref, atol=1e-5, rtol=1e-5)
    print(shape, "→", y.shape, "最大差", np.max(np.abs(y-ref)))

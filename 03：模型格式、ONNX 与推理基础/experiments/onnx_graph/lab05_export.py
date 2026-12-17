import onnx
import onnxruntime as ort
import torch
from experiments.torch_model import PairNet, export_pair
import numpy as np
from experiments.common import X, folder

net = PairNet().cpu().eval()
out = folder("export")
torch.save(net.state_dict(), out/"weights.pt")
net.load_state_dict(torch.load(out/"weights.pt", map_location="cpu", weights_only=True))
with torch.inference_mode():
    expected = net(torch.from_numpy(X)).numpy()
path = out/"static.onnx"
export_pair(net, path, dynamic=False)
model = onnx.load(path)
onnx.checker.check_model(model, full_check=True)
s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
actual = s.run(["y"], {"x": X})[0]
print("节点", [n.op_type for n in model.graph.node])
print("接口", s.get_inputs()[0].shape, "实际结果", actual)
assert actual.shape == expected.shape and actual.dtype == expected.dtype
np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)

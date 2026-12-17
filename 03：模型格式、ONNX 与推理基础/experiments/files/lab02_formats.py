import onnx
import torch
from experiments.torch_model import PairNet
import numpy as np
from experiments.common import X, build, make_session, folder

out = folder("formats")
net = PairNet().eval()
torch.save(net.state_dict(), out/"pair.pth")
torch.save({"model": net.state_dict(), "epoch": 3, "kind": "PairNet"}, out/"pair.pt")
onnx.save(build(), out/"pair.onnx")
for name in ("pair.pth", "pair.pt"):
    file = out / name
    obj = torch.load(file, weights_only=True, map_location="cpu")
    print(name, file.stat().st_size, "字节，顶层键", list(obj))
    net.load_state_dict(obj.get("model", obj))
model = onnx.load(out/"pair.onnx")
onnx.checker.check_model(model)
print("图节点", [n.op_type for n in model.graph.node])
with torch.inference_mode():
    np.testing.assert_allclose(make_session(model).run(["y"], {"x": X})[0],
                               net(torch.from_numpy(X)).numpy())
print("两种计算一致")

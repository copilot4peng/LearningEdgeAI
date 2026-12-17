import onnxruntime as ort
import torch
from experiments.torch_model import PairNet, export_pair
import numpy as np
from experiments.common import X, make_session, folder

out = folder("align")
net = PairNet().cpu().eval()
export_pair(net, out/"pair.onnx")
sessions = {"manual": make_session(),
            "export": ort.InferenceSession(str(out/"pair.onnx"), providers=["CPUExecutionProvider"])}
rng = np.random.default_rng(42)
cases = {"known": X, "zero": np.zeros((1, 2), np.float32),
         "edge": np.array([[-0.5, 0], [-0.4999, 0]], np.float32),
         "random": rng.normal(size=(7, 2)).astype(np.float32)}
for name, x in cases.items():
    with torch.inference_mode():
        ref = net(torch.from_numpy(x.copy())).numpy()
    saved = {"x": x, "ref": ref}
    for tag, session in sessions.items():
        y = session.run(["y"], {"x": x})[0]
        if ref.shape != y.shape or ref.dtype != y.dtype:
            raise ValueError(f"{name} 接口不一致")
        if not np.isfinite(ref).all() or not np.isfinite(y).all():
            raise ValueError(f"{name} 有非有限输出")
        saved[tag] = y
        print(name, tag, "最大差", np.abs(y-ref).max())
        np.testing.assert_allclose(y, ref, rtol=1e-5, atol=1e-6)
    np.savez(out/f"{name}.npz", **saved)

from copy import deepcopy
import onnx
import onnxruntime as ort
from onnx import numpy_helper as nh
import numpy as np
from experiments.common import X, B, build, make_session, folder

def capture(model, x):
    debug = onnx.shape_inference.infer_shapes(deepcopy(model), strict_mode=True)
    values = {t.name: t for t in debug.graph.value_info}
    for name in ("mm", "z"):
        debug.graph.output.add().CopyFrom(values[name])
    onnx.checker.check_model(debug)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    s = make_session(debug, options=opts)
    names = ["mm", "z", "y"]
    return dict(zip(names, s.run(names, {"x": x}), strict=True))


good = build()
bad = deepcopy(good)
bad.graph.initializer[1].CopyFrom(nh.from_array(B + np.array([0, .25], np.float32), "b"))
left, right = capture(good, X), capture(bad, X)
failed = []
for key in ("mm", "z", "y"):
    delta = np.abs(left[key]-right[key])
    print(key, "逐项差", delta.tolist())
    if not np.allclose(left[key], right[key], rtol=1e-5, atol=1e-6):
        failed.append(key)
print("首次差异", failed[0] if failed else "无")
np.savez(folder("debug")/"first.npz", x=X, normal=left["z"], changed=right["z"])

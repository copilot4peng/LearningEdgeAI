import onnx
from onnx import numpy_helper as nh
import numpy as np
from experiments.common import X, build, reference, make_session

model = build()
for tensor in model.graph.initializer:
    a = nh.to_array(tensor)
    print("初始化值", tensor.name, a.shape, a.dtype, a.tolist())
debug = onnx.shape_inference.infer_shapes(model, strict_mode=True)
info = {v.name: v for v in debug.graph.value_info}
print("可见的中间描述", list(info))
if "z" not in info:
    raise KeyError("未推断到 z，请检查节点输出名")
debug.graph.output.add().CopyFrom(info["z"])
onnx.checker.check_model(debug)
y, z = make_session(debug).run(["y", "z"], {"x": X})
print("加偏置后", z, "激活后", y)
np.testing.assert_allclose(y, reference(X))

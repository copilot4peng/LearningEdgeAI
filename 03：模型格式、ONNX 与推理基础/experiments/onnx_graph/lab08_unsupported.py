from onnx import helper as h, TensorProto as T
import onnx
import numpy as np
from experiments.common import X, make_session

def square(custom: bool):
    args = [h.make_tensor_value_info(k, T.FLOAT, ["N", 2]) for k in ("x", "y")]
    opsets = [h.make_opsetid("", 18)]
    if custom:
        node = h.make_node("Square", ["x"], ["y"], domain="example.course")
        opsets.append(h.make_opsetid("example.course", 1))
    else:
        node = h.make_node("Mul", ["x", "x"], ["y"])
    g = h.make_graph([node], "square", args[:1], args[1:])
    return h.make_model(g, ir_version=10, opset_imports=opsets)


original = square(True)
onnx.checker.check_model(original)
try:
    make_session(original)
except Exception as exc:  # 这里特意观察不同版本运行时给出的诊断
    print("自定义会话建立失败", type(exc).__name__, str(exc)[:300])
fixed = square(False)
onnx.checker.check_model(fixed, full_check=True)
s = make_session(fixed)
for x in (X, np.array([[0., -0.01]], dtype=np.float32)):
    actual = s.run(None, {"x": x})[0]
    np.testing.assert_allclose(actual, np.square(x))
    print("标准算子输出", actual)

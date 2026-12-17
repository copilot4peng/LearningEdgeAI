from onnx import helper as h, TensorProto as T, numpy_helper as nh
import onnx
import numpy as np
from experiments.common import X, make_session

weight = np.array([[1, 0], [0, 1], [1, -1]], dtype=np.float32)
bias = np.array([0, 1, 2], dtype=np.float32)
node = h.make_node("Gemm", ["x", "weight", "bias"], ["y"], transB=1)
graph = h.make_graph([node], "linear",
    [h.make_tensor_value_info("x", T.FLOAT, ["N", 2])],
    [h.make_tensor_value_info("y", T.FLOAT, ["N", 3])],
    [nh.from_array(weight, "weight"), nh.from_array(bias, "bias")])
model = h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid("", 18)])
onnx.checker.check_model(model, full_check=True)
y = make_session(model).run(None, {"x": X})[0]
print("算子", node.op_type, "属性", [(a.name, h.get_attribute_value(a)) for a in node.attribute])
print("分数", y)
np.testing.assert_allclose(y, X @ weight.T + bias)

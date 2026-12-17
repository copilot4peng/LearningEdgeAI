import onnx
from onnx import helper as h, TensorProto as T
import numpy as np
from experiments.common import make_session

x = np.zeros((1, 2, 3), np.float32)
for version in (11, 13):
    node = h.make_node("Softmax", ["x"], ["p"], axis=1)
    items = [h.make_tensor_value_info(n, T.FLOAT, list(x.shape)) for n in ("x", "p")]
    graph = h.make_graph([node], "axis", items[:1], items[1:])
    m = h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid("", version)])
    onnx.checker.check_model(m, full_check=True)
    y = make_session(m).run(None, {"x": x})[0]
    schema = onnx.defs.get_schema("Softmax", version, "")
    print("导入与定义", version, schema.since_version, "单项", y[0, 0, 0],
          "沿轴一求和", y.sum(axis=1))

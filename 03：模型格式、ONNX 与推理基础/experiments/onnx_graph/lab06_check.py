from copy import deepcopy
import onnx
from onnx import numpy_helper as nh
import numpy as np
from experiments.common import X, B, build, reference, make_session

good = build()
broken = deepcopy(good)
broken.graph.node[1].input[0] = "missing"
changed = deepcopy(good)
changed.graph.initializer[1].CopyFrom(nh.from_array(B + np.array([1, 0], np.float32), "b"))
for title, graph in (("原图", good), ("断边", broken), ("改偏置", changed)):
    try:
        onnx.checker.check_model(graph, full_check=True)
    except onnx.checker.ValidationError as exc:
        print(title, "检查未过", str(exc).splitlines()[0])
        continue
    shape_graph = onnx.shape_inference.infer_shapes(graph, strict_mode=True)
    out = make_session(shape_graph).run(None, {"x": X})[0]
    print(title, "结构通过，最大偏差", np.abs(out-reference(X)).max())

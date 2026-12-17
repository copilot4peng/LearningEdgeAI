from copy import deepcopy
import onnx
import onnxruntime as ort
import numpy as np
from experiments.common import build, reference, make_session, folder

base = build()
g = base.graph
g.node[1].input[0] = "alias"
g.node.insert(1, onnx.helper.make_node("Identity", ["mm"], ["alias"], name="extra"))
onnx.checker.check_model(base, full_check=True)
simple = deepcopy(base)
g = simple.graph
index = next(i for i, n in enumerate(g.node) if n.name == "extra")
node = g.node[index]
src, dst = node.input[0], node.output[0]
if node.op_type != "Identity" or node.domain or any(v.name == dst for v in g.output):
    raise ValueError("仅允许删除标准域内部 Identity")
if any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
       for n in g.node for a in n.attribute):
    raise ValueError("本例不处理嵌套图")
for n in g.node:
    for j, key in enumerate(n.input):
        if key == dst:
            n.input[j] = src
del g.node[index]
onnx.checker.check_model(simple, full_check=True)
options = ort.SessionOptions()
options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
before, after = [make_session(m, options=options) for m in (base, simple)]
rng = np.random.default_rng(42)
for n in (1, 2, 7):
    values = rng.normal(size=(n, 2)).astype(np.float32)
    y0, y1 = [s.run(["y"], {"x": values})[0] for s in (before, after)]
    np.testing.assert_allclose(y0, y1, atol=1e-6)
    np.testing.assert_allclose(y1, reference(values), atol=1e-6)
    print("通过批次", n, "节点变化", len(base.graph.node), len(g.node))
onnx.save(simple, folder("simplify") / "simple.onnx")

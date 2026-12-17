import onnx
import onnxruntime as ort
import numpy as np
from experiments.common import X, make_session, folder

outputs = []
for name, level in (("off", ort.GraphOptimizationLevel.ORT_DISABLE_ALL),
                    ("basic", ort.GraphOptimizationLevel.ORT_ENABLE_BASIC)):
    options = ort.SessionOptions()
    options.graph_optimization_level = level
    file = folder("optimize") / f"{name}.onnx"
    options.optimized_model_filepath = str(file.resolve())
    session = make_session(options=options)
    y = session.run(None, {"x": X})[0]
    outputs.append(y)
    print(name, [(n.domain, n.op_type) for n in onnx.load(file).graph.node])
np.testing.assert_allclose(outputs[0], outputs[1], rtol=1e-5, atol=1e-6)
print("同输入最大差", np.abs(outputs[0]-outputs[1]).max())

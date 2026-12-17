import time
import numpy as np
import onnxruntime as ort
from onnx import helper as h, TensorProto as T, numpy_helper as nh

rng = np.random.default_rng(42)
x = rng.standard_normal((64, 512), dtype=np.float32)
w = rng.standard_normal((512, 512), dtype=np.float32)
graph = h.make_graph([h.make_node("MatMul", ["x", "w"], ["y"])], "cpu",
    [h.make_tensor_value_info("x", T.FLOAT, [64, 512])],
    [h.make_tensor_value_info("y", T.FLOAT, [64, 512])], [nh.from_array(w, "w")])
model = h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid("", 18)])
blob = model.SerializeToString()
ref = x @ w


def bench(threads: int) -> None:
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    s = ort.InferenceSession(blob, sess_options=o, providers=["CPUExecutionProvider"])
    times = []
    for _ in range(110):
        t0 = time.perf_counter_ns()
        result = s.run(None, {"x": x})[0]
        times.append((time.perf_counter_ns()-t0)/1e6)
    print("线程", threads, "P50/P95 毫秒", np.percentile(times[10:], [50, 95]),
          "最大绝对差", np.max(np.abs(ref-result)))
    np.testing.assert_allclose(result, ref, rtol=1e-4, atol=2e-4)


for n in (1, 2, 4):
    bench(n)

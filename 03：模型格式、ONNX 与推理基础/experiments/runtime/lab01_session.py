from time import perf_counter_ns
import onnxruntime as ort
import numpy as np
from experiments.common import X, build, reference

blob = build().SerializeToString()
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
start = perf_counter_ns()
session = ort.InferenceSession(blob, sess_options=opts, providers=["CPUExecutionProvider"])
print("创建会话 ms", (perf_counter_ns()-start)/1e6)
feed = {"x": X}
samples = []
for _ in range(111):
    before = perf_counter_ns()
    y = session.run(["y"], feed)[0]
    samples.append((perf_counter_ns()-before)/1e6)
np.testing.assert_allclose(y, reference(X))
print("首次 ms", samples[0], "热运行 P50、P95 ms", np.percentile(samples[11:], [50, 95]))
print("会话后端", session.get_providers())

import argparse
import hashlib
import time
import onnxruntime as ort
import numpy as np
from experiments.common import X, build, reference, make_session, folder

p = argparse.ArgumentParser()
p.add_argument("--tag", default="local-fp32")
args = p.parse_args()
m = build(batch=2)
digest = hashlib.sha256(m.SerializeToString()).hexdigest()[:16]
cache = folder(f"trt/{args.tag}/{ort.__version__}/{digest}").resolve()
trt, cuda = "TensorrtExecutionProvider", "CUDAExecutionProvider"
available = ort.get_available_providers()
order = []
if trt in available:
    order.append((trt, {"device_id": 0, "trt_fp16_enable": False,
                        "trt_engine_cache_enable": True, "trt_engine_cache_path": str(cache)}))
if cuda in available:
    order.append(cuda)
order.append("CPUExecutionProvider")
for i in range(2):
    start = time.perf_counter()
    try:
        s = make_session(m, order)
    except Exception as exc:
        print("优先后端不可用，执行 CPU 对照", exc)
        s = make_session(m)
    built = time.perf_counter()
    y = s.run(None, {"x": X})[0]
    print(i, "登记", s.get_providers(), "建会话、首次调用 ms",
          (built-start)*1000, (time.perf_counter()-built)*1000)
    np.testing.assert_allclose(reference(X), y, rtol=1e-5, atol=1e-6)
    if trt not in s.get_providers():
        print("未使用 TensorRT EP，仅作其他后端对照")
    del s
print("缓存文件", [f.name for f in cache.iterdir()])

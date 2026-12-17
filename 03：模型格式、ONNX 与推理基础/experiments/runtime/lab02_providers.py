import onnxruntime as ort
import numpy as np
from experiments.common import X, reference, make_session

available = ort.get_available_providers()
request = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
print("包报告", available, "本次请求", request)
try:
    session = make_session(providers=request)
except Exception as err:
    print("优先会话未建立，改用 CPU", err)
    session = make_session()
active = session.get_providers()
print("实际登记", active)
if "CUDAExecutionProvider" not in active:
    print("这是 CPU 对照，不标作 CUDA 结果")
y = session.run(None, {"x": X})[0]
np.testing.assert_allclose(y, reference(X))
print("输出", y.tolist())

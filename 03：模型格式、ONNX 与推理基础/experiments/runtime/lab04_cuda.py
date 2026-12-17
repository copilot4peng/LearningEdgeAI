import torch
import onnxruntime as ort
import numpy as np
from experiments.common import X, make_session

cpu = make_session().run(["y"], {"x": X})[0]
print("CPU 参考", cpu.tolist())
cuda = "CUDAExecutionProvider"
if cuda not in ort.get_available_providers():
    print("当前 ORT 无 CUDA EP，保留 CPU 对照")
else:
    try:
        s = make_session(providers=[(cuda, {"device_id": 0}), "CPUExecutionProvider"])
    except Exception as exc:
        print("CUDA 会话初始化失败，仅保留 CPU", exc)
    else:
        if cuda not in s.get_providers():
            print("CUDA 未成功登记，不能把此次结果标记成 GPU")
        else:
            ordinary = s.run(["y"], {"x": X})[0]
            binding = s.io_binding()
            device_x = ort.OrtValue.ortvalue_from_numpy(X, "cuda", 0)
            binding.bind_ortvalue_input("x", device_x)
            binding.bind_output("y", "cuda", 0)
            s.run_with_iobinding(binding)
            bound = binding.copy_outputs_to_cpu()[0]
            print("绑定输出设备", binding.get_outputs()[0].device_name())
            for title, values in (("普通调用", ordinary), ("绑定调用", bound)):
                print(title, "最大绝对差", np.max(np.abs(cpu-values)))
                np.testing.assert_allclose(values, cpu, rtol=1e-5, atol=1e-6)

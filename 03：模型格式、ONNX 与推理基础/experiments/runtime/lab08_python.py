import onnx
import onnxruntime as ort
import numpy as np
from experiments.common import X, build, reference, folder

class PairPredictor:
    def __init__(self, file):
        self.session = ort.InferenceSession(str(file), providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or inputs[0].type != "tensor(float)" or len(inputs[0].shape) != 2:
            raise ValueError("需要一个二维 FP32 输入")
        if inputs[0].shape[1] != 2 or "y" not in [v.name for v in outputs]:
            raise ValueError("需要两列特征和名为 y 的输出")
        self.key = inputs[0].name

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if x.ndim != 2 or x.shape[1] != 2 or not len(x) or x.dtype != np.float32:
            raise ValueError(f"需要 [N,2] 的 float32，得到 {x.shape} {x.dtype}")
        y = self.session.run(["y"], {self.key: np.ascontiguousarray(x)})[0]
        if y.shape != x.shape or not np.isfinite(y).all():
            raise ValueError("模型返回结果不符合约定")
        return y


path = folder("python")
onnx.save(build(), path/"pair.onnx")
predict = PairPredictor(path/"pair.onnx")
for i, x in enumerate((X, X[:1])):
    y = predict(x)
    np.savez(path/f"request_{i}.npz", x=x, y=y)
    print("请求", i, y.shape, "各行最大项索引", y.argmax(axis=1).tolist())
    np.testing.assert_allclose(y, reference(x))

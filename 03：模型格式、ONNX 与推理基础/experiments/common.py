"""全章公共样例。构图用 ONNX helper，推理时才导入运行时。"""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh

X = np.array([[2, 1], [-1, 3]], dtype=np.float32)
W = np.array([[1, -1], [2, 1]], dtype=np.float32)
B = np.array([0.5, -0.5], dtype=np.float32)


def build(batch="N", expose=False) -> onnx.ModelProto:
    """固定两列，批次可选。名称为 z 的中间结果可提升为输出。"""
    def info(name):
        return h.make_tensor_value_info(name, T.FLOAT, [batch, 2])

    nodes = [h.make_node("MatMul", ["x", "w"], ["mm"], name="product"),
             h.make_node("Add", ["mm", "b"], ["z"], name="bias"),
             h.make_node("Relu", ["z"], ["y"], name="positive")]
    graph = h.make_graph(nodes, "two_features", [info("x")],
                         [info("y")] + ([info("z")] if expose else []),
                         [nh.from_array(W, "w"), nh.from_array(B, "b")])
    # 手工图只使用 IR 10 的特性，独立指定标准域算子集
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10)


def reference(x: np.ndarray) -> np.ndarray:
    return np.maximum(x @ W + B, 0)


def make_session(model=None, providers=None, options=None):
    import onnxruntime as ort
    graph = build() if model is None else model
    return ort.InferenceSession(graph.SerializeToString(), sess_options=options,
                                providers=providers or ["CPUExecutionProvider"])


def folder(name: str) -> Path:
    path = Path("runs") / name
    path.mkdir(parents=True, exist_ok=True)
    return path


if __name__ == "__main__":
    model = build()
    onnx.checker.check_model(model)
    dest = folder("common") / "two.onnx"
    onnx.save(model, dest)
    print("模型", dest, "参考输出", reference(X))

from onnx import helper as h, TensorProto as T, numpy_helper as nh, checker
import numpy as np
from experiments.common import reference, make_session

def qdq(scale):
    s = nh.from_array(np.array(scale, dtype=np.float32), "s")
    z = nh.from_array(np.array(0, dtype=np.int8), "zero")
    nodes = [h.make_node("QuantizeLinear", ["x", "s", "zero"], ["q"]),
             h.make_node("DequantizeLinear", ["q", "s", "zero"], ["restored"])]
    ins = [h.make_tensor_value_info("x", T.FLOAT, ["N", 2])]
    outs = [h.make_tensor_value_info("restored", T.FLOAT, ["N", 2])]
    m = h.make_model(h.make_graph(nodes, "qdq", ins, outs, [s, z]),
                     ir_version=10, opset_imports=[h.make_opsetid("", 18)])
    checker.check_model(m, full_check=True)
    return make_session(m)


x = np.array([[1.013, .009], [5., -1.127], [-.49, .021]], dtype=np.float32)
baseline = reference(x)
for name, approx in (("FP16 存储", x.astype(np.float16).astype(np.float32)),
                     ("INT8 s=0.02", qdq(.02).run(None, {"x": x})[0]),
                     ("INT8 s=0.05", qdq(.05).run(None, {"x": x})[0])):
    delta = np.abs(reference(approx)-baseline)
    print(name, "恢复的第二行", approx[1], "输出 MAE 与最大差", delta.mean(), delta.max())

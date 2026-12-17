import numpy as np
from experiments.common import X, build, make_session

session = make_session(build(expose=True))
spec = session.get_inputs()[0]


def predict(a: np.ndarray) -> dict:
    if spec.type != "tensor(float)" or a.dtype != np.float32:
        raise TypeError(f"入口需要 float32，得到 {a.dtype}")
    if a.ndim != len(spec.shape):
        raise ValueError(f"秩错误 {a.shape}")
    for axis, (need, got) in enumerate(zip(spec.shape, a.shape, strict=True)):
        if isinstance(need, int) and need != got:
            raise ValueError(f"第 {axis} 轴期望 {need}，得到 {got}")
    if not 1 <= len(a) <= 16 or not np.isfinite(a).all():
        raise ValueError("超出本服务的批次或数值约定")
    names = ["z", "y"]
    values = session.run(names, {spec.name: np.ascontiguousarray(a)})
    return dict(zip(names, values, strict=True))


for example in (X, X[0], X.astype(np.float64), X[:, :1]):
    try:
        print("结果", predict(example))
    except (ValueError, TypeError) as exc:
        print("入口拒绝", exc)

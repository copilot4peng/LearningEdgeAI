"""数值统计与业务决策分开。仅比较同形的二维连续分数。"""
import numpy as np


def compare(ref, got, atol: float, rtol: float) -> dict:
    if not all(np.isfinite(t) and t >= 0 for t in (atol, rtol)):
        raise ValueError("容差必须有限且非负")
    if ref.shape != got.shape or ref.ndim != 2 or not ref.size or ref.shape[1] < 2:
        raise ValueError(f"需要两份同形的非空 [N,K] 分数，得到 {ref.shape} 和 {got.shape}")
    if ref.dtype.kind != "f" or got.dtype.kind != "f":
        raise TypeError("请先按部署协议反量化为实数，再比较连续分数")
    if not np.isfinite(ref).all() or not np.isfinite(got).all():
        raise ValueError("输出含 NaN 或 Inf，拒绝给出数值通过结论")
    a, b = ref.astype(np.float64), got.astype(np.float64)
    diff = np.abs(b-a)
    bad = diff > atol + rtol*np.abs(a)
    pos = tuple(int(v) for v in np.unravel_index(diff.argmax(), diff.shape))
    order = np.sort(a, axis=1)
    margin = order[:, -1]-order[:, -2]
    flipped = np.flatnonzero(a.argmax(1) != b.argmax(1)).tolist()
    return dict(shape=list(ref.shape), ref_dtype=str(ref.dtype), got_dtype=str(got.dtype),
                maximum=float(diff.max()), mean=float(diff.mean()),
                rmse=float(np.sqrt(np.mean(diff**2))), p95=float(np.percentile(diff, 95)),
                worst=list(pos), reference=float(a[pos]), candidate=float(b[pos]),
                bad_count=int(bad.sum()), count=int(bad.size),
                bad_rows=np.flatnonzero(bad.any(axis=1)).tolist(),
                top1_agreement=1-len(flipped)/len(a), flipped=flipped,
                min_margin=float(margin.min()), numeric_ok=not bool(bad.any()),
                decision_ok=not flipped)

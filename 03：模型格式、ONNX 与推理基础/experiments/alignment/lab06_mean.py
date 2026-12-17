import numpy as np

parts = [np.full(8, .1), np.array([1., -1.])]
count = 0
absolute = squared = signed = 0.
for diff in parts:
    if not np.isfinite(diff).all():
        raise ValueError("统计前遇到非有限误差")
    count += diff.size
    absolute += np.sum(np.abs(diff), dtype=np.float64)
    squared += np.sum(diff.astype(np.float64)**2)
    signed += np.sum(diff, dtype=np.float64)
if not count:
    raise ValueError("没有有效元素")
full = np.concatenate(parts)  # 仅用于这个小例子的交叉验证
print("逐批简单平均", np.mean([np.abs(a).mean() for a in parts]))
print("逐元素 MAE、RMSE、Bias", absolute/count, np.sqrt(squared/count), signed/count)
print("绝对差 P95、最大值", np.percentile(np.abs(full), 95), np.abs(full).max())
np.testing.assert_allclose(absolute/count, np.abs(full).mean())

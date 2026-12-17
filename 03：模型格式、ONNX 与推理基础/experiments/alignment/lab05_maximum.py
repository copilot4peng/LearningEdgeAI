import numpy as np


def worst(ref, got, k=3):
    if ref.shape != got.shape or not ref.size:
        raise ValueError("需要非空、形状完全相同的数组")
    if not np.isfinite(ref).all() or not np.isfinite(got).all():
        raise ValueError("先定位非有限值")
    delta = got.astype(np.float64)-ref.astype(np.float64)
    error = np.abs(delta)
    # 小张量用稳定排序，大张量可先 argpartition 再局部排序
    for index in np.argsort(-error.ravel(), kind="stable")[:k]:
        pos = tuple(map(int, np.unravel_index(index, error.shape)))
        print("扁平与多维索引", index, pos, "参考、候选、带符号差",
              ref[pos], got[pos], delta[pos])
    return error.max()


ref = np.arange(48, dtype=np.float32).reshape(2, 3, 2, 4)
got = ref.copy()
got[1, 2, 0, 3] -= 2.5
got[0, 1, 1, 0] += 0.25
got[1, 0, 0, 1] += 0.125
print("最大绝对误差", worst(ref, got))

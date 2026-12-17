import numpy as np
from experiments.common import X, make_session

s = make_session()


def run(x):
    return s.run(["y"], {"x": np.ascontiguousarray(x)})[0]


single = np.concatenate([run(x[None]) for x in X], axis=0)
batch = run(X)
print("逐行与整批最大差", np.abs(single-batch).max())
np.testing.assert_allclose(run(X[::-1]), batch[::-1])
# 故意引入批次耦合：同一输入在两种组合下产生不同结果
wrong_multi = batch - batch.mean(axis=0, keepdims=True)
wrong_single = single[0:1] - single[0:1].mean(axis=0, keepdims=True)
print("错误归一化，首样本", wrong_multi[0], wrong_single[0])

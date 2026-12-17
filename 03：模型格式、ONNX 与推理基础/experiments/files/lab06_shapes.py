import numpy as np
from experiments.common import build, make_session

for batch in (1, "N"):
    session = make_session(build(batch))
    print("声明", session.get_inputs()[0].shape)
    for n in (1, 2, 5):
        x = np.ones((n, 2), np.float32)
        try:
            print("送入", x.shape, "返回", session.run(None, {"x": x})[0].shape)
        except Exception as exc:
            if batch != 1 or n == 1 or "InvalidArgument" not in type(exc).__name__:
                raise
            print("预期的尺寸拒绝", x.shape, str(exc).splitlines()[0])

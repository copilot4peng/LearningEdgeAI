"""三组可手算的二类输出。它们不来自真实设备。"""
from pathlib import Path
import numpy as np

out = Path("runs/example_c")
out.mkdir(parents=True, exist_ok=True)
ref = np.array([[1., 1.000002], [3., -2.]], dtype=np.float32)
flip = ref.copy()
flip[0, 0] += 0.000004  # 在容差以内，却跨过相邻分数
large = ref.copy()
large[1, 0] += 0.5     # 分数变化显著，类别仍然相同
for name, data in (("ref", ref), ("flip", flip), ("large", large)):
    np.save(out / f"{name}.npy", data)
    print(name, "最大项索引", data.argmax(1).tolist())

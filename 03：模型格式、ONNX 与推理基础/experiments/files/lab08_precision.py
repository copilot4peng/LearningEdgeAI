import numpy as np

x = np.array([0., 1.0003, 1.26, -1.26, 20.], dtype=np.float32)
half = x.astype(np.float16).astype(np.float32)
print("原始与恢复的 FP16", x, half)
for scale in (0.1, 0.2):
    raw = np.rint(x / scale)
    q = np.clip(raw, -128, 127).astype(np.int8)  # 必须在类型转换前做饱和
    restored = q.astype(np.float32) * scale
    print("步长", scale, "整数", q, "恢复", restored)
    print("绝对误差", np.abs(x-restored), "越界个数", ((raw < -128) | (raw > 127)).sum())

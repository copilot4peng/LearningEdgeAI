import numpy as np

a, b, c = np.float32(1e8), np.float32(-1e8), np.float32(1)
print("两种结合顺序", (a+b)+c, a+(b+c))
ref = np.array([0., 0.001, 1000., 1.], np.float64)
test = np.array([8e-6, 0.00102, 1000.5, np.nan])
if ref.shape != test.shape:
    raise ValueError("禁止广播比较")
finite = np.isfinite(ref) & np.isfinite(test)
tol = 1e-5 + 1e-3*np.abs(ref)
error = np.abs(test-ref)
passed = finite & (error <= tol)
for i in range(len(ref)):
    print(i, "绝对差", error[i], "容许值", tol[i], "通过", passed[i])
print("失败下标", np.flatnonzero(~passed).tolist())

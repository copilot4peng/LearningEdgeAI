import numpy as np
from experiments.common import make_session

session = make_session()
for arg in session.get_inputs() + session.get_outputs():
    print("接口", arg.name, arg.type, arg.shape)
pixels = np.array([[[255, 64, 8], [10, 20, 30]]], dtype=np.uint8)
rgb = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32) / 255
print("图像布局", rgb.shape, rgb.ravel().tolist())
# 使用两个特征模拟每个像素的红、蓝强度
features = np.ascontiguousarray(rgb[0, [0, 2], 0, :].T)
for values in (features, np.ascontiguousarray(features[:, ::-1])):
    print("形状相同", values.shape, "输出", session.run(["y"], {"x": values})[0])

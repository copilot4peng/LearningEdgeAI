from pathlib import Path
import numpy as np
from PIL import Image


def prepare(rgb, pad=114, method=Image.Resampling.BILINEAR):
    h, w = rgb.shape[:2]
    scale = min(8/w, 8/h)
    nw, nh = round(w*scale), round(h*scale)
    left, top = (8-nw)//2, (8-nh)//2
    canvas = np.full((8, 8, 3), pad, dtype=np.uint8)
    resized = Image.fromarray(rgb).resize((nw, nh), method)
    canvas[top:top+nh, left:left+nw] = np.asarray(resized)
    x = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32)/255
    return x, (nw, nh, left, top)


rgb = np.zeros((3, 5, 3), np.uint8)
rgb[:, :2, 0] = 255
rgb[:, 2:, 2] = 80
ref, geo = prepare(rgb)
print("新宽高、左上边距", geo, "首像素", ref[0, :, 0, 0])
out = Path("runs/preprocess")
out.mkdir(parents=True, exist_ok=True)
np.save(out/"reference.npy", ref)
for key, candidate in (("交换通道", prepare(rgb[..., ::-1].copy())[0]),
                       ("黑色填充", prepare(rgb, pad=0)[0]),
                       ("最近邻", prepare(rgb, method=Image.Resampling.NEAREST)[0])):
    diff = np.abs(ref-candidate)
    print(key, "最大差、各通道均值", diff.max(), diff.mean(axis=(0, 2, 3)))

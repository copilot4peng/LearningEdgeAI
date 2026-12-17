"""受支持的模型结构与输入生成器。"""
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from experiments.torch_model import PairNet
from experiments.common import X


def digest(file: Path) -> str:
    value = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def tiny(classes: int) -> nn.Module:
    # 与 02 章 Demo A 的 tiny 结构逐层对应，含相同的层索引
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, classes))


def load_model(file: Path):
    ck = torch.load(file, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or not {"arch", "classes", "model"} <= ck.keys():
        raise ValueError("需要含 arch、classes、model 的课程检查点")
    arch, names = ck["arch"], ck["classes"]
    if not isinstance(names, list) or len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("请核对有序类别表")
    if arch == "pair" and len(names) == 2:
        net = PairNet()
        shape = (2,)
    elif arch == "tiny":
        net = tiny(len(names))
        shape = (3, 64, 64)
    else:
        raise ValueError(f"未登记的结构 {arch}，先实现并核对网络定义")
    net.load_state_dict(ck["model"], strict=True)
    return net.cpu().float().eval(), arch, names, shape


def sample(arch: str, n: int, rng, image_dir=None) -> np.ndarray:
    if arch == "pair":
        if image_dir:
            raise ValueError("pair 模式只接收两列数值")
        a = rng.standard_normal((n, 2), dtype=np.float32)
        a[:min(2, n)] = X[:min(2, n)]
        return a
    if image_dir is None:
        return rng.uniform(-1, 1, (n, 3, 64, 64)).astype(np.float32)
    from PIL import Image
    # 用原始 64×64 练习图可以避免跨图像库缩放带来的额外变量
    images = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if len(images) < n:
        raise ValueError(f"图片总数 {len(images)} 小于所需批次 {n}")
    batch = []
    for p in images[:n]:
        with Image.open(p) as im:
            rgb = im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
            x = np.asarray(rgb, dtype=np.float32)/255
            batch.append(((x-0.5)/0.5).transpose(2, 0, 1))
    return np.ascontiguousarray(np.stack(batch))

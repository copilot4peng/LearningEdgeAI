"""可选的离线练习图。真实数据可直接复用 loaders。"""
import argparse
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights


def create(root: Path, seed: int = 42) -> None:
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} 非空，请复用已有数据或换一个目录")
    rng = random.Random(seed)
    for split, n in (("train", 80), ("val", 20), ("test", 20)):
        for label in ("circle", "square"):
            folder = root / split / label
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                # 位置、大小、亮度都变化，不让颜色直接透露类别
                bg = rng.randrange(10, 70)
                img = Image.new("RGB", (64, 64), (bg, bg, bg))
                pen = ImageDraw.Draw(img)
                side = rng.randint(24, 44)
                x, y = [rng.randint(2, 61-side) for _ in range(2)]
                draw = pen.ellipse if label == "circle" else pen.rectangle
                draw((x, y, x+side, y+side), fill=tuple(rng.randint(165, 255) for _ in range(3)))
                img.save(folder / f"{i:03}.png")
        print(split, n*2, "张", root / split)


def transform(arch: str, train: bool = False):
    fixed = (ResNet18_Weights.IMAGENET1K_V1.transforms() if arch == "resnet18"
             else T.Compose([T.Resize((64, 64)), T.ToTensor(),
                             T.Normalize([0.5]*3, [0.5]*3)]))
    return T.Compose([T.RandomHorizontalFlip(), fixed]) if train else fixed


def loaders(root: Path, arch: str, batch: int, gpu: bool) -> tuple:
    datasets = [ImageFolder(root / s, transform(arch, s == "train")) for s in ("train", "val")]
    if datasets[0].class_to_idx != datasets[1].class_to_idx or len(datasets[0].classes) < 2:
        raise ValueError("train 和 val 需要至少两个类别，且类别目录相同")
    batches = [DataLoader(ds, batch_size=batch, shuffle=i == 0, num_workers=0,
                          pin_memory=gpu) for i, ds in enumerate(datasets)]
    return *batches, datasets[0].classes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/a/data"))
    create(parser.parse_args().root)

import csv
import random
from pathlib import Path
from PIL import Image, ImageDraw
from torchvision.datasets import ImageFolder

root = Path("runs/parts")
root.mkdir(parents=True, exist_ok=True)
rng = random.Random(42)
groups = list(range(10))
rng.shuffle(groups)
with (root / "manifest.csv").open("w", newline="", encoding="utf8") as f:
    writer = csv.writer(f)
    writer.writerow(["file", "label", "session", "split"])
    for i, group in enumerate(groups):
        split = "train" if i < 6 else "val" if i < 8 else "test"
        for label in ("circle", "square"):
            for j in range(3):
                path = root / split / label / f"{group}_{j}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                image = Image.new("RGB", (64, 64), (group * 10, 15, 10))
                draw = ImageDraw.Draw(image)
                paint = draw.ellipse if label == "circle" else draw.rectangle
                paint((8 + j, 9, 50, 49), fill="white")
                image.save(path)
                writer.writerow([path.relative_to(root), label, group, split])
for split in ("train", "val", "test"):
    ds = ImageFolder(root / split)
    print(split, len(ds), ds.class_to_idx)  # 核对三个映射

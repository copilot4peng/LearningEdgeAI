import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps


def mirror(image: Image.Image, box: tuple) -> tuple:
    left, top, right, bottom = box
    return ImageOps.mirror(image), (image.width-right, top, image.width-left, bottom)


rng = random.Random(42)
image = Image.new("RGB", (200, 100), "white")
box = (15, 20, 65, 80)
ImageDraw.Draw(image).ellipse((15, 20, 64, 79), fill="orange")
out = Path("runs/augment")
out.mkdir(parents=True, exist_ok=True)
for i in range(4):
    flip = rng.random() < 0.5  # 只抽一次，同时控制图与框
    sample, target = mirror(image, box) if flip else (image.copy(), box)
    ImageDraw.Draw(sample).rectangle(target, outline="blue", width=2)
    sample.save(out / f"{i}.png")
    print("是否翻转、框", flip, target)
assert mirror(*mirror(image, box))[1] == box

from pathlib import Path
from PIL import Image, ImageDraw


def convert(box: tuple, size: tuple) -> tuple:
    x1, y1, x2, y2 = box
    w, h = size
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError(f"无效角点 {box}")
    return (x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h


def restore(values: tuple, size: tuple) -> tuple:
    x, y, a, b = values
    w, h = size
    return ((x-a/2)*w, (y-b/2)*h, (x+a/2)*w, (y+b/2)*h)


out = Path("runs/labels")
out.mkdir(parents=True, exist_ok=True)
im = Image.new("RGB", (640, 480), "white")
box = (80, 120, 400, 360)
line = "0 " + " ".join(f"{t:.6f}" for t in convert(box, im.size))
(out / "example.txt").write_text(line + "\n")
back = restore(tuple(map(float, line.split()[1:])), im.size)
assert max(abs(a-b) for a, b in zip(box, back)) < 0.01
ImageDraw.Draw(im).rectangle(back, outline="red", width=3)  # 可视化反算结果
im.save(out / "preview.png")
print("写入和还原", line, back)

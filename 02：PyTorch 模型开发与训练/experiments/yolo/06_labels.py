from pathlib import Path
import yaml
from PIL import Image, ImageDraw

root = Path("runs/tiny_detect").resolve()
for split, shift in (("train", 0), ("val", 60)):
    for kind in ("images", "labels"):
        (root / kind / split).mkdir(parents=True, exist_ok=True)
    for i in range(2):
        im = Image.new("RGB", (200, 100), (20 + shift, 40, 50))
        line = ""  # p1 是人工确认的背景
        if i == 0:
            ImageDraw.Draw(im).rectangle((20+shift, 20, 79+shift, 59), fill="orange")
            line = f"0 {(50+shift)/200:.6f} 0.4 0.3 0.4\n"
        im.save(root / "images" / split / f"p{i}.png")
        (root / "labels" / split / f"p{i}.txt").write_text(line)
spec = {"path": str(root), "train": "images/train", "val": "images/val",
        "names": {0: "orange_block"}}
(root / "data.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
print("数据配置", root / "data.yaml")
print("验证框", (root / "labels/val/p0.txt").read_text())

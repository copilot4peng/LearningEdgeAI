from collections import Counter
from hashlib import sha256
from pathlib import Path
import math
import sys
import yaml
from PIL import Image

cfg = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/tiny_detect/data.yaml")
spec = yaml.safe_load(cfg.read_text())
root = Path(spec["path"])
seen = {}
for split in ("train", "val"):
    counts = Counter()
    image_dir = root / spec[split]
    files = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise ValueError(f"未找到图像 {image_dir}")
    for image in files:
        try:
            with Image.open(image) as im:
                im.load()
        except OSError as exc:
            print("坏图", image, exc)
            continue
        digest = sha256(image.read_bytes()).hexdigest()
        if digest in seen:
            print("重复", image, seen[digest])
        seen[digest] = image
        txt = root / "labels" / split / image.with_suffix(".txt").name
        if not txt.exists():
            counts["缺文件"] += 1
            print("缺文件", txt)
            continue
        lines = txt.read_text().strip().splitlines()
        counts["空背景"] += int(not lines)
        unique = set()
        for i, row in enumerate(lines, 1):
            try:
                label, *values = row.split()
                c = int(label)
                x, y, w, h = map(float, values)
                valid = (c in spec["names"] and all(map(math.isfinite, (x, y, w, h)))
                         and 0 <= x-w/2 < x+w/2 <= 1 and 0 <= y-h/2 < y+h/2 <= 1)
                key = (c, x, y, w, h)
                if not valid or key in unique:
                    raise ValueError("越界、类别错误或重复行")
                unique.add(key)
                counts[spec["names"][c]] += 1
            except ValueError as exc:
                print("异常", txt, i, exc)
                counts["异常行"] += 1
    print(split, "图片", len(files), "统计", dict(counts))

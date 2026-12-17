"""下载固定版本的 COCO8 和预训练权重，生成本机数据配置。"""
import hashlib
import shutil
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import yaml
from ultralytics.utils import ROOT
from PIL import Image

BASE = Path("runs/b").resolve()
ASSETS = "https://github.com/ultralytics/assets/releases/download/"


def fetch(name: str, release: str, expected: str) -> Path:
    file = Path("runs") / name
    file.parent.mkdir(parents=True, exist_ok=True)
    if not file.exists():
        tmp = file.with_suffix(".part")
        print("下载", name)
        with urllib.request.urlopen(ASSETS + release + "/" + name, timeout=180) as src:
            with tmp.open("wb") as dest:
                shutil.copyfileobj(src, dest)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} 下载内容与课程使用的版本不同，请核对来源")
        tmp.replace(file)
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{file} 校验未通过，请检查文件与下载版本")
    return file.resolve()


def prepare() -> None:
    archive = fetch("coco8.zip", "v0.0.0",
                    "54c67fe9ef88313e021ec0e92b73c200167bb0a86633e8df8658d832cca828c9")
    fetch("yolov8n.pt", "v8.3.0",
          "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36")
    root = BASE / "coco8"
    # 只展开训练所需的图像和标签，避免覆盖本地修改
    with ZipFile(archive) as z:
        for item in z.namelist():
            parts = Path(item).parts
            if len(parts) != 4 or parts[0] != "coco8" or parts[1] not in ("images", "labels"):
                continue
            if parts[2] not in ("train", "val") or not item.endswith((".jpg", ".txt")):
                continue
            dest = BASE / item
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(z.read(item))
    names = yaml.safe_load((ROOT / "cfg/datasets/coco8.yaml").read_text())["names"]
    for split in ("train", "val"):
        images = sorted((root / "images" / split).glob("*.jpg"))
        if len(images) != 4:
            raise ValueError(f"{split} 应有四幅图，请检查解压路径")
        count = 0
        for img in images:
            with Image.open(img) as im:
                im.verify()
            txt = root / "labels" / split / (img.stem + ".txt")
            for row in txt.read_text().strip().splitlines():
                cls, *coords = row.split()
                x, y, w, h = map(float, coords)
                if not (0 <= int(cls) < len(names) and 0 < w <= 1 and 0 < h <= 1
                        and -1e-5 <= x-w/2 < x+w/2 <= 1.00001
                        and -1e-5 <= y-h/2 < y+h/2 <= 1.00001):
                    raise ValueError(f"标注异常 {txt} {row}")
                count += 1
        print(split, len(images), "图，框数", count)
    config = dict(path=str(root), train="images/train", val="images/val", names=names)
    path = BASE / "data.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    print("配置", path, "类别数", len(names))


if __name__ == "__main__":
    prepare()

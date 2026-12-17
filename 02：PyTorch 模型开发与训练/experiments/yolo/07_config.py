import math
from pathlib import Path
import torch
import yaml

config = dict(epochs=20, imgsz=320, batch=4, workers=0, optimizer="AdamW",
              lr0=0.001, lrf=0.1, warmup_epochs=2.0, mosaic=0.5,
              close_mosaic=3, seed=42, amp=torch.cuda.is_available(),
              device=0 if torch.cuda.is_available() else "cpu")
out = Path("runs/config")
out.mkdir(parents=True, exist_ok=True)
for size in (320, 640):
    trial = dict(config, imgsz=size, name=f"size_{size}")
    assert size % 32 == 0 and trial["close_mosaic"] < trial["epochs"]
    (out / f"{size}.yaml").write_text(yaml.safe_dump(trial))
    # 只计算迭代次数上界示例，不冒充优化器的更新次数
    print(size, "每轮预计批数", math.ceil(101/trial["batch"]),
          "输入元素", trial["batch"]*3*size*size)

"""构造明确标记的教学样例，用来检查报告排版。"""
from pathlib import Path
import json

out = Path("runs/c")
out.mkdir(parents=True, exist_ok=True)
data = dict(schema=1, simulated=True, model="example.pt", version="教学数据",
            data="人工构造的四张图", split="val", images=4, objects=2, classes_with_gt=1,
            device="模拟设备", size=640, batch=1, parameters=3000000,
            precision=2/3, recall=1.0, map50=(51+50*2/3)/101, map5095=0.604,
            inference_ms=12.5, peak_mib=None,
            labels=["part", "background"], matrix=[[2, 1], [0, 0]],
            pr_recall=[0, 0.5, 0.5, 1, 1], pr_precision=[1, 1, .5, 2/3, .5],
            policy="教学示意，矩阵为阈值 0.60 的例子，延迟与参数是假设值")
(out / "sample.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
print("已写入模拟数据", out / "sample.json")

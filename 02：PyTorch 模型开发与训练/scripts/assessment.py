"""读取学员产物，检查结构与数值一致性。不会启动训练或加载权重。"""
import argparse
import csv
import json
import math
from pathlib import Path


def classification(root: Path) -> None:
    with (root / "history.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    if not rows or [int(r["epoch"]) for r in rows] != list(range(1, len(rows)+1)):
        raise ValueError("轮次不连续，检查恢复边界")
    for r in rows:
        for split in ("train", "val"):
            loss = float(r[split+"_loss"])
            acc = float(r[split+"_accuracy"])
            if not math.isfinite(loss) or loss < 0 or not 0 <= acc <= 1:
                raise ValueError(f"第 {r['epoch']} 轮指标异常")
    best = min(rows, key=lambda r: float(r["val_loss"]))
    print("分类最佳轮", best["epoch"], "验证准确率", best["val_accuracy"])
    for name in ("best.pt", "last.pt", "curves.png"):
        if not (root / name).stat().st_size:
            raise ValueError(f"空产物 {name}")


def detection(root: Path, report: Path) -> None:
    metrics = json.loads((root / "evaluation.json").read_text())
    if metrics["simulated"]:
        raise ValueError("模拟结果只能用于报告练习")
    doc = (report / "report.md").read_text()
    if metrics["weights_sha256"] not in doc:
        raise ValueError("报告引用的权重与验证记录不符")
    for field in ("precision", "recall", "map50", "map5095"):
        value = metrics[field]
        if not 0 <= value <= 1 or f"{value:.4f}" not in doc:
            raise ValueError(f"请复查 {field} 的数值、单位和报告版本")
    for path in (root/"weights/best.onnx", report/"matrix.png", report/"pr.png"):
        if not path.stat().st_size:
            raise ValueError(f"空文件 {path}")
    print("检测验证图、目标数", metrics["images"], metrics["objects"])
    print("mAP 差值（百分点）", round((metrics["map50"]-metrics["map5095"])*100, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--a", type=Path, default=Path("runs/a/tiny"))
    p.add_argument("--b", type=Path, default=Path("runs/b/trial"))
    p.add_argument("--c", type=Path, default=Path("runs/c/coco8"))
    p.add_argument("--only", choices=["a", "bc"])
    args = p.parse_args()
    try:
        if args.only != "bc":
            classification(args.a)
        if args.only != "a":
            detection(args.b, args.c)
    except (KeyError, OSError, ValueError) as exc:
        p.error(str(exc))
    print("基础文件检查通过。指标解释与实验设计仍需按考核表自评。")

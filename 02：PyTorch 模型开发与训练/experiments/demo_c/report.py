"""读取 Demo B 验证结果并生成静态 Markdown、矩阵和 PR 图。"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(file: Path) -> dict:
    data = json.loads(file.read_text(encoding="utf8"))
    required = {"schema", "simulated", "model", "version", "data", "split", "device",
                "images", "classes_with_gt", "objects", "parameters", "size", "batch",
                "precision", "recall", "map50", "map5095", "inference_ms", "peak_mib",
                "labels", "matrix", "pr_recall", "pr_precision", "policy"}
    if missing := required - data.keys():
        raise ValueError(f"缺少字段 {sorted(missing)}")
    if data["schema"] != 1 or type(data["simulated"]) is not bool:
        raise ValueError("数据版本或模拟标记不正确")
    for key in ("precision", "recall", "map50", "map5095"):
        if not 0 <= data[key] <= 1:
            raise ValueError(f"{key} 应使用 0 到 1 的比值")
    for key in ("size", "parameters", "batch", "objects", "classes_with_gt", "inference_ms"):
        if not math.isfinite(data[key]) or data[key] <= 0:
            raise ValueError(f"{key} 应为有限正数")
    peak = data["peak_mib"]
    if peak is not None and (not math.isfinite(peak) or peak < 0):
        raise ValueError("峰值应为非负数或 null")
    labels = data["labels"]
    cm = np.asarray(data["matrix"], dtype=float)
    if not labels or labels[-1] != "background" or cm.shape != (len(labels), len(labels)):
        raise ValueError("矩阵必须与类别加背景对齐")
    if not np.isfinite(cm).all() or (cm < 0).any() or not np.equal(cm, cm.round()).all():
        raise ValueError("矩阵应为非负整数计数")
    r, p = (np.asarray(data[k], dtype=float) for k in ("pr_recall", "pr_precision"))
    if r.ndim != 1 or r.size < 2 or p.shape != r.shape or (np.diff(r) < 0).any():
        raise ValueError("PR 必须等长，召回率按非降序排列")
    if not all(np.all((v >= 0) & (v <= 1)) for v in (r, p)):
        raise ValueError("PR 数值超出范围")
    return data


def plots(d: dict, out: Path) -> None:
    cm = np.asarray(d["matrix"], dtype=int)
    # 只省略全零行列对应的类别，原始计数仍保留在 JSON
    active = (cm.sum(0) + cm.sum(1)) > 0
    active[-1] = True
    labels = np.asarray(d["labels"])[active]
    cm = cm[np.ix_(active, active)]
    n = len(labels)
    side = max(6, 0.42*n)
    fig, ax = plt.subplots(figsize=(side, side))
    img = ax.imshow(cm, cmap="Blues")
    fig.colorbar(img, ax=ax, shrink=.7)
    ax.set(xticks=range(n), yticks=range(n), xlabel="Ground truth", ylabel="Prediction",
           title="Confusion matrix (counts)")
    ax.set_xticklabels(labels, rotation=80, ha="right")
    ax.set_yticklabels(labels)
    for i, j in zip(*np.nonzero(cm)):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=8)
    fig.savefig(out / "matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(d["pr_recall"], d["pr_precision"], color="#057b6b", lw=2)
    ax.set(xlabel="Recall", ylabel="Precision", title="PR at IoU 0.50",
           xlim=(0, 1.01), ylim=(0, 1.02))
    ax.grid(alpha=0.2)
    fig.savefig(out / "pr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def conclusion(d: dict, budget: float) -> str:
    lines = []
    if d["simulated"]:
        lines.append("输入为模拟样例，以下只演示判读逻辑。")
    gap = d["map50"] - d["map5095"]
    lines.append(f"两种 mAP 相差 {gap*100:.1f} 个百分点。优先对照严格 IoU 下的边界误差和小框样本。")
    if d["precision"] < d["recall"]:
        lines.append("当前精确率低于召回率，可先抽查背景误报、重复框和疑似漏标。")
    elif d["precision"] > d["recall"]:
        lines.append("当前召回率相对低，建议回看低分候选和漏检真值，按尺寸分桶。")
    else:
        lines.append("两项均值相等，仍需查看各类别的分布。")
    remain = budget - d["inference_ms"]
    if remain < 0:
        lines.append(f"平均前向已超出 {budget:g} ms 预算 {-remain:.2f} ms。")
    else:
        lines.append(f"按 {budget:g} ms 预算扣除平均前向后余 {remain:.2f} ms，仍需实测整条管线的 P95。")
    lines.append("请用独立测试集与目标设备复核。验证集指标和平均前向不能证明现场达标。")
    return "\n".join("- "+line for line in lines)


def render(d: dict, out: Path, budget: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    plots(d, out)
    title = "模拟样例，不能作为实测结果" if d["simulated"] else "检测模型验证报告"
    peak = "未采集或无 CUDA" if d["peak_mib"] is None else f'{d["peak_mib"]:.2f} MiB'
    content = f"""# {title}

模型 `{d['model']}`，实现版本 {d['version']}，参数量 {d['parameters']:,}。

权重 SHA-256 为 `{d.get('weights_sha256', '模拟输入无权重')}`。

数据 `{d['data']}`，划分 {d['split']}，图片 {d['images'] or '未采集'} 张，真值 {d['objects']} 个，有真值类别 {d['classes_with_gt']} 种。

设备 {d['device']}，输入边长 {d['size']}，批次 {d['batch']}。{d['policy']}

|指标|数值|
|---|---:|
|Precision|{d['precision']:.4f}|
|Recall|{d['recall']:.4f}|
|mAP@0.50|{d['map50']:.4f}|
|mAP@0.50:0.95|{d['map5095']:.4f}|
|平均前向|{d['inference_ms']:.3f} ms/图|
|验证阶段 CUDA 峰值分配|{peak}|

## 混淆矩阵

行表示预测，列表示真值。仅省略无计数的空类别，背景行列保留。

![检测矩阵](matrix.png)

## PR 曲线

横轴为召回率，纵轴为精确率。实测输入取验证器返回的 IoU 0.50 各有效曲线均值，未由此图反推 mAP。

![PR](pr.png)

## 结论与下一步

{conclusion(d, budget)}
"""
    (out / "report.md").write_text(content, encoding="utf8")
    print("生成报告", out / "report.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, default=Path("runs/c/report"))
    parser.add_argument("--budget-ms", type=float, default=33.3)
    args = parser.parse_args()
    if not math.isfinite(args.budget_ms) or args.budget_ms <= 0:
        parser.error("预算必须为有限正数")
    try:
        render(read(args.input), args.out, args.budget_ms)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))

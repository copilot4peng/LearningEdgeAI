# Demo C 模型评估报告生成器

[上一节 · Demo B 训练自己的 YOLO 模型](<../02.05 实验项目/Demo B 训练自己的 YOLO 模型.md>)　|　[本章导航](../README.md)　|　[下一节 · 阶段考核](../阶段考核.md)

**前置知识**　会阅读 JSON、[混淆矩阵](<../02.04 模型评估/02.04.02 混淆矩阵.md>)、[PR 曲线](<../02.04 模型评估/02.04.03 PR 曲线.md>) 与 [延迟测量](<../02.04 模型评估/02.04.05 模型精度与速度权衡.md>)。本工具本身只需要 Python、NumPy 与 Matplotlib。

## 学习目标　让每个结论都能追溯到一份数据

你将亲手生成一份随图可移动的 Markdown 报告。它回答模型是什么、哪批数据上测的、哪些类有真值、采用哪种阈值、平均推理多长、显存统计覆盖哪一段，以及还缺哪类证据。先用模拟数据核对报告，再将输入切到 [Demo B](<Demo B 训练自己的 YOLO 模型.md>) 的真实验证结果。两份报告存到不同目录。

```text
experiments/demo_c/
  sample.py          生成模拟 JSON
  report.py          校验字段、绘图、判读、写 Markdown
runs/c/
  sample.json
  practice/{report.md,matrix.png,pr.png}
  coco8/{report.md,matrix.png,pr.png}
runs/b/trial/evaluation.json    来自 Demo B 的 val 步骤
```

## 1　先做一个有标准答案的小实验

```bash
python3 experiments/demo_c/sample.py
python3 experiments/demo_c/report.py runs/c/sample.json --out runs/c/practice --budget-ms 33.3
```

人工数据包含一个前景类别和背景。矩阵行为预测、列为真值，第一行 [2,1] 表示两个正确检出、一次背景误报，第二行 [0,0] 表示未漏检。精确率 2/3，召回率 2/2。打开报告确认方向正确，再看 PR 曲线中召回 0.5 附近的垂直下降。这一段对应同一个真值被重复预测。样例中的其他性能数字是为了测试排版和预算分支设置的假设值，不来自设备测量。

**先预测再修改**　假设平均前向 12.5 ms。用 33.3 ms 预算时还剩 20.8 ms；把 --budget-ms 改成 10 后，报告应写明平均前向已经超额。余量是算术差，不代表采集、预处理、后处理和排队就一定能塞进去。

## 2　把模型验证与报告渲染解耦

验证器依赖模型框架，报告只读可交换的数据。这样一来，在 3090、Jetson 或 RK3588 完成一次测量后，可以将结构化结果带到无 GPU 的电脑排版。而且改变报告样式时不必重新训练。接入新后端时，先写一个转换器把原始结果映射到相同字段，不要从一张截图估读数值。

| 字段                                          | 单位或定义                             | 为何需要                      |
| --------------------------------------------- | -------------------------------------- | ----------------------------- |
| model、version、weights_sha256                | 模型名、库版本、权重摘要               | 防止同名 best.pt 混淆         |
| data、split、images、objects、classes_with_gt | 来源、划分和样本数                     | 限定结论适用范围              |
| device、size、batch、parameters               | 硬件、像素边长、批次、参数元素         | 确保比较条件相近              |
| precision、recall、map50、map5095             | 0 到 1 的比例                          | 避免把百分比重复乘 100        |
| matrix、labels                                | 未归一化计数，最后一类 background      | 可复算行列总数                |
| pr_recall、pr_precision                       | 相同长度的曲线采样点                   | 单个 P/R 不能反推曲线         |
| inference_ms、peak_mib                        | 平均每图前向毫秒、验证段 CUDA 峰值 MiB | 注明边界，CPU 未采集时用 null |
| policy、simulated、schema                     | 评估条件、模拟标记、版本号             | 区分不同口径，避免误用样例    |

## 3　生成实际验证报告

```bash
python3 experiments/demo_b/detect.py val --size 320
python3 experiments/demo_c/report.py runs/b/trial/evaluation.json --out runs/c/coco8 --budget-ms 33.3
```

上述第一行依赖已经完成的 Demo B 训练。如果已经有 evaluation.json，可只运行第二行。自己的模型用 runs/b/parts_v1/evaluation.json 等实际路径。报告与两张 PNG 位于同一目录，发送或复制时三者一起移动。

### 为什么矩阵、平均 P/R、曲线和 mAP 可能看起来对不上

本章固定的 Ultralytics 版本以平滑后的平均 F1 选工作点，再取相应的类别指标。混淆矩阵属于独立诊断，验证器传入默认低候选阈值 0.001 时，普通检测矩阵会使用 0.25 的置信阈值和默认 0.45 的匹配 IoU。它和 NMS 的 0.7 也不相同。报告直接读取验证器提供的 AP 与均值，绝不从一个阈值的计数矩阵反推 AP。

PR 图使用库返回的 IoU 0.5 插值曲线并按返回曲线求平均。个别有真值却没有预测的类别可能没有独立的可绘制曲线。mAP 仍以验证器的类统计为准，图形平均值不能替代完整积分。若目标是正式发布按类报告，继续保存逐类支持数、AP 数组、完整匹配明细与过滤设置。

## 4　学习这四个函数的职责

read 把输入错误挡在数据入口，拒绝 95 这种应该写成 0.95 的数值。plots 只负责把计数和曲线变成图形，保留背景并略去完全空的类别。conclusion 只做有依据的差值与优先检查建议。render 把模型身份、表格、相对图片路径与结论组合起来。把四部分分开，便于将来新增一个模型比较器或网页输出。

## 完整项目源码

以下文件已在仓库中。复制到其他 Linux 目录时，保留同一项目下文件的相对位置。命令从 [02 根目录](../README.md) 运行。

文件 [`experiments/demo_c/sample.py`](../experiments/demo_c/sample.py)

```python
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
```

文件 [`experiments/demo_c/report.py`](../experiments/demo_c/report.py)

```python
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
```

## 验收与异常处理

1. 先用模拟数据，核对报告醒目标记、P≈0.6667、R=1、背景方向和相对链接。峰值应写成未采集，不可解释为占用 0 MiB。
2. 另存一份 sample.json，故意删掉曲线的一项。read 应拒绝长度不匹配，防止静默画错。把输入改回有效配置再运行。
3. 切到实际输入，核对权重摘要、验证图片数、原始 validation 目录中的矩阵和曲线。无显示环境使用 Agg；若自有中文类别显示方块，在本机安装可用中文字体并配置 Matplotlib 字体。
4. 只给训练 results.csv 通常不能恢复完整混淆矩阵与 PR。回到 Demo B 重做验证，保留评估快照。测量硬件内存时注明统计接口和范围，不要用模型文件大小填补缺失。

## 与 Edge AI 的联系及自测

要比较工作站 FP32 和板端 INT8，需在同一数据上用相同类别、预处理、坐标映射、分数过滤和匹配规则。另加 runtime、功耗模式、预热次数、端到端 P50/P95、持续时长、温度和丢帧率。若设备不提供 CUDA 内存计数，新增独立的系统内存或 NPU 内存字段，避免混淆。

1. 两份报告 mAP 相同，其中一份漏检稀有类更多，怎样从明细定位？
2. 如何让一次验证同时生成 25 ms 和 33.3 ms 两种预算报告？
3. 为什么不能用平均前向速度直接给出上线结论？
4. 如果导入的矩阵真实类别在行，转换时要做什么？

<details><summary>核对思路</summary>

先按类列出真值数、召回和漏检图。保持 JSON 不变，换 --budget-ms 和 --out 运行两次。平均前向未包含完整链路和尾延迟，选型要看真实场景的独立测试。轴约定相反时转置矩阵，同时检查类别索引和背景位置。

</details>

[指标源码](https://github.com/ultralytics/ultralytics/blob/v8.3.242/ultralytics/utils/metrics.py) · [检测验证器](https://github.com/ultralytics/ultralytics/blob/v8.3.242/ultralytics/models/yolo/detect/val.py)

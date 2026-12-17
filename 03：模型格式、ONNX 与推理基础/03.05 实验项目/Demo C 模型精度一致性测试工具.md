# Demo C 模型精度一致性测试工具

[上一节 · Demo B 多后端推理对比](<../03.05 实验项目/Demo B 多后端推理对比.md>)　|　[学习导航](../README.md)　|　[下一节 · 阶段考核](<../阶段考核.md>)

**前置知识**　建议先学 [数值误差](<../03.04 模型转换与精度验证/03.04.04 数值误差.md>)、[最大绝对误差](<../03.04 模型转换与精度验证/03.04.05 最大绝对误差.md>)、[平均绝对误差](<../03.04 模型转换与精度验证/03.04.06 平均绝对误差.md>)。可以直接从模拟数组开始，也可以读取 [Demo B](<Demo B 多后端推理对比.md>) 的实际输出。

## 项目目标

编写一套能自动拒绝形状错误、定位最差位置、发现决策变化并给出可读报告的工具。你将看到两个容易被混淆的问题。第一，所有数值都在容差内，最终类别会不会改变？第二，所有类别都一样，模型的原始计算是否已经对齐？这两题都可以用一张只有四个数字的表格回答。

## 一、先用纸笔做验收

本工具接受二维浮点分数 [N,K]，每行一个样本，每列一个输出通道。对于 Tiny，列代表类别 logits。PairNet 仅有两个演示分数。以第一份数组为参考，第二份为候选，记每个位置的绝对差为 e。数值通过要求每一项满足 e≤atol+rtol×|参考|。决策通过要求每行最大项的编号相同。共同通过需要两者同时满足。

|样本|参考|候选|预期现象|
|---|---|---|---|
|接近分界|[1,1.000002]|[1.000004,1.000002]|最大差约 0.000004，获胜列从 1 翻到 0|
|远离分界|[3,−2]|[3.5,−2]|最大差 0.5，获胜列仍为 0|

采用默认 atol=10⁻⁵、rtol=10⁻⁴。第一行是数值通过但决策改变，第二行是数值失败而决策保持。不要为得到一份绿色报告就调大容差，容差应在查看候选结果之前按任务单位、原模型噪声和允许风险确定。

### 决策间隔能告诉我们什么

假设参考输出最高两列分数为 a 和 b，a>b，间隔 m=a−b。若每个分数的绝对变化至多 ε，最坏情况是第一名降 ε、第二名涨 ε。只要 m>2ε，第一名一定仍然领先。若 m≤2ε，翻转有可能发生，但不一定发生。这个简单推导解释了为什么误差统计要配合最小分类间隔一起看。

## 二、不需要训练即可完成的三次回放

```text
experiments/demo_c/
  cases.py       创建两种失败和一个参考数组
  metrics.py     计算逐元素容差、误差统计和分类翻转
  report.py      读取数组或 Demo B 结果，输出图表和报告
runs/example_c/
  ref.npy   flip.npy   large.npy
runs/c_same/ 或 runs/c_flip/ 或 runs/c_large/
  report.md      适合人工阅读
  metrics.json   适合自动比较与回归
  error.png      各候选 MaxAbs 与 MAE
```

在第 03 章目录依次执行。前两条应正常完成，后两组故意触发不通过，**写完报告后返回状态码 1 是预期现象**。分别执行，避免脚本中的 set -e 使最后一个例子没有机会运行。

```bash
python3 -m experiments.demo_c.cases
python3 -m experiments.demo_c.report --ref runs/example_c/ref.npy --candidate runs/example_c/ref.npy --out runs/c_same
```

```bash
python3 -m experiments.demo_c.report --ref runs/example_c/ref.npy --candidate runs/example_c/flip.npy --out runs/c_flip
echo $?
```

```bash
python3 -m experiments.demo_c.report --ref runs/example_c/ref.npy --candidate runs/example_c/large.npy --out runs/c_large
echo $?
```

第二组共两行，只有第一行翻转，最大项一致率 50%，超限元素数为零。第三组 4 个元素里只有一个超限，MaxAbs=0.5、MAE=0.125、RMSE=0.25，一致率仍为 100%。把两份报告并排，解释为什么两种失败不能用同一种修复办法。

## 三、读取真实后端结果

```bash
# 默认从 Demo B 的 runs/demo_b 读取
python3 -m experiments.demo_c.report
# 如果之前另做了自动后端试验
python3 -m experiments.demo_c.report --root runs/b_auto --out runs/c_auto
# 如完成了上一章的 Tiny 项目和对应的多批次实验
python3 -m experiments.demo_c.report --root runs/b_tiny4 --out runs/c_tiny4
```

程序先核对 timing.json 记录的数组文件摘要，然后取出同一批输入生成的 reference 和各个候选。JSON 的 skipped 项会单列。候选本身可全部通过，但如果 TensorRT 或 CUDA 没有执行，这个“通过”的范围只覆盖已读入的配置。验收指定板端之前必须另外检查必需的设备是否真的在结果列表中。

|输出字段|怎样读|
|---|---|
|worst、reference、candidate|直接定位最坏的一行一列及其两边数值|
|maximum、mean、rmse、p95|区分单个异常、普遍误差和尾部风险|
|bad_count、bad_rows|区分多少个元素超限、多少个样本受影响|
|min_margin|所有参考样本中最高两项最接近的距离|
|top1_agreement、flipped|类别一致率与需要复查的具体样本|
|numeric_ok、decision_ok|两条判据独立保留，便于回归定位|

## 四、接入自己的数据前先处理这些边界

- 两份数组必须按相同样本顺序与相同类别顺序排列。只检查 shape 无法识别类别表错位。自有数据请附样本 ID 与权重摘要。
- 对摄像头模型，先确认两边使用同一个输入张量。若想验证完整端到端系统，再将各自的预处理放回去并额外保存输入差异。
- 若有整数量化输出，先按相应输出通道的比例与零点反量化。脚本主动拒绝整数分数，避免把编号、量化码字或掩码混进连续误差。
- 此工具针对二维单标签分数。检测器原始框和类别分数有不同单位，分别设容差。NMS 后先做同图同类匹配，另报未匹配框和 IoU。分割可比较逐像素类别与各类 IoU。不要把多维张量任意展平后计算 Top-1。

### 返回状态怎样用于自动化

正常通过为 0。已完成对照但违反约定为 1。命令参数或文件数据不合法时，argparse 报错并返回 2。若解释器本身启动失败、依赖导入失败或出现其他未捕获异常，仍应阅读日志并检查报告有没有真正生成。不要把同一个目录里旧报告当作新一轮成功结果。

## 完整项目源码

文件已放在仓库中，按 [本章导航](../README.md) 安装依赖，从第 03 章根目录运行。搬到其他目录时一同保留 experiments 下的公共模块。

文件 [`experiments/demo_c/metrics.py`](../experiments/demo_c/metrics.py)

```python
"""数值统计与业务决策分开。仅比较同形的二维连续分数。"""
import numpy as np


def compare(ref, got, atol: float, rtol: float) -> dict:
    if not all(np.isfinite(t) and t >= 0 for t in (atol, rtol)):
        raise ValueError("容差必须有限且非负")
    if ref.shape != got.shape or ref.ndim != 2 or not ref.size or ref.shape[1] < 2:
        raise ValueError(f"需要两份同形的非空 [N,K] 分数，得到 {ref.shape} 和 {got.shape}")
    if ref.dtype.kind != "f" or got.dtype.kind != "f":
        raise TypeError("请先按部署协议反量化为实数，再比较连续分数")
    if not np.isfinite(ref).all() or not np.isfinite(got).all():
        raise ValueError("输出含 NaN 或 Inf，拒绝给出数值通过结论")
    a, b = ref.astype(np.float64), got.astype(np.float64)
    diff = np.abs(b-a)
    bad = diff > atol + rtol*np.abs(a)
    pos = tuple(int(v) for v in np.unravel_index(diff.argmax(), diff.shape))
    order = np.sort(a, axis=1)
    margin = order[:, -1]-order[:, -2]
    flipped = np.flatnonzero(a.argmax(1) != b.argmax(1)).tolist()
    return dict(shape=list(ref.shape), ref_dtype=str(ref.dtype), got_dtype=str(got.dtype),
                maximum=float(diff.max()), mean=float(diff.mean()),
                rmse=float(np.sqrt(np.mean(diff**2))), p95=float(np.percentile(diff, 95)),
                worst=list(pos), reference=float(a[pos]), candidate=float(b[pos]),
                bad_count=int(bad.sum()), count=int(bad.size),
                bad_rows=np.flatnonzero(bad.any(axis=1)).tolist(),
                top1_agreement=1-len(flipped)/len(a), flipped=flipped,
                min_margin=float(margin.min()), numeric_ok=not bool(bad.any()),
                decision_ok=not flipped)
```

文件 [`experiments/demo_c/cases.py`](../experiments/demo_c/cases.py)

```python
"""三组可手算的二类输出。它们不来自真实设备。"""
from pathlib import Path
import numpy as np

out = Path("runs/example_c")
out.mkdir(parents=True, exist_ok=True)
ref = np.array([[1., 1.000002], [3., -2.]], dtype=np.float32)
flip = ref.copy()
flip[0, 0] += 0.000004  # 在容差以内，却跨过相邻分数
large = ref.copy()
large[1, 0] += 0.5     # 分数变化显著，类别仍然相同
for name, data in (("ref", ref), ("flip", flip), ("large", large)):
    np.save(out / f"{name}.npy", data)
    print(name, "最大项索引", data.argmax(1).tolist())
```

文件 [`experiments/demo_c/report.py`](../experiments/demo_c/report.py)

```python
"""Demo C：读取 Demo B 结果，输出报告。也能比较两份独立 .npy。"""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.demo_c.metrics import compare
from experiments.demo_a.models import digest


def load(args):
    if args.ref is not None:
        a = np.load(args.ref, allow_pickle=False)
        b = np.load(args.candidate, allow_pickle=False)
        return a, {"external": b}, {"source": "external", "records": [], "skipped": {},
                "ref_sha256": digest(args.ref), "candidate_sha256": digest(args.candidate)}
    meta = json.loads((args.root/"timing.json").read_text())
    file = args.root/"outputs.npz"
    if meta["schema"] != 1 or digest(file) != meta["archive_sha256"]:
        raise ValueError("结果版本或摘要不一致")
    with np.load(file, allow_pickle=False) as data:
        targets = {row["name"]: data[row["name"]] for row in meta["records"]}
        if not targets:
            raise ValueError("未读到任何后端结果")
        return data["reference"], targets, meta


def plot(stats, out):
    fig, ax = plt.subplots(figsize=(8, 4))
    labels = list(stats)
    ix = np.arange(len(labels))
    ax.bar(ix-.18, [s["maximum"] for s in stats.values()], .36, label="MaxAbs")
    ax.bar(ix+.18, [s["mean"] for s in stats.values()], .36, label="MAE")
    ax.set(xticks=ix, xticklabels=labels, ylabel="Absolute error", title="Raw output differences")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out/"error.png", dpi=160)
    plt.close(fig)


def write(stats, meta, args) -> bool:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    plot(stats, out)
    ok = all(s["numeric_ok"] and s["decision_ok"] for s in stats.values())
    lines = ["# 推理一致性报告", "",
             f"当前样本联合判定 **{'通过' if ok else '需复查'}**。只评价已取得的输出。",
             f"绝对容差 {args.atol:g}，相对容差 {args.rtol:g}。每项须满足 |候选−参考| ≤ atol + rtol × |参考|。",
             "同时要求逐行最大分数索引不变。该指标衡量决策一致性，不表示真实分类准确率。", ""]
    if "model_sha256" in meta:
        lines += [f"模型摘要 `{meta['model_sha256']}`，输入样本摘要 `{meta['case_sha256']}`。",
                  f"架构 {meta['arch']}，样本 {meta['samples']}，批次 {meta['batch']}。",
                  f"PyTorch {meta['torch']}，ORT {meta['ort']}，GPU 记录 {meta['gpu']}。", ""]
    else:
        lines += [f"外部数组参考摘要 `{meta['ref_sha256']}`，候选摘要 `{meta['candidate_sha256']}`。", ""]
    lines += ["|后端|MaxAbs|MAE|RMSE|P95 误差|超限元素|最大项索引一致率|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, s in stats.items():
        lines.append(f"|{name}|{s['maximum']:.6g}|{s['mean']:.6g}|{s['rmse']:.6g}|"
                     f"{s['p95']:.6g}|{s['bad_count']}/{s['count']}|{s['top1_agreement']:.2%}|")
    lines += ["", "![输出差异](error.png)", "", "## 最差位置与决策变化", ""]
    for name, s in stats.items():
        lines += [f"- {name} 在 {s['worst']} 处参考为 {s['reference']:.8g}，"
                  f"候选为 {s['candidate']:.8g}。最小前两项间隔 {s['min_margin']:.6g}，"
                  f"翻转样本前十项 {s['flipped'][:10]}，超限样本前十项 {s['bad_rows'][:10]}。"]
    if meta["records"]:
        lines += ["", "## 主机数组输入到主机数组返回", "",
                  f"每组预热 {meta['warmup']} 次，正式采样 {meta['repeat']} 次。"
                  "初始化包含加载，不参与稳定分位数。未包含相机与图像处理。",
                  "", "|配置|初始化 ms|首次 ms|均值 ms|P50 ms|P95 ms|张/秒|",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for r in meta["records"]:
            lines.append(f"|{r['name']}|{r['init_ms']:.3f}|{r['first_ms']:.3f}|"
                         f"{r['mean_ms']:.4f}|{r['p50_ms']:.4f}|{r['p95_ms']:.4f}|{r['samples_s']:.2f}|")
        lines += ["", "## 执行证据与未覆盖项", ""]
        for r in meta["records"]:
            if r["registered"]:
                lines.append(f"- {r['name']} 登记 {r['registered']}，独立分析观测 {r['profile_providers']}。")
        for key, reason in meta["skipped"].items():
            lines.append(f"- {key} 未计入对比，原因是 {str(reason).splitlines()[0]}")
    lines += ["", "## 建议", ""]
    if any(not s["numeric_ok"] for s in stats.values()):
        lines.append("先复核输入语义、输出名称和第一个超限中间量，随后逐项恢复优化与精度配置。")
    if any(not s["decision_ok"] for s in stats.values()):
        lines.append("提取翻转样本查看前两类间隔与阈值。即使浮点容差满足，也要复核业务决策。")
    if ok:
        lines.append("本组输出通过约定对照。继续在独立真实数据上验证任务指标及板端性能。")
    (out/"report.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    (out/"metrics.json").write_text(json.dumps(dict(atol=args.atol, rtol=args.rtol, ok=ok,
        stats=stats, metadata=meta), indent=2, ensure_ascii=False, allow_nan=False))
    print("报告", out/"report.md", "联合判定", ok)
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/demo_b"))
    p.add_argument("--out", type=Path, default=Path("runs/demo_c"))
    p.add_argument("--ref", type=Path)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--atol", type=float, default=1e-5)
    p.add_argument("--rtol", type=float, default=1e-4)
    a = p.parse_args()
    if (a.ref is None) != (a.candidate is None):
        p.error("外部参考和候选 .npy 必须成对提供")
    try:
        reference, targets, meta = load(a)
        stats = {k: compare(reference, v, a.atol, a.rtol) for k, v in targets.items()}
        passed = write(stats, meta, a)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        p.error(str(exc))
    raise SystemExit(0 if passed else 1)
```

## 自测与后续扩展

1. 某张图的前两列相差 0.03，若每项误差至多 0.01，是否会翻转？差值降至 0.015 呢？
2. 为什么默认同时要求数值和最大项一致？什么场景需要换成另一套业务判据？
3. 假设板端模型输出 [1,84,8400]，怎样先检查各个类别通道，再比较最终框？
4. PyTorch 和 ORT 对同一张图都预测错，却完全一致，报告应如何解释？

<details><summary>核对思路</summary>

0.03 大于 2×0.01，领先项不会被超过。0.015 时无法保证。双判据分别捕捉分数偏差和决策边界风险。多标签任务要按每类阈值判断，检测要按接口拆开坐标和分数并匹配框。后端一致说明被测模型复现参考输出，模型本身是否正确要看真实标注与独立任务评估。

</details>

交付给 Jetson 或 RK3588 端时，保留同一份 input、reference、类别表和预处理配置。把设备端的原始 FP32 或已正确反量化分数保存为 .npy 后进入外部对照路径。最后用真实数据计算上一章的 Accuracy、Precision、Recall、mAP，并单独测端到端延迟。

[NumPy 容差定义](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html) · [ORT 量化与调试](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)

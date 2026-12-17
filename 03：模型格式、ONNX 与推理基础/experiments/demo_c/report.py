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

# Demo B 多后端推理对比

[上一节 · Demo A 模型格式转换工具](<../03.05 实验项目/Demo A 模型格式转换工具.md>)　|　[学习导航](../README.md)　|　[下一节 · Demo C 模型精度一致性测试工具](<../03.05 实验项目/Demo C 模型精度一致性测试工具.md>)

**前置知识**　先完成 [Demo A](<Demo A 模型格式转换工具.md>)。需要理解 [执行提供程序](<../03.03 ONNX Runtime/03.03.02 Execution Provider.md>)、[算子回退](<../03.03 ONNX Runtime/03.03.09 算子回退与性能问题.md>) 与 [批次](<../03.01 模型文件的本质/03.01.07 Batch 维度.md>)。

## 项目目标

在相同权重、相同输入和相同返回边界上，对比 PyTorch 和 ONNX Runtime。先完成能在 CPU 上进行的双后端实验。有 NVIDIA 环境时再加入 PyTorch CUDA、ORT CUDA 和可选的 TensorRT EP。最后交付每次调用的原始时间、候选输出、登记的提供程序、独立的节点分析记录及未覆盖原因。

## 一、先分清到底在比较什么

|对照组合|主要变化|大致能回答的问题|
|---|---|---|
|PyTorch CPU 与 ORT CPU|前端执行方式、库、图优化和线程|同一 CPU 上两种完整配置表现怎样|
|PyTorch CPU 与 PyTorch CUDA|设备、内核和拷贝|切换执行设备的综合收益|
|ORT CPU 与 ORT CUDA|EP、设备、分区与拷贝|这个图在 CUDA 配置下是否得益|
|ORT CUDA 与 ORT TensorRT|子图编译、融合、回退和准备成本|构建引擎后的重复运行是否值得|

这些组合比较的是完整方案。线程、库与算子实现也可能一起改变，所以要避免把所有差距都归因于文件格式。若研究单一内核，需建立更小的专门实验。PairNet 每次只有两列特征，Python 调用、设备搬运甚至时钟读取就可能比计算更贵。它非常适合学习实验方法，却没有资格证明某块显卡对真实检测器的加速倍数。

## 二、准备路径与第一次测量

```text
experiments/demo_a/models.py       复用权重读取与摘要
experiments/demo_b/benchmark.py    后端创建、计时、验证与性能记录
runs/demo_a/
  manifest.json  pair.pt  model.onnx  batch_2.npz
runs/demo_b/
  outputs.npz                     输入、PyTorch 参考、成功后端的输出
  timing.json                     原始毫秒数、摘要、版本、分位数与跳过项
  placement*.json                 ORT 独立分析会话生成的事件文件
```

```bash
# 前提是 runs/demo_a/manifest.json 已由 Demo A 生成
python3 -m experiments.demo_b.benchmark --cpu-only --batch 2 --warmup 10 --repeat 100
python3 -m json.tool runs/demo_b/timing.json
```

脚本会先比对 ONNX、权重和参考样本文件的 SHA-256，防止把上次训练的模型与本次样本对照。随后从 npz 读取完全相同的 X，每个后端只建一次用于计时的模型或会话。若原始结果已存在，用新的 --out 单独保存。CPU-only 也会登记哪些 GPU 项没有参与，避免在报告里将缺项画成零。

### 同一个时间窗口怎样落实到两个框架

计时起点是已在主机存在的 FP32 NumPy 数组。PyTorch 在调用里包装数组、移动到设备、执行前向、将结果带回 CPU 并暴露 NumPy 视图。ORT 使用默认 run，向主机返回 NumPy 输出。对于 CUDA，读回主机结果要求相关计算已经完成，因此测到的时间包含这条数据路径需要的等待。这个窗口不包括摄像头采集、JPEG 解码、颜色转换、NMS、显示和文件写入。

**如果另做纯设备计算基准**，应提前把输入移到显存，输出也留在显存，用与实际流匹配的事件或显式同步测量。同时给 ORT 使用适当 I/O Binding。不能把“GPU 数据已经放好”的用时与另一边包含 H2D、D2H 的用时直接相除。

## 三、加入 GPU 配置

```bash
python3 -m experiments.demo_b.benchmark --out runs/b_auto --batch 2 --repeat 200
python3 -m experiments.demo_b.benchmark --out runs/b_with_trt --batch 2 --trt
```

程序保留 PyTorch CPU 和 ORT CPU 两条必需基线。GPU 项依赖真实环境。某个 EP 不可用、初始化失败、输出规格错误或独立 profile 未观测到相应计算，都会记录在 skipped。阅读时要区分“没有安装”和“执行后发生异常”。跳过意味着没有得到该配置的有效成绩，不能看作该后端通过验证。

每个 ORT 候选还会另外建立开启性能记录的会话执行一次，检查实际记录过的计算提供程序。若图同时含 CUDA 和 CPU 节点，报告会列出两者。这里的 profile 来自相同设置的另一次运行，不能据此声明每一次计时调用的每个节点都执行在同一设备。TensorRT 构建也可能因为缓存状态而变化。

## 四、自己算一遍时间与吞吐

假设 batch=2，四次计时为 2、2、3、9 ms。总样本数 8，总时间 16 ms，吞吐 500 张每秒，平均单批耗时 4 ms，中位数 2.5 ms。用 NumPy 默认线性插值，P95 落在 3 和 9 之间，约 8.1 ms。这个小例子只为手算，正式测试不能只测四次。

|字段|计算或用途|
|---|---|
|init_ms|加载模型、创建会话或模型对象的准备时长|
|first_ms|第一个真实请求，独立于预热与正式循环|
|p50_ms|稳定阶段典型单批耗时|
|p95_ms|较慢请求的分位数，不等于最坏情况|
|samples_s|批次大小×1000/平均单批毫秒数|
|max_abs|最后一批与参考分数的最大绝对差|
|elapsed_ms|每一次计时原始值，便于检查抖动和顺序|

第一轮先看结果是否正确，再比较速度。若两后端得分差异很大，先交给 Demo C 分析，不要从尚未对齐的配置中选择更快者。本例重复相同输入，保留最后一次的输出，目的是让计时条件稳定。随机输入、连续视频、温度变化和每次输出稳定性需另做试验。

## 五、用自己的分类器做批次对照

若完成 Demo A 的 Tiny 扩展，运行以下两次。外部权重没有复制到转换输出目录，所以显式传入原路径。两次读取相同批次大小对应的公共样本，区别是一次处理多少张图片。

```bash
W="../02：PyTorch 模型开发与训练/runs/a/tiny/best.pt"
python3 -m experiments.demo_b.benchmark --root runs/a_tiny --weights "$W" --batch 1 --out runs/b_tiny1
python3 -m experiments.demo_b.benchmark --root runs/a_tiny --weights "$W" --batch 4 --out runs/b_tiny4
```

把结果写成两张表，一张按 batch 比单次 P50/P95，一张按 batch 比每秒图片数。在每路视频 30 FPS 时推算凑批等待，再决定是否值得为了吞吐牺牲首帧响应。如果是在 Jetson 上部署，还应记录功耗模式、温度和运行时长。电脑上的短时间测试只能用于筛选候选。

## 完整项目源码

文件已放在仓库中，按 [本章导航](../README.md) 安装依赖，从第 03 章根目录运行。搬到其他目录时一同保留 experiments 下的公共模块。

文件 [`experiments/demo_b/benchmark.py`](../experiments/demo_b/benchmark.py)

```python
"""Demo B：共用输入的 PyTorch 与 ORT 多后端比较。"""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
import onnxruntime as ort

from experiments.demo_a.models import digest, load_model

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
TRT = "TensorrtExecutionProvider"


def measure(fn, x, repeats, warmup):
    # 所有后端都从主机数组开始，到主机可以读结果为止
    start = perf_counter_ns()
    y = fn(x)
    first = (perf_counter_ns()-start)/1e6
    for _ in range(warmup):
        fn(x)
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        y = fn(x)
        times.append((perf_counter_ns()-start)/1e6)
    return y, dict(first_ms=first, p50_ms=float(np.median(times)),
                   p95_ms=float(np.percentile(times, 95)), mean_ms=float(np.mean(times)),
                   samples_s=len(x)*1000/float(np.mean(times)), elapsed_ms=times)


def load_case(root, meta, batch):
    name = f"batch_{batch}.npz"
    case = next((c for c in meta["cases"] if c["file"] == name), None)
    if case is None or digest(root/name) != case["sha256"]:
        raise ValueError("缺少相应批次的样本或文件摘要不匹配")
    with np.load(root/name, allow_pickle=False) as data:
        return data["x"], data["reference"], case["sha256"]


def torch_runner(file, device):
    net, _, _, _ = load_model(file)
    net.to(device)
    if device == "cuda":
        torch.cuda.synchronize()

    @torch.inference_mode()
    def run(x):
        return net(torch.from_numpy(x).to(device)).cpu().numpy()

    return run


def ort_runner(file, expected, options=None):
    providers = {CPU: [CPU], CUDA: [CUDA, CPU], TRT: [TRT, CUDA, CPU]}[expected]
    available = ort.get_available_providers()
    requested = [ep for ep in providers if ep in available]
    if expected not in requested:
        raise RuntimeError(f"安装包没有 {expected}")
    session = ort.InferenceSession(str(file), sess_options=options, providers=requested)
    session.disable_fallback()
    if expected not in session.get_providers():
        raise RuntimeError(f"会话未登记 {expected}")
    return session


def placement(file, ep, x, out):
    options = ort.SessionOptions()
    options.enable_profiling = True
    options.profile_file_prefix = str(out / "placement")
    s = ort_runner(file, ep, options)
    s.run(["output"], {"input": x})
    events = json.loads(Path(s.end_profiling()).read_text())
    # 只记录非拷贝节点的归属，缺少证据时不宣称 GPU 加速
    return sorted({ev["args"]["provider"] for ev in events if ev.get("cat") == "Node"
                   and ev.get("args", {}).get("provider")
                   and "Memcpy" not in ev["args"].get("op_name", "")})


def run_one(key, model, weights, x, ref, args):
    start = perf_counter_ns()
    if key.startswith("torch"):
        fn = torch_runner(weights, "cuda" if key == "torch_cuda" else "cpu")
        session = None
        ep = None
    else:
        ep = {"ort_cpu": CPU, "ort_cuda": CUDA, "ort_trt": TRT}[key]
        session = ort_runner(model, ep)
        def fn(values):
            return session.run(["output"], {"input": values})[0]
    init = (perf_counter_ns()-start)/1e6
    result, timing = measure(fn, x, args.repeat, args.warmup)
    if result.shape != ref.shape or result.dtype != ref.dtype or not np.isfinite(result).all():
        raise ValueError("返回了错误形状、类型或非有限值")
    active = session.get_providers() if session else []
    del fn, session  # 性能分析与正式计时分开
    observed = placement(model, ep, x, args.out) if ep else []
    if ep and ep != CPU and ep not in observed:
        raise RuntimeError(f"独立 profile 未确认 {ep} 的计算节点，已观察 {observed}")
    return result, dict(name=key, init_ms=init, registered=active, profile_providers=observed,
                        max_abs=float(np.max(np.abs(result-ref))), **timing)


def main(args):
    meta = json.loads((args.root/"manifest.json").read_text())
    model = args.root/meta["model"]
    weights = args.weights or args.root/meta["weights"]
    if digest(model) != meta["model_sha256"] or digest(weights) != meta["weights_sha256"]:
        raise ValueError("模型文件与 Demo A 记录不同，检查 --root、--weights")
    x, ref, case_id = load_case(args.root, meta, args.batch)
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("请换一个空的 --out，保留已经生成的结果")
    args.out.mkdir(parents=True, exist_ok=True)
    available = ort.get_available_providers()
    targets = ["torch_cpu", "ort_cpu"]
    if not args.cpu_only:
        if torch.cuda.is_available():
            targets.append("torch_cuda")
        if CUDA in available:
            targets.append("ort_cuda")
        if args.trt and TRT in available:
            targets.append("ort_trt")
    skipped = {}
    if "torch_cuda" not in targets:
        skipped["torch_cuda"] = "只测 CPU 或 PyTorch 无 CUDA"
    if "ort_cuda" not in targets:
        skipped["ort_cuda"] = "只测 CPU 或 ORT 包未提供 CUDA"
    if "ort_trt" not in targets:
        skipped["ort_trt"] = "未请求、仅测 CPU 或 ORT 缺少 TensorRT EP"
    records, arrays = [], {"input": x, "reference": ref}
    for key in targets:
        try:
            y, row = run_one(key, model, weights, x, ref, args)
        except Exception as exc:
            if key in ("torch_cpu", "ort_cpu"):
                raise
            skipped[key] = f"{type(exc).__name__} {exc}"
            print("未完成", key, skipped[key])
            continue
        records.append(row)
        arrays[key] = y
        print(key, "P50/P95 ms", row["p50_ms"], row["p95_ms"], "最大差", row["max_abs"])
    archive = args.out/"outputs.npz"
    np.savez(archive, **arrays)
    summary = dict(schema=1, model_sha256=meta["model_sha256"], case_sha256=case_id,
                   archive_sha256=digest(archive), arch=meta["arch"], samples=meta["samples"],
                   warmup=args.warmup, repeat=args.repeat, batch=len(x), records=records,
                   skipped=skipped, ort=ort.__version__, torch=str(torch.__version__),
                   gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                   torch_threads=torch.get_num_threads(), boundary="host array to host array")
    (args.out/"timing.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                    allow_nan=False))
    print("结果目录", args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/demo_a"))
    p.add_argument("--out", type=Path, default=Path("runs/demo_b"))
    p.add_argument("--weights", type=Path)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--repeat", type=int, default=100)
    p.add_argument("--cpu-only", action="store_true")
    p.add_argument("--trt", action="store_true")
    args = p.parse_args()
    if min(args.batch, args.repeat) < 1 or args.warmup < 0:
        p.error("批次和次数必须为正，预热次数不得为负")
    try:
        main(args)
    except (OSError, ValueError, KeyError) as exc:
        p.error(str(exc))
```

## 排错与验收

|观察|优先排查|
|---|---|
|PyTorch 有 CUDA，ORT 只有 CPU|两个包和依赖独立，核对 GPU 版 ORT 与运行库|
|会话中有 CUDA，profile 没看到计算节点|检查记录字段、节点融合、数据类型和实际分区|
|GPU 比 CPU 慢|图是否太小、计时是否含拷贝、是否频繁回退、是否无预热|
|P95 远大于中位数|检查原始时间序列、线程池、调频、冷缓存和其他程序|
|每次重复差异很大|固定线程和电源配置，反转后端测量顺序并多次复测|

CPU 与 GPU 使用的默认数学库、线程配置可能不同。对精确的公平基准，还应在单独进程重复运行并记录主机信息与内存占用。当前工具记录关键计时、输出和执行证据。未采集板端功耗、温度或整机峰值内存，不能将它们推导成零。

## 自测

1. 若 batch=4 每次运行 25 ms，吞吐与单批时间各是多少？
2. 同一配置 P50 很快而 P95 超预算，是否能直接接入实时相机？
3. 为什么另建一次 profile 会话，而不把 profiling 开关一直打开？
4. 某个 CUDA EP 候选跳过时，如何保留对问题最有价值的信息？

<details><summary>核对思路</summary>

吞吐 160 张每秒，单批 25 ms，还没加组批等待。P95 超预算时应检查抖动和完整链路，不能靠中位数承诺达标。性能记录本身会增加开销，所以单独建会话。未覆盖项要保存异常、依赖版本、实际登记列表、模型摘要与能重放的输入，区分缺少硬件和真实执行失败。

</details>

[ORT Python API](https://onnxruntime.ai/docs/api/python/api_summary.html) · [性能分析](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html)

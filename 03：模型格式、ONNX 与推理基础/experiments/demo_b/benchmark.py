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

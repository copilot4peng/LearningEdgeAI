"""Demo A：创建教学检查点或转换已登记的模型。"""
import argparse
import json
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
from experiments.demo_a.models import digest, load_model, sample
from experiments.torch_model import PairNet


def convert(args) -> None:
    torch.manual_seed(42)
    out = args.out
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} 非空，换一个 --out 以保留既有版本")
    out.mkdir(parents=True, exist_ok=True)
    if args.weights:
        weights = args.weights
    else:
        weights = out/"pair.pt"
        torch.save({"arch": "pair", "classes": ["score_0", "score_1"],
                    "model": PairNet().state_dict()}, weights)
    net, arch, names, shape = load_model(weights)
    file = out/"model.onnx"
    example = torch.zeros((2, *shape), dtype=torch.float32)
    # 动态规格采用位置元组，与 PairNet 和 Sequential 的不同形参名无关
    dims = None if args.static else ({0: torch.export.Dim("batch", min=1, max=16)},)
    torch.onnx.export(net, (example,), str(file), dynamo=True, opset_version=18,
                      input_names=["input"], output_names=["output"],
                      dynamic_shapes=dims, external_data=False)
    graph = onnx.load(file)
    onnx.checker.check_model(graph, full_check=True)
    session = ort.InferenceSession(str(file), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    cases = []
    for n in ([2] if args.static else [1, 2, 4]):
        x = sample(arch, n, rng, args.images)
        with torch.inference_mode():
            ref = net(torch.from_numpy(x)).numpy()
        got = session.run(["output"], {"input": x})[0]
        if ref.shape != got.shape or ref.dtype != got.dtype or not np.isfinite(ref).all():
            raise ValueError("参考结果与导出接口不符或出现非有限值")
        if not np.isfinite(got).all():
            raise ValueError("ONNX 输出包含 NaN 或 Inf")
        err = float(np.max(np.abs(got-ref)))
        print("批次", n, "形状", ref.shape, "最大绝对误差", err)
        case = f"batch_{n}.npz"
        np.savez(out/case, x=x, reference=ref, ort_cpu=got)
        np.testing.assert_allclose(got, ref, atol=args.atol, rtol=args.rtol)
        cases.append({"file": case, "sha256": digest(out/case), "max_abs": err})
    info = dict(schema=1, arch=arch, classes=names, weights=weights.name,
                weights_sha256=digest(weights), model_sha256=digest(file),
                model=file.name, opsets={v.domain or "ai.onnx": v.version for v in graph.opset_import},
                ir=graph.ir_version, input_name="input", output_name="output",
                input_shape=session.get_inputs()[0].shape, input_type="float32",
                output_shape=session.get_outputs()[0].shape, dynamic_batch=not args.static,
                accepted_batch=[2, 2] if args.static else [1, 16],
                preprocessing="two float features" if arch == "pair" else "RGB bilinear 64x64 NCHW (x/255-0.5)/0.5",
                samples=str(args.images) if args.images else "synthetic",
                versions={"torch": str(torch.__version__), "onnx": onnx.__version__,
                          "ort": ort.__version__}, cases=cases, atol=args.atol, rtol=args.rtol)
    (out/"manifest.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, allow_nan=False))
    print("完成，交付入口", out/"manifest.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path)
    p.add_argument("--images", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/demo_a"))
    p.add_argument("--static", action="store_true")
    p.add_argument("--atol", type=float, default=1e-5)
    p.add_argument("--rtol", type=float, default=1e-4)
    a = p.parse_args()
    if not np.isfinite([a.atol, a.rtol]).all() or min(a.atol, a.rtol) < 0:
        p.error("容差必须是有限非负数")
    try:
        convert(a)
    except (OSError, ValueError, AssertionError) as exc:
        p.error(str(exc))

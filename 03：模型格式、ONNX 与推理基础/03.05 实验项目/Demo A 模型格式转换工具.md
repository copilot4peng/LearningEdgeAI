# Demo A 模型格式转换工具

[上一节 · 03.04.08 转换失败问题定位](<../03.04 模型转换与精度验证/03.04.08 转换失败问题定位.md>)　|　[学习导航](../README.md)　|　[下一节 · Demo B 多后端推理对比](<../03.05 实验项目/Demo B 多后端推理对比.md>)

**前置知识**　读过 [03.01.01](<../03.01 模型文件的本质/03.01.01 模型结构与模型权重.md>)、[03.02.05](<../03.02 ONNX 深入学习/03.02.05 PyTorch 导出 ONNX.md>) 和 [03.04.01](<../03.04 模型转换与精度验证/03.04.01 PyTorch 与 ONNX 输出对齐.md>)。本实验先在 CPU FP32 上建立对照，无需显卡、图片或预训练模型。

## 项目目标

做一个可以交给另一位同学使用的转换工具。它接收一份结构已知的检查点，输出可加载的 ONNX、若干组参考数组和一份可读的说明。即使没有原始训练环境，接收者也能知道模型期望怎样的输入、哪些尺寸已经做过对照以及哪一份权重对应这个图。

第一次使用两列 PairNet。第二次可以将第 02 章 Demo A 的 Tiny 分类器带过来。工具只登记了这两种结构。如要支持后续的 ResNet 或检测器，需要为它们写独立的结构恢复、预处理和输出验证逻辑。没有一种只读扩展名就能恢复任意 forward 的可靠方法。

## 一、项目结构与数据流

```text
experiments/
  common.py                固定矩阵、偏置和已知样本
  torch_model.py           PairNet 的 forward
  demo_a/
    models.py              结构恢复、数据生成、摘要
    convert.py             入口、导出、检查、数值对照
runs/demo_a/
  pair.pt                  默认练习检查点
  model.onnx               目标图，导入标准域 opset 18
  batch_1.npz
  batch_2.npz
  batch_4.npz              x、reference、ort_cpu
  manifest.json            文件标识、接口、允许范围、检查记录
```

```bash
python3 -m experiments.demo_a.convert
python3 -m json.tool runs/demo_a/manifest.json
```

在开始之前，自己写出两行预期输出。第一行为 [4.5,0]，第二行为 [5.5,3.5]。batch=4 的后两行是固定种子的随机输入，用于检查更一般的数值。默认动态批次。每个样本始终是两个特征，不能随意增加第三列。命令第一次创建输出目录，重复操作时使用新的 --out，避免把两个版本的结果混在一起。

### 看懂转换器的七个动作

1. 识别模型。没有 --weights 时生成 PairNet 练习检查点，使用 --weights 时只读指定文件。输入必须有 arch、classes、model 三个字段。类别顺序就是分数列顺序。
2. 恢复结构。先根据 arch 创建网络，严格加载 model，再切换到 CPU、float32、eval。错误类别数或不同的层索引会在这里暴露。
3. 构造示例。捕获批次取 2。动态模式给第一轴指定 1 到 16 的导出约束。应用仍需自己检查范围。静态模式不传动态声明。
4. 调用导出。以位置元组指定动态轴，避免两个 forward 参数名不一样。图的公开入口名固定为 input，出口名为 output，与 03.02 练习中的 x、y 不同。
5. 检查模型。结构检查成功后，用 ORT CPU 建立实际会话。读取真实接口后再写入清单。
6. 做回归。每个样本同一份数组交给 PyTorch 和 ORT。先检查形状、类型和非有限数，再比较逐元素绝对与相对误差，并保存数据。
7. 写交付说明。只有所选批次都通过基础检查才最终写 manifest.json。若出现中断，保留失败现场，修复后另建目录。清单存在本身不能证明未测过的设备已受支持。

## 二、对照一次静态与动态导出

```bash
python3 -m experiments.demo_a.convert --static --out runs/a_static
python3 -m json.tool runs/a_static/manifest.json
```

静态图仅有 batch_2.npz，输入首轴应为 2。动态图可能出现导出器命名的符号。打开两份清单的 weights_sha256、model_sha256、opsets、ir 和 cases。哈希是一种字节级标识，便于发现使用了不同文件。两份序列化文件的字节可能不同而计算相同，摘要相同也无法证明双方预处理相同。

**动手问题**　将两份图都交给后面的 Demo B 并请求 batch=4。静态版本的清单里没有该样本，工具会在加载前提示缺失。这个拒绝来自本课的样本选择逻辑。若绕过它直接给静态会话送 [4,2]，才会在运行时遇到维度错误。

## 三、从第 02 章带入自己的 Tiny 分类器

先确认你已经在[上一章 Demo A](<../../02：PyTorch 模型开发与训练/02.05 实验项目/Demo A 训练自己的图像分类模型.md>) 训练过默认 tiny 模型。若还没有训练，先完成前两组练习即可。这里使用上一章保存的 val 目录做接口验证，不用测试数据来调整容差。

```bash
PREV="../02：PyTorch 模型开发与训练/runs/a"
python3 -m experiments.demo_a.convert --weights "$PREV/tiny/best.pt" --images "$PREV/data/val" --out runs/a_tiny
```

Tiny 模型需要 RGB 图像，缩放到 64×64，再按 (像素/255−0.5)/0.5 标准化，转为 [N,3,64,64]。模型出口是类别 logits，先对齐原始分数再做 softmax。程序按排序选前 n 张图片，最多需要 4 张，只用于小范围数值回归。排序后前几张可能都来自同一类，不能用它们估计验证准确率。正式验证应按类别、场景和难度分层，并持久记录样本 ID。

上一章 Tiny 原图就是 64×64。使用外部不同尺寸图片时，还要对照 torchvision 的插值与 PIL 路线、EXIF 和颜色模式。本项目让两个模型共用同一预处理数组，验证的是图计算等价性。它无法单独证明这个新数组与原训练数据处理器逐元素相同。

## 四、交付清单中的字段怎么用

|字段|消费方|出错时的影响|
|---|---|---|
|weights_sha256、model_sha256|版本管理和 Demo B|拿错检查点或图导致错误归因|
|arch、classes|结构重建与业务 UI|类别编号显示错|
|input_shape、input_type、preprocessing|C++ 输入缓冲与预处理|维度、颜色、归一化错误|
|dynamic_batch、accepted_batch|请求接入层|超范围请求导致执行失败或内存压力|
|cases、atol、rtol|回归程序|无法复核输入和当时使用的判据|
|versions、opsets、ir|部署工具选择|导入器不兼容|

使用外部检查点时只记录文件名和摘要，不把训练产物再复制一份。Demo B 需要用 --weights 再次指出原文件，以便让 PyTorch 也参加基准。单独部署 ONNX 时不需要本工具里的 Python 模型定义，但必须遵循输入输出说明。

## 完整项目源码

文件已放在仓库中，按 [本章导航](../README.md) 安装依赖，从第 03 章根目录运行。搬到其他目录时一同保留 experiments 下的公共模块。

文件 [`experiments/demo_a/models.py`](../experiments/demo_a/models.py)

```python
"""受支持的模型结构与输入生成器。"""
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from experiments.torch_model import PairNet
from experiments.common import X


def digest(file: Path) -> str:
    value = hashlib.sha256()
    with file.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            value.update(block)
    return value.hexdigest()


def tiny(classes: int) -> nn.Module:
    # 与 02 章 Demo A 的 tiny 结构逐层对应，含相同的层索引
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, classes))


def load_model(file: Path):
    ck = torch.load(file, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or not {"arch", "classes", "model"} <= ck.keys():
        raise ValueError("需要含 arch、classes、model 的课程检查点")
    arch, names = ck["arch"], ck["classes"]
    if not isinstance(names, list) or len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("请核对有序类别表")
    if arch == "pair" and len(names) == 2:
        net = PairNet()
        shape = (2,)
    elif arch == "tiny":
        net = tiny(len(names))
        shape = (3, 64, 64)
    else:
        raise ValueError(f"未登记的结构 {arch}，先实现并核对网络定义")
    net.load_state_dict(ck["model"], strict=True)
    return net.cpu().float().eval(), arch, names, shape


def sample(arch: str, n: int, rng, image_dir=None) -> np.ndarray:
    if arch == "pair":
        if image_dir:
            raise ValueError("pair 模式只接收两列数值")
        a = rng.standard_normal((n, 2), dtype=np.float32)
        a[:min(2, n)] = X[:min(2, n)]
        return a
    if image_dir is None:
        return rng.uniform(-1, 1, (n, 3, 64, 64)).astype(np.float32)
    from PIL import Image
    # 用原始 64×64 练习图可以避免跨图像库缩放带来的额外变量
    images = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if len(images) < n:
        raise ValueError(f"图片总数 {len(images)} 小于所需批次 {n}")
    batch = []
    for p in images[:n]:
        with Image.open(p) as im:
            rgb = im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
            x = np.asarray(rgb, dtype=np.float32)/255
            batch.append(((x-0.5)/0.5).transpose(2, 0, 1))
    return np.ascontiguousarray(np.stack(batch))
```

文件 [`experiments/demo_a/convert.py`](../experiments/demo_a/convert.py)

```python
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
```

## 排查和扩展

- 出现“未登记的结构”，先确认没有误用上一章的 ResNet18 或 Ultralytics checkpoint。给新结构添加专门构造函数与输入生成方法，先复算训练时已知样本再导出。
- 导出阶段若出现 Unsupported operator，记下具体算子、属性、目标 opset 与触发输入，回到 [03.02.08](<../03.02 ONNX 深入学习/03.02.08 不支持算子问题.md>) 独立复现。
- 对照失败时先保留相应 npz。若是全批次固定偏移，排查偏置、归一化和权重版本。若仅在 batch>1 出错，排查维度操作与广播。
- 当前工具面向单输入、单输出、小型 FP32 模型。真实多输入、外置权重或检测器多输出要扩展清单、样本保存与调用逻辑，不能只把结果列表取第 0 项。

## 自测与验收

1. 用一句话区分 weights、graph、manifest 各自的作用。
2. 为什么 PairNet 要同时测已知样本和随机批次？为什么 Tiny 还要增加真实现场图？
3. 若只想在 Jetson 上执行 ONNX，哪些文件必须带走？哪些是为了回归和排错？
4. 设计一个新的三输入特征模型，列出要修改的结构、权重和接口检查。

<details><summary>核对你的解释</summary>

权重给数值，图给已导出的运算和接口，清单描述版本与约定。已知样本便于手算，随机批次扩大覆盖，现场图检查真实分布。单文件推理至少需要模型和适配运行时，实际应用还需正确的输入说明与标签。清单、参考样本和上游权重有助于回归。三特征输入要修改权重第一维、样本列数、参考公式和允许的入口形状。

</details>

[导出 API 与源码](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/onnx/__init__.py) · [ONNX 检查器](https://onnx.ai/onnx/api/checker.html)

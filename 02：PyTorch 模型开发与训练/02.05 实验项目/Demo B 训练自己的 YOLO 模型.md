# Demo B 训练自己的 YOLO 模型

[上一节 · Demo A 训练自己的图像分类模型](<../02.05 实验项目/Demo A 训练自己的图像分类模型.md>)　|　[本章导航](../README.md)　|　[下一节 · Demo C 模型评估报告生成器](<../02.05 实验项目/Demo C 模型评估报告生成器.md>)

**前置知识**　先读 [YOLO 网络结构](<../02.03 YOLO 深入学习/02.03.01 YOLO 网络结构.md>)、[检测头](<../02.03 YOLO 深入学习/02.03.04 Head.md>)、[标签与配置](<../02.03 YOLO 深入学习/02.03.06 标签格式与数据配置.md>) 和 [mAP](<../02.04 模型评估/02.04.04 mAP 计算.md>)。使用本章 requirements.txt、Ultralytics 8.3.242 和普通 YOLOv8n Detect。

## 学习目标与实验边界

把“图片与文本”变成能在单图、视频和 ONNX Runtime 中运行的检测器，再把验证结果交给 Demo C。先用官方 COCO8 学会每一步。它只有 4 张训练图和 4 张验证图，源于 COCO train2017。预训练模型可能已看过这些图片。**该数据仅用于练习流程，不可据此声称获得了独立测试精度。** 下一轮再换自己的场景照片和类别。

```text
experiments/demo_b/
  prepare.py                    获取固定资源，检查标注，生成 data.yaml
  detect.py                     训练、验证、图像视频预测、模型导出
runs/
  coco8.zip   yolov8n.pt
  b/
    data.yaml
    coco8/images/{train,val}/*.jpg
    coco8/labels/{train,val}/*.txt
    sample.avi
    trial/
      args.yaml   results.csv
      weights/{best.pt,last.pt,best.onnx}
      validation/    predict/    evaluation.json
```

重复验证或预测时，框架可能自动递增结果目录编号。脚本总是把最近一次验证摘要写到指定 --out 下的 evaluation.json，做对照时先保留不同版本。

## 1　下载、组织、看懂一幅图的标签

```bash
python3 experiments/demo_b/prepare.py
head -18 runs/b/data.yaml
head -3 runs/b/coco8/labels/train/*.txt
```

脚本使用[官方 COCO8 压缩包](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8.zip)和[官方 YOLOv8n 权重](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt)，先检查本地 runs 文件，缺失才下载。若网络受限，在可联网机器下载上述文件，保持原名放到 runs 下。SHA-256 用于检查内容与本课使用的版本是否相同。权重只从可信来源获取。COCO8 已带 YOLO 格式标签，无需二次转换。

打开任意一个 txt，找出同名 jpg。第一列是编号，用 data.yaml 中的 names 查类别。其余四列分别是中心横坐标、中心纵坐标、宽、高，均相对于原始图像。以 W=640、H=480、`0 0.5 0.5 0.4 0.2` 为例，宽 256、高 96，左上 (192,192)、右下 (448,288)。先手算，再在原图上量。正式训练前检查每类是否有真值、最小框是否可见以及空图是否真的是负样本。

## 2　训练一组能解释的基线

```bash
python3 experiments/demo_b/detect.py train --size 320 --batch 2 --epochs 3
```

加载 yolov8n.pt 会带入结构与学习到的权重。传入新的 data.yaml 后，训练器可以按新类别数量适配检测头，可复用的参数会迁移，形状变化的部分需要重新学习。若自有类别表刚好也是 80 类但含义不同，更要核对目标顺序，不能把预训练分类分数当成新任务的答案。

示例固定 AdamW、初始学习率 0.001、seed=42，关闭 AMP、预热和 Mosaic，避免短实验的大部分时间都在过渡阶段。其他增强仍采用该版本默认值。使用 320 输入、每批两张，4 张图一轮通常只有两批。框架还可能根据名义 batch 做梯度累积。**三轮是流程演练**，不能保证有显著学习，更不能用训练损失下降来证明新数据上有改善。真实训练应先固定验证划分，再逐个调整尺寸、训练时长与增强。

观察每轮的 box_loss、cls_loss、dfl_loss、验证指标和实际学习率。框架按本版本的验证 fitness 选择 best，last 是最近保存的权重。若训练中断且 last 仍包含优化器等训练状态，可以这样恢复。

```bash
python3 experiments/demo_b/detect.py train --resume
```

正常完成的训练在结束时可能清除优化器状态；需要新的训练计划时另起 --out 并明确选择初始化权重。默认脚本新任务从官方预训练权重开始。若要接着自有 best 微调，复制脚本到自己的实验分支，将 train 中的加载路径换成已完成任务的 best.pt，配置新的输出目录、数据和学习率。

## 3　区分验证、展示与现场报警

```bash
python3 experiments/demo_b/detect.py val --size 320
python3 experiments/demo_b/detect.py predict --size 320 --conf 0.25
python3 experiments/demo_b/detect.py video
python3 experiments/demo_b/detect.py predict --source runs/b/sample.avi --conf 0.25
```

验证时用低候选阈值 0.001 保留绘制 PR 所需的预测，NMS IoU 为 0.7。P/R 取验证器选定的工作点，mAP 横跨多个阈值。混淆矩阵在这里使用该版本独立的默认匹配规则。看图时不要强求从矩阵中直接算出同一对 P/R。完整结果在 validation 目录，Demo C 读取 evaluation.json。

单图默认选择验证集按文件名排序的第一张，也可传 --source 指定自己的图像。结果前五行是原图坐标 x₁,y₁,x₂,y₂、分数、类别。若结果为空先核对图片和类别，再降低展示阈值检查低分候选。没有预测时输出空列表是合法结果。

video 子命令使用四幅验证图等比例缩放、补边成 640×480，每张重复五帧，写成 5 FPS 的 MJPG 练习视频。它用于练习视频解码和保存，不能代表真实运动。切换到摄像头录制的文件后，stream=True 让调用方逐帧消费生成器，避免将整段视频结果常驻内存。帧级检测没有跨帧 ID，不能直接用于去重计数。

## 4　导出并核对同一张输入

```bash
python3 experiments/demo_b/detect.py export --size 320
```

导出固定 batch=1、静态尺寸、FP32、opset 17、关闭内置 NMS 与图简化。先做 ONNX 结构检查，再给 PyTorch 和 ONNX Runtime CPU 输入同一份随机 NCHW 数组，比较解码后、NMS 前的结果。80 类、320 输入时预期 [1,84,2100]。自定义两类时为 [1,6,2100]。随机输入可揭示基本的数值偏差，但不能检验类别、相机颜色和业务精度。用真实图片继续做下面的对照。

1. 记录 RGB、除 255、letterbox 后的数组和真实 pad。以相同数组分别调用两个后端。
2. 先查输出轴顺序和候选点数量，再对比分数与坐标的最大绝对误差。坐标像素和 0 到 1 分数的尺度不同，正式验证应分开统计。
3. 使用完全相同的阈值、分类别 NMS 和原图映射，逐框匹配。若误差集中在阈值附近，统计保留与丢弃的差异。

## 5　真正换成自己的数据

先完成 [02.03.06 的小数据练习](<../02.03 YOLO 深入学习/02.03.06 标签格式与数据配置.md>)，再用同一目录约定放入真实文件。下面是可复制的两类配置，path 改为实际绝对路径，train 与 val 各自对应同名的 labels 子目录。若有独立测试集，再增加 test 键，留到选型完成后评估。

文件 `runs/b/parts.yaml`

```yaml
path: /home/cs/Code/LearningEdgeAI/02：PyTorch 模型开发与训练/runs/parts_detect
train: images/train
val: images/val
names:
  0: nut
  1: washer
```

```bash
python3 experiments/metrics/07_audit.py runs/b/parts.yaml
python3 experiments/demo_b/detect.py train --data runs/b/parts.yaml --out runs/b/parts_v1 --size 640 --batch 8 --epochs 30
python3 experiments/demo_b/detect.py val --data runs/b/parts.yaml --out runs/b/parts_v1 --size 640
python3 experiments/demo_b/detect.py predict --out runs/b/parts_v1 --size 640 --source ./my_photo.jpg
python3 experiments/demo_b/detect.py export --out runs/b/parts_v1 --size 640
```

上面数值是试验起点，只有自备好真实目录和照片后才使用。相同 --out 和 --size 必须贯穿训练后的步骤。部署前请阅读对应模型、软件和实际图片的许可条款。

## 完整项目源码

以下文件已在仓库中。复制到其他 Linux 目录时，保留同一项目下文件的相对位置。命令从 [02 根目录](../README.md) 运行。

文件 [`experiments/demo_b/prepare.py`](../experiments/demo_b/prepare.py)

```python
"""下载固定版本的 COCO8 和预训练权重，生成本机数据配置。"""
import hashlib
import shutil
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import yaml
from ultralytics.utils import ROOT
from PIL import Image

BASE = Path("runs/b").resolve()
ASSETS = "https://github.com/ultralytics/assets/releases/download/"


def fetch(name: str, release: str, expected: str) -> Path:
    file = Path("runs") / name
    file.parent.mkdir(parents=True, exist_ok=True)
    if not file.exists():
        tmp = file.with_suffix(".part")
        print("下载", name)
        with urllib.request.urlopen(ASSETS + release + "/" + name, timeout=180) as src:
            with tmp.open("wb") as dest:
                shutil.copyfileobj(src, dest)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} 下载内容与课程使用的版本不同，请核对来源")
        tmp.replace(file)
    if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{file} 校验未通过，请检查文件与下载版本")
    return file.resolve()


def prepare() -> None:
    archive = fetch("coco8.zip", "v0.0.0",
                    "54c67fe9ef88313e021ec0e92b73c200167bb0a86633e8df8658d832cca828c9")
    fetch("yolov8n.pt", "v8.3.0",
          "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36")
    root = BASE / "coco8"
    # 只展开训练所需的图像和标签，避免覆盖本地修改
    with ZipFile(archive) as z:
        for item in z.namelist():
            parts = Path(item).parts
            if len(parts) != 4 or parts[0] != "coco8" or parts[1] not in ("images", "labels"):
                continue
            if parts[2] not in ("train", "val") or not item.endswith((".jpg", ".txt")):
                continue
            dest = BASE / item
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(z.read(item))
    names = yaml.safe_load((ROOT / "cfg/datasets/coco8.yaml").read_text())["names"]
    for split in ("train", "val"):
        images = sorted((root / "images" / split).glob("*.jpg"))
        if len(images) != 4:
            raise ValueError(f"{split} 应有四幅图，请检查解压路径")
        count = 0
        for img in images:
            with Image.open(img) as im:
                im.verify()
            txt = root / "labels" / split / (img.stem + ".txt")
            for row in txt.read_text().strip().splitlines():
                cls, *coords = row.split()
                x, y, w, h = map(float, coords)
                if not (0 <= int(cls) < len(names) and 0 < w <= 1 and 0 < h <= 1
                        and -1e-5 <= x-w/2 < x+w/2 <= 1.00001
                        and -1e-5 <= y-h/2 < y+h/2 <= 1.00001):
                    raise ValueError(f"标注异常 {txt} {row}")
                count += 1
        print(split, len(images), "图，框数", count)
    config = dict(path=str(root), train="images/train", val="images/val", names=names)
    path = BASE / "data.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    print("配置", path, "类别数", len(names))


if __name__ == "__main__":
    prepare()
```

文件 [`experiments/demo_b/detect.py`](../experiments/demo_b/detect.py)

```python
"""YOLOv8n 教学流水线，先运行 prepare.py，再分步执行各子命令。"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL", "false")
import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from prepare import BASE

GPU = torch.cuda.is_available()
DEVICE = 0 if GPU else "cpu"


def train(args) -> None:
    if args.resume:
        last = args.out / "weights/last.pt"
        if not last.is_file():
            raise FileNotFoundError(last)
        YOLO(str(last)).train(resume=True, device=DEVICE)
        return
    if args.out.exists():
        raise FileExistsError("训练目录已存在，请用新 --out 或恢复中断的任务")
    model = YOLO("runs/yolov8n.pt")
    model.train(data=str(args.data), epochs=args.epochs, batch=args.batch, imgsz=args.size,
                seed=42, workers=0, device=DEVICE, amp=False, optimizer="AdamW",
                lr0=0.001, warmup_epochs=0.0, close_mosaic=0, mosaic=0.0,
                project=str(args.out.parent), name=args.out.name, plots=True, save=True)
    print("最佳模型", model.trainer.best)


def validate(args, path: Path) -> None:
    net = YOLO(str(path))
    params = sum(p.numel() for p in net.model.parameters())  # 在验证融合前统计
    if GPU:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    summary = {}
    def remember_count(validator):
        summary["images"] = int(validator.seen)
    net.add_callback("on_val_end", remember_count)
    val = net.val(data=str(args.data), split="val", batch=1, imgsz=args.size,
                  device=DEVICE, workers=0, conf=0.001, iou=0.7, plots=True,
                  half=False, rect=False, project=str(args.out), name="validation")
    if GPU:
        torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()/2**20 if GPU else None
    # 0.001 是收集 PR 的候选下限，本版本混淆矩阵另有默认阈值
    recall, curves, _, _ = val.box.curves_results[0]
    cm = val.confusion_matrix.matrix
    names = [net.names[i] for i in range(len(net.names))]
    n_gt = int(np.asarray(val.nt_per_class).sum())
    if not n_gt:
        raise ValueError("验证集没有有效真值，不能用于报告")
    report = dict(
        schema=1, simulated=False, model=path.name, weights_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        version=ultralytics.__version__, data=str(args.data), split="val", images=summary.get("images"),
        objects=n_gt, classes_with_gt=int((np.asarray(val.nt_per_class)>0).sum()),
        device=torch.cuda.get_device_name(0) if GPU else "CPU", size=args.size, batch=1,
        parameters=params, precision=float(val.box.mp), recall=float(val.box.mr),
        map50=float(val.box.map50), map5095=float(val.box.map),
        inference_ms=float(val.speed["inference"]), peak_mib=peak,
        labels=names+["background"], matrix=np.asarray(cm, dtype=int).tolist(),
        pr_recall=np.asarray(recall).tolist(),
        pr_precision=np.mean(np.atleast_2d(curves), axis=0).tolist(),
        policy="P/R at validation F1 optimum, PR@0.5, NMS IoU 0.70, CM conf 0.25 IoU 0.45",
    )
    dest = args.out / "evaluation.json"
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    print("报告输入", dest)


def predict(args, path: Path) -> None:
    net = YOLO(str(path))
    source = args.source
    if source is None:
        files = sorted((BASE / "coco8/images/val").glob("*.jpg"))
        if not files:
            raise FileNotFoundError("请先准备 COCO8 或用 --source 指定图像或视频")
        source = files[0]
    if not source.is_file():
        raise FileNotFoundError(source)
    results = net.predict(source=str(source), stream=True, save=True, conf=args.conf,
                          imgsz=args.size, device=DEVICE, iou=0.7,
                          project=str(args.out), name="predict")
    for i, result in enumerate(results):
        if i == 0:
            print("输出目录", result.save_dir)
            print("首帧前五框 xyxy、分数、类别", result.boxes.data[:5].cpu().tolist())
        if i % 50 == 0:
            print("帧", i, "目标", len(result.boxes))


def video() -> None:
    files = sorted((BASE / "coco8/images/val").glob("*.jpg"))
    if not files:
        raise FileNotFoundError("请先运行 prepare.py")
    path = BASE / "sample.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("无法打开 MJPG 编码器，可直接用 --source 传入自己的视频")
    try:
        for file in files:
            frame = cv2.imread(str(file))
            if frame is None:
                raise ValueError(f"无法解码 {file}")
            h, w = frame.shape[:2]
            r = min(640/w, 480/h)
            thumb = cv2.resize(frame, (round(w*r), round(h*r)))
            th, tw = thumb.shape[:2]
            canvas = np.full((480, 640, 3), 114, dtype=np.uint8)
            x, y = (640-tw)//2, (480-th)//2
            canvas[y:y+th, x:x+tw] = thumb
            for _ in range(5):
                writer.write(canvas)
    finally:
        writer.release()
    print("练习视频", path)


def export(args, path: Path) -> None:
    import onnx
    import onnxruntime as ort
    target = YOLO(str(path)).export(format="onnx", opset=17, imgsz=args.size, batch=1,
                                    device="cpu", dynamic=False, simplify=False, nms=False)
    onnx.checker.check_model(str(target))
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(42).random((1, 3, args.size, args.size), dtype=np.float32)
    result = session.run(None, {session.get_inputs()[0].name: x})[0]
    with torch.inference_mode():
        reference = YOLO(str(path)).model.cpu().float().eval()(torch.from_numpy(x))[0].numpy()
    print("ONNX 文件、形状、最大绝对误差", target, result.shape, np.max(np.abs(reference-result)))
    np.testing.assert_allclose(reference, result, rtol=1e-3, atol=1e-3)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["train", "val", "predict", "video", "export"])
    p.add_argument("--out", type=Path, default=BASE/"trial")
    p.add_argument("--data", type=Path, default=BASE/"data.yaml")
    p.add_argument("--source", type=Path)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.out, args.data = args.out.resolve(), args.data.resolve()
    if args.size < 64 or args.size % 32 or min(args.epochs, args.batch) < 1 or not 0 <= args.conf <= 1:
        p.error("size 须为不小于 64 的 32 倍数，轮数和批次应为正，conf 在 [0,1]")
    if ultralytics.__version__ != "8.3.242":
        p.error("本实验按 ultralytics==8.3.242 的返回结构编写")
    if args.action == "video":
        return video()
    if args.action == "train":
        return train(args)
    path = args.out / "weights/best.pt"
    if not path.is_file():
        p.error(f"未找到 {path}，先训练或修正 --out")
    {"val": validate, "predict": predict, "export": export}[args.action](args, path)


if __name__ == "__main__":
    main()
```

## 排错、验收和端侧交接

|现象|按顺序检查|
|---|---|
|标签数量始终为零|确认 data.yaml 实际根路径、同名 txt、类别范围和归一化单位|
|显存不足|先减 batch，再减尺寸，记录是否改变目标像素与更新频率|
|训练后不出框|比对原始预训练基线、训练批次可视化、类别表、低分候选和错例|
|视频文件打不开|确认编码器可用与生成器已消费完毕，尝试本地可解码文件|
|导出结果不一致|核对是否同一 best、静态尺寸、eval、输出轴、是否内置 NMS，再分开检查坐标和分数|

交接内容包括 best.pt、best.onnx、类别表、数据版本、输入规格、填充策略、阈值、测试图与对应输出。Jetson 需按目标 JetPack 和 TensorRT 解析支持构建引擎。RK3588 需检查 RKNN 对该导出图的支持，必要时另做转换适配。ONNX Runtime 能跑通只覆盖其中一环。

### 总结与自测

1. 320 输入为何有 2100 个位置？如果改 640，输出有多少浮点数？
2. val 的 0.001、NMS 的 0.7、预测的 0.25 和 AP50 的 0.5 分别控制什么？
3. 视频结果里连续五帧出现同一个物体，能否当成五个独立目标？
4. 为什么 COCO8 上得到很高分也不能承诺自有场景的性能？

<details><summary>核对思路</summary>

40²+20²+10²=2100，640 输入的 80 类解码输出含 84×8400=705600 个浮点数。四个阈值依次用于收集验证候选、重复框抑制、输出展示和真值匹配。跨帧身份需要额外跟踪逻辑。COCO8 很小，且与预训练来源存在重叠风险。

</details>

[COCO8 数据说明](https://docs.ultralytics.com/datasets/detect/coco8/) · [固定版本训练器](https://github.com/ultralytics/ultralytics/blob/v8.3.242/ultralytics/engine/trainer.py) · [导出器](https://github.com/ultralytics/ultralytics/blob/v8.3.242/ultralytics/engine/exporter.py)

# Demo A 训练自己的图像分类模型

[上一节 · 02.04.07 数据集质量分析](<../02.04 模型评估/02.04.07 数据集质量分析.md>)　|　[本章导航](../README.md)　|　[下一节 · Demo B 训练自己的 YOLO 模型](<../02.05 实验项目/Demo B 训练自己的 YOLO 模型.md>)

**前置知识**　先读 [数据加载](<../02.01 PyTorch 基础/02.01.08 Dataset 与 DataLoader.md>)、[冻结与解冻](<../02.02 模型训练流程/02.02.05 冻结与解冻网络层.md>) 和 [模型恢复](<../02.02 模型训练流程/02.02.10 模型保存与恢复.md>)。本实验基础版只需要 PyTorch、torchvision、Pillow 与 Matplotlib，不需要联网下载数据。

## 学习目标与第一个可交付成果

给一张未参加训练的物体照片，程序能按训练时的类别顺序输出预测分数。你能指出每张图从哪来、为什么属于这一类、经过哪些变换、哪一步产生梯度、为什么选这一版权重。先用离线形状图学习工程流程，再换自己的对象。合成图的得分只说明这个练习任务的结果。

## 1　建立可以看懂的数据集

```text
experiments/demo_a/
  data.py          生成离线数据，定义预处理、数据集和加载器
  train.py         模型、训练、验证、曲线、恢复、预测和测试
runs/a/
  data/
    train/{circle,square}/    每类 80 张 PNG
    val/{circle,square}/      每类 20 张
    test/{circle,square}/     每类 20 张
  tiny/
    last.pt   best.pt   history.csv   curves.png
  transfer/                   预训练对照，单独保存
```

```bash
python3 experiments/demo_a/data.py
```

生成器让位置、亮度和大小随机变化，两种类别共用分布，避免所有圆形恰好都比方形亮。先各打开五张图，遮住文件夹名试着分类。想一想网络除了利用边角还可能利用什么，例如相同外接边长下方形面积更大。可以做一个相同前景面积的挑战集，看模型是否过度依赖亮像素数。

ImageFolder 是现成的 Dataset。它按目录名排序给 circle=0、square=1。每次访问返回一张变换后的图与一个整数标签。训练时以 0.5 概率水平翻转，然后转成张量，每通道用 (x−0.5)/0.5 把 [0,1] 映射到 [−1,1]。验证不随机翻转。批次为 16 时，每轮 160/16=10 次更新。验证 40 张分成 16、16、8，不能把三个批次的平均损失再直接平均。

## 2　先画出模型，再启动训练

```text
[B,3,64,64] → Conv3×3 + ReLU → [B,16,64,64] → 最大池化 → [B,16,32,32]
→ Conv3×3 + ReLU → [B,32,32,32] → 最大池化 → [B,32,16,16]
→ Conv3×3 + ReLU → [B,32,16,16] → 全局平均池化 → [B,32,1,1]
→ 展平 → [B,32] → Linear → [B,类别数]
```

卷积核在每个位置计算局部响应，ReLU 让网络能表示非线性关系。最大池化缩小分辨率、保留局部强响应。全局平均池化把每个通道在各处的响应浓缩成一个数字，减少末层参数并弱化位置依赖。代价是精确的位置关系容易丢失，因此分类头不能直接输出检测框。

第一次只跑三轮，用于练习保存和恢复。重新从头训练时换 --out，避免覆盖之前的数据。

```bash
python3 experiments/demo_a/train.py --epochs 3 --batch 16
python3 experiments/demo_a/train.py --resume --epochs 8
```

打开 history.csv，逐行查看 epoch、lr、train_loss、val_loss、train_accuracy、val_accuracy。第二条命令把累计目标设成八轮，会在原有三轮后继续五轮。若已到目标轮数，换更大的总轮数。last 包含优化器、调度器、CPU 和当前 CUDA 随机状态、历史曲线、类别顺序。恢复时先重建相同对象再加载状态。本例使用单进程数据读取并在轮末保存，没有记录半个 batch 的进度。同一目录若原始文件内容被改动，脚本不能靠目录名识别，请另建数据版本。

## 3　读懂曲线，再选择权重

对均匀猜测的两类模型，交叉熵基线约为 ln2=0.693。随机初始化第一轮不必恰好等于它。先比较连续几轮的趋势，再看验证分数。曲线保存在 runs/a/tiny/curves.png。左图展示损失，右图展示正确比例。训练阶段第一个批次和最后一个批次使用不同权重，验证则统一使用轮末权重。

- 两条 loss 都在下降，验证正确数提高，说明至少在当前划分上有进步。
- 若训练准确率接近满分但验证停滞，取出固定的验证错图，按物体大小和位置分组。先看小图是否总错，再考虑改变结构。
- 若长期接近随机，尝试只保留少量练习图、暂时去掉随机翻转，看能否过拟合。检查标签、输出类别数、学习率和分类层权重差。

best 按最低验证损失即时保存。用单图预测确认名字与输出列对齐。最终方案确定以后才执行 --test，避免测试集参与选型。

```bash
python3 experiments/demo_a/train.py --image runs/a/data/val/circle/000.png
python3 experiments/demo_a/train.py --test
```

## 4　换成真实图像与预训练骨干

在自己的目录内建立 train、val、test，每份包含完全同名的类别子目录。按工件、拍摄日或视频分组后再放图。每张图只属于一个互斥类别，先用 RGB 的 jpg 或 png。方向决定类别时移除随机翻转。不要对真实数据目录运行生成器。

```bash
python3 experiments/demo_a/train.py --arch resnet18 --out runs/a/transfer --epochs 6 --batch 8
python3 experiments/demo_a/train.py --out runs/a/transfer --image runs/a/data/val/square/000.png
# 已准备好自有图片后，路径替换成你的实际目录
python3 experiments/demo_a/train.py --root ./my_images --out runs/a/own --arch resnet18 --epochs 10
```

ResNet18 首次优先读 runs/resnet18-f37072fd.pth，缺失时由 torchvision 下载官方权重。第一轮只训练 fc，从第二轮开始用较小 lr 训练 layer4。骨干的 BN 仍采用原运行统计量；eval 不会关闭梯度。两个参数组提前登记，避免解冻后优化器找不到新参数。预训练的 resize 和中心裁剪可能丢掉边缘工件，要先查看变换后的图。Tiny 与 ResNet18 输入尺寸不同，直接对比反映的是完整方案差异。若要只验证预训练收益，另做同结构、同输入、同训练计划的随机初始化对照。

## 完整项目源码

以下文件已在仓库中。复制到其他 Linux 目录时，保留同一项目下文件的相对位置。命令从 [02 根目录](../README.md) 运行。

文件 [`experiments/demo_a/data.py`](../experiments/demo_a/data.py)

```python
"""可选的离线练习图。真实数据可直接复用 loaders。"""
import argparse
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights


def create(root: Path, seed: int = 42) -> None:
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} 非空，请复用已有数据或换一个目录")
    rng = random.Random(seed)
    for split, n in (("train", 80), ("val", 20), ("test", 20)):
        for label in ("circle", "square"):
            folder = root / split / label
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                # 位置、大小、亮度都变化，不让颜色直接透露类别
                bg = rng.randrange(10, 70)
                img = Image.new("RGB", (64, 64), (bg, bg, bg))
                pen = ImageDraw.Draw(img)
                side = rng.randint(24, 44)
                x, y = [rng.randint(2, 61-side) for _ in range(2)]
                draw = pen.ellipse if label == "circle" else pen.rectangle
                draw((x, y, x+side, y+side), fill=tuple(rng.randint(165, 255) for _ in range(3)))
                img.save(folder / f"{i:03}.png")
        print(split, n*2, "张", root / split)


def transform(arch: str, train: bool = False):
    fixed = (ResNet18_Weights.IMAGENET1K_V1.transforms() if arch == "resnet18"
             else T.Compose([T.Resize((64, 64)), T.ToTensor(),
                             T.Normalize([0.5]*3, [0.5]*3)]))
    return T.Compose([T.RandomHorizontalFlip(), fixed]) if train else fixed


def loaders(root: Path, arch: str, batch: int, gpu: bool) -> tuple:
    datasets = [ImageFolder(root / s, transform(arch, s == "train")) for s in ("train", "val")]
    if datasets[0].class_to_idx != datasets[1].class_to_idx or len(datasets[0].classes) < 2:
        raise ValueError("train 和 val 需要至少两个类别，且类别目录相同")
    batches = [DataLoader(ds, batch_size=batch, shuffle=i == 0, num_workers=0,
                          pin_memory=gpu) for i, ds in enumerate(datasets)]
    return *batches, datasets[0].classes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs/a/data"))
    create(parser.parse_args().root)
```

文件 [`experiments/demo_a/train.py`](../experiments/demo_a/train.py)

```python
"""分类训练、轮末续训与单图预测，所有路径以 02 为起点。"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from PIL import Image

from data import loaders, transform

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def model_for(arch: str, classes: int, pretrained: bool = False) -> nn.Module:
    if arch == "tiny":
        return nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, classes))
    local = Path("runs/resnet18-f37072fd.pth")
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained and not local.exists() else None
    net = resnet18(weights=weights)
    if pretrained and local.exists():
        net.load_state_dict(torch.load(local, weights_only=True, map_location="cpu"))
    net.fc = nn.Linear(net.fc.in_features, classes)
    return net


def epoch_pass(net: nn.Module, loader: DataLoader, optimizer=None, frozen=False) -> tuple:
    train = optimizer is not None
    net.train(train)
    if train and frozen:
        net.eval()  # 固定骨干 BN，保留头部梯度
        net.fc.train()
    total = hits = 0
    loss_sum = 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            z = net(x)
            loss = nn.functional.cross_entropy(z, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("损失非有限，请检查输入与学习率")
            if train:
                loss.backward()
                optimizer.step()
            total += len(y)
            hits += (z.argmax(1) == y).sum().item()
            loss_sum += loss.item() * len(y)
    return loss_sum / total, hits / total


def plot(rows: list, out: Path) -> None:
    with (out / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for key, ax in zip(("loss", "accuracy"), axes):
        for split in ("train", "val"):
            ax.plot([r["epoch"] for r in rows], [r[f"{split}_{key}"] for r in rows],
                    ".-", label=split)
        ax.set(xlabel="Epoch", ylabel=key)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=150)
    plt.close(fig)


def save(obj: dict, file: Path) -> None:
    tmp = file.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(file)


def train(args) -> None:
    torch.manual_seed(42)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    last = out / "last.pt"
    if not args.resume and (last.exists() or (out / "best.pt").exists()):
        raise FileExistsError("此目录已有训练，请加 --resume 或改用新的 --out")
    ck = torch.load(last, weights_only=True, map_location="cpu") if args.resume else None
    arch = ck["arch"] if ck else args.arch
    batch = ck["batch"] if ck else args.batch
    train_dl, val_dl, names = loaders(args.root, arch, batch, DEVICE.type == "cuda")
    if ck and (names != ck["classes"] or str(args.root.resolve()) != ck["root"]):
        raise ValueError("续训数据根目录或类别顺序不一致")
    model = model_for(arch, len(names), pretrained=ck is None).to(DEVICE)
    if arch == "resnet18":
        model.requires_grad_(False)
        model.fc.requires_grad_(True)
        # 预先登记两个参数组，第二轮才让 layer4 产生梯度
        groups = [{"params": model.fc.parameters(), "lr": 1e-3},
                  {"params": model.layer4.parameters(), "lr": 1e-4}]
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
    best, start, rows = float("inf"), 0, []
    if ck:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sch.load_state_dict(ck["sch"])
        start, best, rows = ck["next_epoch"], ck["best"], ck["rows"]
        torch.set_rng_state(ck["rng"])
        if DEVICE.type == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"])
    if start >= args.epochs:
        raise ValueError("--epochs 需大于已完成轮数，它指总轮数")
    print("设备、结构、类别", DEVICE, arch, names)
    for epoch in range(start, args.epochs):
        if arch == "resnet18":
            model.layer4.requires_grad_(epoch >= 1)
        tl, ta = epoch_pass(model, train_dl, opt, frozen=arch == "resnet18")
        vl, va = epoch_pass(model, val_dl)
        rows.append(dict(epoch=epoch+1, lr=opt.param_groups[0]["lr"],
                         train_loss=tl, val_loss=vl, train_accuracy=ta, val_accuracy=va))
        print(rows[-1])
        sch.step()
        state = dict(arch=arch, classes=names, model=model.state_dict(), next_epoch=epoch+1)
        if vl < best:
            best = vl
            save(state, out / "best.pt")
        save(dict(**state, root=str(args.root.resolve()), batch=batch, best=best, rows=rows,
                  opt=opt.state_dict(), sch=sch.state_dict(), rng=torch.get_rng_state(),
                  cuda_rng=torch.cuda.get_rng_state() if DEVICE.type == "cuda" else None), last)
        plot(rows, out)


@torch.inference_mode()
def evaluate(args) -> None:
    ck = torch.load(args.out / "best.pt", weights_only=True, map_location="cpu")
    arch, classes = ck["arch"], ck["classes"]
    net = model_for(arch, len(classes)).to(DEVICE).eval()
    net.load_state_dict(ck["model"])
    if args.image:
        with Image.open(args.image) as im:
            x = transform(arch)(im.convert("RGB")).unsqueeze(0).to(DEVICE)
        prob = net(x).softmax(1)[0]
        print("预测", classes[int(prob.argmax())], "分数", dict(zip(classes, prob.tolist())))
    else:
        ds = ImageFolder(args.root / "test", transform(arch))
        if ds.classes != classes:
            raise ValueError("测试类别与训练类别不同")
        print("测试损失、准确率", epoch_pass(net, DataLoader(ds, args.batch)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("runs/a/data"))
    p.add_argument("--out", type=Path, default=Path("runs/a/tiny"))
    p.add_argument("--arch", choices=["tiny", "resnet18"], default="tiny")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--image", type=Path)
    mode.add_argument("--test", action="store_true")
    args = p.parse_args()
    if args.epochs < 1 or args.batch < 1:
        p.error("epochs 和 batch 必须为正数")
    try:
        evaluate(args) if args.image or args.test else train(args)
    except (OSError, ValueError) as exc:
        p.error(str(exc))
```

## 验收、排错与 Edge AI 延伸

能从任意一轮的 CSV 找到验证损失最小行，并解释 best.pt 内的 next_epoch；能中断后继续追加曲线；能将一张验证图分别送入批量路径与单图路径，比较最高分索引。不要把单张猜对当成模型可靠性证据。

若提示目录非空，复用已经生成的数据即可。若训练准确、推理全错，先核对是否加载同一 --out、RGB 顺序及类别列表。打开数据目录检查有没有隐藏的类别子目录。显存不足时先尝试 batch=4，恢复旧任务会沿用保存的 batch，需改变批次时另起一组并记录差异。

交给板端的输入约定取决于 arch。Tiny 使用 64×64 和均值方差 0.5，ResNet18 使用其官方推理变换。单张推理的 softmax 分数之和应约等于 1，但分数高并不能证明概率已经校准。记录预处理结果与 logits，作为第 03 章数值对照。

### 总结与自测

1. 若把池化后特征直接展平，分类头输入维度会变成多少？参数会增加多少？
2. 为什么恢复时先创建调度器再读取保存的状态？哪些事件会消耗随机数？
3. 对同一份数据比较仅训练 fc 与解冻 layer4，至少记录哪四项指标？
4. 如果 40 张验证图里多猜对 1 张，准确率改变几个百分点？

<details><summary>核对思路</summary>

最后一次卷积输出 32×16×16，直接展平得 8192 维。两类头从 66 个参数增到 16386 个。重建对象及初始化会改变状态，先构造后加载；随机翻转、打乱与初始化都会消耗随机数。至少记录验证损失、准确率、训练时间、峰值内存和相同数据划分。1/40 为 2.5 个百分点。

</details>

[官方迁移学习教程](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html) · [ImageFolder](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.ImageFolder.html)

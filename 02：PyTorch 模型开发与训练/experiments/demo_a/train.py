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

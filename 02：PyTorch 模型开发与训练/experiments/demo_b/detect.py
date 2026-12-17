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

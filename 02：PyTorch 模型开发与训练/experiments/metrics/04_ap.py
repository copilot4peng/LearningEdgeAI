import numpy as np
import torch
from torchvision.ops import box_iou

# 元组为图号、类别、角点。预测最后一项为分数
gt = [("a", 0, [0, 0, 10, 10]), ("b", 0, [0, 0, 10, 10]),
      ("b", 1, [20, 20, 30, 30])]
pred = [(*gt[0], .95), ("a", 0, [0, 0, 9, 10], .85),
        ("b", 0, [0, 0, 6, 10], .60), ("c", 0, [0, 0, 5, 5], .30),
        (*gt[2], .75)]


def ap(cls: int, threshold: float) -> float:
    available = {i for i, (_, c, _) in enumerate(gt) if c == cls}
    n = len(available)
    if not n:
        return float("nan")
    hits = []
    for image, c, box, score in sorted(pred, key=lambda row: -row[-1]):
        if c != cls:
            continue
        candidates = [i for i in sorted(available) if gt[i][0] == image]
        ok = False
        if candidates:
            ious = box_iou(torch.Tensor([box]), torch.Tensor([gt[i][2] for i in candidates]))[0]
            j = int(ious.argmax())
            if ious[j].item() >= threshold:
                available.remove(candidates[j])  # 禁止重复命中
                ok = True
        hits.append(ok)
    tp = np.cumsum(hits)
    p, r = tp / np.arange(1, len(hits)+1), tp / n
    return float(np.mean([p[r >= t].max(initial=0.) for t in np.linspace(0, 1, 101)]))


table = np.array([[ap(c, i/100) for i in range(50, 96, 5)] for c in (0, 1)])
print("各类 AP", table.round(3))
print("mAP50、mAP50-95", table[:, 0].mean(), table.mean())

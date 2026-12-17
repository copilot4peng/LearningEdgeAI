import csv
from pathlib import Path
import torch
from torchvision.ops import box_iou

gt = torch.tensor([[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]]).float()
labels = [0, 1, 0]
preds = [(.99, 0, [0, 0, 10, 10]), (.9, 0, [1, 0, 10, 10]),
         (.8, 0, [20, 0, 30, 10]), (.7, 0, [45, 0, 55, 10]),
         (.6, 1, [70, 0, 80, 10])]
used = set()
path = Path("runs/metrics/errors.csv")
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("w", newline="", encoding="utf8") as f:
    wr = csv.writer(f)
    wr.writerow(["score", "class", "nearest_gt", "iou", "diagnosis"])
    for score, c, box in sorted(preds, reverse=True):
        iou = box_iou(torch.Tensor([box]), gt)[0].tolist()
        same = [i for i, label in enumerate(labels) if label == c]
        valid = [i for i in same if i not in used and iou[i] >= .5]
        j = max(range(len(gt)), key=iou.__getitem__)
        if valid:
            j = max(valid, key=iou.__getitem__)
            used.add(j)
            reason = "命中"
        elif any(iou[i] >= .5 for i in same):
            reason = "重复"
        elif iou[j] >= .5:
            reason = "错类"
        elif any(iou[i] >= .1 for i in same):
            reason = "定位"
        else:
            reason = "背景"
        wr.writerow([score, c, j, iou[j], reason])
        print(score, reason)
    for j in sorted(set(range(len(gt))) - used):
        wr.writerow(["", labels[j], j, "", "漏检"])
        print("漏检真值", j)

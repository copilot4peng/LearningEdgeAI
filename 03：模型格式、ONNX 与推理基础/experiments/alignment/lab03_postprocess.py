import numpy as np


def iou(a, b):
    wh = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2]))
    inter = np.prod(wh)
    union = np.prod(a[2:]-a[:2]) + np.prod(b[2:]-b[:2]) - inter
    return inter / union if union > 0 else 0.


def decode(rows, conf=0.5, nms=0.5):
    xy, half = rows[:, :2], rows[:, 2:4]/2
    boxes = np.concatenate((xy-half, xy+half), axis=1)
    scores = rows[:, 4:].max(1)
    classes = rows[:, 4:].argmax(1)
    keep = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < conf:
            continue
        if any(classes[j] == classes[i] and iou(boxes[i], boxes[j]) > nms for j in keep):
            continue
        keep.append(int(i))
    restored = (boxes[keep]-[0, 140, 0, 140])/0.5
    return keep, np.clip(restored, 0, [1280, 720, 1280, 720])


rows = np.array([[320, 320, 100, 80, .90, .05],
                 [322, 320, 100, 80, .85, .02],
                 [320, 320, 100, 80, .01, .80],
                 [500, 300,  30, 30, .49999, .10]], np.float32)
for score in (.49999, .50001):
    rows[3, 4] = score
    indices, boxes = decode(rows)
    print("最后候选得分", score, "保留原编号", indices, "还原框", boxes.tolist())

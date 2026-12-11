# Demo C：YOLO 图片检测

## 实验目标

- 用 Ultralytics YOLOv8 对本地图片做目标检测推理。
- 理解模型加载、前处理、推理、后处理、结果可视化的完整流程。
- 能手动解析 YOLO 输出并用 OpenCV 绘制检测框，不依赖 Ultralytics 的封装可视化。

## 交付标准

- [ ] 能用 `model.predict()` 高层 API 完成一次推理并保存结果图
- [ ] 能手动解析 `Results` 对象，打印每个检测框的坐标、置信度、类别名
- [ ] 能用 OpenCV 自行绘制检测框（不调用 `.plot()`）
- [ ] 对比两种方法的输出结果一致

## 环境准备

```bash
pip install ultralytics opencv-python-headless
```

首次运行时会自动下载 YOLOv8n 权重（约 6MB）。

## 方法一：Ultralytics 高层 API

```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')   # 自动下载 nano 模型

# 对单张图片推理
results = model.predict(
    source='bus.jpg',        # 也可以是 URL、文件夹路径、numpy array
    conf=0.25,               # 置信度阈值
    iou=0.45,                # NMS IoU 阈值
    imgsz=640,               # 输入尺寸
    save=True,               # 保存带框的结果图
    project='runs/detect',   # 保存目录
    name='exp'
)
print(f"检测到 {len(results[0].boxes)} 个目标")
```

## 方法二：手动解析 Results 对象

```python
from ultralytics import YOLO
import cv2

model = YOLO('yolov8n.pt')
results = model.predict('bus.jpg', conf=0.25, iou=0.45, verbose=False)

result = results[0]
print(f"图片尺寸: {result.orig_shape}")     # 原图 (H, W)
print(f"推理设备: {result.speed}")           # 各阶段耗时

# 解析检测框
boxes = result.boxes
for i in range(len(boxes)):
    # xyxy 格式，像素坐标（相对原图）
    x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)
    conf = float(boxes.conf[i])
    cls  = int(boxes.cls[i])
    name = model.names[cls]

    print(f"  [{i}] {name:12s} conf={conf:.3f}  box=({x1},{y1},{x2},{y2})")
```

## 方法三：OpenCV 手动绘图

```python
import cv2
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
results = model.predict('bus.jpg', conf=0.25, iou=0.45, verbose=False)

img = cv2.imread('bus.jpg')
result = results[0]
boxes = result.boxes

# 颜色调色板（每个类别一个颜色）
import random
random.seed(42)
colors = {cls: (random.randint(50,255), random.randint(50,255),
                random.randint(50,255))
          for cls in model.names}

for i in range(len(boxes)):
    x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(int)
    conf = float(boxes.conf[i])
    cls  = int(boxes.cls[i])
    name = model.names[cls]
    color = colors[cls]

    # 画框
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness=2)

    # 画标签背景
    label = f'{name} {conf:.2f}'
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw, y1), color, -1)

    # 写文字
    cv2.putText(img, label, (x1, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                lineType=cv2.LINE_AA)

cv2.imwrite('result_manual.jpg', img)
print("保存至 result_manual.jpg")
```

## 批量图片推理

```python
import os
from pathlib import Path

model = YOLO('yolov8n.pt')

# 推理整个目录
img_dir = 'test_images/'
results = model.predict(img_dir, conf=0.25, stream=True)  # stream=True 节省内存

for r in results:
    stem = Path(r.path).stem
    print(f"{stem}: {len(r.boxes)} 个目标")
    out_img = r.orig_img.copy()
    # ... 绘图逻辑同上
    cv2.imwrite(f'output/{stem}_det.jpg', out_img)
```

## 性能分析

```python
import time
from ultralytics import YOLO
import torch

model = YOLO('yolov8n.pt')

# 预热（消除第一次推理的初始化延迟）
dummy = torch.zeros(1, 3, 640, 640)
for _ in range(3):
    model.predict(dummy, verbose=False)

# 计时
N = 100
start = time.perf_counter()
for _ in range(N):
    model.predict('bus.jpg', conf=0.25, verbose=False)
elapsed = time.perf_counter() - start

print(f"平均推理时间: {elapsed/N*1000:.1f} ms/帧")
print(f"理论 FPS: {N/elapsed:.1f}")
```

## 预期输出示例

```
图片尺寸: (1080, 810)
推理设备: {'preprocess': 1.2, 'inference': 4.3, 'postprocess': 1.1} ms

  [0] person        conf=0.934  box=(31,228,207,760)
  [1] person        conf=0.886  box=(209,241,365,751)
  [2] bus           conf=0.878  box=(21,32,795,756)
  [3] person        conf=0.814  box=(671,178,810,732)

平均推理时间: 6.6 ms/帧
理论 FPS: 151.5
```

## 进阶挑战

1. 换用 `yolov8s.pt`（small）和 `yolov8m.pt`（medium），比较三个模型在同一张图上的检测结果和推理速度；
2. 把推理结果导出为 COCO JSON 格式，计算在小型自建数据集上的 mAP；
3. 用 `model.export(format='onnx')` 导出 ONNX 格式，用 `onnxruntime` 推理，对比与 PyTorch 推理的框坐标误差。

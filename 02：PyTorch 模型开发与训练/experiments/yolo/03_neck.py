from ultralytics import YOLO
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

net = YOLO("yolov8n.yaml").model.to(device).eval()  # 只读结构，权重随机

cache = {}
x = torch.zeros(1, 3, 640, 640, device=device)
with torch.inference_mode():
    for i, layer in enumerate(net.model[:22]):
        route = layer.f  # 本版本 YAML 解析后的来源索引
        if isinstance(route, list):
            values = [x if k == -1 else cache[k] for k in route]
            print(i, route, "拼接前", [tuple(v.shape) for v in values])
        else:
            values = x if route == -1 else cache[route]
        x = layer(values)
        cache[i] = x
        if isinstance(route, list):
            print("拼接后", tuple(x.shape))
print("送到检测头", [tuple(cache[i].shape) for i in (15, 18, 21)])

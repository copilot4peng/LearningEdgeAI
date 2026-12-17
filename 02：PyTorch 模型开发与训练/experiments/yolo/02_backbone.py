from ultralytics import YOLO
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

net = YOLO("yolov8n.yaml").model.to(device).eval()  # 只读结构，权重随机

x = torch.zeros(1, 3, 320, 320, device=device)
x[:, :, :, 160:] = 1  # 制造一条竖边
with torch.inference_mode():
    for i, layer in enumerate(net.model[:10]):
        x = layer(x)  # 仅 0 到 9 可以这样顺序走
        print(i, type(layer).__name__, tuple(x.shape), "元素", x.numel())
print("C2f 内部重复", len(net.model[4].m))
print("池化", net.model[9].m)

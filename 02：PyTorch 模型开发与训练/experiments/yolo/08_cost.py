from ultralytics import YOLO
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

net = YOLO("yolov8n.yaml").model.to(device).eval()  # 只读结构，权重随机

counts = []


def measure(m, inputs, output):
    # weight 已反映 groups，每个输出元素会用到一行权重
    counts.append(output.numel() * m.weight[0].numel())


hooks = [m.register_forward_hook(measure) for m in net.modules()
         if isinstance(m, torch.nn.Conv2d)]
with torch.inference_mode():
    net(torch.zeros(1, 3, 640, 640, device=device))
for h in hooks:
    h.remove()
print("总参数", sum(p.numel() for p in net.parameters()))
print("参数 MiB", sum(p.numel()*p.element_size() for p in net.parameters())/2**20)
print("首层 MAC", counts[0], "仅卷积 GFLOPs", 2*sum(counts)/1e9)

from ultralytics import YOLO
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

net = YOLO("yolov8n.yaml").model.to(device).eval()  # 只读结构，权重随机

handles = []
for i in (4, 6, 9, 15, 18, 21):
    def show(module, args, out, index=i):
        print("模块", index, module.__class__.__name__, tuple(out.shape))
    handles.append(net.model[i].register_forward_hook(show))
with torch.inference_mode():
    decoded, raw = net(torch.zeros(1, 3, 640, 640, device=device))
for handle in handles:
    handle.remove()
print("步幅", net.stride.tolist(), "解码", decoded.shape)
print("各尺度原始输出", [tuple(t.shape) for t in raw])

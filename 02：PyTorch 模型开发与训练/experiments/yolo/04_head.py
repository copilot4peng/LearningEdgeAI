from torchvision.ops import batched_nms
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

point = torch.tensor([10.5, 6.5], device=device)
dist = torch.tensor([2., 1., 3., 2.], device=device)
box = torch.cat((point-dist[:2], point+dist[2:])) * 8
boxes = torch.stack([box, box+1, box.clone()])
scores = torch.tensor([0.90, 0.80, 0.70], device=device)
classes = torch.tensor([0, 0, 1], device=device)
print("角点", box.tolist())
print("分类抑制", batched_nms(boxes, scores, classes, 0.5).tolist())
print("跨类抑制", batched_nms(boxes, scores, torch.zeros_like(classes), 0.5).tolist())

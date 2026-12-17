from torchvision.ops import box_iou, generalized_box_iou, complete_box_iou
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

a = torch.tensor([[0., 0., 4., 4.]], device=device)
b = torch.tensor([[2., 0., 6., 4.], [8., 0., 12., 4.]], device=device)
for measure in (box_iou, generalized_box_iou, complete_box_iou):
    print(measure.__name__, measure(a, b).tolist())
logits = torch.zeros(16, device=device, requires_grad=True)
logp = logits.log_softmax(0)
dfl = -0.75 * logp[2] - 0.25 * logp[3]  # 只研究一条边
dfl.backward()
print("初始损失", dfl.item(), "前五桶梯度", logits.grad[:5].tolist())
s = torch.tensor([0.9, 0.6])
u = torch.tensor([0.4, 0.8])
print("对齐分数", (s.sqrt() * u.pow(6)).tolist())

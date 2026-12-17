import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

w = torch.tensor(2., device=device, requires_grad=True)
for i in range(2):
    y = 3 * w
    y.retain_grad()  # 本次中间节点也保留梯度
    loss = (y - 5).square()
    loss.backward()
    print("轮次", i, "损失", loss.item(), "dy", y.grad.item(), "dw", w.grad.item())
with torch.no_grad():
    w -= 0.05 * w.grad / 2  # 两个等大微批取平均
w.grad = None
print("新参数与损失", w.item(), ((3 * w - 5) ** 2).item())

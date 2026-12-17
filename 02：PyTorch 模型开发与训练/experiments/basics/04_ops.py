import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

x = torch.tensor([[1., 2.], [3., 4.]], device=device)
w = torch.tensor([[1., 0.], [0., 1.], [1., -1.]], device=device)
b = torch.tensor([0., 1., 2.], device=device)
z = x @ w.T + b
print("分数", z.tolist(), "类别", z.argmax(1).tolist())
print("各行概率和", z.softmax(1).sum(1).tolist())
y = x[:, 0]
print("错误与正确形状", (x[:, :1] - y).shape, (x[:, :1] - y[:, None]).shape)
assert torch.equal(z, torch.nn.functional.linear(x, w, b))  # 与框架交叉核对

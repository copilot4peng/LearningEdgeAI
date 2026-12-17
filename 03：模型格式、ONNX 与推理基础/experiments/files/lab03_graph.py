import torch
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"
w = nn.Parameter(torch.tensor([[1., -1.], [2., 1.]], device=device))
x = torch.tensor([[2., 1.], [-1., 3.]], device=device)


def forward(x):
    a = torch.relu(x @ w)
    return a @ w + x  # 权重第二次参与乘法，x 还参与跳连


y = forward(x)
print("参数元素", w.numel(), "输出", y.tolist(), "反向节点", type(y.grad_fn).__name__)
y.sum().backward()
print("合并梯度", w.grad.tolist())
with torch.inference_mode():
    inference = forward(x)
    print("推理反向节点", inference.grad_fn)
    torch.testing.assert_close(y, inference)

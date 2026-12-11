# Demo A：手写简单神经网络

## 实验目标

- 不依赖任何深度学习框架，用 NumPy 从零实现一个两层全连接网络。
- 完整走通前向传播 → 损失计算 → 反向传播 → 参数更新的全流程。
- 验证手写代码与 PyTorch 在同等参数下的输出误差 < 1e-5。

## 交付标准

- [ ] 能正确输出每个 epoch 的 loss，loss 应单调下降（至少 100 epoch 内）
- [ ] 在 XOR 数据集上最终准确率 ≥ 90%
- [ ] 与 PyTorch 等价网络的前向传播误差 < 1e-5

## 数据集

XOR 问题：4 个样本，2 维输入，1 维输出（二分类）。

```python
import numpy as np

X = np.array([[0,0], [0,1], [1,0], [1,1]], dtype=np.float64)  # (4, 2)
y = np.array([[0],   [1],   [1],   [0]],   dtype=np.float64)  # (4, 1)
```

## 实现步骤

### Step 1：初始化参数

```python
np.random.seed(42)

# 网络结构：2 → 4 → 1
W1 = np.random.randn(2, 4) * 0.1    # (2, 4)
b1 = np.zeros((1, 4))                # (1, 4)
W2 = np.random.randn(4, 1) * 0.1    # (4, 1)
b2 = np.zeros((1, 1))                # (1, 1)
```

### Step 2：激活函数

```python
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def sigmoid_backward(a):
    """sigmoid 的导数 = a*(1-a)"""
    return a * (1 - a)

def relu(z):
    return np.maximum(0, z)

def relu_backward(z):
    return (z > 0).astype(float)
```

### Step 3：前向传播

```python
def forward(X, W1, b1, W2, b2):
    Z1 = X @ W1 + b1       # (N, 4)
    A1 = sigmoid(Z1)        # (N, 4)
    Z2 = A1 @ W2 + b2      # (N, 1)
    A2 = sigmoid(Z2)        # (N, 1)
    cache = (X, Z1, A1, Z2, A2)
    return A2, cache
```

### Step 4：损失函数（Binary Cross Entropy）

```python
def compute_loss(A2, y):
    N = y.shape[0]
    eps = 1e-9   # 防止 log(0)
    loss = -np.mean(y * np.log(A2 + eps) + (1 - y) * np.log(1 - A2 + eps))
    return loss
```

### Step 5：反向传播

```python
def backward(cache, y, W1, W2):
    X, Z1, A1, Z2, A2 = cache
    N = y.shape[0]

    # 输出层梯度
    dZ2 = (A2 - y) * sigmoid_backward(Z2)   # (N, 1)
    dW2 = A1.T @ dZ2 / N                    # (4, 1)
    db2 = dZ2.mean(axis=0, keepdims=True)   # (1, 1)

    # 隐藏层梯度（链式法则）
    dA1 = dZ2 @ W2.T                        # (N, 4)
    dZ1 = dA1 * sigmoid_backward(Z1)        # (N, 4)
    dW1 = X.T @ dZ1 / N                     # (2, 4)
    db1 = dZ1.mean(axis=0, keepdims=True)   # (1, 4)

    return dW1, db1, dW2, db2
```

### Step 6：训练循环

```python
lr = 0.5

for epoch in range(5000):
    A2, cache = forward(X, W1, b1, W2, b2)
    loss = compute_loss(A2, y)
    dW1, db1, dW2, db2 = backward(cache, y, W1, W2)

    # 参数更新（梯度下降）
    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

    if epoch % 500 == 0:
        preds = (A2 > 0.5).astype(int)
        acc = (preds == y).mean()
        print(f"Epoch {epoch:4d}: loss={loss:.4f}, acc={acc:.2f}")
```

### Step 7：验证与 PyTorch 对比

```python
import torch
import torch.nn as nn

# 用相同初始参数初始化 PyTorch 网络
model = nn.Sequential(nn.Linear(2, 4), nn.Sigmoid(),
                      nn.Linear(4, 1), nn.Sigmoid())

with torch.no_grad():
    model[0].weight.data = torch.tensor(W1.T).float()
    model[0].bias.data   = torch.tensor(b1[0]).float()
    model[2].weight.data = torch.tensor(W2.T).float()
    model[2].bias.data   = torch.tensor(b2[0]).float()

x_pt = torch.tensor(X).float()
pt_out = model(x_pt).detach().numpy()
np_out, _ = forward(X, W1, b1, W2, b2)

max_diff = np.abs(pt_out - np_out).max()
print(f"与 PyTorch 输出最大误差: {max_diff:.2e}")
assert max_diff < 1e-5, "误差超标，请检查权重初始化"
```

## 预期输出

```
Epoch    0: loss=0.6931, acc=0.50
Epoch  500: loss=0.6918, acc=0.50
Epoch 1000: loss=0.6762, acc=0.50
Epoch 1500: loss=0.5231, acc=0.75
Epoch 2000: loss=0.2104, acc=1.00
...
Epoch 4500: loss=0.0312, acc=1.00
与 PyTorch 输出最大误差: 1.23e-07
```

## 常见问题

**Q：loss 不下降怎么办？**
检查 sigmoid_backward 是否传入了 Z 而不是 A；检查链式法则中矩阵乘法的维度顺序（`A1.T @ dZ2` 而不是 `dZ2 @ A1.T`）。

**Q：XOR 准确率一直 50%？**
可能卡在鞍点。尝试调整随机种子、增大学习率（0.5→1.0）或增加隐藏层神经元数量（4→8）。

**Q：与 PyTorch 误差为 NaN？**
检查 sigmoid 分母是否有零，或 log 参数是否为负。加入 eps=1e-9 防止数值不稳定。

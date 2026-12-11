# Demo B：图像分类

## 实验目标

- 用 PyTorch 在 CIFAR-10 数据集上训练一个卷积神经网络。
- 完整实现数据加载、模型定义、训练循环、验证评估、权重保存。
- 在 RTX 3090 上 10 个 epoch 内达到验证集准确率 ≥ 70%。

## 交付标准

- [ ] 训练集 loss 单调下降
- [ ] 验证集准确率第 10 epoch ≥ 70%
- [ ] 保存 `best.pt` 权重，可重新加载推理
- [ ] 对任意一张图片做单张推理，输出类别名和置信度

## 环境要求

```bash
pip install torch torchvision
```

## 数据集

CIFAR-10：10 类（飞机、汽车、鸟、猫、鹿、狗、青蛙、马、船、卡车），每类 5000 张训练图 + 1000 张测试图，图像尺寸 32×32。

```python
import torch
import torchvision
import torchvision.transforms as T

CLASSES = ['airplane','automobile','bird','cat','deer',
           'dog','frog','horse','ship','truck']

train_transform = T.Compose([
    T.RandomCrop(32, padding=4),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize(mean=[0.4914, 0.4822, 0.4465],
                std=[0.2023, 0.1994, 0.2010])
])

val_transform = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.4914, 0.4822, 0.4465],
                std=[0.2023, 0.1994, 0.2010])
])

train_set = torchvision.datasets.CIFAR10(root='./data', train=True,
                                          download=True, transform=train_transform)
val_set   = torchvision.datasets.CIFAR10(root='./data', train=False,
                                          download=True, transform=val_transform)

train_loader = torch.utils.data.DataLoader(train_set, batch_size=128,
                                            shuffle=True, num_workers=4)
val_loader   = torch.utils.data.DataLoader(val_set, batch_size=256,
                                            shuffle=False, num_workers=4)
```

## 模型定义

```python
import torch.nn as nn

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),              # 32×32 → 16×16
            nn.Dropout(0.25),
            # Block 2
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),              # 16×16 → 8×8
            nn.Dropout(0.25),
            # Block 3
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),              # 8×8 → 4×4
            nn.Dropout(0.25),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),   # 4×4 → 1×1
            nn.Flatten(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))
```

## 训练循环

```python
import torch.optim as optim

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

model = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

best_acc = 0.0

for epoch in range(1, 11):
    # 训练阶段
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        correct += logits.argmax(1).eq(y).sum().item()
        total += x.size(0)
    train_loss = total_loss / total
    train_acc  = correct / total

    # 验证阶段
    model.eval()
    val_correct, val_total = 0, 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            val_correct += model(x).argmax(1).eq(y).sum().item()
            val_total += x.size(0)
    val_acc = val_correct / val_total

    scheduler.step()

    # 保存最优权重
    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(model.state_dict(), 'best.pt')

    print(f"Epoch {epoch:2d}/10 | "
          f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
          f"val_acc={val_acc:.3f} {'← best' if val_acc == best_acc else ''}")

print(f"\n最佳验证准确率: {best_acc:.3f}")
```

## 单张推理

```python
from PIL import Image

def predict_single(img_path, model_path='best.pt'):
    model = SimpleCNN()
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()

    transform = T.Compose([
        T.Resize(32),
        T.CenterCrop(32),
        T.ToTensor(),
        T.Normalize(mean=[0.4914, 0.4822, 0.4465],
                    std=[0.2023, 0.1994, 0.2010])
    ])

    img = Image.open(img_path).convert('RGB')
    tensor = transform(img).unsqueeze(0)   # (1, 3, 32, 32)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        top1_prob, top1_cls = probs.max(dim=1)

    cls_name = CLASSES[top1_cls.item()]
    print(f"预测类别: {cls_name}  置信度: {top1_prob.item():.2%}")
    return cls_name, top1_prob.item()

predict_single('test_cat.jpg')
```

## 预期训练过程

```
Epoch  1/10 | train_loss=1.6243 train_acc=0.396 | val_acc=0.519
Epoch  2/10 | train_loss=1.2871 train_acc=0.534 | val_acc=0.613
...
Epoch 10/10 | train_loss=0.7124 train_acc=0.754 | val_acc=0.728 ← best
最佳验证准确率: 0.728
```

## 进阶挑战

1. 替换为预训练的 MobileNetV2（`torchvision.models.mobilenet_v2(pretrained=True)`），只训练最后分类层，对比准确率；
2. 使用 MixUp 数据增强，观察验证准确率变化；
3. 将 `best.pt` 导出为 ONNX 格式，用 ONNX Runtime 验证输出一致性。

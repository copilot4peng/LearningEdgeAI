from torch.utils.data import DataLoader, TensorDataset
from torch import nn
import torch

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader) -> None:
    model.eval()
    total, correct, loss = 0, 0, 0.
    counts = torch.zeros(2, dtype=torch.long)
    hits = torch.zeros_like(counts)
    for x, y, ids in loader:
        logits = model(x.to(device))
        loss += nn.functional.cross_entropy(logits, y.to(device), reduction="sum").item()
        pred = logits.argmax(1).cpu()
        ok = pred == y
        counts += torch.bincount(y, minlength=2)
        hits += torch.bincount(y[ok], minlength=2)
        correct += int(ok.sum())
        total += len(y)
        if not ok.all():
            print("错例索引", ids[~ok].tolist())
    if total == 0:
        raise ValueError("空验证集")
    print("平均损失、准确率", loss / total, correct / total)
    print("支持数、召回", counts.tolist(), (hits / counts).tolist())  # 缺类时为 nan


x = torch.tensor([[3., 1.], [2., 1.], [4., 2.], [3., 0.], [0., 2.]])
ds = TensorDataset(x, torch.tensor([0, 0, 0, 1, 1]), torch.arange(5))
evaluate(nn.Identity().to(device), DataLoader(ds, batch_size=2))

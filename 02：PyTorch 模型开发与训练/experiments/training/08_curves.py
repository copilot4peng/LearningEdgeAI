import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("runs/curves")
out.mkdir(parents=True, exist_ok=True)
rows = [(i, a, b) for i, (a, b) in enumerate(zip(
    [0.72, 0.48, 0.31, 0.18, 0.11, 0.07],
    [0.70, 0.50, 0.42, 0.44, 0.53, 0.66]), start=1)]
with (out / "loss.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "train_loss", "val_loss"])
    writer.writerows(rows)
epoch, train, val = zip(*rows)
best = min(rows, key=lambda row: row[2])
fig, ax = plt.subplots()
ax.plot(epoch, train, "o-", label="train")
ax.plot(epoch, val, "s-", label="validation")
ax.axvline(best[0], linestyle="--", color="gray")  # 验证最优轮
ax.set(xlabel="Epoch", ylabel="Cross entropy", title="Illustrative learning curves")
ax.legend()
fig.savefig(out / "loss.png", dpi=150)
plt.close(fig)
print("模拟最优轮次与损失", best)

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

truth = [0]*6 + [1]*4
pred = [0, 0, 0, 0, 1, 1, 0, 1, 1, 1]
cm = np.zeros((2, 2), dtype=int)
for y, p in zip(truth, pred, strict=True):
    cm[y, p] += 1  # 行为真实，列为预测
tn, fp, fn, tp = cm.ravel()
print(cm, "P/R/F1", tp/(tp+fp), tp/(tp+fn), 2*tp/(2*tp+fp+fn))
out = Path("runs/metrics")
out.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots()
ax.imshow(cm, cmap="Blues")
for (i, j), count in np.ndenumerate(cm):
    ax.text(j, i, str(count), ha="center", va="center",
            color="white" if count > 2 else "black")
ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted", ylabel="Actual")
fig.savefig(out / "cm.png", dpi=150)
plt.close(fig)

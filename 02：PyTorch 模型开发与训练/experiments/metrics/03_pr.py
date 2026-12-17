from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

scores = np.array([0.95, 0.85, 0.60, 0.30])
matched = np.array([1, 0, 1, 0], dtype=bool)  # 已按降序一对一匹配
total_gt = 2
points = []
for threshold in sorted(set(scores), reverse=True):
    valid = scores >= threshold
    tp = int(matched[valid].sum())
    p, r = tp / int(valid.sum()), tp / total_gt
    points.append((r, p, threshold))
    print("阈值、精确率、召回率", threshold, p, r)
fig, ax = plt.subplots()
ax.plot([q[0] for q in points], [q[1] for q in points], "o-")
for r, p, threshold in points:
    ax.annotate(str(threshold), (r, p), xytext=(-28, 4), textcoords="offset points")
ax.set(xlim=(0, 1.05), ylim=(0, 1.1), xlabel="Recall", ylabel="Precision")
out = Path("runs/metrics")
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "pr.png", dpi=150)
plt.close(fig)

import csv
import random
from collections import defaultdict
from pathlib import Path

rng = random.Random(42)
groups = list(range(12))
rows = [(g, i) for g in groups for i in range(5)]
rng.shuffle(rows)
rng.shuffle(groups)


def split(i: int, scale: int) -> str:
    return "train" if i < 8*scale else "val" if i < 10*scale else "test"


out = Path("runs/metrics")
out.mkdir(parents=True, exist_ok=True)
for grouped in (False, True):
    seen = defaultdict(set)
    with (out / f"split_{grouped}.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["video", "frame", "split"])
        for j, (g, frame) in enumerate(rows):
            part = split(groups.index(g), 1) if grouped else split(j, 5)
            seen[g].add(part)
            wr.writerow([g, frame, part])
    leaks = [g for g, parts in seen.items() if len(parts) > 1]
    print("按组划分", grouped, "跨集视频", leaks)
    if grouped:
        assert not leaks

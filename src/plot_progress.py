"""Figure of generated samples across training: the same fixed noise at epochs 1, 5, 10, 15 and the last epoch.

Usage: python src/plot_progress.py outputs/baseline   -> outputs/baseline/progress.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write image files only, open no window
import matplotlib.pyplot as plt

run = Path(sys.argv[1])
grids = sorted((run / "samples").glob("epoch_*.png"))
last = len(grids)
picks = [e for e in (1, 5, 10, 15) if e < last] + [last]

fig, axes = plt.subplots(1, len(picks), figsize=(3.2 * len(picks), 3.6), squeeze=False)
for ax, epoch in zip(axes[0], picks):
    ax.imshow(plt.imread(grids[epoch - 1]), interpolation="nearest")
    ax.set_title(f"Epoch {epoch}")
    ax.axis("off")
fig.suptitle(f"{run.name}: samples from the same fixed noise after each epoch")
fig.savefig(run / "progress.png", dpi=150, bbox_inches="tight")
print(f"wrote {run / 'progress.png'}")

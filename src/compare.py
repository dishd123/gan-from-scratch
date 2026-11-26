"""Compare training runs side by side: last-epoch samples, per-epoch losses and evaluation numbers.

Usage: python src/compare.py outputs/baseline outputs/conv   -> outputs/comparison/
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write image files only, open no window
import matplotlib.pyplot as plt
import numpy as np

runs = [Path(arg) for arg in sys.argv[1:]]
out = Path("outputs/comparison")
out.mkdir(parents=True, exist_ok=True)

fig, axes = plt.subplots(1, len(runs), figsize=(5 * len(runs), 5.4))  # last-epoch samples, one panel per run
for ax, run in zip(axes, runs):
    last = sorted((run / "samples").glob("epoch_*.png"))[-1]
    ax.imshow(plt.imread(last), interpolation="nearest")
    ax.set_title(f"{run.name}, {last.stem.replace('_', ' ')}")
    ax.axis("off")
fig.savefig(out / "samples.png", dpi=150, bbox_inches="tight")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))  # mean loss per epoch, one line per run
for run in runs:
    h = np.loadtxt(run / "losses.csv", delimiter=",", skiprows=1)  # columns: epoch, d_loss, g_loss, d_real, d_fake
    epochs = np.unique(h[:, 0])
    for ax, col in zip(axes, (1, 2)):
        ax.plot(epochs, [h[h[:, 0] == e, col].mean() for e in epochs], "o-", label=run.name)
for ax, name in zip(axes, ("Discriminator loss", "Generator loss")):
    ax.set(title=f"{name}, mean per epoch", xlabel="Epoch", ylabel="Binary cross-entropy")
    ax.legend()
fig.savefig(out / "losses.png", dpi=150, bbox_inches="tight")


def column(stats):
    """One table column: the evaluation numbers of one set of 1,000 images."""
    counts = stats["digit_counts"]
    rarest, commonest = counts.index(min(counts)), counts.index(max(counts))
    return [stats["classifier_score"], stats["mean_confidence"], stats["mean_nearest_neighbour_distance"],
            stats.get("pairs_closer_than_closest_real_pair", "-"),  # not defined for the real set
            f"{rarest} ({counts[rarest]})", f"{commonest} ({counts[commonest]})"]


metrics = [json.loads((run / "metrics.json").read_text()) for run in runs]
seconds = [json.loads((run / "config.json").read_text())["train_seconds"] for run in runs]
names = [run.name for run in runs] + ["real MNIST"]
columns = [column(m["generated"]) for m in metrics] + [column(metrics[0]["real"])]
labels = ["Classifier score (1 to 10)", "Mean classifier confidence", "Mean nearest-neighbour distance",
          "Pairs closer than the closest real pair", "Rarest digit (count of 1,000)", "Commonest digit (count of 1,000)"]
lines = ["| Metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
for i, label in enumerate(labels):
    lines.append(f"| {label} | " + " | ".join(str(col[i]) for col in columns) + " |")
lines.append("| Training time (seconds) | " + " | ".join(str(s) for s in seconds) + " | - |")
(out / "metrics.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

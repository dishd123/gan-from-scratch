"""Loss curves and discriminator outputs of one training run, per iteration and per epoch.

Usage: python src/plot_losses.py outputs/baseline   -> outputs/baseline/losses.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write image files only, open no window
import matplotlib.pyplot as plt
import numpy as np

run = Path(sys.argv[1])
h = np.loadtxt(run / "losses.csv", delimiter=",", skiprows=1)  # columns: epoch, d_loss, g_loss, d_real, d_fake
epochs = np.unique(h[:, 0])
x = np.arange(len(h)) / (len(h) / len(epochs))  # iteration number -> epochs completed

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
panels = [
    (axes[0], [(1, "Discriminator loss"), (2, "Generator loss")]),
    (axes[1], [(3, "D(x), real images"), (4, "D(G(z)), generated images")]),
]
for ax, series in panels:
    for col, name in series:
        line, = ax.plot(x, h[:, col], alpha=0.25, linewidth=0.6)  # every iteration, faint
        means = [h[h[:, 0] == e, col].mean() for e in epochs]
        ax.plot(epochs, means, "o-", color=line.get_color(), label=name)  # mean of each epoch, bold
axes[0].axhline(2 * np.log(2), color="tab:blue", linestyle=":", linewidth=1)    # D loss when D(x) = D(G(z)) = 0.5
axes[0].axhline(np.log(2), color="tab:orange", linestyle=":", linewidth=1)     # G loss when D(G(z)) = 0.5
axes[0].set(title="Losses (dotted: value at balance)", xlabel="Epoch", ylabel="Binary cross-entropy")
axes[1].axhline(0.5, color="gray", linestyle="--", linewidth=1)  # D cannot tell real from fake
axes[1].set(title="Discriminator output (probability real)", xlabel="Epoch", ylabel="Mean over the batch", ylim=(0, 1))
for ax in axes:
    ax.legend()
fig.suptitle(f"{run.name}: training curves")
fig.savefig(run / "losses.png", dpi=150, bbox_inches="tight")
print(f"wrote {run / 'losses.png'}")

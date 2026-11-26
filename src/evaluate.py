"""Evaluate a trained generator: 64 final images, then 1,000 generated images against 1,000 real ones.

Usage: python src/evaluate.py outputs/baseline   (run src/classifier.py once first)
Writes final_64.png, by_digit.png, class_distribution.png, closest_pairs.png and metrics.json to that folder.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # write image files only, open no window
import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid

from classifier import make_classifier
from data import mnist_loader
from models import LATENT_DIM, MODELS

N = 1000  # images in each set

run = Path(sys.argv[1])
config = json.loads((run / "config.json").read_text())
G = MODELS[config["model"]][0]()  # the generator class this run trained
G.load_state_dict(torch.load(run / "generator.pt", map_location="cpu"))  # weights may come from a GPU
G.eval()
classifier = make_classifier()
classifier.load_state_dict(torch.load("outputs/classifier.pt", map_location="cpu"))
classifier.eval()

torch.manual_seed(1)  # new noise, not the training noise; the same for every run
with torch.no_grad():
    fake = G(torch.randn(N, LATENT_DIM))
real = next(iter(mnist_loader(N, train=False)))[0]  # the first 1,000 test images; the test set is not shuffled
pair_i, pair_j = torch.triu_indices(N, N, offset=1)  # every pair of images, once


def show(ax, images, nrow, title):
    grid = make_grid(images, nrow=nrow, normalize=True, value_range=(-1, 1))  # (3, H, W) in 0..1
    ax.imshow(grid.permute(1, 2, 0), interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")


def describe(images):
    """Predicted digits, pair distances and summary numbers for one set of N images."""
    with torch.no_grad():
        probs = classifier(images).softmax(1)  # (N, 10): probability of each digit
    p_y = probs.mean(0)  # the digit mix of the whole set
    log_ratio = probs.clamp_min(1e-12).log() - p_y.clamp_min(1e-12).log()  # the clamp avoids log(0)
    kl = (probs * log_ratio).sum(1)  # KL divergence of each image's digit probabilities from the set's mix
    dist = torch.cdist(images.flatten(1), images.flatten(1))  # (N, N) pixel distances
    dist.fill_diagonal_(float("inf"))  # an image is not its own neighbour
    stats = {
        "digit_counts": torch.bincount(probs.argmax(1), minlength=10).tolist(),
        "mean_confidence": round(probs.max(1).values.mean().item(), 3),  # 0.1 (guessing) to 1 (certain)
        "classifier_score": round(kl.mean().exp().item(), 2),  # Inception Score with our classifier: 1 to 10
        "mean_nearest_neighbour_distance": round(dist.min(1).values.mean().item(), 2),
    }
    return probs.argmax(1), dist[pair_i, pair_j], stats


fake_preds, fake_pairs, fake_stats = describe(fake)
real_preds, real_pairs, real_stats = describe(real)
fake_stats["pairs_closer_than_closest_real_pair"] = int((fake_pairs < real_pairs.min()).sum())

fig, ax = plt.subplots(figsize=(6, 6))  # quality: 64 final images
show(ax, fake[:64], 8, f"{run.name}: 64 generated digits")
fig.savefig(run / "final_64.png", dpi=150, bbox_inches="tight")

fig, axes = plt.subplots(1, 2, figsize=(12, 6.6))  # variety: up to 10 images per predicted digit, one row each
for ax, images, preds, name in ((axes[0], fake, fake_preds, "Generated"), (axes[1], real, real_preds, "Real MNIST")):
    rows = torch.full((10, 10, 1, 28, 28), -1.0)  # -1 is black, so a short row ends in blank cells
    for digit in range(10):
        picked = images[preds == digit][:10]
        rows[digit, :len(picked)] = picked
    show(ax, rows.flatten(0, 1), 10, f"{name}: row k holds images read as digit k")
    for digit, count in enumerate(torch.bincount(preds, minlength=10).tolist()):
        # row k is centred at 16 + 30k px: 28 px images with 2 px padding
        ax.text(-4, 16 + 30 * digit, f"{digit}: {count}", ha="right", va="center")
fig.savefig(run / "by_digit.png", dpi=150, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(8, 4))  # approximate class distribution
digits = torch.arange(10)
ax.bar(digits - 0.2, torch.tensor(fake_stats["digit_counts"]) / N * 100, width=0.4, label="Generated")
ax.bar(digits + 0.2, torch.tensor(real_stats["digit_counts"]) / N * 100, width=0.4, label="Real MNIST")
ax.axhline(10, color="gray", linestyle="--", linewidth=1)  # an even mix: 10% each
ax.set(title=f"{run.name}: digit mix of 1,000 images, read by the classifier", xlabel="Digit",
       ylabel="Share of images (%)", xticks=digits.tolist())
ax.legend()
fig.savefig(run / "class_distribution.png", dpi=150, bbox_inches="tight")

fig, axes = plt.subplots(2, 8, figsize=(12, 2.8))  # repeated patterns: the 8 closest pairs in each set
for row, images, pairs in ((0, fake, fake_pairs), (1, real, real_pairs)):
    for col, k in enumerate(pairs.argsort()[:8]):
        show(axes[row, col], torch.stack([images[pair_i[k]], images[pair_j[k]]]), 2, f"{pairs[k]:.1f}")
fig.suptitle(f"{run.name}: closest pairs, generated (top) and real (bottom), with their pixel distance")
fig.savefig(run / "closest_pairs.png", dpi=150, bbox_inches="tight")

metrics = {"generated": fake_stats, "real": real_stats}
(run / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))

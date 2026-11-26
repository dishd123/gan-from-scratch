"""Train a GAN on MNIST with the adversarial training loop.

Usage: python src/train.py --model mlp --out outputs/baseline
Writes to --out: samples/epoch_NN.png (fixed noise, every epoch), losses.csv, generator.pt, config.json.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch import nn

from data import mnist_loader
from models import LATENT_DIM, MODELS
from utils import get_device, save_grid

LR = 0.0002       # Adam learning rate for both networks
BETA1 = 0.5       # Adam momentum term; the default 0.9 makes GAN training oscillate
BATCH_SIZE = 128  # 469 batches per epoch
SEED = 0

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=MODELS, default="mlp")
parser.add_argument("--out", default="outputs/baseline")
parser.add_argument("--epochs", type=int, default=20)
args = parser.parse_args()

torch.manual_seed(SEED)  # same seed, same run: starting weights, noise and batch order
device = get_device()
out = Path(args.out)
(out / "samples").mkdir(parents=True, exist_ok=True)

G_class, D_class = MODELS[args.model]
G, D = G_class().to(device), D_class().to(device)
opt_g = torch.optim.Adam(G.parameters(), lr=LR, betas=(BETA1, 0.999))
opt_d = torch.optim.Adam(D.parameters(), lr=LR, betas=(BETA1, 0.999))
bce = nn.BCELoss()
loader = mnist_loader(BATCH_SIZE)
fixed_z = torch.randn(64, LATENT_DIM, device=device)  # the same 64 noise vectors after every epoch

history = []
start = time.time()
for epoch in range(1, args.epochs + 1):
    for real, _ in loader:  # the digit labels are not used
        real = real.to(device)
        n = real.size(0)
        ones = torch.ones(n, 1, device=device)    # target "real"
        zeros = torch.zeros(n, 1, device=device)  # target "fake"

        # Steps 1-3: train D to output 1 on real images and 0 on generated ones
        fake = G(torch.randn(n, LATENT_DIM, device=device))
        d_real = D(real)
        d_fake = D(fake.detach())  # detach: this update must not reach G
        d_loss = bce(d_real, ones) + bce(d_fake, zeros)
        opt_d.zero_grad()
        d_loss.backward()
        opt_d.step()

        # Step 4: train G so that D outputs 1 ("real") on its images
        g_loss = bce(D(fake), ones)
        opt_g.zero_grad()
        g_loss.backward()
        opt_g.step()

        # Step 5: record both losses and D's mean output on each kind of image
        history.append([epoch, d_loss.item(), g_loss.item(), d_real.mean().item(), d_fake.mean().item()])

    G.eval()  # BatchNorm uses its running averages instead of this batch's
    with torch.no_grad():
        save_grid(G(fixed_z), out / "samples" / f"epoch_{epoch:02d}.png")
    G.train()
    mean = torch.tensor([row[1:] for row in history if row[0] == epoch]).mean(0)  # this epoch's averages
    print(f"epoch {epoch:2d}/{args.epochs}  d_loss {mean[0]:.3f}  g_loss {mean[1]:.3f}  "
          f"D(x) {mean[2]:.2f}  D(G(z)) {mean[3]:.2f}  {time.time() - start:.0f}s")

with open(out / "losses.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["epoch", "d_loss", "g_loss", "d_real", "d_fake"])
    writer.writerows(history)
torch.save(G.state_dict(), out / "generator.pt")
config = vars(args) | {"lr": LR, "beta1": BETA1, "batch_size": BATCH_SIZE, "latent_dim": LATENT_DIM,
                       "seed": SEED, "device": str(device), "train_seconds": round(time.time() - start)}
(out / "config.json").write_text(json.dumps(config, indent=2))

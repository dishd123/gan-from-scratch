"""Conditional GAN: the generator gets noise plus a digit label; the discriminator judges an image with its label.

Usage: python src/cgan.py   -> outputs/cgan/   (run src/classifier.py once first)
Writes samples/epoch_NN.png (row k asks for digit k), ten_7s.png and metrics.json.
"""
import json
import time
from pathlib import Path

import torch
from torch import nn

from classifier import make_classifier
from data import mnist_loader
from models import IMG_PIXELS, LATENT_DIM, Discriminator, Generator
from utils import get_device, save_grid

N_CLASSES = 10
EPOCHS = 20
DIGIT = 7  # the digit for the ten-example demo


def one_hot(labels):
    return nn.functional.one_hot(labels, N_CLASSES).float()  # digit k -> 10 numbers, a 1 at position k


class CondGenerator(Generator):
    """Noise (N, 100) plus digit labels (N,) -> images (N, 1, 28, 28) of those digits."""

    def __init__(self):
        super().__init__(LATENT_DIM + N_CLASSES)  # the baseline layers, with 10 more inputs

    def forward(self, z, labels):
        return super().forward(torch.cat([z, one_hot(labels)], dim=1))


class CondDiscriminator(Discriminator):
    """Images (N, 1, 28, 28) plus labels (N,) -> probability (N, 1) that each is a real image of that digit."""

    def __init__(self):
        super().__init__(IMG_PIXELS + N_CLASSES)  # the baseline layers, with 10 more inputs

    def forward(self, image, labels):
        return self.net(torch.cat([image.flatten(1), one_hot(labels)], dim=1))


torch.manual_seed(0)
device = get_device()
out = Path("outputs/cgan")
(out / "samples").mkdir(parents=True, exist_ok=True)
G, D = CondGenerator().to(device), CondDiscriminator().to(device)
opt_g = torch.optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))  # same settings as the baseline
opt_d = torch.optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))
bce = nn.BCELoss()
loader = mnist_loader(128)
fixed_z = torch.randn(100, LATENT_DIM, device=device)
fixed_labels = torch.arange(N_CLASSES, device=device).repeat_interleave(10)  # 0 x10, 1 x10, ... 9 x10

start = time.time()
for epoch in range(1, EPOCHS + 1):
    for real, labels in loader:
        real, labels = real.to(device), labels.to(device)
        n = real.size(0)
        ones = torch.ones(n, 1, device=device)
        zeros = torch.zeros(n, 1, device=device)
        asked = torch.randint(0, N_CLASSES, (n,), device=device)  # the digits we ask G to draw
        fake = G(torch.randn(n, LATENT_DIM, device=device), asked)

        d_loss = bce(D(real, labels), ones) + bce(D(fake.detach(), asked), zeros)  # real pairs -> 1, fake pairs -> 0
        opt_d.zero_grad()
        d_loss.backward()
        opt_d.step()

        g_loss = bce(D(fake, asked), ones)  # G wins when D accepts its image as a real example of that digit
        opt_g.zero_grad()
        g_loss.backward()
        opt_g.step()

    G.eval()
    with torch.no_grad():
        save_grid(G(fixed_z, fixed_labels), out / "samples" / f"epoch_{epoch:02d}.png", nrow=10)
    G.train()
    print(f"epoch {epoch:2d}/{EPOCHS}  last batch d_loss {d_loss.item():.3f}  g_loss {g_loss.item():.3f}  "
          f"{time.time() - start:.0f}s")
train_seconds = round(time.time() - start)

classifier = make_classifier()
classifier.load_state_dict(torch.load("outputs/classifier.pt", map_location="cpu"))
classifier.eval()

G.eval()
torch.manual_seed(7)  # fixed noise for the demo and the check below
with torch.no_grad():
    demo = G(torch.randn(10, LATENT_DIM, device=device), torch.full((10,), DIGIT, device=device)).cpu()
    demo_read_as = classifier(demo).argmax(1).tolist()  # the digit the classifier sees in each of the ten
big = nn.functional.interpolate(demo, scale_factor=4)  # 4x larger, so the report image stays sharp
save_grid(big, out / f"ten_{DIGIT}s.png", nrow=10)

asked = torch.arange(N_CLASSES).repeat_interleave(100)  # check: 100 requests per digit, each read by the classifier
with torch.no_grad():
    images = G(torch.randn(1000, LATENT_DIM, device=device), asked.to(device)).cpu()
    preds = classifier(images).argmax(1)
result = {
    f"ten_{DIGIT}s_read_as": demo_read_as,
    "percent_read_as_asked": {d: round((preds[asked == d] == d).float().mean().item() * 100, 1)
                              for d in range(N_CLASSES)},
    "overall_percent": round((preds == asked).float().mean().item() * 100, 1),
    "train_seconds": train_seconds,
}
(out / "metrics.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))

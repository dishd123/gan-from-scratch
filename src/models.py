"""Generator and discriminator networks for 28 x 28 MNIST digits."""
import torch
from torch import nn

LATENT_DIM = 100  # length of the noise vector z
IMG_PIXELS = 28 * 28


class Generator(nn.Module):
    """Fully connected generator: noise (N, 100) -> images (N, 1, 28, 28) in [-1, 1]."""

    def __init__(self, latent_dim=LATENT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Linear(256, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Linear(512, 1024), nn.BatchNorm1d(1024), nn.ReLU(),
            nn.Linear(1024, IMG_PIXELS), nn.Tanh(),  # one value per pixel, in [-1, 1]
        )

    def forward(self, z):
        return self.net(z).view(-1, 1, 28, 28)  # (N, 784) -> (N, 1, 28, 28)


if __name__ == "__main__":  # check: python src/models.py
    G = Generator()
    images = G(torch.randn(16, LATENT_DIM))
    n_params = sum(p.numel() for p in G.parameters())
    print("generator: noise (16, 100) ->", tuple(images.shape), f"{n_params:,} parameters")
    print("pixel range", round(images.min().item(), 2), "to", round(images.max().item(), 2))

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


class Discriminator(nn.Module):
    """Fully connected discriminator: images (N, 1, 28, 28) -> probability (N, 1) that each is real."""

    def __init__(self, in_features=IMG_PIXELS):  # the conditional GAN passes 784 + 10
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 1), nn.Sigmoid(),  # probability that the input is real
        )

    def forward(self, image):
        return self.net(image.flatten(1))  # (N, 1, 28, 28) -> (N, 784)


def dcgan_init(module):
    """DCGAN initialization: weights normal with std 0.02 (Radford et al., 2016).

    BatchNorm scales are drawn around 1, as in the PyTorch DCGAN tutorial; all biases start at 0.
    """
    if isinstance(module, (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


class ConvGenerator(nn.Module):
    """Convolutional (DCGAN-style) generator: noise (N, 100) -> images (N, 1, 28, 28) in [-1, 1]."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(LATENT_DIM, 256 * 7 * 7), nn.BatchNorm1d(256 * 7 * 7), nn.ReLU())
        self.net = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(),  # 7x7 -> 14x14
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(),   # 14x14 -> 28x28
            nn.Conv2d(64, 1, 3, padding=1), nn.Tanh(),  # 64 feature maps -> 1 image, size kept
        )
        self.apply(dcgan_init)

    def forward(self, z):
        return self.net(self.fc(z).view(-1, 256, 7, 7))  # 256 feature maps of 7 x 7


class ConvDiscriminator(nn.Module):
    """Convolutional (DCGAN-style) discriminator: images (N, 1, 28, 28) -> probability (N, 1) that each is real."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, stride=2, padding=1), nn.LeakyReLU(0.2),    # 28x28 -> 14x14
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.LeakyReLU(0.2),  # 14x14 -> 7x7
            nn.Flatten(), nn.Linear(128 * 7 * 7, 1), nn.Sigmoid(),
        )
        self.apply(dcgan_init)

    def forward(self, image):
        return self.net(image)


MODELS = {"mlp": (Generator, Discriminator), "conv": (ConvGenerator, ConvDiscriminator)}  # names for train.py --model

if __name__ == "__main__":  # check: python src/models.py
    z = torch.randn(16, LATENT_DIM)
    for name, (G_class, D_class) in MODELS.items():
        G, D = G_class(), D_class()
        images = G(z)
        print(f"{name}: G {tuple(z.shape)} -> {tuple(images.shape)}, D -> {tuple(D(images).shape)}")
        g_params = sum(p.numel() for p in G.parameters())
        d_params = sum(p.numel() for p in D.parameters())
        print(f"{name}: G {g_params:,} parameters, D {d_params:,}")

"""MNIST loader. Images are scaled to [-1, 1] to match the generator's Tanh output."""
from pathlib import Path

import torch
from torchvision import datasets, transforms

from utils import save_grid


def mnist_loader(batch_size, train=True):
    """DataLoader of (images, labels): images (N, 1, 28, 28) in [-1, 1], labels (N,) digits 0 to 9.

    Downloads MNIST into data/ on first use. Shuffles the training set only.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),                 # pixels 0..255 -> 0..1
        transforms.Normalize((0.5,), (0.5,)),  # (x - 0.5) / 0.5: 0..1 -> -1..1
    ])
    dataset = datasets.MNIST("data", train=train, download=True, transform=transform)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=train)


if __name__ == "__main__":  # check: python src/data.py
    torch.manual_seed(0)  # the same 64 images on every run
    images, labels = next(iter(mnist_loader(64)))
    print("batch", tuple(images.shape), "min", images.min().item(), "max", images.max().item())
    print("first 16 labels", labels[:16].tolist())
    Path("outputs").mkdir(exist_ok=True)
    save_grid(images, "outputs/real_64.png")
    print("wrote outputs/real_64.png")

"""Small CNN digit classifier. It plays no part in GAN training; it only labels generated images for evaluation.

Usage: python src/classifier.py   -> outputs/classifier.pt, prints test accuracy
"""
from pathlib import Path

import torch
from torch import nn

from data import mnist_loader
from utils import get_device

EPOCHS = 3  # enough for about 99% test accuracy


def make_classifier():
    """CNN mapping images (N, 1, 28, 28) in [-1, 1] to 10 digit scores (N, 10)."""
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 28x28 -> 14x14
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 14x14 -> 7x7
        nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10),
    )


if __name__ == "__main__":
    torch.manual_seed(0)
    device = get_device()
    model = make_classifier().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(1, EPOCHS + 1):
        for images, labels in mnist_loader(128):
            loss = nn.functional.cross_entropy(model(images.to(device)), labels.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"epoch {epoch}/{EPOCHS}  last batch loss {loss.item():.3f}")

    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in mnist_loader(1000, train=False):
            correct += (model(images.to(device)).argmax(1).cpu() == labels).sum().item()
    print(f"test accuracy {100 * correct / 10000:.2f}% on the 10,000 MNIST test images")
    Path("outputs").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "outputs/classifier.pt")

"""Helpers shared by the scripts: device choice and saving image grids."""
import torch
from torchvision.utils import save_image


def get_device():
    """The fastest device present: an NVIDIA GPU, the Apple silicon GPU, or the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")  # Apple silicon GPU
    return torch.device("cpu")


def save_grid(images, path, nrow=8):
    """Save images (N, 1, 28, 28) in [-1, 1] as one PNG grid with nrow images per row."""
    save_image(images, path, nrow=nrow, normalize=True, value_range=(-1, 1))  # -1 -> black, 1 -> white

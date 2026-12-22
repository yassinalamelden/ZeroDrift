"""Issue #15 part 1: a residual MLP for Wi-Fi frames, one output per class (normal first, then each attack).

It reuses the ResidualBlock of the ZeroDrift model; the ZeroDrift model itself is unchanged.
"""
import torch
from torch import nn

from models.resmlp import ResidualBlock


class WifiMLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, block_dims: list[int], dropout: float):
        super().__init__()
        widths = [block_dims[0], *block_dims]
        self.net = nn.Sequential(
            nn.Linear(in_dim, widths[0]),
            *(ResidualBlock(a, b, dropout, batchnorm=True) for a, b in zip(widths, widths[1:])),
            nn.BatchNorm1d(widths[-1]),
            nn.ReLU(),
            nn.Linear(widths[-1], n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Class logits, shape (batch, n_classes)."""
        return self.net(x)


def attack_score(logits: torch.Tensor) -> torch.Tensor:
    """One number per frame for the attack-vs-normal metrics: 1 - P(normal)."""
    return 1 - torch.softmax(logits.float(), dim=-1)[:, 0]

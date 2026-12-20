"""WP3: the ZeroDrift model. A residual MLP turns 2,568 features into a 128-number embedding.

    model = build_model(cfg, in_dim=2568)
    logit, z = model(x)            # torch.sigmoid(logit) is the malware probability

The design follows the tabular ResNet of Gorishniy et al. (2021), with blocks that get narrower.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    """BatchNorm > Linear > ReLU > Dropout > Linear > Dropout, added to the input."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float, batchnorm: bool):
        super().__init__()
        self.body = nn.Sequential(
            nn.BatchNorm1d(in_dim) if batchnorm else nn.Identity(),
            nn.Linear(in_dim, out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.Dropout(dropout),
        )
        # When the width changes, the shortcut needs a linear map to match it.
        self.shortcut = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.shortcut(x) + self.body(x)


class ZeroDrift(nn.Module):
    """Encoder plus classifier (Head 1)."""

    def __init__(self, in_dim: int, block_dims: list[int], embedding_dim: int, dropout: float, batchnorm: bool = True):
        super().__init__()
        widths = [block_dims[0], *block_dims]
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, widths[0]),
            *(ResidualBlock(a, b, dropout, batchnorm) for a, b in zip(widths, widths[1:])),
            nn.BatchNorm1d(widths[-1]) if batchnorm else nn.Identity(),
            nn.ReLU(),
            nn.Linear(widths[-1], embedding_dim),
        )
        self.classifier = nn.Linear(embedding_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the logit, shape (batch,), and the embedding z, shape (batch, embedding_dim)."""
        z = self.encoder(x)
        return self.classifier(z).squeeze(-1), z


class ProjectionHead(nn.Module):
    """Head 2, for SupCon training only (WP4). Maps z to unit vectors; the detector never uses it."""

    def __init__(self, embedding_dim: int, projection_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(embedding_dim, embedding_dim), nn.ReLU(), nn.Linear(embedding_dim, projection_dim))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(z), dim=-1)


def build_model(cfg: dict, in_dim: int) -> ZeroDrift:
    m = cfg["model"]
    if m["name"] != "resmlp":
        raise ValueError(f"Unknown model.name {m['name']!r}; only 'resmlp' is implemented")
    return ZeroDrift(in_dim, m["block_dims"], m["embedding_dim"], m["dropout"], m["batchnorm"])

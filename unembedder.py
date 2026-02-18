"""Unembedder: project decoder output (embed_dim) back to chunk space (out_dim)."""

import torch
import torch.nn as nn
from typing import Dict


class UnEmbedder(nn.Module):
    def __init__(self, embed_dim: int, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, out_dim),
        )

    def forward(self, inputs: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        return {"outputs": self.mlp(inputs)}


def make_unembedder(embed_dim: int, out_dim: int, dropout: float = 0.1) -> UnEmbedder:
    return UnEmbedder(embed_dim=embed_dim, out_dim=out_dim, dropout=dropout)

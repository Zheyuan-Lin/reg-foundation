"""Simple EEG chunk encoder: (batch, num_chunks, channels, time) -> (batch, num_chunks, out_dim)."""

import torch
import torch.nn as nn


class EEGChunkEncoder(nn.Module):
    """
    Encodes each EEG chunk (channels, time) into a fixed-size vector.
    Conv1d over time (per channel) then pool and linear.
    """

    def __init__(
        self,
        n_chans: int = 20,
        n_times: int = 500,
        out_dim: int = 256,
        n_filters: int = 32,
        kernel_size: int = 25,
    ):
        super().__init__()
        self.n_chans = n_chans
        self.n_times = n_times
        self.out_dim = out_dim
        self.n_filters = n_filters
        # (batch*chunks, channels, time) -> conv per channel
        self.conv = nn.Conv1d(1, n_filters, kernel_size, padding=kernel_size // 2)
        # After conv: (B*N, C, n_filters, T) -> flatten -> fixed size via adaptive pool
        self.pool = nn.AdaptiveAvgPool1d(8)  # (B*N*C, n_filters, 8)
        flat = n_chans * n_filters * 8
        self.linear = nn.Linear(flat, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, num_chunks, channels, time)
        b, n_chunks, c, t = x.shape
        x = x.view(b * n_chunks * c, 1, t)
        x = torch.relu(self.conv(x))   # (B*N*C, n_filters, T)
        x = self.pool(x)              # (B*N*C, n_filters, 8)
        x = x.view(b, n_chunks, -1)
        return self.linear(x)         # (B, N, out_dim)

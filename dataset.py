"""Synthetic EEG dataset for demo: (num_chunks, channels, time) + optional labels."""

import torch
from torch.utils.data import Dataset
import numpy as np
from typing import List, Optional


class SyntheticEEGDataset(Dataset):
    """
    Returns batches with:
      inputs: (num_chunks, channels, chunk_len)
      attention_mask: (num_chunks,) 1 for valid, 0 for pad
      labels (optional): (1,) class index for decoding
    """

    def __init__(
        self,
        num_samples: int = 100,
        num_chunks: int = 4,
        channels: int = 20,
        chunk_len: int = 500,
        num_classes: int = 2,
        seed: Optional[int] = None,
    ):
        if seed is not None:
            np.random.seed(seed)
            torch.manual_seed(seed)
        self.num_samples = num_samples
        self.num_chunks = num_chunks
        self.channels = channels
        self.chunk_len = chunk_len
        self.num_classes = num_classes
        self._data = None
        self._labels = None

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> dict:
        # Random EEG-like signal
        x = np.random.randn(self.num_chunks, self.channels, self.chunk_len).astype(np.float32) * 0.5
        mask = np.ones(self.num_chunks, dtype=np.int64)
        out = {
            "inputs": torch.from_numpy(x),
            "attention_mask": torch.from_numpy(mask),
        }
        if self.num_classes > 0:
            out["labels"] = torch.tensor([np.random.randint(0, self.num_classes)], dtype=torch.long)
        return out


def collate_fn(batch: List[dict]) -> dict:
    return {
        k: torch.stack([b[k] for b in batch]) if batch[0][k].dim() > 0 else torch.cat([b[k] for b in batch])
        for k in batch[0].keys()
    }


def get_dataloaders(
    num_train: int = 80,
    num_val: int = 20,
    batch_size: int = 8,
    num_chunks: int = 4,
    channels: int = 20,
    chunk_len: int = 500,
    num_classes: int = 2,
    seed: int = 42,
):
    from torch.utils.data import DataLoader
    train_ds = SyntheticEEGDataset(
        num_samples=num_train,
        num_chunks=num_chunks,
        channels=channels,
        chunk_len=chunk_len,
        num_classes=num_classes,
        seed=seed,
    )
    val_ds = SyntheticEEGDataset(
        num_samples=num_val,
        num_chunks=num_chunks,
        channels=channels,
        chunk_len=chunk_len,
        num_classes=num_classes,
        seed=seed + 1,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    return train_loader, val_loader

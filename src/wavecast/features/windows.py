"""Torch dataset for lazily sliced lookback windows (kept separate so the data pipeline has no torch dependency)."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class WindowDataset(Dataset):
    """Lazily slices [lookback, F] windows ending at each issue-time position (no 3D copy in memory)."""

    def __init__(self, arr: np.ndarray, Y: np.ndarray, positions: np.ndarray, lookback: int):
        self.arr = torch.from_numpy(arr)
        self.Y = torch.from_numpy(np.asarray(Y, dtype=np.float32))
        self.pos = np.asarray(positions)
        self.L = lookback
        assert len(self.Y) == len(self.pos)
        assert self.pos.min() >= lookback - 1, "window would run off the start of the series"

    def __len__(self) -> int:
        return len(self.pos)

    def __getitem__(self, i: int):
        p = int(self.pos[i])
        return self.arr[p - self.L + 1 : p + 1], self.Y[i]

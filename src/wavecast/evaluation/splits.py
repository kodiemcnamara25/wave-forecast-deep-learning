"""Chronological rolling-origin splits with a gap to prevent target leakage."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    name: str
    train_end: pd.Timestamp     # train rows have issue time <= train_end
    test_start: pd.Timestamp
    test_end: pd.Timestamp      # exclusive

    def masks(self, index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
        train = np.asarray(index <= self.train_end)
        test = np.asarray((index >= self.test_start) & (index < self.test_end))
        return train, test


def make_folds(split_cfg: dict, data_end: pd.Timestamp) -> list[Fold]:
    """`n_folds` expanding-window folds before `test_start`, plus a final held-out test fold."""
    test_start = pd.Timestamp(split_cfg["test_start"])
    fold_len = pd.Timedelta(days=split_cfg["fold_days"])
    gap = pd.Timedelta(hours=split_cfg["gap_hours"])
    folds = []
    for k in range(split_cfg["n_folds"], 0, -1):
        t0 = test_start - k * fold_len
        folds.append(Fold(f"cv{split_cfg['n_folds'] - k + 1}", t0 - gap, t0, t0 + fold_len))
    folds.append(Fold("test", test_start - gap, test_start, data_end + pd.Timedelta(hours=1)))
    return folds


def split_train_val(train_pos: np.ndarray, val_fraction: float, gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Chronological train/validation split on integer positions (last chunk = validation)."""
    n = len(train_pos)
    cut = int(n * (1 - val_fraction))
    return train_pos[: max(cut - gap, 1)], train_pos[cut:]

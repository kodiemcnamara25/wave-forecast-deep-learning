import numpy as np
import pytest

pytest.importorskip("torch")

from wavecast.features.windows import WindowDataset  # noqa: E402


def test_window_dataset_window_ends_at_issue_time():
    arr = np.arange(100, dtype=np.float32).reshape(-1, 1).repeat(3, axis=1)
    ds = WindowDataset(arr, np.zeros((2, 1)), np.array([30, 50]), lookback=10)
    x, _ = ds[1]
    assert x.shape == (10, 3)
    assert float(x[-1, 0]) == 50.0 and float(x[0, 0]) == 41.0

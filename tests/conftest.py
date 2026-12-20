import numpy as np
import pandas as pd
import pytest

CFG = {
    "target_station": "44025",
    "neighbor_stations": ["44065"],
    "horizons": [6, 12],
    "lookback": 24,
    "max_gap_fill_hours": 3,
    "paths": {"raw": "data/raw", "processed": "data/processed", "reports": "reports"},
    "split": {"test_start": "2020-10-01", "n_folds": 2, "fold_days": 30, "gap_hours": 12},
}


def make_panel(n_hours: int = 24 * 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n_hours, freq="1h", name="time")
    t = np.arange(n_hours)
    swell = 1.5 + 0.8 * np.sin(2 * np.pi * t / (24 * 7)) + 0.3 * rng.standard_normal(n_hours).cumsum() / 30
    wvht = np.clip(swell + 0.1 * rng.standard_normal(n_hours), 0.2, None)
    df = pd.DataFrame(index=idx)
    for st, shift in [("44025", 0), ("44065", 3)]:
        w = np.roll(wvht, shift)
        df[f"{st}_WVHT"] = w
        df[f"{st}_DPD"] = 8 + rng.standard_normal(n_hours)
        df[f"{st}_WSPD"] = np.abs(5 + 2 * w + rng.standard_normal(n_hours))
        df[f"{st}_PRES"] = 1013 - 3 * w + rng.standard_normal(n_hours)
    df["44025_WTMP"] = 15 + 5 * np.sin(2 * np.pi * t / 8760)
    df["44025_MWD_sin"] = np.sin(rng.uniform(0, 6.28, n_hours))
    df["44025_MWD_cos"] = np.cos(rng.uniform(0, 6.28, n_hours))
    # punch some gaps
    df.iloc[1000:1010] = np.nan
    return df


@pytest.fixture
def cfg():
    return dict(CFG)


@pytest.fixture
def panel():
    return make_panel()

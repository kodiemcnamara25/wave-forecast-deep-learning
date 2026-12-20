"""Tabular feature engineering. Every feature at row t uses only information at or before t."""
from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_VAR = "WVHT"
TARGET_VARS = ["WVHT", "DPD", "APD", "WSPD", "GST", "PRES", "ATMP", "WTMP",
               "MWD_sin", "MWD_cos", "WDIR_sin", "WDIR_cos"]
NEIGHBOR_VARS = ["WVHT", "DPD", "WSPD", "PRES"]
TARGET_LAGS = [0, 1, 3, 6, 12, 24, 48, 72]
NEIGHBOR_LAGS = [0, 3, 6, 12, 24]


def target_column(cfg: dict) -> str:
    return f"{cfg['target_station']}_{TARGET_VAR}"


def add_time_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    hour = idx.hour + idx.minute / 60.0
    doy = idx.dayofyear
    return pd.DataFrame(
        {
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        },
        index=idx,
    )


def build_features(panel: pd.DataFrame, cfg: dict, use_neighbors: bool = True) -> pd.DataFrame:
    """Lagged / rolling features from the panel. Rows align with the panel index (issue time t)."""
    feats: dict[str, pd.Series] = {}
    tgt = cfg["target_station"]

    for var in TARGET_VARS:
        col = f"{tgt}_{var}"
        if col not in panel:
            continue
        for k in TARGET_LAGS:
            feats[f"{var}_lag{k}"] = panel[col].shift(k)

    wv = panel[f"{tgt}_WVHT"]
    for w in (6, 24):
        roll = wv.rolling(w, min_periods=max(2, w // 2))
        feats[f"WVHT_rmean{w}"] = roll.mean()
        feats[f"WVHT_rmax{w}"] = roll.max()
        feats[f"WVHT_rstd{w}"] = roll.std()
    feats["WVHT_trend3"] = wv - wv.shift(3)
    feats["WVHT_trend12"] = wv - wv.shift(12)

    pres_col = f"{tgt}_PRES"
    if pres_col in panel:
        feats["PRES_tend3"] = panel[pres_col] - panel[pres_col].shift(3)   # storm signal
        feats["PRES_tend12"] = panel[pres_col] - panel[pres_col].shift(12)
    wspd_col = f"{tgt}_WSPD"
    if wspd_col in panel:
        feats["WSPD_rmax12"] = panel[wspd_col].rolling(12, min_periods=6).max()
        feats["wind_x_wave"] = panel[wspd_col] * wv

    if use_neighbors:
        for st in cfg["neighbor_stations"]:
            for var in NEIGHBOR_VARS:
                col = f"{st}_{var}"
                if col not in panel:
                    continue
                for k in NEIGHBOR_LAGS:
                    feats[f"nb{st}_{var}_lag{k}"] = panel[col].shift(k)
            pcol = f"{st}_PRES"
            if pcol in panel:
                feats[f"nb{st}_PRES_tend3"] = panel[pcol] - panel[pcol].shift(3)

    X = pd.DataFrame(feats, index=panel.index)
    return pd.concat([X, add_time_features(panel.index)], axis=1)


def build_targets(panel: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Y[h] at issue time t is the wave height observed at t+h (this *is* the future, by design)."""
    wv = panel[target_column(cfg)]
    return pd.DataFrame({f"y_h{h}": wv.shift(-h) for h in cfg["horizons"]}, index=panel.index)


def sample_index(panel: pd.DataFrame, cfg: dict) -> pd.DatetimeIndex:
    """Issue times usable by *every* model: full lookback available, all horizon targets observed,
    and the current wave height observed. Sharing this index guarantees an apples-to-apples comparison."""
    Y = build_targets(panel, cfg)
    ok = Y.notna().all(axis=1) & panel[target_column(cfg)].notna()
    ok.iloc[: cfg["lookback"] - 1] = False
    return panel.index[ok.values]

"""Sequence inputs for deep models: standardized, leakage-safe, with missingness masks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from wavecast.features.engineering import NEIGHBOR_VARS, TARGET_VARS, add_time_features


def sequence_columns(panel: pd.DataFrame, cfg: dict) -> list[str]:
    cols = [f"{cfg['target_station']}_{v}" for v in TARGET_VARS if f"{cfg['target_station']}_{v}" in panel]
    for st in cfg["neighbor_stations"]:
        cols += [f"{st}_{v}" for v in NEIGHBOR_VARS if f"{st}_{v}" in panel]
    return cols


def prepare_sequence_array(panel: pd.DataFrame, cfg: dict, fit_mask: np.ndarray) -> np.ndarray:
    """Returns float32 array [T, F]. Scaler statistics come ONLY from rows where fit_mask is True
    (the training period). Forward fill is capped at `max_gap_fill_hours` and only uses the past."""
    cols = sequence_columns(panel, cfg)
    raw = panel[cols]
    missing = raw.isna().astype("float32").add_suffix("_missing")
    filled = raw.ffill(limit=cfg["max_gap_fill_hours"])

    mean = filled[fit_mask].mean()
    std = filled[fit_mask].std().replace(0, 1.0).fillna(1.0)
    scaled = ((filled - mean) / std).fillna(0.0)  # 0 == training mean after standardization

    # Keep only the missingness flag for the target wave height and the target station's winds.
    keep_flags = [c for c in missing.columns if c.startswith(f"{cfg['target_station']}_WVHT")]
    full = pd.concat([scaled, missing[keep_flags], add_time_features(panel.index)], axis=1)
    return full.to_numpy(dtype=np.float32)

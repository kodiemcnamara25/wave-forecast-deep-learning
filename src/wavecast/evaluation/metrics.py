from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def skill_score(model_err: float, ref_err: float) -> float:
    """1 - err/ref_err: >0 beats the reference (usually persistence), 1 is perfect."""
    return float(1.0 - model_err / ref_err)


def pinball_loss(y, q_pred, q: float) -> float:
    diff = np.asarray(y) - np.asarray(q_pred)
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def interval_coverage(y, lo, hi) -> float:
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return float(np.mean((y >= lo) & (y <= hi)))


def evaluate_fold(
    Y: pd.DataFrame,
    point: pd.DataFrame,
    persistence: pd.DataFrame,
    lo: pd.DataFrame | None = None,
    hi: pd.DataFrame | None = None,
    storm_threshold: float | None = 2.5,
) -> pd.DataFrame:
    """One row per horizon. Columns of Y/point/persistence/lo/hi must be the same y_h{h} names."""
    rows = []
    for col in Y.columns:
        y, p, ref = Y[col].values, point[col].values, persistence[col].values
        row = {
            "horizon": int(col.split("h")[-1]),
            "n": len(y),
            "mae": mae(y, p),
            "rmse": rmse(y, p),
            "mae_persistence": mae(y, ref),
        }
        row["skill_vs_persistence"] = skill_score(row["mae"], row["mae_persistence"])
        if storm_threshold is not None:
            m = y >= storm_threshold
            row["n_storm"] = int(m.sum())
            row["mae_storm"] = mae(y[m], p[m]) if m.any() else np.nan
            row["mae_calm"] = mae(y[~m], p[~m]) if (~m).any() else np.nan
        if lo is not None and hi is not None:
            row["coverage"] = interval_coverage(y, lo[col].values, hi[col].values)
        rows.append(row)
    return pd.DataFrame(rows)

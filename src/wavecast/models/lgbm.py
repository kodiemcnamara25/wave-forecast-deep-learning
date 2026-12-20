"""LightGBM direct multi-horizon forecaster: one model per (horizon, quantile)."""
from __future__ import annotations

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd

from wavecast.evaluation.splits import split_train_val


class LGBMForecaster:
    def __init__(self, params: dict, quantiles: list[float], horizons: list[int],
                 early_stopping_rounds: int = 100, val_fraction: float = 0.1,
                 gap: int = 48, seed: int = 42):
        self.params, self.quantiles, self.horizons = params, quantiles, horizons
        self.esr, self.val_fraction, self.gap, self.seed = early_stopping_rounds, val_fraction, gap, seed
        self.models: dict[tuple[int, float], lgb.LGBMRegressor] = {}

    def fit(self, X: pd.DataFrame, Y: pd.DataFrame) -> "LGBMForecaster":
        warnings.filterwarnings("ignore", message=".*eval_set.*")  # API renamed across LightGBM versions
        pos = np.arange(len(X))
        tr, va = split_train_val(pos, self.val_fraction, self.gap)
        for h in self.horizons:
            y = Y[f"y_h{h}"].values
            for q in self.quantiles:
                m = lgb.LGBMRegressor(objective="quantile", alpha=q, random_state=self.seed, **self.params)
                m.fit(
                    X.iloc[tr], y[tr],
                    eval_set=[(X.iloc[va], y[va])],
                    callbacks=[lgb.early_stopping(self.esr, verbose=False)],
                )
                self.models[(h, q)] = m
        return self

    def predict(self, X: pd.DataFrame) -> dict[float, pd.DataFrame]:
        out = {}
        for q in self.quantiles:
            cols = {f"y_h{h}": self.models[(h, q)].predict(X) for h in self.horizons}
            out[q] = pd.DataFrame(cols, index=X.index)
        # Independently-trained quantile models can cross; sort them per row for a valid interval.
        qs = sorted(self.quantiles)
        for col in out[qs[0]].columns:
            stacked = np.sort(np.column_stack([out[q][col].values for q in qs]), axis=1)
            for i, q in enumerate(qs):
                out[q][col] = stacked[:, i]
        return out

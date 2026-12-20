"""Baselines every learned model must beat."""
from __future__ import annotations

import pandas as pd


def persistence_forecast(X: pd.DataFrame, horizons: list[int], current_col: str = "WVHT_lag0") -> pd.DataFrame:
    """Forecast = the wave height right now, for every horizon."""
    return pd.DataFrame({f"y_h{h}": X[current_col].values for h in horizons}, index=X.index)


class MonthHourClimatology:
    """Mean wave height by (month, hour) of the *valid* time, fit on training data only."""

    def fit(self, issue_times: pd.DatetimeIndex, Y: pd.DataFrame, horizons: list[int]) -> "MonthHourClimatology":
        self.horizons = horizons
        valid = pd.concat(
            [pd.Series(Y[f"y_h{h}"].values, index=issue_times + pd.Timedelta(hours=h)) for h in horizons]
        )
        key = pd.MultiIndex.from_arrays([valid.index.month, valid.index.hour])
        self.table = valid.groupby(key).mean()
        self.global_mean = float(valid.mean())
        return self

    def predict(self, issue_times: pd.DatetimeIndex) -> pd.DataFrame:
        out = {}
        for h in self.horizons:
            vt = issue_times + pd.Timedelta(hours=h)
            keys = list(zip(vt.month, vt.hour))
            out[f"y_h{h}"] = [self.table.get(k, self.global_mean) for k in keys]
        return pd.DataFrame(out, index=issue_times)

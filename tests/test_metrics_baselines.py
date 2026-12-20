import numpy as np
import pandas as pd

from wavecast.evaluation.metrics import interval_coverage, mae, pinball_loss, skill_score
from wavecast.features.engineering import build_features, build_targets, sample_index
from wavecast.models.baselines import MonthHourClimatology, persistence_forecast


def test_basic_metrics():
    assert mae([1, 2], [2, 4]) == 1.5
    assert skill_score(0.5, 1.0) == 0.5
    assert interval_coverage([1, 5], [0, 0], [2, 2]) == 0.5
    assert pinball_loss([1.0], [0.0], 0.9) > pinball_loss([1.0], [0.0], 0.1)


def test_persistence_equals_current_value(panel, cfg):
    idx = sample_index(panel, cfg)
    X = build_features(panel, cfg).reindex(idx)
    pers = persistence_forecast(X, cfg["horizons"])
    col = f"{cfg['target_station']}_WVHT"
    np.testing.assert_allclose(pers.iloc[:, 0].values, panel[col].reindex(idx).values)


def test_climatology_fits_and_predicts(panel, cfg):
    idx = sample_index(panel, cfg)
    Y = build_targets(panel, cfg).reindex(idx)
    clim = MonthHourClimatology().fit(idx, Y, cfg["horizons"])
    pred = clim.predict(idx[:10])
    assert pred.shape == (10, len(cfg["horizons"])) and pred.notna().all().all()

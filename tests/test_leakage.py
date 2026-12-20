"""Guards against the most common forecasting bug: using the future to predict the future."""
import numpy as np
import pandas as pd

from wavecast.evaluation.splits import make_folds
from wavecast.features.engineering import build_features, build_targets, sample_index
from wavecast.features.sequences import prepare_sequence_array


def test_features_at_t_do_not_depend_on_future(panel, cfg):
    t0 = 2000
    base = build_features(panel, cfg)
    perturbed = panel.copy()
    perturbed.iloc[t0 + 1 :] = perturbed.iloc[t0 + 1 :] * 5 + 100  # wreck everything after t0
    other = build_features(perturbed, cfg)
    pd.testing.assert_frame_equal(base.iloc[: t0 + 1], other.iloc[: t0 + 1])


def test_targets_are_future_values(panel, cfg):
    Y = build_targets(panel, cfg)
    col = f"{cfg['target_station']}_WVHT"
    h = cfg["horizons"][0]
    assert Y[f"y_h{h}"].iloc[100] == panel[col].iloc[100 + h]


def test_sample_index_has_all_targets_and_lookback(panel, cfg):
    idx = sample_index(panel, cfg)
    Y = build_targets(panel, cfg).reindex(idx)
    assert Y.notna().all().all()
    assert idx[0] >= panel.index[cfg["lookback"] - 1]


def test_scaler_uses_training_rows_only(panel, cfg):
    fit_mask = np.asarray(panel.index < "2020-06-01")
    a = prepare_sequence_array(panel, cfg, fit_mask)
    changed = panel.copy()
    changed.loc[changed.index >= "2020-06-01"] *= 10  # change only the non-training period
    b = prepare_sequence_array(changed, cfg, fit_mask)
    n_train = int(fit_mask.sum())
    # Standardized values in the training period are identical -> scaler never saw the changed data.
    np.testing.assert_allclose(a[:n_train, :5], b[:n_train, :5], rtol=1e-5, atol=1e-5)


def test_folds_are_chronological_with_gap(cfg):
    folds = make_folds(cfg["split"], pd.Timestamp("2021-01-31"))
    gap = pd.Timedelta(hours=cfg["split"]["gap_hours"])
    for f in folds:
        assert f.train_end <= f.test_start - gap
    starts = [f.test_start for f in folds]
    assert starts == sorted(starts)

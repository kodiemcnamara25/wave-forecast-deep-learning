"""Experiment runners. All models share the same sample index, folds and metrics."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wavecast.config import load_config
from wavecast.data.panel import load_panel
from wavecast.evaluation.metrics import evaluate_fold
from wavecast.evaluation.splits import make_folds, split_train_val
from wavecast.features.engineering import build_features, build_targets, sample_index
from wavecast.features.sequences import prepare_sequence_array
from wavecast.models.baselines import MonthHourClimatology, persistence_forecast


def prepare(root: Path, data_cfg: dict | None = None, config_path: str = "configs/data.yaml"):
    cfg = data_cfg or load_config(root / config_path)
    panel = load_panel(cfg, root)
    idx = sample_index(panel, cfg)
    X = build_features(panel, cfg).reindex(idx)
    Y = build_targets(panel, cfg).reindex(idx)
    folds = make_folds(cfg["split"], idx.max())
    return cfg, panel, idx, X, Y, folds


def _save(df: pd.DataFrame, cfg: dict, root: Path, name: str) -> Path:
    out = root / cfg["paths"]["reports"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"results_{name}.csv"
    df.to_csv(path, index=False)
    return path


def run_baselines(root: Path, **kw) -> pd.DataFrame:
    cfg, panel, idx, X, Y, folds = prepare(root, **kw)
    rows = []
    for fold in folds:
        tr, te = fold.masks(idx)
        if te.sum() == 0 or tr.sum() == 0:
            continue
        pers = persistence_forecast(X[te], cfg["horizons"])
        clim = MonthHourClimatology().fit(idx[tr], Y[tr], cfg["horizons"])
        for name, pred in [("persistence", pers), ("climatology", clim.predict(idx[te]))]:
            res = evaluate_fold(Y[te], pred, pers)
            res.insert(0, "model", name)
            res.insert(1, "fold", fold.name)
            rows.append(res)
    out = pd.concat(rows, ignore_index=True)
    print(_save(out, cfg, root, "baselines"))
    return out


def run_lgbm(root: Path, lgbm_cfg_path: str = "configs/lgbm.yaml", **kw) -> pd.DataFrame:
    from wavecast.models.lgbm import LGBMForecaster

    cfg, panel, idx, X, Y, folds = prepare(root, **kw)
    lcfg = load_config(root / lgbm_cfg_path)
    rows = []
    for fold in folds:
        tr, te = fold.masks(idx)
        if te.sum() == 0 or tr.sum() == 0:
            continue
        print(f"[lgbm] fold {fold.name}: train={tr.sum()} test={te.sum()}")
        model = LGBMForecaster(
            lcfg["params"], lcfg["quantiles"], cfg["horizons"],
            lcfg["early_stopping_rounds"], lcfg["val_fraction"], cfg["split"]["gap_hours"], lcfg["seed"],
        ).fit(X[tr], Y[tr])
        preds = model.predict(X[te])
        qs = sorted(lcfg["quantiles"])
        pers = persistence_forecast(X[te], cfg["horizons"])
        res = evaluate_fold(Y[te], preds[0.5], pers, lo=preds[qs[0]], hi=preds[qs[-1]])
        res.insert(0, "model", "lightgbm")
        res.insert(1, "fold", fold.name)
        rows.append(res)
    out = pd.concat(rows, ignore_index=True)
    print(_save(out, cfg, root, "lgbm"))
    return out


def run_lstm(root: Path, lstm_cfg_path: str = "configs/lstm.yaml", only_test_fold: bool = False,
             max_epochs: int | None = None, seeds: list[int] | None = None, **kw) -> pd.DataFrame:
    from wavecast.features.windows import WindowDataset
    from wavecast.models.lstm import build_model
    from wavecast.training import trainer

    cfg, panel, idx, X, Y, folds = prepare(root, **kw)
    mcfg = load_config(root / lstm_cfg_path)
    if max_epochs:
        mcfg["epochs"] = max_epochs
    quantiles = sorted(mcfg["quantiles"])
    median_i = quantiles.index(0.5)
    horizons = cfg["horizons"]
    pos_all = panel.index.get_indexer(idx)
    cols = [f"y_h{h}" for h in horizons]
    rows = []

    for fold in folds:
        if only_test_fold and fold.name != "test":
            continue
        tr, te = fold.masks(idx)
        if te.sum() == 0 or tr.sum() == 0:
            continue
        # Scaler statistics come only from the training period.
        fit_mask = np.asarray(panel.index <= fold.train_end)
        arr = prepare_sequence_array(panel, cfg, fit_mask)

        tr_pos_local = np.flatnonzero(tr)
        fit_local, val_local = split_train_val(tr_pos_local, mcfg["val_fraction"], cfg["split"]["gap_hours"])
        te_local = np.flatnonzero(te)

        def ds(local):
            return WindowDataset(arr, Y[cols].to_numpy()[local], pos_all[local], cfg["lookback"])

        train_ds, val_ds, test_ds = ds(fit_local), ds(val_local), ds(te_local)
        pers = persistence_forecast(X[te], horizons)

        for seed in (seeds or mcfg["seeds"]):
            print(f"[lstm] fold {fold.name} seed {seed}: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")
            trainer.set_seed(seed)
            model = build_model(mcfg["model"], arr.shape[1], len(horizons), len(quantiles), mcfg)
            trainer.fit(model, train_ds, val_ds, mcfg, quantiles)
            pred = trainer.predict(model, test_ds)  # [N, H, Q]
            to_df = lambda q_i: pd.DataFrame(pred[:, :, q_i], index=idx[te], columns=cols)  # noqa: E731
            res = evaluate_fold(Y[te], to_df(median_i), pers, lo=to_df(0), hi=to_df(len(quantiles) - 1))
            res.insert(0, "model", mcfg["model"])
            res.insert(1, "fold", fold.name)
            res.insert(2, "seed", seed)
            rows.append(res)
    out = pd.concat(rows, ignore_index=True)
    print(_save(out, cfg, root, mcfg["model"]))
    return out


def summarize(root: Path, config_path: str = "configs/data.yaml") -> pd.DataFrame:
    """Combine all results_*.csv into one comparison table (mean over folds and seeds)."""
    cfg = load_config(root / config_path)
    frames = [pd.read_csv(p) for p in sorted((root / cfg["paths"]["reports"]).glob("results_*.csv"))]
    allres = pd.concat(frames, ignore_index=True)
    cols = [c for c in ["mae", "rmse", "skill_vs_persistence", "coverage"] if c in allres.columns]
    return allres.groupby(["model", "fold", "horizon"])[cols].mean().round(4).reset_index()

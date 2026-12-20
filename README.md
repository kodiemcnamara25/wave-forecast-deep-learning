# wave-forecast-deep-learning

Multi-horizon **significant wave height** forecasting (+6h, +12h, +24h, +48h) from NOAA NDBC buoy data.
The goal is an honest benchmark of where deep learning helps and where it doesn't:

| Model | Role |
|---|---|
| Persistence, month/hour climatology | Baselines every model must beat |
| LightGBM (point + quantile) | Strong tabular baseline on lag/rolling features |
| PyTorch LSTM (quantile) | First deep model, custom training loop |
| TCN, Transformer | *Planned* (plug into `models/lstm.py:build_model`) |

All models share the **same sample index, rolling-origin folds, and metrics**, so results are directly comparable.

## Results

_To be filled in after running the experiments: results table, skill vs. persistence by horizon, storm vs. calm error, interval coverage, and a short "lessons learned" section._

## Quickstart (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

python -m wavecast.cli download     # NDBC raw files -> data/raw
python -m wavecast.cli build        # -> data/processed/panel.parquet
python -m wavecast.cli baselines
python -m wavecast.cli lgbm
python -m wavecast.cli lstm --test-only --seeds 0 --epochs 5   # quick smoke test
python -m wavecast.cli lstm         # all folds, 3 seeds (slower)
python -m wavecast.cli summary      # combined comparison table
pytest
```

Stations, years, horizons and split dates live in `configs/data.yaml`. Check station availability and
coverage on [ndbc.noaa.gov](https://www.ndbc.noaa.gov/) before downloading; buoys go offline and some only have short records.

## Design decisions

- **No leakage:** features at issue time `t` use only data at or before `t`; scaler statistics are fit on the training period only; folds are chronological with a gap >= the longest horizon. `tests/test_leakage.py` enforces this.
- **Missing data:** NDBC sentinels (99, 999, 9999) become NaN via physical-range checks; forward fill is capped at 3 hours; a missingness flag is passed to sequence models.
- **Directions** are encoded as sin/cos, never raw degrees.
- **Fair comparison:** one shared sample index (lookback available and all horizon targets observed).
- **Probabilistic forecasts:** 10/50/90% quantiles; the median is the point forecast and the 10-90 band is checked for coverage.
- **Seeds:** deep models run multiple seeds; report mean and spread.

## Layout

```
configs/            data, LightGBM and LSTM settings
src/wavecast/
  data/             download, parse, panel assembly
  features/         tabular features, sequence arrays, window dataset
  models/           baselines, LightGBM, LSTM
  training/         PyTorch training loop
  evaluation/       splits, metrics
  experiments.py    runners shared by the CLI
  cli.py
tests/              parsing, leakage, metrics
```

## Data

NOAA National Data Buoy Center historical standard meteorological data (U.S. government work, public domain).

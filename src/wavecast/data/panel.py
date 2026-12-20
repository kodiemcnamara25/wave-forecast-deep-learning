"""Assemble a wide hourly panel (one column per station-variable) and cache it as parquet."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from wavecast.data.parse import parse_station_files


def build_panel(cfg: dict, root: Path) -> pd.DataFrame:
    raw_dir = root / cfg["paths"]["raw"]
    stations = [cfg["target_station"], *cfg["neighbor_stations"]]
    parts = []
    for st in stations:
        files = sorted(raw_dir.glob(f"{st}h*.txt.gz"))
        if not files:
            print(f"[warn] no raw files for station {st}; skipping")
            continue
        df = parse_station_files(files)
        df.columns = [f"{st}_{c}" for c in df.columns]
        parts.append(df)
    panel = pd.concat(parts, axis=1).sort_index()
    full_idx = pd.date_range(panel.index.min(), panel.index.max(), freq="1h")
    return panel.reindex(full_idx).rename_axis("time")


def save_panel(panel: pd.DataFrame, cfg: dict, root: Path) -> Path:
    out = root / cfg["paths"]["processed"]
    out.mkdir(parents=True, exist_ok=True)
    path = out / "panel.parquet"
    panel.to_parquet(path)
    return path


def load_panel(cfg: dict, root: Path) -> pd.DataFrame:
    return pd.read_parquet(root / cfg["paths"]["processed"] / "panel.parquet")

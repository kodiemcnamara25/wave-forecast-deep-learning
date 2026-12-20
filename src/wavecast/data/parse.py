"""Parse NDBC stdmet files into clean hourly DataFrames."""
from __future__ import annotations

import gzip
import io
from pathlib import Path

import numpy as np
import pandas as pd

# Physical validity bounds. NDBC marks missing data with sentinels (99, 999, 9999);
# anything outside these bounds is treated as missing.
VALID_RANGES = {
    "WDIR": (0, 360),
    "MWD": (0, 360),
    "WSPD": (0, 60),
    "GST": (0, 80),
    "WVHT": (0, 25),
    "DPD": (0, 30),
    "APD": (0, 30),
    "PRES": (850, 1100),
    "ATMP": (-40, 50),
    "WTMP": (-5, 40),
}
RENAME = {"WD": "WDIR", "BAR": "PRES"}
DIRECTION_COLS = ["WDIR", "MWD"]


def _open_text(path: Path) -> str:
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            return f.read()
    return path.read_text(encoding="utf-8", errors="replace")


def parse_ndbc_text(text: str) -> pd.DataFrame:
    """Parse the text of one NDBC stdmet file (handles old and new header layouts)."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    header = lines[0].lstrip("#").split()
    start = 2 if len(lines) > 1 and lines[1].startswith("#") else 1  # units line
    body = "\n".join(lines[start:])
    df = pd.read_csv(io.StringIO(body), sep=r"\s+", header=None, names=header, engine="python")
    df = df.rename(columns=RENAME)

    year_col = "YYYY" if "YYYY" in df.columns else "YY"
    year = df[year_col].astype(int)
    year = year.where(year >= 100, year + 1900)
    minute = df["mm"] if "mm" in df.columns else 0
    ts = pd.to_datetime(
        {"year": year, "month": df["MM"], "day": df["DD"], "hour": df["hh"], "minute": minute},
        errors="coerce",
    )
    df = df.drop(columns=[c for c in [year_col, "MM", "DD", "hh", "mm"] if c in df.columns])
    df.index = ts
    df = df[~df.index.isna()]
    df.index.name = "time"
    return df.apply(pd.to_numeric, errors="coerce")


def clean_and_encode(df: pd.DataFrame) -> pd.DataFrame:
    """Null out invalid values and encode directions as sin/cos (never raw degrees)."""
    df = df.copy()
    for col, (lo, hi) in VALID_RANGES.items():
        if col in df.columns:
            df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan
    for col in DIRECTION_COLS:
        if col in df.columns:
            rad = np.deg2rad(df[col])
            df[f"{col}_sin"] = np.sin(rad)
            df[f"{col}_cos"] = np.cos(rad)
            df = df.drop(columns=col)
    return df


def to_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Average to a regular hourly grid (sin/cos are averaged, which is safe for directions)."""
    df = df[~df.index.duplicated(keep="first")].sort_index()
    return df.resample("1h").mean()


def parse_station_files(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for p in sorted(paths):
        try:
            frames.append(to_hourly(clean_and_encode(parse_ndbc_text(_open_text(p)))))
        except Exception as e:  # keep going; a single malformed year should not kill the build
            print(f"  [warn] could not parse {p.name}: {e}")
    if not frames:
        raise RuntimeError("No files parsed")
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="first")].resample("1h").mean()

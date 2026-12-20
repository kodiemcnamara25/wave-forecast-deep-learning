"""Download NDBC historical standard meteorological files (public domain)."""
from __future__ import annotations

import time
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://www.ndbc.noaa.gov/data/historical/stdmet/{station}h{year}.txt.gz"


def download_station_year(station: str, year: int, out_dir: Path, retries: int = 3) -> Path | None:
    """Download one station-year file. Returns None if NDBC has no such file (404)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{station}h{year}.txt.gz"
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    url = BASE_URL.format(station=station, year=year)
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "wavecast/0.1 (research)"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                out_path.write_bytes(resp.read())
            return out_path
        except urllib.error.HTTPError as e:
            if e.code == 404:
                print(f"  [skip] {station} {year}: not available")
                return None
            print(f"  [retry {attempt}/{retries}] {station} {year}: HTTP {e.code}")
        except urllib.error.URLError as e:
            print(f"  [retry {attempt}/{retries}] {station} {year}: {e.reason}")
        time.sleep(2 * attempt)
    print(f"  [fail] {station} {year}")
    return None


def download_all(stations: list[str], years: list[int], out_dir: Path) -> list[Path]:
    paths = []
    for st in stations:
        print(f"Station {st}")
        for yr in years:
            p = download_station_year(st, yr, out_dir)
            if p is not None:
                paths.append(p)
    return paths

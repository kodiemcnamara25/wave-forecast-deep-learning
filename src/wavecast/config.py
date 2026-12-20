from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def repo_root() -> Path:
    # src/wavecast/config.py -> repo root is three levels up
    return Path(__file__).resolve().parents[2]

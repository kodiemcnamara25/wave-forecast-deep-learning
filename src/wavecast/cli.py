"""Command line entry point:  python -m wavecast.cli <command>"""
from __future__ import annotations

import argparse

from wavecast import experiments
from wavecast.config import load_config, repo_root
from wavecast.data.download import download_all
from wavecast.data.panel import build_panel, save_panel


def main() -> None:
    p = argparse.ArgumentParser(prog="wavecast")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="Download NDBC raw files")
    sub.add_parser("build", help="Parse raw files into data/processed/panel.parquet")
    sub.add_parser("baselines", help="Persistence + climatology")
    sub.add_parser("lgbm", help="LightGBM point + quantile forecasts")
    lstm = sub.add_parser("lstm", help="PyTorch LSTM (quantile)")
    lstm.add_argument("--test-only", action="store_true", help="Skip CV folds, run only the final test fold")
    lstm.add_argument("--epochs", type=int, default=None)
    lstm.add_argument("--seeds", type=int, nargs="*", default=None)
    sub.add_parser("summary", help="Combine results_*.csv into one table")
    args = p.parse_args()

    root = repo_root()
    cfg = load_config(root / "configs/data.yaml")

    if args.cmd == "download":
        stations = [cfg["target_station"], *cfg["neighbor_stations"]]
        years = list(range(cfg["start_year"], cfg["end_year"] + 1))
        download_all(stations, years, root / cfg["paths"]["raw"])
    elif args.cmd == "build":
        panel = build_panel(cfg, root)
        print(save_panel(panel, cfg, root), panel.shape)
    elif args.cmd == "baselines":
        print(experiments.run_baselines(root).groupby(["model", "fold", "horizon"]).mean(numeric_only=True).round(3))
    elif args.cmd == "lgbm":
        print(experiments.run_lgbm(root).round(3).to_string(index=False))
    elif args.cmd == "lstm":
        print(experiments.run_lstm(root, only_test_fold=args.test_only, max_epochs=args.epochs,
                                   seeds=args.seeds).round(3).to_string(index=False))
    elif args.cmd == "summary":
        print(experiments.summarize(root).to_string(index=False))


if __name__ == "__main__":
    main()

"""Train a single LSTM forecasting model from a YAML config.

Usage:
    python scripts/train.py --config configs/baseline.yaml
    python scripts/train.py --config configs/baseline.yaml hidden_dim=256 dropout=0.2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make src/ importable when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lstm_nl.config import apply_overrides, load_config  # noqa: E402
from lstm_nl.training.loop import train_one_run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--data", default="data/raw/combined_nl_load.parquet", help="Cached load Parquet")
    parser.add_argument("--runs-root", default="runs")
    parser.add_argument("--device", default=None, choices=[None, "cpu", "mps", "cuda"])
    parser.add_argument("overrides", nargs="*", help="key=value pairs, e.g. hidden_dim=256")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.overrides:
        cfg = apply_overrides(cfg, args.overrides)

    art = train_one_run(cfg, raw_load_path=args.data, runs_root=args.runs_root, device=args.device)
    print(f"Run complete: {art.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

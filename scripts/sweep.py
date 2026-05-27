"""Run a hyperparameter sweep: each grid combination becomes one training run.

Usage:
    python scripts/sweep.py --config configs/sweep_lr.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

# Make src/ importable when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lstm_nl.config import expand_sweep  # noqa: E402
from lstm_nl.training.loop import train_one_run  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to sweep YAML (with `base:` and `grid:`)")
    parser.add_argument("--data", default="data/raw/combined_nl_load.parquet")
    parser.add_argument("--runs-root", default="runs")
    parser.add_argument("--device", default=None, choices=[None, "cpu", "mps", "cuda"])
    args = parser.parse_args()

    spec = yaml.safe_load(Path(args.config).read_text())
    if "base" not in spec or "grid" not in spec:
        print("ERROR: sweep config must have top-level 'base' and 'grid' keys.", file=sys.stderr)
        return 2

    configs = expand_sweep(spec["base"], spec["grid"])
    print(f"Sweep: {len(configs)} runs")
    for i, cfg in enumerate(configs, 1):
        print(f"\n=== [{i}/{len(configs)}] {cfg.run_name} ===")
        art = train_one_run(cfg, raw_load_path=args.data, runs_root=args.runs_root, device=args.device)
        print(f"-> {art.run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

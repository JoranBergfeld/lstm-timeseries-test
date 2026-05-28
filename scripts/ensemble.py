"""Ensemble multiple trained runs by averaging their test-set predictions.

Each input run must use the SAME data split boundaries (train_start, train_end,
val_end) so that the test sets line up window-for-window. The script asserts
this by checking that the per-window targets match across runs.

Usage:
    python scripts/ensemble.py --runs runs/RUN1 runs/RUN2 runs/RUN3 ...
    python scripts/ensemble.py --runs runs/RUN1 runs/RUN2 --out ensemble.json
    python scripts/ensemble.py --runs-glob 'runs/*__ensemble_mixup02_*'
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lstm_nl.eval.forecast import evaluate_run_on_test_set  # noqa: E402
from lstm_nl.eval.metrics import mae, mape, per_horizon_mae, rmse  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--runs", nargs="+", help="Run directories to ensemble")
    g.add_argument("--runs-glob", help="Glob pattern for run directories")
    parser.add_argument(
        "--data",
        default="data/raw/combined_nl_load.parquet",
        help="Cached load Parquet (default data/raw/combined_nl_load.parquet)",
    )
    parser.add_argument("--out", default=None, help="If set, write JSON metrics here")
    parser.add_argument("--device", default=None, choices=[None, "cpu", "mps", "cuda"])
    args = parser.parse_args()

    run_dirs = sorted(args.runs) if args.runs else sorted(glob.glob(args.runs_glob))
    if len(run_dirs) < 2:
        print(f"ERROR: need at least 2 runs to ensemble; got {len(run_dirs)}", file=sys.stderr)
        return 2

    print(f"Ensembling {len(run_dirs)} runs:")
    for d in run_dirs:
        print(f"  - {d}")

    evals = []
    target_ref = None
    starts_ref = None
    per_run_metrics = []
    for d in run_dirs:
        print(f"\nEvaluating {d} ...")
        ev = evaluate_run_on_test_set(d, raw_load_path=args.data, device=args.device)
        if target_ref is None:
            target_ref = ev.target_mw
            starts_ref = ev.window_starts
        else:
            assert ev.target_mw.shape == target_ref.shape, (
                f"shape mismatch: {d} has {ev.target_mw.shape}, expected {target_ref.shape}"
            )
            assert torch.allclose(ev.target_mw, target_ref, atol=1e-3), (
                f"target mismatch: {d}'s test targets differ from the first run's. "
                f"Check that all runs share the same train_start/train_end/val_end."
            )
        evals.append(ev)
        # Per-run metrics for the summary
        per_run_metrics.append({
            "run_dir": ev.run_dir,
            "mae": mae(ev.pred_mw, ev.target_mw),
            "rmse": rmse(ev.pred_mw, ev.target_mw),
            "mape": mape(ev.pred_mw, ev.target_mw),
        })

    # Stack predictions: (n_models, n_windows, forecast_horizon) → average → (n_windows, H)
    stacked = torch.stack([e.pred_mw for e in evals], dim=0)
    ensemble_pred = stacked.mean(dim=0)

    summary = {
        "n_models": len(evals),
        "ensemble": {
            "mae": mae(ensemble_pred, target_ref),
            "rmse": rmse(ensemble_pred, target_ref),
            "mape": mape(ensemble_pred, target_ref),
            "per_horizon_mae": per_horizon_mae(ensemble_pred, target_ref).tolist(),
        },
        "per_run": per_run_metrics,
    }

    print("\n=== ENSEMBLE RESULTS ===")
    print(f"{'run':<55} {'mae':>8} {'mape':>7}")
    print("-" * 75)
    for m in per_run_metrics:
        name = Path(m["run_dir"]).name
        print(f"{name:<55} {m['mae']:>8.1f} {m['mape']*100:>6.2f}%")
    print("-" * 75)
    print(f"{'ENSEMBLE (mean of predictions)':<55} "
          f"{summary['ensemble']['mae']:>8.1f} {summary['ensemble']['mape']*100:>6.2f}%")

    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))
        print(f"\nWrote {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Loaders for run artifact directories — consumed by the dashboard and notebook."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict

import pandas as pd
import yaml

from lstm_nl.config import Config


class RunSummary(TypedDict):
    run_name: str
    run_dir: str
    timestamp: str
    n_epochs_trained: int
    best_val_loss: float
    final_mae: float | None
    final_rmse: float | None
    final_mape: float | None
    config: dict[str, Any]


def _is_run_dir(p: Path) -> bool:
    return p.is_dir() and (p / "config.yaml").exists() and (p / "metrics.jsonl").exists()


def list_runs(runs_root: str | Path) -> list[RunSummary]:
    runs_root = Path(runs_root)
    if not runs_root.exists():
        return []
    rows: list[RunSummary] = []
    for d in sorted(runs_root.iterdir()):
        if not _is_run_dir(d):
            continue
        cfg = yaml.safe_load((d / "config.yaml").read_text())
        metrics_lines = (d / "metrics.jsonl").read_text().strip().split("\n")
        metrics = [json.loads(line) for line in metrics_lines if line]
        best_val = min((m["val_loss"] for m in metrics), default=float("inf"))
        final = {}
        fp = d / "final_metrics.json"
        if fp.exists():
            final = json.loads(fp.read_text())
        ts = d.name.split("__", 1)[0]
        rows.append(
            {
                "run_name": cfg.get("run_name", d.name),
                "run_dir": str(d),
                "timestamp": ts,
                "n_epochs_trained": len(metrics),
                "best_val_loss": best_val,
                "final_mae": final.get("mae"),
                "final_rmse": final.get("rmse"),
                "final_mape": final.get("mape"),
                "config": cfg,
            }
        )
    return rows


def load_run(run_dir: str | Path) -> dict[str, Any]:
    """Return everything needed to render a run: config, metrics rows, final metrics, sample forecasts."""
    d = Path(run_dir)
    cfg = Config(**yaml.safe_load((d / "config.yaml").read_text()))
    metrics = [json.loads(line) for line in (d / "metrics.jsonl").read_text().strip().split("\n") if line]
    final = {}
    if (d / "final_metrics.json").exists():
        final = json.loads((d / "final_metrics.json").read_text())
    samples = None
    if (d / "sample_forecasts.parquet").exists():
        samples = pd.read_parquet(d / "sample_forecasts.parquet")
    return {
        "run_dir": str(d),
        "config": cfg,
        "metrics": metrics,
        "final_metrics": final,
        "sample_forecasts": samples,
    }


def compare_runs(run_dirs: list[str | Path]) -> dict[str, Any]:
    """Return loss curves and final metrics for multiple runs side by side."""
    out = {}
    for rd in run_dirs:
        p = Path(rd)
        out[p.name] = load_run(p)
    return out

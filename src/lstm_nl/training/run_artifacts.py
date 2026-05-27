"""Owns the on-disk layout of a single training run.

A run directory contains:
    config.yaml              # resolved Config
    metrics.jsonl            # one JSON line per epoch
    final_metrics.json       # test-set MAE/RMSE/MAPE/per-horizon
    checkpoint_best.pt       # best-val-loss model weights
    scaler.json              # Scaler stats from training set
    sample_forecasts.parquet # val-set predictions vs actuals (timestamp, pred[24], actual[24])
    train.log                # plain-text log
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import yaml

from lstm_nl.config import Config


@dataclass
class RunArtifacts:
    run_dir: Path
    config: Config

    @classmethod
    def create(cls, runs_root: str | Path, config: Config) -> "RunArtifacts":
        runs_root = Path(runs_root)
        runs_root.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = runs_root / f"{ts}__{config.run_name}"
        run_dir.mkdir(parents=True, exist_ok=False)
        art = cls(run_dir=run_dir, config=config)
        art._write_config()
        return art

    def _write_config(self) -> None:
        (self.run_dir / "config.yaml").write_text(yaml.safe_dump(self.config.model_dump(), sort_keys=False))

    def append_epoch_metrics(self, row: dict[str, Any]) -> None:
        with (self.run_dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    def save_best_checkpoint(self, model: torch.nn.Module) -> None:
        torch.save(model.state_dict(), self.run_dir / "checkpoint_best.pt")

    def save_scaler(self, scaler) -> None:
        scaler.to_json(self.run_dir / "scaler.json")

    def save_final_metrics(self, metrics: dict[str, Any]) -> None:
        (self.run_dir / "final_metrics.json").write_text(json.dumps(metrics, indent=2))

    def save_sample_forecasts(
        self,
        *,
        timestamps: pd.DatetimeIndex,
        predicted: list[list[float]],
        actual: list[list[float]],
    ) -> None:
        df = pd.DataFrame(
            {
                "window_start": timestamps,
                "predicted": predicted,
                "actual": actual,
            }
        )
        df.to_parquet(self.run_dir / "sample_forecasts.parquet")

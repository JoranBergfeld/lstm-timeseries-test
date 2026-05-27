"""Tests for the per-run artifact directory."""
import json
from pathlib import Path

import torch

from lstm_nl.config import Config
from lstm_nl.training.run_artifacts import RunArtifacts


def _cfg(name: str = "test") -> Config:
    return Config(run_name=name, n_epochs=1, hidden_dim=8, n_layers=1)


def test_creates_timestamped_directory(tmp_path: Path):
    art = RunArtifacts.create(tmp_path, _cfg("smoke"))
    assert art.run_dir.exists()
    assert art.run_dir.name.endswith("__smoke")
    assert art.run_dir.parent == tmp_path


def test_writes_config_yaml(tmp_path: Path):
    art = RunArtifacts.create(tmp_path, _cfg("c"))
    cfg_text = (art.run_dir / "config.yaml").read_text()
    assert "run_name: c" in cfg_text
    assert "hidden_dim: 8" in cfg_text


def test_append_metrics(tmp_path: Path):
    art = RunArtifacts.create(tmp_path, _cfg())
    art.append_epoch_metrics({"epoch": 1, "train_loss": 0.5, "val_loss": 0.6, "lr": 1e-3})
    art.append_epoch_metrics({"epoch": 2, "train_loss": 0.4, "val_loss": 0.55, "lr": 1e-3})
    lines = (art.run_dir / "metrics.jsonl").read_text().strip().split("\n")
    assert len(lines) == 2
    assert json.loads(lines[0])["epoch"] == 1


def test_save_and_load_checkpoint(tmp_path: Path):
    art = RunArtifacts.create(tmp_path, _cfg())
    model = torch.nn.Linear(4, 2)
    art.save_best_checkpoint(model)
    assert (art.run_dir / "checkpoint_best.pt").exists()
    loaded = torch.nn.Linear(4, 2)
    loaded.load_state_dict(torch.load(art.run_dir / "checkpoint_best.pt", weights_only=True))


def test_save_final_metrics(tmp_path: Path):
    art = RunArtifacts.create(tmp_path, _cfg())
    art.save_final_metrics({"mae": 100.0, "rmse": 150.0, "mape": 0.05, "per_horizon_mae": [10, 20, 30]})
    d = json.loads((art.run_dir / "final_metrics.json").read_text())
    assert d["mae"] == 100.0
    assert d["per_horizon_mae"] == [10, 20, 30]


from lstm_nl.analysis.runs import list_runs, load_run as analysis_load_run


def test_list_runs_finds_artifact_dirs(tmp_path: Path):
    # Two run dirs (created via RunArtifacts)
    a = RunArtifacts.create(tmp_path, _cfg("a"))
    b = RunArtifacts.create(tmp_path, _cfg("b"))
    a.append_epoch_metrics({"epoch": 1, "train_loss": 0.5, "val_loss": 0.6, "lr": 1e-3})
    b.append_epoch_metrics({"epoch": 1, "train_loss": 0.4, "val_loss": 0.5, "lr": 1e-3})
    # A non-run directory should be ignored
    (tmp_path / "not_a_run").mkdir()

    rows = list_runs(tmp_path)
    names = {r["run_name"] for r in rows}
    assert names == {"a", "b"}
    for r in rows:
        assert "best_val_loss" in r
        assert r["best_val_loss"] > 0


def test_load_run_returns_full_payload(tmp_path: Path):
    a = RunArtifacts.create(tmp_path, _cfg("z"))
    a.append_epoch_metrics({"epoch": 1, "train_loss": 0.5, "val_loss": 0.6, "lr": 1e-3})
    a.save_final_metrics({"mae": 100.0, "rmse": 150.0, "mape": 0.05, "per_horizon_mae": [10] * 24})
    payload = analysis_load_run(a.run_dir)
    assert payload["config"].run_name == "z"
    assert len(payload["metrics"]) == 1
    assert payload["final_metrics"]["mae"] == 100.0

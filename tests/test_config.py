"""Tests for config loading and CLI overrides."""
from pathlib import Path

import pytest

from lstm_nl.config import load_config, apply_overrides, expand_sweep


def test_load_minimal_yaml(tmp_path: Path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text(
        "run_name: smoke\n"
        "hidden_dim: 64\n"
        "n_layers: 1\n"
        "n_epochs: 2\n"
    )
    cfg = load_config(cfg_path)
    assert cfg.run_name == "smoke"
    assert cfg.hidden_dim == 64
    assert cfg.n_layers == 1
    assert cfg.n_epochs == 2
    # Defaults applied
    assert cfg.input_seq_len == 168
    assert cfg.forecast_horizon == 24
    assert cfg.optimizer == "adamw"
    assert cfg.loss_function == "mse"
    assert cfg.gradient_clip_norm == 1.0
    assert cfg.seed == 42


def test_apply_overrides_typed(tmp_path: Path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text("run_name: base\n")
    cfg = load_config(cfg_path)
    cfg2 = apply_overrides(cfg, ["hidden_dim=256", "dropout=0.2", "loss_function=huber"])
    assert cfg2.hidden_dim == 256
    assert cfg2.dropout == 0.2
    assert cfg2.loss_function == "huber"
    # Original untouched
    assert cfg.hidden_dim == 128


def test_invalid_optimizer_rejected(tmp_path: Path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text("run_name: x\noptimizer: nope\n")
    with pytest.raises(ValueError, match="optimizer"):
        load_config(cfg_path)


def test_override_invalid_value_rejected(tmp_path: Path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text("run_name: x\n")
    cfg = load_config(cfg_path)
    with pytest.raises(ValueError, match="override"):
        apply_overrides(cfg, ["optimizer=nope"])


def test_empty_yaml_rejected(tmp_path: Path):
    cfg_path = tmp_path / "empty.yaml"
    cfg_path.write_text("")
    with pytest.raises(ValueError, match="empty or not a YAML mapping"):
        load_config(cfg_path)


def test_override_unknown_key_rejected(tmp_path: Path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text("run_name: x\n")
    cfg = load_config(cfg_path)
    with pytest.raises(ValueError, match="unknown"):
        apply_overrides(cfg, ["not_a_field=1"])


def test_expand_sweep_two_axes():
    base = {"run_name": "s", "hidden_dim": 128, "n_epochs": 2}
    grid = {"learning_rate": [1e-3, 3e-3], "dropout": [0.0, 0.1]}
    configs = expand_sweep(base, grid)
    assert len(configs) == 4  # 2 x 2
    # Each is a valid Config
    lrs = sorted({c.learning_rate for c in configs})
    drops = sorted({c.dropout for c in configs})
    assert lrs == [1e-3, 3e-3]
    assert drops == [0.0, 0.1]
    # run_name is suffixed so each is unique
    names = {c.run_name for c in configs}
    assert len(names) == 4
    for n in names:
        assert n.startswith("s__")


def test_expand_sweep_single_axis():
    base = {"run_name": "s"}
    grid = {"hidden_dim": [32, 64, 128]}
    configs = expand_sweep(base, grid)
    assert len(configs) == 3
    assert sorted(c.hidden_dim for c in configs) == [32, 64, 128]


def test_extended_calendar_defaults_false():
    from lstm_nl.config import Config
    cfg = Config(run_name="t")
    assert cfg.extended_calendar is False


def test_extended_calendar_can_be_set_true():
    from lstm_nl.config import Config
    cfg = Config(run_name="t", extended_calendar=True)
    assert cfg.extended_calendar is True

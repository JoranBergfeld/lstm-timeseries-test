# LSTM Forecaster for Dutch Electricity — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an LSTM forecaster for Dutch national electricity demand (hourly ENTSO-E data, 168h → 24h forecast), implementing the LSTM cell from scratch in PyTorch (autograd only, no `nn.LSTM` / `nn.LSTMCell`), with experiment tracking, configurable hyperparameters, and a Streamlit dashboard for comparing runs.

**Architecture:** PyTorch `nn.Module` wrapping a hand-written `LSTMCell` that does its own gate math, stacked into a `LSTMForecaster` that loops over input timesteps and projects the final hidden state to a 24-dim output vector. Training loop driven by YAML configs with CLI overrides; every run writes a self-contained artifact directory; the dashboard reads those directories directly (no database).

**Tech Stack:** Python 3.12, PyTorch (CPU, MPS later), NumPy, Pandas, Pyarrow, `entsoe-py`, `holidays`, Pydantic, PyYAML, Streamlit, Matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-05-27-lstm-nl-electricity-design.md`

**Scope:** This plan covers Milestones M1–M4 from the spec (data pipeline → hand-built LSTM cell → full training infra → dashboard). M5 (hyperparameter exploration) is operational work — running configs, not building features — and needs no separate plan. M6 (pure-NumPy port) and M7 (website integration) are optional and get their own plans if pursued.

---

## File Structure

Created in this plan:

```
.env.example
.gitignore
README.md
pyproject.toml

configs/
  baseline.yaml
  wider_hidden.yaml
  more_layers.yaml
  sweep_lr.yaml

scripts/
  fetch_data.py            # initial backfill + incremental ENTSO-E update
  train.py                 # single training run from a config
  sweep.py                 # multi-run grid/random search
  forecast.py              # produce tomorrow's forecast from a trained run

src/lstm_nl/
  __init__.py
  config.py                # pydantic schema, YAML load, CLI overrides
  data/
    __init__.py
    entsoe.py              # entsoe-py wrapper + caching
    features.py            # calendar features, holiday flag, scaler
    dataset.py             # PyTorch Dataset, sliding windows
  model/
    __init__.py
    cell.py                # LSTMCell — THE hand-built piece
    forecaster.py          # LSTMForecaster (stacks cells, output head)
  training/
    __init__.py
    losses.py              # MSE/MAE/Huber selector
    optim.py               # optimizer + scheduler builder
    early_stopping.py
    run_artifacts.py       # write config, metrics.jsonl, checkpoint, scaler
    loop.py                # train_one_run(config) → run_dir
  eval/
    __init__.py
    metrics.py             # MAE, MAPE, RMSE, per-horizon
    forecast.py            # load a run, fetch latest, produce 24h forecast
  analysis/
    __init__.py
    runs.py                # load_run, list_runs, compare_runs

dashboard/
  app.py                   # Streamlit, 4 pages

notebooks/
  explore_runs.ipynb       # ad-hoc analysis skeleton

tests/
  __init__.py
  test_config.py
  test_features.py
  test_entsoe.py
  test_dataset.py
  test_cell.py             # parity vs nn.LSTMCell — the central correctness check
  test_forecaster.py
  test_metrics.py
  test_losses.py
  test_run_artifacts.py
  test_early_stopping.py
```

Created at runtime (gitignored):
- `data/raw/entsoe_nl_load.parquet`
- `runs/<timestamp>__<run_name>/`

---

# Milestone 1 — Data Pipeline

## Task 1: Project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `README.md`
- Create: `src/lstm_nl/__init__.py`
- Create: `src/lstm_nl/data/__init__.py`
- Create: `src/lstm_nl/model/__init__.py`
- Create: `src/lstm_nl/training/__init__.py`
- Create: `src/lstm_nl/eval/__init__.py`
- Create: `src/lstm_nl/analysis/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "lstm-nl"
version = "0.1.0"
description = "LSTM forecaster for Dutch electricity demand (hand-built cell)"
requires-python = ">=3.12"
dependencies = [
    "torch>=2.4",
    "numpy>=2.0",
    "pandas>=2.2",
    "pyarrow>=17",
    "entsoe-py>=0.6.10",
    "holidays>=0.55",
    "pydantic>=2.7",
    "pyyaml>=6.0",
    "python-dotenv>=1.0",
    "streamlit>=1.36",
    "matplotlib>=3.9",
    "plotly>=5.22",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.2",
    "pytest-mock>=3.14",
    "ruff>=0.5",
]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra -q"

[tool.ruff]
line-length = 100
target-version = "py312"
```

- [ ] **Step 2: Create `.env.example`**

```
# Copy to .env and fill in. Get a token at https://transparency.entsoe.eu (free).
ENTSOE_API_TOKEN=your-token-here
```

- [ ] **Step 3: Create `.gitignore`**

```
.venv/
__pycache__/
*.pyc
.pytest_cache/
.ruff_cache/
.env
data/
runs/
.ipynb_checkpoints/
.DS_Store
*.egg-info/
build/
dist/
```

- [ ] **Step 4: Create `README.md`**

```markdown
# LSTM-NL

LSTM forecaster for Dutch national electricity demand, implementing the LSTM cell from scratch.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env  # then fill in ENTSOE_API_TOKEN
```

## Quickstart

```bash
python scripts/fetch_data.py          # initial backfill (~30s)
python scripts/train.py --config configs/baseline.yaml
streamlit run dashboard/app.py
```

See `docs/superpowers/specs/2026-05-27-lstm-nl-electricity-design.md` for the design.
```

- [ ] **Step 5: Create all `__init__.py` files**

Each contains only:

```python
"""Package marker."""
```

Create:
- `src/lstm_nl/__init__.py`
- `src/lstm_nl/data/__init__.py`
- `src/lstm_nl/model/__init__.py`
- `src/lstm_nl/training/__init__.py`
- `src/lstm_nl/eval/__init__.py`
- `src/lstm_nl/analysis/__init__.py`
- `tests/__init__.py`

- [ ] **Step 6: Install and verify**

Run:
```bash
python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
python -c "import lstm_nl; print('ok')"
pytest --collect-only
```

Expected: `ok`, then pytest collects zero tests cleanly (exit 5 is fine — "no tests collected").

- [ ] **Step 7: Initialize git and commit**

```bash
git init
git add .gitignore .env.example README.md pyproject.toml src/ tests/
git commit -m "chore: scaffold lstm-nl package"
```

---

## Task 2: Config module

**Files:**
- Create: `src/lstm_nl/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

`tests/test_config.py`:

```python
"""Tests for config loading and CLI overrides."""
from pathlib import Path

import pytest

from lstm_nl.config import Config, load_config, apply_overrides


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
    with pytest.raises(Exception):
        load_config(cfg_path)


def test_override_unknown_key_rejected(tmp_path: Path):
    cfg_path = tmp_path / "c.yaml"
    cfg_path.write_text("run_name: x\n")
    cfg = load_config(cfg_path)
    with pytest.raises(ValueError, match="unknown"):
        apply_overrides(cfg, ["not_a_field=1"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: ImportError (`lstm_nl.config` doesn't exist).

- [ ] **Step 3: Implement `src/lstm_nl/config.py`**

```python
"""Typed config schema, YAML loading, and CLI overrides."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, ValidationError


OptimizerName = Literal["adam", "adamw", "sgd", "rmsprop"]
SchedulerName = Literal["none", "plateau", "cosine", "step", "onecycle"]
LossName = Literal["mse", "mae", "huber"]


class Config(BaseModel, extra="forbid"):
    # Bookkeeping
    run_name: str
    tags: list[str] = Field(default_factory=list)
    seed: int = 42

    # Architecture
    hidden_dim: int = 128
    n_layers: int = 2
    dropout: float = 0.0
    input_seq_len: int = 168
    forecast_horizon: int = 24

    # Training
    optimizer: OptimizerName = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    lr_scheduler: SchedulerName = "plateau"
    lr_scheduler_factor: float = 0.5
    lr_scheduler_patience: int = 3
    batch_size: int = 128
    n_epochs: int = 50
    early_stopping_patience: int = 7
    gradient_clip_norm: float = 1.0
    loss_function: LossName = "mse"

    # Data split (ISO dates, inclusive starts, exclusive ends)
    train_start: str = "2015-01-01"
    train_end: str = "2023-01-01"
    val_end: str = "2024-01-01"
    # test_end is "today" implicitly


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML config file."""
    raw = yaml.safe_load(Path(path).read_text())
    try:
        return Config(**raw)
    except ValidationError as e:
        raise ValueError(f"Invalid config at {path}:\n{e}") from e


def apply_overrides(cfg: Config, overrides: list[str]) -> Config:
    """Apply `key=value` CLI overrides to a Config, returning a new Config.

    Values are coerced via pydantic's validator (so types match the schema).
    Unknown keys raise ValueError.
    """
    data = cfg.model_dump()
    field_names = set(Config.model_fields.keys())
    for ov in overrides:
        if "=" not in ov:
            raise ValueError(f"override must look like key=value, got {ov!r}")
        key, raw_value = ov.split("=", 1)
        if key not in field_names:
            raise ValueError(f"unknown config field: {key!r}")
        # Try YAML parse so e.g. "0.2" → 0.2, "true" → True, "[a,b]" → list
        try:
            value = yaml.safe_load(raw_value)
        except yaml.YAMLError:
            value = raw_value
        data[key] = value
    return Config(**data)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_config.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/config.py tests/test_config.py
git commit -m "feat(config): typed pydantic config with YAML loading and CLI overrides"
```

---

## Task 3: Calendar features module

**Files:**
- Create: `src/lstm_nl/data/features.py`
- Test: `tests/test_features.py`

- [ ] **Step 1: Write the failing test**

`tests/test_features.py`:

```python
"""Tests for calendar features and scaler."""
import math

import numpy as np
import pandas as pd
import pytest

from lstm_nl.data.features import build_features, Scaler, FEATURE_COLUMNS


def test_feature_columns_order_and_count():
    assert FEATURE_COLUMNS == [
        "load_scaled",
        "hour_sin", "hour_cos",
        "dow_sin", "dow_cos",
        "month_sin", "month_cos",
        "is_holiday",
    ]
    assert len(FEATURE_COLUMNS) == 8


def test_cyclic_encoding_round_trip():
    # Midnight (hour=0) and 24:00 should sit at the same point on the circle
    idx = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-02 00:00"], tz="UTC")
    df = pd.DataFrame({"load": [100.0, 200.0]}, index=idx)
    out = build_features(df, scaler=Scaler(load_mean=150.0, load_std=50.0))
    assert math.isclose(out.loc[idx[0], "hour_sin"], out.loc[idx[1], "hour_sin"], abs_tol=1e-9)
    assert math.isclose(out.loc[idx[0], "hour_cos"], out.loc[idx[1], "hour_cos"], abs_tol=1e-9)


def test_load_is_standardized():
    idx = pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC")
    df = pd.DataFrame({"load": [100, 200, 300, 400, 500]}, index=idx, dtype=float)
    sc = Scaler(load_mean=300.0, load_std=100.0)
    out = build_features(df, scaler=sc)
    np.testing.assert_allclose(out["load_scaled"].values, [-2, -1, 0, 1, 2], atol=1e-9)


def test_holiday_flag_for_known_nl_holiday():
    # Kingsday 2024 is April 27
    idx = pd.DatetimeIndex(["2024-04-27 12:00", "2024-04-29 12:00"], tz="UTC")
    df = pd.DataFrame({"load": [100.0, 100.0]}, index=idx)
    out = build_features(df, scaler=Scaler(load_mean=100.0, load_std=1.0))
    assert out.loc[idx[0], "is_holiday"] == 1
    assert out.loc[idx[1], "is_holiday"] == 0


def test_scaler_fit_uses_train_only():
    idx = pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC")
    df = pd.DataFrame({"load": np.arange(10.0)}, index=idx)
    sc = Scaler.fit(df.iloc[:5])  # train on first half
    assert math.isclose(sc.load_mean, 2.0)
    assert sc.load_std > 0


def test_scaler_roundtrip_json(tmp_path):
    sc = Scaler(load_mean=123.4, load_std=56.7)
    p = tmp_path / "s.json"
    sc.to_json(p)
    sc2 = Scaler.from_json(p)
    assert sc2.load_mean == 123.4
    assert sc2.load_std == 56.7
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_features.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `src/lstm_nl/data/features.py`**

```python
"""Calendar feature engineering and scaling for hourly NL load data.

Input DataFrame: a single column `load` (float, MW), indexed by tz-aware UTC DatetimeIndex.
Output DataFrame: the 8 columns in FEATURE_COLUMNS, same index.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import holidays
import numpy as np
import pandas as pd


FEATURE_COLUMNS: list[str] = [
    "load_scaled",
    "hour_sin", "hour_cos",
    "dow_sin", "dow_cos",
    "month_sin", "month_cos",
    "is_holiday",
]


@dataclass
class Scaler:
    """Per-feature scaling stats. Only `load` is standardized."""

    load_mean: float
    load_std: float

    @classmethod
    def fit(cls, df: pd.DataFrame) -> "Scaler":
        if "load" not in df.columns:
            raise ValueError("expected a 'load' column")
        load = df["load"].to_numpy(dtype=float)
        load = load[~np.isnan(load)]
        if load.size == 0:
            raise ValueError("no finite load values to fit scaler on")
        mean = float(load.mean())
        std = float(load.std(ddof=0))
        if std == 0:
            raise ValueError("load has zero std; cannot standardize")
        return cls(load_mean=mean, load_std=std)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"load_mean": self.load_mean, "load_std": self.load_std}, indent=2))

    @classmethod
    def from_json(cls, path: str | Path) -> "Scaler":
        d = json.loads(Path(path).read_text())
        return cls(load_mean=d["load_mean"], load_std=d["load_std"])


def _cyclic(values: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray]:
    angle = 2.0 * math.pi * values / period
    return np.sin(angle), np.cos(angle)


def build_features(df: pd.DataFrame, *, scaler: Scaler) -> pd.DataFrame:
    """Compute the 8 model-input features from a (UTC) hourly load DataFrame."""
    if df.index.tz is None:
        raise ValueError("index must be tz-aware (UTC)")
    if "load" not in df.columns:
        raise ValueError("expected a 'load' column")

    # Use Dutch local time for calendar/holiday features (people live on local time)
    local = df.index.tz_convert("Europe/Amsterdam")

    hour_sin, hour_cos = _cyclic(local.hour.to_numpy(), 24)
    dow_sin, dow_cos = _cyclic(local.dayofweek.to_numpy(), 7)
    # Months are 1..12; subtract 1 so January maps to angle 0
    month_sin, month_cos = _cyclic(local.month.to_numpy() - 1, 12)

    nl_holidays = holidays.country_holidays("NL")
    is_holiday = np.array([1 if d in nl_holidays else 0 for d in local.date], dtype=np.int8)

    load_scaled = (df["load"].to_numpy(dtype=float) - scaler.load_mean) / scaler.load_std

    out = pd.DataFrame(
        {
            "load_scaled": load_scaled,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
            "month_sin": month_sin,
            "month_cos": month_cos,
            "is_holiday": is_holiday,
        },
        index=df.index,
    )
    return out[FEATURE_COLUMNS]  # enforce column order
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_features.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/data/features.py tests/test_features.py
git commit -m "feat(data): calendar features + load scaler"
```

---

## Task 4: ENTSO-E client wrapper

**Files:**
- Create: `src/lstm_nl/data/entsoe.py`
- Test: `tests/test_entsoe.py`

- [ ] **Step 1: Write the failing test**

`tests/test_entsoe.py`:

```python
"""Tests for the ENTSO-E client wrapper (mocked underlying API)."""
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from lstm_nl.data import entsoe as entsoe_mod


def _fake_series(start: str, periods: int) -> pd.Series:
    idx = pd.date_range(start, periods=periods, freq="h", tz="UTC")
    return pd.Series(range(periods), index=idx, dtype=float, name="Actual Load")


def test_initial_fetch_writes_parquet(tmp_path: Path, monkeypatch):
    fake_client = MagicMock()
    fake_client.query_load.return_value = _fake_series("2024-01-01", 48)
    monkeypatch.setattr(entsoe_mod, "_build_client", lambda token: fake_client)

    cache = tmp_path / "load.parquet"
    df = entsoe_mod.fetch_nl_load(
        token="dummy",
        cache_path=cache,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-03", tz="UTC"),
    )
    assert cache.exists()
    assert len(df) == 48
    assert df.columns.tolist() == ["load"]
    assert df.index.tz is not None


def test_incremental_fetch_appends(tmp_path: Path, monkeypatch):
    cache = tmp_path / "load.parquet"
    # Seed cache with day 1
    existing = pd.DataFrame(
        {"load": [10.0, 20.0, 30.0]},
        index=pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC"),
    )
    existing.to_parquet(cache)

    # Only day 2 should be fetched
    fake_client = MagicMock()
    fake_client.query_load.return_value = _fake_series("2024-01-02", 24)
    monkeypatch.setattr(entsoe_mod, "_build_client", lambda token: fake_client)

    df = entsoe_mod.fetch_nl_load(
        token="dummy",
        cache_path=cache,
        start=pd.Timestamp("2024-01-01", tz="UTC"),
        end=pd.Timestamp("2024-01-03", tz="UTC"),
    )
    # 3 existing + 24 fetched
    assert len(df) == 27
    # query_load called with start at day 2 (after last cached timestamp)
    called_start = fake_client.query_load.call_args.kwargs.get("start") or fake_client.query_load.call_args.args[1]
    assert called_start >= pd.Timestamp("2024-01-01 03:00", tz="UTC")


def test_load_cache_only(tmp_path: Path):
    cache = tmp_path / "load.parquet"
    df_in = pd.DataFrame(
        {"load": [1.0, 2.0]},
        index=pd.date_range("2024-01-01", periods=2, freq="h", tz="UTC"),
    )
    df_in.to_parquet(cache)
    out = entsoe_mod.load_cache(cache)
    assert list(out["load"]) == [1.0, 2.0]
    assert out.index.tz is not None


def test_load_cache_missing_returns_none(tmp_path: Path):
    assert entsoe_mod.load_cache(tmp_path / "nope.parquet") is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_entsoe.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `src/lstm_nl/data/entsoe.py`**

```python
"""ENTSO-E Transparency Platform client for NL total load.

We wrap `entsoe-py` so the rest of the codebase can ignore its quirks
(e.g. tz handling, Series-vs-DataFrame return types).

Cached as Parquet at `data/raw/entsoe_nl_load.parquet`. Subsequent
fetches only request the missing tail of the series.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

NL_BIDDING_ZONE = "NL"


def _build_client(token: str):
    """Construct an entsoe-py client. Isolated so tests can monkeypatch."""
    from entsoe import EntsoePandasClient  # imported lazily

    return EntsoePandasClient(api_key=token)


def load_cache(cache_path: str | Path) -> Optional[pd.DataFrame]:
    """Return cached load DataFrame, or None if no cache exists."""
    p = Path(cache_path)
    if not p.exists():
        return None
    df = pd.read_parquet(p)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df


def _query(client, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Call entsoe-py and normalize its return value to a DataFrame with one 'load' column.

    entsoe-py returns a Series for `query_load`. Newer versions sometimes return
    a single-column DataFrame. Handle both.
    """
    result = client.query_load(country_code=NL_BIDDING_ZONE, start=start, end=end)
    if isinstance(result, pd.Series):
        df = result.to_frame(name="load")
    else:
        df = result.copy()
        # Take the first column whatever it's named, rename to 'load'
        df.columns = ["load"] + list(df.columns[1:])
        df = df[["load"]]
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    return df


def fetch_nl_load(
    *,
    token: str,
    cache_path: str | Path,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> pd.DataFrame:
    """Fetch NL total load from ENTSO-E for [start, end), appending to cache.

    - If no cache exists: fetch the full [start, end) range.
    - If cache exists: fetch only timestamps after the last cached one.
    Returns the merged DataFrame.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    existing = load_cache(cache_path)
    if existing is not None and not existing.empty:
        fetch_start = existing.index.max() + pd.Timedelta(hours=1)
        if fetch_start >= end:
            return existing
    else:
        fetch_start = start

    client = _build_client(token)
    new = _query(client, start=fetch_start, end=end)

    if existing is not None and not existing.empty:
        combined = pd.concat([existing, new])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    else:
        combined = new.sort_index()

    combined.to_parquet(cache_path)
    return combined
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_entsoe.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/data/entsoe.py tests/test_entsoe.py
git commit -m "feat(data): ENTSO-E client wrapper with incremental Parquet cache"
```

---

## Task 5: Sliding-window Dataset

**Files:**
- Create: `src/lstm_nl/data/dataset.py`
- Test: `tests/test_dataset.py`

- [ ] **Step 1: Write the failing test**

`tests/test_dataset.py`:

```python
"""Tests for the sliding-window Dataset and split helpers."""
import numpy as np
import pandas as pd
import pytest
import torch

from lstm_nl.data.dataset import LoadWindowDataset, chronological_split, _fill_short_gaps


def _hourly_df(n: int, start: str = "2024-01-01") -> pd.DataFrame:
    idx = pd.date_range(start, periods=n, freq="h", tz="UTC")
    feats = pd.DataFrame(
        np.tile(np.arange(8, dtype=np.float32), (n, 1)) + np.arange(n, dtype=np.float32)[:, None],
        index=idx,
        columns=["load_scaled", "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos", "is_holiday"],
    )
    return feats


def test_window_shapes():
    feats = _hourly_df(300)
    ds = LoadWindowDataset(feats, input_seq_len=168, forecast_horizon=24)
    # 300 rows - 168 - 24 + 1 windows
    assert len(ds) == 300 - 168 - 24 + 1
    x, y = ds[0]
    assert x.shape == (168, 8)
    assert y.shape == (24,)
    assert x.dtype == torch.float32
    assert y.dtype == torch.float32


def test_window_targets_are_load_only():
    feats = _hourly_df(200)
    ds = LoadWindowDataset(feats, input_seq_len=10, forecast_horizon=5)
    x, y = ds[0]
    # y[i] should equal feats.iloc[10 + i]["load_scaled"]
    expected = feats["load_scaled"].iloc[10:15].to_numpy(dtype=np.float32)
    np.testing.assert_allclose(y.numpy(), expected)


def test_window_input_is_all_features():
    feats = _hourly_df(50)
    ds = LoadWindowDataset(feats, input_seq_len=10, forecast_horizon=5)
    x, _ = ds[0]
    np.testing.assert_allclose(x.numpy(), feats.iloc[:10].to_numpy(dtype=np.float32))


def test_chronological_split_no_leakage():
    feats = _hourly_df(1000, start="2022-01-01")
    train, val, test = chronological_split(
        feats,
        train_end="2022-01-15",
        val_end="2022-01-25",
    )
    assert train.index.max() < pd.Timestamp("2022-01-15", tz="UTC")
    assert val.index.min() >= pd.Timestamp("2022-01-15", tz="UTC")
    assert val.index.max() < pd.Timestamp("2022-01-25", tz="UTC")
    assert test.index.min() >= pd.Timestamp("2022-01-25", tz="UTC")
    assert len(train) + len(val) + len(test) == len(feats)


def test_short_gap_is_forward_filled():
    idx = pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC")
    df = pd.DataFrame({"load": [1.0, 2.0, np.nan, np.nan, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]}, index=idx)
    out = _fill_short_gaps(df, max_gap=3)
    assert out["load"].isna().sum() == 0
    # Forward-filled
    assert out["load"].iloc[2] == 2.0
    assert out["load"].iloc[3] == 2.0


def test_long_gap_stays_nan():
    idx = pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC")
    df = pd.DataFrame({"load": [1.0, np.nan, np.nan, np.nan, np.nan, 6.0, 7.0, 8.0, 9.0, 10.0]}, index=idx)
    out = _fill_short_gaps(df, max_gap=3)
    # 4-row gap > max_gap=3 → not filled
    assert out["load"].iloc[1:5].isna().all()


def test_dataset_skips_windows_with_nans():
    feats = _hourly_df(50)
    feats.iloc[5:7] = np.nan  # corrupt a stretch
    ds = LoadWindowDataset(feats, input_seq_len=10, forecast_horizon=5)
    # Any window touching rows 5..6 must be excluded
    for i in range(len(ds)):
        x, y = ds[i]
        assert not torch.isnan(x).any()
        assert not torch.isnan(y).any()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_dataset.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `src/lstm_nl/data/dataset.py`**

```python
"""PyTorch Dataset over sliding (input, target) windows of hourly features."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .features import FEATURE_COLUMNS

LOAD_COL = "load_scaled"


def _fill_short_gaps(df: pd.DataFrame, max_gap: int = 3) -> pd.DataFrame:
    """Forward-fill NaN runs of length <= max_gap; leave longer runs as NaN."""
    out = df.copy()
    for col in out.columns:
        s = out[col]
        is_nan = s.isna()
        # Run-length encode the NaN segments
        groups = (is_nan != is_nan.shift()).cumsum()
        run_lengths = is_nan.groupby(groups).transform("sum")
        fillable = is_nan & (run_lengths <= max_gap)
        out[col] = s.where(~fillable, s.ffill())
    return out


def chronological_split(
    feats: pd.DataFrame, *, train_end: str, val_end: str
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a tz-aware DataFrame by ISO date boundaries (no overlap)."""
    if feats.index.tz is None:
        raise ValueError("index must be tz-aware")
    train_end_ts = pd.Timestamp(train_end, tz="UTC")
    val_end_ts = pd.Timestamp(val_end, tz="UTC")
    train = feats[feats.index < train_end_ts]
    val = feats[(feats.index >= train_end_ts) & (feats.index < val_end_ts)]
    test = feats[feats.index >= val_end_ts]
    return train, val, test


class LoadWindowDataset(Dataset):
    """Sliding (input_seq_len, forecast_horizon) windows over feature DataFrame.

    - x: float32 tensor (input_seq_len, n_features) — all features
    - y: float32 tensor (forecast_horizon,) — the LOAD_COL column only
    - Windows that contain any NaN (in either x or y) are skipped via an
      index map computed at construction time.
    """

    def __init__(self, feats: pd.DataFrame, *, input_seq_len: int, forecast_horizon: int):
        assert list(feats.columns) == FEATURE_COLUMNS, (
            f"features must be in {FEATURE_COLUMNS} order, got {list(feats.columns)}"
        )
        self.input_seq_len = input_seq_len
        self.forecast_horizon = forecast_horizon

        # Cache as a contiguous float32 array — ~3 MB for 100K x 8 rows
        self._arr = feats.to_numpy(dtype=np.float32)
        self._n = self._arr.shape[0]
        self._load_idx = FEATURE_COLUMNS.index(LOAD_COL)

        # Compute valid window starts (no NaN inside the window)
        nan_row = np.isnan(self._arr).any(axis=1)
        window_len = input_seq_len + forecast_horizon
        if self._n < window_len:
            self._valid_starts = np.empty(0, dtype=np.int64)
            return
        # For each possible start i in [0, n - window_len], it's valid
        # if no NaN row exists in [i, i + window_len)
        # We use a sliding-window NaN-count via cumulative sum.
        cum = np.concatenate([[0], np.cumsum(nan_row.astype(np.int64))])
        ends = np.arange(window_len, self._n + 1)
        nan_count = cum[ends] - cum[ends - window_len]
        valid_mask = nan_count == 0
        self._valid_starts = np.flatnonzero(valid_mask).astype(np.int64)

    def __len__(self) -> int:
        return int(self._valid_starts.size)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        start = int(self._valid_starts[idx])
        x = self._arr[start : start + self.input_seq_len]
        y = self._arr[
            start + self.input_seq_len : start + self.input_seq_len + self.forecast_horizon,
            self._load_idx,
        ]
        return torch.from_numpy(x).clone(), torch.from_numpy(y).clone()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_dataset.py -v`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/data/dataset.py tests/test_dataset.py
git commit -m "feat(data): sliding-window Dataset with NaN-skip and chronological split"
```

---

## Task 6: Data fetch script

**Files:**
- Create: `scripts/fetch_data.py`

(No new tests — exercised via M1 smoke check at the end.)

- [ ] **Step 1: Implement `scripts/fetch_data.py`**

```python
"""Initial backfill + incremental update of NL hourly load from ENTSO-E.

Usage:
    python scripts/fetch_data.py
    python scripts/fetch_data.py --start 2015-01-01

Reads ENTSOE_API_TOKEN from environment (or .env).
Writes data/raw/entsoe_nl_load.parquet (created/appended).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

# Make src/ importable when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lstm_nl.data.entsoe import fetch_nl_load  # noqa: E402

DEFAULT_CACHE = Path("data/raw/entsoe_nl_load.parquet")
DEFAULT_START = "2015-01-01"


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=DEFAULT_START, help="ISO date, default 2015-01-01")
    parser.add_argument(
        "--end",
        default=None,
        help="ISO date (exclusive). Default: now, rounded down to the hour.",
    )
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    args = parser.parse_args()

    token = os.environ.get("ENTSOE_API_TOKEN")
    if not token:
        print("ERROR: ENTSOE_API_TOKEN not set (see .env.example).", file=sys.stderr)
        return 2

    start = pd.Timestamp(args.start, tz="UTC")
    end = pd.Timestamp(args.end, tz="UTC") if args.end else pd.Timestamp.utcnow().floor("h")

    print(f"Fetching NL load from {start} to {end} ...")
    df = fetch_nl_load(token=token, cache_path=args.cache, start=start, end=end)
    print(f"Cache now has {len(df):,} rows: {df.index.min()} → {df.index.max()}")
    print(f"NaN count: {int(df['load'].isna().sum())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 2: Verify the script is importable / lint-clean**

Run: `python -c "import ast; ast.parse(open('scripts/fetch_data.py').read()); print('ok')"`
Expected: `ok`.

- [ ] **Step 3: Commit**

```bash
git add scripts/fetch_data.py
git commit -m "feat(scripts): fetch_data.py for initial backfill + incremental updates"
```

**Manual checkpoint (M1 done):** With a real `ENTSOE_API_TOKEN`, run `python scripts/fetch_data.py --start 2024-01-01` and confirm `data/raw/entsoe_nl_load.parquet` is created with ~8000+ rows. This is the M1 gate — stop here for review.

---

# Milestone 2 — Hand-Built LSTM + Tiny End-to-End Run

## Task 7: LSTMCell (the hand-built piece)

**Files:**
- Create: `src/lstm_nl/model/cell.py`
- Test: `tests/test_cell.py`

- [ ] **Step 1: Write the failing test (parity vs PyTorch nn.LSTMCell)**

`tests/test_cell.py`:

```python
"""Parity tests for our hand-built LSTMCell vs PyTorch's nn.LSTMCell.

These are the central correctness check for this project: if the math is
right, our cell must produce identical outputs to nn.LSTMCell given the
same input and parameters.

PyTorch lays out the 4 gates as [i, f, g, o] in that order in its
weight_ih and weight_hh matrices. We match that.
"""
import torch

from lstm_nl.model.cell import LSTMCell


def _copy_weights(our: LSTMCell, ref: torch.nn.LSTMCell) -> None:
    """Copy nn.LSTMCell's weights into our LSTMCell."""
    with torch.no_grad():
        our.W_x.weight.copy_(ref.weight_ih)
        # nn.LSTMCell has TWO bias vectors (ih + hh) that add; we keep a single bias.
        our.W_x.bias.copy_(ref.bias_ih + ref.bias_hh)
        our.W_h.weight.copy_(ref.weight_hh)


def test_forward_matches_nn_lstmcell():
    torch.manual_seed(0)
    input_dim, hidden_dim, batch = 8, 16, 4
    ref = torch.nn.LSTMCell(input_dim, hidden_dim)
    our = LSTMCell(input_dim, hidden_dim)
    _copy_weights(our, ref)

    x = torch.randn(batch, input_dim)
    h = torch.randn(batch, hidden_dim)
    c = torch.randn(batch, hidden_dim)

    h_ref, c_ref = ref(x, (h, c))
    h_our, c_our = our(x, h, c)

    torch.testing.assert_close(h_our, h_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(c_our, c_ref, rtol=1e-5, atol=1e-6)


def test_multi_step_matches_nn_lstmcell():
    """Run T steps; final (h, c) must match."""
    torch.manual_seed(1)
    input_dim, hidden_dim, batch, T = 5, 12, 3, 20
    ref = torch.nn.LSTMCell(input_dim, hidden_dim)
    our = LSTMCell(input_dim, hidden_dim)
    _copy_weights(our, ref)

    xs = torch.randn(T, batch, input_dim)
    h_r = torch.zeros(batch, hidden_dim)
    c_r = torch.zeros(batch, hidden_dim)
    h_o = torch.zeros(batch, hidden_dim)
    c_o = torch.zeros(batch, hidden_dim)
    for t in range(T):
        h_r, c_r = ref(xs[t], (h_r, c_r))
        h_o, c_o = our(xs[t], h_o, c_o)
    torch.testing.assert_close(h_o, h_r, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(c_o, c_r, rtol=1e-5, atol=1e-6)


def test_gradients_flow_through_cell():
    torch.manual_seed(2)
    cell = LSTMCell(4, 8)
    x = torch.randn(2, 4, requires_grad=True)
    h = torch.zeros(2, 8, requires_grad=True)
    c = torch.zeros(2, 8, requires_grad=True)
    h2, c2 = cell(x, h, c)
    loss = (h2.pow(2).sum() + c2.pow(2).sum())
    loss.backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    assert cell.W_x.weight.grad is not None and cell.W_x.weight.grad.abs().sum() > 0
    assert cell.W_h.weight.grad is not None and cell.W_h.weight.grad.abs().sum() > 0


def test_initial_forget_bias_helps_long_term_memory():
    """We initialize forget-gate bias to 1.0 (Jozefowicz et al., 2015).
    Verify the cell sets that bias slice on construction."""
    cell = LSTMCell(4, 8)
    # bias is laid out as [i_bias, f_bias, g_bias, o_bias] each of size hidden_dim
    bias = cell.W_x.bias.detach()
    f_bias = bias[8:16]  # hidden_dim=8, second chunk
    assert torch.all(f_bias == 1.0)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cell.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `src/lstm_nl/model/cell.py`**

```python
"""Hand-built LSTM cell. Gate math is written explicitly; we do NOT use
nn.LSTM or nn.LSTMCell — that's the point of the project.

Gate layout matches PyTorch's nn.LSTMCell: [i, f, g, o] along the
hidden dimension of the 4*hidden_dim output, so weights can be copied
across for the parity tests.

Forget-gate bias is initialized to 1.0 (Jozefowicz et al., 2015), which
encourages remembering by default and is empirically helpful.
"""
from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor, nn


class LSTMCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        # One projection produces all 4 gates at once
        self.W_x = nn.Linear(input_dim, 4 * hidden_dim, bias=True)
        self.W_h = nn.Linear(hidden_dim, 4 * hidden_dim, bias=False)
        self._init_forget_bias()

    def _init_forget_bias(self) -> None:
        with torch.no_grad():
            # Bias slice for the forget gate is the SECOND chunk of 4*hidden_dim
            self.W_x.bias[self.hidden_dim : 2 * self.hidden_dim].fill_(1.0)

    def forward(self, x_t: Tensor, h_prev: Tensor, c_prev: Tensor) -> Tuple[Tensor, Tensor]:
        """One LSTM step. Shapes:
            x_t:    (batch, input_dim)
            h_prev: (batch, hidden_dim)
            c_prev: (batch, hidden_dim)
        Returns: (h_t, c_t), each (batch, hidden_dim).
        """
        gates = self.W_x(x_t) + self.W_h(h_prev)         # (batch, 4*hidden_dim)
        i, f, g, o = gates.chunk(4, dim=-1)              # each (batch, hidden_dim)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c_t = f * c_prev + i * g
        h_t = o * torch.tanh(c_t)
        return h_t, c_t
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_cell.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/model/cell.py tests/test_cell.py
git commit -m "feat(model): hand-built LSTMCell with nn.LSTMCell parity test"
```

---

## Task 8: LSTMForecaster (stacked cells + output head)

**Files:**
- Create: `src/lstm_nl/model/forecaster.py`
- Test: `tests/test_forecaster.py`

- [ ] **Step 1: Write the failing test**

`tests/test_forecaster.py`:

```python
"""Tests for LSTMForecaster: shapes, gradient flow, stacking."""
import torch

from lstm_nl.model.forecaster import LSTMForecaster


def test_output_shape():
    model = LSTMForecaster(input_dim=8, hidden_dim=32, n_layers=2, forecast_horizon=24)
    x = torch.randn(4, 168, 8)
    y = model(x)
    assert y.shape == (4, 24)


def test_single_layer_works():
    model = LSTMForecaster(input_dim=8, hidden_dim=16, n_layers=1, forecast_horizon=24)
    x = torch.randn(2, 50, 8)
    assert model(x).shape == (2, 24)


def test_three_layer_works():
    model = LSTMForecaster(input_dim=4, hidden_dim=8, n_layers=3, forecast_horizon=5)
    x = torch.randn(2, 10, 4)
    assert model(x).shape == (2, 5)


def test_gradients_flow_end_to_end():
    model = LSTMForecaster(input_dim=8, hidden_dim=16, n_layers=2, forecast_horizon=24)
    x = torch.randn(2, 30, 8, requires_grad=True)
    y = model(x)
    loss = y.pow(2).mean()
    loss.backward()
    # Every parameter has a non-zero grad
    for name, p in model.named_parameters():
        assert p.grad is not None, f"missing grad for {name}"
        assert p.grad.abs().sum() > 0, f"zero grad for {name}"


def test_dropout_only_active_in_training():
    torch.manual_seed(0)
    model = LSTMForecaster(input_dim=4, hidden_dim=16, n_layers=2, forecast_horizon=3, dropout=0.5)
    x = torch.randn(2, 8, 4)
    model.eval()
    y1 = model(x)
    y2 = model(x)
    torch.testing.assert_close(y1, y2)  # deterministic in eval
    model.train()
    y3 = model(x)
    y4 = model(x)
    assert not torch.allclose(y3, y4)  # dropout randomizes
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_forecaster.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `src/lstm_nl/model/forecaster.py`**

```python
"""LSTMForecaster: stacked LSTMCells + linear output head.

Forward pass loops over input timesteps in Python. This is slower than
the fused nn.LSTM kernel — that slowness is the price of building it
ourselves, which is the point of the project.

Dropout (if > 0) is applied to the hidden output of each layer EXCEPT
the last, between timesteps. This matches the dropout placement used in
torch.nn.LSTM with dropout > 0.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .cell import LSTMCell


class LSTMForecaster(nn.Module):
    def __init__(
        self,
        input_dim: int = 8,
        hidden_dim: int = 128,
        n_layers: int = 2,
        forecast_horizon: int = 24,
        dropout: float = 0.0,
    ):
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.forecast_horizon = forecast_horizon

        self.cells = nn.ModuleList(
            [
                LSTMCell(input_dim if i == 0 else hidden_dim, hidden_dim)
                for i in range(n_layers)
            ]
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.output_head = nn.Linear(hidden_dim, forecast_horizon)

    def forward(self, x: Tensor) -> Tensor:
        """x: (batch, seq_len, input_dim) → y: (batch, forecast_horizon)."""
        if x.dim() != 3 or x.size(-1) != self.input_dim:
            raise ValueError(
                f"expected x of shape (batch, seq_len, {self.input_dim}), got {tuple(x.shape)}"
            )
        batch, seq_len, _ = x.shape
        device, dtype = x.device, x.dtype

        # Initial (h, c) per layer
        h = [torch.zeros(batch, self.hidden_dim, device=device, dtype=dtype) for _ in range(self.n_layers)]
        c = [torch.zeros(batch, self.hidden_dim, device=device, dtype=dtype) for _ in range(self.n_layers)]

        for t in range(seq_len):
            inp = x[:, t, :]
            for layer_idx, cell in enumerate(self.cells):
                h_new, c_new = cell(inp, h[layer_idx], c[layer_idx])
                h[layer_idx] = h_new
                c[layer_idx] = c_new
                # Dropout between layers, not after the last
                if layer_idx < self.n_layers - 1:
                    inp = self.dropout(h_new)
                else:
                    inp = h_new

        return self.output_head(h[-1])
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_forecaster.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/model/forecaster.py tests/test_forecaster.py
git commit -m "feat(model): LSTMForecaster stacks cells, projects final hidden to 24h"
```

---

## Task 9: Loss functions

**Files:**
- Create: `src/lstm_nl/training/losses.py`
- Test: `tests/test_losses.py`

- [ ] **Step 1: Write the failing test**

`tests/test_losses.py`:

```python
"""Tests for the loss-function selector."""
import pytest
import torch

from lstm_nl.training.losses import build_loss


def test_mse_loss():
    loss = build_loss("mse")
    y = torch.tensor([[0.0, 1.0]])
    t = torch.tensor([[2.0, 0.0]])
    expected = ((2.0**2 + 1.0**2) / 2)
    assert float(loss(y, t)) == pytest.approx(expected)


def test_mae_loss():
    loss = build_loss("mae")
    y = torch.tensor([[0.0, 1.0]])
    t = torch.tensor([[2.0, 0.0]])
    assert float(loss(y, t)) == pytest.approx((2.0 + 1.0) / 2)


def test_huber_loss_returns_finite():
    loss = build_loss("huber")
    y = torch.randn(4, 24)
    t = torch.randn(4, 24)
    out = loss(y, t)
    assert torch.isfinite(out)
    assert out.shape == ()


def test_unknown_loss_raises():
    with pytest.raises(ValueError, match="unknown"):
        build_loss("foo")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_losses.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `src/lstm_nl/training/losses.py`**

```python
"""Loss-function selector."""
from __future__ import annotations

from torch import nn


def build_loss(name: str) -> nn.Module:
    name = name.lower()
    if name == "mse":
        return nn.MSELoss()
    if name == "mae":
        return nn.L1Loss()
    if name == "huber":
        return nn.HuberLoss(delta=1.0)
    raise ValueError(f"unknown loss function: {name!r}")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_losses.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/training/losses.py tests/test_losses.py
git commit -m "feat(training): loss-function selector (mse/mae/huber)"
```

---

## Task 10: Metrics module

**Files:**
- Create: `src/lstm_nl/eval/metrics.py`
- Test: `tests/test_metrics.py`

- [ ] **Step 1: Write the failing test**

`tests/test_metrics.py`:

```python
"""Tests for forecasting metrics in original (unscaled) MW units."""
import math

import numpy as np
import pytest
import torch

from lstm_nl.eval.metrics import (
    mae,
    rmse,
    mape,
    per_horizon_mae,
    inverse_scale_load,
    compute_metrics,
)


def test_mae_simple():
    y = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    t = torch.tensor([[2.0, 4.0], [3.0, 5.0]])
    # Diffs: 1, 2, 0, 1 → mean = 1.0
    assert mae(y, t) == pytest.approx(1.0)


def test_rmse_simple():
    y = torch.tensor([[0.0, 0.0]])
    t = torch.tensor([[3.0, 4.0]])
    assert rmse(y, t) == pytest.approx(math.sqrt((9 + 16) / 2))


def test_mape_skips_zero_targets():
    y = torch.tensor([[10.0, 20.0, 30.0]])
    t = torch.tensor([[0.0, 20.0, 20.0]])  # first target is 0 → skipped
    # Errors on non-zero: |20-20|/20 = 0, |30-20|/20 = 0.5 → mean = 0.25
    assert mape(y, t) == pytest.approx(0.25)


def test_per_horizon_mae_returns_one_value_per_horizon():
    y = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    t = torch.tensor([[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]])
    out = per_horizon_mae(y, t)
    assert out.shape == (3,)
    np.testing.assert_allclose(out, [1.0, 1.0, 1.0])


def test_inverse_scale_load():
    y_scaled = torch.tensor([0.0, 1.0, -1.0])
    out = inverse_scale_load(y_scaled, load_mean=1000.0, load_std=200.0)
    np.testing.assert_allclose(out.numpy(), [1000.0, 1200.0, 800.0])


def test_compute_metrics_returns_full_dict():
    y_scaled = torch.zeros(3, 24)
    t_scaled = torch.ones(3, 24) * 0.5
    out = compute_metrics(y_scaled, t_scaled, load_mean=1000.0, load_std=100.0)
    # In unscaled MW: pred = 1000, actual = 1050 → MAE = 50, RMSE = 50, MAPE = 50/1050
    assert out["mae"] == pytest.approx(50.0)
    assert out["rmse"] == pytest.approx(50.0)
    assert out["mape"] == pytest.approx(50.0 / 1050.0)
    assert len(out["per_horizon_mae"]) == 24
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_metrics.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `src/lstm_nl/eval/metrics.py`**

```python
"""Forecasting metrics. All inputs are tensors; outputs are floats / arrays."""
from __future__ import annotations

from typing import TypedDict

import numpy as np
import torch
from torch import Tensor


class MetricsDict(TypedDict):
    mae: float
    rmse: float
    mape: float
    per_horizon_mae: list[float]


def inverse_scale_load(y_scaled: Tensor, *, load_mean: float, load_std: float) -> Tensor:
    return y_scaled * load_std + load_mean


def mae(pred: Tensor, target: Tensor) -> float:
    return float((pred - target).abs().mean().item())


def rmse(pred: Tensor, target: Tensor) -> float:
    return float(((pred - target) ** 2).mean().sqrt().item())


def mape(pred: Tensor, target: Tensor, *, eps: float = 1e-9) -> float:
    """Mean Absolute Percentage Error, ignoring zero targets."""
    mask = target.abs() > eps
    if mask.sum() == 0:
        return float("nan")
    err = ((pred[mask] - target[mask]).abs() / target[mask].abs()).mean()
    return float(err.item())


def per_horizon_mae(pred: Tensor, target: Tensor) -> np.ndarray:
    """Per-step MAE. Returns array of shape (forecast_horizon,)."""
    err = (pred - target).abs().mean(dim=0)
    return err.detach().cpu().numpy()


def compute_metrics(
    pred_scaled: Tensor,
    target_scaled: Tensor,
    *,
    load_mean: float,
    load_std: float,
) -> MetricsDict:
    """Compute MAE/RMSE/MAPE/per-horizon-MAE in unscaled MW units."""
    pred = inverse_scale_load(pred_scaled, load_mean=load_mean, load_std=load_std)
    target = inverse_scale_load(target_scaled, load_mean=load_mean, load_std=load_std)
    return {
        "mae": mae(pred, target),
        "rmse": rmse(pred, target),
        "mape": mape(pred, target),
        "per_horizon_mae": per_horizon_mae(pred, target).tolist(),
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_metrics.py -v`
Expected: 6 passed.

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/eval/metrics.py tests/test_metrics.py
git commit -m "feat(eval): MAE/RMSE/MAPE/per-horizon metrics in original MW units"
```

---

## Task 11: Optimizer + scheduler builder

**Files:**
- Create: `src/lstm_nl/training/optim.py`

(Tested via the smoke test in Task 14; pure construction logic.)

- [ ] **Step 1: Implement `src/lstm_nl/training/optim.py`**

```python
"""Build optimizer and LR scheduler from a Config."""
from __future__ import annotations

from typing import Iterable

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LRScheduler,
    OneCycleLR,
    ReduceLROnPlateau,
    StepLR,
)

from lstm_nl.config import Config


def build_optimizer(params: Iterable[torch.nn.Parameter], cfg: Config) -> Optimizer:
    name = cfg.optimizer
    if name == "adam":
        return torch.optim.Adam(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, momentum=0.9)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    raise ValueError(f"unknown optimizer: {name!r}")


def build_scheduler(
    optimizer: Optimizer, cfg: Config, *, steps_per_epoch: int
) -> LRScheduler | ReduceLROnPlateau | None:
    """Build the LR scheduler. Returns None if cfg.lr_scheduler == 'none'.

    Callers must step it correctly:
      - ReduceLROnPlateau: scheduler.step(val_loss) once per epoch
      - others: scheduler.step() once per epoch
    """
    name = cfg.lr_scheduler
    if name == "none":
        return None
    if name == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=cfg.lr_scheduler_factor,
            patience=cfg.lr_scheduler_patience,
        )
    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=cfg.n_epochs)
    if name == "step":
        return StepLR(optimizer, step_size=max(1, cfg.lr_scheduler_patience), gamma=cfg.lr_scheduler_factor)
    if name == "onecycle":
        return OneCycleLR(
            optimizer,
            max_lr=cfg.learning_rate,
            epochs=cfg.n_epochs,
            steps_per_epoch=steps_per_epoch,
        )
    raise ValueError(f"unknown scheduler: {name!r}")
```

- [ ] **Step 2: Verify it imports**

Run: `python -c "from lstm_nl.training.optim import build_optimizer, build_scheduler; print('ok')"`
Expected: `ok`.

- [ ] **Step 3: Commit**

```bash
git add src/lstm_nl/training/optim.py
git commit -m "feat(training): optimizer + scheduler builders"
```

---

## Task 12: Early stopping helper

**Files:**
- Create: `src/lstm_nl/training/early_stopping.py`
- Test: `tests/test_early_stopping.py`

- [ ] **Step 1: Write the failing test**

`tests/test_early_stopping.py`:

```python
"""Tests for EarlyStopping."""
from lstm_nl.training.early_stopping import EarlyStopping


def test_does_not_stop_when_improving():
    es = EarlyStopping(patience=3)
    for v in [1.0, 0.9, 0.8, 0.7, 0.6]:
        assert es.should_stop(v) is False


def test_stops_after_patience_without_improvement():
    es = EarlyStopping(patience=2)
    assert es.should_stop(1.0) is False  # first value
    assert es.should_stop(1.1) is False  # 1 bad epoch
    assert es.should_stop(1.2) is False  # 2 bad
    assert es.should_stop(1.3) is True   # 3 bad — exceeds patience


def test_resets_on_new_best():
    es = EarlyStopping(patience=2)
    es.should_stop(1.0)
    es.should_stop(1.1)
    es.should_stop(1.2)  # 2 bad
    assert es.should_stop(0.5) is False  # new best — counter resets
    assert es.should_stop(0.6) is False
    assert es.should_stop(0.7) is False
    assert es.should_stop(0.8) is True


def test_is_best_flag():
    es = EarlyStopping(patience=5)
    assert es.is_best(1.0) is True
    assert es.is_best(0.9) is True
    assert es.is_best(1.0) is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_early_stopping.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `src/lstm_nl/training/early_stopping.py`**

```python
"""Tracks best-so-far val loss and decides when to stop training."""
from __future__ import annotations

import math


class EarlyStopping:
    """Stop when `patience` consecutive val losses fail to improve on the best."""

    def __init__(self, patience: int = 7, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self._best = math.inf
        self._bad_count = 0

    @property
    def best(self) -> float:
        return self._best

    def is_best(self, val_loss: float) -> bool:
        """Return True if `val_loss` is a new best (and update tracker)."""
        if val_loss + self.min_delta < self._best:
            self._best = val_loss
            return True
        return False

    def should_stop(self, val_loss: float) -> bool:
        """Update internal counters and return True if training should stop."""
        if val_loss + self.min_delta < self._best:
            self._best = val_loss
            self._bad_count = 0
            return False
        self._bad_count += 1
        return self._bad_count > self.patience
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_early_stopping.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/training/early_stopping.py tests/test_early_stopping.py
git commit -m "feat(training): EarlyStopping helper"
```

---

## Task 13: Run-artifact writer

**Files:**
- Create: `src/lstm_nl/training/run_artifacts.py`
- Test: `tests/test_run_artifacts.py`

- [ ] **Step 1: Write the failing test**

`tests/test_run_artifacts.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_run_artifacts.py -v`
Expected: ImportError.

- [ ] **Step 3: Implement `src/lstm_nl/training/run_artifacts.py`**

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_run_artifacts.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/training/run_artifacts.py tests/test_run_artifacts.py
git commit -m "feat(training): per-run artifact directory writer"
```

---

## Task 14: Training loop + baseline config + train.py + smoke test

**Files:**
- Create: `src/lstm_nl/training/loop.py`
- Create: `configs/baseline.yaml`
- Create: `scripts/train.py`
- Test: `tests/test_loop_smoke.py`

- [ ] **Step 1: Create `configs/baseline.yaml`**

```yaml
# Baseline config from the spec.
run_name: baseline
tags: []
seed: 42

# Architecture
hidden_dim: 128
n_layers: 2
dropout: 0.0
input_seq_len: 168
forecast_horizon: 24

# Training
optimizer: adamw
learning_rate: 0.001
weight_decay: 0.00001
lr_scheduler: plateau
lr_scheduler_factor: 0.5
lr_scheduler_patience: 3
batch_size: 128
n_epochs: 50
early_stopping_patience: 7
gradient_clip_norm: 1.0
loss_function: mse

# Split
train_start: "2015-01-01"
train_end: "2023-01-01"
val_end: "2024-01-01"
```

- [ ] **Step 2: Write the failing smoke test**

`tests/test_loop_smoke.py`:

```python
"""End-to-end smoke test for train_one_run.

Uses synthetic data so the test runs in seconds, but exercises every real
component: features → dataset → forecaster → optimizer → loop → artifacts.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd

from lstm_nl.config import Config
from lstm_nl.training.loop import train_one_run


def _synthetic_load(n: int) -> pd.DataFrame:
    """Generate a deterministic sinusoidal hourly 'load' series with daily + weekly periodicity."""
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    t = np.arange(n, dtype=np.float64)
    daily = 200 * np.sin(2 * math.pi * t / 24)
    weekly = 100 * np.sin(2 * math.pi * t / (24 * 7))
    noise = np.random.default_rng(0).normal(0, 20, n)
    load = 1500 + daily + weekly + noise
    return pd.DataFrame({"load": load}, index=idx)


def test_train_one_run_end_to_end(tmp_path: Path):
    # 1000 hours ≈ 41 days → enough for ~800 windows
    df = _synthetic_load(1000)
    raw_path = tmp_path / "raw.parquet"
    df.to_parquet(raw_path)

    cfg = Config(
        run_name="smoke",
        hidden_dim=16,
        n_layers=1,
        input_seq_len=48,
        forecast_horizon=12,
        n_epochs=2,
        batch_size=32,
        early_stopping_patience=5,
        train_end="2024-01-25",
        val_end="2024-02-05",
    )

    art = train_one_run(cfg, raw_load_path=raw_path, runs_root=tmp_path / "runs")
    rd = art.run_dir
    assert rd.exists()
    assert (rd / "config.yaml").exists()
    assert (rd / "metrics.jsonl").exists()
    assert (rd / "checkpoint_best.pt").exists()
    assert (rd / "scaler.json").exists()
    assert (rd / "final_metrics.json").exists()
    assert (rd / "sample_forecasts.parquet").exists()
    # Sanity: at least one epoch recorded
    epochs = (rd / "metrics.jsonl").read_text().strip().split("\n")
    assert len(epochs) >= 1
```

- [ ] **Step 3: Run smoke test to verify it fails**

Run: `pytest tests/test_loop_smoke.py -v`
Expected: ImportError on `train_one_run`.

- [ ] **Step 4: Implement `src/lstm_nl/training/loop.py`**

```python
"""train_one_run: complete training pipeline for one Config → RunArtifacts."""
from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from lstm_nl.config import Config
from lstm_nl.data.dataset import LoadWindowDataset, chronological_split, _fill_short_gaps
from lstm_nl.data.features import Scaler, build_features
from lstm_nl.eval.metrics import compute_metrics, inverse_scale_load
from lstm_nl.model.forecaster import LSTMForecaster
from lstm_nl.training.early_stopping import EarlyStopping
from lstm_nl.training.losses import build_loss
from lstm_nl.training.optim import build_optimizer, build_scheduler
from lstm_nl.training.run_artifacts import RunArtifacts


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _evaluate(model: LSTMForecaster, loader: DataLoader, loss_fn, device: torch.device) -> tuple[float, list, list]:
    """Return (mean_loss, preds, targets). preds/targets are lists of np arrays."""
    model.eval()
    losses, preds, targets = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            losses.append(float(loss_fn(out, y).item()) * x.size(0))
            preds.append(out.cpu())
            targets.append(y.cpu())
    n = sum(t.size(0) for t in targets) if targets else 1
    mean_loss = sum(losses) / max(n, 1)
    pred_all = torch.cat(preds, dim=0) if preds else torch.empty(0)
    target_all = torch.cat(targets, dim=0) if targets else torch.empty(0)
    return mean_loss, pred_all, target_all


def train_one_run(
    cfg: Config,
    *,
    raw_load_path: str | Path,
    runs_root: str | Path = "runs",
    device: str | None = None,
) -> RunArtifacts:
    _set_seed(cfg.seed)
    log = logging.getLogger("train")
    if not log.handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    device_t = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    log.info("Device: %s", device_t)

    # --- Data ---
    raw = pd.read_parquet(raw_load_path)
    if raw.index.tz is None:
        raw.index = raw.index.tz_localize("UTC")
    raw = _fill_short_gaps(raw, max_gap=3)

    # Split RAW first so the scaler only sees training data
    train_raw, val_raw, test_raw = chronological_split(
        raw, train_end=cfg.train_end, val_end=cfg.val_end
    )
    if len(train_raw) < cfg.input_seq_len + cfg.forecast_horizon:
        raise ValueError("training split too small for the configured window")
    scaler = Scaler.fit(train_raw)

    train_feats = build_features(train_raw, scaler=scaler)
    val_feats = build_features(val_raw, scaler=scaler)
    test_feats = build_features(test_raw, scaler=scaler)

    train_ds = LoadWindowDataset(train_feats, input_seq_len=cfg.input_seq_len, forecast_horizon=cfg.forecast_horizon)
    val_ds = LoadWindowDataset(val_feats, input_seq_len=cfg.input_seq_len, forecast_horizon=cfg.forecast_horizon)
    test_ds = LoadWindowDataset(test_feats, input_seq_len=cfg.input_seq_len, forecast_horizon=cfg.forecast_horizon)
    log.info("Windows  train=%d  val=%d  test=%d", len(train_ds), len(val_ds), len(test_ds))

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    # --- Model ---
    model = LSTMForecaster(
        input_dim=8,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
        forecast_horizon=cfg.forecast_horizon,
        dropout=cfg.dropout,
    ).to(device_t)
    loss_fn = build_loss(cfg.loss_function)
    optimizer = build_optimizer(model.parameters(), cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=max(1, len(train_loader)))
    early = EarlyStopping(patience=cfg.early_stopping_patience)

    # --- Artifacts ---
    art = RunArtifacts.create(runs_root, cfg)
    art.save_scaler(scaler)

    # --- Train ---
    for epoch in range(1, cfg.n_epochs + 1):
        model.train()
        running, count = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device_t), y.to(device_t)
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            optimizer.step()
            running += float(loss.item()) * x.size(0)
            count += x.size(0)
        train_loss = running / max(count, 1)

        val_loss, _, _ = _evaluate(model, val_loader, loss_fn, device_t)

        lr = optimizer.param_groups[0]["lr"]
        log.info("Epoch %d  train=%.5f  val=%.5f  lr=%.2e", epoch, train_loss, val_loss, lr)
        art.append_epoch_metrics({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": lr})

        if early.is_best(val_loss):
            art.save_best_checkpoint(model)

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_loss)
        elif scheduler is not None:
            scheduler.step()

        if early.should_stop(val_loss):
            log.info("Early stopping at epoch %d (best val=%.5f)", epoch, early.best)
            break

    # --- Final evaluation on test set with the best checkpoint ---
    model.load_state_dict(torch.load(art.run_dir / "checkpoint_best.pt", weights_only=True))
    _, test_pred, test_target = _evaluate(model, test_loader, loss_fn, device_t)
    if test_pred.numel() > 0:
        metrics = compute_metrics(
            test_pred, test_target,
            load_mean=scaler.load_mean, load_std=scaler.load_std,
        )
        art.save_final_metrics(metrics)

    # --- Sample forecasts: val set, in MW ---
    _, val_pred, val_target = _evaluate(model, val_loader, loss_fn, device_t)
    if val_pred.numel() > 0:
        val_pred_mw = inverse_scale_load(val_pred, load_mean=scaler.load_mean, load_std=scaler.load_std)
        val_target_mw = inverse_scale_load(val_target, load_mean=scaler.load_mean, load_std=scaler.load_std)
        # window_start timestamps: val_feats.index at the valid_starts of val_ds, offset by input_seq_len
        val_arr = val_feats.index
        starts = val_ds._valid_starts + cfg.input_seq_len  # type: ignore[attr-defined]
        ts = val_arr[starts]
        art.save_sample_forecasts(
            timestamps=ts,
            predicted=val_pred_mw.tolist(),
            actual=val_target_mw.tolist(),
        )

    return art
```

- [ ] **Step 5: Run smoke test to verify it passes**

Run: `pytest tests/test_loop_smoke.py -v -s`
Expected: PASSED. Look for log output showing 2 epochs trained.

- [ ] **Step 6: Implement `scripts/train.py`**

```python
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
    parser.add_argument("--data", default="data/raw/entsoe_nl_load.parquet", help="Cached load Parquet")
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
```

- [ ] **Step 7: Verify train.py imports cleanly**

Run: `python -c "import ast; ast.parse(open('scripts/train.py').read()); print('ok')"`
Expected: `ok`.

- [ ] **Step 8: Commit**

```bash
git add src/lstm_nl/training/loop.py configs/baseline.yaml scripts/train.py tests/test_loop_smoke.py
git commit -m "feat(training): train_one_run end-to-end + baseline.yaml + train.py CLI"
```

**Manual checkpoint (M2 done):** With real NL load data already in `data/raw/entsoe_nl_load.parquet`, run

```bash
python scripts/train.py --config configs/baseline.yaml n_epochs=3 hidden_dim=32 n_layers=1
```

Confirm: a new `runs/...__baseline/` directory exists with all 6 expected files, and val_loss decreases between epoch 1 and 3. This is the M2 gate — stop here for review.

---

# Milestone 3 — Full Training Infrastructure

## Task 15: Additional configs

**Files:**
- Create: `configs/wider_hidden.yaml`
- Create: `configs/more_layers.yaml`
- Create: `configs/sweep_lr.yaml`

- [ ] **Step 1: Create `configs/wider_hidden.yaml`**

```yaml
run_name: wider_hidden
tags: [arch_exploration]
seed: 42

hidden_dim: 256
n_layers: 2
dropout: 0.1
input_seq_len: 168
forecast_horizon: 24

optimizer: adamw
learning_rate: 0.001
weight_decay: 0.00001
lr_scheduler: plateau
lr_scheduler_factor: 0.5
lr_scheduler_patience: 3
batch_size: 128
n_epochs: 50
early_stopping_patience: 7
gradient_clip_norm: 1.0
loss_function: mse

train_start: "2015-01-01"
train_end: "2023-01-01"
val_end: "2024-01-01"
```

- [ ] **Step 2: Create `configs/more_layers.yaml`**

```yaml
run_name: more_layers
tags: [arch_exploration]
seed: 42

hidden_dim: 128
n_layers: 3
dropout: 0.2
input_seq_len: 168
forecast_horizon: 24

optimizer: adamw
learning_rate: 0.001
weight_decay: 0.00001
lr_scheduler: plateau
lr_scheduler_factor: 0.5
lr_scheduler_patience: 3
batch_size: 128
n_epochs: 50
early_stopping_patience: 7
gradient_clip_norm: 1.0
loss_function: mse

train_start: "2015-01-01"
train_end: "2023-01-01"
val_end: "2024-01-01"
```

- [ ] **Step 3: Create `configs/sweep_lr.yaml`**

```yaml
# Sweep config consumed by scripts/sweep.py.
# `base` is the starting Config; `grid` defines axes to expand into the
# cross product (each combination becomes one run).
base:
  run_name: sweep_lr
  hidden_dim: 128
  n_layers: 2
  dropout: 0.0
  n_epochs: 30
  early_stopping_patience: 5
  loss_function: mse
  lr_scheduler: plateau

grid:
  learning_rate: [0.0003, 0.001, 0.003]
  weight_decay: [0.0, 0.00001, 0.0001]
```

- [ ] **Step 4: Verify all YAMLs parse via the Config schema**

Run:

```bash
python -c "
from lstm_nl.config import load_config
for p in ['configs/baseline.yaml', 'configs/wider_hidden.yaml', 'configs/more_layers.yaml']:
    print(p, load_config(p).run_name)
"
```

Expected: 3 lines printing the run name for each file.

- [ ] **Step 5: Commit**

```bash
git add configs/
git commit -m "chore(configs): wider_hidden, more_layers, sweep_lr"
```

---

## Task 16: Sweep script

**Files:**
- Create: `scripts/sweep.py`
- Test: extend `tests/test_config.py` with a sweep-expansion test (see Step 1)

- [ ] **Step 1: Add the failing test (append to `tests/test_config.py`)**

Append to `tests/test_config.py`:

```python
from lstm_nl.config import expand_sweep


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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_config.py -v -k sweep`
Expected: ImportError on `expand_sweep`.

- [ ] **Step 3: Add `expand_sweep` to `src/lstm_nl/config.py`**

Append to `src/lstm_nl/config.py`:

```python
import itertools


def expand_sweep(base: dict, grid: dict[str, list]) -> list[Config]:
    """Expand a sweep definition into one Config per grid combination.

    `base` is a partial config dict. `grid` maps field names to lists of
    values to try. The result is the cross product; each output Config
    has `run_name = f"{base.run_name}__{k1}={v1}_{k2}={v2}..."`.
    """
    base_name = base.get("run_name", "sweep")
    keys = list(grid.keys())
    value_lists = [grid[k] for k in keys]
    out: list[Config] = []
    for combo in itertools.product(*value_lists):
        params = dict(base)
        for k, v in zip(keys, combo):
            params[k] = v
        slug = "_".join(f"{k}={v}" for k, v in zip(keys, combo))
        params["run_name"] = f"{base_name}__{slug}"
        out.append(Config(**params))
    return out
```

- [ ] **Step 4: Run sweep test to verify it passes**

Run: `pytest tests/test_config.py -v -k sweep`
Expected: 2 passed.

- [ ] **Step 5: Implement `scripts/sweep.py`**

```python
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
    parser.add_argument("--data", default="data/raw/entsoe_nl_load.parquet")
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
```

- [ ] **Step 6: Verify sweep.py imports cleanly**

Run: `python -c "import ast; ast.parse(open('scripts/sweep.py').read()); print('ok')"`
Expected: `ok`.

- [ ] **Step 7: Commit**

```bash
git add src/lstm_nl/config.py scripts/sweep.py tests/test_config.py
git commit -m "feat(training): hyperparameter sweep (expand_sweep + sweep.py)"
```

**Manual checkpoint:** A quick sweep test with real data:

```bash
python scripts/sweep.py --config configs/sweep_lr.yaml
```

Expect 9 run directories created sequentially. May take ~1 hour on M5 Pro CPU at full epochs; use overrides on the base if you want a quick smoke first.

---

## Task 17: Forecast script (use the trained model)

**Files:**
- Create: `src/lstm_nl/eval/forecast.py`
- Create: `scripts/forecast.py`

- [ ] **Step 1: Implement `src/lstm_nl/eval/forecast.py`**

```python
"""Load a trained run and produce a 24h forecast from the most recent data."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from lstm_nl.config import Config
from lstm_nl.data.features import Scaler, build_features
from lstm_nl.model.forecaster import LSTMForecaster


@dataclass
class Forecast:
    generated_at: pd.Timestamp  # UTC, the time we made the forecast
    target_hours: pd.DatetimeIndex  # the 24 timestamps being predicted
    predicted_mw: np.ndarray  # shape (forecast_horizon,)


def load_run(run_dir: str | Path) -> tuple[Config, Scaler, LSTMForecaster]:
    run_dir = Path(run_dir)
    cfg_dict = yaml.safe_load((run_dir / "config.yaml").read_text())
    cfg = Config(**cfg_dict)
    scaler = Scaler.from_json(run_dir / "scaler.json")
    model = LSTMForecaster(
        input_dim=8,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
        forecast_horizon=cfg.forecast_horizon,
        dropout=cfg.dropout,
    )
    state = torch.load(run_dir / "checkpoint_best.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return cfg, scaler, model


def forecast_next_window(
    *,
    cfg: Config,
    scaler: Scaler,
    model: LSTMForecaster,
    recent_load: pd.DataFrame,
) -> Forecast:
    """`recent_load`: DataFrame with column 'load', UTC index, AT LEAST `cfg.input_seq_len` hourly rows.

    The last `cfg.input_seq_len` rows become the input window. Returns predictions
    in original MW units for the next `cfg.forecast_horizon` hours.
    """
    if recent_load.index.tz is None:
        recent_load = recent_load.copy()
        recent_load.index = recent_load.index.tz_localize("UTC")
    if len(recent_load) < cfg.input_seq_len:
        raise ValueError(
            f"need at least {cfg.input_seq_len} hourly rows, got {len(recent_load)}"
        )

    window = recent_load.iloc[-cfg.input_seq_len :]
    feats = build_features(window, scaler=scaler)
    x = torch.from_numpy(feats.to_numpy(dtype=np.float32)).unsqueeze(0)  # (1, T, 8)
    with torch.no_grad():
        pred_scaled = model(x).squeeze(0).numpy()  # (forecast_horizon,)
    predicted_mw = pred_scaled * scaler.load_std + scaler.load_mean

    last_ts = window.index[-1]
    target = pd.date_range(last_ts + pd.Timedelta(hours=1), periods=cfg.forecast_horizon, freq="h", tz="UTC")
    return Forecast(generated_at=last_ts, target_hours=target, predicted_mw=predicted_mw)


def forecast_to_json(f: Forecast) -> str:
    return json.dumps(
        {
            "generated_at": f.generated_at.isoformat(),
            "target_hours": [ts.isoformat() for ts in f.target_hours],
            "predicted_mw": f.predicted_mw.tolist(),
        },
        indent=2,
    )
```

- [ ] **Step 2: Implement `scripts/forecast.py`**

```python
"""Produce a 24h forecast for tomorrow from a trained run.

Usage:
    python scripts/forecast.py --run runs/2026-05-27_14-30-12__baseline
    python scripts/forecast.py --run runs/<dir> --out forecast.json
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lstm_nl.data.entsoe import fetch_nl_load, load_cache  # noqa: E402
from lstm_nl.eval.forecast import (  # noqa: E402
    forecast_next_window,
    forecast_to_json,
    load_run,
)


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="Path to a runs/<dir>")
    parser.add_argument("--data", default="data/raw/entsoe_nl_load.parquet")
    parser.add_argument("--out", default=None, help="If set, write JSON here; else print to stdout")
    parser.add_argument("--no-refresh", action="store_true", help="Skip fetching fresh ENTSO-E data")
    args = parser.parse_args()

    cfg, scaler, model = load_run(args.run)

    df = load_cache(args.data)
    if df is None or df.empty:
        print(f"ERROR: no cached data at {args.data}. Run scripts/fetch_data.py first.", file=sys.stderr)
        return 2

    if not args.no_refresh:
        token = os.environ.get("ENTSOE_API_TOKEN")
        if token:
            df = fetch_nl_load(
                token=token,
                cache_path=args.data,
                start=pd.Timestamp("2015-01-01", tz="UTC"),
                end=pd.Timestamp.utcnow().floor("h"),
            )

    f = forecast_next_window(cfg=cfg, scaler=scaler, model=model, recent_load=df)
    js = forecast_to_json(f)
    if args.out:
        Path(args.out).write_text(js)
        print(f"Wrote {args.out}")
    else:
        print(js)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 3: Verify both files import cleanly**

Run:
```bash
python -c "from lstm_nl.eval.forecast import load_run, forecast_next_window, forecast_to_json; print('ok')"
python -c "import ast; ast.parse(open('scripts/forecast.py').read()); print('ok')"
```
Expected: two `ok` lines.

- [ ] **Step 4: Commit**

```bash
git add src/lstm_nl/eval/forecast.py scripts/forecast.py
git commit -m "feat(eval): forecast loader + 'tomorrow' CLI script"
```

**Manual checkpoint (M3 done):** Pick any completed run from `runs/`, run `python scripts/forecast.py --run runs/<dir>`, and confirm it prints a JSON object with 24 predicted MW values for tomorrow.

---

# Milestone 4 — Streamlit Dashboard

## Task 18: Run-analysis helpers

**Files:**
- Create: `src/lstm_nl/analysis/runs.py`
- Test: extend `tests/test_run_artifacts.py`

- [ ] **Step 1: Append failing tests to `tests/test_run_artifacts.py`**

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_run_artifacts.py -v`
Expected: ImportError on `lstm_nl.analysis.runs`.

- [ ] **Step 3: Implement `src/lstm_nl/analysis/runs.py`**

```python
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
        metrics = [json.loads(l) for l in metrics_lines if l]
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
    metrics = [json.loads(l) for l in (d / "metrics.jsonl").read_text().strip().split("\n") if l]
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_run_artifacts.py -v`
Expected: all tests (previous + new 2) pass.

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/analysis/runs.py tests/test_run_artifacts.py
git commit -m "feat(analysis): run loaders shared by dashboard + notebook"
```

---

## Task 19: Streamlit dashboard

**Files:**
- Create: `dashboard/app.py`

(No unit tests — visual interface.)

- [ ] **Step 1: Implement `dashboard/app.py`**

```python
"""Streamlit dashboard for browsing training runs.

Pages:
    1. Runs       — table of all runs in runs/
    2. Run detail — one run's curves, metrics, sample forecasts
    3. Compare    — 2-5 runs side by side
    4. Forecast   — produce tomorrow's forecast from a chosen run

Usage:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

# Make src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lstm_nl.analysis.runs import list_runs, load_run  # noqa: E402
from lstm_nl.data.entsoe import fetch_nl_load, load_cache  # noqa: E402
from lstm_nl.eval.forecast import forecast_next_window, load_run as load_trained_run  # noqa: E402

load_dotenv()

RUNS_ROOT = Path(os.environ.get("LSTM_NL_RUNS", "runs"))
DATA_PATH = Path(os.environ.get("LSTM_NL_DATA", "data/raw/entsoe_nl_load.parquet"))

st.set_page_config(page_title="LSTM-NL Dashboard", layout="wide")
page = st.sidebar.radio("Page", ["Runs", "Run detail", "Compare", "Forecast"])


def _runs_table() -> pd.DataFrame:
    rows = list_runs(RUNS_ROOT)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(
        [
            {
                "run_name": r["run_name"],
                "timestamp": r["timestamp"],
                "epochs": r["n_epochs_trained"],
                "best_val_loss": r["best_val_loss"],
                "final_mae": r["final_mae"],
                "final_rmse": r["final_rmse"],
                "final_mape": r["final_mape"],
                "run_dir": r["run_dir"],
            }
            for r in rows
        ]
    )
    return df


# ────────────────────────────────────────────────────────────── Page: Runs
if page == "Runs":
    st.title("Runs")
    df = _runs_table()
    if df.empty:
        st.info(f"No runs found in {RUNS_ROOT}. Train one with `python scripts/train.py --config configs/baseline.yaml`.")
    else:
        st.dataframe(
            df.drop(columns=["run_dir"]),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("Tip: select a run on the 'Run detail' page using its `run_dir`.")


# ─────────────────────────────────────────────────────────── Page: Run detail
elif page == "Run detail":
    st.title("Run detail")
    df = _runs_table()
    if df.empty:
        st.info("No runs yet.")
    else:
        chosen = st.selectbox("Run", df["run_dir"].tolist(), format_func=lambda p: Path(p).name)
        data = load_run(chosen)
        cfg = data["config"]
        st.subheader("Config")
        st.json(cfg.model_dump(), expanded=False)

        # Loss curves
        st.subheader("Loss curves")
        metrics_df = pd.DataFrame(data["metrics"])
        if not metrics_df.empty:
            fig = go.Figure()
            fig.add_scatter(x=metrics_df["epoch"], y=metrics_df["train_loss"], mode="lines", name="train")
            fig.add_scatter(x=metrics_df["epoch"], y=metrics_df["val_loss"], mode="lines", name="val")
            fig.update_layout(xaxis_title="epoch", yaxis_title="loss")
            st.plotly_chart(fig, use_container_width=True)

        # Per-horizon MAE bar
        st.subheader("Per-horizon MAE (MW)")
        final = data["final_metrics"]
        if final.get("per_horizon_mae"):
            ph = final["per_horizon_mae"]
            fig = go.Figure(go.Bar(x=list(range(1, len(ph) + 1)), y=ph))
            fig.update_layout(xaxis_title="hour ahead", yaxis_title="MAE (MW)")
            st.plotly_chart(fig, use_container_width=True)
            st.metric("Overall test MAE (MW)", f"{final.get('mae', 0):.1f}")
            st.metric("Overall test RMSE (MW)", f"{final.get('rmse', 0):.1f}")
            st.metric("Overall test MAPE", f"{final.get('mape', 0):.2%}")

        # Sample forecasts
        st.subheader("Sample forecasts (val set)")
        samples = data["sample_forecasts"]
        if samples is not None and len(samples) > 0:
            n_shown = st.slider("How many windows to plot", 1, min(8, len(samples)), 3)
            random_idx = np.random.default_rng(0).choice(len(samples), n_shown, replace=False)
            for ix in random_idx:
                row = samples.iloc[int(ix)]
                start = row["window_start"]
                horizon = len(row["predicted"])
                ts = pd.date_range(start, periods=horizon, freq="h", tz="UTC")
                fig = go.Figure()
                fig.add_scatter(x=ts, y=row["predicted"], mode="lines+markers", name="predicted")
                fig.add_scatter(x=ts, y=row["actual"], mode="lines+markers", name="actual")
                fig.update_layout(title=f"Window starting {start}", yaxis_title="load (MW)")
                st.plotly_chart(fig, use_container_width=True)


# ───────────────────────────────────────────────────────── Page: Compare
elif page == "Compare":
    st.title("Compare runs")
    df = _runs_table()
    if df.empty:
        st.info("No runs yet.")
    else:
        choices = st.multiselect(
            "Pick 2–5 runs",
            df["run_dir"].tolist(),
            format_func=lambda p: Path(p).name,
            max_selections=5,
        )
        if len(choices) >= 2:
            # Loss curves
            fig = go.Figure()
            for rd in choices:
                m = load_run(rd)["metrics"]
                mdf = pd.DataFrame(m)
                name = Path(rd).name
                fig.add_scatter(x=mdf["epoch"], y=mdf["val_loss"], mode="lines", name=f"{name} val")
            fig.update_layout(title="Val loss across runs", xaxis_title="epoch", yaxis_title="val loss")
            st.plotly_chart(fig, use_container_width=True)

            # Per-horizon MAE bars
            fig = go.Figure()
            for rd in choices:
                data = load_run(rd)
                ph = data["final_metrics"].get("per_horizon_mae")
                if ph:
                    fig.add_bar(x=list(range(1, len(ph) + 1)), y=ph, name=Path(rd).name)
            fig.update_layout(barmode="group", xaxis_title="hour ahead", yaxis_title="MAE (MW)")
            st.plotly_chart(fig, use_container_width=True)

            # Config diff
            st.subheader("Config differences")
            configs = {Path(rd).name: load_run(rd)["config"].model_dump() for rd in choices}
            all_keys = set().union(*configs.values())
            diff_rows = []
            for k in sorted(all_keys):
                values = {name: c.get(k) for name, c in configs.items()}
                unique = {repr(v) for v in values.values()}
                if len(unique) > 1:
                    row = {"key": k, **values}
                    diff_rows.append(row)
            if diff_rows:
                st.dataframe(pd.DataFrame(diff_rows), use_container_width=True, hide_index=True)
            else:
                st.caption("All selected runs share identical configs.")


# ───────────────────────────────────────────────────────── Page: Forecast
elif page == "Forecast":
    st.title("Forecast tomorrow")
    df = _runs_table()
    if df.empty:
        st.info("No runs yet.")
    else:
        chosen = st.selectbox("Run", df["run_dir"].tolist(), format_func=lambda p: Path(p).name)
        refresh = st.checkbox("Fetch latest ENTSO-E data first", value=True)
        if st.button("Generate forecast", type="primary"):
            cfg, scaler, model = load_trained_run(chosen)
            data = load_cache(DATA_PATH)
            if data is None or data.empty:
                st.error(f"No cached data at {DATA_PATH}. Run scripts/fetch_data.py first.")
            else:
                if refresh:
                    token = os.environ.get("ENTSOE_API_TOKEN")
                    if not token:
                        st.warning("ENTSOE_API_TOKEN not set — using cached data only.")
                    else:
                        data = fetch_nl_load(
                            token=token,
                            cache_path=DATA_PATH,
                            start=pd.Timestamp("2015-01-01", tz="UTC"),
                            end=pd.Timestamp.utcnow().floor("h"),
                        )
                f = forecast_next_window(cfg=cfg, scaler=scaler, model=model, recent_load=data)
                fig = go.Figure()
                # Plot context (last 7 days)
                ctx = data.iloc[-168:]
                fig.add_scatter(x=ctx.index, y=ctx["load"], mode="lines", name="recent (actual)")
                fig.add_scatter(x=f.target_hours, y=f.predicted_mw, mode="lines+markers", name="forecast")
                fig.update_layout(title="NL total load — context + 24h forecast", yaxis_title="MW")
                st.plotly_chart(fig, use_container_width=True)

                st.download_button(
                    "Download forecast.json",
                    data=json.dumps(
                        {
                            "generated_at": f.generated_at.isoformat(),
                            "target_hours": [t.isoformat() for t in f.target_hours],
                            "predicted_mw": f.predicted_mw.tolist(),
                        },
                        indent=2,
                    ),
                    file_name="forecast.json",
                    mime="application/json",
                )
```

- [ ] **Step 2: Verify dashboard imports cleanly**

Run: `python -c "import ast; ast.parse(open('dashboard/app.py').read()); print('ok')"`
Expected: `ok`.

- [ ] **Step 3: Commit**

```bash
git add dashboard/app.py
git commit -m "feat(dashboard): Streamlit dashboard (Runs, Detail, Compare, Forecast)"
```

**Manual checkpoint:** Run `streamlit run dashboard/app.py`. With at least one trained run in `runs/`, verify all 4 pages render. The Runs page should list your runs; Run detail should show curves; Compare should overlay losses; Forecast should produce a 24h chart.

---

## Task 20: Notebook companion

**Files:**
- Create: `notebooks/explore_runs.ipynb`

- [ ] **Step 1: Create the notebook skeleton**

`notebooks/explore_runs.ipynb`:

```json
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Explore Runs\n",
    "\n",
    "Ad-hoc analysis of training runs. Loads the same data the dashboard uses (`lstm_nl.analysis.runs`).\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "import sys\n",
    "from pathlib import Path\n",
    "sys.path.insert(0, str(Path.cwd().parent / 'src'))\n",
    "\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "from lstm_nl.analysis.runs import list_runs, load_run\n",
    "\n",
    "runs = list_runs('../runs')\n",
    "summary = pd.DataFrame(runs)[['run_name', 'timestamp', 'n_epochs_trained', 'best_val_loss', 'final_mae']]\n",
    "summary"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Loss curves for the best run"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "if len(runs) == 0:\n",
    "    print('No runs yet.')\n",
    "else:\n",
    "    best_dir = min(runs, key=lambda r: r['best_val_loss'])['run_dir']\n",
    "    data = load_run(best_dir)\n",
    "    metrics = pd.DataFrame(data['metrics'])\n",
    "    plt.figure(figsize=(8, 4))\n",
    "    plt.plot(metrics['epoch'], metrics['train_loss'], label='train')\n",
    "    plt.plot(metrics['epoch'], metrics['val_loss'], label='val')\n",
    "    plt.xlabel('epoch'); plt.ylabel('loss'); plt.legend(); plt.title(best_dir)\n",
    "    plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Per-horizon MAE comparison"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": [
    "fig, ax = plt.subplots(figsize=(10, 4))\n",
    "for r in runs:\n",
    "    data = load_run(r['run_dir'])\n",
    "    ph = data['final_metrics'].get('per_horizon_mae')\n",
    "    if ph:\n",
    "        ax.plot(range(1, len(ph) + 1), ph, marker='o', label=r['run_name'])\n",
    "ax.set_xlabel('hour ahead'); ax.set_ylabel('MAE (MW)'); ax.legend(); ax.set_title('Per-horizon MAE')\n",
    "plt.show()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.12"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
```

- [ ] **Step 2: Verify the notebook is valid JSON**

Run: `python -c "import json; json.loads(open('notebooks/explore_runs.ipynb').read()); print('ok')"`
Expected: `ok`.

- [ ] **Step 3: Commit**

```bash
git add notebooks/explore_runs.ipynb
git commit -m "feat(notebooks): explore_runs skeleton sharing loaders with the dashboard"
```

---

## Task 21: Full test sweep + lint

**Files:** none

- [ ] **Step 1: Run the entire test suite**

Run: `pytest -v`
Expected: all tests pass (~30 tests across 9 test files).

- [ ] **Step 2: Run the linter**

Run: `ruff check .`
Expected: no errors.

- [ ] **Step 3: Commit any lint fixes (if needed)**

Only if `ruff check --fix` made changes:

```bash
git add -u
git commit -m "chore: ruff autofix"
```

**Manual checkpoint (M4 done):** All milestones M1–M4 are now complete. From here, work shifts to experimentation (M5): create more configs, run sweeps, compare in the dashboard, document findings in the notebook.

---

# Spec Coverage Self-Review

Mapping each spec section to the task(s) that implement it:

| Spec section | Task(s) |
|---|---|
| §1 Goal (hand-built cell, 168h→24h) | Task 7 (cell), Task 8 (forecaster) |
| §2 Data: ENTSO-E source, caching | Task 4 (entsoe.py), Task 6 (fetch_data.py) |
| §2 Cleaning (UTC, fwd-fill short gaps) | Task 5 (`_fill_short_gaps`) |
| §2 Feature columns (8 features) | Task 3 (features.py, FEATURE_COLUMNS) |
| §2 Scaling (load only, train-fit, saved per run) | Task 3 (Scaler), Task 14 (loop uses train-only fit, saves to run dir) |
| §2 Chronological split | Task 5 (`chronological_split`) |
| §2 Sliding window 168→24, on the fly | Task 5 (`LoadWindowDataset`) |
| §3 LSTM cell math (gates, c_t, h_t) | Task 7 |
| §3 Stacking, output head, defaults | Task 8 |
| §3 Forward pass loop over timesteps | Task 8 |
| §3 Dropout between layers | Task 8 |
| §3 Stateless across batches | Task 8 (h, c init to zeros per call) |
| §3 Direct multi-step output | Task 8 (output_head: hidden_dim → forecast_horizon) |
| §3 NumPy migration seam | Task 8 (cells in nn.ModuleList behind a swap-friendly forward) |
| §4 Training loop structure | Task 14 |
| §4 Metrics (MAE, MAPE, RMSE, per-horizon, in MW) | Task 10 |
| §4 Gradient clipping default 1.0 | Task 14 (`clip_grad_norm_`) + Task 2 default |
| §4 Hyperparameter table | Task 2 (Config schema) |
| §4 Baseline config table | Task 14 (`configs/baseline.yaml`) |
| §5 YAML configs + CLI overrides | Task 2 (`load_config`, `apply_overrides`), Task 14 (train.py uses both) |
| §5 Sweep CLI | Task 16 |
| §5 Run artifact layout | Task 13, Task 14 (writes all files) |
| §6 Streamlit dashboard (4 pages) | Task 19 |
| §6 Notebook companion | Task 20 |
| §6 Forecast page / `scripts/forecast.py` | Task 17, Task 19 (Forecast page) |
| §7 Project structure | All tasks combined |
| §8 Test strategy (parity vs nn.LSTMCell) | Task 7 (`test_cell.py`) |
| §9 Roadmap M1 | Tasks 1–6 |
| §9 Roadmap M2 | Tasks 7–14 |
| §9 Roadmap M3 | Tasks 15–17 |
| §9 Roadmap M4 | Tasks 18–21 |
| §10 Dependencies | Task 1 (`pyproject.toml`) |
| §11 Out of scope | Not implemented (correct) |

**Gaps:** None. Every spec requirement maps to a task. M6 (NumPy port) and M7 (website integration) are explicitly out of scope per the spec.

**Placeholder scan:** No "TBD" / "TODO" / "fill in details" / "similar to Task N" appear in this plan.

**Type consistency:** `LSTMCell(input_dim, hidden_dim)` constructor and `forward(x_t, h_prev, c_prev)` signature are used identically in Task 7 (definition), Task 8 (stacking), and the parity test. `Config` field names used in `apply_overrides`, `build_optimizer`, `build_scheduler`, and YAML files all match Task 2's schema. `Scaler.fit / to_json / from_json` is used consistently across Tasks 3, 13, 14, 17. `FEATURE_COLUMNS` is exported once from Task 3 and consumed (in the same order) by Task 5 and the input_dim=8 assumption in Tasks 8 and 14.

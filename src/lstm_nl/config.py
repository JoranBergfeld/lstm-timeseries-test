"""Typed config schema, YAML loading, and CLI overrides."""
from __future__ import annotations

import itertools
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

    # Runtime
    # DataLoader background-worker count. 0 = main-process (default for tests);
    # 4-8 is typically a good range on a multi-core laptop.
    dataloader_num_workers: int = 0

    # Optional input-feature subset. If None, the model sees all available feature columns.
    # Names must come from lstm_nl.data.features.FEATURE_COLUMNS. The target (next
    # forecast_horizon hours of load_scaled) is unaffected — only model input changes.
    # Example: ["hour_sin","hour_cos","dow_sin","dow_cos","month_sin","month_cos","is_holiday"]
    # = calendar-only ablation that drops the load history from the input.
    input_features: list[str] | None = None

    # When True, build_features appends 5 new calendar columns:
    #   is_weekend, hour_sin, hour_cos, days_to_next_holiday, is_school_holiday
    # Defaults to False so old runs (whose config.yaml does not contain this key)
    # remain on the legacy feature schema and replay correctly.
    extended_calendar: bool = False

    # Optional path to a weather Parquet (canonical format: tz-aware UTC index +
    # WEATHER_COLUMNS). When set, weather features are merged into the feature
    # DataFrame and FEATURE_COLUMNS (14 cols) become available to the model.
    # When None, only BASE_FEATURE_COLUMNS (9 cols, no weather) are available.
    weather_data_path: str | None = None

    # --- Augmentation (training only; val/test always run un-augmented) ---
    # Training-window subsample stride. 1 (default) = every valid start. Higher
    # values reduce sample correlation (consecutive stride=1 windows share all
    # but 1 timestep). Set to 6 or 24 to reduce overfitting from redundant data.
    window_stride: int = 1
    # Multiplicative jitter on the load channel (input + target). E.g. 0.03 →
    # each training window is scaled by a uniform factor in [0.97, 1.03].
    # Simulates year-over-year demand drift and gauge calibration variation.
    multiplicative_jitter: float = 0.0
    # Additive Gaussian noise on the load channel of the INPUT only (target stays
    # clean). Std is in standardized-space units (the load is z-scored to ~N(0,1)).
    # E.g. 0.02 ≈ ~2% of load std ≈ ~250 MW.
    load_noise_std: float = 0.0
    # MixUp regularization. 0 = disabled. Positive values sample λ from
    # Beta(α, α) per batch and form x_mixed = λx + (1-λ)x_perm, y_mixed = λy + (1-λ)y_perm.
    # Standard values: 0.1–0.4 (smaller = closer to no mixing).
    mixup_alpha: float = 0.0

    # --- Seasonal-baseline / deviation prediction ---
    # When True, the model predicts deviations from a deterministic
    # same-hour-of-week trailing-N-week mean rather than absolute load.
    # This frees model capacity from re-discovering calendar patterns and
    # focuses it on the predictable residual (weather, anomalies, etc.).
    # Setting predict_deviations=True without setting baseline_n_weeks raises.
    # Default 0 means "no baseline computed" — keeps prior runs unchanged.
    predict_deviations: bool = False
    baseline_n_weeks: int = 0

    # Data split (ISO dates, inclusive starts, exclusive ends)
    train_start: str = "2015-01-01"
    train_end: str = "2023-01-01"
    val_end: str = "2024-01-01"
    # test_end is "today" implicitly


def load_config(path: str | Path) -> Config:
    """Load and validate a YAML config file."""
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} is empty or not a YAML mapping")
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
    try:
        return Config(**data)
    except ValidationError as e:
        raise ValueError(f"Invalid override(s): {e}") from e


def expand_sweep(base: dict, grid: dict[str, list]) -> list[Config]:
    """Expand a sweep definition into one Config per grid combination."""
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

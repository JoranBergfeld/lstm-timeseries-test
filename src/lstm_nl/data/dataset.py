"""PyTorch Dataset over sliding (input, target) windows of hourly features."""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .features import EXTENDED_FEATURE_COLUMNS, FEATURE_COLUMNS

# Superset of all known feature columns (extended_calendar=True schema).
# Used for validation so the dataset accepts both base and extended features.
_ALL_FEATURE_COLUMNS = EXTENDED_FEATURE_COLUMNS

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

    - x: float32 tensor (input_seq_len, len(input_columns))
    - y: float32 tensor (forecast_horizon,) — the LOAD_COL column only
    - Windows that contain any NaN (in either x or y, computed over ALL feature
      columns) are skipped via an index map computed at construction time.

    input_columns lets you subset which features the model sees as input
    (e.g. drop load_scaled for a calendar-only ablation). The target Y always
    comes from LOAD_COL regardless.
    """

    def __init__(
        self,
        feats: pd.DataFrame,
        *,
        input_seq_len: int,
        forecast_horizon: int,
        input_columns: list[str] | None = None,
        stride: int = 1,
        augment: bool = False,
        multiplicative_jitter: float = 0.0,
        load_noise_std: float = 0.0,
    ):
        # Accept any subset of FEATURE_COLUMNS (or EXTENDED_FEATURE_COLUMNS) in
        # canonical order.  _ALL_FEATURE_COLUMNS is the superset so both base
        # and extended schemas are accepted here.
        feat_cols = list(feats.columns)
        unknown = [c for c in feat_cols if c not in _ALL_FEATURE_COLUMNS]
        if unknown:
            raise ValueError(
                f"feature columns {unknown} are not in canonical FEATURE_COLUMNS"
            )
        canonical_positions = [_ALL_FEATURE_COLUMNS.index(c) for c in feat_cols]
        if canonical_positions != sorted(canonical_positions):
            raise ValueError(
                f"feature columns must be in canonical order; got {feat_cols}"
            )
        if LOAD_COL not in feat_cols:
            raise ValueError(f"feats must include '{LOAD_COL}' for the Y target")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")

        self.input_seq_len = input_seq_len
        self.forecast_horizon = forecast_horizon
        self.input_columns = list(input_columns) if input_columns else list(feat_cols)
        self.stride = stride
        self.augment = augment
        self.multiplicative_jitter = float(multiplicative_jitter)
        self.load_noise_std = float(load_noise_std)

        unknown_input = [c for c in self.input_columns if c not in feat_cols]
        if unknown_input:
            raise ValueError(
                f"input_columns {unknown_input} are not present in feats.columns "
                f"({feat_cols})"
            )

        # Cache as a contiguous float32 array
        self._arr = feats.to_numpy(dtype=np.float32)
        self._n = self._arr.shape[0]
        # Indices into self._arr (not FEATURE_COLUMNS) — feats.columns ordering wins.
        self._load_idx = feat_cols.index(LOAD_COL)
        self._input_idx = np.array(
            [feat_cols.index(c) for c in self.input_columns], dtype=np.int64
        )
        # Position of load_scaled within the subsetted input array (or None if absent).
        self._load_input_pos: int | None = (
            self.input_columns.index(LOAD_COL) if LOAD_COL in self.input_columns else None
        )

        # Compute valid window starts (no NaN inside the window — checked over
        # ALL columns, even ones not used as model input, so a corrupt row is
        # always excluded regardless of which features we expose to the model).
        nan_row = np.isnan(self._arr).any(axis=1)
        window_len = input_seq_len + forecast_horizon
        if self._n < window_len:
            self._valid_starts = np.empty(0, dtype=np.int64)
            return
        cum = np.concatenate([[0], np.cumsum(nan_row.astype(np.int64))])
        ends = np.arange(window_len, self._n + 1)
        nan_count = cum[ends] - cum[ends - window_len]
        valid_mask = nan_count == 0
        valid = np.flatnonzero(valid_mask).astype(np.int64)
        # Apply training stride subsampling.
        if stride > 1:
            valid = valid[::stride]
        self._valid_starts = valid

    @property
    def input_dim(self) -> int:
        return int(self._input_idx.size)

    def __len__(self) -> int:
        return int(self._valid_starts.size)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        start = int(self._valid_starts[idx])
        x = self._arr[start : start + self.input_seq_len][:, self._input_idx]
        y = self._arr[
            start + self.input_seq_len : start + self.input_seq_len + self.forecast_horizon,
            self._load_idx,
        ]

        # Augmentations apply only when augment=True (training datasets opt in).
        # We modify a copy so the cached _arr is never mutated.
        if self.augment and self._load_input_pos is not None and (
            self.multiplicative_jitter > 0 or self.load_noise_std > 0
        ):
            x = x.copy()
            y = y.copy()
            if self.multiplicative_jitter > 0:
                # Uniform sample in [1 - j, 1 + j]
                factor = 1.0 + (np.random.rand() * 2.0 - 1.0) * self.multiplicative_jitter
                x[:, self._load_input_pos] *= factor
                y *= factor
            if self.load_noise_std > 0:
                # Additive Gaussian noise on the load INPUT only (target stays clean).
                noise = np.random.randn(x.shape[0]).astype(np.float32) * self.load_noise_std
                x[:, self._load_input_pos] += noise

        return torch.from_numpy(x).clone(), torch.from_numpy(y).clone()

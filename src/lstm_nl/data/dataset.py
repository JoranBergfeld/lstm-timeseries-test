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
    ):
        assert list(feats.columns) == FEATURE_COLUMNS, (
            f"features must be in {FEATURE_COLUMNS} order, got {list(feats.columns)}"
        )
        self.input_seq_len = input_seq_len
        self.forecast_horizon = forecast_horizon
        self.input_columns = list(input_columns) if input_columns else list(FEATURE_COLUMNS)
        unknown = [c for c in self.input_columns if c not in FEATURE_COLUMNS]
        if unknown:
            raise ValueError(f"unknown input columns: {unknown}; must be in {FEATURE_COLUMNS}")

        # Cache as a contiguous float32 array — ~3 MB for 100K x 8 rows
        self._arr = feats.to_numpy(dtype=np.float32)
        self._n = self._arr.shape[0]
        self._load_idx = FEATURE_COLUMNS.index(LOAD_COL)
        self._input_idx = np.array(
            [FEATURE_COLUMNS.index(c) for c in self.input_columns], dtype=np.int64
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
        self._valid_starts = np.flatnonzero(valid_mask).astype(np.int64)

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
        return torch.from_numpy(x).clone(), torch.from_numpy(y).clone()

"""Trailing same-hour-of-week seasonal baseline for load forecasting.

For each timestamp t, the baseline is the mean of load values at the same
hour-of-week from the previous N weeks (lookback at t-7d, t-14d, ...).
This captures both daily (24h) and weekly (168h) periodicity deterministically
without learning, and refreshes naturally as the load series trends.

Used as the "strong baseline" against which the LSTM predicts deviations:
    target = (load - baseline) / load_std
which lets the model focus learning capacity on the residual signal rather
than re-discovering the calendar patterns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# 168 hours = 7 days × 24 hours/day = 1 week
HOURS_PER_WEEK: int = 168


def compute_hourofweek_baseline(
    load: pd.Series,
    *,
    n_weeks: int = 4,
    min_valid: int | None = None,
) -> pd.Series:
    """For each timestamp, compute the mean of load at the same hour-of-week N weeks back.

    Args:
        load: tz-aware hourly load Series.
        n_weeks: number of weeks to look back (default 4).
        min_valid: minimum non-NaN lookback values required to produce a baseline.
            Defaults to `n_weeks` (require full history). Set to a smaller value
            to allow partial baselines when some lookback values are missing.

    Returns:
        A Series of the same length and index as `load`, with baseline values.
        The first `n_weeks` worth of values will be NaN when min_valid=n_weeks.
    """
    if load.index.tz is None:
        raise ValueError("load index must be tz-aware")
    if n_weeks < 1:
        raise ValueError("n_weeks must be >= 1")
    if min_valid is None:
        min_valid = n_weeks

    values = load.to_numpy(dtype=float)
    n = values.size
    out = np.full(n, np.nan, dtype=float)

    # For each lookback offset (1 week, 2 weeks, ..., n_weeks weeks back), shift
    # the series and stack. Average ignoring NaN, but require min_valid columns.
    lookback_offsets = [k * HOURS_PER_WEEK for k in range(1, n_weeks + 1)]
    cols = []
    for offset in lookback_offsets:
        shifted = np.full(n, np.nan, dtype=float)
        if offset < n:
            shifted[offset:] = values[:-offset] if offset > 0 else values
        cols.append(shifted)
    stacked = np.vstack(cols)  # shape (n_weeks, n)

    valid_count = np.sum(~np.isnan(stacked), axis=0)
    # nanmean over the lookback axis; rows with too few valid values get NaN
    with np.errstate(invalid="ignore", divide="ignore"):
        means = np.nanmean(stacked, axis=0)
    out = np.where(valid_count >= min_valid, means, np.nan)

    return pd.Series(out, index=load.index, name="baseline")

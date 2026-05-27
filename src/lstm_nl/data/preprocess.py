"""Load-data preprocessing layer.

Bridges raw per-source DataFrames into the canonical format consumed by
the rest of the pipeline:
    - tz-aware UTC DatetimeIndex
    - single 'load' column (float, MW)
    - hourly resolution
    - sorted, deduplicated
    - gaps are NaN (not implicitly filled — gap-filling is the caller's job)

Two functions:
    normalize_load_df(df)     -> canonical DataFrame
    combine_load_sources(...) -> (canonical DataFrame, CombineStats)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class CombineStats:
    """Bookkeeping for combine_load_sources: how much each source contributed."""
    rows_per_source: dict[str, int] = field(default_factory=dict)
    overlap: int = 0  # timestamps present in 2+ sources
    disagreements: int = 0  # overlapping timestamps where values differ


def normalize_load_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize a raw per-source DataFrame to the canonical format.

    - Index → tz-aware UTC.
    - Single column renamed to 'load' (first column wins if multiple).
    - Resampled to hourly mean if input resolution is finer.
    - Duplicate timestamps deduplicated, keeping the last write.
    - Sorted by index ascending.
    """
    if len(df.columns) == 0:
        raise ValueError("normalize_load_df: DataFrame must have at least one column")

    out = df.copy()

    # 1. tz handling
    if out.index.tz is None:
        out.index = out.index.tz_localize("UTC")
    elif str(out.index.tz) != "UTC":
        out.index = out.index.tz_convert("UTC")

    # 2. column → 'load'
    if list(out.columns) != ["load"]:
        first = out.columns[0]
        out = out[[first]].rename(columns={first: "load"})

    # 3. dedup duplicate timestamps (keep last write)
    out = out[~out.index.duplicated(keep="last")]

    # 4. sort
    out = out.sort_index()

    # 5. resample to hourly mean if finer-grained
    if len(out) >= 2:
        inferred = None
        if len(out) >= 3:
            try:
                inferred = pd.infer_freq(out.index)
            except ValueError:
                inferred = None
        if inferred is None and len(out) >= 2:
            # Fallback: compute median timedelta to detect sub-hourly resolution
            delta = (out.index[1] - out.index[0]).total_seconds()
            if delta < 3600:
                inferred = f"{int(delta)}s"
        if inferred and inferred != "h":
            offset = pd.tseries.frequencies.to_offset(inferred)
            hour_offset = pd.Timedelta(hours=1)
            if offset is not None and offset < hour_offset:
                out = out.resample("h").mean()

    return out


def combine_load_sources(
    dfs: list[pd.DataFrame],
    *,
    names: list[str],
    rtol: float = 1e-4,
) -> tuple[pd.DataFrame, CombineStats]:
    """Combine multiple canonical load DataFrames into one.

    Strategy: earlier sources win on overlap. Missing values (NaN) in the
    primary are filled from later sources. Disagreements (both have a value
    but they differ by more than ``rtol`` relative) are counted but not
    reconciled — the first source's value wins.

    All inputs must already be canonical (call normalize_load_df first).
    Returns:
        (combined_df, stats)
    """
    if len(names) != len(dfs):
        raise ValueError(f"names ({len(names)}) and dfs ({len(dfs)}) must align")

    stats = CombineStats(rows_per_source={n: len(d) for n, d in zip(names, dfs)})

    # Pairwise overlap/disagreement counting against the first source's index union
    if len(dfs) >= 2:
        all_idx = dfs[0].index
        for d in dfs[1:]:
            shared = all_idx.intersection(d.index)
            stats.overlap += len(shared)
            if len(shared) > 0:
                a_vals = dfs[0]["load"].reindex(shared)
                b_vals = d["load"].reindex(shared)
                both_present = a_vals.notna() & b_vals.notna()
                if both_present.any():
                    diffs = ~np.isclose(
                        a_vals[both_present].to_numpy(),
                        b_vals[both_present].to_numpy(),
                        rtol=rtol,
                        equal_nan=False,
                    )
                    stats.disagreements += int(diffs.sum())

    # Combine: start with the first source, then fill missing values from each subsequent source
    if not dfs:
        return pd.DataFrame({"load": []}, index=pd.DatetimeIndex([], tz="UTC")), stats

    combined = dfs[0].copy()
    for d in dfs[1:]:
        new_idx = combined.index.union(d.index)
        combined = combined.reindex(new_idx)
        d_reindexed = d.reindex(new_idx)
        # Fill NaN in combined from d, but keep combined's value where present
        combined["load"] = combined["load"].where(combined["load"].notna(), d_reindexed["load"])

    return combined.sort_index(), stats

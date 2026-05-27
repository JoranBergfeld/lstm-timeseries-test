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


def inverse_scale_load(
    y_scaled: Tensor,
    *,
    load_mean: float,
    load_std: float,
    baseline_mw: Tensor | None = None,
) -> Tensor:
    """Convert standardized prediction back to MW.

    In standard mode (baseline_mw=None), uses the constant `load_mean` as offset:
        load_mw = y_scaled * load_std + load_mean

    In deviation mode (baseline_mw provided, same shape as y_scaled), uses the
    per-timestamp baseline as offset:
        load_mw = y_scaled * load_std + baseline_mw
    """
    if baseline_mw is None:
        return y_scaled * load_std + load_mean
    return y_scaled * load_std + baseline_mw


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
    baseline_mw: Tensor | None = None,
) -> MetricsDict:
    """Compute MAE/RMSE/MAPE/per-horizon-MAE in unscaled MW units.

    When `baseline_mw` is provided (deviation mode), it must have the same
    shape as `pred_scaled` / `target_scaled` and gives the per-timestamp offset
    used to convert standardized predictions back to MW.
    """
    pred = inverse_scale_load(
        pred_scaled, load_mean=load_mean, load_std=load_std, baseline_mw=baseline_mw,
    )
    target = inverse_scale_load(
        target_scaled, load_mean=load_mean, load_std=load_std, baseline_mw=baseline_mw,
    )
    return {
        "mae": mae(pred, target),
        "rmse": rmse(pred, target),
        "mape": mape(pred, target),
        "per_horizon_mae": per_horizon_mae(pred, target).tolist(),
    }

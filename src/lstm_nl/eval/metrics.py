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

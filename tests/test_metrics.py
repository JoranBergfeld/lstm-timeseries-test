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


def test_inverse_scale_load_with_baseline_mw_uses_per_timestamp_offset():
    """When baseline_mw is provided, it replaces load_mean as the offset."""
    y_scaled = torch.tensor([[0.5, -0.5]])  # batch=1, horizon=2
    baseline_mw = torch.tensor([[1000.0, 2000.0]])
    out = inverse_scale_load(
        y_scaled, load_mean=99999.0, load_std=100.0, baseline_mw=baseline_mw,
    )
    # pred = scaled * std + baseline_mw (load_mean ignored when baseline_mw provided)
    np.testing.assert_allclose(out.numpy(), [[1050.0, 1950.0]])


def test_compute_metrics_in_deviation_mode():
    """Metrics in deviation mode use baseline_mw for inverse scaling."""
    pred_scaled = torch.zeros(2, 3)         # model predicts 0 deviation
    target_scaled = torch.ones(2, 3) * 0.1  # actual deviation +0.1 in scaled space
    baseline_mw = torch.tensor([[1000.0, 2000.0, 3000.0], [1500.0, 2500.0, 3500.0]])
    out = compute_metrics(
        pred_scaled, target_scaled,
        load_mean=99999.0, load_std=100.0,  # load_mean ignored when baseline_mw provided
        baseline_mw=baseline_mw,
    )
    # pred_mw = 0 * 100 + baseline_mw = baseline_mw
    # actual_mw = 0.1 * 100 + baseline_mw = baseline_mw + 10
    # MAE everywhere = 10
    assert out["mae"] == pytest.approx(10.0)

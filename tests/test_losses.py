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

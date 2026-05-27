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

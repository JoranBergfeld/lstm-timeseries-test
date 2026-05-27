"""LSTMForecaster: stacked LSTMCells + linear output head.

Forward pass loops over input timesteps in Python. This is slower than
the fused nn.LSTM kernel — that slowness is the price of building it
ourselves, which is the point of the project.

Dropout (if > 0) is applied to the hidden output of each layer EXCEPT
the last, between timesteps. This matches the dropout placement used in
torch.nn.LSTM with dropout > 0.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .cell import LSTMCell


class LSTMForecaster(nn.Module):
    def __init__(
        self,
        input_dim: int = 8,
        hidden_dim: int = 128,
        n_layers: int = 2,
        forecast_horizon: int = 24,
        dropout: float = 0.0,
    ):
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.forecast_horizon = forecast_horizon

        self.cells = nn.ModuleList(
            [
                LSTMCell(input_dim if i == 0 else hidden_dim, hidden_dim)
                for i in range(n_layers)
            ]
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.output_head = nn.Linear(hidden_dim, forecast_horizon)

    def forward(self, x: Tensor) -> Tensor:
        """x: (batch, seq_len, input_dim) → y: (batch, forecast_horizon)."""
        if x.dim() != 3 or x.size(-1) != self.input_dim:
            raise ValueError(
                f"expected x of shape (batch, seq_len, {self.input_dim}), got {tuple(x.shape)}"
            )
        batch, seq_len, _ = x.shape
        device, dtype = x.device, x.dtype

        # Initial (h, c) per layer
        h = [torch.zeros(batch, self.hidden_dim, device=device, dtype=dtype) for _ in range(self.n_layers)]
        c = [torch.zeros(batch, self.hidden_dim, device=device, dtype=dtype) for _ in range(self.n_layers)]

        for t in range(seq_len):
            inp = x[:, t, :]
            for layer_idx, cell in enumerate(self.cells):
                h_new, c_new = cell(inp, h[layer_idx], c[layer_idx])
                h[layer_idx] = h_new
                c[layer_idx] = c_new
                # Dropout between layers, not after the last
                if layer_idx < self.n_layers - 1:
                    inp = self.dropout(h_new)
                else:
                    inp = h_new

        return self.output_head(h[-1])

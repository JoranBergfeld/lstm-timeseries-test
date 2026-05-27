"""Hand-built LSTM cell. Gate math is written explicitly; we do NOT use
nn.LSTM or nn.LSTMCell — that's the point of the project.

Gate layout matches PyTorch's nn.LSTMCell: [i, f, g, o] along the
hidden dimension of the 4*hidden_dim output, so weights can be copied
across for the parity tests.

Forget-gate bias is initialized to 1.0 (Jozefowicz et al., 2015), which
encourages remembering by default and is empirically helpful.
"""
from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor, nn


class LSTMCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        # One projection produces all 4 gates at once
        self.W_x = nn.Linear(input_dim, 4 * hidden_dim, bias=True)
        self.W_h = nn.Linear(hidden_dim, 4 * hidden_dim, bias=False)
        self._init_forget_bias()

    def _init_forget_bias(self) -> None:
        with torch.no_grad():
            # Bias slice for the forget gate is the SECOND chunk of 4*hidden_dim
            self.W_x.bias[self.hidden_dim : 2 * self.hidden_dim].fill_(1.0)

    def forward(self, x_t: Tensor, h_prev: Tensor, c_prev: Tensor) -> Tuple[Tensor, Tensor]:
        """One LSTM step. Shapes:
            x_t:    (batch, input_dim)
            h_prev: (batch, hidden_dim)
            c_prev: (batch, hidden_dim)
        Returns: (h_t, c_t), each (batch, hidden_dim).
        """
        gates = self.W_x(x_t) + self.W_h(h_prev)         # (batch, 4*hidden_dim)
        i, f, g, o = gates.chunk(4, dim=-1)              # each (batch, hidden_dim)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c_t = f * c_prev + i * g
        h_t = o * torch.tanh(c_t)
        return h_t, c_t

"""Parity tests for our hand-built LSTMCell vs PyTorch's nn.LSTMCell.

These are the central correctness check for this project: if the math is
right, our cell must produce identical outputs to nn.LSTMCell given the
same input and parameters.

PyTorch lays out the 4 gates as [i, f, g, o] in that order in its
weight_ih and weight_hh matrices. We match that.
"""
import torch

from lstm_nl.model.cell import LSTMCell


def _copy_weights(our: LSTMCell, ref: torch.nn.LSTMCell) -> None:
    """Copy nn.LSTMCell's weights into our LSTMCell."""
    with torch.no_grad():
        our.W_x.weight.copy_(ref.weight_ih)
        # nn.LSTMCell has TWO bias vectors (ih + hh) that add; we keep a single bias.
        our.W_x.bias.copy_(ref.bias_ih + ref.bias_hh)
        our.W_h.weight.copy_(ref.weight_hh)


def test_forward_matches_nn_lstmcell():
    torch.manual_seed(0)
    input_dim, hidden_dim, batch = 8, 16, 4
    ref = torch.nn.LSTMCell(input_dim, hidden_dim)
    our = LSTMCell(input_dim, hidden_dim)
    _copy_weights(our, ref)

    x = torch.randn(batch, input_dim)
    h = torch.randn(batch, hidden_dim)
    c = torch.randn(batch, hidden_dim)

    h_ref, c_ref = ref(x, (h, c))
    h_our, c_our = our(x, h, c)

    torch.testing.assert_close(h_our, h_ref, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(c_our, c_ref, rtol=1e-5, atol=1e-6)


def test_multi_step_matches_nn_lstmcell():
    """Run T steps; final (h, c) must match."""
    torch.manual_seed(1)
    input_dim, hidden_dim, batch, T = 5, 12, 3, 20
    ref = torch.nn.LSTMCell(input_dim, hidden_dim)
    our = LSTMCell(input_dim, hidden_dim)
    _copy_weights(our, ref)

    xs = torch.randn(T, batch, input_dim)
    h_r = torch.zeros(batch, hidden_dim)
    c_r = torch.zeros(batch, hidden_dim)
    h_o = torch.zeros(batch, hidden_dim)
    c_o = torch.zeros(batch, hidden_dim)
    for t in range(T):
        h_r, c_r = ref(xs[t], (h_r, c_r))
        h_o, c_o = our(xs[t], h_o, c_o)
    torch.testing.assert_close(h_o, h_r, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(c_o, c_r, rtol=1e-5, atol=1e-6)


def test_gradients_flow_through_cell():
    torch.manual_seed(2)
    cell = LSTMCell(4, 8)
    x = torch.randn(2, 4, requires_grad=True)
    h = torch.randn(2, 8, requires_grad=True)
    c = torch.randn(2, 8, requires_grad=True)
    h2, c2 = cell(x, h, c)
    loss = (h2.pow(2).sum() + c2.pow(2).sum())
    loss.backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    assert cell.W_x.weight.grad is not None and cell.W_x.weight.grad.abs().sum() > 0
    assert cell.W_h.weight.grad is not None and cell.W_h.weight.grad.abs().sum() > 0


def test_initial_forget_bias_helps_long_term_memory():
    """We initialize forget-gate bias to 1.0 (Jozefowicz et al., 2015).
    Verify the cell sets that bias slice on construction."""
    cell = LSTMCell(4, 8)
    # bias is laid out as [i_bias, f_bias, g_bias, o_bias] each of size hidden_dim
    bias = cell.W_x.bias.detach()
    f_bias = bias[8:16]  # hidden_dim=8, second chunk
    assert torch.all(f_bias == 1.0)

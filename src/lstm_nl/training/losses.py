"""Loss-function selector."""
from __future__ import annotations

from torch import nn


def build_loss(name: str) -> nn.Module:
    name = name.lower()
    if name == "mse":
        return nn.MSELoss()
    if name == "mae":
        return nn.L1Loss()
    if name == "huber":
        return nn.HuberLoss(delta=1.0)
    raise ValueError(f"unknown loss function: {name!r}")

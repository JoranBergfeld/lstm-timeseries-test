"""Build optimizer and LR scheduler from a Config."""
from __future__ import annotations

from typing import Iterable

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LRScheduler,
    OneCycleLR,
    ReduceLROnPlateau,
    StepLR,
)

from lstm_nl.config import Config


def build_optimizer(params: Iterable[torch.nn.Parameter], cfg: Config) -> Optimizer:
    name = cfg.optimizer
    if name == "adam":
        return torch.optim.Adam(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    if name == "sgd":
        return torch.optim.SGD(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, momentum=0.9)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    raise ValueError(f"unknown optimizer: {name!r}")


def build_scheduler(
    optimizer: Optimizer, cfg: Config, *, steps_per_epoch: int
) -> LRScheduler | ReduceLROnPlateau | None:
    """Build the LR scheduler. Returns None if cfg.lr_scheduler == 'none'.

    Callers must step it correctly:
      - ReduceLROnPlateau: scheduler.step(val_loss) once per epoch
      - others: scheduler.step() once per epoch
    """
    name = cfg.lr_scheduler
    if name == "none":
        return None
    if name == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=cfg.lr_scheduler_factor,
            patience=cfg.lr_scheduler_patience,
        )
    if name == "cosine":
        return CosineAnnealingLR(optimizer, T_max=cfg.n_epochs)
    if name == "step":
        return StepLR(optimizer, step_size=max(1, cfg.lr_scheduler_patience), gamma=cfg.lr_scheduler_factor)
    if name == "onecycle":
        return OneCycleLR(
            optimizer,
            max_lr=cfg.learning_rate,
            epochs=cfg.n_epochs,
            steps_per_epoch=steps_per_epoch,
        )
    raise ValueError(f"unknown scheduler: {name!r}")

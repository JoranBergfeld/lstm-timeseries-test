"""Tracks best-so-far val loss and decides when to stop training."""
from __future__ import annotations

import math


class EarlyStopping:
    """Stop when `patience` consecutive val losses fail to improve on the best."""

    def __init__(self, patience: int = 7, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self._best = math.inf
        self._bad_count = 0

    @property
    def best(self) -> float:
        return self._best

    def is_best(self, val_loss: float) -> bool:
        """Return True if `val_loss` is a new best (and update tracker)."""
        if val_loss + self.min_delta < self._best:
            self._best = val_loss
            return True
        return False

    def should_stop(self, val_loss: float) -> bool:
        """Update internal counters and return True if training should stop."""
        if val_loss + self.min_delta < self._best:
            self._best = val_loss
            self._bad_count = 0
            return False
        self._bad_count += 1
        return self._bad_count > self.patience

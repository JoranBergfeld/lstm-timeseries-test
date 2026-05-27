"""Tests for EarlyStopping."""
from lstm_nl.training.early_stopping import EarlyStopping


def test_does_not_stop_when_improving():
    es = EarlyStopping(patience=3)
    for v in [1.0, 0.9, 0.8, 0.7, 0.6]:
        assert es.should_stop(v) is False


def test_stops_after_patience_without_improvement():
    es = EarlyStopping(patience=2)
    assert es.should_stop(1.0) is False  # first value
    assert es.should_stop(1.1) is False  # 1 bad epoch
    assert es.should_stop(1.2) is False  # 2 bad
    assert es.should_stop(1.3) is True   # 3 bad — exceeds patience


def test_resets_on_new_best():
    es = EarlyStopping(patience=2)
    es.should_stop(1.0)
    es.should_stop(1.1)
    es.should_stop(1.2)  # 2 bad
    assert es.should_stop(0.5) is False  # new best — counter resets
    assert es.should_stop(0.6) is False
    assert es.should_stop(0.7) is False
    assert es.should_stop(0.8) is True


def test_is_best_flag():
    es = EarlyStopping(patience=5)
    assert es.is_best(1.0) is True
    assert es.is_best(0.9) is True
    assert es.is_best(1.0) is False

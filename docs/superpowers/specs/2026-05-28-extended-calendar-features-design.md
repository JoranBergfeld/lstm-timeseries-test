# Extended Calendar Features (Bundle A)

**Status:** Design approved, awaiting implementation plan
**Date:** 2026-05-28
**Author:** Joran Bergfeld (with Claude)

## Motivation

The current best single-model config (`wider_weather_deviation_aug.yaml`) reaches ~4.15% test MAPE but exhibits a 15-20× train/val loss gap — clear overfitting. The README's "What we learned" section attributes most of the unsolved error to a soft ceiling of the vanilla LSTM architecture, and suggests future wins lie in architectural changes (Transformer, N-BEATS) or richer data.

This spec tests an alternative hypothesis before accepting that conclusion:

> **If the LSTM overfits because the only strong signal is the load lag (which it memorizes per-sample noise from), then adding more *generalizable* features — clean human-behavior signals the model currently has to derive from lags — may give the optimizer easier patterns to latch onto and reduce overfitting.**

The primary metric is the **train/val loss gap**, not test MAPE. Test MAPE improvement is gravy; a shrunk gap with flat MAPE already validates the hypothesis.

## Scope

Add a themed bundle of four new calendar/temporal features ("Bundle A"), producing five new feature columns (the cyclic hour-of-week feature contributes a sin/cos pair), behind a single opt-in config flag. No new external data sources beyond a hardcoded NL school-holiday calendar JSON.

Out of scope (deferred):
- Derived/rolling weather features (Bundle B)
- Explicit lag features (Bundle C)
- Architectural changes (Transformer, N-BEATS)

## Feature set

Four new features → five new feature columns:

| Column | Type | Standardized? | Source |
|---|---|---|---|
| `is_weekend` | binary {0, 1} | no | `local_dow >= 5` |
| `how_sin` | cyclic | no | `sin(2π · (hour + 24·dow) / 168)` |
| `how_cos` | cyclic | no | `cos(2π · (hour + 24·dow) / 168)` |
| `days_to_next_holiday` | continuous [0, 7] | **yes** (z-score) | Scan forward 8 days in `holidays.NL` |
| `is_school_holiday` | binary {0, 1} | no | Hardcoded NL school-holiday JSON |

`is_bridge_day` was considered during brainstorming but dropped in favor of `days_to_next_holiday`, which activates on more days and captures the same "holiday context" anticipation effect with a broader, smoother signal.

All features are computed in **Europe/Amsterdam local time**, consistent with the existing calendar features.

**`days_to_next_holiday` clipping:** values ≥ 7 are clipped to 7. Anything that far out is just "normal week" — the saturating-at-7 behavior keeps the feature on a bounded scale.

**`is_school_holiday` regional handling:** NL splits its summer break into three regions (Noord/Midden/Zuid) staggered by ~1 week. For national grid load we use the **union** — `is_school_holiday = 1` if *any* region is on break. Rationale: load shifts when any meaningful chunk of schools is off (parents take leave, family travel, businesses adjust); the relevant signal is "school system is in vacation mode somewhere." Christmas/spring/autumn breaks generally align nationally already.

**Cyclic `hour_of_week` rationale:** the existing model gets `dow_sin/cos` + `hour_sin/cos` separately and must learn the interaction internally. A direct period-168 cyclic encoding gives "Monday 09:00" as a unique input signal, reducing the inference burden on the hidden state.

## Schema strategy (backward compatibility)

Adding columns to the default feature output would break old saved runs that set `input_features: null` ("use all available"), because their checkpoints' input layer has a fixed dimension.

We gate the new features on a new config flag:

```python
# src/lstm_nl/config.py
class Config(BaseModel):
    ...
    extended_calendar: bool = False  # default off for back-compat
```

Behavior:
- `extended_calendar=False`: `build_features()` returns legacy `BASE_FEATURE_COLUMNS` (10 cols) / `FEATURE_COLUMNS` (15 cols). Old runs unaffected.
- `extended_calendar=True`: `build_features()` returns extended columns (15 / 20 cols).

New constants:

```python
EXTENDED_BASE_FEATURE_COLUMNS = BASE_FEATURE_COLUMNS + [
    "is_weekend", "how_sin", "how_cos",
    "days_to_next_holiday", "is_school_holiday",
]
EXTENDED_FEATURE_COLUMNS = EXTENDED_BASE_FEATURE_COLUMNS + WEATHER_COLUMNS
```

`fit_scaler_for_training` is updated to also fit `days_to_next_holiday` when `extended_calendar=True`.

Pydantic's default (`False`) ensures old `config.yaml` files without the flag still parse to the legacy code path. `forecast.py` → `evaluate_run_on_test_set` → `forecast_next_window` already read `cfg.input_features` and `cfg` from the saved per-run config, so old runs replay correctly.

## Data sources

### NL school holidays

`python-holidays` covers public holidays only. There is no reliable maintained library for NL school holidays. We ship the data ourselves.

**File:** `src/lstm_nl/data/calendars/nl_school_holidays.json`

**Schema:**
```json
[
  {"name": "summer", "region": "noord", "start": "2024-07-13", "end": "2024-08-25"},
  {"name": "summer", "region": "midden", "start": "2024-07-20", "end": "2024-09-01"},
  {"name": "kerstvakantie", "region": "all", "start": "2024-12-21", "end": "2025-01-05"}
]
```

- `start` inclusive, `end` exclusive (standard convention)
- `region` ∈ {`noord`, `midden`, `zuid`, `all`}
- Coverage: 2015-01-01 through 2027-12-31 (training data start through forecast-horizon buffer)
- Source: rijksoverheid.nl official schedule — URL documented in `src/lstm_nl/data/calendars/README.md`

**Loader:** `load_school_holidays(json_path) -> set[date]` returns the union-of-regions date set, computed once and cached.

### NL public holidays

Reuse the existing `holidays.country_holidays("NL")` calls from `features.py`. `days_to_next_holiday` scans forward up to 8 days, querying `holidays.NL` for both the current and next year when the window crosses a year boundary.

## Architecture / code structure

### New module: `src/lstm_nl/data/extended_calendar.py`

Holds the new feature-computation functions and the school-holiday loader:

```python
def compute_is_weekend(local_index: pd.DatetimeIndex) -> np.ndarray: ...
def compute_hour_of_week_cyclic(local_index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]: ...
def compute_days_to_next_holiday(local_index: pd.DatetimeIndex, clip: int = 7) -> np.ndarray: ...
def compute_is_school_holiday(local_index: pd.DatetimeIndex) -> np.ndarray: ...

def load_school_holidays(path: Path | None = None) -> frozenset[date]: ...
```

All functions operate on a pre-converted `Europe/Amsterdam` `DatetimeIndex` to keep timezone handling in one place (the caller in `features.py`).

### Modified module: `src/lstm_nl/data/features.py`

- Add `EXTENDED_BASE_FEATURE_COLUMNS`, `EXTENDED_FEATURE_COLUMNS` constants.
- Add `"days_to_next_holiday"` to `STANDARDIZABLE_COLUMNS` (conditional behavior: only fit when extended mode).
- Extend `build_features(..., extended_calendar: bool = False)` to call into `extended_calendar.py` and append the 6 new columns when flag is set.
- Extend `fit_scaler_for_training(..., extended_calendar: bool = False)` to include `days_to_next_holiday` in the standardization fit.

### Modified module: `src/lstm_nl/config.py`

Add `extended_calendar: bool = False`.

### Training loop / forecast paths

`src/lstm_nl/training/loop.py` and `src/lstm_nl/eval/forecast.py` pass `cfg.extended_calendar` through to `fit_scaler_for_training` and `build_features`. No structural changes.

## Experimental protocol

Two new configs to deconfound feature effect from existing regularization tricks:

1. **`configs/extended_calendar_baseline.yaml`** — clone of `baseline_with_weather.yaml` + `extended_calendar: true`. Minimally regularized; isolates pure feature contribution.
2. **`configs/extended_calendar_best.yaml`** — clone of `wider_weather_deviation_aug.yaml` + `extended_calendar: true`. Tests stacking on top of current best.

Cross-tabulating these against their respective parent configs (no extended_calendar) gives a 2×2 that separates "features add signal" from "features overlap with existing regularization."

**Seeds:** 3 per config (`seed ∈ {42, 0, 1}`). Noise floor ≈ 0.1pp at 3 seeds, given README's ±0.16pp spread at 5 seeds.

**Total runs:** 2 configs × 3 seeds = 6 new runs (plus 6 matched baselines if not already done — likely already exist for the comparison configs).

**Metrics collected per run:**
- Train loss, val loss → compute final-epoch ratio (the "gap")
- Test MAPE
- Per-horizon test MAE (already standard)
- `sample_forecasts.parquet` for holiday/weekend spot-check

## Success criteria

Ranked in priority order matching the stated goal:

1. **Primary:** Train/val loss gap shrinks ≥ 20% in the extended_calendar variants vs their parents. (Quantitative threshold; 20% is rough but meaningful — random seed noise alone is well below this.)
2. **Secondary:** Test MAPE does not regress by more than 0.1pp (≈ noise floor).
3. **Tertiary:** Spot-check of sample_forecasts.parquet shows reduced error on holidays/weekends/bridge days specifically.

**Outcomes interpretation:**
- ✅ Gap shrinks, MAPE flat/improves → **hypothesis confirmed**, vanilla LSTM has more capacity than this dataset rewards without richer features.
- ⚠️ Gap unchanged → features overlap with what LSTM absorbed from lags → architecture is more likely the ceiling.
- ❌ Gap shrinks, MAPE regresses by >0.1pp → features introducing bias (likely a calendar error — investigate school-holiday JSON or `days_to_next_holiday` logic before drawing conclusions).

## Testing

### New test file: `tests/test_extended_calendar.py`

Unit tests for each feature function:
- `is_weekend`: Sat/Sun NL-local → 1; Mon-Fri → 0. Edge case: Sunday 23:00 UTC in summer = Monday 01:00 NL local → 0.
- `hour_of_week`: distinct (sin, cos) for (Mon 09:00, Tue 09:00, Mon 10:00); identical for same hour-of-week across different weeks.
- `days_to_next_holiday`: hardcoded sequence against NL King's Day 2024 (Apr 27): Apr 20 → 7, Apr 26 → 1, Apr 27 → 0. Year-boundary: Dec 30 → 1 (New Year's Day next).
- `is_school_holiday`: hardcoded date in 2024 summer break (any region) → 1; regular Oct Monday → 0.
- `load_school_holidays`: file loads, returns non-empty set, contains a known 2024 summer-break date, excludes a known regular school day.

### Schema validation: `tests/test_school_holidays_data.py`

Validates the JSON data file:
- All records have required keys (`name`, `region`, `start`, `end`).
- Dates parse as ISO format; `end > start`.
- `region` ∈ {`noord`, `midden`, `zuid`, `all`}.
- Coverage: 2015-2027 includes at least one summer break, one Christmas break, one spring break, one autumn break per year.

### Extended integration tests: `tests/test_features.py`

- Backward-compat: `build_features(..., extended_calendar=False)` returns *exactly* legacy column set (test by name match).
- Extended path: `build_features(..., extended_calendar=True)` returns extended column set, in canonical order.
- Scaler integration: `fit_scaler_for_training(..., extended_calendar=True)` has stats for `days_to_next_holiday`; without the flag, does not.

## File map

**New files:**
- `src/lstm_nl/data/calendars/nl_school_holidays.json`
- `src/lstm_nl/data/calendars/README.md`
- `src/lstm_nl/data/extended_calendar.py`
- `configs/extended_calendar_baseline.yaml`
- `configs/extended_calendar_best.yaml`
- `tests/test_extended_calendar.py`
- `tests/test_school_holidays_data.py`

**Modified files:**
- `src/lstm_nl/data/features.py` (canonical column lists, `build_features` and `fit_scaler_for_training` plumbing)
- `src/lstm_nl/config.py` (`extended_calendar: bool = False`)
- `tests/test_features.py` (back-compat + extended-path tests)

**Estimated LOC:** ~150-250 including tests and the JSON data file.

## Risks and mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| School-holiday JSON has errors | medium | Schema validation test; cross-reference rijksoverheid.nl; include source URL in README. |
| `days_to_next_holiday` standardization differs train vs forecast time | low | Use existing `Scaler` plumbing — stats are persisted in `scaler.json`. |
| Backward compat regression for old runs | low | Default flag to `False`; add explicit back-compat test. |
| Features carry no new signal (LSTM already learned all of this from lags) | medium | This is itself a valid experimental outcome; documented in "Outcomes interpretation." |
| Train/val gap shrinks but for the wrong reason (e.g., regularization side-effect of having more inputs) | low-medium | The deconfounding 2×2 design (baseline vs best, with/without flag) catches this. |

## Open questions for implementation

None — design is sufficient to proceed to implementation planning.

# Extended Calendar Features Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add four new calendar/temporal features (`is_weekend`, cyclic `hour_of_week`, `days_to_next_holiday`, `is_school_holiday`) behind a single `extended_calendar` config flag, to test whether richer human-behavior signal reduces the train/val overfitting gap.

**Architecture:** New module `src/lstm_nl/data/extended_calendar.py` holds the four feature-computation functions plus a `load_school_holidays()` loader that reads a hardcoded JSON file (union of NL regions). `src/lstm_nl/data/features.py` gets a new `extended_calendar` parameter that, when true, appends 5 new columns to the canonical feature schema. The flag defaults to false for full backward compatibility with old runs.

**Tech Stack:** Python 3.12, pandas, numpy, pydantic (config), `holidays` lib (NL public holidays), pytest.

**Spec:** `docs/superpowers/specs/2026-05-28-extended-calendar-features-design.md`

---

## File Structure

**New files:**
- `src/lstm_nl/data/calendars/__init__.py` — empty, marks package
- `src/lstm_nl/data/calendars/nl_school_holidays.json` — NL school-holiday periods, 2015-2027, all regions
- `src/lstm_nl/data/calendars/README.md` — provenance, update instructions
- `src/lstm_nl/data/extended_calendar.py` — feature functions + loader
- `tests/test_extended_calendar.py` — unit tests for the four feature functions
- `tests/test_school_holidays_data.py` — JSON schema + coverage validation
- `tests/fixtures/test_school_holidays.json` — small fixture for feature tests
- `configs/extended_calendar_baseline.yaml` — experiment config 1
- `configs/extended_calendar_best.yaml` — experiment config 2

**Modified files:**
- `src/lstm_nl/config.py` — add `extended_calendar: bool = False`
- `src/lstm_nl/data/features.py` — add EXTENDED_* constants, extend `build_features`, extend `fit_scaler_for_training`
- `src/lstm_nl/training/loop.py` — pass `cfg.extended_calendar` through
- `src/lstm_nl/eval/forecast.py` — pass `cfg.extended_calendar` through
- `tests/test_features.py` — add back-compat assertion that the legacy path is unchanged

---

### Task 1: Add `extended_calendar` flag to Config

**Files:**
- Modify: `src/lstm_nl/config.py:53` (add after `input_features`)
- Test: `tests/test_config.py` (or `tests/test_extended_calendar.py` if `test_config.py` does not exist — check first)

- [ ] **Step 1: Check whether `tests/test_config.py` exists**

```bash
ls tests/test_config.py 2>/dev/null && echo "exists" || echo "missing"
```

If missing, add the test below to `tests/test_extended_calendar.py` (create the file). Otherwise add it to `tests/test_config.py`.

- [ ] **Step 2: Write the failing test**

Append to the chosen test file:

```python
from lstm_nl.config import Config


def test_extended_calendar_defaults_false():
    cfg = Config(run_name="t")
    assert cfg.extended_calendar is False


def test_extended_calendar_can_be_set_true():
    cfg = Config(run_name="t", extended_calendar=True)
    assert cfg.extended_calendar is True
```

- [ ] **Step 3: Run tests — expect failure**

```bash
pytest tests/test_extended_calendar.py::test_extended_calendar_defaults_false -v
```
Expected: FAIL with pydantic ValidationError ("Extra inputs are not permitted") because `Config` uses `extra="forbid"`.

- [ ] **Step 4: Add the field to Config**

In `src/lstm_nl/config.py`, after the `input_features` declaration (around line 53), add:

```python
    # When True, build_features appends 5 new calendar columns:
    #   is_weekend, how_sin, how_cos, days_to_next_holiday, is_school_holiday
    # Defaults to False so old runs (whose config.yaml does not contain this key)
    # remain on the legacy feature schema and replay correctly.
    extended_calendar: bool = False
```

- [ ] **Step 5: Run tests — expect pass**

```bash
pytest tests/test_extended_calendar.py -v
```
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/lstm_nl/config.py tests/test_extended_calendar.py
git commit -m "feat(config): add extended_calendar flag (default false)"
```

---

### Task 2: Create the school-holidays JSON data file

**Files:**
- Create: `src/lstm_nl/data/calendars/__init__.py`
- Create: `src/lstm_nl/data/calendars/nl_school_holidays.json`

This task is **data entry**, not code. The engineer must populate the full 2015-2027 range from the official source. Below is a minimal starter; the schema validation test in Task 3 will fail until coverage is complete.

- [ ] **Step 1: Create the package marker**

```bash
touch src/lstm_nl/data/calendars/__init__.py
```

- [ ] **Step 2: Create the JSON with starter records (real, verifiable 2024 dates)**

Write `src/lstm_nl/data/calendars/nl_school_holidays.json`:

```json
[
  {"name": "kerstvakantie", "region": "all", "start": "2023-12-23", "end": "2024-01-08"},
  {"name": "voorjaarsvakantie", "region": "noord", "start": "2024-02-17", "end": "2024-02-26"},
  {"name": "voorjaarsvakantie", "region": "midden", "start": "2024-02-24", "end": "2024-03-04"},
  {"name": "voorjaarsvakantie", "region": "zuid", "start": "2024-02-10", "end": "2024-02-19"},
  {"name": "meivakantie", "region": "all", "start": "2024-04-27", "end": "2024-05-06"},
  {"name": "zomervakantie", "region": "noord", "start": "2024-07-13", "end": "2024-08-25"},
  {"name": "zomervakantie", "region": "midden", "start": "2024-07-20", "end": "2024-09-01"},
  {"name": "zomervakantie", "region": "zuid", "start": "2024-07-06", "end": "2024-08-18"},
  {"name": "herfstvakantie", "region": "noord", "start": "2024-10-19", "end": "2024-10-28"},
  {"name": "herfstvakantie", "region": "midden", "start": "2024-10-19", "end": "2024-10-28"},
  {"name": "herfstvakantie", "region": "zuid", "start": "2024-10-12", "end": "2024-10-21"},
  {"name": "kerstvakantie", "region": "all", "start": "2024-12-21", "end": "2025-01-06"}
]
```

**Conventions:**
- `start` is inclusive; `end` is exclusive (the day school resumes).
- `region` ∈ {`noord`, `midden`, `zuid`, `all`}. Use `all` when the official schedule lists a single national date range (Christmas, May break).
- Dates are ISO 8601 (`YYYY-MM-DD`).

- [ ] **Step 3: Extend coverage to 2015-2027**

The starter only covers 2024. Populate the rest from the official source:

**Source:** <https://www.rijksoverheid.nl/onderwerpen/schoolvakanties/overzicht-schoolvakanties-per-schooljaar>
(historical years available via the archived schedules page or the Wayback Machine.)

For each school year from 2014-2015 through 2027-2028, add records for all five break types (zomer, herfst, kerst, voorjaar, mei) with the correct regional dates. The schema validation test in Task 3 will check completeness.

If 2026-2027 and 2027-2028 dates are not yet published when implementing, leave them out — the test allows the trailing year(s) to be missing (see Task 3, Step 2). Training data only goes through "today" so missing future years just means `is_school_holiday=0` for those rows.

- [ ] **Step 4: Commit**

```bash
git add src/lstm_nl/data/calendars/
git commit -m "data: NL school holidays 2015-2027 JSON (union of regions)"
```

---

### Task 3: Schema validation test for school-holidays JSON

**Files:**
- Create: `tests/test_school_holidays_data.py`

- [ ] **Step 1: Write the test file**

Create `tests/test_school_holidays_data.py`:

```python
"""Validate the NL school holidays JSON data file.

Two layers of checks:
1. Structural — every record well-formed.
2. Coverage — 2015 through (current year + 1) has at least one record of each
   major break type. Years beyond that are allowed to be empty (the official
   schedule is not always published far in advance).
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

DATA_PATH = (
    Path(__file__).parent.parent
    / "src" / "lstm_nl" / "data" / "calendars" / "nl_school_holidays.json"
)

VALID_REGIONS = {"noord", "midden", "zuid", "all"}
REQUIRED_BREAKS = {"zomervakantie", "herfstvakantie", "kerstvakantie", "voorjaarsvakantie", "meivakantie"}

# Coverage window: data must include records overlapping every year from
# START_YEAR through END_YEAR (inclusive).
START_YEAR = 2015
END_YEAR = 2025  # bump as future schedules are published


@pytest.fixture(scope="module")
def records() -> list[dict]:
    return json.loads(DATA_PATH.read_text())


def test_file_exists():
    assert DATA_PATH.exists(), f"missing: {DATA_PATH}"


def test_records_are_list(records):
    assert isinstance(records, list)
    assert len(records) > 0


def test_record_structure(records):
    for i, rec in enumerate(records):
        assert set(rec.keys()) == {"name", "region", "start", "end"}, (
            f"record {i} has wrong keys: {set(rec.keys())}"
        )
        assert rec["region"] in VALID_REGIONS, (
            f"record {i} has invalid region {rec['region']!r}"
        )
        start = date.fromisoformat(rec["start"])
        end = date.fromisoformat(rec["end"])
        assert end > start, f"record {i}: end {end} not after start {start}"


def test_required_break_coverage_per_year(records):
    """Each year in [START_YEAR, END_YEAR] must have at least one record per break type."""
    by_year: dict[int, set[str]] = {}
    for rec in records:
        start = date.fromisoformat(rec["start"])
        end = date.fromisoformat(rec["end"])
        # Use the year the break STARTS in (Christmas break spans Dec→Jan; counts as the Dec year).
        by_year.setdefault(start.year, set()).add(rec["name"])
        # Also count it for the school-year-ending year if it crosses years
        if end.year != start.year:
            by_year.setdefault(end.year, set()).add(rec["name"])

    missing: dict[int, set[str]] = {}
    for year in range(START_YEAR, END_YEAR + 1):
        seen = by_year.get(year, set())
        gaps = REQUIRED_BREAKS - seen
        if gaps:
            missing[year] = gaps
    assert not missing, f"missing break types per year: {missing}"
```

- [ ] **Step 2: Run the test**

```bash
pytest tests/test_school_holidays_data.py -v
```

Expected initial result: `test_required_break_coverage_per_year` FAILS until Task 2 step 3 is complete (full 2015-2025 data). The structural tests should pass with the starter JSON.

**Acceptance for this task:** all four tests PASS. If they don't, return to Task 2 step 3 and extend the JSON data.

- [ ] **Step 3: Commit**

```bash
git add tests/test_school_holidays_data.py
git commit -m "test: schema and coverage validation for NL school holidays JSON"
```

---

### Task 4: Create extended_calendar.py with load_school_holidays()

**Files:**
- Create: `src/lstm_nl/data/extended_calendar.py`
- Create: `tests/fixtures/test_school_holidays.json` — small isolated fixture for unit tests
- Modify: `tests/test_extended_calendar.py` (add new tests)

- [ ] **Step 1: Create the test fixture**

Create `tests/fixtures/test_school_holidays.json`:

```json
[
  {"name": "zomervakantie", "region": "noord", "start": "2024-08-01", "end": "2024-08-04"},
  {"name": "zomervakantie", "region": "midden", "start": "2024-08-02", "end": "2024-08-05"}
]
```

This fixture's union covers 2024-08-01 through 2024-08-04 inclusive (4 days).

- [ ] **Step 2: Write the failing test**

Append to `tests/test_extended_calendar.py`:

```python
from datetime import date
from pathlib import Path

from lstm_nl.data.extended_calendar import load_school_holidays

FIXTURE = Path(__file__).parent / "fixtures" / "test_school_holidays.json"


def test_load_school_holidays_returns_union_of_regions():
    dates = load_school_holidays(FIXTURE)
    # Union: Aug 1 (noord), Aug 2 (noord+midden), Aug 3 (noord+midden), Aug 4 (midden)
    expected = {
        date(2024, 8, 1), date(2024, 8, 2), date(2024, 8, 3), date(2024, 8, 4),
    }
    assert dates == expected


def test_load_school_holidays_returns_frozenset():
    dates = load_school_holidays(FIXTURE)
    assert isinstance(dates, frozenset)


def test_load_school_holidays_default_path_loads_real_file():
    dates = load_school_holidays()  # default path
    assert len(dates) > 0
    # A 2024 summer break date should be present
    assert date(2024, 8, 1) in dates
```

- [ ] **Step 3: Run — expect failure**

```bash
pytest tests/test_extended_calendar.py::test_load_school_holidays_returns_union_of_regions -v
```
Expected: FAIL with ImportError (module does not yet exist).

- [ ] **Step 4: Implement the module**

Create `src/lstm_nl/data/extended_calendar.py`:

```python
"""Extended calendar feature functions and NL school-holiday data loader.

All compute_* functions take a tz-aware DatetimeIndex already converted to
Europe/Amsterdam local time. The caller in features.py is responsible for the
timezone conversion.
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

_DEFAULT_SCHOOL_HOLIDAYS_PATH = Path(__file__).parent / "calendars" / "nl_school_holidays.json"


def load_school_holidays(path: Path | str | None = None) -> frozenset[date]:
    """Load NL school-holiday dates as the union of all regional schedules.

    Reads the JSON file at `path` (or the bundled default) and returns the
    frozenset of every date covered by any record. The `region` field is
    intentionally not preserved — for national grid load, the relevant signal
    is "is the school system in vacation mode anywhere", and the union
    captures exactly that.

    The JSON's `end` field is treated as exclusive (the day school resumes).
    """
    p = Path(path) if path is not None else _DEFAULT_SCHOOL_HOLIDAYS_PATH
    records = json.loads(p.read_text())
    dates: set[date] = set()
    for rec in records:
        start = date.fromisoformat(rec["start"])
        end = date.fromisoformat(rec["end"])  # exclusive
        d = start
        while d < end:
            dates.add(d)
            d += timedelta(days=1)
    return frozenset(dates)
```

- [ ] **Step 5: Run — expect pass**

```bash
pytest tests/test_extended_calendar.py -v
```
Expected: all three `load_school_holidays` tests PASS.

- [ ] **Step 6: Commit**

```bash
git add src/lstm_nl/data/extended_calendar.py tests/test_extended_calendar.py tests/fixtures/
git commit -m "feat(extended-calendar): load_school_holidays() returns union of NL regions"
```

---

### Task 5: Implement `compute_is_weekend`

**Files:**
- Modify: `src/lstm_nl/data/extended_calendar.py`
- Modify: `tests/test_extended_calendar.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_extended_calendar.py`:

```python
import pandas as pd

from lstm_nl.data.extended_calendar import compute_is_weekend


def test_is_weekend_weekdays_are_zero():
    # Monday through Friday, 2024 (Apr 1 is a Monday)
    idx = pd.DatetimeIndex(pd.date_range("2024-04-01", "2024-04-05", freq="D"))
    result = compute_is_weekend(idx)
    assert result.tolist() == [0, 0, 0, 0, 0]


def test_is_weekend_saturday_and_sunday_are_one():
    # Apr 6 Sat, Apr 7 Sun
    idx = pd.DatetimeIndex(pd.date_range("2024-04-06", "2024-04-07", freq="D"))
    result = compute_is_weekend(idx)
    assert result.tolist() == [1, 1]


def test_is_weekend_hourly_resolution():
    # Sunday Apr 7 hourly: all 24 hours should be 1
    idx = pd.date_range("2024-04-07", "2024-04-07 23:00", freq="h")
    result = compute_is_weekend(idx)
    assert result.tolist() == [1] * 24
```

- [ ] **Step 2: Run — expect failure**

```bash
pytest tests/test_extended_calendar.py::test_is_weekend_weekdays_are_zero -v
```
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement**

Append to `src/lstm_nl/data/extended_calendar.py`:

```python
def compute_is_weekend(local_index: pd.DatetimeIndex) -> np.ndarray:
    """Binary 0/1 array: 1 on Saturday and Sunday (in the provided local time).

    The caller is responsible for converting to local time before calling.
    Returns int8 array of the same length as `local_index`.
    """
    dow = local_index.dayofweek.to_numpy()  # Mon=0..Sun=6
    return (dow >= 5).astype(np.int8)
```

- [ ] **Step 4: Run — expect pass**

```bash
pytest tests/test_extended_calendar.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/data/extended_calendar.py tests/test_extended_calendar.py
git commit -m "feat(extended-calendar): compute_is_weekend"
```

---

### Task 6: Implement `compute_hour_of_week_cyclic`

**Files:**
- Modify: `src/lstm_nl/data/extended_calendar.py`
- Modify: `tests/test_extended_calendar.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_extended_calendar.py`:

```python
import math

import numpy as np

from lstm_nl.data.extended_calendar import compute_hour_of_week_cyclic


def test_hour_of_week_period_is_168():
    # Same hour-of-week one week apart → identical (sin, cos)
    idx = pd.DatetimeIndex([
        pd.Timestamp("2024-04-01 09:00"),  # Monday
        pd.Timestamp("2024-04-08 09:00"),  # Monday +7 days
    ])
    sin, cos = compute_hour_of_week_cyclic(idx)
    assert math.isclose(sin[0], sin[1], abs_tol=1e-12)
    assert math.isclose(cos[0], cos[1], abs_tol=1e-12)


def test_hour_of_week_distinct_for_different_hours():
    idx = pd.DatetimeIndex([
        pd.Timestamp("2024-04-01 09:00"),  # Monday 09:00
        pd.Timestamp("2024-04-02 09:00"),  # Tuesday 09:00
        pd.Timestamp("2024-04-01 10:00"),  # Monday 10:00
    ])
    sin, cos = compute_hour_of_week_cyclic(idx)
    # All three should have distinct (sin, cos) pairs
    pairs = list(zip(sin.tolist(), cos.tolist()))
    assert len(set(pairs)) == 3


def test_hour_of_week_monday_midnight_is_zero_angle():
    # Monday 00:00 → hour_of_week = 0 → (sin, cos) = (0, 1)
    idx = pd.DatetimeIndex([pd.Timestamp("2024-04-01 00:00")])  # Monday
    sin, cos = compute_hour_of_week_cyclic(idx)
    assert math.isclose(sin[0], 0.0, abs_tol=1e-12)
    assert math.isclose(cos[0], 1.0, abs_tol=1e-12)
```

- [ ] **Step 2: Run — expect failure**

```bash
pytest tests/test_extended_calendar.py::test_hour_of_week_period_is_168 -v
```
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement**

Append to `src/lstm_nl/data/extended_calendar.py`:

```python
def compute_hour_of_week_cyclic(local_index: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Cyclic (sin, cos) encoding of hour-of-week with period 168.

    hour_of_week = hour + 24 * dayofweek, where dayofweek is Mon=0..Sun=6.
    Provides "Monday 09:00" as a single unique signal rather than forcing the
    model to learn dow × hour interactions internally.

    Returns (sin_values, cos_values), each a float64 numpy array.
    """
    how = local_index.hour.to_numpy() + 24 * local_index.dayofweek.to_numpy()
    angle = 2.0 * math.pi * how / 168.0
    return np.sin(angle), np.cos(angle)
```

Make sure `import math` is at the top of `extended_calendar.py` (add if missing).

- [ ] **Step 4: Run — expect pass**

```bash
pytest tests/test_extended_calendar.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/data/extended_calendar.py tests/test_extended_calendar.py
git commit -m "feat(extended-calendar): compute_hour_of_week_cyclic (period 168)"
```

---

### Task 7: Implement `compute_days_to_next_holiday`

**Files:**
- Modify: `src/lstm_nl/data/extended_calendar.py`
- Modify: `tests/test_extended_calendar.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_extended_calendar.py`:

```python
from lstm_nl.data.extended_calendar import compute_days_to_next_holiday


def test_days_to_next_holiday_kingsday_sequence_2024():
    # King's Day NL 2024 is Saturday Apr 27. The 7 preceding days should descend 7→1,
    # the day itself should be 0, and the day after should clip at 7 (next holiday
    # is Ascension Day May 9, 12 days away).
    idx = pd.DatetimeIndex(pd.date_range("2024-04-20", "2024-04-28", freq="D"))
    result = compute_days_to_next_holiday(idx)
    expected = [7, 6, 5, 4, 3, 2, 1, 0, 7]  # Apr 20..28, last day is post-King's Day, clipped
    assert result.tolist() == expected


def test_days_to_next_holiday_year_boundary():
    # New Year's Day 2024 is Jan 1. Dec 31 2023 → 1 day to next holiday.
    idx = pd.DatetimeIndex([
        pd.Timestamp("2023-12-31"),
        pd.Timestamp("2024-01-01"),
    ])
    result = compute_days_to_next_holiday(idx)
    assert result.tolist() == [1, 0]


def test_days_to_next_holiday_clip_value():
    # Pick a date far from any holiday. April 14 2024 (Sunday) — next holiday is
    # April 27, 13 days away. Should clip to 7.
    idx = pd.DatetimeIndex([pd.Timestamp("2024-04-14")])
    result = compute_days_to_next_holiday(idx)
    assert result.tolist() == [7]


def test_days_to_next_holiday_constant_within_a_day():
    # All 24 hours of the same day must produce the same value (it's a date-level feature).
    idx = pd.date_range("2024-04-26", "2024-04-26 23:00", freq="h")  # Apr 26 = 1 day to King's Day
    result = compute_days_to_next_holiday(idx)
    assert result.tolist() == [1.0] * 24
```

- [ ] **Step 2: Run — expect failure**

```bash
pytest tests/test_extended_calendar.py::test_days_to_next_holiday_kingsday_sequence_2024 -v
```
Expected: FAIL (ImportError).

- [ ] **Step 3: Implement**

Append to `src/lstm_nl/data/extended_calendar.py`:

```python
def compute_days_to_next_holiday(local_index: pd.DatetimeIndex, clip: int = 7) -> np.ndarray:
    """For each timestamp, the number of days until the next NL public holiday.

    The day itself counts as 0. Anything beyond `clip` days saturates at `clip`,
    so the feature stays on a bounded scale. Date-level: all hours of the same
    date produce the same value.

    Returns a float64 array of the same length as `local_index`.
    """
    nl_holidays = holidays.country_holidays("NL")
    # Cache lookups per unique date so we don't re-scan 24 times per day.
    unique_dates = pd.unique(local_index.date)
    cache: dict[date, float] = {}
    for d in unique_dates:
        for delta in range(clip + 1):
            if (d + timedelta(days=delta)) in nl_holidays:
                cache[d] = float(delta)
                break
        else:
            cache[d] = float(clip)
    return np.array([cache[d] for d in local_index.date], dtype=float)
```

- [ ] **Step 4: Run — expect pass**

```bash
pytest tests/test_extended_calendar.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/data/extended_calendar.py tests/test_extended_calendar.py
git commit -m "feat(extended-calendar): compute_days_to_next_holiday (clipped at 7)"
```

---

### Task 8: Implement `compute_is_school_holiday`

**Files:**
- Modify: `src/lstm_nl/data/extended_calendar.py`
- Modify: `tests/test_extended_calendar.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_extended_calendar.py`:

```python
from lstm_nl.data.extended_calendar import compute_is_school_holiday


def test_is_school_holiday_uses_provided_set():
    holiday_set = frozenset({date(2024, 8, 1), date(2024, 8, 2)})
    idx = pd.DatetimeIndex([
        pd.Timestamp("2024-08-01"),
        pd.Timestamp("2024-08-02"),
        pd.Timestamp("2024-08-03"),
    ])
    result = compute_is_school_holiday(idx, holiday_set)
    assert result.tolist() == [1, 1, 0]


def test_is_school_holiday_hourly_resolution():
    holiday_set = frozenset({date(2024, 8, 1)})
    idx = pd.date_range("2024-08-01", "2024-08-01 23:00", freq="h")
    result = compute_is_school_holiday(idx, holiday_set)
    assert result.tolist() == [1] * 24


def test_is_school_holiday_empty_set_returns_zeros():
    result = compute_is_school_holiday(
        pd.DatetimeIndex([pd.Timestamp("2024-08-01")]),
        frozenset(),
    )
    assert result.tolist() == [0]
```

- [ ] **Step 2: Run — expect failure**

```bash
pytest tests/test_extended_calendar.py::test_is_school_holiday_uses_provided_set -v
```

- [ ] **Step 3: Implement**

Append to `src/lstm_nl/data/extended_calendar.py`:

```python
def compute_is_school_holiday(
    local_index: pd.DatetimeIndex,
    school_holiday_dates: frozenset[date],
) -> np.ndarray:
    """Binary 0/1 array: 1 on dates present in the provided school-holiday set.

    The caller passes the pre-loaded set (see load_school_holidays). Separating
    loading from computation keeps this function pure and lets callers cache
    the set across multiple build_features calls (train/val/test).
    """
    return np.array(
        [1 if d in school_holiday_dates else 0 for d in local_index.date],
        dtype=np.int8,
    )
```

- [ ] **Step 4: Run — expect pass**

```bash
pytest tests/test_extended_calendar.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/data/extended_calendar.py tests/test_extended_calendar.py
git commit -m "feat(extended-calendar): compute_is_school_holiday"
```

---

### Task 9: Extend feature constants in features.py

**Files:**
- Modify: `src/lstm_nl/data/features.py` (top constants block, ~lines 40-72)
- Modify: `tests/test_features.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_features.py`:

```python
from lstm_nl.data.features import (
    BASE_FEATURE_COLUMNS,
    EXTENDED_BASE_FEATURE_COLUMNS,
    EXTENDED_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    STANDARDIZABLE_COLUMNS,
)


def test_extended_base_columns_extend_legacy():
    assert EXTENDED_BASE_FEATURE_COLUMNS[: len(BASE_FEATURE_COLUMNS)] == BASE_FEATURE_COLUMNS


def test_extended_base_adds_five_new_columns():
    new = EXTENDED_BASE_FEATURE_COLUMNS[len(BASE_FEATURE_COLUMNS):]
    assert new == ["is_weekend", "how_sin", "how_cos", "days_to_next_holiday", "is_school_holiday"]


def test_extended_full_columns_include_weather():
    assert EXTENDED_FEATURE_COLUMNS == EXTENDED_BASE_FEATURE_COLUMNS + [
        "temperature_2m", "shortwave_radiation", "cloud_cover", "wind_speed_10m", "precipitation",
    ]


def test_days_to_next_holiday_is_standardizable():
    assert "days_to_next_holiday" in STANDARDIZABLE_COLUMNS


def test_legacy_constants_unchanged():
    # Back-compat regression test: old runs depend on these exact lists.
    assert BASE_FEATURE_COLUMNS == [
        "load_scaled", "baseline_scaled",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
        "is_holiday", "daylight_hours",
    ]
    assert FEATURE_COLUMNS[: len(BASE_FEATURE_COLUMNS)] == BASE_FEATURE_COLUMNS
```

- [ ] **Step 2: Run — expect failure**

```bash
pytest tests/test_features.py -v
```
Expected: FAIL with ImportError on `EXTENDED_BASE_FEATURE_COLUMNS`.

- [ ] **Step 3: Edit `src/lstm_nl/data/features.py`**

Locate the existing constants block (around line 45-72) and add after `FEATURE_COLUMNS`:

```python
# Extended schema: legacy columns + 5 new calendar/temporal features.
# Activated when build_features is called with extended_calendar=True.
EXTENDED_BASE_FEATURE_COLUMNS: list[str] = BASE_FEATURE_COLUMNS + [
    "is_weekend",
    "how_sin",
    "how_cos",
    "days_to_next_holiday",
    "is_school_holiday",
]
EXTENDED_FEATURE_COLUMNS: list[str] = EXTENDED_BASE_FEATURE_COLUMNS + WEATHER_COLUMNS
```

Then update `STANDARDIZABLE_COLUMNS` to include `days_to_next_holiday`:

```python
STANDARDIZABLE_COLUMNS: list[str] = [
    "load",
    "daylight_hours",
    "days_to_next_holiday",
    "temperature_2m",
    "shortwave_radiation",
    "cloud_cover",
    "wind_speed_10m",
    "precipitation",
]
```

**Note:** adding `days_to_next_holiday` to `STANDARDIZABLE_COLUMNS` is safe because `Scaler.fit` accepts a `columns` argument naming exactly which columns to fit — it doesn't blindly use all standardizables. `fit_scaler_for_training` (modified in Task 10) decides whether to include this column in the fit based on the `extended_calendar` flag.

- [ ] **Step 4: Run — expect pass**

```bash
pytest tests/test_features.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/data/features.py tests/test_features.py
git commit -m "feat(features): add EXTENDED_*_FEATURE_COLUMNS constants"
```

---

### Task 10: Extend `fit_scaler_for_training` for extended_calendar

**Files:**
- Modify: `src/lstm_nl/data/features.py` (fit_scaler_for_training function)
- Modify: `tests/test_features.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_features.py`:

```python
import pandas as pd

from lstm_nl.data.features import fit_scaler_for_training


def _toy_load_df(n_days: int = 60) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=n_days * 24, freq="h", tz="UTC")
    # Simple load pattern with non-zero variance
    load = 10_000 + 1_000 * (idx.hour - 12)
    return pd.DataFrame({"load": load}, index=idx)


def test_fit_scaler_extended_calendar_off_omits_days_to_next_holiday():
    scaler = fit_scaler_for_training(_toy_load_df(), extended_calendar=False)
    assert "days_to_next_holiday" not in scaler.stats


def test_fit_scaler_extended_calendar_on_includes_days_to_next_holiday():
    scaler = fit_scaler_for_training(_toy_load_df(), extended_calendar=True)
    assert "days_to_next_holiday" in scaler.stats
    mean, std = scaler.stats["days_to_next_holiday"]
    assert 0.0 <= mean <= 7.0
    assert std > 0.0


def test_fit_scaler_extended_calendar_default_is_off():
    scaler = fit_scaler_for_training(_toy_load_df())
    assert "days_to_next_holiday" not in scaler.stats
```

- [ ] **Step 2: Run — expect failure**

```bash
pytest tests/test_features.py::test_fit_scaler_extended_calendar_on_includes_days_to_next_holiday -v
```
Expected: FAIL (`fit_scaler_for_training` does not accept `extended_calendar` kwarg).

- [ ] **Step 3: Edit `fit_scaler_for_training` in `src/lstm_nl/data/features.py`**

Update the function signature and body. Find the existing function (around line 167-208) and replace it with:

```python
def fit_scaler_for_training(
    train_load: pd.DataFrame,
    *,
    weather: pd.DataFrame | None = None,
    extended_calendar: bool = False,
    latitude: float = _DEFAULT_LATITUDE,
) -> Scaler:
    """Fit a Scaler on every standardizable feature derivable from the training data.

    - Always fits "load" (from train_load["load"]) and "daylight_hours" (computed
      from train_load's index in local NL time).
    - If `weather` is provided, also fits each column in WEATHER_COLUMNS.
      Only timestamps overlapping `train_load.index` contribute to the fit.
    - If `extended_calendar=True`, also fits "days_to_next_holiday".

    This is the recommended entry point for the training loop: pass the training
    split (raw load + raw weather) and get back a scaler ready for build_features().
    """
    if "load" not in train_load.columns:
        raise ValueError("train_load must have a 'load' column")
    if train_load.index.tz is None:
        raise ValueError("train_load index must be tz-aware")

    local = train_load.index.tz_convert("Europe/Amsterdam")
    fit_df = pd.DataFrame(
        {
            "load": train_load["load"].to_numpy(dtype=float),
            "daylight_hours": _daylight_hours(local, latitude=latitude),
        },
        index=train_load.index,
    )

    if weather is not None:
        if weather.index.tz is None:
            raise ValueError("weather index must be tz-aware")
        missing = [c for c in WEATHER_COLUMNS if c not in weather.columns]
        if missing:
            raise ValueError(f"weather DataFrame missing columns: {missing}")
        weather_aligned = weather[WEATHER_COLUMNS].reindex(train_load.index)
        for c in WEATHER_COLUMNS:
            fit_df[c] = weather_aligned[c].to_numpy(dtype=float)

    if extended_calendar:
        from lstm_nl.data.extended_calendar import compute_days_to_next_holiday
        fit_df["days_to_next_holiday"] = compute_days_to_next_holiday(local)

    columns_to_fit = [c for c in STANDARDIZABLE_COLUMNS if c in fit_df.columns]
    return Scaler.fit(fit_df, columns=columns_to_fit)
```

The import is inline to avoid a circular import (extended_calendar lives in the same `data` package and may eventually need features.py's `Scaler`).

- [ ] **Step 4: Run — expect pass**

```bash
pytest tests/test_features.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/data/features.py tests/test_features.py
git commit -m "feat(features): fit_scaler_for_training honors extended_calendar flag"
```

---

### Task 11: Extend `build_features` for extended_calendar

**Files:**
- Modify: `src/lstm_nl/data/features.py` (`build_features` function)
- Modify: `tests/test_features.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_features.py`:

```python
from lstm_nl.data.features import build_features


def test_build_features_legacy_path_unchanged():
    df = _toy_load_df()
    scaler = fit_scaler_for_training(df)
    feats = build_features(df, scaler=scaler)
    assert list(feats.columns) == BASE_FEATURE_COLUMNS


def test_build_features_extended_path_appends_five_columns():
    df = _toy_load_df()
    scaler = fit_scaler_for_training(df, extended_calendar=True)
    feats = build_features(df, scaler=scaler, extended_calendar=True)
    assert list(feats.columns) == EXTENDED_BASE_FEATURE_COLUMNS


def test_build_features_extended_default_is_off():
    df = _toy_load_df()
    scaler = fit_scaler_for_training(df)
    feats = build_features(df, scaler=scaler)  # no extended_calendar arg
    assert list(feats.columns) == BASE_FEATURE_COLUMNS


def test_build_features_extended_days_to_next_holiday_is_standardized():
    # The values in the output should be z-scored (mean ~0 over training data).
    df = _toy_load_df(n_days=365)  # one year — should cover several holidays
    scaler = fit_scaler_for_training(df, extended_calendar=True)
    feats = build_features(df, scaler=scaler, extended_calendar=True)
    col = feats["days_to_next_holiday"]
    # Mean should be near 0 (it's z-scored on this same data)
    assert abs(col.mean()) < 0.1


def test_build_features_extended_is_weekend_takes_two_values():
    df = _toy_load_df(n_days=14)
    scaler = fit_scaler_for_training(df, extended_calendar=True)
    feats = build_features(df, scaler=scaler, extended_calendar=True)
    assert set(feats["is_weekend"].unique()) <= {0, 1}
    assert 0 in feats["is_weekend"].unique() and 1 in feats["is_weekend"].unique()
```

- [ ] **Step 2: Run — expect failure**

```bash
pytest tests/test_features.py::test_build_features_extended_path_appends_five_columns -v
```
Expected: FAIL (build_features does not accept extended_calendar yet).

- [ ] **Step 3: Edit `build_features` in `src/lstm_nl/data/features.py`**

Find the existing `build_features` function (around line 211-302) and modify the signature and body. The cleanest change is to add the new parameter and a block before the `output_cols` selection.

Update the signature:

```python
def build_features(
    df: pd.DataFrame,
    *,
    scaler: Scaler,
    weather: pd.DataFrame | None = None,
    baseline: pd.Series | None = None,
    predict_deviations: bool = False,
    extended_calendar: bool = False,
) -> pd.DataFrame:
```

Update the docstring's first paragraph (replace the first paragraph after the `"""`):

```python
    """Compute model-input features from hourly NL load.

    Returns BASE_FEATURE_COLUMNS (10 cols) when weather is None and
    extended_calendar is False, FEATURE_COLUMNS (15 cols) when weather is provided.
    When extended_calendar is True, 5 additional columns are appended:
    EXTENDED_BASE_FEATURE_COLUMNS (15 cols) without weather,
    EXTENDED_FEATURE_COLUMNS (20 cols) with weather.
    ...
```

Then, in the function body, **after the existing `cols` dict is fully populated with the base columns but BEFORE the weather block and before the final column selection**, insert the extended-calendar block.

Locate this code in `build_features`:

```python
    cols: dict[str, np.ndarray] = {
        "load_scaled": load_scaled,
        "baseline_scaled": baseline_scaled,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "dow_sin": dow_sin,
        "dow_cos": dow_cos,
        "month_sin": month_sin,
        "month_cos": month_cos,
        "is_holiday": is_holiday,
        "daylight_hours": daylight,
    }
```

Immediately after that block, insert:

```python
    if extended_calendar:
        from lstm_nl.data.extended_calendar import (
            compute_days_to_next_holiday,
            compute_hour_of_week_cyclic,
            compute_is_school_holiday,
            compute_is_weekend,
            load_school_holidays,
        )
        school_dates = load_school_holidays()
        how_sin, how_cos = compute_hour_of_week_cyclic(local)
        cols["is_weekend"] = compute_is_weekend(local)
        cols["how_sin"] = how_sin
        cols["how_cos"] = how_cos
        cols["days_to_next_holiday"] = scaler.transform(
            "days_to_next_holiday",
            compute_days_to_next_holiday(local),
        )
        cols["is_school_holiday"] = compute_is_school_holiday(local, school_dates)
```

Finally, update the column-selection branch at the end of the function. Find:

```python
    if weather is not None:
        ...
        output_cols = FEATURE_COLUMNS
    else:
        output_cols = BASE_FEATURE_COLUMNS

    return pd.DataFrame(cols, index=df.index)[output_cols]
```

Replace with:

```python
    if weather is not None:
        if weather.index.tz is None:
            raise ValueError("weather index must be tz-aware")
        missing = [c for c in WEATHER_COLUMNS if c not in weather.columns]
        if missing:
            raise ValueError(f"weather DataFrame missing columns: {missing}")
        weather_aligned = weather[WEATHER_COLUMNS].reindex(df.index)
        for c in WEATHER_COLUMNS:
            cols[c] = scaler.transform(c, weather_aligned[c].to_numpy(dtype=float))
        output_cols = EXTENDED_FEATURE_COLUMNS if extended_calendar else FEATURE_COLUMNS
    else:
        output_cols = EXTENDED_BASE_FEATURE_COLUMNS if extended_calendar else BASE_FEATURE_COLUMNS

    return pd.DataFrame(cols, index=df.index)[output_cols]
```

(Keep the weather block — it's there in the original. Only the `output_cols` selection lines change.)

- [ ] **Step 4: Run — expect pass**

```bash
pytest tests/test_features.py -v tests/test_extended_calendar.py -v
```

- [ ] **Step 5: Commit**

```bash
git add src/lstm_nl/data/features.py tests/test_features.py
git commit -m "feat(features): build_features supports extended_calendar=True"
```

---

### Task 12: Wire `cfg.extended_calendar` through training and forecast paths

**Files:**
- Modify: `src/lstm_nl/training/loop.py` (around lines 116-125)
- Modify: `src/lstm_nl/eval/forecast.py` (around lines 114-125 and 218-221)
- Modify: `tests/test_features.py` (add a smoke test that runs a tiny build_features end-to-end)

- [ ] **Step 1: Write the failing integration test**

Append to `tests/test_features.py`:

```python
def test_build_features_extended_with_weather():
    """End-to-end shape check: extended_calendar=True + weather → 20 cols in canonical order."""
    df = _toy_load_df()
    weather = pd.DataFrame(
        {
            "temperature_2m": [10.0] * len(df),
            "shortwave_radiation": [100.0] * len(df),
            "cloud_cover": [50.0] * len(df),
            "wind_speed_10m": [5.0] * len(df),
            "precipitation": [0.0] * len(df),
        },
        index=df.index,
    )
    scaler = fit_scaler_for_training(df, weather=weather, extended_calendar=True)
    feats = build_features(df, scaler=scaler, weather=weather, extended_calendar=True)
    assert list(feats.columns) == EXTENDED_FEATURE_COLUMNS
    assert len(feats) == len(df)
```

- [ ] **Step 2: Run — should pass already (Task 11 covered the build_features side)**

```bash
pytest tests/test_features.py::test_build_features_extended_with_weather -v
```

- [ ] **Step 3: Edit `src/lstm_nl/training/loop.py`**

Find the line (around line 116):

```python
    scaler = fit_scaler_for_training(train_raw, weather=weather_df)
```

Replace with:

```python
    scaler = fit_scaler_for_training(
        train_raw, weather=weather_df, extended_calendar=cfg.extended_calendar
    )
```

Then find the `bf_kwargs` setup (around line 119):

```python
    bf_kwargs = dict(scaler=scaler, weather=weather_df)
    if use_baseline:
        bf_kwargs["predict_deviations"] = cfg.predict_deviations
```

Replace with:

```python
    bf_kwargs = dict(scaler=scaler, weather=weather_df, extended_calendar=cfg.extended_calendar)
    if use_baseline:
        bf_kwargs["predict_deviations"] = cfg.predict_deviations
```

- [ ] **Step 4: Edit `src/lstm_nl/eval/forecast.py`**

Find the `build_features` call in `forecast_next_window` (around line 114):

```python
    feats = build_features(
        window,
        scaler=scaler,
        weather=weather,
        baseline=window_baseline,
        predict_deviations=cfg.predict_deviations,
    )
```

Replace with:

```python
    feats = build_features(
        window,
        scaler=scaler,
        weather=weather,
        baseline=window_baseline,
        predict_deviations=cfg.predict_deviations,
        extended_calendar=cfg.extended_calendar,
    )
```

Then find the `bf_kwargs` setup in `evaluate_run_on_test_set` (around line 218):

```python
    bf_kwargs = dict(scaler=scaler, weather=weather_df)
    if cfg.predict_deviations:
        bf_kwargs["predict_deviations"] = True
    test_feats = build_features(test_raw, baseline=test_raw.get("baseline"), **bf_kwargs)
```

Replace with:

```python
    bf_kwargs = dict(scaler=scaler, weather=weather_df, extended_calendar=cfg.extended_calendar)
    if cfg.predict_deviations:
        bf_kwargs["predict_deviations"] = True
    test_feats = build_features(test_raw, baseline=test_raw.get("baseline"), **bf_kwargs)
```

- [ ] **Step 5: Run full test suite to catch regressions**

```bash
pytest -v
```
Expected: all existing tests still pass; new tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/lstm_nl/training/loop.py src/lstm_nl/eval/forecast.py tests/test_features.py
git commit -m "feat(training,forecast): pass cfg.extended_calendar through pipelines"
```

---

### Task 13: Create experiment configs

**Files:**
- Create: `configs/extended_calendar_baseline.yaml`
- Create: `configs/extended_calendar_best.yaml`

- [ ] **Step 1: Read the parent configs**

```bash
cat configs/baseline_with_weather.yaml
cat configs/wider_weather_deviation_aug.yaml
```

Make a mental note of their contents — we will duplicate each, change `run_name`, and add `extended_calendar: true`.

- [ ] **Step 2: Create `configs/extended_calendar_baseline.yaml`**

```bash
cp configs/baseline_with_weather.yaml configs/extended_calendar_baseline.yaml
```

Then edit `configs/extended_calendar_baseline.yaml`:
- Change the `run_name` value to `extended_calendar_baseline`
- Add a top-level line: `extended_calendar: true`
- Preserve all other settings (weather path, dropout, etc.)

Use the Edit tool, not sed/cat, to make the changes.

- [ ] **Step 3: Create `configs/extended_calendar_best.yaml`**

```bash
cp configs/wider_weather_deviation_aug.yaml configs/extended_calendar_best.yaml
```

Then edit `configs/extended_calendar_best.yaml`:
- Change `run_name` to `extended_calendar_best`
- Add a top-level line: `extended_calendar: true`
- Preserve all other settings (MixUp, deviation mode, wider hidden, etc.)

- [ ] **Step 4: Verify the configs load**

```bash
python -c "from lstm_nl.config import load_config; \
print(load_config('configs/extended_calendar_baseline.yaml').extended_calendar); \
print(load_config('configs/extended_calendar_best.yaml').extended_calendar)"
```
Expected output:
```
True
True
```

- [ ] **Step 5: Commit**

```bash
git add configs/extended_calendar_baseline.yaml configs/extended_calendar_best.yaml
git commit -m "feat(configs): extended_calendar_baseline + _best experiment configs"
```

---

### Task 14: Add calendars README

**Files:**
- Create: `src/lstm_nl/data/calendars/README.md`

- [ ] **Step 1: Write the README**

Create `src/lstm_nl/data/calendars/README.md`:

```markdown
# NL school-holiday calendar data

`nl_school_holidays.json` lists NL school-holiday periods used by the
`is_school_holiday` feature (see `src/lstm_nl/data/extended_calendar.py`).

## Schema

Each record:
- `name`: one of `zomervakantie`, `herfstvakantie`, `kerstvakantie`, `voorjaarsvakantie`, `meivakantie`
- `region`: one of `noord`, `midden`, `zuid`, `all` (use `all` when the official schedule lists a single national date)
- `start`: ISO date, inclusive
- `end`: ISO date, exclusive (the day school resumes)

## Loading

`load_school_holidays()` returns the **union** of all regions as a `frozenset[date]`.
For national grid load, the union is what matters — load shifts whenever any
meaningful slice of schools is on break.

## Source

Official NL school schedules: <https://www.rijksoverheid.nl/onderwerpen/schoolvakanties/overzicht-schoolvakanties-per-schooljaar>

Historical years (pre-2020) are sometimes only available via archived pages or
the Wayback Machine: <https://web.archive.org/web/*/rijksoverheid.nl/onderwerpen/schoolvakanties>

## Updating

When a new school year is published (typically ~1 year in advance):
1. Add records for all five break types and all three regions.
2. Run `pytest tests/test_school_holidays_data.py` and bump `END_YEAR` in
   `test_required_break_coverage_per_year` to cover the new year.
3. Commit both changes together.
```

- [ ] **Step 2: Commit**

```bash
git add src/lstm_nl/data/calendars/README.md
git commit -m "docs: README for NL school-holiday data file"
```

---

### Task 15: End-to-end smoke test

**Files:**
- Modify: `tests/test_features.py` (one final integration test)

Goal: prove that `train_one_run` works end-to-end with `extended_calendar=true`, by mocking the data path with a tiny synthetic dataset.

- [ ] **Step 1: Inspect existing training-loop tests for the pattern**

```bash
grep -rln "train_one_run" tests/
```

If a similar smoke test already exists (e.g. `tests/test_training_loop.py`), follow its pattern. Otherwise, add the test below as a new file.

- [ ] **Step 2: Write the integration test**

Create or append to `tests/test_extended_calendar_integration.py`:

```python
"""End-to-end smoke test: train_one_run works with extended_calendar=True."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest

from lstm_nl.config import Config
from lstm_nl.training.loop import train_one_run


@pytest.fixture
def tiny_load_parquet(tmp_path):
    # 2 years of hourly data — enough to span all four major holiday types and
    # several school-holiday periods, and to give train/val/test splits.
    idx = pd.date_range("2023-01-01", "2024-12-31 23:00", freq="h", tz="UTC")
    load = 10_000 + 1_500 * (idx.hour - 12) + 500 * (idx.dayofweek < 5).astype(int)
    df = pd.DataFrame({"load": load.astype(float)}, index=idx)
    p = tmp_path / "tiny_load.parquet"
    df.to_parquet(p)
    return p


def test_train_one_run_with_extended_calendar(tiny_load_parquet, tmp_path):
    cfg = Config(
        run_name="smoke_extended_calendar",
        seed=0,
        hidden_dim=16,
        n_layers=1,
        input_seq_len=24,
        forecast_horizon=8,
        n_epochs=2,
        batch_size=32,
        early_stopping_patience=99,  # disable for this short run
        train_end="2024-06-01",
        val_end="2024-09-01",
        extended_calendar=True,
    )
    art = train_one_run(cfg, raw_load_path=tiny_load_parquet, runs_root=tmp_path / "runs")
    # Run dir exists and contains expected artifacts
    assert (art.run_dir / "checkpoint_best.pt").exists()
    assert (art.run_dir / "scaler.json").exists()
    assert (art.run_dir / "config.yaml").exists()
    # Scaler has the new column standardized
    import json
    scaler_data = json.loads((art.run_dir / "scaler.json").read_text())
    assert "days_to_next_holiday" in scaler_data["stats"]
```

- [ ] **Step 3: Run the smoke test**

```bash
pytest tests/test_extended_calendar_integration.py -v
```
Expected: PASS (may take 10-30 seconds — it's running an actual training loop).

- [ ] **Step 4: Run the full test suite one final time**

```bash
pytest -v
```
Expected: all tests pass — the spec is fully implemented.

- [ ] **Step 5: Commit**

```bash
git add tests/test_extended_calendar_integration.py
git commit -m "test: end-to-end smoke for train_one_run with extended_calendar=True"
```

---

## Done

At this point:
- All 5 new feature columns are computed and standardized (where appropriate) behind the `extended_calendar` flag.
- Old runs and configs are untouched and continue to work.
- Two experiment configs (`extended_calendar_baseline.yaml` and `extended_calendar_best.yaml`) are ready to be trained.
- Full test coverage: 1 config test, 4 school-holiday data tests, ~15 feature-function tests, 6 features.py integration tests, 1 end-to-end smoke test.

## Running the experiment (out of scope for this implementation plan)

Once implementation is merged, the experiment described in the spec is:

```bash
# Parent configs (already have runs; re-train if needed for fair comparison)
for seed in 42 0 1; do
  python scripts/train.py --config configs/baseline_with_weather.yaml seed=$seed
  python scripts/train.py --config configs/wider_weather_deviation_aug.yaml seed=$seed
done

# New configs with the extended calendar
for seed in 42 0 1; do
  python scripts/train.py --config configs/extended_calendar_baseline.yaml seed=$seed
  python scripts/train.py --config configs/extended_calendar_best.yaml seed=$seed
done
```

Then compare train/val loss gap and test MAPE pairwise (with/without extended_calendar) via the Streamlit dashboard's Compare page.

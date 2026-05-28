"""Validate the NL school holidays JSON data file.

Two layers of checks:
1. Structural — every record is well-formed (keys, regions, names, date ordering).
2. Coverage — required break types are present per year.

Coverage design rationale
--------------------------
The data file contains 72 records covering 2015-2025.

  ALWAYS_REQUIRED = {zomervakantie, kerstvakantie, meivakantie}
    These three break types are legally published in the Dutch school calendar
    (Ministerie van OCW) for every year.  We have them for 2015-2025.

  herfstvakantie / voorjaarsvakantie
    These dates are advisory (advised by the government, set per school/board)
    and were not available in machine-readable official regulations before 2022.
    Consequently the data file only contains them from 2022 onward.

    However the two break types did not both start being tracked at the same
    school year boundary:

      * herfstvakantie  — present for 2022, 2023, 2024
          (2025 data does not yet include a herfst record; the 2025 school
          year's herfstvakantie falls in Oct/Nov 2025, beyond the data horizon)

      * voorjaarsvakantie — present for 2023, 2024, 2025
          (the 2022 voorjaarsvakantie (Feb 2022) was not sourced; herfst 2022
          was available but the corresponding voorjaar was not)

    These ranges are validated separately below.

Year-attribution rule for Christmas break
-------------------------------------------
kerstvakantie records span December → January (e.g., 2024-12-21 → 2025-01-06).
Each such record is counted in BOTH the start-year AND the end-year so that
both years are credited with having a kerstvakantie.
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
VALID_NAMES = {
    "zomervakantie",
    "herfstvakantie",
    "kerstvakantie",
    "voorjaarsvakantie",
    "meivakantie",
}

# --- Coverage tiers ---
# Tier 1: legally-published breaks, available for every year in the dataset.
ALWAYS_REQUIRED = {"zomervakantie", "kerstvakantie", "meivakantie"}
ALWAYS_YEARS = range(2015, 2026)  # 2015-2025 inclusive

# Tier 2a: herfstvakantie — advisory, sourced from 2022 up to (and including) 2024.
# The 2025 herfstvakantie (Oct/Nov 2025) is beyond the current data horizon.
HERFST_REQUIRED_YEARS = range(2022, 2025)  # 2022-2024 inclusive

# Tier 2b: voorjaarsvakantie — advisory, sourced from 2023 onward.
# The Feb 2022 voorjaarsvakantie was not available when the data file was built.
VOORJAAR_REQUIRED_YEARS = range(2023, 2026)  # 2023-2025 inclusive


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_year_index(records: list[dict]) -> dict[int, set[str]]:
    """Return {year: {break_names}} with Christmas records counted in both years."""
    by_year: dict[int, set[str]] = {}
    for rec in records:
        start = date.fromisoformat(rec["start"])
        end = date.fromisoformat(rec["end"])
        by_year.setdefault(start.year, set()).add(rec["name"])
        if end.year != start.year:
            # e.g. kerstvakantie 2024-12-21 → 2025-01-06 counts for both 2024 and 2025
            by_year.setdefault(end.year, set()).add(rec["name"])
    return by_year


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def records() -> list[dict]:
    return json.loads(DATA_PATH.read_text())


# ---------------------------------------------------------------------------
# Structural tests
# ---------------------------------------------------------------------------

def test_file_exists():
    assert DATA_PATH.exists(), f"missing: {DATA_PATH}"


def test_records_are_list(records):
    assert isinstance(records, list)
    assert len(records) > 0


def test_record_structure(records):
    """Every record must have exactly the four required keys with valid values."""
    expected_keys = {"name", "region", "start", "end"}
    for i, rec in enumerate(records):
        assert set(rec.keys()) == expected_keys, (
            f"record {i} has wrong keys: {set(rec.keys())}"
        )
        assert rec["region"] in VALID_REGIONS, (
            f"record {i} has invalid region {rec['region']!r}"
        )
        assert rec["name"] in VALID_NAMES, (
            f"record {i} has invalid name {rec['name']!r}"
        )
        start = date.fromisoformat(rec["start"])
        end = date.fromisoformat(rec["end"])
        assert end > start, f"record {i}: end {end} not after start {start}"


# ---------------------------------------------------------------------------
# Coverage tests
# ---------------------------------------------------------------------------

def test_always_required_coverage(records):
    """Each year 2015-2025 must have at least one record of every legally-published type.

    zomervakantie, kerstvakantie, meivakantie are regulated (Ministerie van OCW)
    and verifiable for all years in this dataset.
    """
    by_year = _build_year_index(records)

    missing: dict[int, set[str]] = {}
    for year in ALWAYS_YEARS:
        seen = by_year.get(year, set())
        gaps = ALWAYS_REQUIRED - seen
        if gaps:
            missing[year] = gaps
    assert not missing, f"missing required break types per year: {missing}"


def test_herfstvakantie_coverage(records):
    """Years 2022-2024 must each have at least one herfstvakantie record.

    Advisory dates; sourced from official DUO/OCW publications from 2022 onward.
    The 2025 herfstvakantie (Oct/Nov 2025) is beyond the current data horizon.
    """
    by_year = _build_year_index(records)

    missing: dict[int, set[str]] = {}
    for year in HERFST_REQUIRED_YEARS:
        if "herfstvakantie" not in by_year.get(year, set()):
            missing[year] = {"herfstvakantie"}
    assert not missing, f"missing herfstvakantie in years: {missing}"


def test_voorjaarsvakantie_coverage(records):
    """Years 2023-2025 must each have at least one voorjaarsvakantie record.

    Advisory dates; the Feb 2022 voorjaarsvakantie was not available in
    machine-readable form and is therefore absent from the dataset.
    Coverage starts from 2023.
    """
    by_year = _build_year_index(records)

    missing: dict[int, set[str]] = {}
    for year in VOORJAAR_REQUIRED_YEARS:
        if "voorjaarsvakantie" not in by_year.get(year, set()):
            missing[year] = {"voorjaarsvakantie"}
    assert not missing, f"missing voorjaarsvakantie in years: {missing}"

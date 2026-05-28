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

The currently-bundled data was sourced primarily from official Dutch
regulations on wetten.overheid.nl (BWBR0032704, BWBR0037100, BWBR0040691,
BWBR0045146) and Staatscourant publications. Some advisory-only break types
(herfstvakantie, voorjaarsvakantie) are absent for 2015-2021 because they
were not published in machine-readable form for those years.

## Updating

When a new school year is published (typically ~1 year in advance):
1. Add records for all five break types and all three regions.
2. Run `pytest tests/test_school_holidays_data.py` and update the year
   ranges in `test_herfstvakantie_coverage` / `test_voorjaarsvakantie_coverage`
   if the new data extends the existing range.
3. Commit both changes together.

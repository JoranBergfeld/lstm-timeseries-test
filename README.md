# LSTM-NL

LSTM forecaster for Dutch national electricity demand, implementing the LSTM cell from scratch.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env  # then fill in ENTSOE_API_TOKEN
```

## Quickstart

```bash
python scripts/fetch_data.py          # initial backfill (~30s)
python scripts/train.py --config configs/baseline.yaml
streamlit run dashboard/app.py
```

See `docs/superpowers/specs/2026-05-27-lstm-nl-electricity-design.md` for the design.

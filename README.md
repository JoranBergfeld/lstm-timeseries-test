# LSTM-NL

A hand-built LSTM forecaster for **Dutch national electricity demand**, predicting the next 24 hours of grid load from the past week of history.

Built as a learning project to understand LSTMs from the inside out: the LSTM cell math is implemented from scratch (no `nn.LSTM` / `nn.LSTMCell`), with parity tests verifying the implementation matches PyTorch's reference to floating-point precision.

## Final result

**5-seed ensemble: 3.97% test MAPE, 399 MW MAE** on day-ahead NL load forecasting.

| Horizon | Ensemble MAE |
|---|---|
| Hour 1 | 221 MW (≈ 2% relative) |
| Hour 12 | 422 MW |
| Hour 24 | 445 MW |

For context: naive "same hour last week" baselines hit ~5-7% MAPE; ENTSO-E's official day-ahead forecast (with insider data: outage schedules, etc.) hits 2-3%; published academic SOTA on public NL data is 2-4%. So a single hand-built LSTM ensemble at 3.97% is firmly in the academic-SOTA range using nothing but free public data sources.

---

## Setup

Python 3.12+ required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optionally configure ENTSO-E (only needed if you want their data as a secondary source — Energy-Charts works without auth):

```bash
cp .env.example .env
# Edit .env to fill in ENTSOE_API_TOKEN
# Get a token by emailing transparency@entsoe.eu (1-3 day approval)
```

---

## Quickstart — reproduce the ~4% MAPE baseline in ~10 minutes

```bash
# 1. Fetch ~100K hourly load samples (2015-today) from Energy-Charts
python scripts/fetch_data.py --with-weather

# 2. Train the baseline LSTM (≈5 min on M1/M2 Apple Silicon)
python scripts/train.py --config configs/baseline.yaml

# 3. Launch the dashboard to see loss curves, predictions, etc.
streamlit run dashboard/app.py
```

The dashboard opens at <http://localhost:8501> and has four pages:

- **Runs** — table of all trained models, sorted by val/test metrics
- **Run detail** — train/val loss curves, per-horizon MAE, sample predictions
- **Compare** — overlay up to 5 runs to compare side-by-side
- **Forecast** — pick a trained model, fetch latest data, predict tomorrow's 24h load

---

## Reproduce the best result (~3.97% MAPE) — ~5 hours on Apple Silicon

```bash
# 1. Fetch all data (load + weather)
python scripts/fetch_data.py --with-weather

# 2. Train the winning config 5 times with different seeds (~1 hour each)
for seed in 42 0 1 2 3; do
  python scripts/train.py --config configs/wider_weather_deviation_aug.yaml \
    mixup_alpha=0.2 seed=$seed run_name=ensemble_mixup02_seed$seed
done

# 3. Average their predictions (writes runs/ensemble_final.json)
python scripts/ensemble.py \
  --runs runs/*__ensemble_mixup02_seed* \
  --out runs/ensemble_final.json
```

---

## Data sources (no paid APIs)

All data is fetched from free public sources at run time:

| Source | What | Auth |
|---|---|---|
| **Energy-Charts** (Fraunhofer ISE) | NL hourly load history, 2015-today | None |
| **Open-Meteo Archive** | NL hourly weather (temp, radiation, cloud, wind, precipitation) | None |
| **ENTSO-E Transparency Platform** | NL hourly load (secondary; cross-checks Energy-Charts) | Free token via email |

The `combined` fetcher pulls both sources where available, prefers Energy-Charts on overlap, and logs any disagreements between the two.

---

## Configurations

All configs live in `configs/`. Each is a single YAML loadable by the training script.

**Reference / starting points:**
- `baseline.yaml` — hidden_dim=128, n_layers=2, basic feature set. Reference point (~4.66% MAPE).
- `wider_hidden.yaml` — hidden_dim=256, n_layers=2. Architecture-only best (~4.30%).
- `more_layers.yaml` — hidden_dim=128, n_layers=3, dropout=0.2.

**Feature-richness experiments:**
- `baseline_with_weather.yaml` — adds 5 weather features (~4.53% MAPE).
- `narrower_with_weather.yaml` — hidden_dim=64 with weather; tests "go smaller" hypothesis (~4.59%).
- `wider_with_weather.yaml` — wider + weather, no regularization (extreme overfitting).
- `lower_lr_cosine.yaml` — slower learning rate + cosine schedule (~4.42%).
- `calendar_only.yaml` — diagnostic ablation: drops the load history, calendar features only (~10% MAPE, confirms lags carry weight).

**Augmentation experiments:**
- `wider_weather_aug.yaml` — aggressive MixUp + stride + jitter (over-regularizes, ~5.65%).
- `wider_weather_deviation.yaml` — predicts deviations from a same-hour-of-week trailing baseline (~4.48% but best hour-1 forecasts).

**Best individual config (use this as starting point for new experiments):**
- `wider_weather_deviation_aug.yaml` — deviation + mild MixUp + weather + wider model. Single model: ~4.15%. **5-seed ensemble: 3.97%**.

**Hyperparameter sweep:**
- `sweep_lr.yaml` — defines a 3×3 grid over `(learning_rate, weight_decay)`. Run with `python scripts/sweep.py --config configs/sweep_lr.yaml`.

---

## What's in here

### Hand-built LSTM (the educational part)

- `src/lstm_nl/model/cell.py` — the `LSTMCell` class, written from scratch. Implements the four gates (input, forget, candidate, output) with explicit math; no `nn.LSTM` or `nn.LSTMCell`. The forward pass loops over input timesteps in Python (slow but transparent).
- `src/lstm_nl/model/forecaster.py` — stacks N `LSTMCell`s, projects the top-layer final hidden state to a 24-dim forecast via `nn.Linear`.
- `tests/test_cell.py` — **parity tests** asserting our cell's forward pass matches `torch.nn.LSTMCell` to floating-point precision (after copying weights across). This is the central correctness check.

### Data pipeline

- `src/lstm_nl/data/energycharts.py` — Energy-Charts API client with incremental Parquet caching.
- `src/lstm_nl/data/entsoe.py` — ENTSO-E client wrapper, same caching pattern.
- `src/lstm_nl/data/openmeteo.py` — Open-Meteo weather client.
- `src/lstm_nl/data/combined.py` — orchestrates multi-source fetch + deduplication into one canonical Parquet.
- `src/lstm_nl/data/preprocess.py` — normalize (UTC, hourly, sorted, deduped) and combine load sources with overlap/disagreement reporting.
- `src/lstm_nl/data/features.py` — calendar features (cyclic hour/dow/month, NL holidays), daylight hours, optional weather merge, optional seasonal-baseline merge for deviation mode. Per-feature z-score standardization via the `Scaler` class.
- `src/lstm_nl/data/seasonal_baseline.py` — same-hour-of-week trailing-N-week mean baseline for deviation-mode forecasting.
- `src/lstm_nl/data/dataset.py` — sliding-window PyTorch `Dataset` with NaN-skip, optional stride, optional augmentation (multiplicative jitter, additive noise).

### Training & evaluation

- `src/lstm_nl/training/loop.py` — `train_one_run(config) -> RunArtifacts`. End-to-end: data split, scaler fit on train only, optional weather merge, optional baseline computation, model build, training loop with gradient clipping + early stopping + checkpoint saving, MixUp at the batch level, final test-set evaluation with deviation-mode inverse scaling.
- `src/lstm_nl/training/{losses,optim,early_stopping,run_artifacts}.py` — supporting modules.
- `src/lstm_nl/eval/metrics.py` — MAE/RMSE/MAPE/per-horizon, with optional per-timestamp `baseline_mw` for deviation-mode inverse scaling.
- `src/lstm_nl/eval/forecast.py` — `load_run`, `evaluate_run_on_test_set` (for ensembling), and `forecast_next_window` (for the live "predict tomorrow" use case).
- `src/lstm_nl/analysis/runs.py` — discovery and loading of saved runs for the dashboard / notebooks.

### CLIs

- `scripts/fetch_data.py` — `--source {combined,energycharts,entsoe} --with-weather`
- `scripts/train.py` — `--config <yaml> [key=value ...]` for inline overrides
- `scripts/sweep.py` — multi-run grid search from a sweep YAML
- `scripts/ensemble.py` — average predictions across N trained runs
- `scripts/forecast.py` — produce tomorrow's 24h forecast from one trained run

### Dashboard

- `dashboard/app.py` — Streamlit, four pages (Runs / Run detail / Compare / Forecast)

### Tests

134 pytest tests covering: LSTM cell parity, dataset window construction, NaN-skip logic, augmentation pathways, feature engineering, scaler behavior, deviation-mode metrics, run-artifact persistence, sweep expansion, all source clients (with mocked HTTP).

```bash
pytest
```

---

## What we learned

The journey from a 4.66% baseline to a 3.97% ensemble revealed several interesting properties of this task and architecture:

1. **Calendar features do ~half the work alone.** The "calendar_only" ablation (no load history) hits 10% MAPE — a strong floor. The remaining gap to 4% MAPE comes mostly from the lag history; weather and other features add modest 0.1-0.2pp each.

2. **Wider beats deeper.** `hidden_dim=256, n_layers=2` outperformed `hidden_dim=128, n_layers=3` and `hidden_dim=64, n_layers=2`.

3. **Augmentation is the real anti-overfitting tool.** Without it, models converge by epoch 2-4 then memorize. With MixUp + light jitter, the model trains a full 50 epochs with monotonically improving val loss.

4. **Deviation prediction (target = load − seasonal baseline) genuinely improves hour-1 forecasts** but is roughly neutral at longer horizons. The strong same-hour-of-week prior anchors near-term predictions tightly.

5. **Feature scaling matters more than you'd think.** An early "wider + weather" run failed catastrophically (val loss 3× normal) because raw shortwave radiation (0–1000 W/m²) dwarfed the standardized load (~±3 in z-score units). Per-feature standardization fixed this completely.

6. **Seed variance is non-trivial.** At mixup_alpha=0.2, 5 different seeds spread over ±0.16pp in test MAPE. The ensemble doesn't reduce per-model overfitting (still 15-20× train/val gap), but does smooth over the disagreements between differently-overfit predictions.

7. **There's a soft ceiling around 4.0% MAPE for this architecture/data combination.** Further LSTM tuning yields diminishing returns. Real future wins would come from architectural changes (Transformer, N-BEATS) or better data (multi-station weather, weather *forecasts*, generation mix).

---

## Project layout

```
.
├── README.md                  # this file
├── pyproject.toml             # deps, pinned for reproducibility
├── .env.example               # ENTSOE_API_TOKEN if you want ENTSO-E too
│
├── configs/                   # one YAML per training experiment
├── data/raw/                  # cached Parquets (gitignored)
├── runs/                      # one directory per trained model (gitignored)
│
├── scripts/                   # CLIs: fetch_data, train, sweep, forecast, ensemble
├── src/lstm_nl/               # the package
│   ├── data/                  # source clients + preprocess + features + dataset
│   ├── model/                 # hand-built LSTMCell + LSTMForecaster
│   ├── training/              # loop + losses + optim + early_stopping + run_artifacts
│   ├── eval/                  # metrics + forecast + ensemble eval
│   ├── analysis/              # run discovery / loading
│   └── config.py              # pydantic Config schema with YAML loading + CLI overrides
│
├── dashboard/app.py           # Streamlit dashboard
├── notebooks/                 # ad-hoc analysis notebooks
└── tests/                     # 134 pytest tests
```

---

## Acknowledgements

Built as part of a deliberate "from-scratch" learning project. The design and implementation plan live in `docs/superpowers/`. The original spec was written before any code was committed; what's here is faithful to that spec with two notable additions discovered during iteration:

- **Multi-source data layer** (Energy-Charts + ENTSO-E + Open-Meteo) — added because the ENTSO-E API requires email approval, which would have blocked the project for days.
- **Deviation prediction + augmentation stack** — added after extensive iteration revealed all single-config tuning was hitting the same 4.30% ceiling.

The model class (vanilla LSTM) is deliberately one generation behind state-of-the-art (Transformer-based and N-BEATS-style models would likely achieve ~3% MAPE on this same data). The educational goal was understanding LSTMs, not winning the forecasting leaderboard.

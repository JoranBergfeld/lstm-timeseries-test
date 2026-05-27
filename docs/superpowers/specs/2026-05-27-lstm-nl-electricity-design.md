# LSTM Forecaster for Dutch National Electricity Demand — Design

**Date:** 2026-05-27
**Status:** Approved (pending written-spec review)

## 1. Goal

Build an LSTM-based forecaster for Dutch national electricity demand, implementing the LSTM cell math from scratch (PyTorch tensors + autograd, *no* `nn.LSTM` / `nn.LSTMCell`). The project doubles as:

1. A learning vehicle for how LSTMs actually work internally.
2. A real, usable forecaster that can later be embedded in the user's website.

The cell logic is deliberately isolated so it can be re-implemented in **pure NumPy** (forward + manual backpropagation through time) later, without disturbing the rest of the system.

**Forecast task.** Given the past 168 hours (1 week) of NL load + calendar features, output a 24-hour vector — tomorrow's hourly demand. Loss: MSE (configurable to MAE / Huber).

## 2. Dataset & Data Pipeline

### Source
ENTSO-E Transparency Platform — `Actual Total Load` for the NL bidding zone (BZN-NL), hourly resolution, fetched via the `entsoe-py` Python client. Requires a free API token (5-minute signup).

### Coverage & storage
- 2015-01-01 → present, ≈ 100K hourly samples (~11 years).
- Cached locally at `data/raw/entsoe_nl_load.parquet`.
- Fetched once via initial backfill, then incrementally appended on subsequent runs.

### Cleaning
- Work in UTC throughout.
- Forward-fill short gaps (< 3 hours).
- Drop training/eval windows that span longer gaps.
- DST transitions handled by the UTC-native pipeline; local-time features tagged separately.

### Per-timestep input features (8 total)
- `load_scaled` — standardized total load (MW)
- `hour_sin`, `hour_cos` — hour of day, cyclic encoding
- `dow_sin`, `dow_cos` — day of week, cyclic encoding
- `month_sin`, `month_cos` — month, cyclic encoding
- `is_holiday` — Dutch national holiday flag (via `holidays` package)

Calendar features are deterministic from the timestamp — no extra data sources.

### Scaling
Only `load_scaled` is standardized (mean/std fit on the training set only). Cyclic encodings (`*_sin`, `*_cos`) are already in `[-1, 1]` and pass through unchanged; `is_holiday` stays a `{0, 1}` flag. Scaling stats saved per run (`scaler.json`) so inference re-applies them exactly.

### Split (chronological — no shuffling across time)
| Split | Range                           | Approx samples |
|-------|---------------------------------|----------------|
| Train | 2015-01-01 → 2022-12-31         | ~70,000        |
| Val   | 2023-01-01 → 2023-12-31         | ~8,700         |
| Test  | 2024-01-01 → present            | ~12,000+       |

This protects against temporal leakage and gives val/test full post-COVID coverage.

### Window construction
Sliding windows of 168 input hours → 24 target hours, stride 1, generated on-the-fly by a `Dataset` class — no pre-materialization, so changing window sizes doesn't require re-prep.

## 3. LSTM Architecture

### The cell — what we're actually building

Given input `x_t` and previous states `h_{t-1}`, `c_{t-1}`, the LSTM cell computes four gates from one combined linear projection:

```
[i, f, g, o] = W_x · x_t + W_h · h_{t-1} + b
```

split into:
- `i_t = σ(i)`  — **input gate** (how much new info to write)
- `f_t = σ(f)`  — **forget gate** (how much old cell state to keep)
- `g_t = tanh(g)` — **candidate cell content** (the new info itself)
- `o_t = σ(o)`  — **output gate** (how much of cell state to expose as hidden)

Then:
```
c_t = f_t * c_{t-1} + i_t * g_t      # update cell state
h_t = o_t * tanh(c_t)                # produce hidden state
```

### Code shape

```python
class LSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        self.W_x = nn.Linear(input_dim,  4 * hidden_dim, bias=True)
        self.W_h = nn.Linear(hidden_dim, 4 * hidden_dim, bias=False)

    def forward(self, x_t, h_prev, c_prev):
        gates = self.W_x(x_t) + self.W_h(h_prev)
        i, f, g, o = gates.chunk(4, dim=-1)
        i, f, o = sigmoid(i), sigmoid(f), sigmoid(o)
        g = tanh(g)
        c_t = f * c_prev + i * g
        h_t = o * tanh(c_t)
        return h_t, c_t
```

`nn.Linear`, `sigmoid`, `tanh` are used — but the LSTM gating logic is written by hand, which is the educational point. `nn.Linear` is just `Wx+b`, not LSTM-specific.

### Full model

```python
class LSTMForecaster(nn.Module):
    def __init__(self, input_dim=8, hidden_dim=128, n_layers=2,
                 forecast_horizon=24, dropout=0.0):
        self.cells = nn.ModuleList([
            LSTMCell(input_dim if i == 0 else hidden_dim, hidden_dim)
            for i in range(n_layers)
        ])
        self.dropout = nn.Dropout(dropout)  # applied between layers
        self.output_head = nn.Linear(hidden_dim, forecast_horizon)
```

### Forward pass

Loop over the 168 input timesteps in Python, updating each layer's `(h, c)` per step. After the loop, top-layer final `h` → `output_head` → 24-dim forecast vector.

The Python loop is the price of hand-building it; `nn.LSTM` fuses this into a kernel. Avoiding that fusion is the point.

### Defaults (configurable)
- `input_seq_len = 168`
- `forecast_horizon = 24`
- `hidden_dim = 128`
- `n_layers = 2`
- `dropout = 0.0`

### State handling
Stateless across batches by default (each sliding window starts with `h=c=0`). Standard for sliding-window forecasting. Stateful mode is not implemented in v1.

### Output mode
Direct multi-step: model outputs all 24 hours at once. Teacher forcing / autoregressive rollout is not used and not planned for v1.

### Speed expectation
~92K training windows / batch 128 ≈ 720 batches/epoch. On M5 Pro CPU, expect a few minutes per epoch. MPS (Metal) acceleration attempted as an optimization once CPU baseline works; Python-loop LSTMs on MPS sometimes underperform — to be measured, not assumed.

### NumPy migration seam
`LSTMForecaster` accepts any object satisfying the cell protocol:

```python
class CellProtocol:
    def forward(self, x_t, h_prev, c_prev) -> tuple[Tensor, Tensor]: ...
```

A future `NumpyLSTMCell` (with hand-written `forward` + `backward` and explicit BPTT) drops in without touching the data pipeline, training loop, or evaluation.

## 4. Training Loop

```python
for epoch in range(n_epochs):
    for x_batch, y_batch in train_loader:        # x: (B,168,8)  y: (B,24)
        y_pred = model(x_batch)
        loss = loss_fn(y_pred, y_batch)
        optimizer.zero_grad()
        loss.backward()
        clip_grad_norm_(model.parameters(), gradient_clip_norm)
        optimizer.step()
    val_loss = evaluate(model, val_loader)
    scheduler.step(val_loss)
    log_epoch(epoch, train_loss, val_loss, lr)
    save_checkpoint_if_best(val_loss)
    if early_stopping.should_stop(val_loss):
        break
```

### Loss & metrics
- Training loss: configured loss function (MSE default).
- Reported metrics (all in original MW units, not standardized): MAE, MAPE, RMSE, **per-horizon MAE** (so we can see if hour-1 forecasts are sharp and hour-24 fuzzy — that's the normal degradation curve to inspect).

### Configurable hyperparameters

| Category | Knobs |
|---|---|
| Architecture | `hidden_dim`, `n_layers`, `dropout`, `input_seq_len` |
| Training | `optimizer` (Adam/AdamW/SGD/RMSprop), `learning_rate`, `lr_scheduler` (cosine/step/plateau/onecycle), `batch_size`, `n_epochs`, `weight_decay`, `gradient_clip_norm`, `early_stopping_patience`, `loss_function` (MSE/MAE/Huber) |
| Reproducibility | `seed` |
| Bookkeeping | `run_name`, `tags` |

### Gradient clipping
On by default at norm 1.0. Exploding gradients are a classic LSTM failure mode; clip-by-norm prevents it.

### Baseline configuration (`configs/baseline.yaml`)
Starting values, chosen as a reasonable v1 baseline — to be tuned in M5.

| Knob | Default |
|---|---|
| `hidden_dim` | 128 |
| `n_layers` | 2 |
| `dropout` | 0.0 |
| `input_seq_len` | 168 |
| `forecast_horizon` | 24 |
| `optimizer` | `adamw` |
| `learning_rate` | 1e-3 |
| `weight_decay` | 1e-5 |
| `lr_scheduler` | `plateau` (factor 0.5, patience 3) |
| `batch_size` | 128 |
| `n_epochs` | 50 (hard cap; early stopping ends sooner) |
| `early_stopping_patience` | 7 |
| `gradient_clip_norm` | 1.0 |
| `loss_function` | `mse` |
| `seed` | 42 |

## 5. Experiment Configuration & Runs

### Config approach
One YAML per experiment in `configs/`. Diffable, version-controllable, easy to see what changed between runs. Validated via pydantic.

### CLIs
- `python scripts/train.py --config configs/baseline.yaml` — single run.
- `python scripts/train.py --config configs/baseline.yaml hidden_dim=256 dropout=0.2` — single run with CLI overrides for quick exploration.
- `python scripts/sweep.py --config configs/sweep_lr.yaml` — multi-run grid/random search; each combination gets its own run directory.

### Run artifact layout
Every run writes to `runs/<timestamp>__<run_name>/`:

```
runs/2026-05-27_14-30-12__baseline/
├── config.yaml              # fully resolved config (incl. defaults & overrides)
├── metrics.jsonl            # one line per epoch: {epoch, train_loss, val_loss, lr, ...}
├── final_metrics.json       # test-set MAE/MAPE/RMSE + per-horizon breakdown
├── checkpoint_best.pt       # best val-loss weights
├── scaler.json              # mean/std per feature (from train)
├── sample_forecasts.parquet # val-set: timestamp + predicted_24h + actual_24h
└── train.log                # plain-text log
```

This structure is the contract between training and the dashboard — strict, file-based, no DB. Adding a new run is just creating a new directory.

## 6. Visualization

### Streamlit dashboard
Local: `streamlit run dashboard/app.py`. Pages:

1. **Runs** — table of all runs, sortable by val MAE / test MAE / date / `run_name`. Click → detail.
2. **Run detail** — config display, train/val loss curves, per-horizon MAE chart, sample forecast plots (random val windows: predicted vs actual overlay).
3. **Compare** — pick 2–5 runs, overlay their loss curves and per-horizon MAE bars side by side. Diff their configs (highlight which hyperparams differ).
4. **Forecast** — pick a trained run, fetch latest data from ENTSO-E, show tomorrow's 24h forecast plot. This is the "use the thing you built" view.

The dashboard reads from `runs/` directly — no database, no API layer.

### Notebook companion
`notebooks/explore_runs.ipynb` for ad-hoc analyses. Shares loading helpers (`lstm_nl/analysis/runs.py`) with the dashboard.

### Optional: TensorBoard
Scalars can be written alongside `metrics.jsonl` for live loss-curve viewing during long runs. Cheap to add, easy to skip.

## 7. Project Structure

```
lstm-architecture-test/
├── README.md
├── pyproject.toml
├── .env.example                    # ENTSOE_API_TOKEN=
├── configs/
│   ├── baseline.yaml
│   ├── wider_hidden.yaml
│   ├── more_layers.yaml
│   └── sweep_lr.yaml
├── data/
│   └── raw/entsoe_nl_load.parquet  # gitignored
├── runs/                            # gitignored; one dir per run
├── scripts/
│   ├── fetch_data.py
│   ├── train.py
│   ├── sweep.py
│   └── forecast.py
├── src/lstm_nl/
│   ├── __init__.py
│   ├── data/
│   │   ├── entsoe.py               # API client wrapper, caching
│   │   ├── features.py             # calendar features, holidays, scaling
│   │   └── dataset.py              # PyTorch Dataset, sliding windows
│   ├── model/
│   │   ├── cell.py                 # LSTMCell — THE hand-built piece
│   │   ├── forecaster.py           # LSTMForecaster
│   │   └── numpy_cell.py           # (M6) pure-NumPy LSTMCell + manual BPTT
│   ├── training/
│   │   ├── loop.py                 # train_one_run(config) → run_dir
│   │   ├── optim.py                # build_optimizer/scheduler from config
│   │   ├── losses.py               # MSE/MAE/Huber
│   │   └── early_stopping.py
│   ├── eval/
│   │   ├── metrics.py              # MAE/MAPE/RMSE, per-horizon
│   │   └── forecast.py             # load run, fetch latest, produce 24h forecast
│   ├── analysis/
│   │   └── runs.py                 # load_run(), list_runs(), compare_runs()
│   └── config.py                   # YAML load + override + pydantic validation
├── dashboard/
│   └── app.py
├── notebooks/
│   └── explore_runs.ipynb
└── tests/
    ├── test_cell.py                # gradients match PyTorch nn.LSTMCell
    ├── test_dataset.py             # window shapes, no temporal leakage
    ├── test_features.py            # calendar features correct, scaling invertible
    └── test_metrics.py
```

## 8. Testing Strategy

**Key principle:** `test_cell.py` runs our `LSTMCell` and PyTorch's `nn.LSTMCell` on identical inputs with weights copied across, and asserts outputs match to floating-point precision. If our forward agrees with PyTorch's reference, the math is right. The same approach validates the NumPy version later (forward parity vs PyTorch, plus numerical gradient checks for backward).

Other tests cover: window-shape correctness and absence of temporal leakage in `Dataset`, calendar feature correctness, scaling invertibility, and metric computation.

## 9. Roadmap

Each milestone is independently useful — natural review checkpoints.

1. **M1 — Data pipeline lands.** `fetch_data.py` works; `entsoe_nl_load.parquet` produced; window tests pass. No model yet.
2. **M2 — Hand-built cell + tiny end-to-end run.** `LSTMCell` passes parity test vs `nn.LSTMCell`. `train.py --config configs/baseline.yaml` runs to completion on a small subset; `runs/` dir produced with curves; forecast-vs-actual plot exists. *The "it works" moment.*
3. **M3 — Full training infra.** Real configs, sweep script, early stopping, gradient clipping, checkpoint resume; multiple runs in `runs/`.
4. **M4 — Streamlit dashboard.** Runs / Run detail / Compare / Forecast pages.
5. **M5 — Hyperparameter exploration phase.** Sweep, identify winners, document findings in a notebook.
6. **M6 (optional) — Pure NumPy cell.** Implement `numpy_cell.py` with hand-written forward + BPTT; parity-test vs PyTorch; swap into the same forecaster; retrain (smaller config since pure NumPy is slow).
7. **M7 (optional) — Website integration.** `forecast.py` on a cron writes `forecast.json`; site reads it.

## 10. Dependencies

Pinned in `pyproject.toml`:
`torch`, `numpy`, `pandas`, `pyarrow`, `entsoe-py`, `holidays`, `pydantic`, `pyyaml`, `streamlit`, `matplotlib`, `pytest`.

Python 3.12+.

## 11. Out of Scope (v1)

Explicit non-goals, to keep focus:
- Other model families (GRU, Transformers, N-BEATS, TFT).
- Probabilistic / quantile forecasting (point forecasts only).
- Real-time / streaming inference.
- Hosted production serving (forecasts written to JSON file; site reads it).
- Multi-country or 15-minute-resolution data (possible future expansion).
- Bidirectional LSTM (inappropriate for causal forecasting).
- Stateful-across-batches training, teacher forcing, autoregressive rollout.

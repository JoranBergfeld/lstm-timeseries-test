"""train_one_run: complete training pipeline for one Config → RunArtifacts."""
from __future__ import annotations

import logging
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import OneCycleLR, ReduceLROnPlateau
from torch.utils.data import DataLoader

from lstm_nl.config import Config
from lstm_nl.data.dataset import LoadWindowDataset, chronological_split, _fill_short_gaps
from lstm_nl.data.features import Scaler, build_features, fit_scaler_for_training
from lstm_nl.data.seasonal_baseline import compute_hourofweek_baseline
from lstm_nl.eval.metrics import compute_metrics, inverse_scale_load
from lstm_nl.model.forecaster import LSTMForecaster
from lstm_nl.training.early_stopping import EarlyStopping
from lstm_nl.training.losses import build_loss
from lstm_nl.training.optim import build_optimizer, build_scheduler
from lstm_nl.training.run_artifacts import RunArtifacts


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _autodetect_device() -> str:
    """Pick the fastest available backend: CUDA > MPS (Apple Silicon) > CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _evaluate(model: LSTMForecaster, loader: DataLoader, loss_fn, device: torch.device) -> tuple[float, list, list]:
    """Return (mean_loss, preds, targets). preds/targets are lists of np arrays."""
    model.eval()
    losses, preds, targets = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            losses.append(float(loss_fn(out, y).item()) * x.size(0))
            preds.append(out.cpu())
            targets.append(y.cpu())
    n = sum(t.size(0) for t in targets) if targets else 1
    mean_loss = sum(losses) / max(n, 1)
    pred_all = torch.cat(preds, dim=0) if preds else torch.empty(0)
    target_all = torch.cat(targets, dim=0) if targets else torch.empty(0)
    return mean_loss, pred_all, target_all


def train_one_run(
    cfg: Config,
    *,
    raw_load_path: str | Path,
    runs_root: str | Path = "runs",
    device: str | None = None,
) -> RunArtifacts:
    _set_seed(cfg.seed)
    log = logging.getLogger("train")
    if not log.handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    device_t = torch.device(device or _autodetect_device())
    log.info("Device: %s", device_t)

    # --- Data ---
    raw = pd.read_parquet(raw_load_path)
    if raw.index.tz is None:
        raw.index = raw.index.tz_localize("UTC")
    raw = _fill_short_gaps(raw, max_gap=3)

    train_start_ts = pd.Timestamp(cfg.train_start, tz="UTC")
    raw = raw[raw.index >= train_start_ts]

    # Compute seasonal baseline on the FULL raw series before splitting, so that
    # val/test baselines can use the trailing weeks of training data as history
    # (exactly mirroring real inference behavior). Add as a column so it travels
    # with the split.
    if cfg.predict_deviations and cfg.baseline_n_weeks < 1:
        raise ValueError("predict_deviations=True requires baseline_n_weeks >= 1")
    use_baseline = cfg.baseline_n_weeks > 0
    if use_baseline:
        raw = raw.copy()
        raw["baseline"] = compute_hourofweek_baseline(
            raw["load"], n_weeks=cfg.baseline_n_weeks
        )
        log.info(
            "Baseline: %d/%d rows have valid baseline (n_weeks=%d)",
            int(raw["baseline"].notna().sum()), len(raw), cfg.baseline_n_weeks,
        )

    # Split RAW first so the scaler only sees training data
    train_raw, val_raw, test_raw = chronological_split(
        raw, train_end=cfg.train_end, val_end=cfg.val_end
    )
    if len(train_raw) < cfg.input_seq_len + cfg.forecast_horizon:
        raise ValueError("training split too small for the configured window")

    weather_df = None
    if cfg.weather_data_path:
        weather_df = pd.read_parquet(cfg.weather_data_path)
        if weather_df.index.tz is None:
            weather_df.index = weather_df.index.tz_localize("UTC")
        log.info("Weather: %d rows from %s", len(weather_df), cfg.weather_data_path)

    # Fit scaler stats for every standardizable feature on the training split only.
    scaler = fit_scaler_for_training(
        train_raw, weather=weather_df, extended_calendar=cfg.extended_calendar
    )
    log.info("Scaler fit on columns: %s", list(scaler.stats.keys()))

    bf_kwargs = dict(scaler=scaler, weather=weather_df, extended_calendar=cfg.extended_calendar)
    if use_baseline:
        bf_kwargs["predict_deviations"] = cfg.predict_deviations

    train_feats = build_features(train_raw, baseline=train_raw.get("baseline"), **bf_kwargs)
    val_feats = build_features(val_raw, baseline=val_raw.get("baseline"), **bf_kwargs)
    test_feats = build_features(test_raw, baseline=test_raw.get("baseline"), **bf_kwargs)

    base_ds_kwargs = dict(
        input_seq_len=cfg.input_seq_len,
        forecast_horizon=cfg.forecast_horizon,
        input_columns=cfg.input_features,
    )
    # Train dataset gets augmentation + stride; val/test always run un-augmented at stride=1.
    train_ds = LoadWindowDataset(
        train_feats,
        **base_ds_kwargs,
        stride=cfg.window_stride,
        augment=(cfg.multiplicative_jitter > 0 or cfg.load_noise_std > 0),
        multiplicative_jitter=cfg.multiplicative_jitter,
        load_noise_std=cfg.load_noise_std,
    )
    val_ds = LoadWindowDataset(val_feats, **base_ds_kwargs)
    test_ds = LoadWindowDataset(test_feats, **base_ds_kwargs)
    log.info(
        "Windows  train=%d  val=%d  test=%d  input_dim=%d (features=%s)",
        len(train_ds), len(val_ds), len(test_ds), train_ds.input_dim,
        train_ds.input_columns,
    )

    # DataLoader parallelism: workers prepare batches in background while the
    # main process runs the model. persistent_workers keeps them alive between
    # epochs (avoids respawn cost). pin_memory speeds host→GPU transfer on CUDA
    # and is a harmless no-op on MPS/CPU.
    loader_kwargs = dict(
        num_workers=cfg.dataloader_num_workers,
        persistent_workers=cfg.dataloader_num_workers > 0,
        pin_memory=device_t.type == "cuda",
    )
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, **loader_kwargs)

    # --- Model ---
    model = LSTMForecaster(
        input_dim=train_ds.input_dim,
        hidden_dim=cfg.hidden_dim,
        n_layers=cfg.n_layers,
        forecast_horizon=cfg.forecast_horizon,
        dropout=cfg.dropout,
    ).to(device_t)
    loss_fn = build_loss(cfg.loss_function)
    optimizer = build_optimizer(model.parameters(), cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=max(1, len(train_loader)))
    early = EarlyStopping(patience=cfg.early_stopping_patience)

    # --- Artifacts ---
    art = RunArtifacts.create(runs_root, cfg)
    art.save_scaler(scaler)

    # --- Train ---
    for epoch in range(1, cfg.n_epochs + 1):
        model.train()
        running, count = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device_t), y.to(device_t)
            # MixUp: per-batch convex combination of paired samples (input + target).
            # λ ~ Beta(α, α): for α<1 this is U-shaped (favors near-0 or near-1),
            # which keeps most mixed samples close to a single source.
            if cfg.mixup_alpha > 0:
                lam = float(
                    torch.distributions.Beta(cfg.mixup_alpha, cfg.mixup_alpha).sample().item()
                )
                perm = torch.randperm(x.size(0), device=device_t)
                x = lam * x + (1.0 - lam) * x[perm]
                y = lam * y + (1.0 - lam) * y[perm]
            optimizer.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
            optimizer.step()
            if isinstance(scheduler, OneCycleLR):
                scheduler.step()  # OneCycleLR must step per-batch
            running += float(loss.item()) * x.size(0)
            count += x.size(0)
        train_loss = running / max(count, 1)

        val_loss, _, _ = _evaluate(model, val_loader, loss_fn, device_t)

        lr = optimizer.param_groups[0]["lr"]
        log.info("Epoch %d  train=%.5f  val=%.5f  lr=%.2e", epoch, train_loss, val_loss, lr)
        art.append_epoch_metrics({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": lr})

        # Capture "is this the best so far" BEFORE should_stop modifies state.
        was_best = (val_loss + early.min_delta) < early.best

        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(val_loss)
        elif scheduler is not None and not isinstance(scheduler, OneCycleLR):
            scheduler.step()

        if early.should_stop(val_loss):
            log.info("Early stopping at epoch %d (best val=%.5f)", epoch, early.best)
            if was_best:
                art.save_best_checkpoint(model)
            break

        if was_best:
            art.save_best_checkpoint(model)

    def _baseline_mw_for_windows(ds_feats: pd.DataFrame, valid_starts: np.ndarray) -> torch.Tensor | None:
        """Build a (n_windows, forecast_horizon) tensor of per-timestamp baseline_mw
        values for each window's target horizon. Returns None in standard mode."""
        if not cfg.predict_deviations or "baseline" not in raw.columns:
            return None
        baseline_series = raw["baseline"]  # full series, in raw MW
        H = cfg.forecast_horizon
        n = len(valid_starts)
        out = np.empty((n, H), dtype=np.float32)
        for i, start in enumerate(valid_starts):
            t0 = ds_feats.index[start + cfg.input_seq_len]
            window_ts = pd.date_range(t0, periods=H, freq="h", tz="UTC")
            out[i] = baseline_series.reindex(window_ts).to_numpy(dtype=np.float32)
        return torch.from_numpy(out)

    # --- Final evaluation on test set with the best checkpoint ---
    model.load_state_dict(torch.load(art.run_dir / "checkpoint_best.pt", weights_only=True))
    _, test_pred, test_target = _evaluate(model, test_loader, loss_fn, device_t)
    if test_pred.numel() > 0:
        test_baseline = _baseline_mw_for_windows(test_feats, test_ds._valid_starts)  # type: ignore[attr-defined]
        metrics = compute_metrics(
            test_pred, test_target,
            load_mean=scaler.load_mean, load_std=scaler.load_std,
            baseline_mw=test_baseline,
        )
        art.save_final_metrics(metrics)

    # --- Sample forecasts: val set, in MW ---
    _, val_pred, val_target = _evaluate(model, val_loader, loss_fn, device_t)
    if val_pred.numel() > 0:
        val_baseline = _baseline_mw_for_windows(val_feats, val_ds._valid_starts)  # type: ignore[attr-defined]
        val_pred_mw = inverse_scale_load(
            val_pred, load_mean=scaler.load_mean, load_std=scaler.load_std,
            baseline_mw=val_baseline,
        )
        val_target_mw = inverse_scale_load(
            val_target, load_mean=scaler.load_mean, load_std=scaler.load_std,
            baseline_mw=val_baseline,
        )
        # window_start timestamps: val_feats.index at the valid_starts of val_ds, offset by input_seq_len
        val_arr = val_feats.index
        starts = val_ds._valid_starts + cfg.input_seq_len  # type: ignore[attr-defined]
        ts = val_arr[starts]
        art.save_sample_forecasts(
            timestamps=ts,
            predicted=val_pred_mw.tolist(),
            actual=val_target_mw.tolist(),
        )

    return art

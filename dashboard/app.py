"""Streamlit dashboard for browsing training runs.

Pages:
    1. Runs       — table of all runs in runs/
    2. Run detail — one run's curves, metrics, sample forecasts
    3. Compare    — 2-5 runs side by side
    4. Forecast   — produce tomorrow's forecast from a chosen run

Usage:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

# Make src/ importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lstm_nl.analysis.runs import list_runs, load_run  # noqa: E402
from lstm_nl.data.combined import COMBINED_FILENAME, fetch_combined_load  # noqa: E402
from lstm_nl.data.openmeteo import fetch_nl_weather  # noqa: E402
from lstm_nl.data.preprocess import normalize_load_df  # noqa: E402

WEATHER_FILENAME = "openmeteo_nl_weather.parquet"
from lstm_nl.eval.forecast import forecast_next_window, load_run as load_trained_run  # noqa: E402

load_dotenv()

RUNS_ROOT = Path(os.environ.get("LSTM_NL_RUNS", "runs"))
CACHE_DIR = Path(os.environ.get("LSTM_NL_CACHE_DIR", "data/raw"))
DATA_PATH = CACHE_DIR / COMBINED_FILENAME

st.set_page_config(page_title="LSTM-NL Dashboard", layout="wide")
page = st.sidebar.radio("Page", ["Runs", "Run detail", "Compare", "Forecast"])


def _runs_table() -> pd.DataFrame:
    rows = list_runs(RUNS_ROOT)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(
        [
            {
                "run_name": r["run_name"],
                "timestamp": r["timestamp"],
                "epochs": r["n_epochs_trained"],
                "best_val_loss": r["best_val_loss"],
                "final_mae": r["final_mae"],
                "final_rmse": r["final_rmse"],
                "final_mape": r["final_mape"],
                "run_dir": r["run_dir"],
            }
            for r in rows
        ]
    )
    return df


# ────────────────────────────────────────────────────────────── Page: Runs
if page == "Runs":
    st.title("Runs")
    df = _runs_table()
    if df.empty:
        st.info(f"No runs found in {RUNS_ROOT}. Train one with `python scripts/train.py --config configs/baseline.yaml`.")
    else:
        st.dataframe(
            df.drop(columns=["run_dir"]),
            use_container_width=True,
            hide_index=True,
        )
        st.caption("Tip: select a run on the 'Run detail' page using its `run_dir`.")


# ─────────────────────────────────────────────────────────── Page: Run detail
elif page == "Run detail":
    st.title("Run detail")
    df = _runs_table()
    if df.empty:
        st.info("No runs yet.")
    else:
        chosen = st.selectbox("Run", df["run_dir"].tolist(), format_func=lambda p: Path(p).name)
        data = load_run(chosen)
        cfg = data["config"]
        st.subheader("Config")
        st.json(cfg.model_dump(), expanded=False)

        # Loss curves
        st.subheader("Loss curves")
        metrics_df = pd.DataFrame(data["metrics"])
        if not metrics_df.empty:
            fig = go.Figure()
            fig.add_scatter(x=metrics_df["epoch"], y=metrics_df["train_loss"], mode="lines", name="train")
            fig.add_scatter(x=metrics_df["epoch"], y=metrics_df["val_loss"], mode="lines", name="val")
            fig.update_layout(xaxis_title="epoch", yaxis_title="loss")
            st.plotly_chart(fig, use_container_width=True)

        # Per-horizon MAE bar
        st.subheader("Per-horizon MAE (MW)")
        final = data["final_metrics"]
        if final.get("per_horizon_mae"):
            ph = final["per_horizon_mae"]
            fig = go.Figure(go.Bar(x=list(range(1, len(ph) + 1)), y=ph))
            fig.update_layout(xaxis_title="hour ahead", yaxis_title="MAE (MW)")
            st.plotly_chart(fig, use_container_width=True)
            st.metric("Overall test MAE (MW)", f"{final.get('mae', 0):.1f}")
            st.metric("Overall test RMSE (MW)", f"{final.get('rmse', 0):.1f}")
            st.metric("Overall test MAPE", f"{final.get('mape', 0):.2%}")

        # Sample forecasts
        st.subheader("Sample forecasts (val set)")
        samples = data["sample_forecasts"]
        if samples is not None and len(samples) > 0:
            n_shown = st.slider("How many windows to plot", 1, min(8, len(samples)), 3)
            random_idx = np.random.default_rng(0).choice(len(samples), n_shown, replace=False)
            for ix in random_idx:
                row = samples.iloc[int(ix)]
                start = row["window_start"]
                horizon = len(row["predicted"])
                ts = pd.date_range(start, periods=horizon, freq="h", tz="UTC")
                fig = go.Figure()
                fig.add_scatter(x=ts, y=row["predicted"], mode="lines+markers", name="predicted")
                fig.add_scatter(x=ts, y=row["actual"], mode="lines+markers", name="actual")
                fig.update_layout(title=f"Window starting {start}", yaxis_title="load (MW)")
                st.plotly_chart(fig, use_container_width=True)


# ───────────────────────────────────────────────────────── Page: Compare
elif page == "Compare":
    st.title("Compare runs")
    df = _runs_table()
    if df.empty:
        st.info("No runs yet.")
    else:
        choices = st.multiselect(
            "Pick 2–5 runs",
            df["run_dir"].tolist(),
            format_func=lambda p: Path(p).name,
            max_selections=5,
        )
        if len(choices) >= 2:
            # Loss curves
            fig = go.Figure()
            for rd in choices:
                m = load_run(rd)["metrics"]
                mdf = pd.DataFrame(m)
                name = Path(rd).name
                fig.add_scatter(x=mdf["epoch"], y=mdf["val_loss"], mode="lines", name=f"{name} val")
            fig.update_layout(title="Val loss across runs", xaxis_title="epoch", yaxis_title="val loss")
            st.plotly_chart(fig, use_container_width=True)

            # Per-horizon MAE bars
            fig = go.Figure()
            for rd in choices:
                data = load_run(rd)
                ph = data["final_metrics"].get("per_horizon_mae")
                if ph:
                    fig.add_bar(x=list(range(1, len(ph) + 1)), y=ph, name=Path(rd).name)
            fig.update_layout(barmode="group", xaxis_title="hour ahead", yaxis_title="MAE (MW)")
            st.plotly_chart(fig, use_container_width=True)

            # Config diff
            st.subheader("Config differences")
            configs = {Path(rd).name: load_run(rd)["config"].model_dump() for rd in choices}
            all_keys = set().union(*configs.values())
            diff_rows = []
            for k in sorted(all_keys):
                values = {name: c.get(k) for name, c in configs.items()}
                unique = {repr(v) for v in values.values()}
                if len(unique) > 1:
                    row = {"key": k, **values}
                    diff_rows.append(row)
            if diff_rows:
                st.dataframe(pd.DataFrame(diff_rows), use_container_width=True, hide_index=True)
            else:
                st.caption("All selected runs share identical configs.")


# ───────────────────────────────────────────────────────── Page: Forecast
elif page == "Forecast":
    st.title("Forecast tomorrow")
    df = _runs_table()
    if df.empty:
        st.info("No runs yet.")
    else:
        chosen = st.selectbox("Run", df["run_dir"].tolist(), format_func=lambda p: Path(p).name)
        refresh = st.checkbox("Fetch latest data first", value=True)
        if st.button("Generate forecast", type="primary"):
            cfg, scaler, model = load_trained_run(chosen)

            if refresh:
                token = os.environ.get("ENTSOE_API_TOKEN")
                with st.spinner("Fetching latest data..."):
                    data, stats = fetch_combined_load(
                        entsoe_token=token,
                        cache_dir=CACHE_DIR,
                        start=pd.Timestamp("2015-01-01", tz="UTC"),
                        end=pd.Timestamp.utcnow().floor("h"),
                    )
                st.caption(
                    f"Sources: {dict(stats.rows_per_source)} | "
                    f"overlap: {stats.overlap} | disagreements: {stats.disagreements}"
                )
            else:
                if not DATA_PATH.exists():
                    st.error(f"No cached data at {DATA_PATH}. Tick 'Fetch latest' or run scripts/fetch_data.py.")
                    st.stop()
                data = normalize_load_df(pd.read_parquet(DATA_PATH))

            # Load (and optionally refresh) weather if the chosen run uses it.
            weather_df = None
            if cfg.weather_data_path:
                wp = Path(cfg.weather_data_path)
                if refresh:
                    with st.spinner("Fetching latest weather..."):
                        weather_df = fetch_nl_weather(
                            cache_path=wp,
                            start=pd.Timestamp("2015-01-01", tz="UTC"),
                            end=pd.Timestamp.utcnow().floor("h"),
                        )
                elif wp.exists():
                    weather_df = pd.read_parquet(wp)
                    if weather_df.index.tz is None:
                        weather_df.index = weather_df.index.tz_localize("UTC")
                else:
                    st.warning(
                        f"This run uses weather features but {wp} doesn't exist. "
                        f"Run `python scripts/fetch_data.py --with-weather` first."
                    )
                    st.stop()

            f = forecast_next_window(
                cfg=cfg, scaler=scaler, model=model,
                recent_load=data, weather=weather_df,
            )
            fig = go.Figure()
            ctx = data.iloc[-168:]
            fig.add_scatter(x=ctx.index, y=ctx["load"], mode="lines", name="recent (actual)")
            fig.add_scatter(x=f.target_hours, y=f.predicted_mw, mode="lines+markers", name="forecast")
            fig.update_layout(title="NL total load — context + 24h forecast", yaxis_title="MW")
            st.plotly_chart(fig, use_container_width=True)

            st.download_button(
                "Download forecast.json",
                data=json.dumps(
                    {
                        "generated_at": f.generated_at.isoformat(),
                        "target_hours": [t.isoformat() for t in f.target_hours],
                        "predicted_mw": f.predicted_mw.tolist(),
                    },
                    indent=2,
                ),
                file_name="forecast.json",
                mime="application/json",
            )

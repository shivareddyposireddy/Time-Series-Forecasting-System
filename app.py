from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

ARTIFACTS_DIR = Path("artifacts")

app = FastAPI(title="Forecasting API", version="1.0")


def _safe_state_dir(state: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in str(state))
    return ARTIFACTS_DIR / safe


def _load_meta(state: str) -> dict:
    d = _safe_state_dir(state)
    p = d / "meta.json"
    if not p.exists():
        raise FileNotFoundError(f"No artifacts for state={state}. Did you run training?")
    return json.loads(p.read_text(encoding="utf-8"))


def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["year"] = df["date"].dt.year
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
    return df


def _add_holiday_flag(df: pd.DataFrame, country: str = "US") -> pd.DataFrame:
    df = df.copy()
    try:
        import holidays as _holidays

        years = sorted(set(df["date"].dt.year.tolist()))
        hol = _holidays.country_holidays(country, years=years)
        df["is_holiday"] = df["date"].dt.date.astype("object").isin(set(hol)).astype(int)
    except Exception:
        df["is_holiday"] = 0
    return df


def _add_lag_features(df: pd.DataFrame, lags=(1, 7, 30), rolls=(7, 30)) -> pd.DataFrame:
    df = df.copy().sort_values(["state", "date"])
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby("state")["y"].shift(lag)
    for w in rolls:
        df[f"roll_mean_{w}"] = (
            df.groupby("state")["y"].shift(1).rolling(w).mean().reset_index(level=0, drop=True)
        )
        df[f"roll_std_{w}"] = (
            df.groupby("state")["y"].shift(1).rolling(w).std().reset_index(level=0, drop=True)
        )
    return df


XGB_FEATURES = [
    "dow",
    "month",
    "weekofyear",
    "year",
    "is_month_start",
    "is_month_end",
    "is_holiday",
    "lag_1",
    "lag_7",
    "lag_30",
    "roll_mean_7",
    "roll_std_7",
    "roll_mean_30",
    "roll_std_30",
]


def _forecast_xgb_iterative(history_weekly: pd.DataFrame, model, horizon: int, holiday_country: str = "US") -> np.ndarray:
    hist = history_weekly[["date", "state", "y"]].copy().sort_values("date")
    state = hist["state"].iloc[0]
    last_date = hist["date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=7), periods=horizon, freq="W-SUN")
    fut = pd.DataFrame({"date": future_dates, "state": state, "y": np.nan})

    full = pd.concat([hist, fut], ignore_index=True)
    full = _add_time_features(full)
    full = _add_holiday_flag(full, holiday_country)

    preds = []
    for i in range(len(hist), len(full)):
        tmp = _add_lag_features(full.iloc[: i + 1].copy())
        row = tmp.iloc[i]
        x = row[XGB_FEATURES].astype(float).to_frame().T
        yhat = float(model.predict(x)[0])
        full.loc[full.index[i], "y"] = yhat
        preds.append(yhat)
    return np.asarray(preds)


def forecast_state(state: str, horizon_weeks: int = 8) -> pd.DataFrame:
    d = _safe_state_dir(state)
    meta = _load_meta(state)
    best = meta["best_model"]

    hist = pd.read_parquet(d / "weekly_history.parquet").sort_values("date")
    hist["date"] = pd.to_datetime(hist["date"])

    last_date = hist["date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=7), periods=horizon_weeks, freq="W-SUN")

    if best == "sarima":
        from statsmodels.tsa.statespace.sarimax import SARIMAXResults

        model = SARIMAXResults.load(d / "sarima.pkl")
        yhat = np.asarray(model.forecast(steps=horizon_weeks))

    elif best == "prophet":
        m = joblib.load(d / "prophet.joblib")
        future = pd.DataFrame({"ds": future_dates})
        pred = m.predict(future)
        yhat = pred["yhat"].to_numpy()

    elif best == "xgb":
        model = joblib.load(d / "xgb.joblib")
        yhat = _forecast_xgb_iterative(
            hist.copy(),
            model,
            horizon=horizon_weeks,
            holiday_country=meta.get("holiday_country", "US"),
        )

    elif best == "lstm":
        import tensorflow as tf

        model = tf.keras.models.load_model(d / "lstm.keras")
        scaler = joblib.load(d / "lstm_scaler.joblib")

        y = hist["y"].astype(float).to_numpy().reshape(-1, 1)
        y_scaled = scaler.transform(y)[:, 0].tolist()
        lookback = 30

        preds_scaled = []
        for _ in range(horizon_weeks):
            x_in = np.array(y_scaled[-lookback:]).reshape(1, lookback, 1)
            yhat_s = float(model.predict(x_in, verbose=0)[0, 0])
            y_scaled.append(yhat_s)
            preds_scaled.append(yhat_s)

        yhat = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1))[:, 0]

    else:
        raise ValueError(f"Unknown model: {best}")

    return pd.DataFrame({"state": state, "date": future_dates, "yhat": yhat, "model": best})


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/predict")
def predict(state: str, horizon_weeks: int = 8):
    try:
        df = forecast_state(state, horizon_weeks=horizon_weeks)
        return {
            "state": state,
            "horizon_weeks": horizon_weeks,
            "model": df["model"].iloc[0] if not df.empty else None,
            "predictions": [
                {"date": d.strftime("%Y-%m-%d"), "yhat": float(y)} for d, y in zip(df["date"], df["yhat"])
            ],
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


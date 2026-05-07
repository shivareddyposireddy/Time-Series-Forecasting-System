from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler


# ----------------------------
# Metrics
# ----------------------------
def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = (np.abs(y_true) + np.abs(y_pred))
    denom = np.where(denom == 0, 1.0, denom)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom) * 100.0)


# ----------------------------
# Data helpers
# ----------------------------
def detect_columns(df: pd.DataFrame) -> Tuple[str, str, str]:
    """Heuristically detect (date_col, state_col, target_col)."""
    cols = [c for c in df.columns]
    lower_map = {c: str(c).strip().lower() for c in cols}

    def pick(candidates: List[str]) -> Optional[str]:
        for cand in candidates:
            for c in cols:
                if cand in lower_map[c]:
                    return c
        return None

    date_col = pick(["date", "ds", "week", "timestamp", "time"]) or cols[0]
    state_col = pick(["state", "region", "location", "store", "area"]) or cols[1]
    target_col = pick(["sales", "revenue", "total", "y", "value", "qty", "quantity"]) or cols[-1]
    return date_col, state_col, target_col


def ensure_weekly_per_state(
    df: pd.DataFrame,
    date_col: str,
    state_col: str,
    target_col: str,
    how: str = "sum",
) -> pd.DataFrame:
    """Convert to weekly time series per state and fill missing weeks."""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col])

    agg_func = {"sum": "sum", "mean": "mean"}.get(how, "sum")
    weekly = (
        df.groupby([state_col, pd.Grouper(key=date_col, freq="W-SUN")])[target_col]
        .agg(agg_func)
        .reset_index()
        .rename(columns={date_col: "date", state_col: "state", target_col: "y"})
    )

    out = []
    for state, g in weekly.groupby("state"):
        g = g.sort_values("date")
        full_idx = pd.date_range(g["date"].min(), g["date"].max(), freq="W-SUN")
        g2 = g.set_index("date").reindex(full_idx)
        g2.index.name = "date"
        g2["state"] = state
        g2["y"] = g2["y"].astype(float)
        g2["y"] = g2["y"].interpolate(limit_direction="both")
        g2["y"] = g2["y"].bfill().ffill()
        out.append(g2.reset_index())
    return pd.concat(out, ignore_index=True)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dow"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)
    df["year"] = df["date"].dt.year
    df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
    return df


def add_holiday_flag(df: pd.DataFrame, country: str = "US") -> pd.DataFrame:
    df = df.copy()
    try:
        import holidays as _holidays

        years = sorted(set(df["date"].dt.year.tolist()))
        hol = _holidays.country_holidays(country, years=years)
        df["is_holiday"] = df["date"].dt.date.astype("object").isin(set(hol)).astype(int)
    except Exception:
        df["is_holiday"] = 0
    return df


def add_lag_features(df: pd.DataFrame, lags: List[int] = [1, 7, 30], rolls: List[int] = [7, 30]) -> pd.DataFrame:
    df = df.copy().sort_values(["state", "date"])
    for lag in lags:
        df[f"lag_{lag}"] = df.groupby("state")["y"].shift(lag)
    for w in rolls:
        df[f"roll_mean_{w}"] = df.groupby("state")["y"].shift(1).rolling(w).mean().reset_index(level=0, drop=True)
        df[f"roll_std_{w}"] = df.groupby("state")["y"].shift(1).rolling(w).std().reset_index(level=0, drop=True)
    return df


def prepare_supervised_frame(weekly_df: pd.DataFrame, holiday_country: str) -> pd.DataFrame:
    df = weekly_df.copy()
    df = add_time_features(df)
    df = add_holiday_flag(df, holiday_country)
    df = add_lag_features(df)
    feature_cols = [c for c in df.columns if c not in ("state", "date", "y")]
    df = df.dropna(subset=feature_cols).reset_index(drop=True)
    return df


def train_val_split_by_time(df_state: pd.DataFrame, val_weeks: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_state = df_state.sort_values("date")
    if len(df_state) <= val_weeks + 10:
        cut = int(len(df_state) * 0.8)
        return df_state.iloc[:cut].copy(), df_state.iloc[cut:].copy()
    return df_state.iloc[:-val_weeks].copy(), df_state.iloc[-val_weeks:].copy()


# ----------------------------
# Models
# ----------------------------
def fit_sarima_and_forecast(y_train: pd.Series, horizon: int, seasonal_period: int = 52):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y_train = y_train.astype(float)
    pdq = [(0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1), (2, 1, 1)]
    seasonal_pdq = [(0, 1, 1), (1, 1, 1), (1, 0, 1)]

    best_aic = float("inf")
    best_res = None
    for (p, d, q) in pdq:
        for (P, D, Q) in seasonal_pdq:
            try:
                m = SARIMAX(
                    y_train,
                    order=(p, d, q),
                    seasonal_order=(P, D, Q, seasonal_period),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                res = m.fit(disp=False)
                if res.aic < best_aic:
                    best_aic = res.aic
                    best_res = res
            except Exception:
                continue

    if best_res is None:
        m = SARIMAX(y_train, order=(1, 1, 1), enforce_stationarity=False, enforce_invertibility=False)
        best_res = m.fit(disp=False)

    fc = best_res.forecast(steps=horizon)
    return best_res, np.asarray(fc)


def fit_prophet_and_forecast(train_df: pd.DataFrame, horizon_dates: pd.DatetimeIndex):
    from prophet import Prophet

    dfp = train_df[["date", "y"]].rename(columns={"date": "ds"}).copy()
    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    m.add_seasonality(name="weekly52", period=52, fourier_order=10)
    m.fit(dfp)

    future = pd.DataFrame({"ds": horizon_dates})
    pred = m.predict(future)
    return m, pred["yhat"].to_numpy()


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


def fit_xgb_model(train_df: pd.DataFrame):
    from xgboost import XGBRegressor

    X = train_df[XGB_FEATURES].astype(float)
    y = train_df["y"].astype(float)
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=42,
    )
    model.fit(X, y)
    return model


def forecast_xgb_iterative(history_weekly: pd.DataFrame, model, horizon: int, holiday_country: str) -> np.ndarray:
    hist = history_weekly[["date", "state", "y"]].copy().sort_values("date")
    state = hist["state"].iloc[0]
    last_date = hist["date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=7), periods=horizon, freq="W-SUN")

    fut = pd.DataFrame({"date": future_dates, "state": state, "y": np.nan})
    full = pd.concat([hist, fut], ignore_index=True)
    full = add_time_features(full)
    full = add_holiday_flag(full, holiday_country)

    preds = []
    for i in range(len(hist), len(full)):
        tmp = add_lag_features(full.iloc[: i + 1].copy())
        row = tmp.iloc[i]
        x = row[XGB_FEATURES].astype(float).to_frame().T
        yhat = float(model.predict(x)[0])
        full.loc[full.index[i], "y"] = yhat
        preds.append(yhat)
    return np.asarray(preds)


def fit_lstm_and_forecast(y_train: np.ndarray, horizon: int, lookback: int = 30, epochs: int = 30):
    import tensorflow as tf
    from tensorflow import keras

    y_train = np.asarray(y_train, dtype=float).reshape(-1, 1)
    scaler = StandardScaler()
    y_scaled = scaler.fit_transform(y_train)

    X, y = [], []
    for i in range(lookback, len(y_scaled)):
        X.append(y_scaled[i - lookback : i, 0])
        y.append(y_scaled[i, 0])
    X = np.array(X).reshape(-1, lookback, 1)
    y = np.array(y)

    model = keras.Sequential(
        [
            keras.layers.Input(shape=(lookback, 1)),
            keras.layers.LSTM(64, return_sequences=False),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    cb = keras.callbacks.EarlyStopping(monitor="loss", patience=3, restore_best_weights=True)
    model.fit(X, y, epochs=epochs, batch_size=32, verbose=0, callbacks=[cb])

    history = list(y_scaled[:, 0])
    preds_scaled = []
    for _ in range(horizon):
        x_in = np.array(history[-lookback:]).reshape(1, lookback, 1)
        yhat_s = float(model.predict(x_in, verbose=0)[0, 0])
        history.append(yhat_s)
        preds_scaled.append(yhat_s)

    preds = scaler.inverse_transform(np.array(preds_scaled).reshape(-1, 1))[:, 0]
    return model, scaler, preds


@dataclass
class ModelResult:
    name: str
    smape: float


def safe_state_dir(artifacts_dir: Path, state: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in str(state))
    d = artifacts_dir / safe
    d.mkdir(exist_ok=True, parents=True)
    return d


def train_all(
    data_path: str,
    artifacts_dir: Path,
    horizon_weeks: int,
    val_weeks: int,
    max_states: Optional[int],
    models: List[str],
    holiday_country: str,
) -> pd.DataFrame:
    p = Path(data_path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")
    if p.suffix.lower() in (".xlsx", ".xls"):
        raw_df = pd.read_excel(p)
    elif p.suffix.lower() == ".csv":
        raw_df = pd.read_csv(p)
    else:
        raise ValueError("Supported dataset formats: .xlsx/.xls/.csv")

    date_col, state_col, target_col = detect_columns(raw_df)
    weekly_df = ensure_weekly_per_state(raw_df, date_col, state_col, target_col, how="sum")
    sup_df = prepare_supervised_frame(weekly_df, holiday_country=holiday_country)

    states = sorted(weekly_df["state"].unique().tolist())
    if max_states is not None:
        states = states[: max_states]

    rows = []
    for state in states:
        w_state = weekly_df[weekly_df["state"] == state].copy().sort_values("date")
        s_state = sup_df[sup_df["state"] == state].copy().sort_values("date")
        if len(w_state) < 20:
            continue

        y_series = w_state.set_index("date")["y"].astype(float)
        y_train = y_series.iloc[:-val_weeks]
        y_val = y_series.iloc[-val_weeks:]
        val_dates = y_val.index

        results: Dict[str, ModelResult] = {}

        # --- SARIMA ---
        if "sarima" in models:
            sarima_res, sarima_pred = fit_sarima_and_forecast(y_train, horizon=len(y_val), seasonal_period=52)
            results["sarima"] = ModelResult("sarima", smape(y_val.values, sarima_pred))

        # --- Prophet ---
        if "prophet" in models:
            try:
                train_df = w_state[w_state["date"].isin(y_train.index)].copy()
                m_prophet, prophet_pred = fit_prophet_and_forecast(train_df, horizon_dates=val_dates)
                results["prophet"] = ModelResult("prophet", smape(y_val.values, prophet_pred))
            except Exception as e:
                print(f"[WARN] Prophet failed for state={state}: {e}")

        # --- XGBoost ---
        if "xgb" in models:
            try:
                tr, _va = train_val_split_by_time(s_state, val_weeks=val_weeks)
                xgb_model = fit_xgb_model(tr)
                xgb_pred = forecast_xgb_iterative(
                    w_state[w_state["date"].isin(y_train.index)].copy(),
                    xgb_model,
                    horizon=len(y_val),
                    holiday_country=holiday_country,
                )
                results["xgb"] = ModelResult("xgb", smape(y_val.values, xgb_pred))
            except Exception as e:
                print(f"[WARN] XGBoost failed for state={state}: {e}")

        # --- LSTM ---
        if "lstm" in models:
            try:
                lstm_model, lstm_scaler, lstm_pred = fit_lstm_and_forecast(y_train.values, horizon=len(y_val))
                results["lstm"] = ModelResult("lstm", smape(y_val.values, lstm_pred))
            except Exception as e:
                print(f"[WARN] LSTM failed for state={state}: {e}")

        if not results:
            print(f"[SKIP] state={state} - no models succeeded")
            continue

        best = min(results.values(), key=lambda r: r.smape)
        d = safe_state_dir(artifacts_dir, str(state))

        meta = {
            "state": str(state),
            "best_model": best.name,
            "metrics": {name: {"smape": r.smape} for name, r in results.items()},
            "val_weeks": val_weeks,
            "horizon_weeks": horizon_weeks,
            "holiday_country": holiday_country,
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        # Fit best on full history & save model
        y_full = y_series
        if best.name == "sarima":
            model, _ = fit_sarima_and_forecast(y_full, horizon=1, seasonal_period=52)
            model.save(d / "sarima.pkl")
        elif best.name == "prophet":
            from prophet import Prophet

            dfp = w_state[["date", "y"]].rename(columns={"date": "ds"}).copy()
            m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
            m.add_seasonality(name="weekly52", period=52, fourier_order=10)
            m.fit(dfp)
            joblib.dump(m, d / "prophet.joblib")
        elif best.name == "xgb":
            model = fit_xgb_model(s_state)
            joblib.dump(model, d / "xgb.joblib")
        elif best.name == "lstm":
            import tensorflow as tf

            model, scaler, _ = fit_lstm_and_forecast(y_full.values, horizon=1)
            model.save(d / "lstm.keras")
            joblib.dump(scaler, d / "lstm_scaler.joblib")

        # Save history for iterative forecasts
        w_state.to_parquet(d / "weekly_history.parquet", index=False)

        row = {"state": state, "best_model": best.name}
        for name, r in results.items():
            row[f"smape_{name}"] = r.smape
        rows.append(row)

        print(f"[OK] state={state} best={best.name} sMAPE={best.smape:.2f}")

    summary = pd.DataFrame(rows)
    if not summary.empty:
        summary.to_csv(artifacts_dir / "model_selection_summary.csv", index=False)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to Excel/CSV dataset")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Where to save trained artifacts")
    parser.add_argument("--horizon-weeks", type=int, default=8)
    parser.add_argument("--val-weeks", type=int, default=8)
    parser.add_argument("--max-states", type=int, default=2, help="Limit states for a quick run (set to 0 for all)")
    parser.add_argument("--models", default="sarima,prophet,xgb,lstm", help="Comma-separated: sarima,prophet,xgb,lstm")
    parser.add_argument("--holiday-country", default="US")
    args = parser.parse_args()

    max_states = None if args.max_states == 0 else args.max_states
    models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(exist_ok=True, parents=True)

    summary = train_all(
        data_path=args.data,
        artifacts_dir=artifacts_dir,
        horizon_weeks=args.horizon_weeks,
        val_weeks=args.val_weeks,
        max_states=max_states,
        models=models,
        holiday_country=args.holiday_country,
    )
    print("\n=== Summary ===")
    print(summary.head(20).to_string(index=False) if not summary.empty else "No models trained.")


if __name__ == "__main__":
    main()


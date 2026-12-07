"""Per-ticker 5-session XGBoost return forecasting with purged holdout, walk-forward CV, and TreeSHAP.

Features are computed strictly as of date t after applying consistent corporate-action
adjustment (adj_close / close when available) so stock splits do not corrupt returns.
Holdout backtesting enters at NEXT session Open and exits at t+5 Close net of costs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import settings
from market_data import MarketStore, apply_split_adjustment

IST = ZoneInfo("Asia/Kolkata")
HORIZON = 5
COST_ROUND_TRIP = 0.0025  # illustrative 0.25% all-in roundtrip cost incl. slippage
FEATURES = [
    "ret_1", "ret_5", "ret_10", "ret_20", "sma_5_gap", "sma_20_gap",
    "volatility_10", "volatility_20", "rsi_14", "volume_ratio_20",
    "intraday_range", "close_location_10", "weekday",
]
MIN_LABELED = 160
MIN_TRAIN = 110
MIN_HOLDOUT = 30
BASELINE_EDGE_RATIO = 0.98  # Require >=2% MAE reduction over naive baseline


class ForecastError(ValueError):
    pass


def india_today():
    return datetime.now(IST).date()


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def feature_frame(raw: pd.DataFrame, split_adjust: bool = True) -> pd.DataFrame:
    """Build strictly causal as-of-date features; rolling windows never read future rows."""
    if raw is None or raw.empty:
        return pd.DataFrame()
    frame = apply_split_adjustment(raw) if split_adjust else raw.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    frame = frame.dropna(subset=["trade_date"]).sort_values("trade_date").drop_duplicates("trade_date")
    close = pd.to_numeric(frame["close"], errors="coerce")
    if (close <= 0).any() or close.isna().any():
        raise ForecastError("All cached closing prices must be positive and numeric.")
    ret = close.pct_change(fill_method=None)
    for days in (1, 5, 10, 20):
        frame[f"ret_{days}"] = close.pct_change(days, fill_method=None)
    for days in (5, 20):
        frame[f"sma_{days}_gap"] = close / close.rolling(days).mean() - 1.0
    for days in (10, 20):
        frame[f"volatility_{days}"] = ret.rolling(days).std()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    frame["rsi_14"] = (100.0 - 100.0 / (1.0 + rs)).fillna(50.0) / 100.0
    vol = pd.to_numeric(frame.get("volume", pd.Series(0, index=frame.index)), errors="coerce").fillna(0)
    mean_vol = vol.rolling(20).mean().replace(0, np.nan)
    frame["volume_ratio_20"] = (vol / mean_vol).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    high = pd.to_numeric(frame.get("high", close), errors="coerce").fillna(close)
    low = pd.to_numeric(frame.get("low", close), errors="coerce").fillna(close)
    frame["intraday_range"] = ((high - low) / close).clip(lower=0).fillna(0)
    recent_hi = high.rolling(10).max()
    recent_lo = low.rolling(10).min()
    denom = (recent_hi - recent_lo).replace(0.0, np.nan)
    frame["close_location_10"] = ((close - recent_lo) / denom).fillna(0.5).clip(0, 1)
    frame["weekday"] = frame["trade_date"].dt.weekday / 6.0
    frame["next_open"] = pd.to_numeric(frame.get("open", close), errors="coerce").shift(-1)
    frame["future_close"] = close.shift(-HORIZON)
    frame["target_return"] = frame["future_close"] / close - 1.0
    for feature in FEATURES:
        frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
    return frame.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES).reset_index(drop=True)


def _trained_model():
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ForecastError("XGBoost is missing. Run: python -m pip install -r requirements.txt") from exc
    return XGBRegressor(
        n_estimators=180,
        max_depth=2,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=10.0,
        min_child_weight=6,
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=2,
        random_state=42,
    )


def _walk_forward_cv(labeled: pd.DataFrame, folds: int = 3) -> dict:
    """Purged expanding-window walk-forward validation across chronological folds."""
    n = len(labeled)
    fold_size = max(20, min(40, (n - MIN_TRAIN) // max(1, folds)))
    maes: list[float] = []
    naive_maes: list[float] = []
    for k in range(folds):
        val_end = n - (folds - 1 - k) * fold_size
        val_start = val_end - fold_size
        train_end = val_start - HORIZON
        if train_end < MIN_TRAIN or val_start >= val_end:
            continue
        tr = labeled.iloc[:train_end]
        va = labeled.iloc[val_start:val_end]
        model = _trained_model()
        model.fit(tr[FEATURES], tr["target_return"])
        preds = np.asarray(model.predict(va[FEATURES]), dtype=float)
        actual = np.asarray(va["target_return"], dtype=float)
        maes.append(float(np.mean(np.abs(actual - preds)) * 100.0))
        naive_maes.append(float(np.mean(np.abs(actual)) * 100.0))
    if not maes:
        return {"folds": 0, "mae_pct": None, "naive_mae_pct": None}
    return {
        "folds": len(maes),
        "mae_pct": round(float(np.mean(maes)), 4),
        "naive_mae_pct": round(float(np.mean(naive_maes)), 4),
    }


def _compute_treeshap_drivers(model, row_df: pd.DataFrame, top_n: int = 4) -> list[dict]:
    """Compute exact TreeSHAP feature contributions natively via XGBoost Booster."""
    try:
        import xgboost as xgb

        dmat = xgb.DMatrix(row_df[FEATURES], feature_names=FEATURES)
        contribs = model.get_booster().predict(dmat, pred_contribs=True)[0]
    except Exception:
        return []
    pairs = [
        {"feature": feat, "shap_pct": round(float(val) * 100.0, 3)}
        for feat, val in zip(FEATURES, contribs[: len(FEATURES)])
        if math.isfinite(float(val))
    ]
    pairs.sort(key=lambda item: abs(item["shap_pct"]), reverse=True)
    return pairs[:top_n]


def _simulate_holdout(rows: pd.DataFrame, predictions: np.ndarray) -> dict:
    """Non-overlapping decisions, next-session open to t+5 close; long or cash."""
    trade_returns = []
    benchmark = []
    executed = 0
    for j in range(0, len(rows) - HORIZON + 1, HORIZON):
        sub = rows.iloc[j]
        entry = float(sub["next_open"]) if pd.notna(sub["next_open"]) else float("nan")
        end = float(sub["future_close"]) if pd.notna(sub["future_close"]) else float("nan")
        if not np.isfinite(entry) or entry <= 0 or not np.isfinite(end):
            continue
        benchmark.append(end / entry - 1.0)
        take = float(predictions[j]) > COST_ROUND_TRIP + 0.005
        trade_returns.append(end / entry - 1.0 - COST_ROUND_TRIP if take else 0.0)
        executed += int(take)

    def compounded(rs: list[float]) -> float:
        return float((np.prod(1.0 + np.array(rs)) - 1.0) * 100.0) if rs else 0.0

    return {
        "decisions": len(trade_returns),
        "trades": executed,
        "strategy_return_pct": round(compounded(trade_returns), 2),
        "buy_hold_return_pct": round(compounded(benchmark), 2),
        "cost_assumption_round_trip_pct": COST_ROUND_TRIP * 100.0,
    }


def artifact_paths(symbol: str, models_dir: Path | None = None) -> tuple[Path, Path]:
    directory = Path(models_dir) if models_dir is not None else settings.data_dir / "models"
    directory.mkdir(parents=True, exist_ok=True)
    suffix = sha256(symbol.encode()).hexdigest()[:14]
    return directory / f"{suffix}.json", directory / f"{suffix}.meta.json"


@dataclass
class Forecast:
    symbol: str
    as_of: str
    last_close: float
    forecast_return_pct: float
    predicted_close: float
    horizon_sessions: int
    holdout_count: int
    holdout_mae_pct: float
    baseline_mae_pct: float
    directional_accuracy_pct: float
    backtest: dict
    trained_at: str
    samples: int
    is_stale: bool
    validation_beats_baseline: bool
    predicted_model: str = "XGBoost"
    walk_forward: dict = field(default_factory=dict)
    top_drivers: list[dict] = field(default_factory=list)


class ForecastEngine:
    def __init__(self, store: MarketStore, models_dir: Path | None = None):
        self.store = store
        self.models_dir = models_dir

    def train(self, symbol: str) -> Forecast:
        raw = self.store.get(symbol)
        full = feature_frame(raw, split_adjust=True)
        labeled = full.dropna(subset=["target_return"]).copy().reset_index(drop=True)
        if len(labeled) < MIN_LABELED:
            raise ForecastError(
                f"{symbol} needs at least {MIN_LABELED + 21} trading rows for model training "
                f"(found {len(full)} usable feature rows). Download 2y or 5y history."
            )
        holdout = max(MIN_HOLDOUT, min(75, int(len(labeled) * 0.22)))
        split = len(labeled) - holdout
        train = labeled.iloc[: split - HORIZON]
        test = labeled.iloc[split:]
        if len(train) < MIN_TRAIN:
            raise ForecastError("Insufficient historical training rows after chronological split.")

        evaluation_model = _trained_model()
        evaluation_model.fit(train[FEATURES], train["target_return"])
        predicted_test = np.asarray(evaluation_model.predict(test[FEATURES]), dtype=float)
        actual_test = np.asarray(test["target_return"], dtype=float)
        mae = float(np.mean(np.abs(actual_test - predicted_test)) * 100.0)
        naive_mae = float(np.mean(np.abs(actual_test)) * 100.0)
        direction = float(np.mean((predicted_test > 0) == (actual_test > 0)) * 100.0)

        evaluation_rows = test.copy().reset_index(drop=True)
        backtest = _simulate_holdout(evaluation_rows, predicted_test)
        walk_forward = _walk_forward_cv(labeled, folds=3)

        final_model = _trained_model()
        final_model.fit(labeled[FEATURES], labeled["target_return"])

        model_path, metadata_path = artifact_paths(symbol, self.models_dir)
        tmp_model = model_path.with_suffix(".json.tmp")
        final_model.save_model(str(tmp_model))
        os.replace(tmp_model, model_path)

        metadata = {
            "symbol": symbol,
            "as_of": full.iloc[-1]["trade_date"].date().isoformat(),
            "trained_at": india_today().isoformat(),
            "features": FEATURES,
            "holdout_count": len(test),
            "holdout_mae_pct": round(mae, 4),
            "baseline_mae_pct": round(naive_mae, 4),
            "directional_accuracy_pct": round(direction, 2),
            "samples": len(labeled),
            "horizon_sessions": HORIZON,
            "backtest": backtest,
            "walk_forward": walk_forward,
        }
        _atomic_write_text(metadata_path, json.dumps(metadata, indent=2))
        return self.predict(symbol)

    def predict(self, symbol: str, freshness_days: int = 10) -> Forecast:
        model_path, metadata_path = artifact_paths(symbol, self.models_dir)
        if not model_path.exists() or not metadata_path.exists():
            raise ForecastError(f"No model for {symbol}. Select it and click Train models first.")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("symbol") != symbol or metadata.get("features") != FEATURES:
            raise ForecastError("Model features or symbol mismatch. Retrain the model.")

        raw = self.store.get(symbol)
        full = feature_frame(raw, split_adjust=True)
        if full.empty:
            raise ForecastError(f"There is no usable cached price history for {symbol}.")
        latest = full.iloc[-1]
        last_date = latest["trade_date"].date().isoformat()
        if last_date != metadata["as_of"]:
            raise ForecastError(f"New price data exists for {symbol}. Retrain to use the latest dates.")

        model = _trained_model()
        model.load_model(str(model_path))
        row_df = pd.DataFrame([latest[FEATURES].to_dict()])
        predicted = float(model.predict(row_df)[0])
        if not math.isfinite(predicted):
            raise ForecastError("The forecasting model produced a non-finite result.")
        top_drivers = _compute_treeshap_drivers(model, row_df, top_n=4)

        # Report latest unadjusted close in INR for transparent UI price reference.
        reported_close = float(pd.to_numeric(raw["close"], errors="coerce").dropna().iloc[-1])
        delta = (india_today() - datetime.strptime(last_date, "%Y-%m-%d").date()).days
        return Forecast(
            symbol=symbol,
            as_of=last_date,
            last_close=round(reported_close, 2),
            forecast_return_pct=round(predicted * 100.0, 3),
            predicted_close=round(reported_close * (1.0 + predicted), 2),
            horizon_sessions=HORIZON,
            holdout_count=int(metadata["holdout_count"]),
            holdout_mae_pct=float(metadata["holdout_mae_pct"]),
            baseline_mae_pct=float(metadata["baseline_mae_pct"]),
            directional_accuracy_pct=float(metadata["directional_accuracy_pct"]),
            backtest=metadata["backtest"],
            trained_at=metadata["trained_at"],
            samples=int(metadata["samples"]),
            is_stale=(delta > freshness_days or delta < 0),
            validation_beats_baseline=(
                float(metadata["holdout_mae_pct"])
                < BASELINE_EDGE_RATIO * float(metadata["baseline_mae_pct"])
            ),
            walk_forward=metadata.get("walk_forward", {}),
            top_drivers=top_drivers,
        )

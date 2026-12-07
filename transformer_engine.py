"""Research-only Residual Transformer engine with stationary encoder channels and SHA-256 guards."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import settings
from market_data import MarketStore, apply_split_adjustment
from transformer_ml.naive import NaiveLastClose
from transformer_ml.preprocessing import STATIONARY_FEATURES

HORIZON = 5
PIPELINE_VERSION = "residual-transformer-v2"
BASELINE_EDGE_RATIO = 0.98  # Consistent >=2% MAE reduction required to claim outperformance


class TransformerError(ValueError):
    """Model not trained, cached market data invalid, or forecast unavailable."""


def artifact_paths(symbol: str, models_dir: str | Path | None = None) -> dict[str, Path]:
    directory = Path(models_dir) if models_dir is not None else settings.data_dir / "transformer_models"
    digest = sha256(symbol.encode("utf-8")).hexdigest()[:16]
    return {
        key: directory / f"{digest}.{suffix}"
        for key, suffix in {
            "weights": "weights.pt",
            "meta": "meta.json",
            "backtest": "backtest.csv",
            "history": "history.csv",
        }.items()
    }


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def prepare_ohlcv(cached: pd.DataFrame, split_adjust: bool = True) -> pd.DataFrame:
    """Convert SQLite daily OHLCV format into strictly validated, split-adjusted candles."""
    if cached is None or cached.empty:
        raise TransformerError("No cached prices. Download 2y or 5y of daily OHLCV first.")
    required = {"trade_date", "open", "high", "low", "close", "volume"}
    missing = required - set(cached.columns)
    if missing:
        raise TransformerError(f"Cached OHLCV is incomplete: {sorted(missing)}")
    frame = apply_split_adjustment(cached) if split_adjust else cached.copy()
    frame["trade_date"] = pd.to_datetime(frame["trade_date"], errors="coerce")
    if frame["trade_date"].isna().any():
        raise TransformerError("Cached trading dates contain invalid values.")
    frame = frame.sort_values("trade_date")
    if frame["trade_date"].duplicated().any():
        raise TransformerError("Duplicate cached trading dates found.")
    lookup = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    for src in lookup:
        frame[src] = pd.to_numeric(frame[src], errors="coerce")
    if frame[list(lookup)].isna().any().any():
        raise TransformerError("Missing OHLCV values. Re-download complete daily candles for this ticker.")
    result = frame.set_index("trade_date")[list(lookup)].rename(columns=lookup)
    if (result[["Open", "High", "Low", "Close"]] <= 0).any().any() or (result["Volume"] < 0).any():
        raise TransformerError("Prices must be positive and volume nonnegative.")
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise TransformerError("Cached OHLCV contains non-finite values.")
    return result


def _scaler_metadata(x_scaler, y_scaler) -> dict:
    """Persist numeric scaler stats as plain JSON (avoids unsafe pickle deserialization)."""
    return {
        "x_mean": x_scaler.mean_.tolist(),
        "x_scale": x_scaler.scale_.tolist(),
        "y_scale": float(y_scaler.scale_[0]),
        "y_min": float(y_scaler.min_[0]),
    }


def _transform_stored(df: pd.DataFrame, features: list[str], scaler: dict) -> np.ndarray:
    if list(df.columns) != features:
        raise TransformerError("Feature schema changed. Retrain the model.")
    x = df.to_numpy(dtype=np.float64)
    mean = np.asarray(scaler["x_mean"], dtype=float)
    scale = np.asarray(scaler["x_scale"], dtype=float)
    if len(mean) != x.shape[1] or len(scale) != x.shape[1] or not np.all(scale > 0):
        raise TransformerError("Invalid feature-scaling metadata. Retrain the model.")
    x = (x - mean) / scale
    close_idx = features.index("Close")
    x[:, close_idx] = df["Close"].to_numpy(dtype=float) * scaler["y_scale"] + scaler["y_min"]
    return x.astype(np.float32)


def _inverse_stored(scaled: np.ndarray, scaler: dict) -> np.ndarray:
    if scaler["y_scale"] <= 0:
        raise TransformerError("Invalid target-scaling metadata.")
    return (np.asarray(scaled, dtype=float) - scaler["y_min"]) / scaler["y_scale"]


@dataclass
class TransformerForecast:
    symbol: str
    as_of: str
    last_close: float
    horizon_sessions: int
    predicted_prices: list[float]
    naive_prices: list[float]
    test_start: str
    test_end: str
    test_windows: int
    model_metrics: dict
    naive_metrics: dict
    horizon_metrics: list[dict]
    trained_at: str
    is_stale: bool
    beats_naive: bool
    epochs_completed: int
    lookback: int


class TransformerEngine:
    def __init__(self, store: MarketStore, models_dir: str | Path | None = None):
        self.store = store
        self.models_dir = models_dir

    def has_model(self, symbol: str) -> bool:
        paths = artifact_paths(symbol, self.models_dir)
        return paths["meta"].exists() and paths["weights"].exists()

    def train(
        self,
        symbol: str,
        *,
        lookback: int = 30,
        horizon: int = HORIZON,
        epochs: int = 20,
        batch_size: int = 64,
        learning_rate: float = 5e-4,
        seed: int = 42,
        device: str | None = None,
    ) -> TransformerForecast:
        if not (10 <= lookback <= 120 and 1 <= horizon <= 10 and 1 <= epochs <= 200):
            raise TransformerError("Use lookback 10-120, horizon 1-10, and epochs 1-200.")
        if batch_size < 1 or learning_rate <= 0 or not np.isfinite(learning_rate):
            raise TransformerError("Invalid batch size or learning rate.")
        try:
            import torch
            from transformer_ml.evaluation import evaluate_model
            from transformer_ml.model import StockTransformer
            from transformer_ml.preprocessing import add_features, preprocessing, split, transform_input
            from transformer_ml.training import set_seed, train_model
        except ImportError as exc:
            raise TransformerError(
                "Install Transformer dependencies: python -m pip install -r requirements.txt"
            ) from exc

        source = prepare_ohlcv(self.store.get(symbol), split_adjust=True)
        data = add_features(source)
        if len(data) < max(125, lookback * 3 + 3 * horizon):
            raise TransformerError("Not enough usable candles. Download at least 1y (prefer 2y/5y).")
        tr, val, test = split(data, train_size=0.70, val_size=0.10)
        try:
            (Xtr, ytr), (Xval, yval), (Xte, yte), xs, ys, features = preprocessing(
                tr, val, test, lookback=lookback, horizon=horizon
            )
        except ValueError as exc:
            raise TransformerError(str(exc)) from exc
        if len(Xte) < 15 or len(Xval) < 3:
            raise TransformerError("Holdout/validation history is too short; download a longer period.")

        close_idx = features.index("Close")
        encoder_indices = [features.index(col) for col in STATIONARY_FEATURES if col in features]
        config = {
            "n_features": len(features),
            "lookback": lookback,
            "horizon": horizon,
            "target_idx": close_idx,
            "encoder_indices": encoder_indices,
            "d_model": 32,
            "nhead": 4,
            "num_layers": 2,
            "dim_feedforward": 64,
            "dropout": 0.10,
            "input_dropout": 0.10,
            "noise_std": 0.01,
        }
        set_seed(seed)
        model = StockTransformer(**config)
        selected_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, history = train_model(
            model,
            Xtr,
            ytr,
            Xval,
            yval,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            patience=min(6, max(2, epochs // 3)),
            device=selected_device,
            seed=seed,
        )

        eval_bundle, actual, forecasted, naive = evaluate_model(
            model, Xte, yte, ys, device=selected_device, target_idx=close_idx
        )
        naive_metrics = eval_bundle.pop("naive_baseline")
        model_metrics = eval_bundle

        horizon_metrics = [
            {
                "session": h + 1,
                "transformer_mae": model_metrics["per_horizon"][f"day_{h + 1}"]["MAE"],
                "transformer_rmse": model_metrics["per_horizon"][f"day_{h + 1}"]["RMSE"],
                "naive_mae": naive_metrics["per_horizon"][f"day_{h + 1}"]["MAE"],
                "naive_rmse": naive_metrics["per_horizon"][f"day_{h + 1}"]["RMSE"],
            }
            for h in range(horizon)
        ]

        origin = len(tr) + len(val)
        dates = data.index[origin : origin + len(Xte)]
        if len(dates) != len(Xte):
            raise TransformerError("Test date alignment failure.")

        curve = pd.DataFrame(
            {
                "epoch": np.arange(1, len(history["train_loss"]) + 1),
                "train_huber": history["train_loss"],
                "validation_huber": history["val_loss"],
            }
        )
        backtest = pd.DataFrame(
            {
                "Date": dates,
                "Actual_Close": actual[:, 0],
                "Naive_Close": naive[:, 0],
                "Transformer_Close": forecasted[:, 0],
            }
        )

        latest = transform_input(data, xs, features, ys)[-lookback:]
        if not np.isclose(
            float(_inverse_stored(latest[-1, close_idx], _scaler_metadata(xs, ys))),
            float(data["Close"].iloc[-1]),
            rtol=2e-5,
            atol=1e-3,
        ):
            raise TransformerError("Internal close-scaler mismatch.")

        trained_at = datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(timespec="seconds")
        metadata = {
            "version": PIPELINE_VERSION,
            "symbol": symbol,
            "as_of": data.index[-1].date().isoformat(),
            "market_data_digest": sha256(source.to_csv().encode("utf-8")).hexdigest(),
            "features": features,
            "scaler": _scaler_metadata(xs, ys),
            "model_config": config,
            "trained_at": trained_at,
            "test_start": pd.Timestamp(dates[0]).date().isoformat(),
            "test_end": pd.Timestamp(dates[-1]).date().isoformat(),
            "test_windows": len(Xte),
            "model_metrics": model_metrics,
            "naive_metrics": naive_metrics,
            "horizon_metrics": horizon_metrics,
            "epochs_completed": len(history["train_loss"]),
            "seed": seed,
        }

        paths = artifact_paths(symbol, self.models_dir)
        paths["meta"].parent.mkdir(parents=True, exist_ok=True)
        tmp_weights = paths["weights"].with_suffix(".pt.tmp")
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp_weights)
        os.replace(tmp_weights, paths["weights"])
        backtest.to_csv(paths["backtest"], index=False)
        curve.to_csv(paths["history"], index=False)
        _atomic_write_text(paths["meta"], json.dumps(metadata, indent=2))
        return self.predict(symbol)

    def predict(self, symbol: str, freshness_days: int = 10) -> TransformerForecast:
        paths = artifact_paths(symbol, self.models_dir)
        if not self.has_model(symbol):
            raise TransformerError(f"No Transformer model for {symbol}. Train it in the Transformer tab first.")
        try:
            import torch
            from transformer_ml.model import StockTransformer
            from transformer_ml.preprocessing import add_features
        except ImportError as exc:
            raise TransformerError(
                "Install Transformer dependencies: python -m pip install -r requirements.txt"
            ) from exc

        metadata = json.loads(paths["meta"].read_text(encoding="utf-8"))
        if metadata.get("version") != PIPELINE_VERSION or metadata.get("symbol") != symbol:
            raise TransformerError("Incompatible Transformer checkpoint. Retrain it.")
        source = prepare_ohlcv(self.store.get(symbol), split_adjust=True)
        if sha256(source.to_csv().encode("utf-8")).hexdigest() != metadata.get("market_data_digest"):
            raise TransformerError("Cached price history has changed. Retrain the Transformer.")
        current = add_features(source)
        if current.empty:
            raise TransformerError("No usable candles for inference.")
        as_of = current.index[-1].date().isoformat()
        if as_of != metadata["as_of"]:
            raise TransformerError("Cached price as-of date changed. Retrain the Transformer.")

        features = metadata["features"]
        scaled = _transform_stored(current[features], features, metadata["scaler"])
        lookback = int(metadata["model_config"]["lookback"])
        if len(scaled) < lookback:
            raise TransformerError("Insufficient input history for checkpoint lookback.")

        model = StockTransformer(**metadata["model_config"])
        try:
            weights = torch.load(paths["weights"], map_location="cpu", weights_only=True)
        except TypeError as exc:
            raise TransformerError("PyTorch with weights_only=True is required.") from exc
        model.load_state_dict(weights)
        model.eval()
        with torch.inference_mode():
            scaled_pred = model(torch.from_numpy(scaled[-lookback:][None])).numpy()[0]

        prices = _inverse_stored(scaled_pred, metadata["scaler"])
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise TransformerError("Model returned invalid forecast prices; retrain or inspect data.")

        last_close = float(current["Close"].iloc[-1])
        naive_model = NaiveLastClose(horizon=len(prices), target_idx=metadata["model_config"]["target_idx"])
        naive_prices = [round(float(p), 2) for p in naive_model.predict_prices(last_close)]
        delta = (datetime.now(ZoneInfo("Asia/Kolkata")).date() - pd.Timestamp(as_of).date()).days
        return TransformerForecast(
            symbol=symbol,
            as_of=as_of,
            last_close=round(last_close, 2),
            horizon_sessions=len(prices),
            predicted_prices=[round(float(p), 2) for p in prices],
            naive_prices=naive_prices,
            test_start=metadata["test_start"],
            test_end=metadata["test_end"],
            test_windows=int(metadata["test_windows"]),
            model_metrics=metadata["model_metrics"],
            naive_metrics=metadata["naive_metrics"],
            horizon_metrics=metadata["horizon_metrics"],
            trained_at=metadata["trained_at"],
            is_stale=(delta > freshness_days or delta < 0),
            beats_naive=(
                float(metadata["model_metrics"]["MAE"])
                < BASELINE_EDGE_RATIO * float(metadata["naive_metrics"]["MAE"])
            ),
            epochs_completed=int(metadata["epochs_completed"]),
            lookback=lookback,
        )

    def backtest(self, symbol: str) -> pd.DataFrame:
        if not self.has_model(symbol):
            raise TransformerError("No Transformer model has been trained for this ticker.")
        return pd.read_csv(artifact_paths(symbol, self.models_dir)["backtest"], parse_dates=["Date"])

    def history(self, symbol: str) -> pd.DataFrame:
        if not self.has_model(symbol):
            raise TransformerError("No Transformer model has been trained for this ticker.")
        return pd.read_csv(artifact_paths(symbol, self.models_dir)["history"])

"""Per-horizon evaluation and persistence baseline comparison utilities."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import torch

from transformer_ml.naive import NaiveLastClose


def inverse_prices(values, scaler):
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError("Expected nonempty two-dimensional (samples, horizons) array")
    return scaler.inverse_transform(values.reshape(-1, 1)).reshape(values.shape)


def metric_summary(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("Actual and predicted shapes must match and be nonempty")
    mae = float(mean_absolute_error(actual.ravel(), predicted.ravel()))
    rmse = float(np.sqrt(mean_squared_error(actual.ravel(), predicted.ravel())))
    valid = np.abs(actual) > 1e-8
    mape = float(np.mean(np.abs((actual[valid] - predicted[valid]) / actual[valid])) * 100.0) if valid.any() else None
    return {"MAE": mae, "RMSE": rmse, "MAPE_percent": mape}


def evaluate_predictions(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    if actual.ndim != 2 or actual.shape != predicted.shape:
        raise ValueError("Expected equal (samples, horizons) arrays")
    metrics = metric_summary(actual, predicted)
    metrics["per_horizon"] = {
        f"day_{i + 1}": metric_summary(actual[:, i], predicted[:, i])
        for i in range(actual.shape[1])
    }
    return metrics


def evaluate_model(model, X, y_scaled, y_scaler, device="cpu", target_idx=None, batch_size=256):
    if len(X) == 0 or len(X) != len(y_scaled):
        raise ValueError("Empty test set or mismatched samples")
    model.eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(X), batch_size):
            inp = torch.as_tensor(X[start : start + batch_size], dtype=torch.float32, device=device)
            chunks.append(model(inp).detach().cpu().numpy())
    pred_scaled = np.concatenate(chunks)
    actual = inverse_prices(y_scaled, y_scaler)
    predicted = inverse_prices(pred_scaled, y_scaler)
    metrics = evaluate_predictions(actual, predicted)
    baseline = None
    if target_idx is not None:
        naive_model = NaiveLastClose(horizon=actual.shape[1], target_idx=target_idx)
        baseline = inverse_prices(naive_model.predict(X), y_scaler)
        metrics["naive_baseline"] = evaluate_predictions(actual, baseline)
    return metrics, actual, predicted, baseline

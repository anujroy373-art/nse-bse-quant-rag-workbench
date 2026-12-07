"""Deterministic, model-based research signal gatekeeper."""
from __future__ import annotations

from dataclasses import dataclass

from forecast_engine import Forecast


@dataclass
class Signal:
    symbol: str
    action: str
    reason: str
    forecast_return_pct: float
    mae_pct: float
    as_of: str
    eligible_for_paper: bool


def create_signal(forecast: Forecast) -> Signal:
    """Conservative gate that defaults to NO TRADE unless validation gates pass."""
    value = forecast.forecast_return_pct
    threshold = max(1.0, 0.5 + forecast.holdout_mae_pct)
    wf = forecast.walk_forward or {}
    wf_ok = True
    if wf.get("folds", 0) >= 2 and wf.get("mae_pct") is not None and wf.get("naive_mae_pct") is not None:
        wf_ok = float(wf["mae_pct"]) <= float(wf["naive_mae_pct"])

    acceptable = (
        forecast.validation_beats_baseline
        and wf_ok
        and forecast.directional_accuracy_pct >= 53.0
        and forecast.holdout_count >= 30
    )
    if forecast.is_stale:
        action = "NO TRADE"
        reason = f"Cached data last updated {forecast.as_of}; refresh and retrain."
    elif not acceptable:
        action = "NO TRADE"
        reason = (
            f"Validation gate failed: holdout MAE {forecast.holdout_mae_pct:.2f}% "
            f"vs naive {forecast.baseline_mae_pct:.2f}%, "
            f"directional accuracy {forecast.directional_accuracy_pct:.1f}%."
        )
    elif value > threshold:
        action = "BUY CANDIDATE"
        reason = (
            f"Forecast {value:+.2f}% exceeds uncertainty gate {threshold:.2f}% "
            "and model beat naive baseline on holdout. Research signal only."
        )
    elif value < -threshold:
        action = "AVOID / REVIEW EXIT"
        reason = (
            f"Forecast {value:+.2f}% below -{threshold:.2f}%; "
            "review paper holdings (short-selling unsupported)."
        )
    else:
        action = "HOLD / WATCH"
        reason = f"Forecast {value:+.2f}% is within uncertainty gate ±{threshold:.2f}%."

    return Signal(
        symbol=forecast.symbol,
        action=action,
        reason=reason,
        forecast_return_pct=value,
        mae_pct=forecast.holdout_mae_pct,
        as_of=forecast.as_of,
        eligible_for_paper=(action == "BUY CANDIDATE"),
    )

"""Headless CLI trainer for cached NSE/BSE Residual Transformer models."""
from __future__ import annotations

import argparse

from config import configure_logging
from market_data import MarketStore
from transformer_engine import TransformerEngine, TransformerError


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Train a research-only NSE/BSE Residual Transformer")
    parser.add_argument("--ticker", required=True, help="Cached Yahoo ticker, e.g. TCS.NS")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lookback", type=int, default=30)
    parser.add_argument("--horizon", type=int, default=5)
    args = parser.parse_args()

    engine = TransformerEngine(MarketStore())
    try:
        result = engine.train(
            args.ticker,
            epochs=args.epochs,
            lookback=args.lookback,
            horizon=args.horizon,
        )
    except (TransformerError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Cannot train Transformer: {exc}\n")

    print(f"{args.ticker} from {result.as_of} - last close INR {result.last_close:,.2f}")
    for session, close in enumerate(result.predicted_prices, 1):
        print(f"Session +{session}: Transformer INR {close:,.2f}; Naive INR {result.last_close:,.2f}")
    print(
        f"Held-out Transformer MAE INR {result.model_metrics['MAE']:.2f} "
        f"vs Naive MAE INR {result.naive_metrics['MAE']:.2f} "
        f"(beats_naive_by_2pct={result.beats_naive})"
    )


if __name__ == "__main__":
    main()

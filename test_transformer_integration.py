"""Offline integration tests for the Residual Transformer pipeline."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch

from market_data import MarketStore
from qa import answer_question
from transformer_engine import TransformerEngine, TransformerError, artifact_paths, prepare_ohlcv
from transformer_ml.model import StockTransformer


class TransformerIntegrationTests(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        folder = Path(self.tmp.name)
        self.store = MarketStore(folder / "prices.db")
        self.engine = TransformerEngine(self.store, folder / "models")
        rng = np.random.default_rng(17)
        dates = pd.bdate_range(end=datetime.now(ZoneInfo("Asia/Kolkata")).date(), periods=260)
        close = 800 * np.exp(np.cumsum(rng.normal(0, 0.007, len(dates))))
        self.candles = pd.DataFrame(
            {
                "Open": close * 0.9995,
                "High": close * 1.012,
                "Low": close * 0.987,
                "Close": close,
                "Adj Close": close,
                "Volume": rng.integers(10000, 30000, len(close)),
            },
            index=dates,
        )
        self.store.save("TCS.NS", self.candles)

    def tearDown(self):
        self.tmp.cleanup()

    def test_residual_head_starts_as_naive_baseline(self):
        model = StockTransformer(
            n_features=6, lookback=20, horizon=5, target_idx=3, encoder_indices=[0, 1, 2, 4, 5]
        )
        model.eval()
        x = torch.randn(2, 20, 6)
        with torch.inference_mode():
            actual = model(x).numpy()
        np.testing.assert_allclose(actual, np.repeat(x[:, -1, 3:4].numpy(), 5, axis=1), atol=1e-6)

    def test_preparation_uses_valid_dates(self):
        frame = prepare_ohlcv(self.store.get("TCS.NS"))
        self.assertEqual(len(frame), 260)
        self.assertEqual(list(frame.columns), ["Open", "High", "Low", "Close", "Volume"])
        self.assertEqual(frame.index[0].date(), self.candles.index[0].date())
        self.assertAlmostEqual(frame["Close"].iloc[-1], self.candles["Close"].iloc[-1])

    def test_training_holdout_reloading_and_per_horizon_metrics(self):
        result = self.engine.train("TCS.NS", lookback=20, horizon=5, epochs=2, device="cpu")
        self.assertTrue(self.engine.has_model("TCS.NS"))
        self.assertEqual(len(result.predicted_prices), 5)
        self.assertEqual(len(result.horizon_metrics), 5)
        self.assertGreater(result.test_windows, 15)
        self.assertLess(result.test_start, result.test_end)
        self.assertTrue(np.isfinite(result.model_metrics["MAE"]))
        self.assertTrue(np.isfinite(result.naive_metrics["MAE"]))
        self.assertTrue(all(value == result.naive_prices[0] for value in result.naive_prices))
        loaded = TransformerEngine(self.store, self.engine.models_dir).predict("TCS.NS")
        self.assertEqual(result.predicted_prices, loaded.predicted_prices)
        self.assertEqual(len(self.engine.backtest("TCS.NS")), result.test_windows)
        self.assertEqual(len(self.engine.history("TCS.NS")), result.epochs_completed)
        self.assertTrue(artifact_paths("TCS.NS", self.engine.models_dir)["weights"].is_file())

    def test_changed_historical_data_rejected(self):
        self.engine.train("TCS.NS", lookback=20, horizon=3, epochs=1, device="cpu")
        replacement = self.candles.iloc[[10]].copy()
        replacement.loc[:, "Close"] *= 1.01
        replacement.loc[:, "Adj Close"] *= 1.01
        self.store.save("TCS.NS", replacement)
        with self.assertRaisesRegex(TransformerError, "history has changed"):
            self.engine.predict("TCS.NS")

    def test_no_model_informative_error(self):
        with self.assertRaisesRegex(TransformerError, "Train it in the Transformer tab"):
            self.engine.predict("INFY.NS")

    def test_missing_ohlcv_is_not_imputed(self):
        bad = self.store.get("TCS.NS")
        bad.loc[0, "volume"] = None
        with self.assertRaisesRegex(TransformerError, "Missing OHLCV"):
            prepare_ohlcv(bad)

    def test_transformer_chat_is_direct_and_never_calls_llm_or_broker(self):
        class ForbiddenRag:
            def retrieve(self, *args, **kwargs):
                raise AssertionError("Transformer forecast should never call RAG")

        with patch("qa.chat_with_llm", side_effect=AssertionError("LLM must not generate forecasts")):
            answer = answer_question(
                "Transformer forecast for TCS", self.store, ForbiddenRag(), "TCS.NS"
            )
        self.assertIn("No Transformer model for TCS.NS", answer.text)
        self.assertIn("No order is executed from chat", answer.text)
        self.assertEqual(answer.route, "transformer_forecast")

    def test_existing_xgboost_route_not_replaced(self):
        class ForbiddenRag:
            def retrieve(self, *args, **kwargs):
                raise AssertionError("XGBoost forecast should never call RAG")

        answer = answer_question("Predict TCS tomorrow", self.store, ForbiddenRag(), "TCS.NS")
        self.assertIn("No model for TCS.NS", answer.text)
        self.assertNotIn("No Transformer model", answer.text)

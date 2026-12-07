"""Offline tests for forecasting, signals, paper trading, live safety, and regression fixes."""
from __future__ import annotations

from datetime import datetime
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import TestCase
from unittest.mock import patch
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from broker_api import KiteBroker, LiveTradeError, enabled
from forecast_engine import HORIZON, Forecast, ForecastEngine, ForecastError, feature_frame
from market_data import MarketStore
from paper_trading import STARTING_CASH, PaperLedger, PaperTradeError
from qa import answer_question, parse_time
from recommendation_engine import create_signal
from symbols import extract_symbols

HAS_XGBOOST = importlib.util.find_spec("xgboost") is not None


class TestForecast(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.store = MarketStore(Path(self.tmp.name) / "market.sqlite3")
        rng = np.random.default_rng(11)
        self.dates = pd.bdate_range(end=datetime.now(ZoneInfo("Asia/Kolkata")).date(), periods=420)
        closing = 1500 * np.exp(np.cumsum(rng.normal(0.0002, 0.009, len(self.dates))))
        candles = pd.DataFrame(
            {
                "Open": closing * (1 + rng.normal(0, 0.002, len(self.dates))),
                "Close": closing,
                "Adj Close": closing,
                "High": closing * 1.01,
                "Low": closing * 0.99,
                "Volume": rng.integers(1000, 10000, len(self.dates)),
            },
            index=self.dates,
        )
        self.store.save("TCS.NS", candles)
        self.engine = ForecastEngine(self.store, Path(self.tmp.name) / "models")

    def tearDown(self):
        self.tmp.cleanup()

    def test_feature_target_is_future_and_lags_only(self):
        frame = feature_frame(self.store.get("TCS.NS"))
        self.assertGreater(len(frame), 300)
        first = frame.iloc[0]
        expected = frame.iloc[HORIZON]["close"] / first["close"] - 1.0
        self.assertAlmostEqual(float(first["target_return"]), float(expected))
        self.assertEqual(str(frame.iloc[-1]["trade_date"].date()), str(self.dates[-1].date()))

    @unittest.skipUnless(HAS_XGBOOST, "xgboost not installed")
    def test_train_predict_persist_walk_forward_and_treeshap(self):
        first = self.engine.train("TCS.NS")
        self.assertGreater(first.holdout_count, 30)
        self.assertTrue(np.isfinite(first.forecast_return_pct))
        self.assertGreater(first.last_close, 0)
        self.assertEqual(first.horizon_sessions, 5)
        self.assertGreater(first.backtest["decisions"], 0)
        self.assertGreaterEqual(first.walk_forward.get("folds", 0), 2)
        self.assertGreater(len(first.top_drivers), 0)
        loaded = ForecastEngine(self.store, Path(self.tmp.name) / "models").predict("TCS.NS")
        self.assertAlmostEqual(first.predicted_close, loaded.predicted_close)
        self.assertFalse(first.is_stale)

    def test_missing_model_fails(self):
        with self.assertRaises(ForecastError):
            self.engine.predict("TCS.NS")


class TestSignals(TestCase):
    def forecast(self, **kwargs):
        d = dict(
            symbol="TCS.NS",
            as_of="2026-11-23",
            last_close=100.0,
            forecast_return_pct=4.0,
            predicted_close=104.0,
            horizon_sessions=5,
            holdout_count=42,
            holdout_mae_pct=1.0,
            baseline_mae_pct=2.0,
            directional_accuracy_pct=56.0,
            backtest={},
            trained_at="2026-11-23",
            samples=350,
            is_stale=False,
            validation_beats_baseline=True,
            walk_forward={"folds": 3, "mae_pct": 1.1, "naive_mae_pct": 1.8},
        )
        d.update(kwargs)
        return Forecast(**d)

    def test_buy_candidate_only_with_validation(self):
        self.assertEqual(create_signal(self.forecast()).action, "BUY CANDIDATE")
        self.assertEqual(create_signal(self.forecast(validation_beats_baseline=False)).action, "NO TRADE")
        self.assertEqual(create_signal(self.forecast(is_stale=True)).action, "NO TRADE")
        self.assertEqual(
            create_signal(self.forecast(walk_forward={"folds": 3, "mae_pct": 2.5, "naive_mae_pct": 1.8})).action,
            "NO TRADE",
        )
        self.assertEqual(create_signal(self.forecast(forecast_return_pct=-4)).action, "AVOID / REVIEW EXIT")


class TestPaperTrading(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.store = MarketStore(Path(self.tmp.name) / "prices.db")
        self.store.save(
            "TCS.NS",
            pd.DataFrame(
                {"Open": [100], "Close": [100]},
                index=pd.to_datetime([datetime.now(ZoneInfo("Asia/Kolkata")).date()]),
            ),
        )
        self.ledger = PaperLedger(self.store, Path(self.tmp.name) / "paper.db")

    def tearDown(self):
        self.tmp.cleanup()

    def test_buy_sell_persistence_and_no_shorts(self):
        self.assertAlmostEqual(self.ledger.snapshot()["cash"], STARTING_CASH)
        self.ledger.trade("TCS.NS", "BUY", 2)
        self.assertEqual(self.ledger.snapshot()["holdings"][0]["quantity"], 2)
        reopened = PaperLedger(self.store, Path(self.tmp.name) / "paper.db")
        self.assertEqual(reopened.snapshot()["holdings"][0]["quantity"], 2)
        with self.assertRaises(PaperTradeError):
            reopened.trade("TCS.NS", "SELL", 3)
        reopened.trade("TCS.NS", "SELL", 2)
        self.assertEqual(reopened.snapshot()["holdings"], [])
        self.assertLess(reopened.snapshot()["cash"], STARTING_CASH)

    def test_duplicate_auto_paper_order_blocked(self):
        self.ledger.trade("TCS.NS", "BUY", 1, "auto", signal_key="same-key")
        with self.assertRaises(PaperTradeError):
            self.ledger.trade("TCS.NS", "BUY", 1, "auto", signal_key="same-key")
        self.assertEqual(len(self.ledger.orders()), 1)

    def test_risk_limits_concentration_and_reset(self):
        with self.assertRaises(PaperTradeError):
            self.ledger.trade("TCS.NS", "BUY", 250)
        with self.assertRaises(PaperTradeError):
            self.ledger.trade("TCS.NS", "BUY", 0)
        self.ledger.trade("TCS.NS", "BUY", 180)
        with self.assertRaisesRegex(PaperTradeError, "concentration"):
            self.ledger.trade("TCS.NS", "BUY", 180)
        self.ledger.reset()
        self.assertAlmostEqual(self.ledger.snapshot()["cash"], STARTING_CASH)
        self.assertTrue(self.ledger.orders().empty)


class TestRegressionFixes(TestCase):
    def test_numeric_bse_and_short_aliases(self):
        self.assertEqual(extract_symbols("Price of 500325.BO vs LT"), ["500325.BO", "LT.NS"])

    def test_invalid_calendar_date_fails_closed(self):
        tf = parse_time("What was TCS close on 2024-02-31?")
        self.assertEqual(tf.exact, "2024-02-31")
        self.assertIn("invalid calendar date", tf.label)
        with TemporaryDirectory() as tmp:
            store = MarketStore(Path(tmp) / "m.db")

            class ForbiddenRag:
                def retrieve(self, *args, **kwargs):
                    raise AssertionError("Invalid exact date must not invoke RAG")

            ans = answer_question("TCS closing price on 2024-02-31", store, ForbiddenRag(), "TCS.NS")
            self.assertIn("No cached trading records", ans.text)
            self.assertEqual(ans.route, "exact_numeric")


class FakeKite:
    VARIETY_REGULAR = "regular"
    PRODUCT_CNC = "CNC"
    ORDER_TYPE_LIMIT = "LIMIT"
    VALIDITY_DAY = "DAY"

    def __init__(self):
        self.orders = []

    def quote(self, keys):
        return {keys[0]: {"timestamp": datetime.now(ZoneInfo("Asia/Kolkata")), "last_price": 100.0}}

    def margins(self):
        return {"equity": {"available": {"live_balance": 20000.0}}}

    def holdings(self):
        return [{"tradingsymbol": "TCS", "exchange": "NSE", "quantity": 10}]

    def place_order(self, **kwargs):
        self.orders.append(kwargs)
        return "test-broker-ack"


class TestLiveSafety(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.env = patch.dict(
            os.environ,
            {"LIVE_TRADING_ENABLED": "true", "KITE_COMPLIANCE_ACK": "true"},
        )
        self.env.start()
        self.market = patch("broker_api._market_open", return_value=True)
        self.market.start()
        self.fake = FakeKite()
        self.broker = KiteBroker(Path(self.tmp.name) / "audit.db", kite=self.fake)

    def tearDown(self):
        self.market.stop()
        self.env.stop()
        self.tmp.cleanup()

    def test_orders_never_send_without_manual_confirmation(self):
        pre = self.broker.preview("TCS.NS", "BUY", 1, 100.0)
        self.assertEqual(len(self.fake.orders), 0)
        key = uuid4().hex
        with self.assertRaises(LiveTradeError):
            self.broker.submit_after_human_confirmation(pre, key, "", False)
        self.assertEqual(len(self.fake.orders), 0)
        out = self.broker.submit_after_human_confirmation(pre, key, "LIVE BUY TCS.NS 1", True)
        self.assertEqual(out["state"], "SUBMITTED")
        self.assertEqual(self.fake.orders[0]["order_type"], "LIMIT")
        self.assertEqual(self.fake.orders[0]["product"], "CNC")
        with self.assertRaises(LiveTradeError):
            self.broker.submit_after_human_confirmation(pre, key, "LIVE BUY TCS.NS 1", True)
        self.assertEqual(len(self.fake.orders), 1)

    def test_price_and_cap_restrictions(self):
        with self.assertRaises(LiveTradeError):
            self.broker.preview("TCS.NS", "BUY", 1, 110.0)
        with self.assertRaises(LiveTradeError):
            self.broker.preview("TCS.NS", "BUY", 6, 100.0)
        with self.assertRaises(LiveTradeError):
            self.broker.preview("^NSEI", "BUY", 1, 100.0)
        self.assertFalse(self.fake.orders)

    def test_disable_broker_requires_two_flags(self):
        with patch.dict(os.environ, {"LIVE_TRADING_ENABLED": "false"}):
            self.assertFalse(enabled())
            with self.assertRaises(LiveTradeError):
                KiteBroker(Path(self.tmp.name) / "other.db", kite=self.fake)

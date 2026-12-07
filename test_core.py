"""Offline tests using synthetic numbers only. No external servers are called."""
import os
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from market_data import MarketStore, apply_split_adjustment
from qa import TimeFilter, answer_question, numeric_evidence, parse_time, summarize_frame
from rag import RagIndex
from symbols import extract_symbols, normalize_symbol, parse_symbol_list


class TestTicker(unittest.TestCase):
    def test_exchange(self):
        self.assertEqual(normalize_symbol("TCS"), "TCS.NS")
        self.assertEqual(normalize_symbol("INFY", "BSE"), "INFY.BO")
        self.assertEqual(normalize_symbol("HDFCBANK.BO"), "HDFCBANK.BO")
        self.assertEqual(normalize_symbol("NIFTY BANK"), "^NSEBANK")
        self.assertEqual(normalize_symbol("ABC", "BSE"), "ABC.BO")
        self.assertEqual(normalize_symbol("ETERNAL"), "ETERNAL.NS")

    def test_extract(self):
        self.assertEqual(extract_symbols("Compare TCS vs Infosys in 2024"), ["TCS.NS", "INFY.NS"])
        self.assertEqual(extract_symbols("What was NIFTY IT performance?"), ["^CNXIT"])
        self.assertEqual(extract_symbols("Price of HDFCBANK.BO"), ["HDFCBANK.BO"])
        self.assertEqual(extract_symbols("Compare 500325.BO and LT"), ["500325.BO", "LT.NS"])

    def test_time(self):
        self.assertEqual(parse_time("What was TCS close on 2024-01-15").exact, "2024-01-15")
        self.assertEqual(parse_time("TCS in January 2024").start, "2024-01-01")
        self.assertEqual(parse_time("TCS in 2020").end, "2020-12-31")
        self.assertEqual(parse_time("price on 15 January 2020").exact, "2020-01-15")


class TestSQLite(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = MarketStore(os.path.join(self.temp.name, "test.sqlite3"))
        idx = pd.to_datetime(["2024-01-15", "2024-01-16", "2024-01-17"])
        a = pd.DataFrame(
            {
                "Open": [99, 105, 110],
                "High": [105, 115, 125],
                "Low": [98, 104, 108],
                "Close": [100, 110, 120],
                "Adj Close": [99, 109, 119],
                "Volume": [1000, 2000, 3000],
            },
            index=idx,
        )
        b = a.copy()
        b["Close"] = [200, 220, 220]
        self.store.save("TCS.NS", a)
        self.store.save("INFY.NS", b)

    def tearDown(self):
        self.temp.cleanup()

    def test_latest_prices_batch_query(self):
        latest = self.store.get_latest_prices(["TCS.NS", "INFY.NS"])
        self.assertEqual(latest["TCS.NS"], (120.0, "2024-01-17"))
        self.assertEqual(latest["INFY.NS"], (220.0, "2024-01-17"))

    def test_split_adjustment_eliminates_artificial_crash(self):
        # Simulate a 1:2 stock split between day 1 and day 2 where adj_close stays smooth.
        df = pd.DataFrame(
            {
                "trade_date": ["2024-01-01", "2024-01-02"],
                "open": [200.0, 100.0],
                "high": [204.0, 102.0],
                "low": [196.0, 98.0],
                "close": [200.0, 100.0],
                "adj_close": [100.0, 100.0],
                "volume": [1000, 2000],
            }
        )
        adj = apply_split_adjustment(df)
        self.assertAlmostEqual(float(adj["close"].iloc[0]), 100.0)
        self.assertAlmostEqual(float(adj["close"].iloc[1]), 100.0)
        self.assertAlmostEqual(float(adj["high"].iloc[0]), 102.0)

    def test_exact_price(self):
        subset = self.store.get("TCS.NS", "2024-01-15", "2024-01-15")
        result = summarize_frame("TCS.NS", subset, TimeFilter(exact="2024-01-15"))
        self.assertIn("Close 100.00", result)
        self.assertIn("2024-01-15", result)

    def test_comparison(self):
        result = numeric_evidence(self.store, ["TCS.NS", "INFY.NS"], TimeFilter(), True)
        self.assertIn("+20.00%", result)
        self.assertIn("+10.00%", result)
        self.assertIn("+10.00 percentage points", result)

    def test_exact_missing(self):
        msg = numeric_evidence(
            self.store,
            ["TCS.NS"],
            TimeFilter("2024-01-14", "2024-01-14", "2024-01-14", "on 2024-01-14"),
            False,
        )
        self.assertIn("No cached trading records", msg)

    def test_exact_qa_does_not_call_llm(self):
        class FakeRag:
            def retrieve(self, *args, **kwargs):
                raise AssertionError("Exact price must not use semantic retrieval")

        with patch("qa.chat_with_llm", side_effect=AssertionError("LLM should not run")):
            result = answer_question(
                "What was TCS closing price on 2024-01-15?",
                self.store,
                FakeRag(),
                "TCS.NS",
            )
        self.assertIn("Close 100.00", result.text)
        self.assertEqual(result.sources, [])
        self.assertEqual(result.route, "exact_numeric")

    def test_future_forecast_boundary(self):
        class FakeRag:
            def retrieve(self, *args, **kwargs):
                raise AssertionError("Prediction must not call RAG")

        result = answer_question("Predict TCS tomorrow", self.store, FakeRag(), "TCS.NS")
        self.assertIn("No model for TCS.NS", result.text)
        self.assertIn("No trade is executed from chat", result.text)
        self.assertEqual(result.route, "xgboost_forecast")

    def test_upsert_not_duplicate(self):
        frame = pd.DataFrame({"Close": [123.0]}, index=pd.to_datetime(["2024-01-15"]))
        self.store.save("TCS.NS", frame)
        self.assertEqual(len(self.store.get("TCS.NS")), 3)
        self.assertEqual(float(self.store.get("TCS.NS").iloc[0]["close"]), 123.0)


class TestChunking(unittest.TestCase):
    def test_chunks(self):
        result = RagIndex.split_text("A " * 1500, chunk_size=200, overlap=20)
        self.assertGreater(len(result), 3)
        self.assertTrue(all(0 < len(x) <= 200 for x in result))


class TestMultiCompany(unittest.TestCase):
    def test_multi_ticker_parser(self):
        result = parse_symbol_list("TCS, INFY; RELIANCE\nHDFC Bank, TCS")
        self.assertEqual(result, ["TCS.NS", "INFY.NS", "RELIANCE.NS", "HDFCBANK.NS"])
        self.assertEqual(parse_symbol_list(["TCS", "INFY"], "BSE"), ["TCS.BO", "INFY.BO"])

    def test_many_named_tickers_in_one_question(self):
        found = extract_symbols("Compare TCS, Infosys, Reliance, Wipro and HDFC Bank")
        self.assertEqual(found, ["TCS.NS", "INFY.NS", "RELIANCE.NS", "WIPRO.NS", "HDFCBANK.NS"])

    def test_batch_limit(self):
        with self.assertRaises(ValueError):
            parse_symbol_list("TCS, INFY, RELIANCE", limit=2)

    def test_multi_comparison_three_companies(self):
        with tempfile.TemporaryDirectory() as folder:
            store = MarketStore(os.path.join(folder, "multi.sqlite3"))
            days = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"])
            for symbol, numbers in {
                "TCS.NS": [100, 105, 110],
                "INFY.NS": [200, 205, 240],
                "RELIANCE.NS": [300, 305, 297],
            }.items():
                store.save(symbol, pd.DataFrame({"Close": numbers}, index=days))
            output = numeric_evidence(
                store, ["TCS.NS", "INFY.NS", "RELIANCE.NS"], TimeFilter(), True
            )
            self.assertIn("TCS.NS", output)
            self.assertIn("INFY.NS", output)
            self.assertIn("RELIANCE.NS", output)
            self.assertIn("+20.00%", output)
            self.assertIn("Highest observed close-price change in this group: INFY.NS", output)

    def test_exact_date_multiple_companies(self):
        with tempfile.TemporaryDirectory() as folder:
            store = MarketStore(os.path.join(folder, "multi.sqlite3"))
            dates = pd.to_datetime(["2025-01-02"])
            store.save("TCS.NS", pd.DataFrame({"Close": [100]}, index=dates))
            store.save("INFY.NS", pd.DataFrame({"Close": [200]}, index=dates))
            t = TimeFilter("2025-01-02", "2025-01-02", "2025-01-02", "on 2025-01-02")
            output = numeric_evidence(store, ["TCS.NS", "INFY.NS"], t, True)
            self.assertIn("TCS.NS on 2025-01-02", output)
            self.assertIn("INFY.NS on 2025-01-02", output)


if __name__ == "__main__":
    unittest.main()

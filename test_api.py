"""FastAPI REST contract and observability tests (offline)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

HAS_FASTAPI = (
    importlib.util.find_spec("fastapi") is not None
    and importlib.util.find_spec("httpx") is not None
)


@unittest.skipUnless(HAS_FASTAPI, "fastapi and httpx required for API contract tests")
class TestFastAPIContract(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        import api
        from market_data import MarketStore
        from paper_trading import PaperLedger

        self.tmp = TemporaryDirectory()
        store = MarketStore(Path(self.tmp.name) / "api_market.sqlite3")
        days = pd.to_datetime(["2024-01-15", "2024-01-16"])
        store.save(
            "TCS.NS",
            pd.DataFrame(
                {"Open": [100, 102], "High": [105, 106], "Low": [99, 101], "Close": [101, 104], "Volume": [1000, 1200]},
                index=days,
            ),
        )
        self.patches = [
            patch.object(api, "_store", store),
            patch.object(api, "_paper", PaperLedger(store, Path(self.tmp.name) / "api_paper.sqlite3")),
        ]
        for p in self.patches:
            p.start()
        self.client = TestClient(api.app)

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmp.cleanup()

    def test_health_and_observability_headers(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ok")
        self.assertIn("X-Request-ID", res.headers)
        self.assertIn("X-Process-Time-Ms", res.headers)

    def test_prices_and_exact_qa_endpoint(self):
        res = self.client.get("/api/v1/prices/TCS")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["symbol"], "TCS.NS")
        self.assertEqual(res.json()["rows"], 2)

        qa_res = self.client.post("/api/v1/qa", json={"question": "What was TCS close on 2024-01-15?"})
        self.assertEqual(qa_res.status_code, 200)
        body = qa_res.json()
        self.assertEqual(body["route"], "exact_numeric")
        self.assertIn("Close 101.00", body["answer"])


if __name__ == "__main__":
    unittest.main()

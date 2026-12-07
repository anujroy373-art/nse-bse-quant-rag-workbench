"""Reproducible evaluation harness for QA routing, Hybrid RAG retrieval, and ML baselines.

Run offline checks (used in CI):
    python evals/run_benchmarks.py --offline-only

Run live ML benchmarks against cached SQLite histories:
    python evals/run_benchmarks.py --tickers TCS.NS INFY.NS RELIANCE.NS HDFCBANK.NS ICICIBANK.NS
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_data import MarketStore
from qa import answer_question
from rag import RagIndex

SYNTHETIC_CORPUS = [
    ("doc_tcs_fy25", "TCS.NS", "TCS FY25 Annual Report: Operating margin stood at 24.6% with strong deal TCV."),
    ("doc_tcs_div", "TCS.NS", "TCS FY25 Board declared a total dividend of INR 124 per share including special dividend."),
    ("doc_tcs_bfsi", "TCS.NS", "TCS BFSI vertical showed gradual recovery in North America banking clients during FY25."),
    ("doc_infy_fy25", "INFY.NS", "Infosys FY25 cloud and Cobalt revenue growth accelerated in constant currency terms."),
    ("doc_infy_attrition", "INFY.NS", "Infosys LTM IT services attrition moderated to 12.9% in FY25."),
    ("doc_infy_fcf", "INFY.NS", "Infosys free cash flow conversion exceeded 85% of net profit in FY25."),
    ("doc_ril_ebitda", "RELIANCE.NS", "Reliance Jio digital services reported EBITDA margin above 52% driven by ARPU expansion."),
    ("doc_ril_capex", "RELIANCE.NS", "Reliance O2C and new energy capital expenditure plan focuses on solar gigafactories."),
    ("doc_hdfc_nim", "HDFCBANK.NS", "HDFC Bank Q4 net interest margin NIM stabilized at 3.44% on total assets."),
    ("doc_hdfc_npa", "HDFCBANK.NS", "HDFC Bank gross NPA ratio remained resilient at 1.24% with healthy PCR."),
    ("doc_gen_sebi", "GENERAL", "SEBI T+1 settlement cycle mandates equity delivery settlement within one business day."),
]


class _InMemoryCollection:
    def __init__(self, docs: list[tuple[str, str, str]]):
        self.docs = docs

    def count(self) -> int:
        return len(self.docs)

    def _filtered(self, where: dict | None):
        if not where or "symbol" not in where:
            return self.docs
        allowed = set(where["symbol"]["$in"])
        return [d for d in self.docs if d[1] in allowed]

    def get(self, where: dict | None = None, include=None) -> dict:
        subset = self._filtered(where)
        return {
            "ids": [d[0] for d in subset],
            "documents": [d[2] for d in subset],
            "metadatas": [{"symbol": d[1], "source": "golden_corpus"} for d in subset],
        }

    def query(self, query_embeddings, n_results: int, where: dict | None = None, include=None) -> dict:
        # Deliberately uninformative constant dense vector so hybrid BM25 + RRF is stress-tested.
        subset = self._filtered(where)[:n_results]
        return {
            "ids": [[d[0] for d in subset]],
            "documents": [[d[2] for d in subset]],
            "metadatas": [[{"symbol": d[1], "source": "golden_corpus"} for d in subset]],
            "distances": [[0.5 for _ in subset]],
        }


def run_offline_eval() -> dict:
    golden = json.loads((ROOT / "evals" / "golden_qa.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        store = MarketStore(Path(tmp) / "eval.sqlite3")
        idx = pd.to_datetime(["2024-01-15", "2024-01-16", "2024-01-17"])
        base = pd.DataFrame(
            {"Open": [100, 102, 104], "High": [105, 106, 108], "Low": [99, 101, 103],
             "Close": [101, 103, 107], "Adj Close": [101, 103, 107], "Volume": [1000, 1200, 1500]},
            index=idx,
        )
        for sym in ["TCS.NS", "INFY.NS", "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS",
                    "SBIN.NS", "LT.NS", "ETERNAL.NS", "500325.BO", "^NSEI", "^NSEBANK"]:
            store.save(sym, base)

        rag = RagIndex.__new__(RagIndex)
        rag.ollama = type("StubEmbed", (), {"embed": lambda self, xs: [[0.1, 0.2]] * len(xs)})()
        rag.collection = _InMemoryCollection(SYNTHETIC_CORPUS)

        route_correct = 0
        symbol_correct = 0
        rag_cases = 0
        hits_at_5 = 0
        mrr_sum = 0.0
        latencies_ms: list[float] = []

        with patch("qa.chat_with_llm", return_value="Stub grounded response [S1]."):
            for item in golden:
                t0 = time.perf_counter()
                ans = answer_question(item["question"], store, rag, "TCS.NS")
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                if ans.route == item["expected_route"]:
                    route_correct += 1
                if ans.symbols == item["expected_symbols"]:
                    symbol_correct += 1
                expected_doc = item.get("expected_doc_id")
                if expected_doc:
                    rag_cases += 1
                    hit_ids = [s["id"] for s in ans.sources]
                    if expected_doc in hit_ids:
                        hits_at_5 += 1
                        rank = hit_ids.index(expected_doc) + 1
                        mrr_sum += 1.0 / rank

        return {
            "total_queries": len(golden),
            "route_accuracy_pct": round(100.0 * route_correct / len(golden), 2),
            "symbol_accuracy_pct": round(100.0 * symbol_correct / len(golden), 2),
            "rag_queries": rag_cases,
            "hybrid_hit_at_5_pct": round(100.0 * hits_at_5 / max(1, rag_cases), 2),
            "hybrid_mrr": round(mrr_sum / max(1, rag_cases), 4),
            "p50_latency_ms": round(float(np.percentile(latencies_ms, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        }


def run_ml_eval(tickers: list[str], epochs: int = 20) -> list[dict]:
    from forecast_engine import ForecastEngine, ForecastError
    from transformer_engine import TransformerEngine, TransformerError

    store = MarketStore()
    xgb_engine = ForecastEngine(store)
    tf_engine = TransformerEngine(store)
    rows = []
    for sym in tickers:
        entry = {"symbol": sym}
        try:
            f = xgb_engine.train(sym)
            entry.update({
                "xgb_holdout_mae_pct": f.holdout_mae_pct,
                "xgb_naive_mae_pct": f.baseline_mae_pct,
                "xgb_wf_mae_pct": (f.walk_forward or {}).get("mae_pct"),
            })
        except ForecastError as exc:
            entry["xgb_error"] = str(exc)
        try:
            tf = tf_engine.train(sym, epochs=epochs, lookback=30, horizon=5)
            entry.update({
                "tf_mae_inr": round(float(tf.model_metrics["MAE"]), 2),
                "tf_naive_mae_inr": round(float(tf.naive_metrics["MAE"]), 2),
                "tf_beats_naive": tf.beats_naive,
            })
        except TransformerError as exc:
            entry["tf_error"] = str(exc)
        rows.append(entry)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run QA/RAG and ML benchmarks")
    parser.add_argument("--offline-only", action="store_true", help="Run offline routing and Hybrid RAG evaluation only")
    parser.add_argument("--tickers", nargs="*", default=[], help="Cached tickers to benchmark ML models on")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    offline = run_offline_eval()
    print(json.dumps({"offline_eval": offline}, indent=2))
    if offline["route_accuracy_pct"] < 100.0 or offline["symbol_accuracy_pct"] < 100.0 or offline["hybrid_hit_at_5_pct"] < 100.0:
        sys.exit(1)

    if not args.offline_only and args.tickers:
        ml_results = run_ml_eval(args.tickers, epochs=args.epochs)
        print(json.dumps({"ml_benchmarks": ml_results}, indent=2))


if __name__ == "__main__":
    main()

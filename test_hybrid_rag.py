"""Offline tests for table-preserving chunking, BM25, RRF fusion, and distance cutoffs."""
from __future__ import annotations

import unittest

from rag import RagIndex, bm25_rank, reciprocal_rank_fusion


class TestHybridRag(unittest.TestCase):
    def test_split_text_preserves_table_newlines(self):
        table_text = (
            "FY25 Financial Highlights\n"
            "Metric | FY24 | FY25\n"
            "Revenue (INR Cr) | 240,893 | 255,324\n"
            "Operating Margin | 24.6% | 24.3%\n"
        )
        chunks = RagIndex.split_text(table_text, chunk_size=300, overlap=30)
        self.assertEqual(len(chunks), 1)
        self.assertIn("\n", chunks[0])
        self.assertIn("Revenue (INR Cr) | 240,893 | 255,324", chunks[0])

    def test_bm25_ranks_exact_financial_tokens_first(self):
        docs = [
            {"id": "d1", "text": "General market commentary on IT sector demand.", "meta": {}},
            {"id": "d2", "text": "FY25 EBITDA margin for 500325.BO reached 52.4%.", "meta": {}},
            {"id": "d3", "text": "Macro inflation outlook and RBI repo rate notes.", "meta": {}},
        ]
        ranked = bm25_rank("What was FY25 EBITDA margin for 500325.BO?", docs)
        self.assertTrue(ranked)
        self.assertEqual(ranked[0][0], "d2")

    def test_rrf_merges_dense_and_lexical_hits(self):
        lookup = {
            "d1": {"id": "d1", "text": "doc one", "meta": {}, "distance": 0.2},
            "d2": {"id": "d2", "text": "doc two", "meta": {}, "distance": 0.4},
            "d3": {"id": "d3", "text": "doc three", "meta": {}, "distance": None},
        }
        dense = [lookup["d1"], lookup["d2"]]
        lexical = [("d2", 4.5), ("d3", 2.1)]
        fused = reciprocal_rank_fusion(dense, lexical, lookup, top_k=3)
        # d2 ranks #2 in dense and #1 in lexical, giving it the highest combined RRF score.
        self.assertEqual(fused[0]["id"], "d2")
        self.assertEqual({item["id"] for item in fused}, {"d1", "d2", "d3"})

    def test_retrieve_enforces_symbol_filter_and_distance_cutoff(self):
        class StubCollection:
            def count(self):
                return 2

            def query(self, **kwargs):
                self.last_query = kwargs
                return {
                    "ids": [["far_doc", "good_doc"]],
                    "documents": [["unrelated fluff", "TCS revenue rose in FY25"]],
                    "metadatas": [[{"symbol": "TCS.NS"}, {"symbol": "TCS.NS"}]],
                    "distances": [[1.85, 0.25]],
                }

            def get(self, **kwargs):
                return {
                    "ids": ["far_doc", "good_doc"],
                    "documents": ["unrelated fluff", "TCS revenue rose in FY25"],
                    "metadatas": [{"symbol": "TCS.NS"}, {"symbol": "TCS.NS"}],
                }

        rag = RagIndex.__new__(RagIndex)
        rag.ollama = type("StubEmbed", (), {"embed": lambda self, xs: [[1.0, 0.0]]})()
        rag.collection = StubCollection()
        hits = rag.retrieve("TCS FY25 revenue", ["TCS.NS", "INFY.NS"], k=5, max_distance=1.0)
        self.assertEqual(rag.collection.last_query["where"], {"symbol": {"$in": ["TCS.NS", "INFY.NS", "GENERAL"]}})
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["id"], "good_doc")


if __name__ == "__main__":
    unittest.main()

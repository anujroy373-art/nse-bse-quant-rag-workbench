"""Hybrid RAG index combining ChromaDB dense vectors with BM25 and Reciprocal Rank Fusion."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from io import BytesIO
import logging
import math
from pathlib import Path
import re

import pandas as pd

from config import settings
from market_data import MarketStore
from providers import Ollama

logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)?")
DEFAULT_RRF_K = 60
MAX_PDF_PAGES = 250
MAX_DOC_CHUNKS = 600


def tokenize(text: str) -> list[str]:
    """Lowercase financial-aware tokenizer preserving ticker/fiscal tokens like fy25 or 500325.bo."""
    return TOKEN_RE.findall(text.lower())


def bm25_rank(
    query: str,
    documents: list[dict],
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[str, float]]:
    """Pure-Python BM25Okapi lexical scorer over candidate document dicts."""
    q_terms = tokenize(query)
    if not q_terms or not documents:
        return []

    tokenized_docs = [(doc["id"], tokenize(doc["text"])) for doc in documents]
    n_docs = len(tokenized_docs)
    avg_dl = sum(len(toks) for _, toks in tokenized_docs) / max(1, n_docs)

    doc_freq: Counter[str] = Counter()
    term_freqs: list[tuple[str, int, Counter[str]]] = []
    for doc_id, toks in tokenized_docs:
        tf = Counter(toks)
        term_freqs.append((doc_id, len(toks), tf))
        for term in tf:
            doc_freq[term] += 1

    scored: list[tuple[str, float]] = []
    for doc_id, dl, tf in term_freqs:
        score = 0.0
        for term in q_terms:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            df = doc_freq[term]
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(1e-9, avg_dl)))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        if score > 0.0:
            scored.append((doc_id, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def reciprocal_rank_fusion(
    dense_hits: list[dict],
    lexical_ranking: list[tuple[str, float]],
    doc_lookup: dict[str, dict],
    top_k: int = 5,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[dict]:
    """Merge dense semantic hits and BM25 lexical rankings using Reciprocal Rank Fusion."""
    rrf_scores: dict[str, float] = {}
    for rank, hit in enumerate(dense_hits, start=1):
        doc_id = hit["id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))
    for rank, (doc_id, _bm25) in enumerate(lexical_ranking, start=1):
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

    ranked_ids = sorted(rrf_scores, key=lambda doc_id: rrf_scores[doc_id], reverse=True)[:top_k]
    merged: list[dict] = []
    for doc_id in ranked_ids:
        base = dict(doc_lookup[doc_id])
        base["rrf_score"] = round(rrf_scores[doc_id], 6)
        merged.append(base)
    return merged


class RagIndex:
    def __init__(self, chroma_path: str | Path | None = None, ollama: Ollama | None = None):
        import chromadb

        self.ollama = ollama or Ollama()
        directory = str(chroma_path or (settings.data_dir / "chroma"))
        self.client = chromadb.PersistentClient(path=directory)
        fingerprint = sha256(self.ollama.embed_model.encode()).hexdigest()[:10]
        self.collection = self.client.get_or_create_collection(
            name=f"market_evidence_{fingerprint}",
            metadata={"hnsw:space": "cosine"},
        )

    def _upsert(self, docs: list[tuple[str, str, dict]]) -> int:
        for start in range(0, len(docs), 12):
            batch = docs[start : start + 12]
            vectors = self.ollama.embed([d[1] for d in batch])
            self.collection.upsert(
                ids=[d[0] for d in batch],
                documents=[d[1] for d in batch],
                metadatas=[d[2] for d in batch],
                embeddings=vectors,
            )
        return len(docs)

    def index_prices(self, store: MarketStore, symbol: str) -> int:
        """Embed factual monthly OHLCV summaries rather than every raw tick."""
        frame = store.get(symbol)
        if frame.empty:
            return 0
        frame["trade_date"] = pd.to_datetime(frame["trade_date"])
        frame["month"] = frame["trade_date"].dt.to_period("M").astype(str)
        docs = []
        for month, sub in frame.groupby("month", sort=True):
            first, last = sub.iloc[0], sub.iloc[-1]
            first_close, last_close = float(first["close"]), float(last["close"])
            change = ((last_close / first_close - 1) * 100) if first_close else 0.0
            high = sub["high"].max()
            low = sub["low"].min()
            high_label = "not supplied" if pd.isna(high) else f"{float(high):.2f}"
            low_label = "not supplied" if pd.isna(low) else f"{float(low):.2f}"
            summary = (
                f"Yahoo Finance daily historical market summary for {symbol}, {month}. "
                f"Observed trading dates: {first['trade_date'].date()} through {last['trade_date'].date()}, "
                f"{len(sub)} sessions. First recorded close {first_close:.2f}; "
                f"last recorded close {last_close:.2f}; change between those closes {change:+.2f}%. "
                f"Highest recorded daily High {high_label}; lowest recorded daily Low {low_label}. "
                f"Total reported volume {int(sub['volume'].fillna(0).sum())}. "
                "These are historical data, not a prediction or a real-time quote."
            )
            doc_id = "month_" + sha256(f"{symbol}:{month}".encode()).hexdigest()[:26]
            docs.append(
                (
                    doc_id,
                    summary,
                    {
                        "symbol": symbol,
                        "kind": "market_month",
                        "source": "Yahoo Finance via yfinance",
                        "period": month,
                    },
                )
            )
        indexed = self._upsert(docs)
        existing = self.collection.get(
            where={"$and": [{"symbol": symbol}, {"kind": "market_month"}]}
        )
        current_ids = {doc_id for doc_id, _, _ in docs}
        stale_ids = [doc_id for doc_id in existing["ids"] if doc_id not in current_ids]
        if stale_ids:
            self.collection.delete(ids=stale_ids)
        return indexed

    @staticmethod
    def split_text(text: str, chunk_size: int = 950, overlap: int = 160) -> list[str]:
        """Paragraph- and table-preserving recursive text chunker.

        Preserves line breaks so financial tables and section headings remain readable,
        collapsing only horizontal whitespace runs while respecting chunk_size bounds.
        """
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        lines = [re.sub(r"[ \t]+", " ", line).strip() for line in normalized.split("\n")]
        cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        if not cleaned:
            return []

        chunks: list[str] = []
        at = 0
        n = len(cleaned)
        while at < n:
            end = min(at + chunk_size, n)
            if end < n:
                min_cut = at + max(100, chunk_size // 2)
                cut = cleaned.rfind("\n\n", min_cut, end)
                if cut <= at:
                    cut = cleaned.rfind("\n", min_cut, end)
                if cut <= at:
                    cut = cleaned.rfind(" ", min_cut, end)
                if cut > at:
                    end = cut
            piece = cleaned[at:end].strip()
            if piece:
                chunks.append(piece)
            if end >= n:
                break
            at = max(at + 1, end - overlap)
        return chunks

    def index_document(self, filename: str, raw: bytes, symbol: str = "GENERAL") -> int:
        if len(raw) > 15 * 1024 * 1024:
            raise ValueError("Upload a document of at most 15 MB.")
        ext = Path(filename).suffix.lower()
        if ext == ".pdf":
            from pypdf import PdfReader

            pdf = PdfReader(BytesIO(raw))
            if len(pdf.pages) > MAX_PDF_PAGES:
                raise ValueError(f"Please upload PDF files of at most {MAX_PDF_PAGES} pages.")
            text = "\n\n".join((page.extract_text() or "") for page in pdf.pages)
        elif ext in {".txt", ".md"}:
            text = raw.decode("utf-8-sig", errors="replace")
        else:
            raise ValueError("Supported formats are PDF, TXT and MD.")
        chunks = self.split_text(text)
        if not chunks:
            raise ValueError("No selectable text found. Scanned PDFs require OCR before ingestion.")
        if len(chunks) > MAX_DOC_CHUNKS:
            raise ValueError(f"Document exceeds {MAX_DOC_CHUNKS} chunks. Upload a shorter excerpt.")
        fingerprint = sha256(raw).hexdigest()[:16]
        source = Path(filename).name[:120]
        docs = [
            (
                f"doc_{fingerprint}_{symbol}_{i}",
                chunk,
                {"symbol": symbol, "kind": "file", "source": source, "chunk": i + 1},
            )
            for i, chunk in enumerate(chunks)
        ]
        return self._upsert(docs)

    def retrieve(
        self,
        question: str,
        symbols: list[str] | None = None,
        k: int = 5,
        max_distance: float | None = 1.15,
        use_hybrid: bool = True,
    ) -> list[dict]:
        """Retrieve relevant passages via ChromaDB dense search + BM25 RRF fusion."""
        count = self.collection.count()
        if count == 0:
            return []

        candidate_k = min(max(k * 3, 12), count)
        where_clause: dict | None = None
        if symbols:
            allowed = list(dict.fromkeys([*symbols, "GENERAL"]))
            where_clause = {"symbol": {"$in": allowed}}

        kwargs: dict = {
            "query_embeddings": self.ollama.embed([question]),
            "n_results": candidate_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_clause is not None:
            kwargs["where"] = where_clause

        try:
            result = self.collection.query(**kwargs)
        except Exception as exc:
            raise RuntimeError(f"Chroma retrieval failed: {exc}") from exc

        dense_hits: list[dict] = []
        doc_lookup: dict[str, dict] = {}
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]

        for i, doc in enumerate(docs):
            dist = float(dists[i]) if i < len(dists) and dists[i] is not None else None
            entry = {
                "id": ids[i],
                "text": doc,
                "meta": metas[i] or {},
                "distance": dist,
            }
            doc_lookup[entry["id"]] = entry
            if max_distance is None or dist is None or dist <= max_distance:
                dense_hits.append(entry)

        # Pull scoped corpus for BM25 lexical scoring if collection supports .get()
        lexical_candidates: list[dict] = list(doc_lookup.values())
        if use_hybrid and hasattr(self.collection, "get"):
            try:
                scoped = (
                    self.collection.get(where=where_clause, include=["documents", "metadatas"])
                    if where_clause is not None
                    else self.collection.get(include=["documents", "metadatas"])
                )
                s_ids = scoped.get("ids", [])
                s_docs = scoped.get("documents", [])
                s_metas = scoped.get("metadatas", [])
                for doc_id, doc_text, meta in zip(s_ids, s_docs, s_metas):
                    if doc_id not in doc_lookup:
                        doc_lookup[doc_id] = {
                            "id": doc_id,
                            "text": doc_text,
                            "meta": meta or {},
                            "distance": None,
                        }
                lexical_candidates = [doc_lookup[doc_id] for doc_id in s_ids if doc_id in doc_lookup]
            except Exception as exc:
                logger.debug("BM25 full-scope fetch fallback to dense candidates: %s", exc)

        if not use_hybrid:
            return dense_hits[:k]

        lexical_ranking = bm25_rank(question, lexical_candidates)
        if not dense_hits and not lexical_ranking:
            return []
        return reciprocal_rank_fusion(dense_hits, lexical_ranking, doc_lookup, top_k=k)

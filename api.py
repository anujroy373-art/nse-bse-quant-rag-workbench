"""Decoupled FastAPI v1 REST service for market data, Hybrid RAG Q&A, ML forecasts, and paper trading.

Run locally:
    python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload
"""
from __future__ import annotations

from dataclasses import asdict
import logging
import time
from typing import Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from config import configure_logging, settings
from forecast_engine import ForecastEngine, ForecastError, artifact_paths
from market_data import MarketStore
from paper_trading import PaperLedger, PaperTradeError
from providers import Ollama
from qa import answer_question
from rag import RagIndex
from recommendation_engine import create_signal
from symbols import normalize_symbol
from transformer_engine import TransformerEngine, TransformerError

configure_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="NSE/BSE Quant & Hybrid RAG API",
    version="2.0.0",
    description=(
        "Deterministic SQLite market-data lookups, Hybrid BM25 + ChromaDB RAG Q&A, "
        "leakage-aware XGBoost (TreeSHAP) and Residual Transformer forecasts, and "
        "risk-capped paper trading."
    ),
)

_store = MarketStore()
_paper = PaperLedger(_store)
_forecast_engine = ForecastEngine(_store)
_transformer_engine = TransformerEngine(_store)
_rag_index: RagIndex | None = None


def get_rag_index() -> RagIndex:
    global _rag_index
    if _rag_index is None:
        _rag_index = RagIndex(ollama=Ollama())
    return _rag_index


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = settings.api_key
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


@app.middleware("http")
async def request_observability_middleware(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid4().hex[:12]
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    logger.info(
        "HTTP %s %s status=%d latency_ms=%.2f request_id=%s",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
        request_id,
    )
    return response


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1000)
    symbols: list[str] = Field(default_factory=list, max_length=8)
    provider: Literal["ollama", "huggingface"] = "ollama"


class PaperOrderRequest(BaseModel):
    symbol: str = Field(..., min_length=2, max_length=32)
    side: Literal["BUY", "SELL"]
    quantity: int = Field(..., ge=1, le=1000)


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "cached_symbols": len(_store.symbols()),
        "llm_provider": settings.llm_provider,
    }


@app.get("/api/v1/symbols", dependencies=[Depends(verify_api_key)])
def list_symbols() -> dict:
    status_df = _store.status()
    return {
        "count": len(status_df),
        "symbols": status_df.to_dict(orient="records"),
    }


@app.get("/api/v1/prices/{symbol}", dependencies=[Depends(verify_api_key)])
def get_prices(
    symbol: str,
    start: str | None = Query(default=None, description="ISO start date YYYY-MM-DD"),
    end: str | None = Query(default=None, description="ISO end date YYYY-MM-DD"),
    limit: int = Query(default=120, ge=1, le=2000),
) -> dict:
    try:
        normalized = normalize_symbol(symbol)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    frame = _store.get(normalized, start=start, end=end)
    if frame.empty:
        raise HTTPException(status_code=404, detail=f"No cached history found for {normalized}.")
    trimmed = frame.tail(limit)
    return {
        "symbol": normalized,
        "rows": len(trimmed),
        "records": trimmed.to_dict(orient="records"),
    }


@app.post("/api/v1/qa", dependencies=[Depends(verify_api_key)])
def ask_question(payload: QuestionRequest) -> dict:
    fallback = payload.symbols or _store.symbols()[:5]
    answer = answer_question(
        payload.question,
        _store,
        get_rag_index(),
        fallback,
        provider=payload.provider,
    )
    return {
        "answer": answer.text,
        "route": answer.route,
        "latency_ms": answer.latency_ms,
        "symbols": answer.symbols,
        "facts": answer.facts,
        "sources": answer.sources,
    }


@app.get("/api/v1/forecasts/xgboost/{symbol}", dependencies=[Depends(verify_api_key)])
def get_xgboost_forecast(symbol: str) -> dict:
    try:
        normalized = normalize_symbol(symbol)
        forecast = _forecast_engine.predict(normalized)
        signal = create_signal(forecast)
    except (ValueError, ForecastError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "forecast": asdict(forecast),
        "signal": asdict(signal),
    }


@app.get("/api/v1/forecasts/transformer/{symbol}", dependencies=[Depends(verify_api_key)])
def get_transformer_forecast(symbol: str) -> dict:
    try:
        normalized = normalize_symbol(symbol)
        forecast = _transformer_engine.predict(normalized)
    except (ValueError, TransformerError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return asdict(forecast)


@app.get("/api/v1/signals", dependencies=[Depends(verify_api_key)])
def list_signals() -> dict:
    signals = []
    for sym in _store.symbols():
        model_path, meta_path = artifact_paths(sym)
        if not (model_path.exists() and meta_path.exists()):
            continue
        try:
            forecast = _forecast_engine.predict(sym)
            signals.append(asdict(create_signal(forecast)))
        except ForecastError:
            continue
    signals.sort(key=lambda item: item["forecast_return_pct"], reverse=True)
    return {"count": len(signals), "signals": signals}


@app.get("/api/v1/paper/portfolio", dependencies=[Depends(verify_api_key)])
def get_paper_portfolio() -> dict:
    return _paper.snapshot()


@app.post("/api/v1/paper/orders", dependencies=[Depends(verify_api_key)])
def submit_paper_order(payload: PaperOrderRequest) -> dict:
    try:
        normalized = normalize_symbol(payload.symbol)
        return _paper.trade(normalized, payload.side, payload.quantity)
    except (ValueError, PaperTradeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

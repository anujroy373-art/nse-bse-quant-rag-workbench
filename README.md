# NSE/BSE Quant Analytics, Hybrid RAG & Forecasting Workbench

![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-v1%20REST%20API-009688.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Residual%20Transformer-ee4c2c.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Walk--Forward%20%2B%20TreeSHAP-green.svg)

A local-first Indian equities (NSE/BSE) analytics platform combining a **deterministic SQLite WAL market-data store**, **Hybrid BM25 + ChromaDB RRF document RAG**, **leakage-aware ML forecasting (XGBoost with native TreeSHAP + Stationary Residual PyTorch Transformer)**, a **FastAPI v1 REST layer**, a **transactional paper trading ledger**, and a **fail-closed Zerodha Kite Connect execution gateway**.

---

## Problem Statement & Objectives

Retail and prototype AI finance tools frequently fail in two ways: language models hallucinate historical stock quotes and arithmetic, while unvalidated ML price predictors suffer from lookahead leakage, unadjusted stock-split crashes, and naive benchmark omission. This platform addresses both failure modes through:

1. **Deterministic Numeric Routing:** Bypassing the LLM entirely for exact-date OHLCV lookups, aligned multi-stock comparisons, and trained ML forecasts.
2. **Hybrid Financial Document Retrieval:** Pairing ChromaDB semantic embeddings with exact lexical BM25 scoring via Reciprocal Rank Fusion (RRF) and table-preserving chunking.
3. **Leakage-Free Forecasting & Explainability:** Enforcing split-adjusted OHLCV, purged chronological holdouts, expanding walk-forward CV, native TreeSHAP attribution, and strict >=2% MAE outperformance gates over naive persistence baselines.
4. **Fintech Execution Safety:** Enforcing atomic SQLite WAL accounting for virtual trading and fail-closed, human-confirmed idempotency for optional live broker submission.

---

## System Architecture

```text
                       +---------------------------------------+
                       |  Clients: Streamlit UI / CLI / HTTP   |
                       +-------------------+-------------------+
                                           |
                       +-------------------v-------------------+
                       |      FastAPI v1 REST API (api.py)     |
                       | Pydantic Schemas | X-API-Key | Timing |
                       +-------------------+-------------------+
                                           |
         +---------------------------------+---------------------------------+
         v                                 v                                 v
+--------------------+          +--------------------+          +---------------------+
|  Market & RAG Core |          |  Forecasting Core  |          | Execution & Risk    |
+--------------------+          +--------------------+          +---------------------+
| MarketStore        |          | Split-Adjusted     |          | Signal Gatekeeper   |
|  SQLite WAL +      |          |  OHLCV Pipeline    |          |  (NO TRADE default) |
|  Batch Latest SQL  |          |                    |          |                     |
|                    |          | XGBoostForecaster  |          | PaperLedger (WAL)   |
| Hybrid RagIndex    |          |  Purged Holdout +  |          |  Atomic BEGIN IMMED |
|  ChromaDB Dense +  |          |  3-Fold WF CV +    |          |  30% Cap / INR 1L   |
|  BM25 + RRF Fusion |          |  Native TreeSHAP   |          |                     |
|                    |          |                    |          | Guarded KiteBroker  |
| QARouter           |          | ResidualTransformer|          |  OFF by default;    |
|  Exact Math Bypass |          |  Stationary Encoder|          |  SUBMITTING->UNKNOWN|
|  Pooled Ollama/HF  |          |  JSON + weights_   |          |  90s Quote Guard    |
|                    |          |  only=True + SHA   |          |                     |
+--------------------+          +--------------------+          +---------------------+
         |                                 |                                 |
         +---------------------------------+---------------------------------+
                                           v
                       +---------------------------------------+
                       |      Persistent Storage (./data)      |
                       | SQLite WAL | ChromaDB | Checkpoints   |
                       +---------------------------------------+
```

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & UI** | Python 3.11, FastAPI, Uvicorn, Pydantic v2, Streamlit |
| **Storage & Search** | SQLite (WAL mode), ChromaDB, Pure-Python BM25Okapi + RRF |
| **LLM & Embeddings** | Local Ollama (`gemma3:4b`, `nomic-embed-text`), optional Hugging Face Inference API |
| **Machine Learning** | XGBoost (native TreeSHAP `pred_contribs`), PyTorch (Residual Transformer), Scikit-Learn |
| **Market & Broker** | `yfinance` (daily OHLCV), optional Zerodha `kiteconnect` |
| **DevOps & Quality** | Docker, Docker Compose, GitHub Actions CI, Pytest, Ruff |

---

## Quick Start

### Option A: Local Setup (Python 3.11)

Extract the repository to a short path (e.g., `C:\projects\stock-rag-workbench` on Windows to avoid the 260-character `MAX_PATH` limit with PyTorch wheels):

```bash
python -m venv .venv
# Windows cmd: .venv\Scripts\activate.bat
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate

python -m pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<3.0"
pip install -r requirements.txt pytest httpx ruff
cp .env.example .env

# Pull local Ollama models (required for embeddings and local chat)
ollama pull gemma3:4b
ollama pull nomic-embed-text
```

Run the Streamlit UI:
```bash
python -m streamlit run app.py
```

Run the FastAPI REST service (separate terminal):
```bash
python -m uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```
Interactive OpenAPI docs are available at `http://localhost:8000/docs`.

### Option B: Docker Compose (API + UI)

Ensure Docker Desktop and local Ollama are running, then launch both services:
```bash
cp .env.example .env
docker compose up --build
```
- Streamlit UI: `http://localhost:8501`
- FastAPI Docs: `http://localhost:8000/docs`

### Headless Transformer CLI
```bash
python train_transformer.py --ticker TCS.NS --epochs 20 --lookback 30 --horizon 5
```

---

## REST API Endpoints (`api.py`)

Set `API_KEY` in `.env` to enforce `X-API-Key` header validation on all `/api/v1/*` routes. Every response includes `X-Request-ID` and `X-Process-Time-Ms` headers.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service status, cached ticker count, active LLM provider |
| `GET` | `/api/v1/symbols` | Cached NSE/BSE tickers with date ranges and row counts |
| `GET` | `/api/v1/prices/{symbol}` | Historical daily OHLCV records with optional `start`, `end`, `limit` |
| `POST` | `/api/v1/qa` | Hybrid RAG & deterministic market Q&A with route and latency metadata |
| `GET` | `/api/v1/forecasts/xgboost/{symbol}` | 5-session XGBoost forecast, walk-forward CV, TreeSHAP drivers, and signal |
| `GET` | `/api/v1/forecasts/transformer/{symbol}` | Residual Transformer multi-horizon forecast vs naive persistence baseline |
| `GET` | `/api/v1/signals` | Ranked research signals across all trained tickers |
| `GET` | `/api/v1/paper/portfolio` | Virtual cash, open holdings, and unrealized/realized PnL |
| `POST` | `/api/v1/paper/orders` | Execute a risk-capped virtual BUY/SELL order |

---

## Testing & Reproducible Evaluation

Run linting, the full offline unit/integration test suite, and the 30-query golden QA/Hybrid-RAG benchmark:

```bash
ruff check --select E9,F63,F7,F82 .
pytest -v
python evals/run_benchmarks.py --offline-only
```

To benchmark XGBoost and Residual Transformer against naive baselines on your own cached 2y/5y NSE/BSE data:

```bash
python evals/run_benchmarks.py --tickers TCS.NS INFY.NS RELIANCE.NS HDFCBANK.NS ICICIBANK.NS --epochs 20
```

---

## Repository Structure

| Path | Responsibility |
| :--- | :--- |
| `app.py` | Modular Streamlit frontend with mtime-keyed inference caching and TreeSHAP panels |
| `api.py` | FastAPI v1 REST service with Pydantic schemas, auth, and latency middleware |
| `config.py` | Lazy environment configuration and centralized structured logging |
| `symbols.py` | NSE/BSE alias map, batch parser, and numeric `.BO`/`.NS` regex extraction |
| `market_data.py` | `yfinance` downloader, SQLite WAL store, batch latest-price SQL, split adjustment |
| `rag.py` | Table-preserving chunker, ChromaDB dense + BM25Okapi + RRF hybrid retriever |
| `qa.py` | Deterministic numeric/ML router + grounded Hybrid RAG prompt builder |
| `providers.py` | Pooled HTTP Ollama client with retry/backoff and Hugging Face client |
| `forecast_engine.py` | Split-adjusted XGBoost, purged holdout, 3-fold walk-forward CV, native TreeSHAP |
| `transformer_engine.py` | Residual Transformer persistence, SHA-256 digest verification, inference |
| `transformer_ml/` | Stationary-encoder `StockTransformer`, preprocessing, `NaiveLastClose`, training, metrics |
| `recommendation_engine.py` | Conservative signal gatekeeper (`BUY CANDIDATE` / `HOLD` / `NO TRADE`) |
| `paper_trading.py` | Atomic WAL virtual portfolio (INR 1,00,000 cash, 30% position cap, idempotency) |
| `broker_api.py` | Optional, fail-closed Zerodha Kite Connect `LIMIT/CNC` gateway (OFF by default) |
| `evals/` | 30-query `golden_qa.json` dataset and `run_benchmarks.py` evaluation runner |
| `tests/` | Offline test suites covering core SQLite, Hybrid RAG, ML, trading safety, and API contracts |

---

## Limitations & Future Scope

- **Historical Yahoo Finance Data:** Daily closes are not real-time exchange feeds; dividend reinvestment and intraday microstructure are excluded.
- **Per-Ticker Local Models:** Single-equity models do not share cross-sectional market regime factors; multi-ticker panel models or regime conditioning are natural extensions.
- **Virtual Accounting Precision:** Paper trading balances currently use SQLite `REAL`; production order management systems should use integer paise (`INTEGER`) or fixed-point `Decimal`.
- **Optional Live Broker:** Disabled by default. Enabling live orders requires installing `requirements-trading.txt`, maintaining SEBI/NSE-compliant API access, and setting `LIVE_TRADING_ENABLED=true`, `KITE_COMPLIANCE_ACK=true`, `KITE_API_KEY`, and `KITE_ACCESS_TOKEN` in a private `.env`.

## Disclaimer

This software is intended strictly for quantitative research and software engineering demonstration. Forecasts are experimental, carry no guarantee of trading profitability, and do not constitute investment advice.

# Changelog

## [2.0.0] - Upgraded Production Architecture

### Bug Fixes & Data Integrity
- Fixed weekend CI/test failure in `tests/test_upgrade.py` where `pd.bdate_range` ended on Friday while assertions compared against weekend `today`.
- Fixed `symbols.py` and `qa.py` regexes to recognize numeric BSE tickers (e.g., `500325.BO`), added `"lt"` alias for `LT.NS`, and added `ETERNAL.NS` (formerly Zomato).
- Added safe `ValueError` handling for invalid calendar dates (e.g., `2024-02-31`) and standardized relative date parsing to `Asia/Kolkata` (IST).
- Eliminated TOCTOU race condition in `paper_trading.py` by moving equity and 30%/5% concentration checks inside `BEGIN IMMEDIATE` transactions with SQLite WAL mode.
- Added `MarketStore.get_latest_prices()` indexed batch SQL query, removing N+1 full-history scans in `PaperLedger.snapshot()` and UI reruns.
- Added consistent corporate-action ratio adjustment (`apply_split_adjustment` using `adj_close / close`) across XGBoost and Transformer pipelines to prevent stock-split artifacts.

### AI/ML & Hybrid RAG Upgrades
- Upgraded `rag.py` to Hybrid Retrieval: pure-Python BM25Okapi + ChromaDB dense cosine search fused with Reciprocal Rank Fusion (RRF), cosine distance threshold cutoff, and newline/table-preserving recursive chunking.
- Upgraded `forecast_engine.py` with 3-fold expanding walk-forward cross-validation, native XGBoost TreeSHAP feature attribution (`pred_contribs=True`), and atomic file persistence.
- Upgraded `transformer_ml/model.py` and `transformer_engine.py` to feed strictly stationary channels into encoder `LayerNorm` while reserving `Close` for the zero-initialized persistence skip, wired in `NaiveLastClose` and `evaluate_model()`, added NaN-divergence early-stop guards and structured logging in `training.py`, and standardized both engines on a 2% MAE edge over naive baselines.
- Added reproducible 30-query evaluation harness (`evals/golden_qa.json`, `evals/run_benchmarks.py`) measuring routing accuracy, Hybrid RAG Hit@5/MRR, latency percentiles, and live ML benchmarks.

### Architecture, API, UI & DevOps
- Added decoupled FastAPI v1 REST service (`api.py`) with Pydantic v2 schemas, `X-Request-ID` / `X-Process-Time-Ms` observability headers, and optional `X-API-Key` authentication.
- Refactored `app.py` into typed modular renderers, removed decorative emojis and Streamlit Deploy chrome, added mtime-keyed `st.session_state` caching for both XGBoost and Transformer inference, and surfaced TreeSHAP attributions and walk-forward CV metrics.
- Upgraded `providers.py` with pooled `requests.Session` and exponential retry/backoff.
- Added `Dockerfile` (lean CPU PyTorch, non-root user, healthcheck), `docker-compose.yml` (FastAPI + Streamlit sharing `./data`), `.dockerignore`, `pyproject.toml`, `.github/workflows/ci.yml`, and unified `README.md`.

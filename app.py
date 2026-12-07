"""Multi-company NSE/BSE Hybrid RAG, forecasting, and paper trading frontend.

Run locally:
    python -m streamlit run app.py
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
from typing import Any
from uuid import uuid4

import pandas as pd
import streamlit as st

from broker_api import KiteBroker, LiveTradeError, Preview, enabled as live_enabled
from config import configure_logging, settings
from forecast_engine import ForecastEngine, ForecastError, artifact_paths
from market_data import MarketDataError, MarketStore, download_daily
from paper_trading import PaperLedger, PaperTradeError
from providers import Ollama
from qa import answer_question
from rag import RagIndex
from recommendation_engine import create_signal
from symbols import BATCH_PRESETS, POPULAR_NSE, parse_symbol_list
from transformer_engine import (
    TransformerEngine,
    TransformerError,
    artifact_paths as tf_artifact_paths,
)

configure_logging()
logger = logging.getLogger(__name__)

MAX_SELECTED_STOCKS = 25
MAX_CHART_STOCKS = 8
MAX_TRAIN_BATCH = 8
CHART_LOOKBACK_DAYS = 260
HISTORY_PLOT_DAYS = 90
SOURCE_PREVIEW_CHARS = 1100
PAPER_INITIAL_CAPITAL = 100_000.0
EQUITY_SUFFIXES = (".NS", ".BO")
AVAILABLE_PROVIDERS = ("ollama", "huggingface")

CUSTOM_CSS = """
<style>
    [data-testid="stDeployButton"] { display: none; }
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
</style>
"""


@dataclass(frozen=True)
class SidebarContext:
    """Validated user selections propagated from the sidebar."""

    selection: list[str]
    provider: str
    cached_symbols: list[str]
    equity_symbols: list[str]


@st.cache_resource(show_spinner=False)
def get_store() -> MarketStore:
    return MarketStore()


@st.cache_resource(show_spinner=False)
def get_rag_index() -> RagIndex:
    return RagIndex(ollama=Ollama())


@st.cache_resource(show_spinner=False)
def get_paper_ledger() -> PaperLedger:
    return PaperLedger(get_store())


@st.cache_resource(show_spinner=False)
def get_forecast_engine() -> ForecastEngine:
    return ForecastEngine(get_store())


@st.cache_resource(show_spinner=False)
def get_transformer_engine() -> TransformerEngine:
    return TransformerEngine(get_store())


def init_session_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_symbols", [])
    st.session_state.setdefault("forecast_cache", {})
    st.session_state.setdefault("transformer_cache", {})


def build_comparison_frame(
    store: MarketStore,
    symbols: list[str],
    mode: str,
) -> pd.DataFrame:
    """Align common trading dates across tickers, optionally rebasing day 1 to 100."""
    combined: pd.DataFrame | None = None
    for symbol in symbols:
        data = store.get(symbol)
        if data.empty:
            continue
        trimmed = data[["trade_date", "close"]].rename(columns={"close": symbol})
        combined = trimmed if combined is None else combined.merge(trimmed, on="trade_date", how="inner")

    if combined is None or combined.empty:
        return pd.DataFrame()

    combined["trade_date"] = pd.to_datetime(combined["trade_date"])
    combined = combined.set_index("trade_date").sort_index().tail(CHART_LOOKBACK_DAYS)

    if mode == "Indexed (first day = 100)":
        for col in combined.columns:
            base = combined[col].iloc[0]
            if base and pd.notna(base):
                combined[col] = (combined[col] / base) * 100.0
    return combined


def load_cached_forecasts(
    store: MarketStore,
    engine: ForecastEngine,
    cached_symbols: list[str],
) -> tuple[dict[str, Any], dict[str, str]]:
    """Run XGBoost inference only when model artifacts or latest cached dates change."""
    cache: dict[str, tuple[tuple[float, float, str], Any]] = st.session_state.forecast_cache
    latest_dates = {sym: dt for sym, (_, dt) in store.get_latest_prices(cached_symbols).items()}
    forecasts: dict[str, Any] = {}
    errors: dict[str, str] = {}

    for symbol in cached_symbols:
        model_path, meta_path = artifact_paths(symbol)
        if not (model_path.exists() and meta_path.exists()):
            cache.pop(symbol, None)
            continue

        cache_key = (model_path.stat().st_mtime, meta_path.stat().st_mtime, latest_dates.get(symbol, ""))
        cached_entry = cache.get(symbol)
        if cached_entry and cached_entry[0] == cache_key:
            forecasts[symbol] = cached_entry[1]
            continue

        try:
            prediction = engine.predict(symbol)
            cache[symbol] = (cache_key, prediction)
            forecasts[symbol] = prediction
        except (ForecastError, ValueError, RuntimeError, OSError) as exc:
            logger.warning("Forecast inference failed for %s: %s", symbol, exc)
            cache.pop(symbol, None)
            errors[symbol] = str(exc)

    return forecasts, errors


def load_cached_transformer_forecast(
    store: MarketStore,
    engine: TransformerEngine,
    symbol: str,
) -> Any:
    """Cache Transformer inference by checkpoint mtimes and latest cached trade date."""
    cache: dict[str, tuple[tuple[float, float, str], Any]] = st.session_state.transformer_cache
    paths = tf_artifact_paths(symbol)
    latest_date = store.get_latest_prices([symbol]).get(symbol, (0.0, ""))[1]
    cache_key = (paths["weights"].stat().st_mtime, paths["meta"].stat().st_mtime, latest_date)
    cached_entry = cache.get(symbol)
    if cached_entry and cached_entry[0] == cache_key:
        return cached_entry[1]
    prediction = engine.predict(symbol)
    cache[symbol] = (cache_key, prediction)
    return prediction


def render_source_panel(facts: str, sources: list[dict[str, Any]], meta_line: str = "") -> None:
    if not facts and not sources and not meta_line:
        return
    with st.expander("Show source evidence / exact price calculations"):
        if meta_line:
            st.caption(meta_line)
        if facts:
            st.code(facts, language="text")
        for idx, hit in enumerate(sources, start=1):
            meta = hit.get("meta", {})
            rrf = hit.get("rrf_score")
            rrf_txt = f" · RRF {rrf:.4f}" if rrf is not None else ""
            st.markdown(
                f"**[S{idx}] {meta.get('source', 'Unknown source')}** "
                f"· {meta.get('symbol', '')} · {meta.get('period', '')}{rrf_txt}"
            )
            st.text(hit.get("text", "")[:SOURCE_PREVIEW_CHARS])


def _handle_batch_download(
    store: MarketStore,
    selection: list[str],
    period: str,
    make_embeddings: bool,
) -> None:
    successes: list[str] = []
    failures: list[str] = []
    progress = st.progress(0.0, text="Downloading historical prices...")

    for idx, symbol in enumerate(selection):
        try:
            frame = download_daily(symbol, period=period)
            count = store.save(symbol, frame)
            st.session_state.forecast_cache.pop(symbol, None)
            st.session_state.transformer_cache.pop(symbol, None)
            if make_embeddings:
                try:
                    n_chunks = get_rag_index().index_prices(store, symbol)
                    successes.append(f"{symbol}: {count} rows, {n_chunks} RAG summaries")
                except Exception as embed_exc:
                    logger.warning("Embedding failed for %s: %s", symbol, embed_exc)
                    successes.append(f"{symbol}: {count} rows saved; RAG not indexed")
                    failures.append(f"{symbol} embeddings: {embed_exc}")
            else:
                successes.append(f"{symbol}: {count} rows saved")
        except (MarketDataError, ValueError, OSError, RuntimeError) as exc:
            logger.warning("Download failed for %s: %s", symbol, exc)
            failures.append(f"{symbol}: {exc}")
        progress.progress((idx + 1) / len(selection), text=f"Processed {idx + 1}/{len(selection)}")

    if successes:
        st.success(f"Downloaded {len(successes)} of {len(selection)} selected symbols.")
        with st.expander("Successful stocks", expanded=False):
            st.text("\n".join(successes))
    if failures:
        st.warning(f"{len(failures)} issue(s). Open for details.")
        with st.expander("Download / indexing issues"):
            st.text("\n".join(failures))
    st.caption("If Yahoo Finance throttles requests, retry failed tickers in a smaller batch.")


def render_sidebar(store: MarketStore) -> SidebarContext:
    with st.sidebar:
        st.header("1. Select companies")
        exchange = st.selectbox("Exchange for tickers without a suffix", ["NSE", "BSE"])
        preset = st.selectbox("Quick-select a group", [*BATCH_PRESETS, "Custom selection"])
        preset_stocks = BATCH_PRESETS.get(preset, [])

        chosen_stocks = st.multiselect(
            "Select multiple companies",
            options=list(POPULAR_NSE),
            default=preset_stocks,
            format_func=lambda code: f"{code} — {POPULAR_NSE[code]}",
            max_selections=MAX_SELECTED_STOCKS,
            key=f"multistock_{preset}",
        )
        extra = st.text_area(
            "Additional tickers (comma-separated)",
            placeholder="Example: DMART, TATAPOWER, ETERNAL, 500325.BO, NIFTY 50",
            height=78,
            help=(
                "Use Yahoo Finance codes. For BSE stocks, numeric codes ending .BO are often "
                "required. Each code is verified during download."
            ),
        )

        try:
            selection = parse_symbol_list(chosen_stocks, exchange)
            extra_symbols = parse_symbol_list(extra, exchange) if extra.strip() else []
            selection = list(dict.fromkeys([*selection, *extra_symbols]))
            if len(selection) > MAX_SELECTED_STOCKS:
                raise ValueError(f"Please choose no more than {MAX_SELECTED_STOCKS} stocks at once.")
        except ValueError as exc:
            selection = []
            st.error(str(exc))

        preview_text = (
            ", ".join(selection[:10]) + (" ..." if len(selection) > 10 else "")
            if selection
            else "None"
        )
        st.caption(f"**{len(selection)} stock(s) selected**: {preview_text}")

        period = st.selectbox("Historical period", ["6mo", "1y", "2y", "5y", "10y", "max"], index=2)
        make_embeddings = st.checkbox(
            "Build RAG summaries after downloading",
            value=True,
            help="Requires Ollama with nomic-embed-text. Price downloads work without embeddings.",
        )

        if st.button(
            "Download ALL selected stocks",
            use_container_width=True,
            type="primary",
            disabled=not bool(selection),
        ):
            _handle_batch_download(store, selection, period, make_embeddings)

        cached = store.symbols()
        st.header("2. RAG documents")
        documents = st.file_uploader(
            "Annual reports / notes",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )
        doc_symbol = st.selectbox("Document relates to", ["GENERAL", *cached])
        if st.button("Index uploaded documents", disabled=not documents, use_container_width=True):
            for doc in documents or []:
                try:
                    chunks = get_rag_index().index_document(doc.name, doc.getvalue(), doc_symbol)
                    st.success(f"{doc.name}: indexed {chunks} passages for {doc_symbol}")
                except Exception as exc:
                    logger.exception("Failed to index uploaded document %s", doc.name)
                    st.error(f"{doc.name}: {exc}")

        if cached and st.button("Rebuild RAG summaries for cached companies", use_container_width=True):
            with st.spinner("Indexing cached stocks with Ollama embeddings..."):
                indexed_count = 0
                for symbol in cached:
                    try:
                        get_rag_index().index_prices(store, symbol)
                        indexed_count += 1
                    except Exception as exc:
                        logger.warning("Re-indexing failed for %s: %s", symbol, exc)
                        st.warning(f"{symbol}: {exc}")
                st.success(f"Indexed {indexed_count} of {len(cached)} cached symbols.")

        st.header("3. Answer model")
        default_provider = (
            settings.llm_provider if settings.llm_provider in AVAILABLE_PROVIDERS else "ollama"
        )
        provider = st.selectbox(
            "LLM provider",
            list(AVAILABLE_PROVIDERS),
            index=AVAILABLE_PROVIDERS.index(default_provider),
        )
        if provider == "ollama":
            st.caption(f"Model: `{settings.ollama_chat_model}` · local, no token required")
        else:
            st.caption("Requires `HF_TOKEN` and a supported `HF_MODEL` in `.env`.")
        st.caption(f"Hybrid RAG: ChromaDB (`{settings.ollama_embed_model}`) + BM25 RRF.")

        st.header("Cached stock histories")
        status = store.status()
        if status.empty:
            st.info("No stocks cached. Start by downloading Starter 5.")
        else:
            st.dataframe(status, hide_index=True, use_container_width=True)

    equity_symbols = [s for s in cached if s.endswith(EQUITY_SUFFIXES)]
    return SidebarContext(
        selection=selection,
        provider=provider,
        cached_symbols=cached,
        equity_symbols=equity_symbols,
    )


def render_comparison_section(store: MarketStore, ctx: SidebarContext) -> None:
    st.subheader("Stock comparison chart")
    defaults = [s for s in ctx.selection if s in ctx.cached_symbols][:5] or ctx.cached_symbols[:5]
    chart_symbols = st.multiselect(
        f"Stocks to chart (up to {MAX_CHART_STOCKS})",
        ctx.cached_symbols,
        default=defaults,
        max_selections=MAX_CHART_STOCKS,
    )
    chart_mode = st.radio(
        "Chart scale",
        ["Indexed (first day = 100)", "Actual closing prices"],
        horizontal=True,
    )
    if not chart_symbols:
        st.caption("Download companies from the sidebar to view comparison charts.")
        return

    chart_data = build_comparison_frame(store, chart_symbols, chart_mode)
    if chart_data.empty:
        st.warning("No common cached trading dates for the selected stocks.")
        return

    st.caption(
        f"Common trading dates: {chart_data.index[0].date()} to {chart_data.index[-1].date()}. "
        "Indexed charts compare close-price changes, not total returns."
    )
    st.line_chart(chart_data)


def render_chat_section(store: MarketStore, ctx: SidebarContext) -> None:
    with st.expander("Example questions"):
        st.markdown(
            "- What is the latest available closing price for TCS and Infosys?\n"
            "- Compare TCS, Infosys and Reliance over the last 6 months.\n"
            "- Which of the selected stocks performed best in 2025?\n"
            "- Compare HDFC Bank, ICICI Bank and SBI in 2024.\n"
            "- What was TCS's closing price on 2024-01-15?\n"
            "- Summarize what the uploaded annual report says about revenue.\n"
            "- Predict TCS for the next 5 trading sessions (XGBoost + TreeSHAP).\n"
            "- Give me the Transformer forecast for TCS and compare it to Naive.\n"
            "- Which of my trained stocks are buy candidates?"
        )

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("role") == "assistant":
                render_source_panel(
                    message.get("facts", ""),
                    message.get("sources", []),
                    message.get("meta_line", ""),
                )

    query = st.chat_input("Ask about multiple companies, prices or financial reports...")
    if not query:
        return

    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Querying historical records and hybrid RAG evidence..."):
            try:
                fallback_symbols = ctx.selection or ctx.cached_symbols[:5]
                answer = answer_question(
                    query,
                    store,
                    get_rag_index(),
                    fallback_symbols,
                    previous_symbols=st.session_state.last_symbols,
                    provider=ctx.provider,
                )
                text, facts, sources = answer.text, answer.facts, answer.sources
                meta_line = f"Route: `{answer.route}` · Latency: `{answer.latency_ms:.1f} ms`"
                st.session_state.last_symbols = answer.symbols
            except Exception as exc:
                logger.exception("QA pipeline failed for query: %s", query)
                text = f"Could not answer the question: {exc}"
                facts, sources, meta_line = "", [], ""
        st.markdown(text)
        render_source_panel(facts, sources, meta_line)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": text,
            "facts": facts,
            "sources": sources,
            "meta_line": meta_line,
        }
    )


def render_xgboost_tab(
    store: MarketStore,
    engine: ForecastEngine,
    ctx: SidebarContext,
    forecasts: dict[str, Any],
    errors: dict[str, str],
) -> None:
    st.subheader("Train a 5-trading-session return model (Split-Adjusted + TreeSHAP)")
    st.write(
        "Uses split-adjusted daily OHLCV, strictly causal indicators, purged chronological "
        "holdout, 3-fold expanding walk-forward CV, native TreeSHAP attributions, and "
        "non-overlapping next-open backtests."
    )
    default_train = [s for s in ctx.selection if s in ctx.equity_symbols][:5]
    train_choices = st.multiselect(
        "Train models for cached equities",
        ctx.equity_symbols,
        default=default_train,
        max_selections=MAX_TRAIN_BATCH,
        key="ml_train_choices",
    )
    if st.button(
        "Train / retrain selected models",
        disabled=not train_choices,
        type="primary",
        key="train_ml",
    ):
        trained_any = False
        for symbol in train_choices:
            with st.spinner(f"Training XGBoost for {symbol}..."):
                try:
                    result = engine.train(symbol)
                    st.session_state.forecast_cache.pop(symbol, None)
                    trained_any = True
                    st.success(
                        f"{symbol}: model trained. Holdout MAE {result.holdout_mae_pct:.2f}% "
                        f"vs baseline {result.baseline_mae_pct:.2f}%."
                    )
                except (ForecastError, ValueError, RuntimeError, OSError) as exc:
                    logger.warning("XGBoost training failed for %s: %s", symbol, exc)
                    st.error(f"{symbol}: {exc}")
        if trained_any:
            st.rerun()

    if not forecasts:
        st.info("No trained models yet. Download **2y/5y** history, then train at least one stock.")
    else:
        rows = []
        for f in forecasts.values():
            wf = f.walk_forward or {}
            rows.append(
                {
                    "Stock": f.symbol,
                    "Cached as-of": f.as_of,
                    "Last close (INR)": f.last_close,
                    "5-session est. close (INR)": f.predicted_close,
                    "Estimated return %": f.forecast_return_pct,
                    "Holdout MAE %": f.holdout_mae_pct,
                    "Naive MAE %": f.baseline_mae_pct,
                    "WF CV MAE %": wf.get("mae_pct"),
                    "Direction accuracy %": f.directional_accuracy_pct,
                    "Beats naive (>=2%)?": f.validation_beats_baseline,
                    "Stale?": f.is_stale,
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

        inspected = st.selectbox("Inspect chronological holdout & TreeSHAP", list(forecasts), key="inspect_forecast")
        forecast = forecasts[inspected]
        bt = forecast.backtest
        c1, c2, c3 = st.columns(3)
        c1.metric("Non-overlapping test decisions", bt["decisions"])
        c2.metric("Illustrative strategy return", f"{bt['strategy_return_pct']:+.2f}%")
        c3.metric("Same-interval buy/hold", f"{bt['buy_hold_return_pct']:+.2f}%")

        if forecast.top_drivers:
            st.markdown("**Top TreeSHAP feature contributions to current forecast**")
            st.dataframe(
                pd.DataFrame(forecast.top_drivers).rename(
                    columns={"feature": "Feature", "shap_pct": "SHAP Contribution (%)"}
                ),
                hide_index=True,
                use_container_width=True,
            )

        st.caption(
            f"Only {bt['trades']} of {bt['decisions']} test decision windows traded. "
            f"Assumed roundtrip execution costs: {bt['cost_assumption_round_trip_pct']:.2f}%. "
            "Backtest starts at next session OPEN and exits at t+5 CLOSE."
        )
        history = store.get(inspected).tail(HISTORY_PLOT_DAYS)
        if not history.empty:
            st.line_chart(history.set_index("trade_date")[["close"]])

    if errors:
        with st.expander("Models that need retraining"):
            for sym, error in errors.items():
                st.warning(f"{sym}: {error}")


def render_transformer_tab(
    store: MarketStore,
    transformer_engine: TransformerEngine,
    ctx: SidebarContext,
) -> None:
    st.subheader("Residual Transformer vs Naive last-close baseline")
    st.caption(
        "Stationary return/volatility channels feed the Transformer encoder while a zero-initialized "
        "residual head builds corrections on top of the last observed close. Isolated from live/paper execution."
    )
    if not ctx.equity_symbols:
        st.info("Download 2y or 5y of an NSE/BSE equity from the sidebar first.")
        return

    symbol = st.selectbox("Equity to train / inspect", ctx.equity_symbols, key="transformer_symbol")
    cfg_a, cfg_b, cfg_c = st.columns(3)
    epochs = cfg_a.slider("Max epochs", 2, 80, 20, 2, key="transformer_epochs")
    lookback = cfg_b.slider("History lookback (sessions)", 10, 90, 30, 5, key="transformer_lookback")
    horizon = cfg_c.selectbox("Forecast horizon (sessions)", [1, 3, 5, 7, 10], index=2, key="transformer_horizon")
    st.caption(
        "Chronological split: 70% train / 10% validation / 20% test. "
        "Forecast-horizon labels stay strictly within their own split, and scalers fit on train only."
    )

    if st.button("Train / retrain Transformer", key="train_transformer", type="primary"):
        with st.spinner(f"Training residual Transformer for {symbol}..."):
            try:
                transformer_engine.train(symbol, epochs=epochs, lookback=lookback, horizon=horizon)
                st.session_state.transformer_cache.pop(symbol, None)
                st.success("Transformer model and holdout evaluation saved.")
            except (TransformerError, ValueError, RuntimeError, ImportError, OSError) as exc:
                logger.warning("Transformer training failed for %s: %s", symbol, exc)
                st.error(f"Transformer training failed: {exc}")

    if not transformer_engine.has_model(symbol):
        st.info(
            "Train this equity's Transformer to unlock forecasts, benchmark comparisons, "
            "and the chatbot query: 'Transformer forecast for TCS'."
        )
        return

    try:
        tf = load_cached_transformer_forecast(store, transformer_engine, symbol)
    except (TransformerError, ValueError, RuntimeError, OSError) as exc:
        logger.warning("Transformer inference failed for %s: %s", symbol, exc)
        st.warning(f"Saved Transformer requires attention: {exc}")
        return

    if tf.is_stale:
        st.warning("Cached history is older than 10 days (or future-dated). Refresh prices and retrain.")
    if not tf.beats_naive:
        st.warning(
            "Naive last-close outperformed the Transformer (or stayed within the 2% noise margin) "
            "on the held-out set."
        )

    col1, col2, col3 = st.columns(3)
    col1.metric("Transformer MAE (all horizons)", f"₹{tf.model_metrics['MAE']:,.2f}")
    col2.metric("Naive MAE (all horizons)", f"₹{tf.naive_metrics['MAE']:,.2f}")
    col3.metric("Held-out windows", tf.test_windows)
    st.caption(
        f"Trained {tf.trained_at}; cached as-of {tf.as_of}; "
        f"test {tf.test_start} to {tf.test_end}. {tf.epochs_completed} epochs completed."
    )

    future_df = pd.DataFrame(
        {
            "Session": [f"+{i}" for i in range(1, tf.horizon_sessions + 1)],
            "Transformer (INR)": tf.predicted_prices,
            "Naive (INR)": tf.naive_prices,
        }
    )
    st.markdown("**Upcoming session forecasts (not actual market quotes)**")
    st.dataframe(future_df, hide_index=True, use_container_width=True)
    st.line_chart(future_df.set_index("Session"))

    st.markdown("**Out-of-sample forecast error by horizon (lower is better)**")
    horizon_df = pd.DataFrame(tf.horizon_metrics).rename(
        columns={
            "session": "Session +",
            "transformer_mae": "Transformer MAE (INR)",
            "transformer_rmse": "Transformer RMSE (INR)",
            "naive_mae": "Naive MAE (INR)",
            "naive_rmse": "Naive RMSE (INR)",
        }
    )
    st.dataframe(horizon_df, hide_index=True, use_container_width=True)

    with st.expander("Actual vs forecasts — held-out session +1", expanded=True):
        backtest_df = transformer_engine.backtest(symbol)
        st.line_chart(backtest_df.set_index("Date")[["Actual_Close", "Naive_Close", "Transformer_Close"]])
        st.download_button(
            "Download test comparison CSV",
            backtest_df.to_csv(index=False),
            file_name=f"{symbol}_transformer_backtest.csv",
            mime="text/csv",
            key="download_tf_backtest",
        )

    with st.expander("Training / validation learning curves"):
        training_df = transformer_engine.history(symbol)
        st.line_chart(training_df.set_index("epoch"))


def render_signals_tab(signals: dict[str, Any]) -> None:
    st.subheader("Automatically calculated research signals")
    st.write(
        "The recommendation engine applies deterministic holdout, walk-forward CV, and "
        "uncertainty gates to trained XGBoost forecasts. It defaults to **NO TRADE** when gates fail."
    )
    if not signals:
        st.info("Train models in the XGBoost Forecasts tab to generate signals.")
        return

    ranked = sorted(signals.values(), key=lambda x: x.forecast_return_pct, reverse=True)
    rows = [
        {
            "Stock": s.symbol,
            "Signal": s.action,
            "5-session forecast %": s.forecast_return_pct,
            "Test MAE %": s.mae_pct,
            "As-of": s.as_of,
            "Reason": s.reason,
        }
        for s in ranked
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def render_paper_trading_tab(
    store: MarketStore,
    paper: PaperLedger,
    ctx: SidebarContext,
    signals: dict[str, Any],
) -> None:
    st.subheader("Persistent virtual portfolio — ₹1,00,000 initial capital")
    state = paper.snapshot()
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Virtual cash", f"₹{state['cash']:,.2f}")
    p2.metric("Holdings value", f"₹{state['market_value']:,.2f}")
    p3.metric("Total virtual equity", f"₹{state['equity']:,.2f}")
    p4.metric("Net virtual gain/loss", f"₹{state['equity'] - PAPER_INITIAL_CAPITAL:+,.2f}")

    st.warning(
        "Simulated fills use the **last cached daily close** plus assumed slippage and fees, "
        "not executable live quotes."
    )

    if not ctx.equity_symbols:
        st.info("Download at least one NSE/BSE equity to try paper trades.")
    else:
        latest_prices = store.get_latest_prices(ctx.equity_symbols)
        with st.form("paper_order_form", clear_on_submit=False):
            col1, col2, col3 = st.columns(3)
            psym = col1.selectbox("Equity", ctx.equity_symbols, key="paper_symbol")
            pside = col2.selectbox("Action", ["BUY", "SELL"], key="paper_side")
            pqty = col3.number_input("Shares", 1, 1000, 1, 1, key="paper_qty")
            ref_px, ref_dt = latest_prices.get(psym, (0.0, "unknown"))
            st.caption(
                f"Reference Close: ₹{ref_px:,.2f} ({ref_dt}); "
                "30% position concentration and ₹20,000 per-order caps enforced atomically."
            )
            place_paper = st.form_submit_button("Execute VIRTUAL order", type="primary")

        if place_paper:
            try:
                result = paper.trade(psym, pside, int(pqty))
                st.success(
                    f"VIRTUAL {result['side']} {result['quantity']} {result['symbol']} "
                    f"at approx ₹{result['price']:,.2f} (paper order #{result['order_id']})."
                )
            except PaperTradeError as exc:
                st.error(str(exc))

    eligible = [s for s in signals.values() if s.eligible_for_paper]
    with st.expander("Run eligible model signals against the PAPER account"):
        st.write(
            "Simulates one share per eligible BUY CANDIDATE, never live. "
            "Idempotent per ticker and data date; risk limits and cash caps still apply."
        )
        st.caption(f"Currently eligible: {', '.join(s.symbol for s in eligible) or 'none'}")
        if st.button("Simulate eligible BUY signals", disabled=not eligible, key="paper_auto"):
            for signal in eligible:
                try:
                    outcome = paper.trade(
                        signal.symbol,
                        "BUY",
                        1,
                        "auto",
                        signal_key=f"ml-v1:{signal.symbol}:{signal.as_of}",
                    )
                    st.success(f"Paper-only {outcome['side']} {outcome['symbol']} #{outcome['order_id']}")
                except PaperTradeError as exc:
                    st.warning(f"{signal.symbol}: {exc}")

    refreshed_state = paper.snapshot()
    if refreshed_state["holdings"]:
        st.write("**Open virtual positions**")
        st.dataframe(pd.DataFrame(refreshed_state["holdings"]), hide_index=True, use_container_width=True)

    orders = paper.orders()
    if not orders.empty:
        st.write("**Virtual order history**")
        st.dataframe(orders, hide_index=True, use_container_width=True)

    with st.expander("Reset virtual account (destructive)"):
        reset_phrase = st.text_input("Type RESET PAPER to erase simulated trades", key="reset_paper_phrase")
        if st.button("Reset paper portfolio", disabled=(reset_phrase != "RESET PAPER"), key="reset_paper"):
            paper.reset()
            st.rerun()


def render_live_broker_tab(store: MarketStore, ctx: SidebarContext) -> None:
    st.subheader("Optional human-approved Zerodha Kite order submission")
    st.error(
        "LIVE ORDERS USE REAL MONEY. They are OFF by default. This is an experimental "
        "integration, not a production-grade automated trading platform."
    )
    st.write(
        "Only explicit **LIMIT/CNC cash-equity** orders are permitted. "
        "Fresh broker quotes, funds/holdings checks, explicit human confirmation, "
        "and strict ₹5,000 / 5-share caps are enforced. ML models NEVER send live orders."
    )

    if not live_enabled():
        st.info("Live integration is disabled. See README.md for broker API compliance requirements.")
        return

    if not ctx.equity_symbols:
        st.warning("Download an equity ticker first.")
        return

    try:
        broker = KiteBroker()
    except LiveTradeError as exc:
        st.error(str(exc))
        return

    c1, c2, c3, c4 = st.columns(4)
    lsym = c1.selectbox("NSE/BSE ticker", ctx.equity_symbols, key="live_symbol")
    lside = c2.selectbox("Order action", ["BUY", "SELL"], key="live_side")
    lqty = int(c3.number_input("Quantity", 1, 5, 1, 1, key="live_qty"))
    close = store.get_latest_prices([lsym]).get(lsym, (1.0, ""))[0]
    lprice = float(
        c4.number_input(
            "LIMIT price (INR)",
            min_value=0.01,
            value=max(0.01, round(close, 2)),
            step=0.05,
            format="%.2f",
            key="live_limit",
        )
    )

    if st.button("1. Preview using fresh broker quote", key="live_preview_button"):
        st.session_state.pop("live_preview", None)
        try:
            preview = broker.preview(lsym, lside, lqty, lprice)
            st.session_state.live_preview = {"preview": asdict(preview), "id": uuid4().hex}
        except LiveTradeError as exc:
            st.error(str(exc))

    pending = st.session_state.get("live_preview")
    if pending:
        preview = Preview(**pending["preview"])
        inputs_match = (
            preview.symbol,
            preview.side,
            preview.quantity,
            preview.limit_price,
        ) == (lsym, lside, lqty, round(lprice, 2))
        if not inputs_match:
            st.warning("Order inputs changed. Preview again to continue.")
        else:
            st.json(asdict(preview), expanded=False)
            expected = f"LIVE {preview.side} {preview.symbol} {preview.quantity}"
            st.warning(
                "This action submits a REAL broker order. An accepted order ID does not "
                "guarantee execution. Verify broker fees, risks, and exchange compliance."
            )
            typed = st.text_input(f"2. Type exactly: {expected}", key="live_confirm_phrase")
            acknowledge = st.checkbox(
                "I authorize this specific REAL LIMIT order and understand it uses actual money.",
                key="live_ack",
            )
            if st.button(
                "3. SEND REAL LIMIT ORDER",
                type="primary",
                key="send_live",
                disabled=(typed != expected or not acknowledge),
            ):
                st.session_state.pop("live_preview", None)
                try:
                    outcome = broker.submit_after_human_confirmation(
                        preview, pending["id"], typed, acknowledge
                    )
                    st.success(
                        f"Broker acknowledged order ID {outcome['broker_order_id']}. "
                        "Check the broker order book for fill or rejection status."
                    )
                except LiveTradeError as exc:
                    st.error(str(exc))

    attempts = broker.attempts()
    if attempts:
        st.write("**Broker submission audit (may contain UNKNOWN outcomes)**")
        st.dataframe(
            pd.DataFrame(
                attempts,
                columns=["At UTC", "Ticker", "Side", "Qty", "Limit", "State", "Broker order ID", "Info"],
            ),
            hide_index=True,
            use_container_width=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="NSE/BSE Quant & Hybrid RAG Workbench",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_session_state()

    store = get_store()
    st.title("NSE/BSE Quant & Hybrid RAG Analytics Workbench")
    st.caption(
        "SQLite WAL exact price engine · Hybrid ChromaDB + BM25 RRF RAG · "
        "Split-adjusted XGBoost (TreeSHAP) + Residual Transformer · Risk-capped paper trading"
    )

    ctx = render_sidebar(store)

    st.info(
        "Select companies in the sidebar and click **Download ALL selected stocks** first. "
        "Prices are historical and may be delayed. Forecasts are experimental, and signals are "
        "research-only. Paper trades use virtual funds; live brokerage orders are DISABLED by default."
    )

    render_comparison_section(store, ctx)
    render_chat_section(store, ctx)

    st.divider()
    st.header("Forecasting, research signals & trading")
    st.caption(
        "ML predictions are uncertain estimates, not real-time quotes or investment advice. "
        "Always validate with chronological holdout and walk-forward CV before evaluating any signal."
    )

    forecast_engine = get_forecast_engine()
    transformer_engine = get_transformer_engine()
    paper = get_paper_ledger()

    forecasts, errors = load_cached_forecasts(store, forecast_engine, ctx.cached_symbols)
    signals = {sym: create_signal(f) for sym, f in forecasts.items()}

    forecast_tab, transformer_tab, signal_tab, paper_tab, live_tab = st.tabs(
        [
            "XGBoost Forecasts",
            "Transformer vs Naive",
            "Research Signals",
            "Paper Trading",
            "Live Broker (Guarded)",
        ]
    )

    with forecast_tab:
        render_xgboost_tab(store, forecast_engine, ctx, forecasts, errors)
    with transformer_tab:
        render_transformer_tab(store, transformer_engine, ctx)
    with signal_tab:
        render_signals_tab(signals)
    with paper_tab:
        render_paper_trading_tab(store, paper, ctx, signals)
    with live_tab:
        render_live_broker_tab(store, ctx)


if __name__ == "__main__":
    main()

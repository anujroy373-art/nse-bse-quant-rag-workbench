"""Daily OHLCV ingestion from Yahoo Finance cached in SQLite WAL storage."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from config import settings


class MarketDataError(RuntimeError):
    pass


def apply_split_adjustment(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply consistent corporate-action ratio (adj_close / close) to OHLC when available.

    Prevents stock splits and bonus issues from injecting artificial 50-80% crashes into
    return features, volatility estimates, and ML holdout targets while keeping volume
    nonnegative. Falls back cleanly to reported OHLC when adj_close is missing.
    """
    if frame is None or frame.empty:
        return pd.DataFrame() if frame is None else frame.copy()
    out = frame.copy()
    if "adj_close" not in out.columns or "close" not in out.columns:
        return out
    close = pd.to_numeric(out["close"], errors="coerce")
    adj = pd.to_numeric(out["adj_close"], errors="coerce")
    valid = close.notna() & adj.notna() & (close > 0) & (adj > 0)
    if not valid.all():
        return out
    factor = (adj / close).astype(float)
    if not np.isfinite(factor).all():
        return out
    for col in ("open", "high", "low", "close"):
        if col in out.columns:
            vals = pd.to_numeric(out[col], errors="coerce")
            out[col] = vals * factor
    return out


class MarketStore:
    def __init__(self, path: str | Path | None = None):
        self.path = str(path or settings.data_dir / "market.sqlite3")
        with self._conn() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                """CREATE TABLE IF NOT EXISTS prices (
                    symbol TEXT NOT NULL,
                    trade_date TEXT NOT NULL,
                    open REAL,
                    high REAL,
                    low REAL,
                    close REAL NOT NULL,
                    adj_close REAL,
                    volume INTEGER,
                    PRIMARY KEY(symbol, trade_date)
                )"""
            )
            db.execute("CREATE INDEX IF NOT EXISTS price_symbol_date ON prices(symbol, trade_date)")

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path, timeout=30)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def symbols(self) -> list[str]:
        with self._conn() as db:
            return [r[0] for r in db.execute("SELECT DISTINCT symbol FROM prices ORDER BY symbol")]

    def status(self) -> pd.DataFrame:
        with self._conn() as db:
            return pd.read_sql_query(
                """SELECT symbol, MIN(trade_date) AS first_date,
                   MAX(trade_date) AS last_date, COUNT(*) AS rows
                   FROM prices GROUP BY symbol ORDER BY symbol""",
                db,
            )

    def get_latest_prices(self, symbols: list[str] | None = None) -> dict[str, tuple[float, str]]:
        """Fetch latest (close, trade_date) per symbol in a single indexed SQL query."""
        with self._conn() as db:
            if symbols is not None:
                unique = list(dict.fromkeys(symbols))
                if not unique:
                    return {}
                placeholders = ",".join("?" for _ in unique)
                query = f"""
                    SELECT p.symbol, p.close, p.trade_date
                    FROM prices p
                    INNER JOIN (
                        SELECT symbol, MAX(trade_date) AS max_date
                        FROM prices
                        WHERE symbol IN ({placeholders})
                        GROUP BY symbol
                    ) latest
                    ON p.symbol = latest.symbol AND p.trade_date = latest.max_date
                """
                rows = db.execute(query, unique).fetchall()
            else:
                rows = db.execute(
                    """
                    SELECT p.symbol, p.close, p.trade_date
                    FROM prices p
                    INNER JOIN (
                        SELECT symbol, MAX(trade_date) AS max_date
                        FROM prices
                        GROUP BY symbol
                    ) latest
                    ON p.symbol = latest.symbol AND p.trade_date = latest.max_date
                    """
                ).fetchall()
        return {str(sym): (float(close), str(trade_date)) for sym, close, trade_date in rows}

    def save(self, symbol: str, history: pd.DataFrame) -> int:
        if history is None or history.empty:
            raise MarketDataError(f"No history returned for {symbol}.")
        df = history.copy()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [col[0] for col in df.columns]
        if "Close" not in df.columns:
            raise MarketDataError("Yahoo Finance response did not contain a Close column.")
        rows = []
        for idx, row in df.iterrows():
            if pd.isna(row.get("Close")):
                continue
            try:
                day = pd.Timestamp(idx).date().isoformat()

                def num(field: str):
                    val = row.get(field)
                    return None if val is None or pd.isna(val) else float(val)

                vol = num("Volume")
                rows.append(
                    (
                        symbol,
                        day,
                        num("Open"),
                        num("High"),
                        num("Low"),
                        num("Close"),
                        num("Adj Close"),
                        int(vol) if vol is not None else None,
                    )
                )
            except (TypeError, ValueError) as exc:
                raise MarketDataError(f"Unexpected price row for {symbol}: {exc}") from exc
        if not rows:
            raise MarketDataError(f"No valid daily closing prices were returned for {symbol}.")
        with self._conn() as db:
            db.executemany(
                """INSERT INTO prices
                   (symbol, trade_date, open, high, low, close, adj_close, volume)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(symbol, trade_date) DO UPDATE SET
                   open=excluded.open, high=excluded.high, low=excluded.low,
                   close=excluded.close, adj_close=excluded.adj_close, volume=excluded.volume""",
                rows,
            )
        return len(rows)

    def get(self, symbol: str, start: str | None = None, end: str | None = None) -> pd.DataFrame:
        statement = "SELECT trade_date, open, high, low, close, adj_close, volume FROM prices WHERE symbol=?"
        args: list[str] = [symbol]
        if start:
            statement += " AND trade_date>=?"
            args.append(start)
        if end:
            statement += " AND trade_date<=?"
            args.append(end)
        statement += " ORDER BY trade_date"
        with self._conn() as db:
            return pd.read_sql_query(statement, db, params=args)


def download_daily(symbol: str, period: str = "1y") -> pd.DataFrame:
    if period not in {"6mo", "1y", "2y", "5y", "10y", "max"}:
        raise ValueError("Unsupported history period.")
    try:
        import yfinance as yf

        data = yf.Ticker(symbol).history(
            period=period,
            interval="1d",
            auto_adjust=False,
            actions=False,
            raise_errors=True,
            timeout=25,
        )
    except Exception as exc:
        raise MarketDataError(f"Yahoo Finance download failed for {symbol}: {exc}") from exc
    if data is None or data.empty:
        raise MarketDataError(
            f"Yahoo Finance has no daily data for {symbol}. Check ticker/exchange or try later."
        )
    return data

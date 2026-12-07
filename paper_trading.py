"""Persistent virtual portfolio in SQLite WAL mode with atomic risk checks."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timezone
import math
from pathlib import Path
import sqlite3
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from config import settings
from market_data import MarketStore

STARTING_CASH = 100_000.0
SIM_FEE_RATE = 0.0010
SIM_SLIPPAGE = 0.0005
MAX_POSITION_FRACTION = 0.30
MAX_AUTO_BUY_FRACTION = 0.05
MAX_ORDER_NOTIONAL = 20_000.0


class PaperTradeError(ValueError):
    pass


class PaperLedger:
    def __init__(self, store: MarketStore, path: str | Path | None = None):
        self.store = store
        self.path = str(path or settings.data_dir / "paper_trades.sqlite3")
        with self._conn() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                """CREATE TABLE IF NOT EXISTS account (
                    id INTEGER PRIMARY KEY CHECK(id=1),
                    cash REAL NOT NULL,
                    realized_pnl REAL NOT NULL DEFAULT 0
                )"""
            )
            db.execute("INSERT OR IGNORE INTO account(id, cash) VALUES(1, ?)", (STARTING_CASH,))
            db.execute(
                """CREATE TABLE IF NOT EXISTS positions (
                    symbol TEXT PRIMARY KEY,
                    quantity INTEGER NOT NULL CHECK(quantity>=0),
                    average_cost REAL NOT NULL CHECK(average_cost>=0)
                )"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS orders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    reference_close REAL NOT NULL,
                    fill_price REAL NOT NULL,
                    fee REAL NOT NULL,
                    total REAL NOT NULL,
                    source TEXT NOT NULL,
                    signal_key TEXT UNIQUE,
                    as_of TEXT NOT NULL
                )"""
            )

    @contextmanager
    def _conn(self):
        db = sqlite3.connect(self.path, timeout=30)
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def _latest(self, symbol: str) -> tuple[float, str]:
        if not (symbol.endswith(".NS") or symbol.endswith(".BO")) or symbol.startswith("^"):
            raise PaperTradeError("Paper trading supports NSE/BSE equities, not indices.")
        latest_map = self.store.get_latest_prices([symbol])
        if symbol not in latest_map:
            raise PaperTradeError(f"No cached price for {symbol}. Download history first.")
        px, as_of = latest_map[symbol]
        if not math.isfinite(px) or px <= 0:
            raise PaperTradeError("Invalid cached closing price.")
        age = (datetime.now(ZoneInfo("Asia/Kolkata")).date() - date.fromisoformat(as_of)).days
        if age < 0 or age > 10:
            raise PaperTradeError(f"Last cached price for {symbol} is from {as_of}. Refresh first.")
        return px, as_of

    def snapshot(self) -> dict:
        with self._conn() as db:
            cash, realized = db.execute(
                "SELECT cash, realized_pnl FROM account WHERE id=1"
            ).fetchone()
            rows = db.execute(
                "SELECT symbol, quantity, average_cost FROM positions WHERE quantity>0 ORDER BY symbol"
            ).fetchall()

        latest_prices = self.store.get_latest_prices([sym for sym, _, _ in rows]) if rows else {}
        holdings = []
        market_value = 0.0
        for symbol, qty, average in rows:
            mark, as_of = latest_prices.get(symbol, (float(average), "unknown"))
            value = mark * qty
            market_value += value
            holdings.append(
                {
                    "symbol": symbol,
                    "quantity": int(qty),
                    "average_cost": round(average, 2),
                    "last_cached_close": round(mark, 2),
                    "market_value": round(value, 2),
                    "unrealized_pnl": round(qty * (mark - average), 2),
                    "as_of": as_of,
                }
            )
        return {
            "cash": round(cash, 2),
            "realized_pnl": round(realized, 2),
            "market_value": round(market_value, 2),
            "equity": round(cash + market_value, 2),
            "holdings": holdings,
        }

    def orders(self, limit: int = 100) -> pd.DataFrame:
        with self._conn() as db:
            return pd.read_sql_query(
                """SELECT created_at, symbol, side, quantity, reference_close,
                   fill_price, fee, total, source, as_of, signal_key
                   FROM orders ORDER BY id DESC LIMIT ?""",
                db,
                params=[max(1, min(limit, 1000))],
            )

    def trade(
        self,
        symbol: str,
        side: str,
        quantity: int = 1,
        source: str = "manual",
        signal_key: str | None = None,
    ) -> dict[str, Any]:
        side = side.upper().strip()
        if side not in {"BUY", "SELL"}:
            raise PaperTradeError("Order side must be BUY or SELL.")
        if isinstance(quantity, bool) or not isinstance(quantity, int) or not 1 <= quantity <= 1000:
            raise PaperTradeError("Quantity must be a positive integer (maximum 1000).")
        if source not in {"manual", "auto"}:
            raise PaperTradeError("Unsupported order source.")
        if source == "auto" and not signal_key:
            raise PaperTradeError("Automated paper orders require an idempotency signal key.")

        price, as_of = self._latest(symbol)
        fill_price = price * (1 + SIM_SLIPPAGE if side == "BUY" else 1 - SIM_SLIPPAGE)
        notional = fill_price * quantity
        fee = notional * SIM_FEE_RATE
        if notional > MAX_ORDER_NOTIONAL:
            raise PaperTradeError(f"Single paper order limit is ₹{MAX_ORDER_NOTIONAL:,.0f}.")

        with self._conn() as db:
            db.execute("BEGIN IMMEDIATE")
            if signal_key and db.execute(
                "SELECT id FROM orders WHERE signal_key=?", (signal_key,)
            ).fetchone():
                raise PaperTradeError("This automatic paper signal has already executed.")

            cash, realized = db.execute(
                "SELECT cash, realized_pnl FROM account WHERE id=1"
            ).fetchone()
            open_positions = db.execute(
                "SELECT symbol, quantity, average_cost FROM positions WHERE quantity>0"
            ).fetchall()
            pos_map = {sym: (int(qty), float(avg_c)) for sym, qty, avg_c in open_positions}
            old_qty, avg = pos_map.get(symbol, (0, 0.0))

            if side == "BUY":
                latest_map = (
                    self.store.get_latest_prices([pos_sym for pos_sym, _, _ in open_positions])
                    if open_positions
                    else {}
                )
                market_value = 0.0
                held_value = 0.0
                for pos_sym, pos_qty, pos_avg in open_positions:
                    mark = price if pos_sym == symbol else latest_map.get(pos_sym, (pos_avg, ""))[0]
                    val = mark * pos_qty
                    market_value += val
                    if pos_sym == symbol:
                        held_value = val
                equity = cash + market_value
                if held_value + notional > MAX_POSITION_FRACTION * equity:
                    raise PaperTradeError(
                        "Paper position concentration limit exceeded (30% of equity)."
                    )
                if source == "auto" and notional > MAX_AUTO_BUY_FRACTION * equity:
                    raise PaperTradeError("Automated paper buy limit is 5% of equity per order.")
                if notional + fee > cash:
                    raise PaperTradeError("Insufficient virtual cash.")
                next_cash = cash - notional - fee
                next_qty = old_qty + quantity
                new_avg = (avg * old_qty + notional + fee) / next_qty
            else:
                if old_qty < quantity:
                    raise PaperTradeError("Cannot sell more virtual shares than you own.")
                next_cash = cash + notional - fee
                next_qty = old_qty - quantity
                new_avg = avg if next_qty else 0.0
                realized += (fill_price - avg) * quantity - fee

            db.execute(
                "UPDATE account SET cash=?, realized_pnl=? WHERE id=1",
                (next_cash, realized),
            )
            db.execute(
                """INSERT INTO positions(symbol, quantity, average_cost) VALUES(?, ?, ?)
                   ON CONFLICT(symbol) DO UPDATE SET
                   quantity=excluded.quantity, average_cost=excluded.average_cost""",
                (symbol, next_qty, new_avg),
            )
            db.execute(
                """INSERT INTO orders(
                       created_at, symbol, side, quantity, reference_close,
                       fill_price, fee, total, source, signal_key, as_of
                   ) VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    datetime.now(timezone.utc).isoformat(),
                    symbol,
                    side,
                    quantity,
                    price,
                    fill_price,
                    fee,
                    notional,
                    source,
                    signal_key,
                    as_of,
                ),
            )
            order_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]

        return {
            "order_id": order_id,
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "price": round(fill_price, 2),
            "fees": round(fee, 2),
            "as_of": as_of,
            "mode": "PAPER",
        }

    def reset(self) -> None:
        with self._conn() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM orders")
            db.execute("DELETE FROM positions")
            db.execute("UPDATE account SET cash=?, realized_pnl=0 WHERE id=1", (STARTING_CASH,))

"""Optional, fail-closed Zerodha Kite Connect cash-equity LIMIT order gateway.

No ML model or chatbot route automatically triggers live orders. Failed submissions
record an UNKNOWN audit state and block duplicate retries via primary-key request IDs.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, time, timezone
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
from zoneinfo import ZoneInfo

from config import settings

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
LIVE_MAX_NOTIONAL = 5_000.0
LIVE_MAX_QUANTITY = 5
MAX_PRICE_DEVIATION = 0.03
MAX_QUOTE_AGE_SECONDS = 90


class LiveTradeError(RuntimeError):
    pass


def enabled() -> bool:
    return (
        os.getenv("LIVE_TRADING_ENABLED", "false").strip().lower() == "true"
        and os.getenv("KITE_COMPLIANCE_ACK", "false").strip().lower() == "true"
    )


def _symbol(symbol: str) -> tuple[str, str]:
    m = re.fullmatch(r"([A-Z0-9&-]{2,24})\.(NS|BO)", symbol.strip().upper())
    if not m:
        raise LiveTradeError("Live orders require an explicit NSE/BSE equity ticker, e.g. TCS.NS.")
    return ("NSE" if m.group(2) == "NS" else "BSE"), m.group(1)


def _market_open() -> bool:
    now = datetime.now(IST)
    return now.weekday() < 5 and time(9, 20) <= now.time() <= time(15, 20)


def _as_ist(value) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        dt = datetime.fromisoformat(value)
    else:
        raise LiveTradeError("Broker quote is missing a valid timestamp; fail closed.")
    return dt.replace(tzinfo=IST) if dt.tzinfo is None else dt.astimezone(IST)


@dataclass(frozen=True)
class Preview:
    symbol: str
    exchange: str
    tradingsymbol: str
    side: str
    quantity: int
    limit_price: float
    last_traded_price: float
    quote_time: str
    created_at: str
    estimate_notional: float


class KiteBroker:
    def __init__(self, audit_path: str | Path | None = None, kite=None):
        if not enabled():
            raise LiveTradeError(
                "Live trading is disabled. Both LIVE_TRADING_ENABLED and KITE_COMPLIANCE_ACK must be true in .env."
            )
        if kite is None:
            key = os.getenv("KITE_API_KEY", "")
            token = os.getenv("KITE_ACCESS_TOKEN", "")
            if not key or not token:
                raise LiveTradeError("Set KITE_API_KEY and KITE_ACCESS_TOKEN in your private .env file.")
            try:
                from kiteconnect import KiteConnect
            except ImportError as exc:
                raise LiveTradeError(
                    "Install optional broker dependency: pip install -r requirements-trading.txt"
                ) from exc
            kite = KiteConnect(api_key=key)
            kite.set_access_token(token)
        self.kite = kite
        self.audit_path = str(audit_path or settings.data_dir / "live_order_audit.sqlite3")
        with self._conn() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                """CREATE TABLE IF NOT EXISTS attempts (
                    request_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    limit_price REAL NOT NULL,
                    state TEXT NOT NULL,
                    broker_order_id TEXT,
                    info TEXT NOT NULL DEFAULT ''
                )"""
            )

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.audit_path, timeout=30)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def preview(self, symbol: str, side: str, quantity: int, limit_price: float) -> Preview:
        if not _market_open():
            raise LiveTradeError(
                "Live orders are disabled outside weekday 09:20-15:20 IST. Exchange holidays may impose further restrictions."
            )
        exchange, ticker = _symbol(symbol)
        side = side.upper()
        if side not in {"BUY", "SELL"}:
            raise LiveTradeError("Only BUY/SELL cash-equity orders are supported.")
        if not isinstance(quantity, int) or isinstance(quantity, bool) or not 1 <= quantity <= LIVE_MAX_QUANTITY:
            raise LiveTradeError(f"Quantity must be between 1 and {LIVE_MAX_QUANTITY}.")
        if (
            not math.isfinite(limit_price)
            or limit_price <= 0
            or abs(limit_price * 100 - round(limit_price * 100)) > 1e-6
        ):
            raise LiveTradeError("Limit price must be a positive number with at most 2 decimal places.")
        if quantity * limit_price > LIVE_MAX_NOTIONAL:
            raise LiveTradeError(f"Live order notional cap is ₹{LIVE_MAX_NOTIONAL:,.0f}.")

        key = f"{exchange}:{ticker}"
        try:
            quote = self.kite.quote([key])[key]
        except Exception as exc:
            raise LiveTradeError(f"Broker quote failed; no order sent. {exc}") from exc

        quote_time = _as_ist(quote.get("timestamp") or quote.get("exchange_timestamp"))
        now = datetime.now(IST)
        age = (now - quote_time).total_seconds()
        if not -5 <= age <= MAX_QUOTE_AGE_SECONDS:
            raise LiveTradeError(f"Broker quote is stale ({age:.0f} seconds). No order sent.")
        last = float(quote["last_price"])
        if not math.isfinite(last) or last <= 0:
            raise LiveTradeError("Invalid broker live quote.")
        if abs(limit_price - last) / last > MAX_PRICE_DEVIATION:
            raise LiveTradeError("Limit price differs from the broker quote by more than 3%.")

        if side == "BUY":
            try:
                equity = self.kite.margins()["equity"]
                cash = float(equity["available"]["live_balance"])
            except Exception as exc:
                raise LiveTradeError(f"Cannot verify available broker cash; no order sent. {exc}") from exc
            if cash < limit_price * quantity * 1.02:
                raise LiveTradeError("Broker account lacks sufficient verified available funds plus buffer.")
        else:
            try:
                holdings = self.kite.holdings()
                held = sum(
                    int(h.get("quantity", 0))
                    for h in holdings
                    if h.get("tradingsymbol") == ticker and h.get("exchange") == exchange
                )
            except Exception as exc:
                raise LiveTradeError(f"Cannot verify available broker holdings; no order sent. {exc}") from exc
            if held < quantity:
                raise LiveTradeError("Broker holdings do not cover the requested sell quantity.")

        return Preview(
            symbol=symbol,
            exchange=exchange,
            tradingsymbol=ticker,
            side=side,
            quantity=quantity,
            limit_price=round(limit_price, 2),
            last_traded_price=round(last, 2),
            quote_time=quote_time.isoformat(),
            created_at=now.isoformat(),
            estimate_notional=round(limit_price * quantity, 2),
        )

    def submit_after_human_confirmation(
        self,
        preview: Preview,
        request_id: str,
        typed_approval: str,
        acknowledged: bool,
    ) -> dict:
        expected = f"LIVE {preview.side} {preview.symbol} {preview.quantity}"
        if not acknowledged or typed_approval != expected:
            raise LiveTradeError("The required explicit human approval was not provided.")
        if not re.fullmatch(r"[a-f0-9]{32}", request_id):
            raise LiveTradeError("Invalid unique confirmation ID.")
        if (datetime.now(IST) - _as_ist(preview.created_at)).total_seconds() > 90:
            raise LiveTradeError("Live-order preview expired; request a new preview.")

        checked = self.preview(preview.symbol, preview.side, preview.quantity, preview.limit_price)
        if checked.exchange != preview.exchange or checked.tradingsymbol != preview.tradingsymbol:
            raise LiveTradeError("Preview changed; not sending order.")

        with self._conn() as db:
            try:
                db.execute(
                    """INSERT INTO attempts(
                           request_id, created_at, symbol, side, quantity, limit_price, state
                       ) VALUES(?, ?, ?, ?, ?, ?, ?)""",
                    (
                        request_id,
                        datetime.now(timezone.utc).isoformat(),
                        preview.symbol,
                        preview.side,
                        preview.quantity,
                        preview.limit_price,
                        "SUBMITTING",
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise LiveTradeError("This broker request was already attempted. Do not retry.") from exc

        try:
            order_id = self.kite.place_order(
                variety=self.kite.VARIETY_REGULAR,
                exchange=preview.exchange,
                tradingsymbol=preview.tradingsymbol,
                transaction_type=preview.side,
                quantity=preview.quantity,
                product=self.kite.PRODUCT_CNC,
                order_type=self.kite.ORDER_TYPE_LIMIT,
                price=preview.limit_price,
                validity=self.kite.VALIDITY_DAY,
            )
        except Exception as exc:
            logger.error("Live broker submission failed (request_id=%s): %s", request_id, exc)
            with self._conn() as db:
                db.execute(
                    "UPDATE attempts SET state='UNKNOWN', info=? WHERE request_id=?",
                    (str(exc)[:300], request_id),
                )
            raise LiveTradeError(
                "Order outcome UNKNOWN. Check broker order book before any further action; "
                f"never automatically retry. Cause: {exc}"
            ) from exc

        with self._conn() as db:
            db.execute(
                "UPDATE attempts SET state='SUBMITTED', broker_order_id=? WHERE request_id=?",
                (str(order_id), request_id),
            )
        logger.info("Live order submitted (request_id=%s, broker_order_id=%s)", request_id, order_id)
        return {
            "state": "SUBMITTED",
            "broker_order_id": str(order_id),
            "warning": "Order acknowledgement is not a fill. Verify status in your broker's order book.",
        }

    def attempts(self):
        with self._conn() as db:
            return db.execute(
                """SELECT created_at, symbol, side, quantity, limit_price,
                   state, broker_order_id, info
                   FROM attempts ORDER BY created_at DESC LIMIT 30"""
            ).fetchall()

"""Stock ticker aliases, exchange normalization, and regex extraction."""
from __future__ import annotations

import re

ALIASES: dict[str, tuple[str, ...]] = {
    "^NSEBANK": ("nifty bank", "bank nifty", "nifty banking", "niftybank"),
    "^CNXIT": ("nifty it", "nifty information technology"),
    "^NSEI": ("nifty 50", "nifty50", "nifty fifty", "nifty index"),
    "^BSESN": ("sensex", "bse sensex"),
    "TCS.NS": ("tcs", "tata consultancy services"),
    "INFY.NS": ("infosys", "infy"),
    "RELIANCE.NS": ("reliance industries", "reliance", "ril"),
    "HDFCBANK.NS": ("hdfc bank", "hdfcbank"),
    "ICICIBANK.NS": ("icici bank", "icicibank"),
    "SBIN.NS": ("sbi", "state bank of india", "sbin"),
    "WIPRO.NS": ("wipro",),
    "HCLTECH.NS": ("hcl technologies", "hcltech"),
    "ITC.NS": ("itc",),
    "BHARTIARTL.NS": ("bharti airtel", "airtel", "bhartiartl"),
    "TATAMOTORS.NS": ("tata motors", "tatamotors"),
    "MARUTI.NS": ("maruti suzuki", "maruti"),
    "LT.NS": ("larsen and toubro", "l&t", "larsen & toubro", "lt"),
    "KOTAKBANK.NS": ("kotak mahindra bank", "kotak bank", "kotakbank"),
    "AXISBANK.NS": ("axis bank", "axisbank"),
    "BAJFINANCE.NS": ("bajaj finance", "bajfinance"),
    "BAJAJFINSV.NS": ("bajaj finserv", "bajajfinsv"),
    "HINDUNILVR.NS": ("hindustan unilever", "hindunilvr", "hul"),
    "ASIANPAINT.NS": ("asian paints", "asianpaint"),
    "TITAN.NS": ("titan", "titan company"),
    "SUNPHARMA.NS": ("sun pharma", "sun pharmaceutical", "sunpharma"),
    "CIPLA.NS": ("cipla",),
    "DRREDDY.NS": ("dr reddy", "dr reddy's", "drreddy"),
    "TECHM.NS": ("tech mahindra", "techm"),
    "ULTRACEMCO.NS": ("ultratech cement", "ultracemco"),
    "NTPC.NS": ("ntpc",),
    "POWERGRID.NS": ("power grid", "powergrid"),
    "ONGC.NS": ("oil and natural gas corporation", "ongc"),
    "COALINDIA.NS": ("coal india", "coalindia"),
    "ADANIPORTS.NS": ("adani ports", "adaniports"),
    "JSWSTEEL.NS": ("jsw steel", "jswsteel"),
    "TATASTEEL.NS": ("tata steel", "tatasteel"),
    "M&M.NS": ("mahindra and mahindra", "mahindra & mahindra", "m&m"),
    "EICHERMOT.NS": ("eicher motors", "eichermot"),
    "TRENT.NS": ("trent",),
    "BEL.NS": ("bharat electronics", "bel"),
    "GRASIM.NS": ("grasim",),
    "APOLLOHOSP.NS": ("apollo hospitals", "apollohosp"),
    "NESTLEIND.NS": ("nestle india", "nestleind"),
    "HINDALCO.NS": ("hindalco",),
    "HDFCLIFE.NS": ("hdfc life", "hdfclife"),
    "SBILIFE.NS": ("sbi life", "sbilife"),
    "INDUSINDBK.NS": ("indusind bank", "indusindbk"),
    "HEROMOTOCO.NS": ("hero motocorp", "heromotoco"),
    "ADANIENT.NS": ("adani enterprises", "adanient"),
    "ETERNAL.NS": ("eternal", "zomato"),
}

POPULAR_NSE: dict[str, str] = {
    "TCS": "Tata Consultancy Services",
    "INFY": "Infosys",
    "RELIANCE": "Reliance Industries",
    "HDFCBANK": "HDFC Bank",
    "ICICIBANK": "ICICI Bank",
    "SBIN": "State Bank of India",
    "WIPRO": "Wipro",
    "HCLTECH": "HCLTech",
    "TECHM": "Tech Mahindra",
    "ITC": "ITC",
    "BHARTIARTL": "Bharti Airtel",
    "TATAMOTORS": "Tata Motors",
    "MARUTI": "Maruti Suzuki",
    "LT": "Larsen & Toubro",
    "KOTAKBANK": "Kotak Mahindra Bank",
    "AXISBANK": "Axis Bank",
    "BAJFINANCE": "Bajaj Finance",
    "BAJAJFINSV": "Bajaj Finserv",
    "HINDUNILVR": "Hindustan Unilever",
    "ASIANPAINT": "Asian Paints",
    "TITAN": "Titan",
    "SUNPHARMA": "Sun Pharma",
    "CIPLA": "Cipla",
    "DRREDDY": "Dr. Reddy's Laboratories",
    "ULTRACEMCO": "UltraTech Cement",
    "NTPC": "NTPC",
    "POWERGRID": "Power Grid Corporation",
    "ONGC": "ONGC",
    "COALINDIA": "Coal India",
    "ADANIPORTS": "Adani Ports",
    "JSWSTEEL": "JSW Steel",
    "TATASTEEL": "Tata Steel",
    "M&M": "Mahindra & Mahindra",
    "EICHERMOT": "Eicher Motors",
    "TRENT": "Trent",
    "BEL": "Bharat Electronics",
    "GRASIM": "Grasim Industries",
    "APOLLOHOSP": "Apollo Hospitals",
    "NESTLEIND": "Nestle India",
    "HINDALCO": "Hindalco",
    "HDFCLIFE": "HDFC Life",
    "SBILIFE": "SBI Life",
    "INDUSINDBK": "IndusInd Bank",
    "HEROMOTOCO": "Hero MotoCorp",
    "ADANIENT": "Adani Enterprises",
    "ETERNAL": "Eternal (formerly Zomato)",
}

BATCH_PRESETS: dict[str, list[str]] = {
    "Starter 5": ["TCS", "INFY", "RELIANCE", "HDFCBANK", "ICICIBANK"],
    "IT companies": ["TCS", "INFY", "WIPRO", "HCLTECH", "TECHM"],
    "Banks": ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK"],
    "Diversified 20": list(POPULAR_NSE)[:20],
}

# Matches explicit NSE/BSE suffixes including numeric BSE codes (e.g., 500325.BO).
EXPLICIT_TICKER_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z0-9][A-Za-z0-9&-]{0,23}\.(?:NS|BO))(?![A-Za-z0-9])",
    re.I,
)


def normalize_symbol(value: str, exchange: str = "NSE") -> str:
    """Convert a raw NSE/BSE ticker or alias to Yahoo Finance notation."""
    raw = value.strip().upper()
    if not raw:
        raise ValueError("Please enter a stock ticker.")
    for sym, names in ALIASES.items():
        if raw == sym:
            return sym
        if raw in (name.upper() for name in names):
            if exchange.upper() == "BSE" and sym.endswith(".NS"):
                return sym[:-3] + ".BO"
            return sym
    if raw.startswith("^") and re.fullmatch(r"\^[A-Z0-9]{2,20}", raw):
        return raw
    if re.fullmatch(r"[A-Z0-9&-]{1,24}\.(NS|BO)", raw):
        return raw
    if not re.fullmatch(r"[A-Z0-9&-]{1,24}", raw):
        raise ValueError("Enter a ticker such as TCS, INFY, RELIANCE, or 500325.BO.")
    return f"{raw}.{'BO' if exchange.upper() == 'BSE' else 'NS'}"


def extract_symbols(question: str, available: list[str] | None = None) -> list[str]:
    """Extract ordered, deduplicated NSE/BSE symbols from natural language text."""
    hits: list[tuple[int, str]] = []
    masked = list(question)
    for m in EXPLICIT_TICKER_RE.finditer(question):
        hits.append((m.start(), m.group(1).upper()))
        for j in range(m.start(), m.end()):
            masked[j] = " "
    rest = "".join(masked)

    for symbol, words in ALIASES.items():
        for word in words:
            match = re.search(
                r"(?<![A-Za-z0-9])" + re.escape(word) + r"(?![A-Za-z0-9])",
                rest,
                re.I,
            )
            if match:
                hits.append((match.start(), symbol))
                break

    known = set(available or [])
    for m in re.finditer(r"\b[A-Z][A-Z0-9&-]{1,23}\b", rest):
        code = m.group(0)
        for candidate in (code + ".NS", code + ".BO"):
            if candidate in known:
                hits.append((m.start(), candidate))
                break

    found: list[str] = []
    for _, symbol in sorted(hits, key=lambda x: x[0]):
        if symbol not in found:
            found.append(symbol)
    return found[:8]


def parse_symbol_list(value: str | list[str], exchange: str = "NSE", limit: int = 25) -> list[str]:
    """Validate and deduplicate multi-company ticker inputs without network calls."""
    parts = re.split(r"[,;\n]+", value) if isinstance(value, str) else value
    result: list[str] = []
    for part in parts:
        if not part or not str(part).strip():
            continue
        symbol = normalize_symbol(str(part), exchange)
        if symbol not in result:
            result.append(symbol)
        if len(result) > limit:
            raise ValueError(
                f"Select a maximum of {limit} symbols per batch. Use smaller batches for reliability."
            )
    return result

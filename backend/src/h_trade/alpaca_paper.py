"""
Tiny Alpaca client that can ONLY talk to the paper (fake money) endpoint.

There is no live URL anywhere in this code on purpose. Going live is a separate, deliberate change
for Colin to make himself, with his own live keys.

Keys come from .env (repo root or backend/):
  ALPACA_PAPER_API_KEY=PK...
  ALPACA_PAPER_SECRET_KEY=...
"""
from __future__ import annotations

import os

import requests

from src.i_pipeline import paths

PAPER_BASE_URL = "https://paper-api.alpaca.markets"
DATA_BASE_URL = "https://data.alpaca.markets"


class PaperOnlyError(RuntimeError):
    pass


def paper_keys() -> tuple[str, str] | None:
    try:
        from dotenv import load_dotenv
        load_dotenv(paths.backend_dir.parent / ".env")
        load_dotenv(paths.backend_dir / ".env")
    except Exception:
        pass
    key = (os.getenv("ALPACA_PAPER_API_KEY") or "").strip()
    secret = (os.getenv("ALPACA_PAPER_SECRET_KEY") or "").strip()
    if not key or not secret:
        return None
    # alpaca live keys start with "AK", paper keys with "PK". refuse anything that isn't paper.
    if not key.startswith("PK"):
        raise PaperOnlyError("ALPACA_PAPER_API_KEY does not look like a paper key (should start with PK). refusing.")
    return key, secret


class AlpacaPaper:
    def __init__(self, key: str, secret: str, timeout: float = 20.0):
        self.s = requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})
        self.timeout = timeout

    def _req(self, method: str, path: str, base: str = PAPER_BASE_URL, **kw):
        r = self.s.request(method, base + path, timeout=self.timeout, **kw)
        if r.status_code >= 400:
            raise RuntimeError(f"alpaca {method} {path} -> {r.status_code}: {r.text[:300]}")
        return r.json() if r.content else None

    def account(self) -> dict:
        return self._req("GET", "/v2/account")

    def clock(self) -> dict:
        return self._req("GET", "/v2/clock")

    def calendar(self, start: str, end: str) -> list[dict]:
        """Trading sessions between two dates (YYYY-MM-DD): [{date, open, close}], holidays left out."""
        return self._req("GET", "/v2/calendar", params={"start": start, "end": end})

    def positions(self) -> list[dict]:
        return self._req("GET", "/v2/positions")

    def open_orders(self) -> list[dict]:
        return self._req("GET", "/v2/orders", params={"status": "open", "limit": 500})

    def orders_since(self, after_iso: str) -> list[dict]:
        """Every order (open, filled, cancelled, expired) submitted after a UTC time, newest first."""
        return self._req("GET", "/v2/orders", params={"status": "all", "after": after_iso, "limit": 500,
                                                       "direction": "desc"})

    def asset(self, symbol: str) -> dict | None:
        try:
            return self._req("GET", f"/v2/assets/{symbol}")
        except RuntimeError:
            return None

    def latest_price(self, symbol: str) -> float | None:
        """Last trade price from the free IEX feed."""
        try:
            d = self._req("GET", f"/v2/stocks/{symbol}/trades/latest", base=DATA_BASE_URL, params={"feed": "iex"})
            return float(d["trade"]["p"])
        except Exception:
            return None

    def cancel_order(self, order_id: str):
        return self._req("DELETE", f"/v2/orders/{order_id}")

    def cancel_all_orders(self):
        return self._req("DELETE", "/v2/orders")

    def close_position(self, symbol: str):
        return self._req("DELETE", f"/v2/positions/{symbol}")

    def submit_market_order(self, symbol: str, side: str, client_order_id: str, qty: float | str | None = None,
                            notional: float | None = None) -> dict:
        """Market day order. Sent after the close it waits and fills at the next open. Fractional qty or a
        dollar notional is allowed for market day orders on fractionable assets."""
        body = {"symbol": symbol, "side": side, "type": "market", "time_in_force": "day",
                "client_order_id": client_order_id}
        if notional is not None:
            body["notional"] = f"{notional:.2f}"
        elif isinstance(qty, str):
            body["qty"] = qty.lstrip("-")   # the broker's own position qty, sent exactly (closes the whole holding)
        else:
            body["qty"] = f"{qty:.6f}".rstrip("0").rstrip(".")
        return self._req("POST", "/v2/orders", json=body)

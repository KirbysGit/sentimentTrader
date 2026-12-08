"""Coinbase balances for the dashboard: WATCH ONLY. Read-only (View) API key; this code never places orders,
never moves funds, and refuses to run with a key that is allowed to trade or transfer.

Secrets (Settings > Secrets and variables > Actions):
    COINBASE_API_KEY_NAME     organizations/<org id>/apiKeys/<key id>   (the key's "name" / ID from the CDP portal)
    COINBASE_API_PRIVATE_KEY  the EC private key, -----BEGIN EC PRIVATE KEY----- ... (ECDSA, not Ed25519)

Auth: Coinbase Advanced Trade REST with a CDP JWT (ES256, 2-minute expiry, one per request), signed here with the
`cryptography` package already in requirements. Calls used (all GET, View permission):
    /api/v3/brokerage/key_permissions               must say can_trade = can_transfer = false, or we stop
    /api/v3/brokerage/portfolios                    list portfolios
    /api/v3/brokerage/portfolios/{uuid}?currency=USD   spot positions: value, cost basis, unrealized P&L
Crypto stays out of the signals and the paper book; this is display only.
"""
from __future__ import annotations

import base64
import json
import os
import secrets
import time
from typing import Callable, Dict, Optional

import requests

HOST = "api.coinbase.com"


def configured() -> bool:
    return bool((os.getenv("COINBASE_API_KEY_NAME") or "").strip() and (os.getenv("COINBASE_API_PRIVATE_KEY") or "").strip())


def _b64url(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _private_key_pem() -> bytes:
    k = (os.getenv("COINBASE_API_PRIVATE_KEY") or "").strip().strip('"')
    return k.replace("\\n", "\n").encode()   # pasted with literal \n (as in the CDP json download) or real newlines


def make_jwt(method: str, path: str, key_name: Optional[str] = None, pem: Optional[bytes] = None, now: Optional[int] = None) -> str:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
    key_name = key_name or os.getenv("COINBASE_API_KEY_NAME", "").strip()
    key = serialization.load_pem_private_key(pem or _private_key_pem(), password=None)
    now = int(now or time.time())
    header = {"alg": "ES256", "kid": key_name, "nonce": secrets.token_hex(16), "typ": "JWT"}
    claims = {"iss": "cdp", "sub": key_name, "nbf": now, "exp": now + 120, "uri": f"{method} {HOST}{path}"}
    signing_input = _b64url(json.dumps(header, separators=(",", ":")).encode()) + "." + _b64url(json.dumps(claims, separators=(",", ":")).encode())
    der = key.sign(signing_input.encode(), ec.ECDSA(hashes.SHA256()))
    r, s = decode_dss_signature(der)
    return signing_input + "." + _b64url(r.to_bytes(32, "big") + s.to_bytes(32, "big"))


def _get(path: str, params: Optional[dict] = None, http: Callable = requests.get) -> dict:
    r = http(f"https://{HOST}{path}", params=params, timeout=20,
             headers={"Authorization": f"Bearer {make_jwt('GET', path)}", "Accept": "application/json"})
    if r.status_code != 200:
        raise RuntimeError(f"Coinbase {path} answered {r.status_code}")
    return r.json()


def _num(v) -> Optional[float]:
    if isinstance(v, dict):
        v = v.get("value")
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def fetch(http: Callable = requests.get) -> Dict:
    """Spot positions across all portfolios, summed per asset. {} when not configured."""
    if not configured():
        return {}
    perms = _get("/api/v3/brokerage/key_permissions", http=http)
    if perms.get("can_trade") or perms.get("can_transfer"):
        return {"error": "This Coinbase key can trade or transfer. Make a View-only key; nothing was read."}
    ports = _get("/api/v3/brokerage/portfolios", http=http).get("portfolios", [])
    pos: Dict[str, dict] = {}
    for p in ports:
        if p.get("deleted"):
            continue
        b = _get(f"/api/v3/brokerage/portfolios/{p['uuid']}", params={"currency": "USD"}, http=http).get("breakdown", {})
        for sp in b.get("spot_positions", []):
            a = sp.get("asset", "?")
            x = pos.setdefault(a, {"asset": a, "value": 0.0, "amount": 0.0, "cost_basis": 0.0, "unrealized_pnl": 0.0, "is_cash": bool(sp.get("is_cash"))})
            x["value"] += _num(sp.get("total_balance_fiat")) or 0.0
            x["amount"] += _num(sp.get("total_balance_crypto")) or 0.0
            x["cost_basis"] += _num(sp.get("cost_basis")) or 0.0
            x["unrealized_pnl"] += _num(sp.get("unrealized_pnl")) or 0.0
    rows = sorted((x for x in pos.values() if x["value"] >= 0.01), key=lambda x: -x["value"])
    for x in rows:
        x["pnl_%"] = round(100 * x["unrealized_pnl"] / x["cost_basis"], 2) if x["cost_basis"] > 0 else None
        for k in ("value", "cost_basis", "unrealized_pnl"):
            x[k] = round(x[k], 2)
        x["amount"] = round(x["amount"], 8)
    total = sum(x["value"] for x in rows)
    cost = sum(x["cost_basis"] for x in rows if not x["is_cash"])
    pnl = sum(x["unrealized_pnl"] for x in rows if not x["is_cash"])
    return {"total_value": round(total, 2), "cost_basis": round(cost, 2), "unrealized_pnl": round(pnl, 2),
            "pnl_%": round(100 * pnl / cost, 2) if cost > 0 else None, "positions": rows, "portfolios": len(ports)}

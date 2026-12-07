"""Polite HTTP for free public data sites.

SEC fair-access rules: at most 10 requests/second and a User-Agent that names the requester with a contact
address. We default to a generic project identity (no personal email). Set RTSA_SEC_USER_AGENT in .env
to your own "Name email@domain" if you prefer; SEC may block generic agents that misbehave, never polite ones.
"""
from __future__ import annotations

import os
import time
from typing import Optional

import requests

DEFAULT_UA = "rtsa-research/1.0 (personal research script; contact: set RTSA_SEC_USER_AGENT in .env)"


def user_agent() -> str:
    if not os.getenv("RTSA_SEC_USER_AGENT"):
        try:
            from dotenv import load_dotenv
            from .. import paths
            load_dotenv(paths.backend_dir.parent / ".env")
            load_dotenv(paths.backend_dir / ".env")
        except Exception:
            pass
    return os.getenv("RTSA_SEC_USER_AGENT", "").strip() or DEFAULT_UA


class Polite:
    """requests.Session with a minimum gap between calls and a few retries on 429/5xx."""

    def __init__(self, min_gap: float = 0.12, headers: Optional[dict] = None, retries: int = 4):
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": user_agent(), "Accept-Encoding": "gzip, deflate"})
        if headers:
            self.s.headers.update(headers)
        self.min_gap, self.retries, self._last = min_gap, retries, 0.0

    def _wait(self):
        dt = time.time() - self._last
        if dt < self.min_gap:
            time.sleep(self.min_gap - dt)
        self._last = time.time()

    def request(self, method: str, url: str, **kw) -> requests.Response:
        kw.setdefault("timeout", 60)
        r = None
        for i in range(self.retries + 1):
            self._wait()
            try:
                r = self.s.request(method, url, **kw)
            except requests.RequestException:
                if i == self.retries:
                    raise
                time.sleep(2 ** i)
                continue
            if r.status_code in (429, 500, 502, 503, 504) and i < self.retries:
                time.sleep(float(r.headers.get("Retry-After", 2 ** (i + 1))))
                continue
            return r
        return r

    def get(self, url: str, **kw) -> requests.Response:
        return self.request("GET", url, **kw)

    def post(self, url: str, **kw) -> requests.Response:
        return self.request("POST", url, **kw)

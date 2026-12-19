"""Build the SentimentTrader dashboard site: the static files in /dashboard plus tonight's data.

    python scripts/ci/build_dashboard.py --site ../_site            # encrypted data (needs DASHBOARD_PASSPHRASE)
    python scripts/ci/build_dashboard.py --site ../_site --plain    # local preview only: data.json unencrypted
    --email   also mails new heads-ups on your holdings (HOLDINGS_CSV + ALERT_SMTP_USER/PASS + ALERT_EMAIL_TO)

The site is public (GitHub Pages of a public repo), so in CI the data only ships encrypted: data.enc.json is
AES-256-GCM with a key from DASHBOARD_PASSPHRASE; the browser asks for that passphrase once and remembers it on
that device. Without the secret the site is built with no data and says how to add it. --plain refuses to run
on GitHub Actions so the unencrypted summary can never be published by accident.
Preview locally:  python -m http.server -d ../_site 8000   then open http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(backend_dir))
site_src = backend_dir.parent / "dashboard"


def site_url() -> str:
    if os.getenv("DASHBOARD_URL"):
        return os.environ["DASHBOARD_URL"]
    repo = os.getenv("GITHUB_REPOSITORY", "")
    if "/" in repo:
        owner, name = repo.split("/", 1)
        return f"https://{owner.lower()}.github.io/{name}/"
    return ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, help="output folder (created; old contents replaced)")
    ap.add_argument("--plain", action="store_true", help="write unencrypted data.json (local preview only)")
    ap.add_argument("--email", action="store_true", help="email new heads-ups on your holdings (needs the ALERT_* secrets)")
    a = ap.parse_args(argv)
    if a.plain and os.getenv("GITHUB_ACTIONS"):
        sys.exit("--plain is for local previews: the Pages site is public, so CI only publishes encrypted data")

    from src.n_dashboard import export
    out = Path(a.site).resolve()
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(site_src, out, ignore=shutil.ignore_patterns("*.md"))
    (out / ".nojekyll").write_text("")
    # cache-busting: index.html asks for app.js?v=dev, style.css?v=dev etc.; stamp one hash of those files so a browser
    # never runs yesterday's app.js against tonight's data (it happened once: an empty Flow tab).
    import hashlib
    stamped = ["app.js", "style.css", "brand/glacier.css", "pipeline.js", "source-logos.js", "explorer.js", "inside.js", "explorer.css", "coach.js"]
    ver = hashlib.sha256(b"".join((out / f).read_bytes() for f in stamped)).hexdigest()[:10]
    idx = out / "index.html"
    idx.write_text(idx.read_text(encoding="utf-8").replace("?v=dev", f"?v={ver}"), encoding="utf-8")

    d = export.build()
    sizes = {k: len(json.dumps(v, default=str)) for k, v in d.items()}
    print("dashboard sections (bytes): " + ", ".join(f"{k} {v:,}" for k, v in sizes.items()))
    c = (d.get("holdings") or {}).get("crypto")   # public log: status only, never amounts
    if c is not None:
        print("coinbase: " + (f"not read ({str(c['error'])[:120]})" if c.get("error")
                              else f"ok, {len(c.get('positions', []))} assets in {c.get('portfolios', 0)} portfolio(s)"))
    if d["meta"]["errors"]:
        print("sections that failed (left empty): " + "; ".join(f"{k}: {v}" for k, v in d["meta"]["errors"].items()))
    alerts = (d.get("holdings") or {}).get("alerts", [])
    from src.n_dashboard import holdings
    if a.email:
        try:
            print("holdings email: " + holdings.send_email(alerts, site_url(), coach=(d.get("holdings") or {}).get("coach")))
        except Exception as ex:
            print(f"::warning::holdings email failed: {type(ex).__name__}: {str(ex)[:200]}")
    if alerts:   # every heads-up (emailed or not) -> the agent log, private (inside the encrypted snapshot only)
        try:
            from src.n_dashboard import agent_log, health
            agent_log.record_holdings(alerts, holdings.last_emailed)
            print(f"agent log: {len(alerts)} holdings heads-ups; " + agent_log.write_digest(health=health.load_latest()))
        except Exception as ex:
            print(f"::warning::agent log (holdings) failed: {type(ex).__name__}: {str(ex)[:200]}")
    if a.plain:
        (out / "data.json").write_text(export.to_json(d), encoding="utf-8")
        print(f"wrote {out / 'data.json'} (unencrypted, do not publish)")
        return 0
    pw = (os.getenv("DASHBOARD_PASSPHRASE") or "").strip()
    if len(pw) < 12:
        print("::warning::DASHBOARD_PASSPHRASE secret is missing or shorter than 12 characters: the site is built without data")
        return 0
    (out / "data.enc.json").write_text(json.dumps(export.encrypt(d, pw)), encoding="utf-8")
    print(f"wrote {out / 'data.enc.json'} (encrypted)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

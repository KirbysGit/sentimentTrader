"""Keep backend/data/ between nightly cloud runs, for free, in this repo's GitHub Releases.

The nightly GitHub Actions job (.github/workflows/nightly.yml) starts on a blank machine. Before it runs it
pulls the newest data snapshot, and afterwards it pushes a new one. Snapshots are assets on one release, tag
`data-store`, named data-YYYYMMDD-HHMMSS.tar.gz.enc. The newest KEEP snapshots are kept, so a bad night can
be rolled back by deleting the newest asset.

The repo is public, so every snapshot is encrypted (AES-256-GCM, key from DATA_PASSPHRASE via scrypt). Without
the passphrase an asset is noise. Same passphrase in: the DATA_PASSPHRASE Actions secret and your local .env.

From backend/:
  python scripts/ci/data_store.py pull              # newest snapshot -> data/ (overwrites files it contains)
  python scripts/ci/data_store.py pull --to ../x    # unpack somewhere else, e.g. to look without touching data/
  python scripts/ci/data_store.py push              # data/ -> new snapshot (needs GH_TOKEN with repo write)
  python scripts/ci/data_store.py list              # what's stored

pull only needs the passphrase (the release is public). push needs a token too. data/reasoning/ (a debug
dump that grows by ~1 GB a year) is never stored.
"""
from __future__ import annotations

import argparse
import io
import os
import secrets
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import requests

backend_dir = Path(__file__).resolve().parents[2]
data_dir = backend_dir / "data"

REPO = os.getenv("GITHUB_REPOSITORY", "KirbysGit/sentimentTrader")
TAG = "data-store"
PREFIX = "data-"
SUFFIX = ".tar.gz.enc"
KEEP = 10
EXCLUDE_DIRS = {"reasoning"}              # top-level folders under data/ that are never stored
SHRINK_LIMIT = 0.7                        # refuse to push a snapshot < 70% of the last one (unless --force)
MAGIC = b"RTSA1"
API = "https://api.github.com"


# ---------- encryption ----------

def _passphrase() -> bytes:
    try:
        from dotenv import load_dotenv
        load_dotenv(backend_dir.parent / ".env")
        load_dotenv(backend_dir / ".env")
    except Exception:
        pass
    p = (os.getenv("DATA_PASSPHRASE") or "").strip()
    if len(p) < 16:
        sys.exit("DATA_PASSPHRASE is missing or shorter than 16 characters (set it in .env or the Actions secret).")
    return p.encode()


def _key(passphrase: bytes, salt: bytes) -> bytes:
    from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
    return Scrypt(salt=salt, length=32, n=2 ** 15, r=8, p=1).derive(passphrase)


def encrypt(raw: bytes, passphrase: bytes) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    salt, nonce = secrets.token_bytes(16), secrets.token_bytes(12)
    return MAGIC + salt + nonce + AESGCM(_key(passphrase, salt)).encrypt(nonce, raw, MAGIC)


def decrypt(blob: bytes, passphrase: bytes) -> bytes:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    if not blob.startswith(MAGIC):
        raise ValueError("not a data-store snapshot")
    salt, nonce, ct = blob[5:21], blob[21:33], blob[33:]
    try:
        return AESGCM(_key(passphrase, salt)).decrypt(nonce, ct, MAGIC)
    except Exception:
        raise ValueError("could not decrypt: wrong DATA_PASSPHRASE?") from None


# ---------- tar ----------

def pack(src: Path) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tar:
        for p in sorted(src.iterdir()):
            if p.name in EXCLUDE_DIRS:
                continue
            tar.add(p, arcname=p.name)
    return buf.getvalue()


def unpack(raw: bytes, dest: Path) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    n = 0
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        members = []
        for m in tar.getmembers():
            target = (dest / m.name).resolve()
            if not (target == root or root in target.parents) or m.issym() or m.islnk():
                raise ValueError(f"unsafe path in snapshot: {m.name}")
            members.append(m)
            n += m.isfile()
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, members=members, filter="data")
        else:
            tar.extractall(dest, members=members)
    return n


# ---------- GitHub release ----------

def _token() -> Optional[str]:
    t = os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN")
    if t:
        return t
    try:
        return subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=20).stdout.strip() or None
    except Exception:
        return None


def _headers(auth: bool = True) -> dict:
    h = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    t = _token() if auth else None
    if t:
        h["Authorization"] = f"Bearer {t}"
    return h


def _req(method: str, url: str, retries: int = 4, **kw) -> requests.Response:
    for i in range(retries):
        try:
            r = requests.request(method, url, timeout=kw.pop("timeout", 600), **kw)
            if r.status_code < 500:
                return r
        except requests.RequestException as ex:
            if i == retries - 1:
                raise
            print(f"  {method} failed ({ex}); retrying")
        time.sleep(2 ** (i + 1))
    return r


def get_release(create: bool = False) -> Optional[dict]:
    r = _req("GET", f"{API}/repos/{REPO}/releases/tags/{TAG}", headers=_headers())
    if r.status_code == 200:
        return r.json()
    if r.status_code != 404:
        r.raise_for_status()
    if not create:
        return None
    body = ("Encrypted nightly data snapshots for the cloud job (scripts/ci/data_store.py). "
            "Not a software release. Unreadable without DATA_PASSPHRASE.")
    r = _req("POST", f"{API}/repos/{REPO}/releases", headers=_headers(),
             json={"tag_name": TAG, "name": "data store (encrypted)", "body": body, "prerelease": True})
    r.raise_for_status()
    return r.json()


def snapshots(release: dict) -> List[dict]:
    """All snapshot assets, newest first (names sort by time)."""
    r = _req("GET", f"{API}/repos/{REPO}/releases/{release['id']}/assets?per_page=100", headers=_headers())
    r.raise_for_status()
    assets = [a for a in r.json() if a["name"].startswith(PREFIX) and a["name"].endswith(SUFFIX)]
    return sorted(assets, key=lambda a: a["name"], reverse=True)


def download(asset: dict) -> bytes:
    h = _headers()
    h["Accept"] = "application/octet-stream"
    r = _req("GET", asset["url"], headers=h, timeout=900)
    r.raise_for_status()
    return r.content


# ---------- commands ----------

def cmd_pull(dest: Path) -> int:
    release = get_release()
    snaps = snapshots(release) if release else []
    if not snaps:
        print(f"no snapshot found on release '{TAG}' of {REPO}")
        return 3
    a = snaps[0]
    print(f"pulling {a['name']} ({a['size'] / 1e6:.0f} MB)")
    raw = decrypt(download(a), _passphrase())
    n = unpack(raw, dest)
    print(f"  {n} files -> {dest}")
    return 0


def cmd_push(force: bool = False) -> int:
    if not data_dir.exists() or not any(data_dir.iterdir()):
        print("data/ is empty; nothing to push")
        return 2
    passphrase = _passphrase()
    release = get_release(create=True)
    snaps = snapshots(release)
    blob = encrypt(pack(data_dir), passphrase)
    if snaps and not force and len(blob) < SHRINK_LIMIT * snaps[0]["size"]:
        print(f"REFUSING to push: new snapshot is {len(blob) / 1e6:.0f} MB, last one is {snaps[0]['size'] / 1e6:.0f} MB. "
              "Data may have been lost this run. Check, then re-run with --force if it is intended.")
        return 4
    name = f"{PREFIX}{datetime.now(timezone.utc):%Y%m%d-%H%M%S}{SUFFIX}"
    upload = release["upload_url"].split("{")[0]
    h = _headers()
    h["Content-Type"] = "application/octet-stream"
    r = _req("POST", f"{upload}?name={name}", headers=h, data=blob, timeout=1800)
    if r.status_code >= 300:
        print(f"upload failed: {r.status_code} {r.text[:300]}")
        return 5
    print(f"pushed {name} ({len(blob) / 1e6:.0f} MB)")
    for old in snapshots(release)[KEEP:]:
        _req("DELETE", f"{API}/repos/{REPO}/releases/assets/{old['id']}", headers=_headers())
        print(f"  pruned {old['name']}")
    return 0


def cmd_list() -> int:
    release = get_release()
    for a in (snapshots(release) if release else []):
        print(f"{a['name']}  {a['size'] / 1e6:7.1f} MB  {a['created_at']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pull", "push", "list"])
    ap.add_argument("--to", type=Path, default=data_dir, help="pull: where to unpack (default backend/data)")
    ap.add_argument("--force", action="store_true", help="push: skip the shrink check")
    a = ap.parse_args(argv)
    if a.cmd == "pull":
        return cmd_pull(a.to)
    if a.cmd == "push":
        return cmd_push(force=a.force)
    return cmd_list()


if __name__ == "__main__":
    sys.exit(main())

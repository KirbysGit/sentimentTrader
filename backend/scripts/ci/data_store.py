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
  python scripts/ci/data_store.py push --expect-base   # push only if nobody pushed since our pull (side jobs)
  python scripts/ci/data_store.py inbox-push DIR    # upload a folder of extra raw files (e.g. Reddit archive days)
  python scripts/ci/data_store.py inbox-pull        # unpack the inbox into data/raw/reddit (never overwrites)
  python scripts/ci/data_store.py social-pull       # this + last month of the social archive -> data/social_archive
  python scripts/ci/data_store.py social-pull --months all   # every month (research)
  python scripts/ci/data_store.py social-push       # re-upload the months that changed since social-pull
  python scripts/ci/data_store.py social-restore-state   # after a failed social-push: cursors back to the pull

The social archive (src/a_social/, storage only) grows by tens of MB a month, so it is kept out of the nightly
snapshot: one encrypted asset per month, social-YYYY-MM.tar.gz.enc, replaced in place while the month is open
(upload under a temporary name, delete the old one, rename) and never pruned.

`pull` writes the snapshot's name to data/.data_store_base. A side job (like the Reddit archive fold-in) pushes
with --expect-base, so it never overwrites a snapshot the nightly run pushed while it was working: it refuses,
and its work is simply redone next time (its progress ledger lives inside the snapshot too).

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
from datetime import datetime, timedelta, timezone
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
BASE_FILE = ".data_store_base"           # name of the snapshot data/ was pulled from
INBOX = "inbox-reddit-archive.tar.gz.enc"  # extra raw files waiting to be folded in (not a snapshot, never pruned)
EXCLUDE_DIRS = {"reasoning", "social_archive"}   # never in the nightly snapshot (social_archive: own monthly assets)
SOCIAL_DIR = "social_archive"             # data/social_archive/<YYYY-MM>/... -> asset social-YYYY-MM.tar.gz.enc
SOCIAL_PREFIX = "social-"
SOCIAL_PULLED = ".pulled"                 # data/social_archive/.pulled: months pulled + when (push only re-uploads what changed)
SOCIAL_SHRINK = 0.9                       # a month only grows: refuse to replace it with something much smaller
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
    (dest / BASE_FILE).write_text(a["name"])
    print(f"  {n} files -> {dest}")
    return 0


def cmd_push(force: bool = False, expect_base: bool = False) -> int:
    if not data_dir.exists() or not any(data_dir.iterdir()):
        print("data/ is empty; nothing to push")
        return 2
    passphrase = _passphrase()
    release = get_release(create=True)
    snaps = snapshots(release)
    if expect_base:
        base_path = data_dir / BASE_FILE
        base = base_path.read_text().strip() if base_path.exists() else None
        newest = snaps[0]["name"] if snaps else None
        if base is None or newest != base:
            print(f"REFUSING to push: data/ was pulled from {base}, but the newest snapshot is now {newest} "
                  "(another run pushed meanwhile). Nothing was overwritten; pull again and redo.")
            return 6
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


def _inbox_asset(release: Optional[dict]) -> Optional[dict]:
    if not release:
        return None
    r = _req("GET", f"{API}/repos/{REPO}/releases/{release['id']}/assets?per_page=100", headers=_headers())
    r.raise_for_status()
    return next((a for a in r.json() if a["name"] == INBOX), None)


def cmd_inbox_push(src: Path) -> int:
    """Upload a folder (e.g. data/raw/reddit with only archive files) as the encrypted inbox, replacing the old one."""
    if not src.is_dir() or not any(src.rglob("*")):
        print(f"{src} is empty; nothing to upload")
        return 2
    blob = encrypt(pack(src), _passphrase())
    release = get_release(create=True)
    old = _inbox_asset(release)
    upload = release["upload_url"].split("{")[0]
    h = _headers()
    h["Content-Type"] = "application/octet-stream"
    if old:
        _req("DELETE", f"{API}/repos/{REPO}/releases/assets/{old['id']}", headers=_headers())
    r = _req("POST", f"{upload}?name={INBOX}", headers=h, data=blob, timeout=1800)
    if r.status_code >= 300:
        print(f"inbox upload failed: {r.status_code} {r.text[:300]}")
        return 5
    print(f"uploaded {INBOX} ({len(blob) / 1e6:.1f} MB) from {src}")
    return 0


def cmd_inbox_pull(dest: Path) -> int:
    """Unpack the inbox into dest, skipping files that already exist there (the snapshot's copy wins)."""
    a = _inbox_asset(get_release())
    if not a:
        print("no inbox on the data-store release")
        return 0
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        n = unpack(decrypt(download(a), _passphrase()), Path(tmp))
        added = 0
        for f in Path(tmp).rglob("*"):
            if f.is_file():
                target = dest / f.relative_to(tmp)
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(f.read_bytes())
                    added += 1
    print(f"inbox: {n} files, {added} new -> {dest}")
    return 0


def _assets(release: Optional[dict]) -> List[dict]:
    if not release:
        return []
    out, page = [], 1
    while True:
        r = _req("GET", f"{API}/repos/{REPO}/releases/{release['id']}/assets?per_page=100&page={page}", headers=_headers())
        r.raise_for_status()
        got = r.json()
        out += got
        if len(got) < 100:
            return out
        page += 1


def social_months(when: Optional[datetime] = None) -> List[str]:
    """This month and last month, YYYY-MM (a run near midnight on the 1st still writes into last month's days)."""
    d = when or datetime.now(timezone.utc)
    first = d.replace(day=1)
    prev = (first - timedelta(days=1)).strftime("%Y-%m")
    return [prev, d.strftime("%Y-%m")]


def _month_fingerprint(folder: Path) -> str:
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    return f"{len(files)}:{sum(p.stat().st_size for p in files)}:{max((p.stat().st_mtime_ns for p in files), default=0)}"


def _month_rows(folder: Path) -> dict:
    """{"<kind>/<day>.csv.gz": rows} for one month folder: from its manifest.json (kept by archive.write_rows),
    counting with the csv module (multi-line texts are fine) for any file the manifest doesn't list."""
    import csv
    import gzip
    import json
    try:
        man = json.loads((folder / "manifest.json").read_text())
    except Exception:
        man = {}
    out = {}
    for p in sorted(folder.glob("*/*.csv.gz")):
        key = f"{p.parent.name}/{p.name}"
        if key in man:
            out[key] = int(man[key])
            continue
        csv.field_size_limit(1 << 30)
        with gzip.open(p, "rt", newline="", encoding="utf-8", errors="replace") as fh:
            out[key] = max(sum(1 for _ in csv.reader(fh)) - 1, 0)
    return out


def lost_rows(before: dict, after: dict) -> List[str]:
    """Files that disappeared or hold fewer rows than when pulled."""
    return [f"{k} ({n} -> {after.get(k, 0)})" for k, n in sorted(before.items()) if after.get(k, 0) < n]


def social_month_assets(assets: List[dict]) -> dict:
    """{YYYY-MM: the asset that holds that month}. Normally social-YYYY-MM; if a replacement was interrupted, the
    newest leftover wins: tmp-YYYY-MM-<ts> (the new upload) before old-YYYY-MM-<ts> (the previous one)."""
    out: dict = {}
    rank: dict = {}
    for a in assets:
        n = a["name"]
        if not n.endswith(SUFFIX):
            continue
        core = n[:-len(SUFFIX)]
        if core.startswith(SOCIAL_PREFIX) and len(core) == len(SOCIAL_PREFIX) + 7:
            m, r = core[len(SOCIAL_PREFIX):], (3, n)
        elif core.startswith("tmp-") and len(core) > 12:
            m, r = core[4:11], (2, n)
        elif core.startswith("old-") and len(core) > 12:
            m, r = core[4:11], (1, n)
        else:
            continue
        if m not in rank or r > rank[m]:
            out[m], rank[m] = a, r
    return out


STATE_BACKUP = ".state_at_pull"     # copy of data/social_state taken by social-pull (restored if the push fails)


def cmd_social_pull(dest: Path, months: str = "recent") -> int:
    import json
    import shutil
    dest.mkdir(parents=True, exist_ok=True)
    (dest / SOCIAL_PULLED).unlink(missing_ok=True)      # only a finished pull may allow a push
    # first, before any network: remember tonight's starting cursors, so a failed social-push can put them back
    # (otherwise the main snapshot would save cursors past rows that were never uploaded).
    state = dest.parent / "social_state"
    backup = dest / STATE_BACKUP
    if backup.exists():
        shutil.rmtree(backup)
    if state.exists():
        shutil.copytree(state, backup)
    else:
        backup.mkdir()
    release = get_release()
    want = None if months == "all" else set(social_months())
    got = {}
    for m, a in sorted(social_month_assets(_assets(release)).items()):
        if want is not None and m not in want:
            continue
        unpack(decrypt(download(a), _passphrase()), dest / m)
        got[m] = {"fingerprint": _month_fingerprint(dest / m), "asset_id": a["id"], "name": a["name"],
                  "rows": _month_rows(dest / m)}
        print(f"social: pulled {a['name']} ({a['size'] / 1e6:.1f} MB)")
    (dest / SOCIAL_PULLED).write_text(json.dumps({"months": got, "complete": True}))
    if not got:
        print("social: no monthly archive assets yet (first run starts them)")
    return 0


def cmd_social_restore_state(src: Path) -> int:
    """Put data/social_state back to what it was at social-pull (after a failed social-push)."""
    import shutil
    backup = src / STATE_BACKUP
    state = src.parent / "social_state"
    if not backup.exists():
        print("social: no state backup to restore")
        return 0
    if state.exists():
        shutil.rmtree(state)
    shutil.copytree(backup, state)
    print("social: cursors restored to tonight's start (the archive push failed; tonight's rows are redone next run)")
    return 0


def cmd_social_push(src: Path) -> int:
    """Upload every month folder that is new or changed since social-pull. Returns non-zero on any failure, so the
    workflow restores the cursors (social-restore-state) instead of saving them past rows that were not uploaded.

    Replacing a month never leaves it unreadable: upload the new copy as tmp-<month>-<ts>, rename the current one to
    old-<month>-<ts>, rename the new one to social-<month>, then delete the old one. If any step fails, social-pull
    still finds the month (social_month_assets: final name, else newest tmp, else old). A month whose asset changed
    since our pull (another run replaced it) is refused rather than overwritten."""
    import json
    if not src.is_dir():
        print("social: no archive folder; nothing to push")
        return 0
    meta = {}
    if (src / SOCIAL_PULLED).exists():
        try:
            meta = json.loads((src / SOCIAL_PULLED).read_text())
        except Exception:
            meta = {}
    pulled = meta.get("months", {}) if meta.get("complete") else None
    if pulled is None:
        print("social: REFUSING to push: social-pull did not finish this run")
        return 4
    release = get_release(create=True)
    current = social_month_assets(_assets(release))
    passphrase = _passphrase()
    rc = 0
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    for folder in sorted(p for p in src.iterdir() if p.is_dir() and len(p.name) == 7 and p.name[4] == "-"):
        m = folder.name
        fp = _month_fingerprint(folder)
        was = pulled.get(m)
        if was and was["fingerprint"] == fp:
            continue
        cur = current.get(m)
        if cur and (not was or cur["id"] != was["asset_id"]):
            print(f"social: REFUSING to replace {m}: its asset changed since this run pulled it (or was not pulled)")
            rc = 4
            continue
        lost = lost_rows(was.get("rows", {}), _month_rows(folder)) if was else []
        if lost:
            print(f"social: REFUSING to replace {m}: rows would go missing: {', '.join(lost[:5])}")
            rc = 4
            continue
        blob = encrypt(pack(folder), passphrase)
        if cur and len(blob) < SOCIAL_SHRINK * cur["size"]:
            print(f"social: REFUSING to replace {m}: {len(blob) / 1e6:.1f} MB < {cur['size'] / 1e6:.1f} MB")
            rc = 4
            continue
        upload = release["upload_url"].split("{")[0]
        h = _headers()
        h["Content-Type"] = "application/octet-stream"
        r = _req("POST", f"{upload}?name=tmp-{m}-{stamp}{SUFFIX}", headers=h, data=blob, timeout=1800)
        if r.status_code >= 300:
            print(f"social: upload of {m} failed: {r.status_code} {r.text[:200]}")
            rc = 5
            continue
        new = r.json()
        final = f"{SOCIAL_PREFIX}{m}{SUFFIX}"
        if cur and cur["name"] == final:
            rr = _req("PATCH", f"{API}/repos/{REPO}/releases/assets/{cur['id']}", headers=_headers(),
                      json={"name": f"old-{m}-{stamp}{SUFFIX}"})
            if rr.status_code >= 300:
                print(f"social: could not move the old {m} aside ({rr.status_code}); new copy kept as tmp (pull uses it)")
                rc = 5
                continue
        rr = _req("PATCH", f"{API}/repos/{REPO}/releases/assets/{new['id']}", headers=_headers(), json={"name": final})
        if rr.status_code >= 300:
            print(f"social: rename of {m} failed ({rr.status_code}); the tmp copy stays readable for the next pull")
            rc = 5
            continue
        # tidy: the replaced copy and any leftovers of earlier interrupted pushes for this month
        for a in _assets(release):
            n = a["name"]
            if a["id"] != new["id"] and (n.startswith(f"old-{m}-") or n.startswith(f"tmp-{m}-")):
                _req("DELETE", f"{API}/repos/{REPO}/releases/assets/{a['id']}", headers=_headers())
        print(f"social: pushed {final} ({len(blob) / 1e6:.1f} MB)")
    return rc


def cmd_list() -> int:
    release = get_release()
    for a in (snapshots(release) if release else []):
        print(f"{a['name']}  {a['size'] / 1e6:7.1f} MB  {a['created_at']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pull", "push", "list", "inbox-push", "inbox-pull",
                                       "social-pull", "social-push", "social-restore-state"])
    ap.add_argument("--months", default="recent", help="social-pull: 'recent' (this + last month) or 'all'")
    ap.add_argument("dir", nargs="?", type=Path, help="inbox-push: folder to upload")
    ap.add_argument("--to", type=Path, default=data_dir, help="pull: where to unpack (default backend/data)")
    ap.add_argument("--force", action="store_true", help="push: skip the shrink check")
    ap.add_argument("--expect-base", action="store_true",
                    help="push: refuse if a newer snapshot appeared since this data/ was pulled")
    a = ap.parse_args(argv)
    if a.cmd == "pull":
        return cmd_pull(a.to)
    if a.cmd == "push":
        return cmd_push(force=a.force, expect_base=a.expect_base)
    if a.cmd == "inbox-push":
        if not a.dir:
            ap.error("inbox-push needs a folder")
        return cmd_inbox_push(a.dir)
    if a.cmd == "social-pull":
        return cmd_social_pull((a.to if a.to != data_dir else data_dir) / SOCIAL_DIR, a.months)
    if a.cmd == "social-push":
        return cmd_social_push(data_dir / SOCIAL_DIR)
    if a.cmd == "social-restore-state":
        return cmd_social_restore_state(data_dir / SOCIAL_DIR)
    if a.cmd == "inbox-pull":
        return cmd_inbox_pull(a.to if a.to != data_dir else data_dir / "raw" / "reddit")
    return cmd_list()


if __name__ == "__main__":
    sys.exit(main())

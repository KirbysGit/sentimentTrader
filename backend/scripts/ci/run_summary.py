"""Write tonight's step results (ok / FAILED per step, no picks or P&L: the repo and its logs are public)
to the GitHub job summary, and exit 1 if any evening step failed so the run shows red and GitHub emails you."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

backend_dir = Path(__file__).resolve().parents[2]
log = backend_dir / "data" / "reports" / "evening_runs.csv"


def main() -> int:
    if not log.exists():
        print("no evening_runs.csv: the evening steps did not run")
        return 1
    row = pd.read_csv(log).iloc[-1].dropna()
    started = os.getenv("RUN_STARTED", "")  # %Y%m%d_%H%M%S UTC, set by the workflow just before the run
    if started and str(row.get("run_id", "")) < started:
        print(f"the evening steps wrote no result this run (last row is {row.get('run_id')}, run started {started})")
        return 1
    lines = [f"### Evening run {row.get('run_id', '?')}", "", "| step | result |", "|---|---|"]
    failed = []
    for k, v in row.items():
        if k == "run_id":
            continue
        status = "FAILED" if str(v).startswith("FAILED") else "ok"
        if status == "FAILED":
            failed.append(k)
        lines.append(f"| {k} | {status} |")
    # collection (Reddit, stages 1-4) runs before the evening steps and is not in evening_runs.csv: read the log.
    logs = sorted((backend_dir / "data" / "logs").glob("nightly_*.log"))
    if logs:
        txt = logs[-1].read_text(encoding="utf-8", errors="replace")
        bad = "collection crashed" in txt or "FAIL stage" in txt
        lines.append(f"| collection (Reddit, prices) | {'FAILED' if bad else 'ok'} |")
        if bad:
            failed.append("collection")
    text = "\n".join(lines)
    print(text)
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(text + "\n\nFull report: run `python scripts/ci/data_store.py pull` locally, then open data/reports/latest.md.\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

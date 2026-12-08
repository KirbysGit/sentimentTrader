"""Luck re-rank: are the near-misses real, once we count everything we have tried?

Research only (pre-holdout: features via holdout.clip_for_research, event exits stop before the window).
Three families of tests, every one we have run, judged together:

  core     every S&P 500 input, walk-forward out-of-sample rank IC over its whole OOS record (5-day label)
  smallcap every crowd / meme / reaction / reddit input on tradable small caps at 1 / 2 / 5 days (whole-sample
           rank IC; the sign was not fixed in advance, so p-values are two-sided and both signs are candidates)
  leads    the four leads (insider_cluster, crowd_spread, news_shrug, viral_top) as event studies vs SPY at
           2 / 5 / 20 / 60 days, in their stated direction (viral_top is an AVOID flag: a fall is a success)

For each test: p-value, Benjamini-Hochberg q over ALL tests of all families (the honest "everything we tried"
count), and inside each family a block-bootstrap data-snooping test (arch SPA: is the family's best real?) and
StepM (which ones individually survive). Report: data/pipeline/luck/latest.md (+ CSV of every test).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List

import numpy as np
import pandas as pd

from . import paths
from .luck import FDR_Q, bh_qvalues, block_means, p_from_t, snooping_test

out_dir = paths.pipeline_dir / "luck"
NEAR_MISS_T = 1.5


def core_family(verbose: bool = True) -> Dict[str, object]:
    from . import holdout
    from .build import build_features
    from .evaluate import walk_forward_eval
    feats = holdout.clip_for_research(build_features(verbose=verbose))
    res = walk_forward_eval(feats, verbose=verbose)
    s = res.status_now
    tests = pd.DataFrame({"family": "core", "test": s["feature"], "horizon": 5, "t": s["oos_t_all"],
                          "mean": s["oos_ic_all"], "n": s["oos_blocks_all"], "status": s["status"]})
    tests["p"] = p_from_t(tests["t"])
    perf = block_means(res.oos_daily.dropna(axis=1, how="all"), 5)
    return {"tests": tests, "perf": perf, "block": 4}


def smallcap_family(sc: Dict) -> Dict[str, object]:
    from .evaluate import daily_rank_ic, to_wide
    t = sc.get("tests")
    feats = sc.get("feats")
    if t is None or not len(t) or feats is None:
        return {"tests": pd.DataFrame(), "perf": pd.DataFrame(), "block": 4}
    tr = feats[feats["tradable"].astype(bool)] if "tradable" in feats.columns else feats
    tests = pd.DataFrame({"family": "smallcap", "test": t["feature"], "horizon": t["horizon"], "t": t["t"],
                          "mean": t["ic"], "n": t["blocks"], "status": t.get("status")})
    tests["p"] = p_from_t(tests["t"], two_sided=True)
    cols = {}
    for f, h in zip(t["feature"], t["horizon"]):
        lab = f"y_excess_{int(h)}d"
        if lab not in tr.columns:
            continue
        y = to_wide(tr, lab)
        ic = daily_rank_ic(to_wide(tr, f).reindex(index=y.index, columns=y.columns), y)
        # 5-day blocks for every horizon, so all candidates share one time axis; both signs (no direction fixed)
        b = block_means(ic.to_frame("x"), 5)["x"]
        cols[f"{f}@{int(h)}d(+)"] = b
        cols[f"{f}@{int(h)}d(-)"] = -b
    return {"tests": tests, "perf": pd.DataFrame(cols), "block": 4}


def leads_family(sc: Dict) -> Dict[str, object]:
    from src.k_discovery.leads import LEADS
    from . import holdout
    from .event_study import forward_excess
    from .smallcap_eval import EVENT_HORIZONS
    ev, op, spy = sc.get("lead_events"), sc.get("open"), sc.get("spy")
    summ = sc.get("events")
    if ev is None or not len(ev) or op is None or spy is None:
        return {"tests": pd.DataFrame(), "perf": pd.DataFrame(), "block": 12}
    hs = holdout.start()
    o, b = op[op.index < hs], spy[spy.index < hs]
    weeks = pd.period_range(o.index.min(), o.index.max(), freq="W")
    pos = {d: i for i, d in enumerate(o.index)}
    col = {c: j for j, c in enumerate(o.columns)}
    rows, cols = [], {}
    for h in EVENT_HORIZONS:
        arr = forward_excess(o, b, h).to_numpy()
        for lead, g in ev.groupby("group"):
            d = int(LEADS.get(lead, {"direction": 1})["direction"])
            x = pd.Series([arr[pos[a], col[c]] if a in pos and c in col else np.nan for a, c in zip(g["day"], g["ticker"])],
                          index=pd.to_datetime(g["day"]).dt.to_period("W").values).dropna() * d
            if len(x) < 5:
                continue
            wk = x.groupby(level=0).mean()
            t = wk.mean() / wk.std(ddof=1) * np.sqrt(len(wk)) if len(wk) > 2 and wk.std(ddof=1) > 0 else np.nan
            rows.append({"family": "leads", "test": f"{lead} ({'avoid' if d < 0 else 'buy'})", "horizon": h, "t": t,
                         "mean": 100 * wk.mean() * d, "n": int(len(x))})
            cols[f"{lead}@{h}d"] = wk.reindex(weeks).fillna(0.0).to_numpy()   # weeks without a flag = no edge
    tests = pd.DataFrame(rows)
    if len(tests):
        tests["p"] = p_from_t(tests["t"])   # one-sided in the lead's stated direction
    perf = pd.DataFrame(cols)
    return {"tests": tests, "perf": perf, "block": 12}


def rerank(families: Dict[str, Dict]) -> Dict[str, object]:
    tests = pd.concat([f["tests"] for f in families.values() if len(f["tests"])], ignore_index=True)
    tests["q_bh_all"] = bh_qvalues(tests["p"])
    tests["bh_pass"] = tests["q_bh_all"] <= FDR_Q
    snoop, keep = [], set()
    for name, f in families.items():
        perf = f["perf"]
        if perf is None or not len(perf):
            continue
        r = snooping_test(perf, block_size=f["block"])
        snoop.append({"family": name, "candidates": r["n_candidates"], "periods": r["n_periods"],
                      "spa_p": r["spa_p"], "best": r["best"], "stepm_survivors": ", ".join(r["survivors"]) or "none"})
        for s in r["survivors"]:
            keep.add((name, s))

    def _kept(row) -> bool:
        if row["family"] == "core":
            return ("core", row["test"]) in keep
        if row["family"] == "smallcap":
            return any(("smallcap", f"{row['test']}@{int(row['horizon'])}d({s})") in keep for s in "+-")
        return ("leads", f"{row['test'].split(' (')[0]}@{int(row['horizon'])}d") in keep
    tests["stepm_keep"] = tests.apply(_kept, axis=1) if len(tests) else []
    tests = tests.sort_values("p", na_position="last").reset_index(drop=True)
    tests.insert(0, "rank", np.arange(1, len(tests) + 1))
    return {"tests": tests, "snoop": pd.DataFrame(snoop)}


def run(save: bool = True, verbose: bool = True, smallcap: bool = True, fetch: bool = False) -> Dict[str, object]:
    from src.l_nlp.bakeoff import _md
    fams, notes = {}, []
    try:
        fams["core"] = core_family(verbose=verbose)
    except Exception as ex:
        notes.append(f"core family skipped: {type(ex).__name__}: {str(ex)[:200]}")
    if smallcap:
        try:
            from . import smallcap_eval
            sc = smallcap_eval.run(fetch=fetch, save=False, verbose=verbose)
            if "tests" not in sc:
                notes.append(sc.get("report", "small-cap data missing")[:300])
            else:
                fams["smallcap"] = smallcap_family(sc)
                fams["leads"] = leads_family(sc)
        except Exception as ex:
            notes.append(f"small-cap families skipped: {type(ex).__name__}: {str(ex)[:200]}")
    if not fams:
        return {"report": "No data to test.\n" + "\n".join(notes)}
    r = rerank(fams)
    tests, snoop = r["tests"], r["snoop"]
    n = len(tests)
    near = tests[tests["t"].abs() >= NEAR_MISS_T]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    show = ["rank", "family", "test", "horizon", "t", "mean", "n", "p", "q_bh_all", "bh_pass", "stepm_keep"]
    md = [f"# Luck re-rank, {now}\n",
          f"{n} tests across {len(fams)} families (everything currently tried, pre-holdout). q_bh_all: Benjamini-Hochberg "
          f"over all {n} tests (real if <= {FDR_Q:.0%}). stepm_keep: survives the block-bootstrap data-snooping test inside "
          f"its family at 10%. mean: IC for core/smallcap, average % excess vs SPY for leads (t is in the lead's direction, so an avoid flag that works has a negative mean and a positive t).\n",
          f"**{int(tests['bh_pass'].sum())} test(s) pass the false-discovery check; {int(tests['stepm_keep'].sum())} survive StepM.**\n"]
    md += [f"- {x}" for x in notes] + [""]
    md += ["## Is each family's best real? (SPA)\n", "spa_p: chance the family's best result is luck. Below 0.10 = probably real.\n",
           _md(snoop, 3), "## Near-misses re-ranked (|t| >= 1.5)\n", _md(near[show].head(40), 3),
           "## Every test (top 80 by p)\n", _md(tests[show].head(80), 3)]
    report = "\n".join(md)
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "latest.md").write_text(report, encoding="utf-8")
        (out_dir / f"report_{now}.md").write_text(report, encoding="utf-8")
        tests.to_csv(out_dir / f"tests_{now}.csv", index=False)
    return {"report": report, "tests": tests, "snoop": snoop}

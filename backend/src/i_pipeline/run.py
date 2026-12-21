"""Entry points used by scripts/pipeline/run_input_pipeline.py."""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List

import numpy as np
import pandas as pd

from . import holdout, paths
from .backtest import random_baseline, run_portfolio, score_ic, summarize
from .build import build_features, load_features
from .combine import MAX_CORR, _cs_corr, composite, recipes, zscores
from .evaluate import EvalResult, save_status, to_wide, walk_forward_eval, LABEL

REDDIT_ERA = "2026-02-01"   # first full month with reddit history + a few weeks to warm up rolling features


def _strategies(feats: pd.DataFrame, res: EvalResult) -> Dict[str, pd.DataFrame]:
    feat_list = list(res.oos_daily.columns)
    z = zscores(feats, feat_list)
    y = to_wide(feats, LABEL)
    dates, tickers = y.index, list(y.columns)
    out = {}
    combos = {
        "combined: all passing inputs": None,
        "combined: price inputs only": ["price"],
        "combined: price + reddit": ["price", "reddit"],
        "combined: price + macro + earnings": ["price", "macro", "earnings"],
        "combined: price + news": ["price", "news"],
    }
    recs = {}
    for name, srcs in combos.items():
        rec = recipes(res, z, srcs)
        recs[name] = rec
        out[name] = composite(feats, rec, z, dates, tickers)
    # single-rule baselines (no fitting at all).
    if "price.mom_12_1" in feats.columns:
        out["baseline: 12-1 momentum"] = to_wide(feats, "price.mom_12_1")
    if "price.ret_5d" in feats.columns:
        out["baseline: 5-day reversal"] = -to_wide(feats, "price.ret_5d")
    if "reddit.mentions_z20" in feats.columns:
        out["baseline: most-talked-about on reddit"] = to_wide(feats, "reddit.mentions_z20")
    return out, recs, y


def research(rebuild: bool = True, first_test: str = "2020-01-01") -> str:
    paths.ensure_dirs()
    print("1/4 building feature store")
    feats = build_features() if rebuild or not paths.features_path.exists() else load_features()
    holdout.check_lock("research")
    n_all = feats["date"].nunique()
    feats = holdout.clip_for_research(feats)
    print(f"  locked holdout: research sees {feats['date'].nunique()} of {n_all} days "
          f"(nothing from {holdout.HOLDOUT_START}; the final test opens {holdout.FINAL_TEST_READY})")
    print("2/4 scoring each input out of sample (monthly walk-forward)")
    res = walk_forward_eval(feats, first_test=first_test)
    save_status(res)
    print("3/4 combining passing inputs + backtesting")
    strategies, recs, y = _strategies(feats, res)

    tables = {}
    for label, start in (("full", first_test), ("reddit_era", REDDIT_ERA)):
        rows, ports = [], {}
        for name, score in strategies.items():
            p = run_portfolio(score, y, start=start)
            ports[name] = p
            s = summarize(p, name)
            s.update({f"score_{k}": v for k, v in score_ic(score[score.index >= pd.Timestamp(start)], y).items()})
            rows.append(s)
        # equal-weight universe and random picks on the same dates as the main strategy.
        main = ports["combined: all passing inputs"]
        if not main.empty:
            ew = main[["date", "universe_excess"]].assign(excess=main["universe_excess"], cost=0.0)
            rows.append(summarize(ew, "baseline: buy the whole universe"))
            rnd = random_baseline(y, list(main["date"]))
            pct = float((rnd < main["excess"].mean()).mean() * 100)
            rows.append({"strategy": "baseline: random 10 (500 sims, median)", "weeks": len(main),
                         "avg_weekly_excess_%": 100 * float(np.median(rnd)),
                         "annual_excess_%": 100 * float(np.median(rnd)) * 252 / 5,
                         "note": f"combined model beats {pct:.0f}% of random portfolios"})
        tables[label] = pd.DataFrame(rows)
        tables[label].to_csv(paths.backtest_dir / f"summary_{label}.csv", index=False)
        main.to_csv(paths.backtest_dir / f"weekly_{label}_combined.csv", index=False)
    for name, rec in recs.items():
        rec.assign(strategy=name).to_csv(paths.backtest_dir / f"recipe_{name.split(': ')[1].replace(' ', '_').replace('+', 'plus')}.csv", index=False)

    print("4/4 writing report")
    report = _report(feats, res, tables, recs, _universe_note(feats))
    out = paths.backtest_dir / f"report_{datetime.now():%Y%m%d}.md"
    out.write_text(report, encoding="utf-8")
    print(f"  wrote {out}")
    return report


def _fmt(df: pd.DataFrame, cols: List[str]) -> str:
    d = df[[c for c in cols if c in df.columns]].copy()
    for c in d.columns:
        if d[c].dtype.kind not in "fiub":
            d[c] = d[c].fillna("")
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}" if abs(v) < 10 else f"{v:.1f}")
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join(str(x) for x in r) + " |" for r in d.itertuples(index=False))


def _universe_note(feats) -> List[str]:
    from .build import load_prices, universe_mode
    mode = universe_mode()
    if mode != "sp500":
        return ["Universe: legacy fixed list (picked in 2026, so it carries hindsight bias: NVDA, PLTR, MSTR ... are in it",
                "because they became big). Use annual_vs_universe_% as the main yardstick.", ""]
    from .membership import coverage_report
    px = load_prices()
    dates = pd.DatetimeIndex(sorted(px["date"].unique()))
    cov = coverage_report(dates, set(px["ticker"]))
    miss = ", ".join(s for s, _ in cov["top_missing"][:12])
    return [f"Universe: point-in-time S&P 500 (a stock is ranked only on dates it was a member; "
            f"~{feats.groupby('date')['ticker'].nunique().median():.0f} names on a typical day).",
            f"Coverage: {cov['coverage_pct']:.1f}% of member-days since 2020 have Yahoo prices. The {cov['n_missing_symbols']} missing "
            f"symbols are mostly acquired or delisted companies ({miss} ...). That leftover bias is small but leans optimistic "
            "for failures (e.g. SIVB) and pessimistic for takeovers.", ""]


def _report(feats, res: EvalResult, tables, recs, universe_lines=None) -> str:
    st = res.status_now
    lines = [f"# Input pipeline report ({datetime.now():%Y-%m-%d})", "",
             f"Feature store: {len(feats):,} rows, {feats['ticker'].nunique()} tickers, "
             f"{feats['date'].min().date()} to {feats['date'].max().date()}.",
             "Label: 5-day return from next open, minus SPY over the same window. Weekly rebalance, top 10, 5 bps/side costs.",
             "annual_vs_universe_% compares against buying the whole universe equally on invested weeks.",
             f"Locked holdout: everything from {holdout.HOLDOUT_START} to {holdout.HOLDOUT_END} is hidden from this "
             f"report and from all tuning; it is scored once, on {holdout.FINAL_TEST_READY} or later.", ""]
    lines += list(universe_lines or [])
    lines += [
             "## Input status (as of the latest month)", "",
             _fmt(st, ["feature", "kind", "status", "sign", "oos_ic_12m", "oos_t_12m", "oos_ic_all", "oos_t_all", "coverage"]), ""]
    for label, t in tables.items():
        lines += [f"## Backtest: {label.replace('_', ' ')}", "",
                  _fmt(t, ["strategy", "weeks", "weeks_in_spy", "annual_excess_%", "annual_vs_universe_%", "hit_rate_%", "sharpe_of_excess", "t_stat",
                           "cum_excess_%", "worst_month", "worst_month_excess_%", "score_ic_mean", "score_ic_t", "avg_turnover_%", "note"]), ""]
    r = recs["combined: all passing inputs"]
    if not r.empty:
        last = r[r["month"] == r["month"].max()]
        lines += [f"## Most recent month with passing inputs ({r['month'].max()}): recipe", "", _fmt(last, ["feature", "sign", "weight"]), ""]
    return "\n".join(lines)


def _ledger_multipliers() -> Dict[str, float]:
    try:
        from src.j_ledger.ledger import multipliers
        return multipliers()
    except Exception as ex:  # the ledger must never stop the model from running
        print(f"  ledger multipliers unavailable ({ex}); using backtest weights only")
        return {}


def _segment_multipliers(chosen, today: pd.DataFrame, feats: pd.DataFrame, last) -> Dict[str, pd.Series]:
    """feature -> per-ticker segment multiplier for tonight (empty if no segment weights on disk)."""
    if not chosen:
        return {}
    try:
        from src.j_ledger import segments as S
        w = S.load_weights()
        if w.empty:
            return {}
        labels = S.tonight_labels(feats[feats["date"] >= last - pd.Timedelta(days=10)])
        return {c["feature"]: S.ticker_multipliers(c["feature"], today, w, labels, last) for c in chosen}
    except Exception as ex:  # segment weights must never stop the model from running
        print(f"  segment weights unavailable ({ex}); using global weights")
        return {}


def daily(fetch: bool = True, top_n: int = 10, options: bool = True, return_feats: bool = False):
    """Evening job: refresh free data, rebuild, re-check inputs monthly, score the latest day.
    options=False skips the snapshots in fetch_all (the evening job takes them separately, first)."""
    from .fetch import fetch_all
    paths.ensure_dirs()
    if fetch:
        fetch_all(options=options)
    feats = build_features(verbose=False)
    last = feats["date"].max()

    needs_recheck = True
    if paths.input_status_path.exists():
        prev = pd.read_csv(paths.input_status_path)
        if not prev.empty and str(prev["as_of"].iloc[0])[:7] == last.strftime("%Y-%m"):
            needs_recheck = False
    if needs_recheck:
        print("  monthly re-check of every input")
        res = walk_forward_eval(feats, verbose=False, live=True)
        save_status(res)
        # second opinion on the pass bar (false discovery rate + data-snooping test); never stops the picks.
        from .luck import save_inputs_luck
        save_inputs_luck(res)
    try:
        holdout.check_lock("evening")
    except Exception as ex:  # bookkeeping must never stop tonight's picks; a moved window is shouted, not fatal
        print(f"  HOLDOUT WARNING: {ex}")
    status = pd.read_csv(paths.input_status_path)

    passing = status[(status["status"] == "PASS") & (status["sign"] != 0)].sort_values("oos_ic_12m", ascending=False)
    # self-correction: each input's live ledger record scales its weight; PARKED inputs (losing live) drop out.
    mult = _ledger_multipliers()
    if mult:
        passing = passing.assign(ledger_mult=passing["feature"].map(mult).fillna(1.0))
        dropped = list(passing.loc[passing["ledger_mult"] <= 0, "feature"])
        if dropped:
            print(f"  ledger parked {len(dropped)} passing input(s): {', '.join(dropped)}")
        passing = passing[passing["ledger_mult"] > 0]
    else:
        passing = passing.assign(ledger_mult=1.0)
    z = zscores(feats[feats["date"] >= last - pd.Timedelta(days=400)], list(passing["feature"]))
    chosen = []
    for _, r in passing.iterrows():
        if all(_cs_corr(z[r["feature"]].tail(250), z[c["feature"]].tail(250)) * r["sign"] * c["sign"] <= MAX_CORR for c in chosen):
            chosen.append({"feature": r["feature"], "sign": r["sign"], "w": max(r["oos_ic_12m"], 0.0) * r["ledger_mult"]})
    tot = sum(c["w"] for c in chosen) or 1.0
    today = feats[feats["date"] == last].set_index("ticker")
    score = pd.Series(0.0, index=today.index)
    contrib = {}
    seg = _segment_multipliers(chosen, today, feats, last)
    for c in chosen:
        zz = z[c["feature"]].loc[last].reindex(today.index).fillna(0.0)
        # segment weights: tilt a passing input up or down by the stock's size / sector and tonight's regime.
        m = seg.get(c["feature"], pd.Series(1.0, index=today.index))
        contrib[c["feature"]] = c["w"] / tot * c["sign"] * zz * m
        score += contrib[c["feature"]]
    out = pd.DataFrame({"date": last.date().isoformat(), "score": score})
    if seg:
        out["segment_mult"] = pd.DataFrame(seg).mean(axis=1).reindex(out.index).round(3)
    if contrib:
        cdf = pd.DataFrame(contrib)
        out["top_driver"] = cdf.abs().idxmax(axis=1)
    out = out.sort_values("score", ascending=False)
    out["rank"] = np.arange(1, len(out) + 1)
    out["pick"] = (out["rank"] <= top_n) if chosen else False  # nothing passes -> no picks, stay in SPY
    out["inputs_used"] = ", ".join(f"{c['feature']}({'+' if c['sign'] > 0 else '-'})" for c in chosen)
    path = paths.signals_dir / f"signals_{last:%Y%m%d}.csv"
    out.reset_index().rename(columns={"index": "ticker"}).to_csv(path, index=False)
    if chosen:
        print(f"  {len(chosen)} inputs in use; top picks: {', '.join(out.index[:top_n])}")
    else:
        print("  no input currently passes its out-of-sample test -> no picks today (hold SPY)")
    print(f"  wrote {path}")
    return (out, feats) if return_feats else out

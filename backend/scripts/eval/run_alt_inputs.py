"""Test the alternative inputs (reaction, Wikipedia, short interest, insider, congress) honestly.

    python scripts/eval/run_alt_inputs.py              # rebuild features, walk-forward, event studies
    python scripts/eval/run_alt_inputs.py --no-build   # reuse data/pipeline/features.csv.gz

Two tests, both out of sample by construction:
  1. Walk-forward rank IC (the same monthly test every input gets; stage 4 in docs/ARCHITECTURE.md),
     with the multiple-testing bar for ALL inputs tested, old and new.
  2. Event studies for the sparse inputs (insider buys, congress trades): after the filing became public,
     did the stock beat SPY over 5 / 20 / 60 trading days? Nothing is fitted; every group is reported.
     For congress we also show the same trades timed by TRADE date: that is what the paid tracker
     charts imply, but nobody can trade it, because the trade isn't public yet.

Writes data/pipeline/event_study/*.csv and data/pipeline/backtest/alt_inputs_YYYYMMDD.md
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.i_pipeline import paths  # noqa: E402
from src.i_pipeline import dictionary  # noqa: E402
from src.i_pipeline.build import build_features, load_features, load_prices, make_context  # noqa: E402
from src.i_pipeline.evaluate import save_status, walk_forward_eval  # noqa: E402
from src.i_pipeline.event_study import study, summary_table  # noqa: E402
from src.i_pipeline.registry import known_day  # noqa: E402

NEW_SOURCES = ("reaction", "wiki", "shorts", "insider", "congress")


def membership(ctx):
    try:
        from src.i_pipeline.membership import membership_mask
        return membership_mask(ctx.dates, set(ctx.tickers))
    except Exception:
        return None


def insider_events(ctx) -> pd.DataFrame:
    from src.i_pipeline.alt.insider import load_insider
    d = load_insider()
    if d.empty:
        return d
    d = d[d["value"].fillna(0) > 0].copy()
    d["day"] = known_day(ctx.dates, d["filing_date"])
    b = d[d["code"] == "P"]
    dv = (ctx.close * ctx.volume).rolling(20, min_periods=10).mean()
    agg = b.groupby(["day", "ticker"]).agg(value=("value", "sum"), owners=("owner_cik", "nunique"),
                                          top=("role", lambda r: bool(set(r) & {"CEO", "CFO"}))).reset_index()
    adv = [dv.at[x, t] if (t in dv.columns and x in dv.index) else np.nan for x, t in zip(agg["day"], agg["ticker"])]
    agg["pct_adv"] = agg["value"] / np.array(adv, dtype=float)
    # cluster: >= 2 distinct insiders buying within 42 trading days -> event on the day the 2nd one files
    pos = {x: i for i, x in enumerate(ctx.dates)}
    b = b.assign(p=b["day"].map(pos)).dropna(subset=["p"]).sort_values("p")
    clusters = []
    for t, g in b.groupby("ticker"):
        ps, who = g["p"].to_numpy(), g["owner_cik"].fillna(-1).to_numpy()
        last_evt = -10 ** 9
        for i in range(len(g)):
            win = (ps >= ps[i] - 42) & (ps <= ps[i])
            if len(set(who[win])) >= 2 and ps[i] - last_evt > 42:
                clusters.append({"day": ctx.dates[int(ps[i])], "ticker": t})
                last_evt = ps[i]
    s = d[(d["code"] == "S") & (d["plan_10b5_1"].fillna(0) != 1)]
    sagg = s.groupby(["day", "ticker"])["value"].sum().reset_index()
    ev = [agg.assign(group="1 insider purchase (any)"),
          agg[agg["top"]].assign(group="2 CEO/CFO purchase"),
          agg[agg["pct_adv"] >= 0.01].assign(group="3 purchase >= 1% of a day's $ volume"),
          pd.DataFrame(clusters).assign(group="4 cluster: 2+ insiders within ~2 months"),
          sagg.assign(group="5 discretionary insider SALE (non-plan)")]
    return pd.concat([e[["day", "ticker", "group"]] for e in ev if len(e)], ignore_index=True)


def congress_events(ctx) -> pd.DataFrame:
    from src.i_pipeline.alt.congress import load_congress
    d = load_congress()
    if d.empty:
        return d
    d = d[d["type"].isin(["buy", "sell"])].copy()
    d["day"] = known_day(ctx.dates, d["filed_date"] + pd.Timedelta(days=1))
    d["trade_day"] = known_day(ctx.dates, d["trade_date"] + pd.Timedelta(days=1))
    buys = d[d["type"] == "buy"]
    big = buys[buys["amount_min"].fillna(0) >= 50001]
    fresh = buys[(buys["filed_date"] - buys["trade_date"]).dt.days <= 20]
    multi = buys.groupby(["day", "ticker"])["member"].nunique().reset_index()
    ev = [buys.assign(group="1 member purchase (by FILING date, tradable)"),
          big.assign(group="2 purchase >= $50k (filing date)"),
          fresh.assign(group="3 fresh purchase, filed <= 20 days after trade"),
          buys[buys["asset_type"] == "OP"].assign(group="4 option purchase (filing date)"),
          d[d["type"] == "sell"].assign(group="5 member SALE (filing date)"),
          # the "Pelosi tracker" itself (her filings include her husband's trades). One member, so judge it
          # with care: picked because she is famous, which is exactly how hindsight sneaks in.
          buys[buys["member"].str.contains("Pelosi", case=False, na=False)].assign(group="6 Nancy Pelosi purchase (filing date)"),
          buys.assign(day=buys["trade_day"], group="9 purchase by TRADE date (NOT tradable: hindsight)")]
    lag = (d["filed_date"] - d["trade_date"]).dt.days
    print(f"  congress: {len(d):,} trades, {d['member'].nunique()} members, median filing lag {lag.median():.0f} days "
          f"(90th pct {lag.quantile(.9):.0f})")
    return pd.concat([e[["day", "ticker", "group"]] for e in ev if len(e)], ignore_index=True)


def fmt(df: pd.DataFrame) -> str:
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:+.2f}" if ("mean" in c or c.endswith("_t") or c.startswith("oos")) else f"{v:.2f}")
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    return head + "\n".join("| " + " | ".join(str(x) for x in r) + " |" for r in d.itertuples(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--no-save", action="store_true", help="don't overwrite input_status.csv (the evening model's file)")
    a = ap.parse_args()
    paths.ensure_dirs()
    feats = load_features() if a.no_build else build_features()
    # research only: never look at the locked holdout window (src/i_pipeline/holdout.py).
    from src.i_pipeline import holdout
    feats = holdout.clip_for_research(feats)
    print("walk-forward scoring (all inputs, so the bar counts every test)")
    res = walk_forward_eval(feats, verbose=False)
    if not a.no_save:
        save_status(res)
    st = res.status_now
    new = st[st["source"].isin(NEW_SOURCES)]
    bar = float(st["pass_bar"].iloc[0])

    prices = load_prices()
    ctx = make_context(prices)
    # event-study exits must also end before the holdout window: cut prices there (exit = NaN after it).
    hs = pd.Timestamp(holdout.HOLDOUT_START)
    ctx.open = ctx.open[ctx.open.index < hs]
    ctx.extras["benchmark_open"] = ctx.extras["benchmark_open"][ctx.extras["benchmark_open"].index < hs]
    mem = membership(ctx)
    lines = [f"# Alternative inputs: honest test ({datetime.now():%Y-%m-%d})", "",
             f"Inputs scored: {len(st)} (bar to PASS: t >= {bar:.2f} over the last 12 unseen months). "
             f"Passing now: {', '.join(st.loc[st['status'] == 'PASS', 'feature']) or 'none'}.", "",
             "## Walk-forward (rank IC vs 5-day return over SPY, signs learned only from the past)", "",
             fmt(new[["feature", "status", "sign", "oos_ic_12m", "oos_t_12m", "oos_ic_all", "oos_t_all", "oos_blocks_all", "coverage"]]), ""]
    for name, fn in (("insider", insider_events), ("congress", congress_events)):
        try:
            ev = fn(ctx)
        except Exception as ex:
            lines += [f"## Event study: {name}", "", f"not run: {type(ex).__name__}: {ex}", ""]
            continue
        if ev is None or ev.empty:
            lines += [f"## Event study: {name}", "", "no data on disk yet", ""]
            continue
        r = study(ev, ctx.open, ctx.extras["benchmark_open"], member=mem)
        r.to_csv(paths.event_study_dir / f"{name}_by_year.csv", index=False)
        s = summary_table(r)
        s.to_csv(paths.event_study_dir / f"{name}_summary.csv", index=False)
        lines += [f"## Event study: {name} (S&P 500 members on the event day, excess return vs SPY, %)", "",
                  fmt(s), "",
                  "t uses weekly averages of events; years_pos = calendar years (with 10+ events) where the average was positive.", ""]
    d = dictionary.build(feats)
    dictionary.save(d)
    dictionary.write_markdown(d)
    out = paths.backtest_dir / f"alt_inputs_{datetime.now():%Y%m%d}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

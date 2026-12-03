"""Segment weights: an input that only works in small stocks gets tilted toward them, and a segment with
little data barely moves. Synthetic data only."""
import numpy as np
import pandas as pd

from src.j_ledger import segments as S


def make(n_days=400, n=90, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    rows = []
    size = np.arange(n)  # fixed dollar volume rank: T00 smallest
    for d in dates:
        x = rng.normal(size=n)
        small = size < n / 3
        y = np.where(small, 0.02 * x, 0.0) + rng.normal(0, 0.01, n)
        for i in range(n):
            rows.append({"date": d, "ticker": f"T{i:02d}", "x.sig": x[i], "price.dollar_volume_20d": float(size[i]),
                         "y_excess_5d": y[i]})
    f = pd.DataFrame(rows)
    f.loc[f["date"].isin(dates[-6:]), "y_excess_5d"] = np.nan
    return f


def test_shrink_pulls_thin_segments_to_global():
    w, s, m = S.shrink(seg_ic=0.10, global_ic=0.02, seg_se=0.05)
    assert w < 0.1 and m < 1.5                      # noisy (little data): almost no tilt
    w2, s2, m2 = S.shrink(seg_ic=0.10, global_ic=0.02, seg_se=0.002)
    assert w2 > 0.9 and m2 == S.MAX_MULT            # precise (lots of data): big tilt (capped)
    assert S.shrink(0.1, -0.01, 0.002)[2] == 1.0     # a non-working input is never tilted


def test_size_tilt_found():
    f = make()
    status = pd.DataFrame({"feature": ["x.sig"], "sign": [1.0]})
    t = S.segment_table(f, status, S.labels_for(f, None, None))
    size = t[t["dimension"] == "size"].set_index("segment")
    assert size.loc["small", "mult"] > 1.3
    assert size.loc["large", "mult"] < 0.7


def test_ticker_multipliers_default_to_one():
    f = make(n_days=60)
    today = f[f["date"] == f["date"].max()].set_index("ticker")
    m = S.ticker_multipliers("x.unknown", today, pd.DataFrame(columns=S.COLS), {}, f["date"].max())
    assert (m == 1.0).all()


def test_regimes_labels():
    c = pd.Series(np.linspace(100, 200, 400), index=pd.bdate_range("2024-01-01", periods=400))
    r = S.regimes(c).dropna()
    assert set(r.unique()) <= {"up_calm", "up_volatile", "down_calm", "down_volatile"}
    assert r.str.startswith("up").all()

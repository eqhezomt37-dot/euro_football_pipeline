import numpy as np
import pandas as pd
from reversal import pair, reverse, recent, best, adjusted


def sample():
    d = pd.date_range("2025-08-01", periods=13, tz="UTC")
    return pd.DataFrame(
        dict(
            match_id=range(13),
            market_key="corner_line",
            line=9.75,
            side_tag="under",
            mcat="corner",
            hk_odds=0.81,
            unit=-0.5,
            season="2025-26",
            sales_day=d.strftime("%Y-%m-%d"),
            ready_at=d + pd.Timedelta(hours=18),
        )
    )


def test_pair():
    p = sample()
    p["unit"] = [-1.0, -0.5, 0, 0.5, 1] + [-0.5] * 8
    q = p.assign(side_tag="over", unit=-p.unit, hk_odds=0.98)
    q.loc[6, "line"] = 10.0
    q.loc[7, "hk_odds"] = 0.75
    x = pair(p, q)
    assert x.index[~x.eligible].tolist() == [6, 7]
    r = reverse(x[x.eligible])
    assert r.unit.tolist()[:5] == [1, 0.5, 0, -0.5, -1] and r.hk_odds.eq(0.98).all()


def test_sales_cut():
    p = sample()
    p.loc[0, "ready_at"] = p.loc[11, "ready_at"]
    p.loc[10, "sales_day"] = p.loc[11, "sales_day"]
    p.loc[12, "season"] = "2026-27"
    assert not recent(p).any()
    p.loc[0, "ready_at"] = p.loc[1, "ready_at"]
    assert recent(p).loc[lambda z: z].index.tolist() == [10, 11]
    shuffled = p.sample(frac=1, random_state=8)
    assert recent(shuffled).sort_index().equals(recent(p))


def test_one_match():
    p = sample().assign(score=1.6, pair_id="b")
    x = best(pd.concat([p, p.assign(score=1.8, pair_id="a")]))
    assert x.match_id.is_unique and x.score.eq(1.8).all()
    t = pd.DataFrame(
        dict(ev=[0.0, 0.0, 0.0], bias=[0.4, -0.4, np.nan], hk_odds=1.0, r=0.2, t=0.5)
    )
    assert np.allclose(adjusted(t), [0.08, -0.08, 0.0])


def test_order_inside_sales_day():
    # 早场 ID 更大也不能覆盖同一销售日晚场的结果。
    t = sample().iloc[:3].copy()
    t["match_id"] = [99, 2, 3]
    t.loc[1, "sales_day"] = t.loc[0, "sales_day"]
    t.loc[1, "ready_at"] = t.loc[0, "ready_at"] + pd.Timedelta(hours=2)
    t.loc[0, "unit"] = 1.0
    assert recent(t, 1).tolist() == [False, False, True]


def test_learned_prefix():
    from reversal import learned, quality

    t = pd.DataFrame(
        dict(
            season=["2024-25", "2024-25", "2025-26"],
            mcat="card",
            available=[1, 4, 5],
            cut=[0, 0, 3],
            unit=1.0,
            r=0.2,
            t=0.5,
            bias=0.1,
        )
    )
    a = learned(t)
    assert a.factor.iloc[0] == 0 and a.factor.iloc[2] > 0
    t.loc[1:, "unit"] = -1.0
    assert learned(t).factor.equals(a.factor)
    assert quality(a).iloc[2]["nll修正"] < quality(a).iloc[2]["nll原"]

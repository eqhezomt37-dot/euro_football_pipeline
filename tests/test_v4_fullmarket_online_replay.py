"""用独立手算波次验时点、容量、真假报价和强键，不用训练数据。"""
import numpy as np
import pandas as pd
from scripts import v4_fullmarket_online_replay as r


def frame():
    at=pd.to_datetime(["2024-02-01 20:00Z","2024-02-02 20:00Z","2024-02-02 20:00Z","2024-02-02 21:00Z"])
    ko=at+pd.Timedelta(minutes=20)
    return pd.DataFrame(dict(match_id=np.array([3000000001,3000000002,3000000002,3000000003],dtype="int64"),
        opportunity_key=["old","real","derived","late"],kickoff_utc=ko,decision_at=at,
        label_available_at=ko+pd.Timedelta(minutes=150),eligible=True,legal_mask=31,hk_odds=.8,
        sales_day=(at-pd.Timedelta(hours=4)).strftime("%Y-%m-%d"),price_origin=["observed","observed","model_derived","observed"],
        pure_unit=[0,1,-1,1],**{r.D:[.20,.30,.35,.9]}))


def test_frozen_waves_dedupe_cap_source_and_hidden_outcomes():
    g=frame()
    z,_=r.replay(g,r.D,.60,1)
    assert list(z.opportunity_key)==["old","derived"]
    assert list(r.replay(g[g.price_origin=="observed"],r.D,.60,1)[0].opportunity_key)==["old","real"]
    shorter=g.iloc[:3].assign(pure_unit=[-1,-1,1])
    assert list(r.replay(shorter,r.D,.60,1)[0].opportunity_key)==list(z.opportunity_key)


def test_maturity_not_future_and_no_filling_unknown():
    g=frame();g.loc[0,r.D]=.8
    z,_=r.replay(g,r.D,.60,1)
    assert list(z.opportunity_key)==["old","late"]
    for value in (pd.NaT,g.iloc[1].decision_at):
        g.loc[0,"label_available_at"]=value
        assert list(r.replay(g,r.D,.60,1)[0].opportunity_key)==["old","derived"]


def test_fast_path_matches_full_receipt_path_exactly():
    """不变量测试：快速无逐波哈希通道与原全回执通道选单、顺序、波次数 100% 一致。"""
    rng = np.random.default_rng(42)
    base = pd.Timestamp("2024-03-01 18:00Z")
    rows = []
    for day_i in range(6):
        for wave_i in range(4):
            at = base + pd.Timedelta(days=day_i, hours=wave_i)
            ko = at + pd.Timedelta(minutes=20)
            for m_i in range(3):
                mid = np.int64(3100000000 + day_i * 100 + wave_i * 10 + m_i)
                for k_i in range(2):
                    rows.append(dict(
                        match_id=mid,
                        opportunity_key=f"m{m_i}_k{k_i}",
                        kickoff_utc=ko,
                        decision_at=at,
                        label_available_at=ko + pd.Timedelta(minutes=150),
                        eligible=True,
                        legal_mask=31,
                        hk_odds=float(rng.uniform(0.55, 1.05)),
                        sales_day=(at - pd.Timedelta(hours=4)).strftime("%Y-%m-%d"),
                        price_origin="observed",
                        pure_unit=0.0,
                        **{r.D: float(rng.uniform(-0.05, 0.25))},
                    ))
    g = pd.DataFrame(rows)
    for gate in (0.60, 0.70, 0.76):
        for cap in (3, 5):
            z_slow, w_slow = r.replay(g, r.D, gate, cap, include_wave_receipts=True)
            z_fast, w_fast = r.replay(g, r.D, gate, cap, include_wave_receipts=False)
            assert w_fast == w_slow
            assert np.array_equal(z_fast.index.to_numpy(dtype="int64"), z_slow.index.to_numpy(dtype="int64"))
            assert list(z_fast.match_id) == list(z_slow.match_id)
            assert list(z_fast.opportunity_key) == list(z_slow.opportunity_key)

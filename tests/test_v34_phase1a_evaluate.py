"""合成 fixture 验收：边界与归因，不读真实资产、无需拟合。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.v34_phase1a_evaluate import ARMS, direction, evaluate, metrics, orient

WIN="2024-25_2024-11"


def fixture_book(arm, n=30):
    rows=[]
    for i in range(n):
        for market, sides in [("asian_handicap",("home","away")),("home_goal_ft",("over","under"))]:
            observed=market=="asian_handicap"
            if arm!="L-JJ" and not observed and i==1: continue
            line=.25 if observed else 1.5
            if not observed and arm=="L-JJ" and i==2: line+=.25
            signed=(1 if i%3 else -1) * (1 if observed else .5)
            for j,side in enumerate(sides):
                score=(2.0-i*.012)*(1 if j==0 else -1)
                rows.append(dict(window_id=WIN,arm=arm,match_id=np.int64(i+1),
                    market_key=market,side_tag=side,line=-line if side=="away" else line,
                    price_origin="observed" if observed else "model_derived",market="全场让球" if observed else "全场主队进球*",
                    clock="J1" if arm=="L-JJ" else "T-20",is_half=False,is_star=int(not observed),
                    kickoff_utc=f"2024-11-{i+1:02d}T12:00:00Z",
                    decision_at=f"2024-11-{i+1:02d}T11:40:00Z",
                    season="2024-25",team_played_min=8,pool_tag="Real_Asian" if observed else "Derived_Star",
                    mcat="goal",league="EPL",kind="hcap" if observed else "team_total",
                    sales_day=f"2024-11-{i+1:02d}",hk_odds=.85 if arm=="L-JJ" else .95,
                    score=score,score_raw=score,pure_unit=signed*(1 if j==0 else -1)))
    return pd.DataFrame(rows)


def test_rates_prices_and_pairs():
    a=orient(fixture_book("L-JJ",1))
    assert len(a)==4 and a.match_id.nunique()==1
    h=a.iloc[[0,2]].copy()
    assert metrics(h)["pure_unit"]==-1.5 and metrics(h)["pnl_w"]==-1.5
    a["score_raw"]=0
    assert direction(a)=={"n_pairs":2,"tie_n":2,"direction_hit":.5}
    a.loc[0,"pure_unit"]=.5
    with pytest.raises(ValueError): orient(a)


def test_five_arms_paired_bridge(tmp_path):
    p=tmp_path/"synthetic.parquet"; out=tmp_path/"out"
    pd.concat([fixture_book(a) for a in ARMS],ignore_index=True).to_parquet(p,index=False)
    cfg=json.loads((Path(__file__).resolve().parents[1]/"model/registry/deployments/active.json").read_text("utf-8-sig"))
    evaluate([p],out,cfg)
    m=pd.read_csv(out/"metrics.csv")
    z=m[(m.comparison=="L-JJ:L-JT")&(m.scope=="all_common:neutral_top10")]
    assert len(z)==2 and (z.rows==3).all()
    c=pd.read_csv(out/"coverage.csv").iloc[0]
    assert (c.same_line,c.changed,c.a_only,c.b_only)==(116,2,2,0)
    b=pd.read_csv(out/"price_bridge.csv")
    fixed=b[b.comparison.eq("L-JJ:L-JT")]
    assert (fixed.price_only_delta_pnl_w>=0).all()
    ci=json.loads((out/"calendar_intervals.json").read_text("utf-8-sig"))
    assert ci and {x["windows"][WIN]["calendar_days"] for x in ci}=={31}

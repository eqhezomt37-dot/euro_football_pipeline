"""Zero-fit checks for the card-window experiment and shard/selection contracts."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scripts import v4_card_48m as c, v4_card_48m_jobs as jobs, v4_card_48m_score as sc
from scripts import v4_sameenv_anchor as a


def plan():
    p={}
    for i in range(29):
        same=i<21
        first=dict(rows=10000+i*1000,keys="a")
        second=dict(first) if same else dict(rows=20000+i*1000,keys="b")
        p[f"w{i:02}" if i<28 else "freeze"]=dict(shared=same,arms=dict(zip(c.ARMS,(first,second))),
                                                 cells=[c.SHARED] if same else list(c.ARMS))
    return p


def test_grid_cost_and_exact_shared_cell():
    p=plan();jobs.validate_plan(p)
    parts=jobs.split(p)
    assert len(parts)==5 and sorted(w for ws,_ in parts for w in ws)==sorted(p)
    assert sum(len(jobs.expected(p,w))*5 for w in p)==370
    for w in p:
        assert len(jobs.expected(p,w))==(2 if p[w]["shared"] else 4)
    p["w00"]["arms"][c.ARMS[1]]["keys"]="drift"
    with pytest.raises(ValueError,match="proof"):jobs.validate_plan(p)


def test_fold_maturity_and_distinct_window(monkeypatch):
    cutoff=pd.Timestamp("2026-03-01",tz="UTC")
    def row(mid,day,season="2024-25",market="card"):
        time=pd.Timestamp(day,tz="UTC")
        return dict(match_id=np.int64(mid),market_key="card_line",side="over",mcat=market,season=season,
                    kickoff_utc=time,_decision=time-pd.Timedelta(minutes=20),_ready=time+pd.Timedelta(minutes=150))
    dev=pd.DataFrame([row(2,"2025-12-01"),row(1,"2022-10-01","2022-23"),row(3,"2026-02-28 23:00"),
                      row(4,"2026-04-01","2026-27"),row(5,"2025-12-01",market="goal")])
    monkeypatch.setattr(c.r,"target_window",lambda *x:(cutoff,None));_,z=c.folds(dev,"dev")
    assert z[0].match_id.tolist()==[2] and z[1].match_id.tolist()==[1,2]


def test_receipt_payload_tamper(tmp_path):
    info=dict(seeds=[42],family="xgboost")
    for n in c.paths([42],"xgboost"):(tmp_path/n).write_bytes(b"payload")
    info["files"]={n:a.sha(tmp_path/n) for n in c.paths([42],"xgboost")}
    (tmp_path/"card.receipt.json").write_text(json.dumps(info))
    assert c.verify(tmp_path,{"seeds":[42]})==info
    (tmp_path/"card_seed_42.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError,match="payload"):c.verify(tmp_path,{"seeds":[42]})


def test_eb_future_rows_and_pressure_never_enter():
    t=pd.Timestamp("2025-11-01",tz="UTC")
    q=pd.DataFrame({"match_id":[1,2,3],"mcat":"card","price_origin":"observed",
                    "season":["2024-25","2025-26","2026-27"],"decision_at":[t-pd.Timedelta(days=3),t,t-pd.Timedelta(days=10)],
                    "kickoff_utc":[t-pd.Timedelta(days=3),t,t-pd.Timedelta(days=10)],"label_ok":True,
                    "ready_ns":[(t-pd.Timedelta(days=2)).value,t.value,(t-pd.Timedelta(days=9)).value],
                    "ev_unit":[.25,.25,.25],"unit":[1,-1,-1],"pnb":[.6,.6,.6],"y_nb":[1,0,0]})
    x,_=sc.coefficients(q,t,"w")
    y,_=sc.coefficients(q.iloc[:1],t,"w")
    for k in x:np.testing.assert_array_equal(x[k],y[k])


def test_ci_paired_week_zero_and_dd():
    z=pd.DataFrame(dict(sales_day=["2025-01-06","2025-01-07","2025-01-13"],unit=[1,-1,-1],pnl_w=[.8,-1,-1]))
    weeks=pd.PeriodIndex(pd.to_datetime(z.sales_day).dt.to_period("W-SUN").unique())
    draw=np.random.default_rng(1).integers(0,len(weeks),(5000,len(weeks)))
    rows=sc.ci_pair(z,z,weeks,draw)
    assert all(x["delta"]==x["lo95"]==x["hi95"]==0 and x["B"]==5000 for x in rows)
    assert len(rows)==8


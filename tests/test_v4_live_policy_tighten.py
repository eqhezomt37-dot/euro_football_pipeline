import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from products.policy import select_v4_online
from scripts import v4_live_policy_tighten as study
from scripts import v4_live_recover_oof as restore

def panel():
    # 重排成熟顺序：1月2日的行比3日的行更晚成熟；另有精确30天边界及晚到标签。
    times=pd.to_datetime(["2025-01-01 00:00","2025-01-02 12:00","2025-01-03 08:00","2025-01-03 12:00",
                          "2025-02-01 12:00","2025-02-01 12:00","2025-02-03 12:00"],utc=True)
    ko=times+pd.Timedelta(minutes=20);ready=pd.Series(ko+pd.Timedelta(minutes=150))
    ready.iloc[0]=pd.Timestamp("2025-02-01 12:00Z")
    return pd.DataFrame(dict(match_id=np.arange(2**31+10,2**31+17,dtype=np.int64),opportunity_key="side",
        kickoff_utc=ko,decision_at=times,label_available_at=ready,eligible=True,hk_odds=.80,legal_mask=31,
        ev_unit=[.99,.10,.20,.90,.40,.95,.50]))

def online(g,q,days,fast):
    return select_v4_online(g,mode="live_wave",ev_min=.02,history_ev_floor=.02,cap=5,hard_cap=5,history_days=days,
        history_maturity="mature_only",history_unit="wave_fixture_best",history_water_min=.60,exec_water_min=.60,
        q_quantile=q,include_wave_receipts=not fast)

@pytest.mark.parametrize("days",[None,30,60,90])
@pytest.mark.parametrize("q",[.25,.5,.7,.85,.9])
def test_exact_reference_q_direction_and_maturity(days,q):
    g=panel()
    for f in (g,g.iloc[::-1]):
        fast,fm=online(f,q,days,True); ref,rm=online(f,q,days,False)
        assert fast.match_id.dtype==np.int64 and fast.match_id.tolist()==ref.match_id.tolist()
        assert fm["q_threshold"]==pytest.approx(rm["q_threshold"],abs=1e-15)
    now=g.iloc[:6].copy()
    # 1月2日同一时刻在30日窗口左边界，1月1日的迟报恰好在当前决策时刻，不使用。
    picked,meta=online(now,q,30,True)
    assert meta["q_threshold"]==pytest.approx(np.quantile([.10,.20,.90],q))
    assert (now.iloc[4].match_id in picked.match_id.values)==(.4>=np.quantile([.10,.20,.90],q))

def test_earlier_outputs_do_not_change_with_future():
    g=panel(); prefix=g.iloc[:6]
    x,_=online(g,.70,30,True);y,_=online(prefix,.70,30,True)
    assert x.loc[x.decision_at<=prefix.decision_at.max(),"match_id"].tolist()==y.match_id.tolist()

def test_exact_bytes_no_overwrite(tmp_path):
    origin=tmp_path/"original";dest=tmp_path/"restored";origin.write_bytes(b"real");key=hashlib.sha256(b"real").hexdigest()
    restore.publish_exact(origin,dest,key);restore.publish_exact(origin,dest,key)
    assert dest.read_bytes()==b"real"
    dest.write_bytes(b"other")
    with pytest.raises(ValueError):restore.publish_exact(origin,dest,key)
    assert dest.read_bytes()==b"other" and not list(tmp_path.glob("*.tmp"))

def test_prespecified_dev_slate():
    keys=study.frozen_grid([study.a.D,study.a.X]); assert len(set(keys))==1920
    def sample(k):
        return {"key":list(k),"main":{"n":100,"pure":10,"unb":.6,"dd":4,"loss":3,"days":3},"observed_w":2,
                "season":{s:{"n":30,"pure":2} for s in study.SEASONS}}
    rows=[sample(k) for k in keys]
    cand=study.Cell(study.a.D,"observed_only",.04,.5,30,5,.6)
    pair={cand,cand._replace(pool="all")}
    for k,r in zip(keys,rows):
        if k in pair:r["main"].update(unb=.61,pure=11)
    assert study.anchored_choices(rows)==[cand]
    rows[keys.index(cand)]["season"][study.SEASONS[-1]]["n"]=22  # <80%，不能靠最后一季断供取胜
    assert not study.anchored_choices(rows)
    with pytest.raises(ValueError):study.anchored_choices(rows[:-1])

def test_no_dev_lock_never_opens_exposure(tmp_path,monkeypatch):
    monkeypatch.setattr(study,"OUT",tmp_path)
    monkeypatch.setattr(study.template,"score_stress",lambda *a:pytest.fail("未锁定名单不得打开压力季"))
    with pytest.raises(FileNotFoundError):study.stress()
    assert list(tmp_path.iterdir())==[]

def test_racing_same_cell_cannot_overwrite_conflicting_metrics(tmp_path):
    path=tmp_path/"cell.json"; fields={"key":["A"],"main":{"n":2},"season":{},"market":{},"observed_w":1,"last_threshold":.25}
    study.cache_once(path,dict(fields,seconds=3));study.cache_once(path,dict(fields,seconds=12))
    with pytest.raises(ValueError,match="两次科学结果不同"):study.cache_once(path,dict(fields,observed_w=-9))
    assert __import__("json").loads(path.read_bytes())["seconds"]==3

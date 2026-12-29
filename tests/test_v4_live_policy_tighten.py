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
    rows[keys.index(cand)]["season"][study.SEASONS[-1]]["n"]=10  # <35%，三档均不能靠单季断供取胜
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

def test_grouped_replay_e0():
    # 多场同波争日容量、相同分数及同场不同方向、迟到成熟与不合资格候选。
    from products.policy import _batch_live_replay
    groups=[]
    for j in range(12):
        current=panel().copy()
        current["match_id"]+=np.int64(j*100)
        current["ev_unit"]=np.round(current.ev_unit*(1 if j%3 else .7),2)
        groups.append(current)
    g=pd.concat(groups,ignore_index=True)
    other=g.iloc[::3].copy();other["opportunity_key"]="opposite";other["ev_unit"]-=.02
    g=pd.concat([g,other],ignore_index=True).iloc[::-1].reset_index(drop=True)
    g["price_origin"]=np.where(np.arange(len(g))%3,"observed","model_derived")
    g.loc[g.index[::13],"legal_mask"]=0;g.loc[g.index[::11],"eligible"]=False
    g["rowid"]=g.index.to_numpy(np.int64)
    g["pure_unit"]=np.where(g.index%3,1.,-1.);g["pnl_w"]=np.where(g.pure_unit.eq(1),g.hk_odds,-1.)
    cells=[(d,q,c) for d in (None,30,60,90) for q in (.25,.70,.90) for c in (3,5)]
    for scope in ("all","observed"):
        frame=g if scope=="all" else g.loc[g.price_origin.eq("observed")]
        for floor,water in ((.02,.60),(.08,.76)):
            out=_batch_live_replay(frame,ev_floor=floor,water_min=water,cells=cells)
            for days,q,cap in cells:
                p,th=out[days,q,cap]
                for audit in (False,True):
                    ref,meta=select_v4_online(frame,mode="live_wave",history_days=days,q_quantile=q,
                        cap=cap,hard_cap=cap,ev_min=floor,history_ev_floor=floor,
                        history_water_min=water,exec_water_min=water,include_wave_receipts=audit)
                    assert p.rowid.tolist()==ref.rowid.tolist()
                    assert th==meta["q_threshold"]
                    assert p.pure_unit.sum()==ref.pure_unit.sum() and p.pnl_w.sum()==ref.pnl_w.sum()


def test_v2_mismatched_pool_never_admitted(monkeypatch,tmp_path):
    from scripts import v4_live_devonly_oof as v2
    old=panel().rename(columns={"ev_unit":"unit"}).assign(market_key="card",side_tag="over",
        line=2.5,is_star=0,price_origin="observed",season="2024-25")
    new=old.copy()
    # 字段类型不同但同瞬间不得误报；实际水位变化与新旧强键必须拒收。
    new["label_available_at"]=new.label_available_at.map(lambda t:t.isoformat())
    assert v2.agreement(new,old)["exact"]
    new.loc[0,"hk_odds"]=.77;new.loc[1,"line"]=2.75
    x=v2.agreement(new,old)
    assert x["same_keys"]==6 and x["new_only"]=={"observed":1} and x["old_only"]=={"observed":1}
    assert x["field_differences"]["hk_odds"]==1 and not x["exact"]
    monkeypatch.setattr(v2,"contract",lambda:{"v":2})
    monkeypatch.setattr(v2,"WINDOWS",())
    (tmp_path/"summary.json").write_text(__import__("json").dumps({"contract":{"v":2},"partitions":{},"comparison":x}))
    with pytest.raises(ValueError,match="100%"):v2.get_verified(tmp_path)


def test_v2_fails_on_exposure_or_future_quote():
    from scripts import v4_live_devonly_oof as v2
    f=panel().rename(columns={"ev_unit":"unit"}).assign(market_key="card",side_tag="over",
        line=2.5,is_star=0,price_origin="observed",season="2024-25",unit=1.)
    f["_decision"]=f.decision_at;f["_ready"]=f.label_available_at
    f["quote_time"]=f.decision_at;f["decision_as_of_utc"]=f.decision_at;f["live_cutoff_utc"]=f.decision_at
    v2.valid_source(f.copy())
    bad=f.copy();bad.loc[0,"season"]="2026-27"
    with pytest.raises(ValueError):v2.valid_source(bad)
    bad=f.copy();bad.loc[0,"quote_time"]+=pd.Timedelta(seconds=1)
    with pytest.raises(ValueError):v2.valid_source(bad)

def test_legacy_d_import_checks_signed_frozen_cache(tmp_path,monkeypatch):
    import json
    import hashlib
    from scripts import v4_live_policy_tighten as s
    old=tmp_path/"old"; old.mkdir()
    new=tmp_path/"new"; new.mkdir()
    monkeypatch.setattr(s.recovery,"OUT",old)
    blob=b"previous frozen python source\n"
    monkeypatch.setattr(s.subprocess,"check_output",lambda *a,**kw:blob)
    names=["v4_live_policy_tighten.py","policy.py","v4_cards_stress_2627.py",
           "v4_live_recover_oof.py","v4_cards_full_template.py"]
    rule={"code_sha":{n:hashlib.sha256(blob).hexdigest() for n in names},
          "dual_sha":s.a.DUAL,"card_map_sha":s.recovery.REF_SHA}
    base=old/("cache_"+hashlib.sha256(json.dumps(rule,sort_keys=True).encode()).hexdigest()[:16])
    base.mkdir()
    keys=s.frozen_grid([s.a.D]);k=keys[0]
    def name(k):return hashlib.sha256(json.dumps(list(k)).encode()).hexdigest()+".json"
    entries={name(k):"0"*64 for k in keys}
    data=dict(key=list(k),main={},season={},market={},observed_w=1,last_threshold=.1)
    target=base/name(k);target.write_text(json.dumps(data),"utf-8")
    entries[name(k)]=s.a.sha(target)
    result={"grid_cells":960,"exposure_rows":0,"physical_fits":0,"rule":rule,"record_keys_sha":entries}
    (old/"scan-d_summary.json").write_text(json.dumps(result),"utf-8")
    gauge=lambda k:new/name(k)
    assert s.reuse_legacy_d(new,[k],gauge)==1 and json.loads(gauge(k).read_bytes())==data
    assert s.reuse_legacy_d(new,[k],gauge)==0
    gauge(k).unlink();target.write_text("{}",encoding="utf-8")
    with pytest.raises(ValueError):s.reuse_legacy_d(new,[k],gauge)
    assert target.read_text("utf-8")=="{}" and not gauge(k).exists()

def test_three_tier_independent_coverage_and_freeze():
    keys=study.frozen_grid([study.a.D,study.a.X])
    def sample(k):
        return {"key":list(k),"main":{"n":100,"pure":10,"unb":.6,"dd":4,"loss":3,"days":3},"observed_w":2,
                "season":{y:{"n":100,"pure":2} for y in study.SEASONS}}
    rows=[sample(k) for k in keys]
    # 三档都有不同可选项；仅真实报价过门而全池失败，不得入档。
    for count,q,rate in ((80,.50,.61),(60,.70,.63),(40,.85,.66),(30,.90,.90)):
        for scope in ("observed_only","all"):
            k=study.Cell(study.a.D,scope,.04,q,30,5,.6)
            r=rows[keys.index(k)]
            r["main"].update(n=count,unb=rate,pure=11)
            for y in study.SEASONS:r["season"][y]["n"]=count
    result=study.tier_choices(rows)
    assert {name:[k.q for k in ks] for name,ks in result.items()}=={"high":[.5],"middle":[.7],"selective":[.85]}
    mid=study.Cell(study.a.D,"all",.04,.7,30,5,.6)
    rows[keys.index(mid)]["season"][study.SEASONS[0]]["n"]=54
    assert study.tier_choices(rows)["middle"][0].q==.5


def test_new_dual_member_mask_and_seed_budget():
    from scripts import v4_live_dual_devonly as d2
    assert d2.SEEDS==(42,2024,7,100,2025) and len(d2.MEMBERS)*len(d2.SEEDS)==10
    # 合法格点为 FL/FW；双树概率平均，不是把旧EV掩码后冒充五态。
    p=np.array([[.3,0,0,0,.7]])
    q=np.array([[.5,0,0,0,.5]])
    assert np.array_equal(d2.validate_members([p,q],np.array([17],dtype=np.int64),np.array([1.])),.5*(p+q))
    q=np.array([[.5,.2,0,0,.3]])
    with pytest.raises((ValueError,AssertionError)):d2.validate_members([p,q],np.array([17],dtype=np.int64),np.array([1.]))


def test_fixed_pressure_profiles_prespecified_no_duplicates():
    from scripts import v4_live_d_stress_fixed as a
    keys=a.fixed()
    assert len(keys)==len(set(keys))==28 and all(k.arm==study.a.D and k.cap==5 for k in keys)
    assert sum(k==k.base() for k in keys)==6


def test_drop_negative_total_rows_keeps_valid_handicaps_and_totals():
    from scripts import v4_live_dual_devonly as d2
    df=pd.DataFrame(dict(
        match_id=np.arange(2**31+1,2**31+9,dtype=np.int64),
        kind=["total","total","total","team_total","team_total","ah","ah","ah"],
        line=[-0.75,0.0,2.5,-0.5,1.5,-0.75,0.0,0.25],
    ))
    clean,dropped=d2.drop_negative_total_rows(df)
    assert dropped==3
    assert clean.match_id.dtype==np.int64
    assert clean.match_id.tolist()==[2**31+3,2**31+5,2**31+6,2**31+7,2**31+8]
    # 无脏行时返回原行数且 dropped == 0
    clean2,dropped2=d2.drop_negative_total_rows(clean)
    assert dropped2==0 and len(clean2)==5


def test_tree_threads_context_overrides_only_when_gt_one(monkeypatch):
    import lightgbm as lgb
    import xgboost as xgb
    from scripts import v4_live_dual_devonly as d2
    seen=[]
    monkeypatch.setattr(lgb,"train",lambda p,*a,**kw:seen.append(("lgb",p.get("num_threads"))))
    monkeypatch.setattr(xgb,"train",lambda p,*a,**kw:seen.append(("xgb",p.get("nthread"))))
    monkeypatch.setattr(xgb,"DMatrix",lambda *a,**kw:seen.append(("dm",kw.get("nthread"))))
    with d2.tree_threads(1):
        lgb.train({"num_threads":1});xgb.train({"nthread":1});xgb.DMatrix(nthread=1)
    with d2.tree_threads(4):
        lgb.train({"num_threads":1});xgb.train({"nthread":1});xgb.DMatrix(nthread=1)
    assert seen==[("lgb",1),("xgb",1),("dm",1),("lgb",4),("xgb",4),("dm",4)]

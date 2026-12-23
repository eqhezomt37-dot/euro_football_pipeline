"""历史包与全部回执均为 tmp 内合成；不搜索本机真实资产。"""
import numpy as np
import pandas as pd
import pytest

from scripts import kaggle_m3_history_runner as h
from scripts import eval_m3_history_memory as evaluation


LANE="big5_live"


@pytest.fixture
def pack(tmp_path):
    cfg=h.base.load_config()
    cfg["models"]["lightgbm"].update(n_estimators=2,min_child_samples=2)
    cfg["windowing"]["min_train_rows"]=16
    full=cfg["tracks"][LANE]["full_features"]
    # 31 个自然月 + 独立历史；Dev 之前一些窗口长短不同，晚期窗口也会有差异。
    dev=pd.date_range("2023-08-03 17:00Z",periods=32,freq="MS")+pd.Timedelta(days=4)
    dates=[pd.Timestamp(f"{y}-10-01 17:00Z") for y in range(2019,2023)]+list(dev[:31])
    rows=[]
    for i,k in enumerate(dates):
        year=k.year-int(k.month<7)
        for j,m in enumerate(sorted(h.base.ALL20)):
            u=h.batch.UNITS[(i+j)%5]
            derived=m.startswith(("away_","home_"))
            rows.append(dict(match_id=np.int64(2**53+1+i),market=m,side="over",market_key=m,side_tag="over",
                    line=1.25,mcat="corner" if "corner" in m else ("card" if "card" in m else "goal"),
                    season=f"{year}-{str(year+1)[2:]}",league="英超",kickoff_utc=k,
                    label_available_at=k+pd.Timedelta(hours=3),y_unb=int(u>=0),unit=u,
                    pool_tag="Derived_Star" if derived else "Real_Asian",price_origin="observed",
                    kind="total",is_half=int("half" in m),is_star=int(derived),season_round=6,market_name="大小球",
                    hk_odds=.91,**{c: float(i+j) for c in full}))
    raw=pd.DataFrame(rows)
    path=tmp_path/f"{LANE}_hist1926.parquet"
    raw.to_parquet(path,index=False)
    h.batch.save_json(tmp_path/"manifest.json",dict(data_sha256={LANE:h.base.file_sha(path)},
                     common_legal_features={LANE:full[:2]},common_markets_mcat=["goal","corner"],seasons=h.SEASONS))
    return cfg,raw


@pytest.mark.parametrize("pos",range(8))
def test_fold_hash_binds_each_component(pos):
    a=["data","train","valid",["a","b"],"UNB","equal",{"lr":.1},[42,2024]]
    b=a.copy()
    b[pos]=["data2","train2","valid2",["b","a"],"UNIT","fixture",{"lr":.2},[7,2024]][pos]
    assert h.fingerprint(*a)!=h.fingerprint(*b)


def test_common_and_strict_maturity(pack):
    cfg,raw=pack
    d=h.prepare(raw,LANE,cfg,False)
    assert set(d.market)==set(h.GC) and len(h.GC)==16 and d.match_id.dtype==np.dtype("int64")
    assert d.match_id.min()==2**53+1
    w,_,v=h.base.windows(d,cfg,1)[0]
    cutoff=h.batch.cutoff_for(w,d.loc[v])
    key=d.index[0]
    d.loc[key,"_ready"]=cutoff
    assert key not in h.base.windows(d,cfg,1)[0][1]
    d.loc[key,"_ready"]=cutoff-pd.Timedelta(nanoseconds=1)
    assert key in h.base.windows(d,cfg,1)[0][1]
    with pytest.raises(ValueError,match="int64"):
        h.prepare(raw.assign(match_id=raw.match_id.astype(float)),LANE,cfg,False)
    with pytest.raises(ValueError,match="season"):
        h.prepare(raw.assign(season="2026-27"),LANE,cfg,False)
    floor=raw.assign(label_available_at=raw.kickoff_utc+pd.Timedelta(minutes=150))
    with pytest.raises(ValueError,match="proxy"):
        h.prepare(floor,LANE,cfg,False)
    assert h.prepare(floor,LANE,cfg,True)._ready.notna().all()


def test_actual_fit_resume_and_target_identity(pack,tmp_path,monkeypatch):
    cfg,_=pack
    out=tmp_path/"smoke"
    exps=[h.B2,"H72_GC16_CommonFeat_72M","HALL_GC16_CommonFeat_All"]
    logs=h.run(tmp_path,out,LANE,exps,list(h.TARGET),1,cfg=cfg)
    assert len(logs)==9 and all(r["dedup_reused_from"] for r in logs[-3:])
    assert len({r["dedup_fingerprint"] for r in logs[:3]})==3
    assert (out/"fold_ledger.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    monkeypatch.setattr(h.batch,"fit_fold",lambda *a:pytest.fail("resumed identical fold refitted"))
    h.run(tmp_path,out,LANE,exps,list(h.TARGET),1,resume=True,cfg=cfg)
    rep=evaluation.evaluate(out)
    key=f"{LANE}_{exps[1]}_5STATE"
    row=rep["cells"][key]
    assert row["all_windows"]["native"]["multiclass_log_loss"]>=0
    assert row["comparisons"]["history_length"]["different_training_windows"]["status"]=="OK"
    assert row["gc16_only_old_policy_diagnostic"]["status"]=="BLOCKED"
    evaluation.write(rep,out/"report")
    (out/f"{key}.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError,match="corrupt"):
        h.run(tmp_path,out,LANE,[exps[1]],["5STATE"],1,resume=True,cfg=cfg)


def test_31_and_changed_views(pack):
    cfg,raw=pack
    df=h.prepare(raw,LANE,cfg,False)
    plan=h.base.windows(df,cfg,0)
    logs=[]; frames=[]
    for w,tr,v in plan:
        logs.append(dict(window_id=w,train_row_ids_hash=h.row_hash(tr),valid_row_ids_hash=h.row_hash(v)))
        frame=h.batch.meta_frame(df.loc[v],w,h.batch.cutoff_for(w,df.loc[v]))
        s=np.linspace(.2,.8,len(frame))
        frames.append(frame.assign(raw_score=s,prob_unb=s,raw_score_seed_42=s,raw_score_seed_2024=s,seed_std=0.))
    f=h.ev.normalize(pd.concat(frames),LANE,"UNB")
    assert evaluation.card(f,"UNB")["n_windows"]==31
    new=[dict(x) for x in logs]
    new[0]["train_row_ids_hash"]="changed"
    changed=evaluation.changed_windows(new,logs)
    part=evaluation.contrast(f,f,"UNB",changed)
    assert part["candidate"]["n_windows"]==1 and part["paired_candidate_minus_reference"]["unb_brier"]["difference_mean"]==0
    assert evaluation.changed_windows(logs,logs)==[]
    against_unit=evaluation.contrast(f,f.drop(columns="prob_unb"),"UNB",changed)
    assert "unb_brier" not in against_unit["paired_candidate_minus_reference"]
    assert part["candidate"]["source_fixed_top25"]["observed"]["rows"]==1
    new[0]["valid_row_ids_hash"]="not_common"
    with pytest.raises(ValueError,match="validation"):
        evaluation.changed_windows(new,logs)


def test_b0_validates_signed_keys(pack,tmp_path,monkeypatch):
    cfg,raw=pack
    df=h.prepare(raw,LANE,cfg,False)
    w,_,v=h.base.windows(df,cfg,1)[0]
    exp=h.batch.meta_frame(df.loc[v],w,h.batch.cutoff_for(w,df.loc[v]))
    pred=exp.assign(raw_score=.5,prob_unb=.5,raw_score_seed_42=.5,raw_score_seed_2024=.5,seed_std=0.)
    ident=dict(model="lightgbm",exp_id="C1",history_months=36,target_type="UNB",verify_sha256=True,
               data_sha256=cfg["tracks"][LANE]["data_sha256"],seeds=cfg["seeds"],config_sha256=h.base.semantic(cfg),
               track=LANE,clock=cfg["tracks"][LANE]["historical_proxy_note"],smoke_windows=1,windows=[w],
               feature_order_sha256=h.base.semantic(cfg["tracks"][LANE]["full_features"]),maturity_evidence="explicit_publication")
    file=tmp_path/(LANE+"_C1.parquet")
    def sign(frame):
        frame.to_parquet(file,index=False)
        h.batch.save_json(file.with_suffix(".receipt.json"),dict(status="DONE",identity=ident,target_type="UNB",
                          oof_sha256=h.base.file_sha(file)))
    sign(pred)
    monkeypatch.setattr(h.batch,"fit_fold",lambda *a:pytest.fail("B0 must not refit"))
    logs=h.run(tmp_path,tmp_path/"b0",LANE,[h.B0],["UNB"],1,c1_dir=tmp_path,cfg=cfg)
    assert logs[0]["dedup_reused_from"]=="original_night_C1" and logs[0]["train_rows"] is None
    sign(pred.iloc[1:])
    with pytest.raises(ValueError,match="evaluation keys"):
        h.load_c1(tmp_path,LANE,cfg,exp,False)


def test_parallel_workers_matches_serial(pack,tmp_path):
    cfg,_=pack
    exps=[h.B2,"H72_GC16_CommonFeat_72M","HALL_GC16_CommonFeat_All"]
    out1,out2=tmp_path/"w1",tmp_path/"w2"
    l1=h.run(tmp_path,out1,LANE,exps,["UNB"],1,workers=1,cfg=cfg)
    l2=h.run(tmp_path,out2,LANE,exps,["UNB"],1,workers=2,cfg=cfg)
    assert [r["dedup_reused_from"] for r in l1]==[r["dedup_reused_from"] for r in l2]
    for exp in exps:
        a=pd.read_parquet(out1/f"{LANE}_{exp}_UNB.parquet")
        b=pd.read_parquet(out2/f"{LANE}_{exp}_UNB.parquet")
        pd.testing.assert_frame_equal(a,b,check_exact=True)

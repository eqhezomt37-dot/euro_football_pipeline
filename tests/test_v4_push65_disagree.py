"""受控分歧：身份、算子顺序、数据隔离。"""
import numpy as np
import pandas as pd
import pytest

from scripts import v4_push65_disagree as r


def sample():
    kick = pd.Timestamp("2025-03-01 20:00", tz="UTC")
    f = pd.DataFrame(dict(match_id=np.array([11,11,12,12],dtype=np.int64),
        opportunity_key=["go","gu","co","cu"],market_key=["goals","goals","cards","cards"],
        kickoff_utc=kick,decision_at=kick-pd.Timedelta(minutes=20),label_available_at=kick+pd.Timedelta(minutes=150),
        hk_odds=.8,eligible=True,kind="total",is_star=False,is_half=False,line=2.5,legal_mask=17,
        side_tag=["over","under","over","under"],price_origin="observed"))
    fields=list(f); f["mcat"]=["goal","goal","card","card"]
    b=np.array([.80,.10,.9,.1]); c=np.array([.55,.35,.1,.9]); spec=np.r_[((b+c)*.5)[:2],.8,.3]
    for name,win in (("lgbm",b),("xgb",c),("frozen",spec)):
        pr = np.stack([1-win,np.zeros(4),np.zeros(4),np.zeros(4),win],axis=1)
        for j,key in enumerate(r._FIVE_P):
            f[key+"_"+name if name!="frozen" else name+"_"+key]=pr[:,j]
        f[name if name=="frozen" else "ev_unit_"+name]=pr@r.U
    return f,fields


def test_legal_member_mirror_then_scalar_min_and_fixed_card():
    f,fields=sample()
    out=r.project_scores(f.sample(frac=1,random_state=8),fields,"frozen").set_index("rowid").sort_index()
    assert out[r.BASE].tolist()==pytest.approx([.45,-.45,.5,-.5])
    assert out[r.MIN].tolist()==pytest.approx([.2,-.7,.5,-.5])
    assert not set(r._FIVE_P).intersection(out.columns)
    assert abs(out[r.MIN].iloc[:2].sum())>.1  # no invented antisymmetric probability


def test_bad_member_ev_and_mismatched_baseline_raise():
    f,fields=sample()
    f.loc[0,"ev_unit_lgbm"]+=.01
    with pytest.raises(ValueError,match="成员"):
        r.project_scores(f,fields,"frozen")
    f,fields=sample()
    f.loc[0,"frozen_p_win"]+=.01; f.loc[0,"frozen_p_loss"]-=.01
    with pytest.raises(ValueError,match="均值"):
        r.project_scores(f,fields,"frozen")


def test_quote_source_difference_disables_pairing():
    f,fields=sample(); f.loc[1,"price_origin"]="model_derived"
    out=r.project_scores(f,fields,"frozen").set_index("rowid")
    assert out.loc[0,r.MIN]==pytest.approx(.10)
    assert out.loc[1,r.MIN]==pytest.approx(-.80)


def test_two_ledgers_independently_consume_same_composite(monkeypatch):
    f,fields=sample(); f.loc[1,"price_origin"]="model_derived"
    frame=r.project_scores(f,fields,"frozen"); log=[]
    def replay(g,**kw):
        log.append((g.copy(),kw)); return {r.CELL:(g.drop_duplicates("match_id"),.11)}
    monkeypatch.setattr(r,"_batch_live_replay",replay)
    r.choose(frame,r.MIN,"all"); r.choose(frame,r.MIN,"observed_only")
    assert log[0][0].rowid.tolist()==[0,1,2,3]
    assert log[1][0].rowid.tolist()==[0,2,3]
    for g,kw in log:
        assert not set(r._FIVE_P).intersection(g)
        assert list(g.ev_unit)==list(frame.set_index("rowid").loc[g.rowid,r.MIN])
        assert kw==dict(ev_floor=.06,water_min=.7,cells=[(60,.70,None)],cap_mode="ratio",cap_ratio=.3,mirror_sym=False)


def test_frozen_member_split_captures_real_family_calls(monkeypatch):
    from types import SimpleNamespace
    import lightgbm as lgb
    import xgboost as xgb
    f=np.ones((2,5)); b=f*.12; x=f*.28
    monkeypatch.setattr(lgb.Booster,"predict",lambda self,data:b)
    monkeypatch.setattr(xgb.Booster,"predict",lambda self,data:x)
    h=SimpleNamespace(SLOTS=[42,7],b4=SimpleNamespace(_restrict=lambda z,m:z))
    def authority(frame,cols,st):
        projected=[]
        for _ in h.SLOTS:
            projected.append(h.b4._restrict(lgb.Booster.predict(None,frame),None))
            projected.append(h.b4._restrict(xgb.Booster.predict(None,frame),None))
        return np.mean(projected,axis=0)
    h.predict_dual=authority
    both,members=r.pressure_members(h,f,[],{})
    assert np.allclose(both,.2)
    assert np.allclose(members["lgbm"],b) and np.allclose(members["xgb"],x)
    h.predict_dual=lambda *args: np.ones((2,5))*.2
    with pytest.raises(ValueError,match="数量"):
        r.pressure_members(h,f,[],{})

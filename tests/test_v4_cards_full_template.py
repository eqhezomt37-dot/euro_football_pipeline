import numpy as np
import pandas as pd
import pytest
from scripts import v4_cards_full_template as r
from scripts import v4_cards_stress_head as h

def test_topk_equal_per_fixture_no_threshold_mix():
    f=pd.DataFrame(dict(match_id=np.array([3000000000,3000000000,3000000001,3000000001],np.int64),
        market_key=["card_line"]*4,side_tag=["over","under"]*2,line=[4.5]*4,is_star=[0]*4,
        price_origin=["observed"]*4,mcat=["card"]*4,season=["2023-24"]*4,
        hk_odds=[.8]*4,pure_unit=[1.,-1.,-1.,1.],pnl_w=[.8,-1.,-1.,.8],
        legacy_raw=[4.,-4.,2.,-2.],**{r.a.D:[-.9,.9,.8,-.8]}))
    rows=r.topk(f,["legacy_raw",r.a.D],"observed_only","fixture")
    assert len(rows)==4 and {d["K"] for d in rows}=={1}
    assert [d["U"] for d in rows[:2]]==[1.,-1.]
    with pytest.raises(ValueError):r.topk(f.assign(legacy_raw=np.nan),["legacy_raw"],"all","fixture")

def test_input_guard_disallows_exposure_labels(monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError("must reject before accessing target data")
    monkeypatch.setattr(r.pd,"read_parquet",forbidden)
    # 暴露结果只经 attach_target_labels 读取。训练/预测入口不能接受该组合。
    with pytest.raises(ValueError):r.input_frame("stress",[],labels=True)

def test_card_diagnostic_keeps_losing_direction():
    f=pd.DataFrame(dict(mcat=["card","card","goal"],side_tag=["over","under","away"],
         pure_unit=[1.,-1.,1.],pnl_w=[.8,-1.,.8]))
    got=r.card_diag(f,"old","2026-27")
    assert got["大牌单数"]==got["小牌单数"]==1 and got["牌单数"]==2
    assert got["牌纯U"]==0 and got["牌W"]==pytest.approx(-.2)

def test_authorized_frame_cannot_fit_target_labels(tmp_path):
    f=pd.DataFrame({"season":["2026-27"],"match_id":np.array([3000000000],dtype=np.int64)})
    with pytest.raises(ValueError,match="开发季"):h.freeze_card(tmp_path/"x",authorized_frame=f,source_sha="0"*64)

def test_native_reuses_authoritative_policy_once(monkeypatch):
    f=pd.DataFrame(dict(team_played_min=[8],market=["全场大小牌"],pure_unit=[.5],score_policy=[2.2]))
    def selector(x,*,score_col,config):
        assert score_col=="score_policy" and config.zpen_gamma==.15 and config.min_hk==.76
        return {"official":x.copy()}
    monkeypatch.setattr(r,"run_big5_live_policy",selector)
    z=r.native(f)
    assert z.hit.tolist()==z.unbeaten.tolist()==[True] and z.round_no.tolist()==[9]

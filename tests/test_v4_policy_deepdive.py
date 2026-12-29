"""三项离线数学合同的反例；不读取数据底表。"""
import numpy as np
import pandas as pd
import pytest
from products.policy import mirror_five_state,select_v4_online,_batch_live_replay,_FIVE_P
from products.settlement import five_state_geometry


def frame(rows):
    """(id, decision time, EV, ready time)；刻意使用大ID。"""
    f=pd.DataFrame(rows,columns=["match_id","decision_at","ev_unit","label_available_at"])
    f["match_id"]=f.match_id.astype(np.int64)+np.int64(2**32)
    for c in ("decision_at","label_available_at"):
        f[c]=pd.to_datetime(f[c],utc=True,format="mixed").astype("datetime64[ns, UTC]")
    f["kickoff_utc"]=f.decision_at+pd.Timedelta(minutes=20)
    f["eligible"]=True;f["hk_odds"]=.8;f["legal_mask"]=31
    f["opportunity_key"]="a";f["rowid"]=np.arange(len(f),dtype=np.int64)
    f["pure_unit"]=np.where(f.rowid%3,1.,-1.)
    f["pnl_w"]=np.where(f.pure_unit.eq(1),.8,-1.)
    return f


def go(g,fast,**kw):
    return select_v4_online(g,mode="live_wave",ev_min=.02,history_ev_floor=.02,
        history_water_min=.60,exec_water_min=.60,include_wave_receipts=not fast,**kw)


def paired():
    f=frame([
        (1,"2025-01-01 10:00",.99,"2025-01-01 13:00"),(1,"2025-01-01 10:00",.9,"2025-01-01 13:00"),
        (2,"2025-01-01 10:00",.8,"2025-01-01 13:00"),
        (3,"2025-01-02 10:00",.7,"2025-01-02 13:00"),(3,"2025-01-02 10:00",.5,"2025-01-02 13:00"),
        (4,"2025-01-03 10:00",.4,"2025-01-03 13:00"),(4,"2025-01-03 10:00",.3,"2025-01-03 13:00"),
    ])
    f["market_key"]=["card_asian","card_asian","goal_line","home_card_ft","home_card_ft","corner_line","corner_line"]
    f["kind"]=["hcap","hcap","total","team_total","team_total","total","total"]
    f["side_tag"]=["home","away","over","over","under","over","under"]
    f["line"]=[-.25,.25,2.5,2.125,2.125,9.0,9.0]
    f["is_star"]=[0,0,0,1,1,0,0]
    f["price_origin"]=np.where(f.is_star.eq(1),"model_derived","observed")
    f["is_half"]=0;f["pair_id"]=["p1","p1","p2","p3","p3","p4","p4"]
    f["snapshot_id"]="same"
    f["opportunity_key"]=f.market_key+"|"+f.side_tag
    f["legal_mask"]=five_state_geometry(f.assign(side=f.side_tag))[2]
    legal=(f.legal_mask.to_numpy(np.int64)[:,None]&(1<<np.arange(5)))!=0
    p=(np.arange(1,36,dtype=np.float64).reshape(7,5)%7+1)*legal
    p/=p.sum(1,keepdims=True)
    f[list(_FIVE_P)]=p;f["ev_unit"]=p@np.array([-1.,-.5,0.,.5,1.])
    return f


def test_mirror_masks_exact_complement_and_missing_fallback():
    g=paired();x=mirror_five_state(g)
    pd.testing.assert_frame_equal(g,paired())
    prob=x[list(_FIVE_P)].to_numpy()
    for i,j in [(0,1),(3,4),(5,6)]:
        assert np.array_equal(prob[i],prob[j,::-1])
        assert x.iloc[i].ev_unit==pytest.approx(-x.iloc[j].ev_unit,abs=1e-15)
    assert np.allclose(prob.sum(1),1,atol=1e-15,rtol=0)
    assert not prob[(g.legal_mask.to_numpy(np.int64)[:,None]&(1<<np.arange(5)))==0].any()
    pd.testing.assert_series_equal(x.iloc[2],g.iloc[2])
    assert x.match_id.dtype==np.int64
    # 重复投影不改变概率，也不把不同快照的同名盘口当成对偶。
    np.testing.assert_array_equal(mirror_five_state(x)[list(_FIVE_P)],x[list(_FIVE_P)])
    g.loc[1,"snapshot_id"]="later"
    pd.testing.assert_frame_equal(mirror_five_state(g).iloc[:2],g.iloc[:2])


def test_mirror_rejects_wrong_pair_and_illegal_mass():
    g=paired()
    duplicate=pd.concat([g,g.iloc[[0]]],ignore_index=True)
    with pytest.raises(ValueError,match="ambiguous"):mirror_five_state(duplicate)
    wrong=g.copy();wrong.loc[1,"line"]=-.25
    mask=five_state_geometry(wrong.assign(side=wrong.side_tag))[2]
    wrong["legal_mask"]=mask
    legal=(mask[:,None]&(1<<np.arange(5)))!=0
    wrong[list(_FIVE_P)]=legal/legal.sum(1,keepdims=True)
    with pytest.raises(ValueError,match="conflicting lines"):mirror_five_state(wrong)
    wrong=g.copy();col=next(n for i,n in enumerate(_FIVE_P) if not (int(wrong.legal_mask.iloc[0])&(1<<i)))
    wrong.loc[0,col]=.01
    with pytest.raises(ValueError,match="invalid mirror"):mirror_five_state(wrong)


def test_future_mirror_side_does_not_change_already_visible_row():
    g=paired().iloc[:2].copy()
    g["available_at"]=g.decision_at
    g.loc[1,"available_at"]+=pd.Timedelta(minutes=1)
    # 保留第一行原始五态；晚到反侧不能参与这次投影。
    from products.policy import _prepare_online
    _,_,pool,_,_,_=_prepare_online(g,None,"live_wave","mature_only","wave_fixture_best",.02,.6,.6,True)
    assert len(pool)==1 and np.array_equal(pool[list(_FIVE_P)].to_numpy(),g.iloc[[0]][list(_FIVE_P)].to_numpy())


def test_recent_n_counts_mature_nonpositive_and_strict_label_clock():
    g=frame([
        (1,"2025-01-01 10:00",.90,"2025-01-01 13:00"),
        (2,"2025-01-02 10:00",.20,"2025-01-02 13:00"),
        (3,"2025-01-03 10:00",-.25,"2025-01-03 13:00"),
        (4,"2025-01-04 10:00",.95,"2025-01-05 10:00"), # 恰好当波成熟，不准进入
        (5,"2025-01-05 10:00",.40,"2025-01-05 13:00"),
    ])
    # 最近两个成熟比赛是2和3。3无正分，仍占N场，故分位只能来自2。
    for fast in (False,True):
        z,m=go(g,fast,history_fixtures=2,q_quantile=.7)
        assert m["q_threshold"]==.20
        assert g.match_id.iloc[-1] in z.match_id.values
    ref,rm=go(g,False,history_fixtures=2,q_quantile=.7)
    assert rm["waves"][-1]["history_unique_matches"]==1
    fast,fm=go(g,True,history_fixtures=2,q_quantile=.7)
    assert fast.rowid.tolist()==ref.rowid.tolist() and fm["q_threshold"]==rm["q_threshold"]
    # N=1只剩负分比赛，无分位；不是向过去偷取一场正样本。
    assert go(g,True,history_fixtures=1)[1]["q_threshold"] is None


def test_recent_n_tie_and_multiple_rows_do_not_count_twice():
    g=frame([
        (1,"2025-01-01 10:00",.90,"2025-01-01 13:00"),
        (2,"2025-01-02 08:00",.10,"2025-01-02 13:00"),
        (2,"2025-01-02 10:00",.20,"2025-01-02 13:00"),
        (3,"2025-01-02 10:00",.40,"2025-01-02 13:00"),
        (4,"2025-01-03 10:00",.80,"2025-01-03 13:00"),
    ])
    g.loc[1,"kickoff_utc"]=g.loc[2,"kickoff_utc"]
    for fast in (True,False):
        _,m=go(g,fast,history_fixtures=2,history_unit="opportunity_row",q_quantile=.5)
        assert m["q_threshold"]==.2
        _,m=go(g.iloc[::-1],fast,history_fixtures=1,q_quantile=.5)
        assert m["q_threshold"]==.4  # 同成熟时刻取较大ID


def waves():
    rows=[]
    for i in range(3):
        rows.append((i+1,"2025-01-01 10:00",.2+i*.01,"2025-01-01 13:00"))
    for i in range(9):
        rows.append((i+4,"2025-01-01 14:00",.3+i*.01,"2025-01-01 17:00"))
    for i in range(3):
        rows.append((i+13,"2025-01-02 10:00",.6+i*.01,"2025-01-02 13:00"))
    return frame(rows)


def test_ratio_only_visible_fixture_counts_and_new_day_reset():
    g=waves();kw=dict(cap_mode="ratio",cap_ratio=.20,cap=None,hard_cap=None,q25_mode="disabled")
    x,m=go(g,False,**kw);y,n=go(g,True,**kw)
    assert x.rowid.tolist()==y.rowid.tolist()
    assert [w["visible_fixtures"] for w in m["waves"]]==[3,12,3]
    assert [w["cap"] for w in m["waves"]]==[2,3,2]
    assert [w["cap"] for w in n["waves"]]==[2,3,2]
    assert x.groupby("sales_day").size().tolist()==[3,2]
    earlier,_=go(g.iloc[:3],True,**kw)
    assert x.loc[x.decision_at.eq(g.decision_at.iloc[0]),"rowid"].tolist()==earlier.rowid.tolist()
    # 低水候选仍证明该比赛在此波可见；同场两行不翻倍。
    duplicate=g.iloc[[0]].assign(opportunity_key="b",hk_odds=.05)
    added=pd.concat([g,duplicate],ignore_index=True)
    _,meta=go(added,False,**kw)
    assert meta["waves"][0]["visible_fixtures"]==3
    assert len(go(g,False,cap=None,hard_cap=None,q25_mode="disabled")[0])==len(g)


def test_batch_combinations_e0_with_mirror_n_ratio_and_no_cap():
    g=paired();kw=dict(ev_floor=.0,water_min=.6)
    cells=[(None,q,cap) for q in (.25,.7,.9) for cap in (3,5,None)]
    for mirror in (False,True):
        for mode,ratio in (("fixed",None),("ratio",.3)):
            out=_batch_live_replay(g,**kw,cells=cells,mirror_sym=mirror,history_fixtures=2,cap_mode=mode,cap_ratio=ratio)
            for (d,q,cap),(z,th) in out.items():
                for fast in (True,False):
                    expected,m=select_v4_online(g,mode="live_wave",history_days=d,history_fixtures=2,q_quantile=q,
                        cap=cap,hard_cap=cap,cap_mode=mode,cap_ratio=ratio,mirror_sym=mirror,
                        ev_min=0.,history_ev_floor=0.,history_water_min=.6,exec_water_min=.6,
                        include_wave_receipts=not fast)
                    assert z.rowid.tolist()==expected.rowid.tolist()
                    assert th==m["q_threshold"]
                    assert z.pure_unit.sum()==expected.pure_unit.sum()
                    assert z.pnl_w.sum()==expected.pnl_w.sum()


@pytest.mark.parametrize("kw",[{"history_fixtures":True},{"history_fixtures":0},{"history_fixtures":2,"history_days":30},
    {"history_fixtures":2,"history_maturity":"prior_waves"},{"cap_mode":"ratio","cap_ratio":0.0},
    {"cap_mode":"ratio","cap_ratio":.2,"oracle_hindsight":True},{"cap_ratio":.2},{"mirror_sym":"false"}])
def test_new_invalid_contracts_fail_closed(kw):
    with pytest.raises(ValueError):go(waves(),True,**kw)


def test_mirror_dedup_must_not_hide_conflicting_probability():
    g=paired()
    # 整数大小盘有三个合法格点。保持期望分数相同但把尾部概率移到走水。
    dup=g.iloc[[5]].copy()
    delta=min(float(dup.p_loss.iloc[0]),float(dup.p_win.iloc[0]))/2
    assert delta>0
    dup["p_loss"]-=delta;dup["p_win"]-=delta;dup["p_push"]+=2*delta
    mixed=pd.concat([g,dup],ignore_index=True)
    with pytest.raises(ValueError,match="conflicting duplicate opportunity"):go(mixed,True,mirror_sym=True)


def _bits(values):
    # None 与浮点分开编码；不可用 approx 掩盖末位或正负零漂移。
    return [None if x is None else np.float64(x).tobytes() for x in values]


@pytest.mark.parametrize("scope", ["all","observed_only"])
@pytest.mark.parametrize("mirror", [False,True])
def test_cached_replay_matches_every_slow_wave(scope, mirror):
    from products.policy import _LiveReplay
    g = paired()
    g = g if scope=="all" else g.loc[g.price_origin.eq("observed")]
    ctx = _LiveReplay(g, ev_floor=.0, water_min=.60, mirror_sym=mirror)
    for days,n in ((None,None),(1,None),(None,1),(None,2)):
        for mode,ratio in (("fixed",None),("ratio",.2)):
            for cap in (2,None):
                cells = [(days,.25,cap),(days,.7,cap)]
                results = ctx.run(cells, history_fixtures=n,cap_mode=mode,cap_ratio=ratio)
                for (k,q,_),(z,th) in results.items():
                    ref,m = select_v4_online(g, mode="live_wave", ev_min=0.,history_ev_floor=0.,
                        history_water_min=.6,exec_water_min=.6, q_quantile=q, history_days=k,
                        history_fixtures=n,cap=cap,hard_cap=cap,cap_mode=mode,cap_ratio=ratio,
                        mirror_sym=mirror,include_wave_receipts=True)
                    assert _bits(ctx.thresholds(k,n,(q,))[q]) == _bits(w["q_threshold"] for w in m["waves"])
                    assert _bits([th]) == _bits([m["q_threshold"]])
                    pd.testing.assert_frame_equal(z,ref,check_exact=True)


def test_repeated_fixture_with_new_maturity_retains_older_positive_rows():
    from products.policy import _LiveReplay
    g=frame([(1,"2025-01-01 10:00",.2,"2025-01-01 13:00"),
             (2,"2025-01-02 10:00",.6,"2025-01-02 13:00"),
             (1,"2025-01-03 10:00",.8,"2025-01-03 13:00"),
             (3,"2025-01-04 10:00",.4,"2025-01-04 13:00")])
    ctx=_LiveReplay(g,ev_floor=.02,water_min=.6)
    ref,m=go(g,False,history_fixtures=1,q_quantile=.5)
    z,t=ctx.run([(None,.5,5)],history_fixtures=1)[None,.5,5]
    assert _bits(ctx.thresholds(None,1,(.5,))[.5]) == _bits(w["q_threshold"] for w in m["waves"])
    assert t == m["q_threshold"] == .5
    pd.testing.assert_frame_equal(z,ref,check_exact=True)


def test_spawn_workers_match_serial_and_output_bytes(tmp_path):
    from scripts import v4_live_policy_deepdive as v
    g=paired().assign(season="2024-25",sales_day=lambda x:(x.decision_at-pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d"),
                      mcat="card",hit=lambda x:x.pure_unit.gt(0),unbeaten=lambda x:x.pure_unit.ge(0))
    g[v.a.D]=g.ev_unit
    g.index=np.arange(20,20+len(g),dtype=np.int64)
    args=([v.a.D],True,.02,.25,.6)
    serial=v.scan(g,*args,workers=1)
    parallel=v.scan(g,*args,workers=2)
    assert serial==parallel
    for name,rec in (("serial",serial),("parallel",parallel)):
        v.save(tmp_path/name,g,rec,{"source":"test"})
    for output in (tmp_path/"serial").iterdir():
        assert output.read_bytes()==(tmp_path/"parallel"/output.name).read_bytes()
    with pytest.raises(ValueError,match="workers"):
        v.scan(g,*args,workers=0)

"""冻结两套 OOF 的因果融合、主键对账和中性选单不变量。"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import v34_phase1b_fusion_0fit as f


def book():
    out=[]
    for i,month in enumerate(("2023-08","2023-09","2023-11")):
        for j in range(4):
            for k in range(4):
                dt=pd.Timestamp(month+"-05",tz="UTC")+pd.Timedelta(days=j)
                out.append(dict(window_id="2023-24_"+month,season="2023-24",match_id=np.int64(i*4+j+1),market_key=str(k//2),
                    side_tag=("over" if k%2 else "under"),is_half=0,is_star=0,price_origin=("observed" if k<2 else "model_derived"),
                    decision_at=dt,kickoff_utc=dt+pd.Timedelta(minutes=20),clock=f.t.T20,hk_odds=.9,line=2.5,
                    sales_day=dt.strftime("%Y-%m-%d"),pure_unit=1. if k%2 else -1.,pnl_w=.9 if k%2 else -1.,
                    market="total",mcat="goal",league="league",kind="total",y_win=k%2,y_unb=k%2,hit=k%2,unbeaten=k%2,
                    score_raw=2*k+i,score=2*k+i,**{f.L:2.*k+i,f.D:3.*((k+j)%3)+i,"legacy_policy_score":2.*k+i}))
    return pd.DataFrame(out)


def test_future_and_same_window_other_fixture_do_not_change_scores():
    x=book()
    p,trace=f.transforms(x)
    past=x.window_id.lt(x.window_id.max())
    y=x.copy()
    y.loc[~past,[f.L,f.D]]+=1000
    q,_=f.transforms(y)
    pd.testing.assert_frame_equal(p.loc[past,list(f.ARMS[2:])],q.loc[past,list(f.ARMS[2:])])
    y=x.copy();y.loc[y.match_id.eq(8),f.L]+=1e5
    q,_=f.transforms(y)
    np.testing.assert_array_equal(p.loc[x.match_id.eq(5),f.Z],q.loc[x.match_id.eq(5),f.Z])
    assert [row["prior_rows"] for row in trace]==[0,16,32]
    first=x.loc[x.window_id.eq(x.window_id.min()),[f.L,f.D]]
    row=x.loc[x.match_id.eq(5),[f.L,f.D]].iloc[0]
    assert p.loc[x.match_id.eq(5),f.Z].iloc[0]==pytest.approx(((row-first.mean())/first.std(ddof=0)).mean())


def test_blends_symmetric_static_and_label_free():
    x=book()
    p,_=f.transforms(x)
    y=x.rename(columns={f.L:f.D,f.D:f.L})
    y["pure_unit"]=-y.pure_unit
    q,_=f.transforms(y)
    for a,b in [(f.R,f.R),(f.Z,f.Z),(f.ARMS[4],f.ARMS[5])]:
        np.testing.assert_allclose(p[a],q[b],rtol=0,atol=1e-14)
    assert np.isfinite(f.transforms(x.assign(**{f.L:np.where(x.window_id.eq(x.window_id.min()),0,x[f.L])}).iloc[:16])[0][f.Z]).all()
    tree=ast.parse(Path(f.__file__).read_text(encoding="utf-8-sig"))
    assert f.FIT_COUNT==0
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                   and n.func.attr in {"fit","fit_transform","train","strict_worker","preflight","supervise"} for n in ast.walk(tree))


@pytest.mark.parametrize("bad",["duplicate","omitted","line","price","late","exposure","nonint"])
def test_fail_closed_input_identity(bad):
    x=book(); d=x.copy()
    if bad=="duplicate": d=pd.concat([d,d.iloc[:1]])
    elif bad=="omitted": d=d.iloc[1:]
    elif bad=="line": d.loc[0,"line"]+=.25
    elif bad=="price": d.loc[0,"hk_odds"]+=.000001
    elif bad=="late": d.loc[0,"decision_at"]+=pd.Timedelta(seconds=1)
    elif bad=="exposure": d.loc[0,"season"]="2026-27"
    else: d["match_id"]=d.match_id.astype("float64")
    with pytest.raises((ValueError,AssertionError)):
        f.align(x,d)


def test_shuffle_ties_and_frozen_neutral_order():
    x=book()
    a=f.align(x,x.sample(frac=1,random_state=42))
    assert len(a)==len(x) and a.match_id.dtype==np.dtype("int64")
    h,_=f.transforms(x)
    h[f.R]=1.
    m,p,pooled=f.evaluate(h)
    entry=m[(m.scope=="all")&(m.arm==f.R)].iloc[0]
    assert entry.rows==1 and entry.at_cutoff==4 and entry.selected_at_cutoff==1
    assert len(p[p.scope.eq("observed")&p.arm.eq(f.R)])==3
    assert f.ev.sorted_best(h[h.window_id.eq(h.window_id.min())],f.R).iloc[0].match_id==1


def test_overlap_contracts_not_just_fixture_and_ci_direction():
    x=book(); h,_=f.transforms(x)
    m,p,_=f.evaluate(h)
    ov,groups,_=f.overlaps(p)
    assert (ov.shared_fixtures>=ov.common_contracts).all()
    for _,v in ov.iterrows():
        a=groups[groups.scope.eq(v.scope)].set_index("partition")
        assert a.at["both","rows"]+a.at["only_L","rows"]==v.L_n
    z=f.paired(p)
    q=z[(z.scope=="observed")&(z.reference==f.L)&(z.candidate==f.R)&(z.metric=="pure_unit")].iloc[0]
    b=m[m.scope.eq("observed")].groupby("arm").pure_unit.sum()
    assert q.point_estimate==pytest.approx(b[f.R]-b[f.L])

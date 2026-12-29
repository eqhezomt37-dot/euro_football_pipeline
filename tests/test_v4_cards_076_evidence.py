import copy
import json

import pandas as pd
import pytest

from scripts import v4_cards_076_evidence as d


def fake_rows():
    rows=[]
    for scope in d.SCOPES:
        for cap in (5,3):
            for g in d.GATES:
                for a in (d.D,d.X):
                    r=dict(zip(["方案",d.N,"周均","季","市场",d.NONLOSS,"去走",d.U,d.UDD,d.W,
                                d.WDD,"ROI","连黑","亏日","压力季"],["mock",1,.1,"","","",0,1.,0,0.,0,0,1,1,None]))
                    r[d.NONLOSS]=50.
                    if a==d.X:
                        r[d.W]=2. if g==.7 else -1.
                    rows.append(dict(scope=scope,cap=cap,gate=g,arm=a,main=r,
                                source={"observed":r},market={"card":r},season={"old":r}))
    return {"comparisons":rows}


def test_legacy_not_zero_and_archived_rows_not_mutated():
    archive=fake_rows()
    original=copy.deepcopy(archive)
    _,frame=d.matrix(archive)
    assert frame.shape==(36,15) and archive==original
    legacy=frame["方案"].str.contains(d.LEG)
    assert sum(legacy)==12 and frame.loc[legacy,d.N].isna().all() and frame.loc[~legacy,d.N].eq(1).all()
    archive["comparisons"].append(archive["comparisons"][0])
    with pytest.raises(ValueError,match="重复"):
        d.matrix(archive)


def test_delta_of_deltas_and_additive_denominators():
    archive=fake_rows()
    cells,_=d.matrix(archive)
    frame=d.signed_bridges(cells)
    assert frame[f"{d.W}_差的变化"].eq(-3.).all()
    r=archive["comparisons"][2]
    r["source"]={"observed":dict(r["main"], **{d.N:0})}
    with pytest.raises(ValueError,match="数量"):
        d.signed_bridges(cells)


def test_price_band_includes_exact_boundary_and_geometry():
    z=pd.DataFrame(dict(hk_odds=[.7,.76],line=[-1.,.75],mcat="card",price_origin="observed",
        side_tag="over",kind="total",is_half=0,match_id=pd.Series([14,17],dtype="int64"),
        pure_unit=[1.,0.],pnl_w=[.7,0.],test=[.12,.01]))
    x=d.paired_slice(z,"test")
    assert set(x.price_band)=={"[0.7, 0.76)","[0.76, 0.85)"} and set(x.geometry)=={"整","四分之一"}
    with pytest.raises(ValueError,match="四分之一线"):
        d.paired_slice(z.assign(line=.33),"test")


def test_bad_source_digest_is_not_accepted(tmp_path):
    p=tmp_path/"mock.json"
    p.write_text(json.dumps({"status":"PASS"}),encoding="utf-8")
    with pytest.raises(ValueError,match="签名"):
        d.signed(p,"0"*64)

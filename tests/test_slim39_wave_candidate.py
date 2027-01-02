from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from prediction.frozen_live_heads import PRIOR
from products.policy import _FIVE_P
from verification.slim39_wave_candidate import code_pin, run_wave


AT="2026-09-01T11:40:00+00:00"
KO="2026-09-01T12:00:00+00:00"
PIN="a"*64


def example():
    f=pd.DataFrame([dict(match_id=np.int64(4_100_000_000+i),fixture_id=np.int64(4_100_000_000+i),
        opportunity_key=m+"/"+s,decision_at=AT,kickoff_utc=KO,market_key=m+"_line",mcat=m,
        line=2.5,hk_odds=.9,kind="total",side_tag=s,is_star=0,price_origin="observed",referee_valid="1",
        team_played_min=4,eligible=True,fixture_uses_close_proxy=False,quote_price_kind="observed_tick",
        toy=np.nan,**dict(zip(PRIOR,[.5,0,0,0,.5]))) for i,m in enumerate(("goal","card"))
        for s in ("over","under")])
    proof={f"{r['match_id']}/{r['opportunity_key']}":{
        c:dict(value=None if pd.isna(value) else value,source_id="fixture/"+c,available_at=AT)
        for c,value in r.items()} for r in f.to_dict("records")}
    items={"rows.parquet":f,"proof.json":proof,"fixtures.json":{str(i):{} for i in f.match_id.unique()},
           "earlier_today.parquet":pd.DataFrame(),"history.parquet":pd.DataFrame(),"issued.json":[]}
    meta=dict(release_sha256=PIN,code_sha256=code_pin(),decision_at=AT,started_at=AT)
    model=SimpleNamespace(manifest_sha256=PIN,features=("toy",))
    def score(rows,bundle):
        return np.array([[.2,0,0,0,.8] if s=="over" else [.8,0,0,0,.2] for s in rows.side_tag])
    def fifa(rows,fixtures):
        assert rows.toy.isna().all() and set(fixtures)==set(rows.match_id.astype(str))
    args=(meta,items,model,PIN,"b"*64,score,SimpleNamespace(check_rows=fifa))
    return args


def test_dual_head_waves_share_mirror_before_select():
    args=example()
    got=run_wave(*args)
    assert got.loc[got.selected,"opportunity_key"].tolist()==["goal/over","card/over"]
    assert np.allclose(got.loc[got.selected,"ev_unit"],.6)
    assert got.match_id.dtype==np.int64
    assert got[list(_FIVE_P)].sum(axis=1).eq(1).all()


@pytest.mark.parametrize("failure", ["late","proxy","receipt","future","outcome","published","identity"])
def test_stop_before_offline_output(failure):
    args=example(); meta,items=args[:2]
    if failure=="late":meta["started_at"]="2026-09-01T11:45:01Z"
    if failure=="proxy":items["rows.parquet"]["fixture_uses_close_proxy"]=True
    if failure=="receipt":meta["code_sha256"]="c"*64
    if failure=="future":next(iter(items["proof.json"].values()))["toy"]["available_at"]=KO
    if failure=="outcome":items["rows.parquet"]["unit"]=1.
    if failure=="published":items["issued.json"]=[[1,"stale"]]
    if failure=="identity":items["fixtures.json"].clear()
    with pytest.raises(ValueError):
        run_wave(*args)

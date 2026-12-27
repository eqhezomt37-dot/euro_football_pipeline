"""Stage-4 synthetic-only acceptance: no large fixtures, model fitting, or external credentials."""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"

import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("s4_analysis",HERE/"s4_champion_attribution.py")
s4=importlib.util.module_from_spec(spec);spec.loader.exec_module(s4)


def sample(clock,n=16):
    rows=[]
    for i in range(n):
        at=pd.Timestamp("2023-09-01T18:00:00Z")+pd.Timedelta(days=i)
        for j,(mk,market,kind,cat,star,side1,side2) in enumerate([
                ("asian","全场让球","hcap","goal",0,"home","away"),
                ("corner_line","全场大小角","total","corner",0,"over","under"),
                ("home_card_ft","全场主队牌数*","team_total","card",1,"over","under")]):
            for reverse,side in enumerate((side1,side2)):
                # Handicaps use opposite signed side-relative lines, not two equal signs.
                line=((-.5,.5)[reverse] if kind=="hcap" else 1.5)
                win=bool((i+j+reverse)%2)
                row=dict(match_id=np.int64(2**40+i),market_key=mk,market=market,side_tag=side,
                    side=side,line=line,is_half=0,is_star=star,kind=kind,mcat=cat,season="2023-24",league="L",
                    kickoff_utc=at,decision_at=(at.normalize()+pd.Timedelta(hours=11) if clock=="Early" else
                    at-pd.Timedelta(minutes=20)),label_available_at=at+pd.Timedelta(minutes=150),
                    hk_odds=.82+.01*j,unit=1. if win else -1.,y_unb=float(win),
                    sales_day=at.strftime("%Y-%m-%d"),window_id="2023-24_2023-09",round_no=8,
                    season_round=8,legal_mask=17,price_origin="model_derived" if star else "observed")
                row["water"]=row["hk_odds"] if win else -1.
                for suf,offset in (("_lgbm",-.02),("_xgb",.02),("",0)):
                    pw=.48+.03*((i+2*j+reverse)%6)+offset
                    row.update({k+suf:v for k,v in zip(s4.P5,(1-pw,0.,0.,0.,pw))})
                    row["ev_unit"+suf]=2*pw-1
                    row["legal_mask"+suf]=17
                row["v34_score_zpen"]=1.71+.11*((2*i+j+reverse)%7)
                for k,vw in enumerate(s4.VIEWS):
                    row[f"view_{vw}_zpen"]=row["v34_score_zpen"]+(i%3-1)*.03*k
                    row[f"loo_no_{vw}_zpen"]=row["v34_score_zpen"]+(i%3-1)*.01*k
                for col in ("fam_tree_zpen","fam_linkern_zpen","views_4ortho_zpen"):
                    row[col]=row["v34_score_zpen"]
                rows.append(row)
    return pd.DataFrame(rows)


def test_physical_signed_id_and_season(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    f=sample("T20",2); path=tmp_path/"input.parquet"
    f.to_parquet(path,index=False); a=s4.read_one(path)
    assert a.match_id.dtype==np.int64 and a.match_id.min()==2**40
    f.assign(season="2026-27").to_parquet(path,index=False)
    with pytest.raises(ValueError,match="2026-27"):
        s4.read_one(path)
    for training in (False,True):
        f.assign(kickoff_utc=pd.Timestamp("2026-07-01",tz="UTC")).to_parquet(path,index=False)
        with pytest.raises(ValueError,match="physical 2026-27"):
            s4.read_one(path,training=training)
        f.assign(season="2024-25").to_parquet(path,index=False)
        with pytest.raises(ValueError,match="disagree"):
            s4.read_one(path,training=training)
    pq.write_table(pa.Table.from_pandas(f.assign(match_id=f.match_id.astype("uint64")),preserve_index=False),path)
    with pytest.raises(ValueError,match="physical signed int64"):
        s4.read_one(path)
    f.assign(legal_mask=pd.array([17,None]*6,dtype="Int64")).to_parquet(path,index=False)
    with pytest.raises(ValueError,match="bitmask"):
        s4.prob(s4.read_one(path),"")


def test_mirror_signed_handicap_unpaired_and_support():
    f=sample("T20",2).iloc[[7,1,6,0,2,3,4]].reset_index(drop=True)
    a,b,diag=s4.mirror_pairs(f)
    assert len(a)==3 and diag["unpaired_rows"]==1
    p=s4.prob(f,""); q=s4.mirror(p,a,b,s4.valid_mask(f.legal_mask))
    assert np.array_equal(q[a],q[b,::-1])
    assert np.all(s4.symmetric_ev(q)[a]+s4.symmetric_ev(q)[b]==0)
    assert not q[~s4.valid_mask(f.legal_mask)].any()
    assert np.array_equal(q[~np.isin(np.arange(len(q)),np.r_[a,b])],p[~np.isin(np.arange(len(q)),np.r_[a,b])])
    f.loc[b[0],"legal_mask"]=21
    assert s4.mirror_pairs(f)[2]["support_mismatch"]==1
    f.loc[a[0],"p_push"]=1e-12
    with pytest.raises(ValueError):
        s4.prob(f,"")


def test_exact_denom_price_and_settlement():
    a=sample("Early",3); b=a.copy()
    b.loc[0,"hk_odds"]+=.001;b.loc[1,"unit"]*=-1
    z,d=s4.common_pool(a,b.sample(frac=1,random_state=41))
    assert len(z)==len(a)-2 and d["quote_truth_metadata_excluded"]==2
    with pytest.raises((ValueError,pd.errors.MergeError)):
        s4.common_pool(pd.concat([a,a]),b)


def test_corr_coverage_and_lovo_are_numeric_oracles():
    f=sample("Early",4); f.loc[:,"v34_score_zpen"]=np.arange(len(f),dtype=float)
    f["view_L6d_zpen"]=f.v34_score_zpen
    f["view_L6c_zpen"]=-f.v34_score_zpen
    f["loo_no_L6d_zpen"]=-f.v34_score_zpen
    out=defaultdict(list)
    s4.r1(f,"Early",{"V34_FULL":"v34_score_zpen"},out)
    c=pd.DataFrame(out["r1_coverage"])
    assert c.loc[(c.coverage_pct==100)&(c.dedup=="before"),"n"].item()==24
    assert c.loc[(c.coverage_pct==100)&(c.dedup=="after"),"n"].item()==4
    assert c.loc[(c.coverage_pct==2)&(c.dedup=="before"),"unit"].item()==f.iloc[-1].unit
    s4.r2(f,"Early",f.index[:3],out)
    corr=pd.DataFrame(out["r2_corr"])
    assert corr.query("metric=='spearman' and view_a=='L6d' and view_b=='L6c'").value.item()==pytest.approx(-1.)
    # Global K > 4, exactly one per fixture. Reverse ranking switches each fixture's contract.
    loo=pd.DataFrame(out["r2_lovo"]).set_index("model")
    first=f.groupby("match_id",sort=False).head(1);last=f.groupby("match_id",sort=False).tail(1)
    assert loo.loc["without_L6d","delta_water"]==pytest.approx(first.water.sum()-last.water.sum())
    assert s4.metrics(f.iloc[[0]])["maxdd_w"]==1


class PolicySpy:
    """Test double captures selector inputs/kwargs, never used by the CLI.
    Real selector can be injected with S4_TEST_POLICY_SOURCE (default on the owner's machine).
    """
    calls=[]
    @classmethod
    def select_v4_online(cls,c,**kw):
        cls.calls.append((c,kw))
        assert c.decision_at.dtype==pd.DatetimeTZDtype(unit="ns",tz="UTC")
        assert c.label_available_at.dtype==pd.DatetimeTZDtype(unit="ns",tz="UTC")
        return c.head(0),{}


def test_real_policy_binding_and_explicit_dual_gates():
    for clock,mode,gate in (("Early","early_batch",.70),("T20","live_wave",.60)):
        f=sample(clock,2)
        for k in ("decision_at","label_available_at","kickoff_utc"):
            f[k]=f[k].astype("datetime64[us, UTC]")
        s4.policy_picks(f,f.ev_unit,clock,PolicySpy,"arm")
        x,kw=PolicySpy.calls[-1]
        assert len(x)==len(f) and kw["mode"]==mode
        assert kw["history_water_min"]==kw["exec_water_min"]==gate
        assert kw["history_maturity"]=="mature_only" and kw["history_unit"]=="wave_fixture_best"
        f.loc[f.index[0],"decision_at"]+=pd.Timedelta(seconds=1)
        with pytest.raises(ValueError,match="strict planned clock"):
            s4.policy_picks(f,f.ev_unit,clock,PolicySpy,"arm")


def test_full_pipeline_and_ten_png(tmp_path,monkeypatch):
    reads=[]
    import pyarrow.parquet as pq
    orig=pq.ParquetFile.read
    def observed_read(self,*args,**kw):
        reads.append(1)
        return orig(self,*args,**kw)
    monkeypatch.setattr(pq.ParquetFile,"read",observed_read)
    args=s4.parser().parse_args([])
    cache=tmp_path/"cache";cache.mkdir()
    args.cache_dir=cache; args.out_dir=tmp_path/"receipts";args.bootstrap=9
    for clock,old,new in (("Early","early","early"),("J1","live_j1","live_j1"),("T20",None,"live_t20")):
        f=sample(clock,14)
        if old:
            # Real V3.4 cache has no P5 columns.
            f.drop(columns=s4.P5).to_parquet(cache/f"v34_{old}_full_oof.parquet",index=False)
        f.drop(columns=["window_id",*[c for c in f if "zpen" in c]]).to_parquet(cache/f"v4_{new}_dual_oof.parquet",index=False)
        if clock=="T20":
            args.s31w_oof=tmp_path/"s.parquet"
            f.assign(market=f.market_key).drop(columns=["side_tag","market_key"]).sample(frac=1,random_state=4).to_parquet(args.s31w_oof,index=False)
        if clock!="J1":
            path=tmp_path/f"{clock}.parquet"; f.drop(columns="legal_mask").to_parquet(path,index=False)
            if clock=="Early": args.early_ds=path
            else: args.live_ds=path
    actual=Path(os.environ.get("S4_TEST_POLICY_SOURCE",str(args.policy_source)))
    if actual.is_file():
        args.policy_source=actual;policy=None
    else:
        args.policy_source=Path(__file__);policy=PolicySpy
    summary=s4.run(args,policy=policy)
    assert len(reads)==8
    assert summary["new_fits"]==0 and summary["common_pool"]["Early"]["common"]==84
    assert (args.out_dir/"r5_mirror.csv").read_bytes()[:3]==b"\xef\xbb\xbf"
    mirrors=pd.read_csv(args.out_dir/"r5_mirror.csv",encoding="utf-8-sig")
    assert len(mirrors)==12 and mirrors.query("variant=='mirror'").mean_abs_ev_sum.max()==0
    boot=pd.read_csv(args.out_dir/"r5_bootstrap.csv",encoding="utf-8-sig")
    assert len(boot)==24 and boot.block_days.eq(7).all()
    for row in boot.itertuples():
        metric={"ll":"ll","rps":"rps","unit_total":"unit","water_total":"water"}[row.metric]
        both=mirrors.loc[(mirrors.clock==row.clock)&(mirrors.model==row.model)].set_index("variant")
        assert row.delta==pytest.approx(both.loc["mirror",metric]-both.loc["original",metric],abs=1e-12)
        assert 0<=row.p<=1 and row.low<=row.high
    assert not (args.out_dir/"r3_factorial.csv").exists() and any("H02" in s for s in summary["blocked"])
    plot=s4.load_source("s4_test_plots",HERE/"s4_plot_champion_attribution.py")
    charts=tmp_path/"charts"; paths=plot.plot_all(args.out_dir,charts,font=None)
    assert len(paths)==10 and len(list(charts.glob("*.png")))==10
    for p in paths:
        from PIL import Image
        with Image.open(p) as im:
            assert np.allclose(im.info["dpi"], [300,300], atol=.1)
        assert Path(p).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

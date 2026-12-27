"""Stage-4: frozen predictions only. From the research worktree, point PYTHONPATH at
the engineering worktree for the authoritative selector's imports. Example:
python -B s4_champion_attribution.py --policy-source D:/euro_football_pipeline/products/policy.py
Rank/coverage diagnostics are retrospective; they are not deployable selection rules.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MAIN = Path(r"D:\euro_football_pipeline")
KEY = ["match_id", "market_key", "side_tag", "line", "is_half", "is_star"]
P5 = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
UNITS = np.array([-1., -.5, 0., .5, 1.])
VIEWS = ("L6d", "L6c", "L3c", "L7d", "Lfh", "L1c")
V4 = {"B04_B": "_lgbm", "B04_C_xgb": "_xgb", "DUAL_eq": ""}
SEASONS = ("2022-23", "2023-24", "2024-25", "2025-26")
COVER = (.5, 1, 2, 5, 10, 20, 100)


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def below_normal():
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), 0x4000):
            raise OSError("SetPriorityClass failed")


def progress(i, label):
    print(f"[{i}/9] {label}", flush=True)


def read_one(path, *, training=False):
    import pyarrow as pa
    import pyarrow.parquet as pq
    # Open ONE ParquetFile; inspect its footer on the same handle, then read once.
    with pq.ParquetFile(path) as f:
        schema = f.schema_arrow
        if schema.field("match_id").type != pa.int64():
            raise ValueError(f"{path}: physical signed int64 match_id required")
        cols = ["match_id", "season", "kickoff_utc", "mcat", "is_star", "is_half", "unit", "legal_mask",
                "kind", "side", "side_tag", "line"]
        df = f.read(columns=[c for c in cols if c in schema.names] if training else None).to_pandas()
    if df.empty or df.match_id.dtype != np.dtype("int64") or not df.match_id.gt(0).all():
        raise ValueError(f"{path}: empty or invalid match ID")
    if not df.season.isin(SEASONS if training else SEASONS[1:]).all():
        raise ValueError(f"{path}: only authorized Dev seasons; 2026-27 forbidden")
    kickoff=pd.to_datetime(df.kickoff_utc,utc=True,errors="raise")
    if kickoff.isna().any() or kickoff.ge(pd.Timestamp("2026-07-01",tz="UTC")).any():
        raise ValueError(f"{path}: missing kickoff or physical 2026-27 stress season")
    start=kickoff.dt.year-kickoff.dt.month.lt(7).astype(np.int64)
    expected=start.astype(str)+"-"+(start+1).astype(str).str[-2:]
    if not expected.eq(df.season).all():
        raise ValueError(f"{path}: physical kickoff and season label disagree")
    df["kickoff_utc"]=kickoff.astype("datetime64[ns, UTC]")
    if "side_tag" not in df and "side" in df:
        df["side_tag"] = df.side
    if "market_key" not in df and "market" in df:
        df["market_key"] = df.market
    if training:
        return df
    if df[KEY].isna().any().any() or df.duplicated(KEY).any():
        raise ValueError(f"{path}: null or duplicate contract key")
    if not df.unit.isin(UNITS).all() or not np.isfinite(df.hk_odds).all() or df.hk_odds.le(0).any():
        raise ValueError(f"{path}: bad settlement or quote")
    df["water"] = np.where(df.unit.gt(0), df.unit * df.hk_odds, df.unit)
    return df


def valid_mask(mask):
    if mask.isna().any():
        raise ValueError("invalid legal bitmask")
    if pd.api.types.is_float_dtype(mask.dtype):
        vals = mask.to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all() or not np.all(vals == np.floor(vals)):
            raise ValueError("invalid legal bitmask")
        ints = vals.astype(np.int64)
    elif pd.api.types.is_integer_dtype(mask.dtype):
        ints = mask.to_numpy(dtype=np.int64)
    else:
        raise ValueError("invalid legal bitmask")
    if (ints < 1).any() or (ints > 31).any():
        raise ValueError("invalid legal bitmask")
    return ((ints[:, None] >> np.arange(5)) & 1).astype(bool)


def prob(df, suffix):
    p = df[[x + suffix for x in P5]].to_numpy(dtype=np.float64)
    legal = valid_mask(df["legal_mask" + suffix])
    if not np.array_equal(df["legal_mask" + suffix], df.legal_mask):
        raise ValueError("head support mismatch")
    yi = np.searchsorted(UNITS, df.unit)
    if (not np.isfinite(p).all() or (p < 0).any() or np.any(p[~legal] != 0)
            or not np.allclose(p.sum(1), 1, atol=1e-8, rtol=0)
            or not legal[np.arange(len(p)), yi].all()):
        raise ValueError("invalid P5 / observed outcome outside support")
    if not np.allclose(p @ UNITS, df["ev_unit" + suffix], atol=1e-8, rtol=0):
        raise ValueError("supplied EV differs from P5")
    return p


def common_pool(a, b):
    """Same contract, same side-specific price, clock, settlement. Never round prices."""
    ix = a[KEY].reset_index(names="_a").merge(b[KEY].reset_index(names="_b"), on=KEY, validate="one_to_one")
    aa = a.loc[ix._a].reset_index(drop=True)
    bb = b.loc[ix._b].reset_index(drop=True)
    eq = np.ones(len(ix), dtype=bool)
    for c in ("hk_odds", "unit", "kickoff_utc", "season", "kind", "mcat", "price_origin"):
        eq &= aa[c].eq(bb[c]).fillna(False).to_numpy(dtype=bool)
    if not eq.any():
        raise ValueError("no identical common contracts/quotes/outcomes")
    common = bb.loc[eq].reset_index(drop=True)
    for c in aa:
        if c not in common:
            common[c] = aa.loc[eq, c].to_numpy()
    return common, dict(v34=len(a), v4=len(b), key_intersection=len(ix), quote_truth_metadata_excluded=int((~eq).sum()), common=len(common))


def ranking(df, score, gate=None, dedup=False):
    ix = df if gate is None else df.loc[df.hk_odds.ge(gate)]
    if not np.isfinite(ix[score]).all():
        raise ValueError(f"non-finite score: {score}")
    z = ix.sort_values([score, *KEY], ascending=[False, *([True]*len(KEY))], kind="stable")
    return z.drop_duplicates("match_id") if dedup else z


def metrics(frame):
    z = frame.sort_values(["kickoff_utc", *KEY], kind="stable")
    u, w = z.unit.to_numpy(float), z.water.to_numpy(float)
    path = np.r_[0., w.cumsum()]
    stop = np.flatnonzero(np.r_[True, u >= 0, True])
    return dict(n=len(z), unbeaten=float(np.mean(u >= 0)) if len(z) else np.nan,
                unit=float(u.sum()), water=float(w.sum()), water_per_pick=float(w.mean()) if len(w) else np.nan,
                maxdd_w=float((np.maximum.accumulate(path)-path).max()),
                longest_loss=int((np.diff(stop)-1).max(initial=0)))


def ic(x, y):
    return float(x.rank().corr(y.rank())) if x.nunique()>1 and y.nunique()>1 else np.nan


def slices(df, dims):
    for dim in dims:
        for cat, sub in df.groupby(dim, sort=True, observed=True, dropna=False):
            yield dim, cat, sub


def r1(df, clock, scores, out):
    f = df.copy(deep=False)
    # Derived 1/8 quotes are not ordinary quarter lines.
    frac = np.mod(np.abs(f.line.to_numpy(dtype=float)), 1)
    f["line_type"] = np.select([frac == 0, frac == .5, np.isin(frac,[.25,.75])],
                               ["whole", "half", "quarter"], default="other_derived")
    for model, score in scores.items():
        z = ranking(f, score)
        for dedup, pool in (("before", z), ("after", z.drop_duplicates("match_id"))):
            for pct in COVER:
                top = pool.head(math.ceil(len(pool)*pct/100))
                out["r1_coverage"].append(dict(clock=clock, model=model, dedup=dedup, coverage_pct=pct,
                    denominator=len(pool), **metrics(top)))
        # Rank bins use frozen key tie-break rather than dropping double-quantile boundaries.
        bp = np.minimum(np.arange(len(z))*10//len(z),9)
        deciles=[metrics(z.iloc[bp==i]) for i in range(10)]
        for i,m in enumerate(deciles):
            out["r1_tails"].append(dict(clock=clock,model=model,bin=f"D{10-i}",**m))
        for metric in ("unbeaten","water_per_pick"):
            low_to_high=[d[metric] for d in reversed(deciles) if d["n"]]
            delta=np.diff(low_to_high)
            out["r1_monotonicity"].append(dict(clock=clock,model=model,metric=metric,
                nonempty_bins=len(low_to_high),downward_steps=int(np.count_nonzero(delta<0)),
                adjacent_steps=len(delta),top_minus_bottom=low_to_high[-1]-low_to_high[0]))
        for pct in (1,2,5):
            top = z.head(math.ceil(len(z)*pct/100))
            out["r1_tails"].append(dict(clock=clock,model=model,bin=f"top{pct}",**metrics(top)))
            if pct==1:
                continue
            for dim, cat, g in slices(top, ("mcat","side_tag","line_type","season","league")):
                out["r1_errors"].append(dict(clock=clock,model=model,tail_pct=pct,dimension=dim,category=cat,
                    n=len(g),loss_n=int(g.unit.lt(0).sum()),loss_rate=float(g.unit.lt(0).mean())))


def zscore(x):
    s = x.std(ddof=0)
    return (x-x.mean())/s if s>0 else x*np.nan


def r2(df, clock, cwin, out):
    k = 714 if clock=="Early" else 1382
    views = pd.DataFrame({v:df[f"view_{v}_zpen"] for v in VIEWS})
    std = views.apply(zscore)
    residual = std.sub(zscore(df.unit), axis=0)
    error = {v:set(z.index[z.unit.lt(0)]) for v in VIEWS
             for z in [ranking(df,f"view_{v}_zpen").head(math.ceil(len(df)*.05))]}
    corr = {"spearman":views.corr(method="spearman"),"residual_pearson":residual.corr()}
    for a in VIEWS:
        for b in VIEWS:
            union = error[a] | error[b]
            for metric,val in [(typ,m.loc[a,b]) for typ,m in corr.items()] + [
                    ("error_jaccard",len(error[a]&error[b])/len(union) if union else np.nan)]:
                out["r2_corr"].append(dict(clock=clock,metric=metric,view_a=a,view_b=b,value=val))
    cols = {"V34_FULL":"v34_score_zpen",**{v:f"view_{v}_zpen" for v in VIEWS},
            **{t:t for t in ("fam_tree_zpen","fam_linkern_zpen","views_4ortho_zpen")}}
    ref = metrics(ranking(df,"v34_score_zpen",.76,True).head(k))
    for name, s in cols.items():
        sel = ranking(df,s,.76,True).head(k)
        for dim,cat,g in [("all","all",df),*slices(df,("mcat","season"))]:
            h = sel if dim=="all" else sel.loc[sel[dim].eq(cat)]
            m = metrics(h)
            out["r2_views"].append(dict(clock=clock,model=name,dimension=dim,category=cat,n=len(g),
                ic=ic(g[s],g.unit),selected_n=len(h),unit=m["unit"],water=m["water"],water_per_pick=m["water_per_pick"]))
    for name, score in [(f"without_{v}",f"loo_no_{v}_zpen") for v in VIEWS]+[
            ("views_4ortho_zpen","views_4ortho_zpen")]+[(f"L6d+{v}",f"L6d+{v}") for v in ("L6c","L3c","Lfh")]:
        if "+" in score:
            df[score] = (df["view_L6d_zpen"]+df[f"view_{score.split('+')[1]}_zpen"])*.5
        g = ranking(df,score,.76,True).head(k); m=metrics(g)
        out["r2_lovo"].append(dict(clock=clock,model=name,water=m["water"],delta_water=m["water"]-ref["water"],
            unit=m["unit"],delta_unit=m["unit"]-ref["unit"],n=len(g),comparison="post_hoc_equal_K"))
    for v in VIEWS:
        pos = ranking(df,f"view_{v}_zpen").head(math.ceil(.05*len(df))).index
        out["r2_c"].append(dict(clock=clock,view=v,n=len(cwin),mean_z=std.loc[cwin,v].mean(),
                               top5_rate=float(cwin.isin(pos).mean()) if len(cwin) else np.nan))

def r3(df,clock,out):
    for model,sfx in V4.items():
        score = "ev_unit"+sfx
        for dim,cat,g in [("all","all",df),*slices(df,("mcat","is_star","is_half"))]:
            q=g[score].quantile([.1,.5,.9,.95,.99])
            out["r3_market"].append(dict(clock=clock,model=model,dimension=dim,category=cat,n=len(g),
                mean_ev=g[score].mean(),avg_unit=g.unit.mean(),unbeaten=g.unit.ge(0).mean(),
                water_per_pick=g.water.mean(),ic=ic(g[score],g.unit),**{f"p{round(p*100)}":x for p,x in q.items()}))
        for dims in (("mcat","is_star"),("mcat","is_half"),("is_half",),("is_star",)):
            for key,g in df.groupby(list(dims),observed=True,sort=True):
                vals=key if isinstance(key,tuple) else (key,)
                # Equal-count bins within each slice; rank ties split deterministically by contract.
                g=ranking(g,score)
                for b,gg in g.groupby(np.minimum(np.arange(len(g))*10//len(g),9),sort=True):
                    out["r3_reliability"].append(dict(clock=clock,model=model,dimension="+".join(dims),**dict(zip(dims,vals)),
                        bin=10-int(b),n=len(gg),mean_ev=gg[score].mean(),avg_unit=gg.unit.mean(),
                        unbeaten=gg.unit.ge(0).mean(),water_per_pick=gg.water.mean()))


def r4(df,clock,out,settlement):
    g=df.groupby("match_id",sort=False)
    count=g.size().to_numpy(float); n=len(df); m=len(count); ascending=np.sort(count)
    stats=dict(zip(("min","p10","p25","p50","p75","p90","max"),np.quantile(count,[0,.1,.25,.5,.75,.9,1])))
    stats.update(gini=(2*np.dot(np.arange(1,m+1),ascending)/(m*n)-(m+1)/m),
                 top10_share=ascending[-math.ceil(m*.1):].sum()/n,max_min_ratio=ascending[-1]/ascending[0])
    if not df.unit.isin(UNITS).all():
        raise ValueError("R4 requires mature five-state labels")
    pairs=count*(count-1)/2
    by_sign=df.groupby([df.match_id,np.sign(df.unit)],observed=True).size().to_numpy(float)
    stats["same_sign_pair_rate"]=float((by_sign*(by_sign-1)/2).sum()/pairs.sum()) if pairs.sum() else np.nan
    sz=g.size(); mean=g.unit.mean()
    ssb=float(((mean-df.unit.mean())**2*sz).sum())
    ssw=float(((df.unit-g.unit.transform("mean"))**2).sum())
    msb=ssb/(m-1) if m>1 else np.nan
    msw=ssw/(n-m) if n>m else np.nan
    n0=(n-np.dot(count,count)/n)/(m-1) if m>1 else np.nan
    den=msb+(n0-1)*msw
    stats["icc"]=(msb-msw)/den if den>0 else np.nan
    out["r4_fixture"].extend(dict(clock=clock,metric=s,value=v) for s,v in stats.items())
    geom=df.copy(deep=False)
    geom["side"]=df.side_tag
    mask=df.legal_mask if "legal_mask" in df else pd.Series(settlement.five_state_geometry(geom)[2],index=df.index)
    legal=valid_mask(mask)
    if not legal[np.arange(len(df)),np.searchsorted(UNITS,df.unit)].all():
        raise ValueError("R4 observed settlement impossible under legal support")
    loss=np.log(legal.sum(1))
    for dim,cat,gg in slices(df,("mcat","is_half","is_star")):
        ix=df.index.get_indexer(gg.index)
        out["r4_market"].append(dict(clock=clock,dimension=dim,category=cat,n=len(gg),row_share=len(gg)/n,
            loss_share=loss[ix].sum()/loss.sum() if loss.sum() else np.nan,uniform_all5_loss_share=len(gg)/n))


def mirror_pairs(df):
    """Side-relative handicap: home −h matches away +h; totals share the same line."""
    side=df.side_tag
    handicap=df.kind.isin(["hcap","handicap"])
    lhs=(handicap & side.eq("home")) | (~handicap & side.eq("over"))
    rhs=(handicap & side.eq("away")) | (~handicap & side.eq("under"))
    if not (lhs|rhs).all():
        raise ValueError("unknown kind/side for reciprocal pair")
    z=df[["match_id","market_key","kind","is_half","is_star","line"]].copy()
    z["line"]=np.where(handicap & rhs,-z.line,z.line)
    z["_i"]=np.arange(len(df),dtype=np.int64)
    keys=list(z.columns[:-1])
    j=z.loc[lhs].merge(z.loc[rhs],on=keys,suffixes=("_a","_b"),validate="one_to_one")
    ai=j._i_a.to_numpy(dtype=np.int64); bi=j._i_b.to_numpy(dtype=np.int64)
    l=valid_mask(df.legal_mask)
    ok=(l[ai]==l[bi,::-1]).all(1)
    if not np.array_equal(df.unit.to_numpy()[ai[ok]],-df.unit.to_numpy()[bi[ok]]):
        raise ValueError("reciprocal pair has contradictory settled outcomes")
    return ai[ok],bi[ok],dict(reciprocal_keys=len(j),support_mismatch=int((~ok).sum()),unpaired_rows=len(df)-2*len(j))


def mirror(p,ai,bi,legal):
    q=p.copy()
    q[ai]=.5*(p[ai]+p[bi,::-1])
    q[bi]=q[ai,::-1]
    if np.any(q[~legal] != 0.):
        raise ValueError("nonzero illegal mirror mass")
    return q


def symmetric_ev(p):
    """Same mathematical EV as p @ UNITS; reversed vectors negate bit-exactly."""
    return (p[:,4]-p[:,0])+.5*(p[:,3]-p[:,1])


def policy_picks(df, score, clock, policy, model):
    """Send the full unselected pool, including mature priors, to the one official policy."""
    cols=[*KEY,"market","kind","mcat","season","sales_day","kickoff_utc","decision_at","label_available_at",
          "legal_mask","hk_odds","unit","water","window_id"]
    c=df[cols].copy()
    if c[["decision_at","label_available_at"]].isna().any().any():
        raise ValueError("missing decision/maturity timestamp; never fabricate a historical prior")
    for name in ("decision_at","label_available_at","kickoff_utc"):
        c[name]=pd.to_datetime(c[name],utc=True,errors="raise").astype("datetime64[ns, UTC]")
    planned=((c.kickoff_utc-pd.Timedelta(hours=4)).dt.normalize()+pd.Timedelta(hours=11) if clock=="Early"
             else c.kickoff_utc-pd.Timedelta(minutes=20))
    if not c.decision_at.eq(planned).all():
        raise ValueError(f"{clock}: cache timestamps do not represent the strict planned clock")
    if clock == "Early":
        # 剔除 19:00 BJT 前已开球的夏令时早开球（如 18:30 BJT），避免已开球比赛进入早盘选单
        keep = c.decision_at.lt(c.kickoff_utc)
        c = c.loc[keep].copy()
        score = np.asarray(score)[keep.to_numpy()]
    elif not c.decision_at.lt(c.kickoff_utc).all():
        raise ValueError(f"{clock}: cache timestamps do not represent the strict planned clock")
    c["eligible"]=c.legal_mask.gt(0)
    c["opportunity_key"]=(c.market_key.astype(str)+"|"+c.kind.astype(str)+"|"+c.side_tag.astype(str)+"|"
                            +c.line.astype(float).astype(str)+"|"+c.is_star.astype(str))
    c["ev_unit"]=score
    c["model_id"]=model
    gate=.70 if clock=="Early" else .60
    chosen,_=policy.select_v4_online(c,mode="early_batch" if clock=="Early" else "live_wave",
        cap=5,hard_cap=5,ev_min=.02,q25_mode="prior_positive_ev_q25",q_quantile=.25,
        history_maturity="mature_only",history_scope="expanding",history_unit="wave_fixture_best",
        history_ev_floor=.02,history_water_min=gate,exec_water_min=gate,model_id=model,warmup_action="ev_only")
    return chosen if len(chosen) else c.iloc[:0]


def membership(common,clock,left,right,out):
    ids=pd.MultiIndex.from_frame(common[KEY])
    a=ids.isin(pd.MultiIndex.from_frame(left[KEY]))
    b=ids.isin(pd.MultiIndex.from_frame(right[KEY]))
    masks={"both":a&b,"v34_only":a&~b,"v4_only":~a&b,"neither":~a&~b}
    for name,mask in masks.items():
        cut=common.loc[mask]
        for cat,g in [("all",cut),*cut.groupby("mcat",sort=True)]:
            out["r1_membership"].append(dict(clock=clock,group=name,mcat=cat,**metrics(g)))
    # Historical C excludes fixtures picked by V4 on a different contract (class B).
    return common.index[a & ~common.match_id.isin(right.match_id) & common.unit.gt(0)]


def p5_metrics(p,u):
    yi=np.searchsorted(UNITS,u)
    ll=-np.log(np.clip(p[np.arange(len(p)),yi],1e-15,1))
    rps=((np.cumsum(p,axis=1)[:,:4]-np.cumsum(np.eye(5)[yi],axis=1)[:,:4])**2).mean(1)
    unb=p[:,2:].sum(1)
    ix=np.minimum(np.floor(10*unb).astype(np.int64),9)
    ece=np.abs(np.bincount(ix,weights=(u>=0).astype(float)-unb,minlength=10)).sum()/len(u)
    return ll,rps,ece


def paired_daily(df, samples, clock,model,out,stats,B):
    """R5 B−A, same window/day draws, full OOF calendar incl. zero-pick days.
    Additive totals/mean losses compress to daily sufficient statistics, not pseudo-observations.
    """
    days=pd.Series(stats.sales_day(df),index=df.index)
    axis=pd.DataFrame({"window":df.window_id.astype(str),"day":days})
    all_days=axis.drop_duplicates()
    months=df.kickoff_utc.dt.tz_convert("UTC").dt.strftime("%Y-%m")
    ids=pd.DataFrame({"window":axis.window,"month":months}).drop_duplicates()
    if ids.window.duplicated().any():
        raise ValueError("OOF window spans multiple UTC calendar months; provide fold boundaries")
    # Include every possible BJT-noon sales day in this UTC validation month.
    calendars=[]
    for win,month in ids.itertuples(index=False,name=None):
        first=pd.Timestamp(month+"-01")
        dates=pd.date_range(first-pd.Timedelta(days=1),first+pd.offsets.MonthEnd(),freq="D")
        calendars.append(pd.DataFrame({"window":win,"day":dates.strftime("%Y-%m-%d")}))
    all_days=pd.concat(calendars,ignore_index=True)
    for metric in ("ll","rps","unit_total","water_total"):
        vals=[]
        for ix in range(2):
            ll,rps,picks=samples[ix]
            if metric in ("ll","rps"):
                daily=axis.assign(x=ll if metric=="ll" else rps).groupby(["window","day"]).x.agg(["sum","size"])
            else:
                if len(picks):
                    d=pd.DataFrame(dict(window=picks.window_id.astype(str),day=stats.sales_day(picks),
                                        x=picks.unit.to_numpy() if metric=="unit_total" else picks.water.to_numpy()))
                    totals=d.groupby(["window","day"]).x.sum().rename("sum")
                else:
                    totals=pd.Series(dtype=float,name="sum",index=pd.MultiIndex.from_arrays([[],[]],names=["window","day"]))
                daily=all_days.set_index(["window","day"]).join(totals).fillna(0)
                daily["size"]=1.
            vals.append(daily)
        d=vals[0].join(vals[1],lsuffix="_a",rsuffix="_b",validate="one_to_one").reset_index()
        # For totals use each calendar day including no-match days with weight=1;
        # then multiplying sampled daily means by fixed total calendar days returns exact totals.
        factor=1.
        if metric.endswith("total"):
            cal=[]
            for w,g in d.groupby("window"):
                dd=g.set_index(pd.to_datetime(g.day)).sort_index()
                dd=dd.reindex(pd.date_range(dd.index.min(),dd.index.max(),freq="D"))
                cal.append(pd.DataFrame({"window":w,"day":dd.index.strftime("%Y-%m-%d"),
                    "weight":1.,"value":(dd.sum_b-dd.sum_a).fillna(0).to_numpy()}))
            t=pd.concat(cal,ignore_index=True);factor=float(len(t))
        else:
            observed=d.assign(weight=d.size_a,value=(d.sum_b-d.sum_a)/d.size_a)
            t=all_days.merge(observed[["window","day","weight","value"]],on=["window","day"],how="left",
                              validate="one_to_one").fillna({"weight":0.,"value":0.})
        r=stats.daily_mean_bootstrap(t,B=B,seed=42,block_days=7)
        out["r5_bootstrap"].append(dict(clock=clock,model=model,metric=metric,replicates=B,block_days=7,
            delta=factor*r["delta_b_minus_a"],low=factor*r["ci95_low"],high=factor*r["ci95_high"],p=r["p_two_sided"]))


def r5(df,clock,policy,out,stats,B):
    a,b,diag=mirror_pairs(df);legal=valid_mask(df.legal_mask);u=df.unit.to_numpy(float)
    for model,sfx in V4.items():
        p=prob(df,sfx);q=mirror(p,a,b,legal);samples=[]
        frozen=df["ev_unit"+sfx].to_numpy(dtype=np.float64)
        mirrored=frozen.copy()
        pair_ix=np.r_[a,b]
        mirrored[pair_ix]=symmetric_ev(q[pair_ix])
        for variant,x in (("original",p),("mirror",q)):
            # Retain original cached scores bit-for-bit, including all unpaired rows in mirror.
            ev=frozen if variant=="original" else mirrored
            z=df.assign(_score=ev)
            top=ranking(z,"_score").head(math.ceil(len(z)*.05))
            picks=policy_picks(df,ev,clock,policy,model+":"+variant)
            m=metrics(picks); t=metrics(top)
            ll,rps,ece=p5_metrics(x,u)
            samples.append((ll,rps,picks))
            out["r5_mirror"].append(dict(clock=clock,model=model,variant=variant,n=len(df),pairs=len(a),**diag,
                ll=ll.mean(),rps=rps.mean(),ece=ece,ece_unb=ece,
                ece_top_label=float(np.abs(np.bincount(np.minimum((x.max(1)*10).astype(np.int64),9),
                    weights=(x.argmax(1)==np.searchsorted(UNITS,u)).astype(float)-x.max(1),minlength=10)).sum()/len(x)),
                picks=len(picks),unit=m["unit"],water=m["water"],
                maxdd_w=m["maxdd_w"],unbeaten=m["unbeaten"],top5_water=t["water"],top5_unbeaten=t["unbeaten"],
                top5_water_per_pick=t["water_per_pick"],top5_unit=t["unit"],max_illegal_mass=float(np.where(legal,0.,x).sum(1).max()),
                mean_abs_ev_sum=np.abs(ev[a]+ev[b]).mean() if len(a) else np.nan,
                max_abs_pdiff=np.abs(x[a]-x[b,::-1]).max() if len(a) else np.nan))
            for season in sorted(df.season.unique()):
                g=picks.loc[picks.season.eq(season)]
                out["r5_season"].append(dict(clock=clock,model=model,variant=variant,season=season,n=len(g),
                                             water=g.water.sum(),unit=g.unit.sum()))
        paired_daily(df,samples,clock,model,out,stats,B)
        print(f"[{list(V4).index(model)+1}/3] {clock} {model}: 原始/镜像与配对检验完成",flush=True)

def attach_s(v,s):
    # The combined seed42 artifact contains the producer's S_blend50, NOT the raw card model.
    keys=KEY
    ix=v[keys].reset_index(names="_v").merge(s[keys].reset_index(names="_s"),on=keys,validate="one_to_one")
    if len(ix)!=len(v) or len(ix)!=len(s):
        raise ValueError("S31w and strict T20 keys differ")
    aligned=s.iloc[ix.sort_values("_v")._s].reset_index(drop=True)
    for c in ("kickoff_utc","hk_odds","legal_mask","unit","season","kind"):
        if not v[c].eq(aligned[c]).all():
            raise ValueError(f"S31w quote/outcome/support differs: {c}")
    prob(aligned,"")
    if aligned.window_id.isna().any():
        raise ValueError("missing S31w window identity")
    return v.assign(S_blend50=aligned.ev_unit.to_numpy(),window_id=aligned.window_id.to_numpy())


def early_windows(v,a):
    # Original cache lacks window_id. Recover exact fold from V3.4 per-fixture identity;
    # allow a calendar-month lookup ONLY when donor mapping is one-to-one (both directions).
    if "window_id" in v and v.window_id.notna().all():
        return v
    donor=a[["match_id","window_id","kickoff_utc"]].drop_duplicates()
    if donor.window_id.isna().any() or donor.match_id.duplicated().any():
        raise ValueError("ambiguous reference fold")
    direct=v.match_id.map(donor.set_index("match_id").window_id)
    if direct.isna().any():
        donor["month"]=donor.kickoff_utc.dt.strftime("%Y-%m")
        months=donor[["month","window_id"]].drop_duplicates()
        if months.month.duplicated().any() or months.window_id.duplicated().any():
            raise ValueError("cannot establish unique monthly OOF fold identity")
        direct=direct.fillna(v.kickoff_utc.dt.strftime("%Y-%m").map(months.set_index("month").window_id))
    if direct.isna().any():
        raise ValueError("missing original OOF window; refuse cross-window bootstrap")
    return v.assign(window_id=direct)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache-dir",type=Path,default=ROOT/"artifacts/m3_v34_h2h/cache")
    p.add_argument("--s31w-oof",type=Path,default=MAIN/"artifacts/m4_pred_arch/p6_s_31w_runs/big5_live/big5_live_S_31w_seed42_oof.parquet")
    p.add_argument("--live-ds",type=Path,default=MAIN/"artifacts/m3_final_val/t20_pack/big5_live_dev_clean.parquet")
    p.add_argument("--early-ds",type=Path,default=MAIN/"artifacts/v4_early_contract_v2/big5_early_dev_43f_v2.parquet")
    p.add_argument("--policy-source",type=Path,default=MAIN/"products/policy.py")
    p.add_argument("--out-dir",type=Path,default=HERE/"receipts/stage4_champion_attrib")
    p.add_argument("--bootstrap",type=int,default=2000)
    return p


def run(args,*,policy=None):
    below_normal()
    if args.bootstrap<1:
        raise ValueError("bootstrap count must be positive")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError("use a fresh output directory (do not mix stale receipts)")
    if policy is None:
        policy=load_source("s4_engineering_policy",args.policy_source)
    if not callable(getattr(policy,"select_v4_online",None)):
        raise ValueError("--policy-source must provide the authoritative select_v4_online")
    h2h=load_source("s4_historical_h2h",HERE.parent/"EXP-V4-V34-H2H/s4_gap_closure_and_verify.py")
    stats=load_source("s4_stats",HERE/"eval_stats_unified.py")
    settlement=load_source("s4_geometry",ROOT/"products/settlement.py")
    active=json.loads((ROOT/"model/registry/deployments/active.json").read_text(encoding="utf-8-sig"))
    frames={}; tables=defaultdict(list); inputs={}; common={}
    progress(0,"只读缓存，零训练")
    for clock,cache3,cache4 in (("Early","v34_early","v4_early"),("J1","v34_live_j1","v4_live_j1"),("T20",None,"v4_live_t20")):
        v=read_one(args.cache_dir/f"{cache4}_dual_oof.parquet")
        inputs[cache4]=dict(rows=len(v),path=str(args.cache_dir/f"{cache4}_dual_oof.parquet"))
        for suffix in V4.values():
            prob(v,suffix)
        if cache3:
            a=read_one(args.cache_dir/f"{cache3}_full_oof.parquet")
            inputs[cache3]=dict(rows=len(a),path=str(args.cache_dir/f"{cache3}_full_oof.parquet"))
            v=early_windows(v,a)
            f,common[clock]=common_pool(a,v)
            # Full native-pool policy first; membership only on the identical-key/quote intersection.
            lp=h2h.select_v34_official(a,active,"early" if clock=="Early" else "live")
            # J1 is an H2H historical closing proxy, NOT a production T−20 replay.
            rp=(policy_picks(v,v.ev_unit,clock,policy,"DUAL_eq") if clock=="Early" else
                h2h.select_v4_causal(v,gate=.60,cap=5,use_q25=True,causal_live=True))
            ci=membership(f,clock,lp,rp,tables)
            scores={"V34_FULL":"v34_score_zpen",**{vw:f"view_{vw}_zpen" for vw in ("L6d","L6c","L1c")}}
            r2(f,clock,ci,tables)
        else:
            s=read_one(args.s31w_oof)
            inputs["S_blend50"]=dict(rows=len(s),path=str(args.s31w_oof))
            v=attach_s(v,s); f=v; scores={"S_blend50":"S_blend50"}
        scores.update({m:"ev_unit"+s for m,s in V4.items()})
        r1(f,clock,scores,tables)
        r3(v,clock,tables)
        if clock!="J1":
            ready=pd.to_datetime(v.label_available_at,utc=True,errors="raise")
            if ready.isna().any() or ready.lt(v.kickoff_utc).any():
                raise ValueError(f"{clock}: missing maturity or ready before kickoff")
            inputs[cache4]["label_exactly_ko_plus_150m"]=int(ready.eq(v.kickoff_utc+pd.Timedelta(minutes=150)).sum())
            frames[clock]=v
        progress({"Early":1,"J1":2,"T20":3}[clock],f"{clock}: 共同池、覆盖、标尺及适用视角完成")
    for i,(clock,path) in enumerate((("Early",args.early_ds),("T20",args.live_ds)),4):
        ds=read_one(path,training=True)
        inputs[clock+"_ds"]=dict(rows=len(ds),path=str(path),seasons=sorted(ds.season.unique().tolist()))
        r4(ds,clock,tables,settlement)
        progress(i,f"{clock}: 训练样本权重完成")
    for i,clock in enumerate(("Early","T20"),6):
        r5(frames[clock],clock,policy,tables,stats,args.bootstrap)
        progress(i,f"{clock}: 完整自然选单与 7 日配对块检验完成")
    dest=args.out_dir;dest.mkdir(parents=True,exist_ok=True)
    blocked=["V3.4 strict T-20: no per-fold weights; J1 is not T-20"]
    p0=args.cache_dir.parent/"p0"
    factorial=p0/"h02_fair_factorial_2x2.csv"
    if factorial.is_file():
        raw=pd.read_csv(factorial,encoding="utf-8-sig")
        need={"track","cell","n","unit_total","water_total"}
        if not need <= set(raw.columns) or raw.duplicated(["track","cell"]).any():
            raise ValueError("unexpected H02 factorial schema")
        raw.to_csv(dest/"r3_factorial.csv",index=False,encoding="utf-8-sig")
    else:
        blocked.append("H02 2×2 local receipt absent; no imputed cells")
    rejection=p0/"h04_c_rejection_gates.json"
    if rejection.is_file():
        shutil.copyfile(rejection,dest/"r2_rejection.json")
    else:
        blocked.append("H04 C rejection-stage receipt absent; exclusive membership is not gate attribution")
    progress(8,"写入诊断表")
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(dest/(name+".csv"),index=False,encoding="utf-8-sig")
    summary=dict(status="DIAGNOSTIC_ONLY",new_fits=0,inputs=inputs,common_pool=common,blocked=blocked,
        policy_source=str(args.policy_source),policy_sha256=hashlib.sha256(args.policy_source.read_bytes()).hexdigest(),
        counts={name:len(rows) for name,rows in tables.items()},bootstrap_replicates=args.bootstrap,
        clocks={"Early":"19:00","J1":"historical closing proxy, not T-20","T20":"strict T-20"},
        definitions={"coverage":"ceil(pct × native row count or fixture count); no water gate; score desc then contract key",
         "risk":"pick-level chronological kickoff/key; zero-origin cumulative water drawdown; push breaks losing streak",
         "membership":"formal V3.4 and full-pool V4 P19 (J1 historical comparator); identical key and quote only. C excludes same-fixture replacements",
         "r2_topk":"post-hoc global K=714/1382; HK>=.76; at most one per fixture; slice after global selection",
         "r3":"native V4 pool per clock; within-slice EV rank deciles; score ties split deterministically",
         "r2_c":"V3.4 selected fixture not selected by V4 and positive unit; z computed in same-clock common pool",
         "r4":"ICC(1), unequal-size one-way random effects; legal-uniform LL share log(n_legal), all-five-uniform share equals row share",
         "r5":"full V4 clock pool; keep unpaired/support mismatch untouched; P19 cap5 .25 mature expanding, water .70/.60 for history AND execution",
         "maturity":"label_available_at may be a historical KO+150-minute proxy, not independently observed first publication",
         "mirror_score":"original and unpaired keep stored EV bits; projected pairs use signed Pwin-Ploss+0.5*(Phalfwin-Phalfloss)",
         "bootstrap":"mirror minus original, 7-day circular sales-day blocks in the full UTC validation month (previous sale date through month-end); seed42. Pointwise nominal two-sided tests; no post-hoc promotion"})
    (dest/"s4_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8-sig")
    progress(9,str(dest))
    return summary


if __name__=="__main__":
    args=parser().parse_args()
    # The separate engineering worktree supplies the actual selector and its package imports;
    # no side-effectful sys.path mutation or surrogate selector.
    if os.environ.get("STAGE4_ENGINE_PATH_READY")!="1":
        env=dict(os.environ,STAGE4_ENGINE_PATH_READY="1",PYTHONDONTWRITEBYTECODE="1")
        env["PYTHONPATH"]=os.pathsep.join([str(args.policy_source.resolve().parents[1]),str(ROOT),
                                         env.get("PYTHONPATH","")])
        os.execve(sys.executable,[sys.executable,"-B","-u",str(Path(__file__).resolve()),*sys.argv[1:]],env)
    run(args)

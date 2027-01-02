"""Read-only shadow scoring and causal replay. No settlement outcomes in prediction inputs."""
from __future__ import annotations

import argparse
import json
import os
from uuid import uuid4
from importlib.metadata import version
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import softmax
from release import v41_shadow_bundle as b
from release import m4_slim39 as m4
from prediction.feature_transforms import matrix
from products.policy import _FIVE_P, _LiveReplay, _fast_pick, _ratio_capacity, mirror_five_state
from products.settlement import five_state_geometry
from scripts.v4_sameenv_anchor import legal

KEY = ["decision_at","match_id","opportunity_key"]
U = np.arange(-1., 1.01, .5)
RAW_META = ["match_id","pair_id","season","league","kickoff_utc","decision_at","label_available_at",
            "team_played_min","pool_tag","mcat","kind","market","market_key","side_tag","is_half","is_star",
            "line","eff_line","hk_odds","opp_hk_odds","referee_valid","quote_timing","price_origin",
            "quote_bookmaker","source_bookmaker","has_crown_parent","quote_time","quote_timestamp",
            "has_titan_close_parent","quote_price_kind","fixture_uses_close_proxy","evidence_scope",
            "legal_mask","side","bookmaker","_decision","eligible"]
MIRROR_META = ["match_id","pair_id","market_key","kind","side_tag","line","is_star","is_half",
               "price_origin","season","mcat","kickoff_utc","decision_at","label_available_at","hk_odds",
               "pool_tag","eligible","quote_timing","source_bookmaker","quote_bookmaker","quote_time",
               "quote_timestamp","has_crown_parent","quote_price_kind","fixture_uses_close_proxy",
               "has_titan_close_parent","referee_valid","evidence_scope","legal_mask","opportunity_key","sales_day"]
SCORE_FIELDS = MIRROR_META + list(_FIVE_P) + ["ev_unit","E_U","sigma_seed","seed_sigma_available",
                                             "true_observed","model_recipe_id"]
need = b.need


def input_columns(features):
    return list(dict.fromkeys([*RAW_META,*features]))


def clock(rows):
    for c in ("kickoff_utc","decision_at","quote_time","label_available_at"):
        need(isinstance(rows[c].dtype,pd.DatetimeTZDtype),"explicit tz-aware clock required: "+c)
        rows[c]=rows[c].dt.tz_convert("UTC").astype("datetime64[ns, UTC]")
    need(rows.decision_at.eq(rows.kickoff_utc-pd.Timedelta(minutes=20)).all()
         and rows.decision_at.ge(pd.Timestamp(b.FREEZE)).all()
         and rows.quote_time.notna().all() and rows.quote_time.le(rows.decision_at).all()
         and rows.fixture_uses_close_proxy.eq(False).all()
         and (~rows.has_titan_close_parent.astype(bool)).all()
         and (rows.label_available_at.isna()|
              rows.label_available_at.ge(rows.kickoff_utc+pd.Timedelta(minutes=150))).all(),
         "strict T-20 / maturity contract violated")


def prepare(rows, features):
    """Identical to the signed feature recipe, minus all settlement columns."""
    from scripts import kaggle_m3_batch4_runner as prior
    from scripts.v4_t20_card_window_and_51f import eligible
    from verification.live_cutover import card_gate
    required = set(input_columns(features))-{"label_available_at","_decision","eligible","quote_timestamp","bookmaker"}
    need(rows.columns.is_unique and required <= set(rows),"missing shadow input columns: "+str(required-set(rows)))
    # Project early: no result, unit, realized pnl, target, or postgame field is passed to any helper.
    q=rows[[c for c in input_columns(features) if c in rows]].copy()
    if "label_available_at" not in q:
        q["label_available_at"]=pd.Series(pd.NaT,index=q.index,dtype="datetime64[ns, UTC]")
    clock(q)
    need(q.match_id.dtype==np.int64 and q.match_id.gt(0).all()
         and q.mcat.isin(b.MARKETS).all() and q.price_origin.isin(b.SOURCES).all(),"invalid row identity")
    q["_decision"]=q.decision_at
    q=eligible(q).reset_index(drop=True)
    need(not q.duplicated(["match_id","market_key","side_tag","line","price_origin"]).any(),"duplicate opportunity")
    q=prior.enrich(prior.contract_quotes(q),m4.PRIORS["lightgbm"])
    need(q.legal_mask.gt(0).all() and np.array_equal(five_state_geometry(q)[2],q.legal_mask.to_numpy()),
         "declared legal mask mismatch")
    if "eligible" not in q:
        q["eligible"]=True
    q=card_gate(q)
    q["sales_day"]=(q.decision_at-pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
    q["opportunity_key"]=q.market_key+"|"+q.kind+"|"+q.side_tag+"|"+q.line.astype(float).astype(str)+"|"+q.is_star.astype(str)
    return q


def restrict(raw, bits):
    p=np.where(bits,softmax(np.asarray(raw,dtype=np.float64),axis=1),0.)
    mass=p.sum(1,keepdims=True)
    need(np.isfinite(mass).all() and (mass>0).all(),"invalid probability mass")
    return p/mass


def head_scores(frame, bundle, name):
    """One evaluation per physical saved tree. Return 10 ordered family/seed arrays."""
    import xgboost as xgb
    x=matrix(frame,list(bundle.features),{"margin_sharpe_clip":[-3.,3.]})
    need(not np.isinf(x).any(),"infinite feature")
    g=bundle.heads[name]
    bits,theory,hist=m4._margins(frame[list(m4.PRIOR)],frame.legal_mask.to_numpy(np.int64),g["xgboost"][0])
    dm=xgb.DMatrix(x,base_margin=hist,feature_names=list(bundle.features),nthread=1)
    got=[]
    for f in m4.FAMILIES:
        for tree in g[f][1]:
            margin=tree.predict(x,raw_score=True,num_threads=1)+theory if f=="lightgbm" else tree.predict(dm,output_margin=True)
            p=restrict(margin,bits)
            legal(p,frame.legal_mask)
            got.append(p)
    need(len(got)==10,"incomplete frozen seed/family grid")
    return np.asarray(got,dtype=np.float64)


def mirror(frame, p):
    out=frame[[c for c in MIRROR_META if c in frame]].copy()
    out[list(_FIVE_P)]=p
    out["ev_unit"]=p@U
    return mirror_five_state(out)


def score(rows, bundle):
    """Return legal mirrored five-state, actual per-seed GC SD and frozen EB scores."""
    q=prepare(rows,bundle.features)
    n=len(q); p=np.empty((n,5),dtype=np.float64)
    gc=q.mcat.isin(("goal","corner")); sigma=np.zeros(n,dtype=np.float64)
    seed_ev=np.full((n,len(m4.SEEDS)),np.nan,dtype=np.float64)
    for h,mask in (("gc",gc),("card",~gc)):
        f=q.loc[mask]
        if f.empty:
            continue
        arrays=head_scores(f,bundle,h)
        p[mask]=arrays.mean(axis=0,dtype=np.float64)
        if h=="gc":
            for i in range(len(m4.SEEDS)):
                seed=(arrays[i]+arrays[i+len(m4.SEEDS)])*.5
                seed_ev[mask,i]=mirror(f,seed).ev_unit.to_numpy()
            sigma[mask]=seed_ev[mask].std(axis=1,ddof=1)
    f=mirror(q,p)
    need(np.max(abs(seed_ev[gc].mean(1)-f.loc[gc,"ev_unit"]))<=1e-12 if gc.any() else True,
         "seed mean vs raw ensemble disagreement")
    f["sigma_seed"]=sigma
    f["seed_sigma_available"]=gc.to_numpy()
    f["true_observed"]=(f.price_origin.eq("observed") & f.quote_price_kind.eq("observed_tick") &
                        f.fixture_uses_close_proxy.eq(False)).to_numpy()
    f["model_recipe_id"]=bundle.digest
    f["E_U"]=f.ev_unit.copy()
    legal_mask=(f.legal_mask.to_numpy(np.int64)[:,None] & (1<<np.arange(5)))!=0
    low=np.min(np.where(legal_mask,U,np.inf),axis=1)
    high=np.max(np.where(legal_mask,U,-np.inf),axis=1)
    for (market,src),g in f.loc[f.ev_unit.gt(.10)].groupby(["mcat","price_origin"],sort=False):
        a,d=bundle.coefficients[market,src,"U"]
        ix=g.index.to_numpy(np.int64)
        f.loc[ix,"E_U"]=np.clip(a+d*g.ev_unit.to_numpy(),low[ix],high[ix])
    for i,s in enumerate(m4.SEEDS):
        f[f"ev_seed_{s}"]=seed_ev[:,i]
    return f


def pick(c, q, cross):
    th=c.thresholds(60,None,(.70,))[.70]
    if not cross:
        idx=_fast_pick(c.waves,th,np.inf,.10,">=",True,"ev_only",c.visible,.30,None)
        return c.pool.rowid.to_numpy(np.int64)[np.asarray(idx,dtype=np.int64)]
    p=c.pool.copy()
    p["Q70"]=np.repeat(np.asarray(th,float),np.diff(c.waves[0]))
    p["obs"]=q.loc[p.rowid,"true_observed"].to_numpy()
    p=p[p.ev_unit.gt(.10)&p.ev_unit.ge(p.Q70.fillna(.1).clip(lower=.1))]
    z=p.drop_duplicates(["decision_at","match_id"]).sort_values(
        ["decision_at","obs","ev_unit","match_id","opportunity_key"],
        ascending=[True,False,False,True,True],kind="stable")
    ids=[];used={};issued=set()
    for (day,at),g in z.groupby(["sales_day","decision_at"],sort=False):
        cap,_=_ratio_capacity(c.visible,day,pd.Timestamp(at).value,.30,None)
        v=g[~g.match_id.isin(issued)].head(max(0,cap-used.get(day,0)))
        used[day]=used.get(day,0)+len(v);issued.update(v.match_id.tolist());ids.extend(v.rowid.tolist())
    return np.array(ids,dtype=np.int64)


def select_shadow(current, bundle, history=None):
    """Supply the complete earlier scored prefix of the same episode, not outcome labels.

    Historical maturity times may be updated only from known-as-of settlement readiness evidence.
    Past 60-day qualification and today's used capacity are reconstructed from all eligible rows,
    not only past picks. A cold episode is valid only when the caller attests its start boundary.
    """
    required=set(SCORE_FIELDS)-{"quote_timestamp","bookmaker"}
    need(not current.empty and required<=set(current) and current.model_recipe_id.eq(bundle.digest).all(),
         "current scorer identity or fields invalid")
    start=current.decision_at.min()
    frames=[current]
    if history is not None and not history.empty:
        need(required<=set(history) and history.model_recipe_id.eq(bundle.digest).all()
             and history.decision_at.lt(start).all(),"history role/order invalid")
        frames.insert(0,history)
    q=pd.concat([x[[c for c in SCORE_FIELDS if c in x]] for x in frames],ignore_index=True)
    need(q.match_id.dtype==np.int64 and not q.duplicated(KEY).any(),"duplicate replay identity")
    clock(q)
    need(np.isfinite(q[["ev_unit","E_U","sigma_seed"]]).all().all()
         and q.sigma_seed.ge(0).all() and q.seed_sigma_available.eq(q.mcat.ne("card")).all()
         and q.loc[q.mcat.eq("card"),"sigma_seed"].eq(0).all(),"bad seed uncertainty contract")
    legal(q[list(_FIVE_P)].to_numpy(np.float64),q.legal_mask)
    q["raw25"]=q.ev_unit-.25*q.sigma_seed
    picks=[]
    for scope in ("all","observed_only"):
        f=q if scope=="all" else q.loc[q.true_observed]
        for arm,var in zip(b.ARMS,("ev_unit","E_U","raw25")):
            frame=f.assign(rowid=f.index.to_numpy(np.int64),ev_unit=f[var])
            ctx=_LiveReplay(frame,ev_floor=.10,water_min=.70)
            ids=pick(ctx,q,arm=="A_EB_X") if not ctx.pool.empty else np.array([],dtype=np.int64)
            z=q.loc[ids].copy()
            need(z.match_id.is_unique and z.ev_unit.gt(.10).all() and z.hk_odds.ge(.70).all(),
                 "selection invariant failure")
            z=z.loc[z.decision_at.ge(start)].assign(arm=arm,pool=scope,score=z.loc[z.decision_at.ge(start),var])
            picks.append(z)
    return pd.concat(picks,ignore_index=True)


def atomic_json(path,obj):
    temp=path.with_name(path.name+"."+uuid4().hex+".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8-sig")
    os.replace(temp,path)


def write_results(out, scored, picks, elapsed):
    out=Path(out);need(not out.exists(),"fresh result directory required")
    out.mkdir(parents=True,exist_ok=False)
    for name,f in (("shadow_scores.parquet",scored),("shadow_picks.parquet",picks)):
        temp=out/(name+".tmp");f.to_parquet(temp,index=False);os.replace(temp,out/name)
    atomic_json(out/"shadow_summary.json",{"release_state":"shadow_only","model_recipe_id":scored.model_recipe_id.iloc[0],
                "rows":len(scored),"fixtures":int(scored.match_id.nunique()),"physical_fits":0,"seconds":elapsed,
                "library":{x:version(x) for x in ("lightgbm","xgboost","numpy","pandas","pyarrow")},
                "counts":picks.groupby(["arm","pool"]).size().rename("n").reset_index().to_dict("records")})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ("package","rows","out"):ap.add_argument("--"+n,type=Path,required=True)
    ap.add_argument("--history",type=Path)
    ap.add_argument("--manifest-sha",required=True)
    ap.add_argument("--rows-sha",required=True,help="independently pinned opportunity snapshot")
    ap.add_argument("--history-sha",help="independently pinned full previously-scored prefix; required with --history")
    ap.add_argument("--cold-episode",action="store_true",help="explicit cold-start attestation")
    a=ap.parse_args();t=time.monotonic()
    need(bool(a.history) != bool(a.cold_episode),"supply complete history or explicitly attest cold episode")
    bundle=b.load(a.package,a.manifest_sha)
    from scripts.v4_sameenv_anchor import sha
    from pyarrow.parquet import ParquetFile
    need(sha(a.rows)==a.rows_sha,"opportunity snapshot digest mismatch")
    cols=[c for c in input_columns(bundle.features) if c in ParquetFile(a.rows).schema.names]
    rows=pd.read_parquet(a.rows,columns=cols)
    scored=score(rows,bundle)
    if a.history:
        need(a.history_sha and sha(a.history)==a.history_sha,"history digest mismatch")
        hcols=[c for c in SCORE_FIELDS if c in ParquetFile(a.history).schema.names]
        history=pd.read_parquet(a.history,columns=hcols)
    else:
        history=None
    picks=select_shadow(scored,bundle,history)
    write_results(a.out,scored,picks,round(time.monotonic()-t,3))
    print(f"[1/1] {len(scored)} opportunities / {len(picks)} shadow selections, zero fits, {time.monotonic()-t:.1f}s",flush=True)


if __name__=="__main__":
    main()

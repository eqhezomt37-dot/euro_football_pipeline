"""Single-candidate V4.2 seal. Dev is independently runnable; no single-freeze substitute."""
from __future__ import annotations
import argparse, hashlib, importlib.metadata as pkg, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scripts import v42_catboost_6w as base, v42_missing_only_6w as miss, v4_clean_rebuild_6w as r
from scripts import v4_sameenv_gc as gc, v4_sameenv_anchor as a

TAG="v42_final_seal"
SCHEMA="v42.final.dev.v1"
SEEDS=[42,2024,7,100,2025]
FAMILIES=base.FAMILIES
SOURCES=("dev","stress")
ENV={"numpy":"2.1.3","pandas":"2.3.3","pyarrow":"23.0.1","lightgbm":"4.6.0","xgboost":"3.4.1","catboost":"1.2.10"}
RECIPE="73122db62d5eb1f3ed7d2f2bd3531a3722a74ca45e4fed34f3cba3e7b96d3e69"
COLS="margin_mean margin_sharpe margin_r3 line_adv tgt_unit_mean r3_unit_min imp_1x2_h_prob imp_1x2_d_prob xm_hcap_cor_dir xm_cor_to_goal xm_half_cor_ratio ev11_rate_edge ev11_r5_edge sos_edge_all xg_edge_all luck_overperf rank_diff_dir euro_race_dir rest_days_dir games_14d_dir fifa_longhaul_dir ref_cards_bayes ref_cards_r5 ref_home_bias_dir ref_fouls_bayes card_ref_inter card_clash_edge ref_mkt_unit new_coach_w5_dir continuity_w_dir live_xi_overlap_dir live_gk_chg_dir live_xi_foul_dir live_xi_cards_dir live_xi_mins_share_dir state_adj_event_edge state_adj_corner_shift ad_event_edge".split()
need=a.need
sha=a.sha
read=a.read
write=r.write
def digest(x):
    return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()
def environment(formal):
    e={k:pkg.version(k) for k in ENV}
    e.update(python=platform.python_version(),system=platform.system(),arch=platform.machine())
    if formal:
        need(e["system"]=="Linux" and e["arch"]=="x86_64" and e["python"]=="3.13.18" and
             all(e[k]==v for k,v in ENV.items()),"HOLD: frozen Linux CPU versions differ: "+str(e))
    return e
def cut(month):
    # Project calendar: UTC kickoff month starts at 00:00 UTC (production registered windows).
    # The 12:00 Asia/Shanghai sales-day boundary is a distinct policy clock.
    return pd.Timestamp(month+"-01",tz="UTC")
def calendar(raw):
    cols=["match_id","season","kickoff_utc","team_played_min","kind","line","mcat","_ready","_decision"]
    return r.old.eligible(pd.read_parquet(raw,columns=cols)).reset_index(drop=True)
def earlier(f,c):
    return f._ready.between(c-pd.DateOffset(months=48),c)&f._decision.lt(c)
def role_file(source,role):
    file=source/role/"rows.parquet";rec=read(source/role/"receipt.json")
    need(rec["schema"]==r.STRICT and rec["role"]==role and not rec["probe"] and
         rec["files"][file.name]==sha(file) and r.source_rows_sha(rec)=={"dev":a.DEV,"stress":a.STRESS}[role],
         "role/SHA mismatch "+role)
    return file
def census(source,missing):
    d=calendar(role_file(source,"dev"))
    need(set(d.season)==r.DEV_SEASONS,"Dev season guard")
    need(sha(missing/"receipt.json")==base.SIDECAR_SHA,"wrong Missing-only")
    receipt=read(missing/"receipt.json");p=missing/miss.feat.FULL
    need(sha(p)==receipt["files"][p.name] and receipt["original_overwrites"]==0,"wrong missing sidecar")
    x=pd.read_parquet(p,columns=["season","match_id","_ready","_decision","mcat"])
    need(set(x.season)<=r.DEV_SEASONS,"Stress in sidecar")
    catalog={}; months=d.kickoff_utc.dt.strftime("%Y-%m")
    for w in r.dual.WINDOWS:
        z=d[d.season.eq(w[:7]) & months.eq(w[-7:])];c=cut(w[-7:])
        need(z.empty or z._decision.ge(c).all(),"window crosses previous cutoff")
        h=d[earlier(d,c) & ~d.match_id.isin(z.match_id)];j=x[earlier(x,c) & ~x.match_id.isin(z.match_id)]
        cnt=[int(h.mcat.isin(head).sum()+j.mcat.isin(head).sum()) for head in miss.HEADS]
        catalog[w]=dict(rows=len(z),matches=z.match_id.nunique(),cutoff=c.isoformat(),phase="dev",
                      train_rows=cnt,planned_fits=30 if len(z) else 0)
    need(len(catalog)==31 and sum(v["planned_fits"] for v in catalog.values())==840,"31-calendar / 28-active contract")
    p=role_file(source,"stress");s=calendar(p)
    need(set(s.season)=={"2026-27"},"stress season mismatch")
    fields={f.name:pq.read_schema(f).names for f in p.parent.glob("*.parquet")}
    facts=pd.read_parquet(p,columns=["label_available_at","kickoff_utc"])
    floor_eq=facts.label_available_at.eq(facts.kickoff_utc+pd.Timedelta(minutes=150)).sum()
    # The named inputs contain no versioned settlement/end ledger or signed retrospective as-of archive.
    # Never infer September eligibility solely from an empty August: prior matured Dev and EB must be signed too.
    sm={}
    for ym in pd.period_range("2026-08","2027-01",freq="M").astype(str):
        c=cut(ym);z=s[s.kickoff_utc.dt.strftime("%Y-%m")==ym]
        previous=s[s._decision.lt(c) & s._ready.le(c)]
        sm[ym]=dict(rows=len(z),matches=z.match_id.nunique(),cutoff=c.isoformat(),
                    eligible_preceding_stress_rows=len(previous),admitted_fits=0,
                    status="HOLD_NO_VERSIONED_MATURITY_AND_OOF" if len(z) else "NO_ELIGIBLE_ROWS",
                    nominal_if_verified=30 if len(z) else 0)
    return dict(schema=SCHEMA,dev_source=a.DEV,stress_source=a.STRESS,missing_receipt=base.SIDECAR_SHA,
                sidecar_data=receipt["files"][miss.feat.FULL],columns=COLS,
                seeds=SEEDS,prior=r.THEORY,recipe=RECIPE,dev=catalog,stress=sm,dev_fits=840,stress_fits=0,
                maturity=dict(total=len(facts),only_150m_floor=int(floor_eq),
                    evidence_columns={k:[n for n in v if n in ("actual_end_at","label_available_at","first_available_at",
                        "revision_available_at","result_version","maturity_source_id","archive_fetched_at")] for k,v in fields.items()},
                    reason="No independent actual completion, as-of label revision or dated OOF archive in signed inputs. No formal stress score or training."),
                phase2_preregistered=False)
def verified_plan(path):
    d=read(path);need(read(path.with_suffix(".signed.json"))["sha256"]==sha(path),"altered plan")
    need(d["schema"]==SCHEMA and d["dev_source"]==a.DEV and d["missing_receipt"]==base.SIDECAR_SHA and d["seeds"]==SEEDS and
         d["columns"]==COLS and d["recipe"]==RECIPE and d["stress_fits"]==0 and
         len(d["dev"])==31 and sum(x["planned_fits"] for x in d["dev"].values())==840,"wrong registered recipe")
    return d
def source_fold(w,doc):
    spec=doc["dev"][w];need(spec["phase"]=="dev" and spec["planned_fits"]==30,"not an active Dev month")
    dev=r.STATE["dev"];need(set(dev.season)==r.DEV_SEASONS,"counterfactual season in Dev")
    c,z=r.target_window(dev,w,None);need(c==pd.Timestamp(spec["cutoff"]) and len(z)==spec["rows"],"wrong scope or target count")
    z=z.reset_index(drop=True);z["window_id"],z["partition"]=w,"evaluation";a.keycheck(z)
    rows=[];keys=[];extra=miss.STATE["extra"]
    for head,n in zip(miss.HEADS,spec["train_rows"]):
        strict=r.split_history(dev,c,48,head);new=extra[earlier(extra,c)&extra.mcat.isin(head)&~extra.match_id.isin(z.match_id)]
        frame=miss.feat.verify_appended(strict,new).sort_values(r.EXTRA_KEY,kind="stable").reset_index(drop=True)
        need(len(frame)==n and not frame.match_id.isin(z.match_id).any() and frame._ready.le(c).all() and
             frame._decision.lt(c).all() and not frame.season.eq("2026-27").any(),"fold leakage or row support changed")
        rows.append(frame);keys.append(gc.digest_rows(frame,r.EXTRA_KEY))
    fold=dict(**spec,train_key_sha=keys,overwrites=0)
    return z,rows,fold
def run(w,doc,out,smoke=False):
    need(w in doc["dev"],"no stress fit without a separately bound versioned as-of plan")
    cols=r.columns(base.smooth.ARM,r.STATE["dev"].columns);need(cols==COLS and r.tree_config.semantic(r.STATE["cfg"])==RECIPE,"feature/model recipe drift")
    env=environment(not smoke);z,train,fold=source_fold(w,doc);seeds=[42] if smoke else list(SEEDS)
    proof=dict(schema=SCHEMA,window=w,source=a.DEV,stress_sha=None,fold=fold,missing_receipt=base.SIDECAR_SHA,
               plan_sha=digest(doc["dev"]),seeds=seeds,rounds=2 if smoke else 400,smoke=smoke,
               physical_fits=6*len(seeds),columns=cols,scenarios=base.SCEN,priors=dict.fromkeys(FAMILIES,r.THEORY),
               trainer_code=r.dual.code_sha(base.__file__),seal_code=r.dual.code_sha(__file__),
               recipe_sha=RECIPE,val_sha=gc.digest_rows(z,a.K),environment=env)
    return base.train_prepared(z,train,out,proof,TAG)
def main():
    p=argparse.ArgumentParser(description=__doc__);q=p.add_subparsers(dest="act",required=True)
    c=q.add_parser("plan")
    for k in ("source","missing","out"):c.add_argument("--"+k,type=Path,required=True)
    s=q.add_parser("smoke")
    for k in ("source","missing","close","plan","out"):s.add_argument("--"+k,type=Path,required=True)
    s.add_argument("--window",default="2023-24_2023-11")
    x=p.parse_args()
    if x.act=="plan":
        need(not x.out.exists(),"fresh plan path required");d=census(x.source,x.missing);write(x.out,d)
        write(x.out.with_suffix(".signed.json"),dict(sha256=sha(x.out)));print("28 Dev / 840; stress:",d["stress"])
    else:
        d=verified_plan(x.plan);base.init(x.source,x.close,x.missing);run(x.window,d,x.out,True)
if __name__=="__main__":main()

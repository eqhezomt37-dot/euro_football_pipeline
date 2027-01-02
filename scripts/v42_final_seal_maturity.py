"""Evidence-only rebind check for a *future* separately supplied dated history. Never enables a fit."""
from pathlib import Path
import numpy as np
import pandas as pd
from scripts.v42_final_seal import need,cut,sha,read

KEY=["match_id","market_key","side"]
def utc(x):
    return pd.to_datetime(x,utc=True,format="mixed",errors="raise")
def monthly_evidence(played,versions,prior,c,*,role):
    """Require complete, source-identified histories; choose last version visible by cutoff, not final table values.
    No current-month labels. An absent older eligible row is not license to cherry-pick easy history.
    Use date of model availability as well as date of issuing a past prediction."""
    need(role=="isolated_stress_month","cannot use a stress source during development")
    c=pd.Timestamp(c);need(c.tz is not None and c==cut(c.strftime("%Y-%m")),"unsigned month cutoff")
    required=[*KEY,"kickoff_utc","actual_end_at","first_available_at","revision_available_at","maturity_source_id","label_version","unit"]
    need(set(required)<=set(versions) and set(KEY+["kickoff_utc"])<=set(played),"incomplete event/version ledger")
    need(not played.duplicated(KEY).any() and played.match_id.dtype==np.dtype("int64"),"invalid expected key grid")
    z=versions.copy()
    for k in required:need(z[k].notna().all(),"null evidence: "+k)
    for k in ("actual_end_at","first_available_at","revision_available_at","kickoff_utc"):z[k]=utc(z[k])
    need(z.unit.isin([-1,-.5,0,.5,1]).all() and z.maturity_source_id.astype(str).str.strip().ne('').all() and
         z.actual_end_at.gt(z.kickoff_utc).all() and z.first_available_at.ge(z.actual_end_at).all() and
         z.revision_available_at.ge(z.first_available_at).all() and not z.duplicated(KEY+["revision_available_at"]).any(),"invalid temporal/source identity")
    expected=played[utc(played.kickoff_utc).lt(c)].copy()
    z=z.merge(expected[KEY+["kickoff_utc"]],on=KEY,validate="many_to_one",suffixes=("","_expected"))
    need(z.kickoff_utc.eq(utc(z.kickoff_utc_expected)).all() and
         pd.MultiIndex.from_frame(expected[KEY]).isin(pd.MultiIndex.from_frame(z[KEY])).all(),"missing or mismatched historical fact")
    z["mature_at"]=pd.concat([z.kickoff_utc+pd.Timedelta(minutes=150),z.actual_end_at,z.first_available_at,z.revision_available_at],axis=1).max(axis=1)
    mature=z[z.mature_at.le(c)].sort_values("revision_available_at",kind="stable").drop_duplicates(KEY,keep="last")
    o=prior.copy();need(set(KEY+["predicted_at","prediction_archived_at","model_cutoff","prediction_run_sha","window_id"])<=set(o),"no archived OOF history")
    if len(o):
        need(not o[KEY+["predicted_at","prediction_archived_at","model_cutoff","prediction_run_sha"]].isna().any().any() and
             o.prediction_run_sha.astype(str).str.fullmatch("[0-9a-f]{64}").all(),"untraceable previous predictions")
        for k in ("predicted_at","prediction_archived_at","model_cutoff"):o[k]=utc(o[k])
        need((o.model_cutoff<=o.predicted_at).all() and (o.predicted_at<=o.prediction_archived_at).all(),"retrospective OOF timestamps")
    past=o[o.prediction_archived_at.lt(c) & o.predicted_at.lt(c) & o.window_id.astype(str).str[-7:].lt(c.strftime("%Y-%m"))].copy()
    need(not past.duplicated(KEY).any(),"duplicate archived prior for opportunity")
    eb=past.merge(mature[KEY+["kickoff_utc","mature_at","unit"]],on=KEY,validate="one_to_one")
    need(eb.predicted_at.le(eb.kickoff_utc-pd.Timedelta(minutes=20)).all(),"OOF predictions postdate T-20")
    return mature,eb
def inspected_sidecar(root,expected_sha):
    # A future binder must obtain the receipt SHA from an independent authorized source.
    receipt=root/"asof.receipt.json";need(sha(receipt)==expected_sha,"untrusted versioned history receipt")
    rec=read(receipt);need(rec.get("role")=="isolated_stress_month" and rec.get("production_cutoff_timezone") and
        rec.get("asof_complete") is True and set(rec["files"])=={"eligible.parquet","versions.parquet","oof.parquet"},"missing scope/provenance")
    need(all(sha(root/n)==h for n,h in rec["files"].items()),"signed evidence changed")
    return monthly_evidence(*(pd.read_parquet(root/n) for n in ("eligible.parquet","versions.parquet","oof.parquet")),
        pd.Timestamp(rec["cutoff"]),role=rec["role"])

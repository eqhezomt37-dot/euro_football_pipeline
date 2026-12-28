"""Phase 1B: immutable 31 Dev windows, old receipt verification and 0-fit admission."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import v34_phase1a_train as t
from scripts import v34_phase1a_d_native as native
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUT = t.ROOT / "artifacts/v4_phase1b_live31w"
DATA = Path(r"D:\euro_football_pipeline")
OLD = Path(r"D:\euro_football_phase1a_live6w\artifacts\v4_phase1a_live6w")
REFERENCE = Path(r"D:\euro_football_pipeline_v34_h2h")
BASE = "03da40c1e955fd005f347dde448febabdc274cf4"
ARMS = {"L-JJ","L-JT","L-TT-H","L-TT-S","D-Live"}
GROUPS = {"D":{"D-Live"}, "J":{"L-JJ","L-JT"}, "TT-H":{"L-TT-H"}, "TT-S":{"L-TT-S"}}
WINDOWS = tuple(f"{y}-{str(y+1)[-2:]}_{m:%Y-%m}" for y in (2023,2024,2025)
                for m in pd.date_range(f"{y}-08-01", f"{y+1}-{'06' if y==2023 else '05'}-01", freq="MS"))
PENDING = tuple(w for w in WINDOWS if w not in t.WINDOWS)
J_PATH = "model/artifacts/datasets/big5_v32_dataset.parquet"
T_PATH = "artifacts/m3_t2_poc/live_t20_strict_rebuilt_4season.parquet"
J_RAW = "research/experiments/EXP-V33-ODDS-SHIFT/raw_oof_j1/J1_CLOSING_on_CLOSING"
RECEIPT = "preflight_31w_receipt.json"


def read(p):
    return json.loads(p.read_text("utf-8-sig"))


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False,
                                     separators=(",",":")).encode()).hexdigest()


def verify_window(directory, w, phase1b_contract=None):
    """Require all four independent byte receipts, five-arm aggregate and one generation."""
    rec=read(directory/"train_receipt.json")
    t.check(rec.get("window_id")==w and rec.get("status")=="PASS"
            and rec.get("logical_train_windows_started")==rec.get("logical_train_windows_done")==3
            and set(rec["rows_by_arm"])==ARMS and all(v>0 for v in rec["rows_by_arm"].values()),f"{w}: bad train receipt")
    identity=None; group_sha={}; counts={}; physical=0
    for g,names in GROUPS.items():
        path,meta,claim=t.arm_paths(directory,g)
        doc=read(meta); ident=doc["identity"]
        t.check(doc.get("status")=="PASS" and doc.get("label")==g and ident.get("window_id")==w
                and ident== (identity if identity is not None else ident),f"{w}/{g}: arm identity")
        if phase1b_contract is not None:
            t.check(ident.get("phase1b_contract")==phase1b_contract,f"{w}: Phase1B generation changed")
        identity=ident; digest=t.sha_file(path)
        t.check(digest==doc["sha256"] and doc["row_count"]==pq.ParquetFile(path).metadata.num_rows
                and set(doc["rows_by_arm"])==names and sum(doc["rows_by_arm"].values())==doc["row_count"],f"{w}/{g}: bytes/rows")
        t.check((g=="D" and not claim.exists() and doc["physical_group_fits"]==0) or
                (g!="D" and read(claim)==dict(label=g,identity=ident,budget_cost=1,pid=read(claim)["pid"])
                 and doc["physical_group_fits"]>0),f"{w}/{g}: budget claim")
        if g=="J":
            layers=doc["J1_layers"]
            t.check(set(layers)=={f"L{i}" for i in range(1,7)} and layers==rec["J1_layers"] and
                    all(v["basis"]=="independent_raw" and 0<=v["max_abs_diff"]<=1e-6 for v in layers.values()),f"{w}: J1 A/A")
        physical+=doc["physical_group_fits"]; counts.update(doc["rows_by_arm"]); group_sha[g]=digest
    a=directory/"predictions.parquet"; ar=t.sha_file(a)
    t.check(ar==rec["prediction_sha256"] and counts==rec["rows_by_arm"] and
            sum(counts.values())==pq.ParquetFile(a).metadata.num_rows and physical==rec["physical_group_fits"],f"{w}: aggregate/receipt")
    return dict(train_receipt_sha256=t.sha_file(directory/"train_receipt.json"),group_sha256=group_sha,
                aggregate_sha256=ar,rows_by_arm=counts,frozen_j1=identity["frozen_j1_identity"],
                runner_sha=identity["runner_sha"],recipe_sha=identity["recipe_sha"],source_sha=identity["source_sha"],
                physical_group_fits=physical,wall_seconds=rec["wall_seconds"],peak_rss_mib=rec["peak_rss_mib"])


def cutoff_counts(frame,j,d):
    def eligible(c):
        return (frame["_ko"]<c) & (frame["_ready"]<=c)
    a,b=eligible(j),eligible(d); different=a^b
    return {"j_cut_rows":int(a.sum()),"d_cut_rows":int(b.sum()),"mature_row_xor":int(different.sum()),
            "mature_fixture_xor":int(frame.loc[different,"match_id"].nunique())}


def joint_gate(j, d, first_decision, cohorts):
    # Do not move J1's archived cutoff. A *known-equivalent* earlier reconstruction is
    # admissible only when eligibility is identical row-by-row on BOTH input clocks.
    t.check(not any(v["mature_row_xor"] for v in cohorts.values()), "cutoffs have different mature row identities")
    if j <= first_decision:
        return j, "original_j1"
    early=min(j,d)
    t.check(early <= first_decision, "no manifest cutoff legal before first T-20 decision")
    return early, "earlier_equal_cohort_reconstruction_not_historical_execution"


def exceptional_replay_probe(root,w,metadata,cut):
    """Run the worker's exact real-input preparation, never its estimator or selector."""
    store=t.RawOOFStore(root/"research/experiments/EXP-V33-ODDS-SHIFT/raw_oof_j1")
    j=store.load_window_raw("J1_CLOSING_on_CLOSING",w)
    meta={**metadata,"train_cutoff_utc":cut.isoformat()}
    result={}
    for name,f,clock in (("J",J_PATH,t.J1),("T",T_PATH,t.T20)):
        tr,va,head,tail,actual=t.load_source(root/f,clock,meta,w,j if name=="J" else None)
        result[name]=dict(train_rows=len(tr),valid_rows=len(va),head_rows=len(head),tail_rows=len(tail),
                          actual_cutoff_utc=actual.isoformat())
        if name=="T": result["D_rows"]=len(t.d_pred(va,w,root))
        del tr,va,head,tail
    return result


def preflight(root, old, out, *, receipt_name=RECEIPT):
    t.check(t.ROOT.resolve()!=root.resolve() and len(WINDOWS)==31 and len(PENDING)==25,"workspace/manifest")
    out.mkdir(parents=True,exist_ok=True)
    r=dict(status="BLOCKED",fit_count=0,scope="Dev evaluation 2023-24/24-25/25-26; 22-23 only historical training",
           source_baseline=BASE,windows=list(WINDOWS),accepted_windows=list(t.WINDOWS),pending_windows=list(PENDING),
           logical_training_groups=75,workers_default=4,records={},reused={},errors=[])
    dest=out/receipt_name
    try:
        # read_pool performs season-only physical-prefix inspection before any candidate/label materialization.
        pools={tag:t.read_pool(root/name,clock) for tag,name,clock in (("J",J_PATH,t.J1),("T",T_PATH,t.T20))}
        r["schema"]={k:{"count":len(a),"feature_count":len(t.F),"match_id":str(a.match_id.dtype),
                         "features":list(t.F),"table_dev_signature":t.dev_frames_sha(a),
                         "seasons_materialized":sorted(a.season.unique().tolist())} for k,a in pools.items()}
        for a in pools.values():
            a["_ko"]=t.utc(a.kickoff_utc)
            a["_month"]=a._ko.dt.strftime("%Y-%m")
        cols=list(dict.fromkeys([*native.KEY,*native.META,*t.PROBS,"ev_unit","window_cutoff_utc"]))
        heads=[t.restrict_dev(root/f,cols) for f in t.D_FILES]
        combined=native.combine(*heads)
        t.check(set(combined.window_id)==set(WINDOWS),"D-Live roster differs from 31 registered windows")
        t.check(all(pq.ParquetFile(root/name).metadata.num_rows==len(f) for name,f in zip(t.D_FILES,heads)), "mixed D source; no full-byte hash")
        r["d_sources"]={f:t.sha_file(root/f) for f in t.D_FILES}
        js=(root/J_PATH).stat()
        r["j_source_stat"]=[js.st_size,js.st_mtime_ns]
        r["t_source_sha256"]=t.sha_file(root/T_PATH) if not set(pq.read_table(root/T_PATH,columns=["season"]).column(0).unique().to_pylist())-set(t.DEV) else None
        t.check(r["t_source_sha256"] is not None,"mixed strict data cannot be file-hashed")
        for w in WINDOWS:
            info=r["records"][w]={"errors":[]}
            try:
                month=w.split("_")[1]; season=w.split("_")[0]
                folder=root/J_RAW/w; meta=read(folder/"metadata.json")
                t.check(meta["window_id"]==w and meta["schema_ver"]==2,"frozen J1 identity")
                info["j1_frozen_hashes"]={k:t.sha_file(folder/(k+".parquet")) for k in ("valid_raw","cal_tail_raw")}
                t.check(all(meta[k+"_sha256"]==v for k,v in info["j1_frozen_hashes"].items()),"frozen J1 SHA")
                j=pd.Timestamp(meta["train_cutoff_utc"]); cuts=[t.utc(f.loc[f.window_id.eq(w),"window_cutoff_utc"]).unique() for f in heads]
                t.check(len(cuts[0])==len(cuts[1])==1 and cuts[0][0]==cuts[1][0],"missing/divergent D head cutoff")
                d=cuts[0][0]; info.update(j1_cutoff=j.isoformat(),d_cutoff=d.isoformat(),same_cutoff=(j==d),
                                           cutoff_seconds=float((j-d).total_seconds()))
                vj,vt=[x.loc[x._month.eq(month)&x.season.eq(season)] for x in pools.values()]
                jkeys=["match_id","pair_id","side_tag"]; fr=pd.read_parquet(folder/"valid_raw.parquet",columns=jkeys)
                jj=vj.loc[vj.match_id.isin(fr.match_id),jkeys]
                pd.testing.assert_frame_equal(jj.reset_index(drop=True),fr.reset_index(drop=True),check_exact=True)
                info.update(j1_rows=len(fr),j1_current_inventory=len(vj),j1_rows_outside_frozen_roster=len(vj)-len(jj),
                            j1_fixtures=int(fr.match_id.nunique()),t20_rows=len(vt),t20_fixtures=int(vt.match_id.nunique()),
                            t20_price_origin={str(k):int(v) for k,v in vt.price_origin.value_counts().items()})
                dv=combined.loc[combined.window_id.eq(w)]
                fields=[*native.KEY,"season","price_origin","hk_odds","unit"]
                lhs,rhs=(x[fields].set_index(native.KEY,verify_integrity=True).sort_index() for x in (vt,dv))
                pd.testing.assert_frame_equal(lhs,rhs,check_dtype=False,check_exact=True)
                t.check(t.utc(dv.decision_at).eq(t.utc(dv.kickoff_utc)-pd.Timedelta(minutes=20)).all(),"D clock mismatch")
                info["maturity"]={k:cutoff_counts(a,j,d) for k,a in pools.items()}
                info["frozen_train_rows"]=meta["fit_count"]
                if info["maturity"]["J"]["j_cut_rows"]!=meta["fit_count"]: info["errors"].append("J1 frozen prefix row mismatch")
                if any(v["mature_row_xor"] for v in info["maturity"].values()): info["errors"].append("non-equivalent mature cohorts at J1 and D cutoffs")
                t.check(len(vt) and len(jj), "empty J1 or T20 validation")
                first=vt._when.min(); effective,rule=joint_gate(j,d,first,info["maturity"])
                info.update(first_t20_decision_utc=first.isoformat(), effective_fit_cutoff=effective.isoformat(),
                            cutoff_rule=rule, before_j_cut_rows=int((vt._when<j).sum()),
                            before_j_cut_fixtures=int(vt.loc[vt._when<j,"match_id"].nunique()))
                for name,a in pools.items():
                    use=(a._ko<effective)&(a._ready<=effective)
                    latest=a.loc[use,"_ready"].max()
                    info["maturity"][name]["latest_train_ready_utc"]=latest.isoformat()
                    t.check(latest<effective and effective<=first, "train readiness or cutoff after legal decision")
                if rule!="original_j1":
                    info["actual_zero_fit_input_probe"]=exceptional_replay_probe(root,w,meta,effective)
                if w in t.WINDOWS:
                    proof=verify_window(old/w,w)
                    t.check(proof["rows_by_arm"]=={k:len(jj) if k=="L-JJ" else len(vt) for k in ARMS} and
                        all(proof["frozen_j1"][k+"_sha256"]==v for k,v in info["j1_frozen_hashes"].items()) and
                        proof["recipe_sha"]==hashlib.sha256(repr(t.SPEC).encode()).hexdigest() and
                        all(proof["source_sha"][str(Path(k))]==v for k,v in {**r["d_sources"],T_PATH:r["t_source_sha256"]}.items()),
                        "accepted artifacts do not correspond to current inputs")
                    ja=pools["J"]; jc=[k for k in ja if k not in ("_ko","_month")]
                    a=ja.loc[(ja._ko<j)&(ja._ready<=j),jc].reset_index(drop=True)
                    b=vj.loc[vj.match_id.isin(fr.match_id),jc].reset_index(drop=True)
                    current_j_sha=t.dev_frames_sha(a,b)
                    t.check(current_j_sha==proof["source_sha"][str(Path(J_PATH))+"#DevProjected"],
                            "accepted J1 Dev features/values/order changed")
                    info["current_j1_dev_projected_sha256"]=current_j_sha
                    del a,b
                    r["reused"][w]=proof
            except Exception as exc:
                info["errors"].append(f"{type(exc).__name__}: {exc}")
            if info["errors"]: r["errors"].append(w+": "+"; ".join(info["errors"]))
            print(f"[{len(r['records'])}/31] {w} "+("; ".join(info["errors"]) or "PASS"),flush=True)
        t.check(not r["errors"] and len(r["reused"])==6 and len(r["records"])==31,"at least one required window failed its gate")
        r["status"]="PASS"
        r["contract_sha256"]=fingerprint(r)
        return r
    except Exception as exc:
        r["errors"].append(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        t.json_write(dest,r)

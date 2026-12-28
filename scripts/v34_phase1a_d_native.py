"""31-window frozen DUAL_eq P19 research replay; slice six windows only after replay."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

# Import the Phase 1A thread guards before NumPy.
from scripts.v34_phase1a_train import (
    D_FILES, PROBS, UNIT, WINDOWS, OUT, ROOT, restrict_dev, utc, check, json_write,
)

import numpy as np
import pandas as pd
import psutil

from products.policy import select_v4_online
from products.settlement import settlement_pnl

KEY = ["match_id", "market_key", "side_tag", "line", "is_half", "is_star"]
META = ["season", "league", "market", "kind", "mcat", "price_origin", "hk_odds", "unit", "kickoff_utc",
        "label_available_at", "decision_at", "window_id", "legal_mask"]
R5 = "research/experiments/EXP-V4-PRED-ARCH/receipts/stage4_champion_attrib/r5_mirror.csv"


def combine(b, c):
    """Exact complete directional-key join; frozen EV bits as in S4 original, probabilities validate."""
    for df in (b, c):
        check(df.match_id.dtype == np.dtype("int64") and df.season.isin(["2023-24","2024-25","2025-26"]).all(),
              "D inputs require int64 IDs and 31 Dev windows")
        check(not df[KEY].isna().any().any(), "null D directional identity")
    b = b.set_index(KEY, verify_integrity=True)
    c = c.set_index(KEY, verify_integrity=True)
    check(b.index.symmetric_difference(c.index).empty, "D head keys mismatch")
    c = c.reindex(b.index)
    for col in META:
        check(np.array_equal(b[col].to_numpy(), c[col].to_numpy()), f"D head {col} mismatch")
    for df in (b,c):
        p = df[PROBS].to_numpy(dtype="float64")
        mask = df.legal_mask.to_numpy(dtype="int64")
        legal = (mask[:,None] & (1 << np.arange(5))) != 0
        check((mask>0).all() and (mask<32).all() and np.isfinite(p).all() and (p>=0).all()
              and np.allclose(p.sum(axis=1),1,rtol=0,atol=1e-8) and (p[~legal]==0).all()
              and df.unit.isin(UNIT).all() and legal[np.arange(len(p)),np.searchsorted(UNIT,df.unit)].all(),
              "illegal probabilities or settlement outside support")
        check(np.allclose(p@UNIT,df.ev_unit,atol=1e-8,rtol=0),"stored EV is not the P5 first moment")
    x = b.reset_index()[KEY+META].copy()
    # S4 and S5B originally replayed frozen mean EV, without reprojecting to floating point.
    x["ev_unit"]=(b.ev_unit.to_numpy()+c.ev_unit.to_numpy())*.5
    x[PROBS]=(b[PROBS].to_numpy()+c[PROBS].to_numpy())*.5
    return x


def replay(x):
    c = x.copy()
    check(len(c)>0 and c.window_id.nunique()==31 and len(c)==184534 and set(WINDOWS)<=set(c.window_id),
          "not the entire frozen 31-window universe")
    for k in ("kickoff_utc","decision_at","label_available_at"):
        c[k]=utc(c[k]).astype("datetime64[ns, UTC]")
        check(c[k].notna().all(), f"missing {k}")
    check(c.decision_at.eq(c.kickoff_utc-pd.Timedelta(minutes=20)).all(),"strict T−20 anchor mismatch")
    c["eligible"]=c.legal_mask.gt(0)
    c["opportunity_key"]=(c.market_key.astype(str)+"|"+c.kind.astype(str)+"|"+c.side_tag.astype(str)+"|"
                        +c.line.astype(float).astype(str)+"|"+c.is_star.astype(str))
    c["model_id"]="dual_eq"
    c["sales_day"]=(c.kickoff_utc-pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
    chosen,meta=select_v4_online(c,mode="live_wave",cap=5,hard_cap=5,ev_min=.02,
         q25_mode="prior_positive_ev_q25",q_quantile=.25,history_maturity="mature_only",
         history_scope="expanding",history_unit="wave_fixture_best",history_ev_floor=.02,
         history_water_min=.60,exec_water_min=.60,model_id="dual_eq",warmup_action="ev_only")
    check(not chosen.match_id.duplicated().any(), "D native selected fixture twice")
    chosen["pure_unit"]=chosen.unit
    chosen["pnl_w"]=settlement_pnl(chosen.pure_unit,chosen.hk_odds)
    chosen["policy_sales_day"]=chosen.sales_day
    # Shared comparison sale-day uses kickoff as in Phase 1A; preserve actual decision-day of P19 beside it.
    chosen["sales_day"]=(chosen.kickoff_utc-pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
    chosen["policy"]="P19_research_only"
    return chosen,meta


def summary(x):
    return {"picks":len(x),"pure_unit":float(x.pure_unit.sum()),"pnl_w":float(x.pnl_w.sum()),
            "unbeaten_rate":float(x.pure_unit.ge(0).mean()) if len(x) else None}


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def run(data_root, reference_root, *, windows=WINDOWS, out=None):
    out = OUT if out is None else out
    start = time.perf_counter()
    proc=psutil.Process()
    if os.name=="nt":
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    check(ROOT.resolve()!=data_root.resolve() and ROOT.resolve()!=reference_root.resolve(),"read sources outside isolated tree")
    b,c=[restrict_dev(data_root/f,KEY+META+PROBS+["ev_unit"]) for f in D_FILES]
    print("Paired source OOF loaded; checking full 31-window identities/probabilities",flush=True)
    x=combine(b,c)
    del b,c
    picks,meta=replay(x)
    r5=pd.read_csv(reference_root/R5,encoding="utf-8-sig")
    ref=r5.loc[r5.clock.eq("T20")&r5.model.eq("DUAL_eq")&r5.variant.eq("original")]
    check(len(ref)==1,"missing independent S4 anchor")
    full=summary(picks)
    check(full["picks"]==int(ref.picks.iloc[0]) and
          np.isclose(full["pure_unit"],float(ref.unit.iloc[0]),rtol=0,atol=1e-10) and
          np.isclose(full["pnl_w"],float(ref.water.iloc[0]),rtol=0,atol=1e-10) and
          np.isclose(full["unbeaten_rate"],float(ref.unbeaten.iloc[0]),rtol=0,atol=1e-10),
          f"P19 31-window anchor mismatch (not a valid six-window slice): {full}")
    six=picks.loc[picks.window_id.isin(windows)].copy()
    # Keep only key, verified settlement/price/time, selected flags and policy identity for evaluator join.
    output=out/"d_native_selected.parquet"
    out.mkdir(parents=True,exist_ok=True)
    columns=["window_id",*KEY,"price_origin","league","market","decision_at","kickoff_utc",
             "policy_sales_day","sales_day","pure_unit","pnl_w","hk_odds","ev_unit","policy"]
    tmp=output.with_suffix(".tmp")
    six[columns].to_parquet(tmp,index=False,compression="zstd")
    tmp.replace(output)
    result={"status":"PASS","purpose":"research replay, not production or Champion promotion","new_fits":0,
            "source_files":{f:sha(data_root/f) for f in D_FILES},"reference_sha256":sha(reference_root/R5),
            "policy_source_sha256":sha(ROOT/"products/policy.py"),"full_oof_rows":len(x),
            "full_windows":int(x.window_id.nunique()),"full_oof_fixtures":int(x.match_id.nunique()),
            "full_summary":full,"six_summary":summary(six),"six_windows":{w:summary(six.loc[six.window_id.eq(w)]) for w in WINDOWS},
            "wave_receipts":len(meta["waves"]),"sha256":sha(output),"path":str(output),
            "wall_seconds":time.perf_counter()-start,"peak_rss_mib":getattr(proc.memory_info(),"peak_wset",0)/2**20}
    if tuple(windows) != WINDOWS:
        result.pop("six_windows"); result["selected_summary"]=result.pop("six_summary")
        result["selected_windows"]={w:summary(six.loc[six.window_id.eq(w)]) for w in windows}
    json_write(out/"d_native_receipt.json",result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root",required=True,type=Path)
    parser.add_argument("--reference-root",required=True,type=Path)
    args=parser.parse_args()
    run(args.data_root,args.reference_root)

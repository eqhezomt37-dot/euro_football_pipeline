"""Score only formal paired GC predictions with unchanged card probabilities and fixed selection policy."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scripts import v4_clean_rebuild_6w as r
from scripts.v4_sameenv_jobs import ARMS, SEEDS, need, windows

def packet(cells, arm, win):
    folder=cells/arm/win; src=folder/"predictions.parquet"
    rec=json.loads((folder/"pair.receipt.json").read_bytes())
    need(rec["schema"]=="sameenv.gc-pair.v1" and rec["arm"]==arm and rec["window"]==win
         and rec["seeds"]==list(SEEDS) and rec["smoke"] is False and
         r.sha(src)==rec["files"]["predictions.parquet"],"unsealed, smoke or wrong formal packet")
    q=pd.read_parquet(src)
    need(q.partition.eq("evaluation").all() and q.window_id.eq(win).all() and q.match_id.dtype==np.int64, "invalid eval packet")
    return q

def same_rows(a,b):
    columns=list(dict.fromkeys([*r.KEY,"opportunity_key","window_id","partition","unit","base_hk","mcat","quote_price_kind","fixture_uses_close_proxy","price_origin","decision_at","kickoff_utc"]))
    need(not a.duplicated(r.KEY).any() and a[columns].reset_index(drop=True).equals(b[columns].reset_index(drop=True)), "unpaired evaluation contracts")
    mask=a.mcat.eq("card")
    pc=["base_"+c for c in r.P]
    need(np.array_equal(a.loc[mask,pc].to_numpy(dtype="<f8").view("<u8"),
                        b.loc[mask,pc].to_numpy(dtype="<f8").view("<u8")), "card drift")
    return mask

def score(cells, source, out):
    wins=windows(source)
    need(not out.exists(),"fresh score directory required")
    frames={arm:{} for arm in ARMS}; briers=[]
    for w in wins:
        a,b=(packet(cells,arm,w).sort_values(r.KEY,kind="stable").reset_index(drop=True) for arm in ARMS)
        same_rows(a,b); mask=a.mcat.eq("corner") & r.is_true_observed(a)
        need(mask.any(),"missing true-corner cohort")
        for arm,q in zip(ARMS,(a,b)):
            # Evaluation is identical for both arms and includes the official mirrored five-state projection.
            p=q[["base_"+c for c in r.P]].to_numpy()
            projected=r.gates.replay_frame(q.assign(hk_odds=q.base_hk),p)
            need(projected.index.equals(q.index) and np.array_equal(projected.match_id.to_numpy(),q.match_id.to_numpy())
                 and np.array_equal(projected.opportunity_key.to_numpy(),q.opportunity_key.to_numpy()), "row remap in mirror")
            y=q.loc[mask,"unit"].to_numpy()
            truth=(y[:,None]==np.array(r.U)[None,:]).astype(float);need(np.all(truth.sum(1)==1),"unknown settlement")
            residual=(projected.loc[mask,r.P].to_numpy()-truth)**2
            briers.append(dict(arm=arm,window=w,season=q.season.iloc[0],cases=len(y),matches=q.loc[mask,"match_id"].nunique(),sum_brier=float(residual.sum()),mean_brier=float(residual.sum(1).mean())))
            frames[arm][w]=q
    all15=[];obs6=[];picks=[];stress=[]
    for arm,parts in frames.items():
        by_scope={"all":[],"observed_only":[]}; weeksets={k:set() for k in by_scope}
        for ws,q in r.replay_batches(list(parts.items()),True):
            bets=r.policy_packet(q,include_history=False)
            for pool,s in bets.items():
                by_scope[pool].append(s)
                picks.append(s.assign(arm=arm,pool=pool)[["arm","pool","season","sales_day",*r.KEY,"unit","pnl_w"]])
                if ws!=("freeze",):
                    z=q if pool=="all" else q[r.is_true_observed(q)]
                    weeksets[pool].update(pd.to_datetime(z.sales_day).dt.to_period("W-SUN").unique())
        for pool,bs in by_scope.items():
            s=pd.concat(bs,ignore_index=True)
            dev=s.loc[~s.season.eq("2026-27")]; pressure=s.loc[s.season.eq("2026-27")]
            st=r.policy.stats(pressure)
            exposure=f"{st['n']}单 · {100*st['unb']:.2f}% · {st['pure']:+g}U / {st['w']:+.2f}W" if st["n"] else "0单"
            row=r.guard.row15(arm,dev,len(weeksets[pool]),exposure)
            if pool=="all":all15.append(row)
            else:obs6.append(dict(zip(r.report.OBS,[arm,len(dev),row["不败率"],row["纯 unit"],row["实水 PnL"],row["实际 ROI"]])))
            stress.append(dict(arm=arm,pool=pool,season="2026-27",**st))
    out.mkdir(parents=True)
    for name,df in (("all15",pd.DataFrame(all15)),("observed6",pd.DataFrame(obs6)),("stress_only",pd.DataFrame(stress)),("true_corner_brier",pd.DataFrame(briers))):
        df.to_csv(out/(name+".csv"),index=False,encoding="utf-8-sig")
    pd.concat(picks,ignore_index=True).to_parquet(out/"picks.parquet",index=False)
    print("Scored Dev and read-only stress separately, no refit/promotion.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("pairs","source","out"):p.add_argument("--"+key,required=True,type=Path)
    a=p.parse_args(); score(a.pairs,a.source,a.out)

"""Frozen 60d selector and 15+6 tables; never substitute old prices for absent same-source policy memory."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from products.policy import mirror_five_state, _FIVE_P
from scripts import v4_push65_guard as guard
from scripts.v4_true_t20_rebuild import OUT, sha, need, write
from scripts.v4_true_t20_six import SIX,ROLES,DEST,acquire,verified,d
from scripts.v4_t20_quote_source import DEV

OBS=["方案","真盘单数","不败率","纯U","实水W","实水ROI%"]
LEGACY=Path("D:/dot_bus/v4_targeted_4track_20261230/worktree/research/experiments/EXP-V4-TARGETED-4TRACK/receipts")
SPEC={"baseline_all15.csv":"a90d5b95f62fa0d14de4677999f95880e43e31687188ba1910b0377bce6602b8",
      "baseline_obs6.csv":"c3ffa706fe27071e04a1a3e9257673b5659d70f895fb11f9cac204a36cd39ceb"}
def reference():
    out=[]
    for fn,h in SPEC.items():
        f=LEGACY/fn;need(sha(f)==h,"legacy reference checksum mismatch")
        tab=pd.read_csv(f);r=tab[tab.iloc[:,0].str.startswith("现役 V3.4 原生")]
        need(len(r)==1,"ambiguous V3.4 benchmark")
        row=r.iloc[0].to_dict();key=tab.columns[0];row[key]+="〔旧重构盘口，仅独立参照〕";out.append(row)
    return out
def aligned(expected,oof,win):
    keys=d.s.KEY
    x=expected.set_index(keys,verify_integrity=True);y=oof.set_index(keys,verify_integrity=True)
    need(not x.empty and x.index.symmetric_difference(y.index).empty and oof.window_id.eq(win).all(),"prediction/source universe mismatch: "+win)
    y=y.reindex(x.index)
    for name in ("unit","hk_odds","decision_at","label_available_at","kickoff_utc","legal_mask","season","kind","mcat","pool_tag"):
        need(x[name].notna().all() and y[name].notna().all() and np.array_equal(x[name].to_numpy(),y[name].to_numpy()),"metadata changed "+win+":"+name)
    pr=y[list(_FIVE_P)].to_numpy(np.float64)
    legal=(x.legal_mask.to_numpy(np.int64)[:,None]&(1<<np.arange(5)))!=0
    need(np.isfinite(pr).all() and (pr>=0).all() and (pr[~legal]==0).all() and np.allclose(pr.sum(1),1,rtol=0,atol=1e-12),"illegal five-state output")
    return pr
def history(path,expected_hash,ident):
    need(path is not None and path.is_file() and expected_hash and sha(path)==expected_hash,"BLOCKED: signed clean 31-window common baseline memory required; six discontinuous months do not represent 60 days of history")
    h=json.loads(path.read_bytes())
    need(h["identity"]==ident and set(h["partitions"])==set(d.WINDOWS),"wrong history model/source/windows")
    return path.parent,h["partitions"]
def report(g,mat,name):
    f=g[guard.deep._input_fields(g)].assign(rowid=g.index.to_numpy(np.int64),ev_unit=mat@d.a.UNIT)
    f[list(_FIVE_P)]=mat;f=mirror_five_state(f)
    obs=guard.verify_scope(g);rows=[]
    for key,mask in (("all",g.index),("observed_only",g.index[obs])):
        ids,_=guard.select_rows(f.loc[mask],.70)
        picks=g.loc[ids];picks=picks.loc[picks.window_id.isin(SIX)]
        pool=g.loc[mask];pool=pool.loc[pool.window_id.isin(SIX)]
        row=guard.row15(name,picks,guard.p.source_denoms(pool)[key]["weeks"],"未做同源压力推理")
        rows.append(row if key=="all" else dict(zip(OBS,[name,len(picks),row["不败率"],row["纯 unit"],row["实水 PnL"],row["实际 ROI"]])))
    return rows
def evaluate(path,digest):
    ref=reference()
    if path is None or not path.is_file():
        return None,"缺同源 31 窗基线预测，无法证明六窗的 60 天成熟历史完整；旧底表不代填。",ref
    if not all((DEST/"drop3"/w/"receipt.json").is_file() for w in SIX):
        return None,"缺同源、同配方 54/51 两臂的六窗逐行预测，不报业务成绩。",ref
    baseline,_=acquire("full54");narrow,_=acquire("drop3");hd,part=history(path,digest,baseline)
    g=pd.read_parquet(OUT/"dev"/"rows.parquet")
    g=guard.s.prepare(g.loc[g.season.isin(DEV)].reset_index(drop=True))
    g["window_id"]=g.season+"_"+g.kickoff_utc.dt.strftime("%Y-%m")
    base=np.full((len(g),5),np.nan);candidate=base.copy()
    for w,idx in g.groupby("window_id").groups.items():
        need(sha(hd/w/"receipt.json")==part[w],"tampered baseline memory receipt")
        verified(hd,w,baseline)
        q=pd.read_parquet(hd/w/"oof.parquet");base[idx]=aligned(g.loc[idx],q,w);candidate[idx]=base[idx]
        if w in SIX:
            for role,ident in (("full54",baseline),("drop3",narrow)):
                if role=="full54" and not (DEST/role/w).exists():continue  # exact already-signed baseline above
                verified(DEST/role,w,ident)
                z=aligned(g.loc[idx],pd.read_parquet(DEST/role/w/"oof.parquet"),w)
                if role=="full54":need(np.array_equal(z,base[idx]),"local full54 differs from common baseline")
                else:candidate[idx]=z
    need(np.isfinite(candidate).all() and np.isfinite(base).all(),"missing OOF")
    return [report(g,a,n) for a,n in ((base,"54列（新盘口共同6窗）"),(candidate,"51列（共同6窗，窗间固定54列历史）"))],None,ref
def main():
    p=argparse.ArgumentParser();p.add_argument("--clean-history-summary",type=Path);p.add_argument("--history-sha256")
    p.add_argument("--label",choices=("preflight","official"),default="official");opts=p.parse_args()
    dest=OUT/("evaluation-"+opts.label);need(not dest.exists(),"evaluation already exists; never overwrite")
    results,blocked,ref=evaluate(opts.clean_history_summary,opts.history_sha256)
    if results is None:results=[[{guard.s.NEW[0]:name,"26-27 (单数 · 纯U / 实水W)":"未评估"},{OBS[0]:name}] for name in ("54列〔待测〕","51列〔待测〕")]
    OUT.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=OUT,prefix=".eval-") as td:
        stage=Path(td)/"generation";stage.mkdir()
        for i,cols,fn in ((0,guard.s.NEW,"all15.csv"),(1,OBS,"obs6.csv")):
            pd.DataFrame([r[i] for r in results]+[ref[i]],columns=cols).to_csv(stage/fn,index=False,encoding="utf-8-sig",float_format="%.2f")
        write(stage/"receipt.json",dict(status="BLOCKED" if blocked else "RESEARCH_ONLY",reason=blocked,physical_fits=0,
             frozen_history=opts.history_sha256,source="clean provider-cutoff reconstruction",selector="60d / q70 / 0.70 / ev>.06 / dynamic 30% / mirror",
             files={f.name:sha(f) for f in stage.glob("*.csv")},legacy=SPEC))
        if blocked and opts.label=="official":raise ValueError(blocked+" 使用 --label preflight 可落盘明确缺测的15/6列表")
        stage.rename(dest)
    print(f"{'BLOCKED: '+blocked if blocked else 'RESEARCH_ONLY'} {dest}",flush=True)
if __name__=="__main__":main()

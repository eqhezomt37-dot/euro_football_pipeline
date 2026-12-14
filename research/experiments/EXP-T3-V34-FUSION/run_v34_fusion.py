"""Luna-5 双轨合体；只读取既有 RawOOFStore，不触发模型训练。"""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import ctypes,csv,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
from model.core.raw_oof_store import RawOOFStore,combine_view_family_duals,compute_ref_scales_from_duals
from model.core.pools import filter_pool
from scripts.eval_benchmark import risk_metrics,select_picks,_pnl_values,DEV_SEASONS
HERE=Path(__file__).resolve().parent
LIVE=ROOT/"research/experiments/EXP-V33-F2-F5-L3-PK/V33_F2_F5_d991/raw_oof"
EARLY=ROOT/"research/experiments/EXP-V33-CLEAN-REBASE/raw_oof_early"
CAT=ROOT/"research/experiments/EXP-T3-HPARAM-FAMILIES/raw_oof"
FAMS=("lin_reg","cls_bt","krr_nys","lgb_reg","xgb_reg","lgb_cls")
VIEWS=("L6d","L6c","L3c","L7d","L1c","Lfh"); V5=tuple(x for x in VIEWS if x!="Lfh")
EQ={x:1. for x in FAMS}; TREE={"lgb_reg":.25,"xgb_reg":.25,"lgb_cls":.25,"lin_reg":1/12,"cls_bt":1/12,"krr_nys":1/12}
WATCH6=("全场让角","半场主让角*","半场大小角","全场主队角球*","半场大小球","半场让球"); WATCH5=tuple(x for x in WATCH6 if x!="全场主队角球*")
BASES={"F0_baseline":(VIEWS,EQ,"mean"),"F1_tree75":(VIEWS,TREE,"mean"),"F2_drop_Lfh":(V5,EQ,"mean"),"F3_tree75_drop_Lfh":(V5,TREE,"mean"),"F4_tree75_trim3":(VIEWS,TREE,"trim")}
PLUGINS=(("B0_bare",frozenset(),0.,False),("+watchlist_6",frozenset(WATCH6),0.,False),("+watchlist_5_no_home_cor",frozenset(WATCH5),0.,False),("+watchlist_5_zpen_0.15",frozenset(WATCH5),.15,False),("+watchlist_5_zpen_0.15_no_derived",frozenset(WATCH5),.15,True),("+watchlist_6_zpen_0.15",frozenset(WATCH6),.15,False),("+watchlist_6_zpen_0.30",frozenset(WATCH6),.30,False))

def below_normal():
 if os.name=="nt":
  try: ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
  except (AttributeError,OSError): pass

def derived_mask(f):
 mk=f.get("market_key",pd.Series("",index=f.index)).fillna("").astype(str); half=pd.to_numeric(f.get("is_half",pd.Series(0,index=f.index)),errors="coerce")
 org=f.get("price_origin",pd.Series("",index=f.index)).eq("model_derived")
 return (org&half.eq(1)&((mk.str.startswith(("home_","away_"))&mk.str.endswith("_h1"))|mk.eq("corner_asian_half"))).to_numpy(bool)

def bundle_scores(valid,cal,ci,views,fw,trim=False):
 vd={(v,f):valid[f"comp__{ci}__{v}__{f}"].to_numpy(float) for v in views for f in fw}
 cd={(v,f):cal[f"comp__{ci}__{v}__{f}"].to_numpy(float) for v in views for f in fw}
 scales=compute_ref_scales_from_duals(cal,cd,views,fw)
 if trim:
  parts=[]
  for v in views: parts.append(combine_view_family_duals(valid,{(v,f):vd[v,f] for f in fw},[v],fw,scales,zpen_gamma=0.0))
  score=np.sort(np.vstack(parts),axis=0)[1:-1].mean(axis=0)
  # 对称性保证；trim底座的惩罚用跨族分歧 proxy，尺度只来自校准尾段。
  fam=np.vstack([np.mean([np.clip(vd[v,f]/max(scales["view_family_sd"][f"{v}|{f}"],1e-6),-3,3) for v in views],axis=0) for f in fw])
  penalty=np.std(fam,axis=0)
 else:
  out=combine_view_family_duals(valid,vd,views,fw,scales,zpen_gamma=1.0,return_bundle=True)
  score=out["score_raw_odd"]; penalty=out["peer_conflict_penalty"]
 return score,penalty

def eval_picks(frame,score,pen,active):
 f=frame.copy(); f["_row_pos"]=np.arange(len(f),dtype=np.int64)
 dmask=derived_mask(f); picks=[]
 for name,watch,gamma,no_derived in PLUGINS:
  col=f"_score_{len(picks)}"; f[col]=score-gamma*pen*(~dmask if no_derived else 1)
  # _select_variants internally filters the pool; _row_pos travels with rows so score alignment is explicit.
  chosen=select_picks(f,active,score_col=col,watchlist=set(watch))
  pos=chosen["_row_pos"].to_numpy(dtype=np.int64)
  if len(pos) and (pos.min()<0 or pos.max()>=len(score)): raise AssertionError("pool过滤后的_row_pos越界")
  picks.append((name,chosen))
 return picks

def metric_bundle(p):
 out={"dev":risk_metrics(p[p.season.astype(str).isin(DEV_SEASONS)]),"reference_26_27":risk_metrics(p[p.season.astype(str).eq("2026-27")])}
 for s in (*DEV_SEASONS,"2026-27"): out[s]=risk_metrics(p[p.season.astype(str).eq(s)])
 for c in ("goal","corner","card"): out[f"category_{c}"]=risk_metrics(p[p.mcat.astype(str).eq(c)&p.season.astype(str).isin(DEV_SEASONS)])
 return out

def paired_bootstrap(candidate,baseline,seed=20261214,n_boot=3000):
    def daily(frame):
        if frame.empty: return {}
        _,pnl=_pnl_values(frame)
        return pd.Series(pnl,index=frame["sales_day"].astype(str)).groupby(level=0,sort=True).sum().to_dict()
    a=daily(candidate[candidate["season"].astype(str).isin(DEV_SEASONS)])
    b=daily(baseline[baseline["season"].astype(str).isin(DEV_SEASONS)])
    days=sorted(set(a)|set(b)); delta=np.asarray([a.get(d,0.)-b.get(d,0.) for d in days],float)
    if not len(delta): return {"delta_pnl_u":0.,"ci_low":0.,"ci_high":0.,"p_raw":1.}
    rng=np.random.default_rng(seed); idx=rng.integers(0,len(delta),size=(n_boot,len(delta)))
    draws=delta[idx].sum(axis=1); observed=float(delta.sum())
    p=(1+np.count_nonzero(np.abs(draws)>=abs(observed)))/(n_boot+1)
    lo,hi=np.quantile(draws,[.025,.975])
    return {"delta_pnl_u":round(observed,3),"ci_low":round(float(lo),3),"ci_high":round(float(hi),3),"p_raw":float(p)}

def holm_adjust(pvalues):
    order=np.argsort(pvalues); n=len(pvalues); adjusted=np.empty(n,float); running=0.
    for rank,idx in enumerate(order):
        running=max(running,min(1.,(n-rank)*float(pvalues[idx])))
        adjusted[idx]=running
    return adjusted

def run_track(track,root,arm,active,cat_enabled=False):
 store=RawOOFStore(root); windows=store.list_windows(arm)
 dataset=ROOT/("model/artifacts/datasets/big5_v32_live_t20_train_clean.parquet" if track=="live" else "model/artifacts/datasets/big5_v32_early1900_dataset.parquet")
 ds=pd.read_parquet(dataset,columns=["match_id","team_played_min"],use_threads=False).drop_duplicates("match_id")
 round_map=ds.set_index("match_id")["team_played_min"]
 if len(windows)!=36: raise ValueError(f"{arm}窗口数为{len(windows)}，要求36")
 accum={}; start=time.perf_counter(); catstore=RawOOFStore(CAT)
 for wi,w in enumerate(windows,1):
  data=store.load_window_raw(arm,w); meta=data["metadata"]; va=data["valid_raw"]; cal=data["cal_tail_raw"]
  plain=va[[c for c in va if not c.startswith("comp__")]].reset_index(drop=True).copy()
  # 过滤池会重置 index：在任何池筛选前保留整数原行号，作为分数映射唯一依据。
  plain["_row_pos"]=np.arange(len(plain),dtype=np.int64)
  cat_data=catstore.load_window_raw("cat_inner_tuned",w) if cat_enabled else None
  for base,(views,fw,mode) in BASES.items():
   seeds=[]; penalties=[]
   for ci in range(len(meta["components"])):
    score,pen=bundle_scores(va,cal,ci,views,fw,mode=="trim"); seeds.append(score); penalties.append(pen)
   score=np.mean(seeds,axis=0); pen=np.mean(penalties,axis=0)
   variants=[(base,score,pen)]
   if cat_data:
    cat_parts=[]
    for cci in range(len(cat_data["metadata"]["components"])):
     catcol=f"comp__{cci}__L3c__cat_inner_tuned"; cv=cat_data["valid_raw"][catcol].to_numpy(float); cc=cat_data["cal_tail_raw"][catcol].to_numpy(float)
     if len(cv)!=len(score): raise ValueError(f"{w} Cat valid行数不同")
     cat_parts.append(np.clip(cv/max(float(np.std(cc)),1e-6),-3,3))
    catscore=np.mean(cat_parts,axis=0)
    if base=="F1_tree75": variants += [("F5a_80_20",.8*score+.2*catscore,pen),("F5b_70_30",.7*score+.3*catscore,pen)]
    if base=="F3_tree75_drop_Lfh": variants += [("F6_5view_tree75_plus_cat",.8*score+.2*catscore,pen)]
   for name,s,p in variants:
    f=plain.copy(); f["sales_day"]=(pd.to_datetime(f.kickoff_utc,utc=True).dt.tz_convert("Asia/Shanghai")-pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")
    f["round_no"]=pd.to_numeric(f.match_id.map(round_map),errors="coerce")+1
    if f["round_no"].isna().any(): raise ValueError(f"{w} 有 match_id 缺少数据集轮次")
    f["window_id"]=w
    accum.setdefault(name,[]).append((f,s,p))
  if wi%6==0: print(f"[{track} {wi}/36] 完成 {w}，耗时 {time.perf_counter()-start:.1f}s",flush=True)
 rows=[]; cached={}; pick_sets={}
 for base,items in accum.items():
  frame=pd.concat([x[0] for x in items],ignore_index=True); score=np.concatenate([x[1] for x in items]); pen=np.concatenate([x[2] for x in items])
  frame["_row_pos"]=np.arange(len(frame),dtype=np.int64)
  for plugin,picks in eval_picks(frame,score,pen,active):
   m=metric_bundle(picks); pick_sets[(base,plugin)]=picks
   rows.append({"track":track,"base":base,"plugin":plugin,**m["dev"],"metrics_json":json.dumps(m,ensure_ascii=False,sort_keys=True)})
  if plugin=="B0_bare": cached[base]=(frame,score)
 # 每个插件分别对 F0_baseline 做销售日配对 bootstrap；同插件的底座比较组成 Holm 校正族。
 for plugin in [p[0] for p in PLUGINS]:
  baseline=pick_sets[("F0_baseline",plugin)]
  candidates=[r for r in rows if r["track"]==track and r["plugin"]==plugin and r["base"]!="F0_baseline"]
  stats=[paired_bootstrap(pick_sets[(r["base"],plugin)],baseline,seed=20261214+i) for i,r in enumerate(candidates)]
  corrected=holm_adjust([x["p_raw"] for x in stats]) if stats else []
  for r,st,ph in zip(candidates,stats,corrected):
   r.update({"delta_pnl_u_vs_F0":st["delta_pnl_u"],"paired_boot_ci_low":st["ci_low"],"paired_boot_ci_high":st["ci_high"],"p_raw":round(st["p_raw"],5),"p_holm":round(float(ph),5),"bootstrap_n":3000})
 return rows,cached

def main():
 below_normal(); active=json.loads((ROOT/"model/registry/deployments/active.json").read_text(encoding="utf-8-sig"))
 # Hard gate is checked against the baseline production replay before any proposed fusion is evaluated.
 from scripts.eval_benchmark import replay_oof,plugin_ablation
 for track in ("live","early"):
  d=LIVE if track=="live" else EARLY; n="V33_F2_F5_d991_live" if track=="live" else "CLEAN_EARLY_1900"; ds=ROOT/("model/artifacts/datasets/big5_v32_live_t20_train_clean.parquet" if track=="live" else "model/artifacts/datasets/big5_v32_early1900_dataset.parquet")
  o= replay_oof(d,n,ds,track); m=next(x for x in plugin_ablation(o,active) if x["variant"]=="+zpen_0.30")
  target=(1279,113.148) if track=="live" else (748,53.211)
  if m["picks"]!=target[0] or abs(m["pnl_u"]-target[1])>.002: raise AssertionError(f"{track}基线门禁失败：{m}")
  print(f"{track} 基线硬门禁通过：{m['picks']}注 / {m['pnl_u']:+.3f}u",flush=True)
 rows=[]
 for track,root,arm,cat_on in (("live",LIVE,"V33_F2_F5_d991_live",True),("early",EARLY,"CLEAN_EARLY_1900",False)):
  rs,_=run_track(track,root,arm,active,cat_on); rows.extend(rs)
 out=HERE/"metrics.csv"
 with out.open("w",encoding="utf-8-sig",newline="") as h:
  w=csv.DictWriter(h,fieldnames=("track","base","plugin","picks","win_rate_no_push","pnl_u","roi_pct","max_dd_u","max_losing_streak","delta_pnl_u_vs_F0","paired_boot_ci_low","paired_boot_ci_high","p_raw","p_holm","bootstrap_n","metrics_json")); w.writeheader(); w.writerows(rows)
 report=["# Luna-5 双轨 6 视角合体与插件重审","","零训练重放现存 OOF；Dev 三季比较以销售日为配对单位，对同插件底座差异执行 3,000 次 bootstrap，并按插件方案分别做 Holm 校正。26-27 独立列示，仅作开放参考。", "", "| Track | 底座 | 插件 | 注数 | PnL (u) | ROI (%) | 最大回撤 (u) |", "|---|---|---|---:|---:|---:|---:|"]
 for r in rows: report.append(f"| {r['track']} | {r['base']} | {r['plugin']} | {r['picks']} | {r['pnl_u']} | {r['roi_pct']} | {r['max_dd_u']} |")
 report.extend(["", "配对检验字段 `delta_pnl_u_vs_F0`、95% 区间、原始 p 值与 Holm 校正 p 值见 metrics.csv。"] )
 (HERE/"report.md").write_text("\n".join(report)+"\n",encoding="utf-8")
 print(f"完成：{len(rows)} 行写入 metrics.csv；报告写入 report.md",flush=True)
if __name__=="__main__": main()

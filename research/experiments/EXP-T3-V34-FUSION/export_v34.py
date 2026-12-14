"""将已预锁定可生产重放的融合处方写入标准 RawOOFStore。"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT))
from model.core.raw_oof_store import RawOOFStore
HERE=Path(__file__).resolve().parent; OUT=HERE/"raw_oof"
LIVE=ROOT/"research/experiments/EXP-V33-F2-F5-L3-PK/V33_F2_F5_d991/raw_oof"
EARLY=ROOT/"research/experiments/EXP-V33-CLEAN-REBASE/raw_oof_early"
CAT=ROOT/"research/experiments/EXP-T3-HPARAM-FAMILIES/raw_oof"
FAMS=("lin_reg","cls_bt","krr_nys","lgb_reg","xgb_reg","lgb_cls"); TREE={"lgb_reg":.25,"xgb_reg":.25,"lgb_cls":.25,"lin_reg":1/12,"cls_bt":1/12,"krr_nys":1/12}

def plain(raw): return raw[[c for c in raw if not c.startswith("comp__")]].reset_index(drop=True)
def same_rows(a,b):
 cols=["match_id","pair_id","market_key","side_tag","line"]
 for c in cols:
  if c in a and c in b and not a[c].reset_index(drop=True).equals(b[c].reset_index(drop=True)): raise ValueError(f"融合导出行键不一致：{c}")
def export(track,arm,name,views,cat_weight=0.):
 src=LIVE if track=="live" else EARLY; base_store=RawOOFStore(src); cat_store=RawOOFStore(CAT); out=RawOOFStore(OUT)
 for wi,w in enumerate(base_store.list_windows(arm),1):
  base=base_store.load_window_raw(arm,w); meta=base["metadata"]
  cat=cat_store.load_window_raw("cat_inner_tuned",w) if cat_weight else None
  va,ca=base["valid_raw"],base["cal_tail_raw"]
  if cat:
   same_rows(plain(va),plain(cat["valid_raw"])); same_rows(plain(ca),plain(cat["cal_tail_raw"]))
  vparts=[]; cparts=[]; comps=[]
  for ci,oldcomp in enumerate(meta["components"]):
   fw={f:float(x)*(1-cat_weight) for f,x in TREE.items()} if cat_weight else dict(TREE)
   vd={}; cd={}
   for view in views:
    for fam in FAMS:
     vd[(view,fam)]=va[f"comp__{ci}__{view}__{fam}"].to_numpy(float)
     cd[(view,fam)]=ca[f"comp__{ci}__{view}__{fam}"].to_numpy(float)
   if cat_weight:
    fw["cat_inner_tuned"]=cat_weight
    cv=cat["valid_raw"][f"comp__{ci}__L3c__cat_inner_tuned"].to_numpy(float)
    cc=cat["cal_tail_raw"][f"comp__{ci}__L3c__cat_inner_tuned"].to_numpy(float)
    for view in views: vd[(view,"cat_inner_tuned")]=cv; cd[(view,"cat_inner_tuned")]=cc
   vparts.append(vd); cparts.append(cd)
   comps.append({"name":f"V34_{name}_seed{ci}","weight":float(oldcomp["weight"]),"views":list(views),"family_weights":fw,"zpen_gamma":.30,"mkt_zcal":False})
  lineage={k:meta[k] for k in ("cal_rounds","data_snapshot_sha","protocol_sha","train_cutoff_utc","fit_count")}
  lineage.update({"views":list(views),"components":comps,"feature_set":meta.get("feature_set"),"training_dataset":meta.get("training_dataset"),"selection":"Frozen V34 zero-retrain weighted recipe"})
  out.save_window_raw(name,w,plain(va),vparts,plain(ca),cparts,lineage)
  if wi%12==0: print(f"[{track} {wi}/36] 导出 {w}",flush=True)
 print(f"导出完成：{track}/{name}，窗口 {len(base_store.list_windows(arm))}",flush=True)

def main():
 export("live","V33_F2_F5_d991_live","V34_live_F3_tree75_5view",("L6d","L6c","L3c","L7d","L1c"),0.)
 export("early","CLEAN_EARLY_1900","V34_early_F1_tree75_6view",("L6d","L6c","L3c","L7d","L1c","Lfh"),0.)
if __name__=="__main__":main()

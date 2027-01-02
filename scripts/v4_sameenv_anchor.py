"""Pair key-aligned five-state GC shards with an immutable Wave B card OOF. Never trains."""
from __future__ import annotations
import argparse, hashlib, json, os, tempfile, time
from pathlib import Path
import numpy as np
import pandas as pd
BASE, ALL = 'Slim39F_GC_sameenv','AllCorner_GC_sameenv'
ARMS=(BASE,ALL,'MatchedT20_GC_sameenv','MatchedClose_GC_sameenv','MatchedFixtureClose_GC_sameenv')
FAM=('lightgbm','xgboost'); SEEDS=(42,2024,7,100,2025)
K=['match_id','market_key','side_tag','line','price_origin','window_id','partition']
P=['base_p_loss','base_p_half_loss','base_p_push','base_p_half_win','base_p_win']
DEV='d592d54916e7e7ff1f107bb90a45d8fb7aec31588f24bec328b8deb91f11109f'
STRESS='4fc857878eff0d773b1ee08fe368b7b154c97f3215bba080af50239c8444e3c8'
CLOSE='a4ffb7508bec9764378a98ebeafa1797524c8a8019781586bddf82740864d2ef'
# Independently pinned sorted name=>receipt.json digest for all 28 active Dev + the separate freeze.
ANCHOR_INDEX='2dc38ddc947cfe64052a454019ab5e5afc8f1d7e831defa22bb33e0fb9139d5c'
ENV_KEYS={'library','actual_device','threads','python','numpy','pandas','pyarrow','platform','machine','host'}

def need(b,s):
    if not b: raise ValueError(s)

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def jb(x): return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8')
def read(p): return json.loads(Path(p).read_bytes())
def bh(x): return hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()).hexdigest()
def needfloat(f):
    need(all(f[c].dtype==np.dtype('float64') for c in P),'probabilities must retain 64-bit float identity')
def probs(f): needfloat(f); return f[P].to_numpy(dtype=np.float64)
def keycheck(f):
    need(f.columns.is_unique and len(f)>0 and f.match_id.dtype==np.dtype('int64') and not f[K].isna().any().any() and not f.duplicated(K).any(),'null, duplicate, missing or non-int64 identity')
def legal(x,m):
    m=np.asarray(m,dtype=np.int64)
    need(np.all((m>0)&(m<=31)),'invalid legality mask')
    ill=(m[:,None]&(1<<np.arange(5)))==0
    need(x.shape==(len(m),5) and np.isfinite(x).all() and (x>=0).all() and not x[ill].any() and np.allclose(x.sum(axis=1),1.,rtol=0,atol=1e-12),'nonfinite/illegal/unnormalized mass')
def index(anchors):
    dirs={d.name:d for d in anchors.iterdir() if d.is_dir() and (d.name.startswith('20') or d.name=='freeze')}
    rows={w:sha(p/'receipt.json') for w,p in dirs.items()}
    need(len(rows)==29 and 'freeze' in rows and hashlib.sha256(jb(rows)).hexdigest()==ANCHOR_INDEX,'incomplete or changed signed Wave B receipt index')
    return dirs
def baseframe(d,w):
    rec=read(d/'receipt.json'); i=rec['identity']
    need(i['arm']=='Slim39F' and i['window']==w and i['dev']==DEV and i['seeds']==list(SEEDS)
         and not i['smoke'] and not rec['training_on_stress'] and rec['illegal_mass']==0,'bad anchor identity')
    src=d/'predictions.parquet'; digest=sha(src); need(digest==rec['files']['predictions.parquet'],'anchor predictions SHA mismatch')
    f=pd.read_parquet(src);keycheck(f); needfloat(f)
    need(f.window_id.eq(w).all() and f.partition.eq('evaluation').all() and ((f.season=='2026-27')==(w=='freeze')).all(),'anchor scope/role leak')
    need(set(f.mcat)=={'goal','corner','card'} and len(f)==rec['valid_rows'],'missing anchor sector or rows')
    # Original anchor order; discard old shock forecasts rather than mislabel them as new GC forecasts.
    clean=f.drop(columns=[k for k in f if k.startswith(('plus_','minus_'))]).reset_index(drop=True)
    legal(probs(clean),clean.legal_mask)
    return clean,digest

def align(anchor,other):
    keycheck(anchor);keycheck(other)
    need(set(other.columns)==set(K+P),'unexpected family shard columns')
    need(other[K].dtypes.equals(anchor[K].dtypes),'shard key dtypes changed')
    target=pd.MultiIndex.from_frame(anchor[K]); actual=pd.MultiIndex.from_frame(other[K])
    ix=actual.get_indexer(target)
    need(len(other)==len(anchor) and (ix>=0).all(),'shard support differs from the signed validation set')
    out=probs(other)[ix];legal(out,anchor.legal_mask)
    return out

def fold(d,arm,w,fam,seeds,smoke,z):
    rec=read(d/'gc.receipt.json'); expected=dict(schema='sameenv.gc.v1',arm=arm,window=w,family=fam,seeds=list(seeds),full_fit=not smoke,
        source=DEV,close_sha=CLOSE,stress_sha=STRESS if w=='freeze' else None,physical_fits=len(seeds),card_fits=0,eval_rows=len(z))
    need(all(k in rec and rec[k]==v for k,v in expected.items()),'stale or mismatched GC identity')
    e=rec['audit_env'];need(ENV_KEYS<=e.keys() and all(e[k] not in ('',None,'UNKNOWN','not_observable') for k in ENV_KEYS),'actual device/runtime telemetry missing')
    actual=e['actual_device'].split(':')[0];need(actual in ('cpu','cuda') and rec['requested_backend']==actual and e['threads']==rec['requested_threads'] and e['threads']>=1,'actual vs requested device/threads mismatch')
    need(pd.Timestamp(rec['training_latest_ready'])<=pd.Timestamp(rec['cutoff']) and '2026-27' not in rec['seasons'],'training crossed cut')
    need(rec['actual_rounds']==2 if smoke else rec['actual_rounds']>2,'bad round regime')
    files=rec['files']; names={f'gc_seed_{s}.parquet' for s in seeds}|{('lgb-{}.txt' if fam=='lightgbm' else 'xgb-{}.ubj').format(s) for s in seeds}|{f'head_{fam}.json'}
    need(set(files)==names and all(sha(d/k)==v for k,v in files.items()),'incomplete/changed GC model or prediction file set')
    mats=[align(z,pd.read_parquet(d/f'gc_seed_{s}.parquet')) for s in seeds]
    return rec,mats,sha(d/'gc.receipt.json')

def compare(recs):
    need(len(recs)>=2,'need at least two arms')
    for fam in FAM:
        first=recs[0][fam]
        for row in recs[1:]:
            r=row[fam]
            for k in ('audit_env','actual_rounds','requested_backend','requested_threads','valid_key_sha','cutoff','code','recipe_sha','source','close_sha','stress_sha','full_fit','seeds','canonical_order'):
                need(first[k]==r[k],f'arm mismatch for {fam}: {k}')
    for row in recs:
        a,b=row['lightgbm'],row['xgboost']
        for k in ('valid_key_sha','cutoff','source','close_sha','stress_sha','training_key_sha','rows','seeds','code','recipe_sha','counts','full_fit','canonical_order'):
            need(a[k]==b[k],f'within-arm family identity mismatch: {k}')

def combine(anchor,tensors):
    need(len(tensors)==2 and len(tensors[0])==len(tensors[1])>0,'incomplete family-seed grid')
    # Canonical LGB-all-seeds then XGB-all-seeds; alternate parenthesization is independent arithmetic check, not retraining.
    gc=anchor.mcat.isin(['goal','corner']);ci=~gc; orig=bh(probs(anchor[ci]))
    x=np.mean(np.stack(tensors[0]+tensors[1]),axis=0,dtype=np.float64)
    ref=(np.mean(np.stack(tensors[0]),axis=0)+np.mean(np.stack(tensors[1]),axis=0))*.5
    gap=float(np.max(abs(x-ref)));need(gap<=1e-12,'family merge numerical agreement failed')
    legal(x,anchor.loc[gc,'legal_mask'])
    result=anchor.copy();result.loc[gc,P]=x
    need(bh(probs(result[ci]))==orig,'anchor card five-state bytes changed')
    return result,orig,gap

def pair(shards,dirs,output,w,arms,seeds,smoke):
    anchor,anchsha=baseframe(dirs[w],w)
    target=anchor[anchor.mcat.isin(['goal','corner'])]
    anchor_folds=read(dirs[w]/'receipt.json')['folds']; cut=[v['cut'] for v in anchor_folds if v['part']=='evaluation' and v['markets']==['goal','corner']]
    need(len(cut)==1,'signed evaluation cutoff missing')
    rs=[]; stores={}; signed={}
    for arm in arms:
        recs={}; mats=[]; ids={}
        for fam in FAM:
            r,mm,ids[fam]=fold(shards/arm/w/fam,arm,w,fam,seeds,smoke,target)
            need(pd.Timestamp(r['cutoff'])==pd.Timestamp(cut[0]),'GC cutoff differs from signed anchor fold');recs[fam]=r;mats.append(mm)
        rs.append(recs);stores[arm]=mats;signed[arm]=ids
    compare(rs)
    for arm,rec in zip(arms,rs):
        df,ch,gap=combine(anchor,stores[arm]); here=output/arm/w
        dest=here/'pair.receipt.json';idn=dict(schema='sameenv.gc-pair.v1',arm=arm,window=w,seeds=list(seeds),smoke=smoke,compared_arms=list(arms),anchor_index_sha=ANCHOR_INDEX,
                    anchor_predictions_sha=anchsha,anchor_card_sha256=ch,anchor_card_rows=int(anchor.mcat.eq('card').sum()),gc_rows=len(target),key_contract=K,max_abs_merge_check=gap,
                    physical_fits=0,historical_gc_fits_per_arm=sum(x['physical_fits'] for x in rec.values()),env={f:rec[f]['audit_env'] for f in FAM},
                    gc_receipt_sha={a:signed[a] for a in arms},freeze_role='read_only_stress' if w=='freeze' else 'development')
        if here.exists():
            prior=read(dest);need(all(prior.get(k)==v for k,v in idn.items()) and sha(here/'predictions.parquet')==prior['files']['predictions.parquet'],'existing pair is incomplete/different; use fresh output');continue
        here.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=here.parent,prefix='.pair-') as tmp:
            stage=Path(tmp)/'stage';stage.mkdir();f=stage/'predictions.parquet';df.to_parquet(f,index=False)
            # Read back parquet, not just process memory, and verify all signed card offer IDs, odds, settlements and five probabilities.
            old=anchor.loc[anchor.mcat.eq('card'),K+['hk_odds','unit','pnl_w','decision_at','quote_time']+P].reset_index(drop=True)
            new=pd.read_parquet(f,columns=['mcat',*old.columns]);new=new.loc[new.mcat.eq('card'),old.columns].reset_index(drop=True)
            need(new.equals(old) and bh(probs(new))==ch,'published card bytes/keys/settlements drift')
            (stage/'pair.receipt.json').write_bytes(jb(dict(**idn,files={'predictions.parquet':sha(f)})))
            stage.rename(here)
    return len(anchor)

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__); sub=ap.add_subparsers(dest='command',required=True)
    q=sub.add_parser('pair');q.add_argument('--shards',type=Path,required=True);q.add_argument('--anchors',type=Path,required=True);q.add_argument('--output',type=Path,required=True)
    sw=q.add_mutually_exclusive_group(required=True);sw.add_argument('--window');sw.add_argument('--all',action='store_true')
    q.add_argument('--allow-readonly-freeze',action='store_true')
    q.add_argument('--seeds',type=int,nargs='+',required=True);q.add_argument('--arms',nargs='+',choices=ARMS,default=[BASE,ALL]);q.add_argument('--smoke',action='store_true')
    a=ap.parse_args(argv);seeds=tuple(a.seeds);arms=a.arms
    need(len(set(arms))==len(arms)>=2 and (len(seeds)==1 and seeds[0] in SEEDS and not a.all and a.window!='freeze' if a.smoke else seeds==SEEDS),'invalid seeds/arms/smoke or formal scope')
    need((a.window=='freeze')==a.allow_readonly_freeze,'freeze requires explicit separate --allow-readonly-freeze')
    src=a.anchors.resolve(); sh=a.shards.resolve(); out=a.output.resolve()
    code=Path(__file__).resolve().parent; protected=(src,sh,code.parent if code.name=="scripts" else code)
    need(not any(out==p or out.is_relative_to(p) for p in protected),'output overlaps protected assets/repository')
    dirs=index(src);wins=[a.window] if a.window else sorted(k for k in dirs if k!='freeze')
    need(all(w in dirs for w in wins),'unknown or empty window')
    start=time.monotonic()
    for i,w in enumerate(wins,1):
        n=pair(sh,dirs,out,w,arms,seeds,a.smoke); print(f'[{i}/{len(wins)}] {w} {n} rows; zero merge fits; ETA {(time.monotonic()-start)*(len(wins)/i-1):.0f}s',flush=True)
if __name__=='__main__': main()

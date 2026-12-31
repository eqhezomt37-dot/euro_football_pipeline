"""同一原生缺失母表上的牌头窗口、阵型三列对照。仅研究，不接入生产。"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
from importlib.metadata import version
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

os.environ.setdefault("V4_RESEARCH_ROOT", "D:/euro_football_pipeline")
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits
from model.features.v4_missing_contract import NATIVE_NULLS, finish_rows
from prediction.frozen_live_heads import predict
from products.policy import mirror_five_state, _FIVE_P
from scripts.v4_true_t20_six import d, rt, SIX, DROP, SEEDS
from scripts.v4_true_t20_rebuild import MAIN, ROOT, F14_SHA, features, need, sha, write
from scripts.v4_t20_quote_source import COHORT, DEV, STRESS
from scripts import v4_push65_guard as guard, v4_true_t20_eval as ev

SOURCE = Path(os.environ.get("V4_T20_SOURCE_DIR", str(MAIN/"artifacts/v4_true_t20_native_v1")))
LEGACY = MAIN/"artifacts/v4_true_t20"
DEST = Path(os.environ.get("V4_T20_DEST_DIR", str(MAIN/"artifacts/v4_t20_card_window_and_51f_v1")))
FORMAL = DEST/"formal"
NARROW31 = "formal_51f_31w"
NARROW_PROBS = ["narrow_"+k for k in _FIVE_P]
END = pd.Timestamp("2026-07-01", tz="UTC")
NAMES = ("54F · 牌36个月", "54F · 牌全部已成熟历史", "51F · 牌36个月")
STATE = None
XGB_DEVICE = os.environ.get("V4_XGB_DEVICE", "auto").strip().lower()
EVIDENCE = ROOT/"research/experiments/EXP-V4-T20-CARD-WINDOW-51F"/"receipts"
b4 = d.b4
cd = rt.cd

def resolve_xgb_device(dev: str) -> str:
    # auto 模式优先探测可用 CUDA GPU（零 torch 依赖），无卡自动回退 cpu。
    mode = (dev or "auto").strip().lower()
    if mode != "auto":
        return mode
    if shutil.which("nvidia-smi"):
        try:
            r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=5)
            if r.returncode == 0 and r.stdout.strip():
                return "cuda"
        except Exception:
            pass
    return "cpu"

@contextmanager
def xgb_device_ctx(dev):
    if resolve_xgb_device(dev) != "cuda":
        yield
        return
    import xgboost as xgb
    real_train = xgb.train
    def gpu_train(params, *args, **kw):
        p = dict(params)
        p["tree_method"] = "hist"
        p["device"] = "cuda"
        return real_train(p, *args, **kw)
    with patch.object(xgb, "train", side_effect=gpu_train):
        yield

def text_signed(path,expected):
    # 只容许 Git 在 Windows/Linux 间转换行尾，产物与 Parquet 始终按原始字节验签。
    raw=path.read_bytes()
    lf=raw.replace(b"\r\n",b"\n")
    return any(hashlib.sha256(data).hexdigest()==expected for data in (raw,lf,lf.replace(b"\n",b"\r\n")))

def source_manifest(role, smoke=False, *, portable=False):
    # 只读已原子发布的完整目录；旧代际只能烟测，绝不改名冒充原生缺失。
    root = LEGACY if smoke else SOURCE
    p = root/role
    rec_path = p/"receipt.json"
    need(rec_path.is_file(), f"WAIT_SOURCE: {role} 尚未发布完整签名")
    receipt = json.loads(rec_path.read_bytes())
    schema = "v4_t20_replay_v2" if smoke else "v4_t20_replay_v2_native_missing_v1"
    need(receipt["schema"] == schema and receipt["role"] == role and not receipt["probe"]
         and receipt["science_fits"] == 0 and receipt["wrong_1900_lock_count"] == 0
         and receipt["market_count"] == 20 and receipt["features"] == features(), "source contract")
    need(all(sha(p/n) == h for n,h in receipt["files"].items()), "source artifact changed")
    if not smoke:
        check=text_signed if portable else lambda path,h:sha(path)==h
        need(receipt["feature_missing_contract"] == NATIVE_NULLS and
             all(check(ROOT/n,h) for n,h in receipt["code_sha256"].items()), "native source code signature changed")
    if role=="stress":need(receipt["f14_frozen_sha256"]==F14_SHA,"wrong frozen F14")
    return p, receipt, {"receipt":sha(rec_path),"rows":receipt.get("slim_from_rows_sha256") or receipt["files"]["rows.parquet"],"schema":schema}

def source(role, smoke=False, *, portable=False):
    p,receipt,identity = source_manifest(role,smoke,portable=portable)
    f = pd.read_parquet(p/"rows.parquet")
    need(len(f)==receipt["rows"], "source row count")
    if not smoke:
        need(f.feature_missing_contract.eq(NATIVE_NULLS).all(), "mixed missing generations")
        # 离线/线上共享 finish_rows；检查缺失掩码，不以非零率冒充覆盖率。
        same=finish_rows(f, "live")
        need(f[features()].equals(same[features()]), "native mask and feature mismatch")
    return f,identity

def coverage(f):
    early=(f.kickoff_utc-pd.Timedelta(hours=4)).dt.floor("D")+pd.Timedelta(hours=11)
    qt=pd.to_datetime(f.quote_time,utc=True,format="mixed")
    delay=(f.kickoff_utc-qt).dt.total_seconds()/60
    need(qt.notna().all() and delay.ge(20).all(), "future quote")
    out={}
    for y,z in f.groupby("season",sort=True):
        idx=z.index
        obs=z.price_origin.eq("observed")
        by=z.drop_duplicates("match_id")
        ref=by.referee_valid.astype(str).str.lower().isin(["true","1"])
        out[y]=dict(fixtures=len(by),rows=len(z),true_quote_rows=int(obs.sum()),ref_confirmed=int(ref.sum()),
                    xi_model_available=int(by.has_live_xi_mask.eq(1).sum()),
                    xi_independent_at_t20=int(by.confirmed_xi_at_cutoff.eq(True).sum()),pitch_available=int(by.has_pitch_mask.eq(1).sum()),
                    main_market_fixtures={k:int(v) for k,v in z[obs].groupby("market_key").match_id.nunique().items()},
                    equal_1900_pct=float(100*qt.loc[idx].eq(early.loc[idx]).mean()),quote_age_median_min=float(delay.loc[idx].median()),
                    form_finite={c:int(z[c].notna().sum()) for c in DROP})
    return out

def eligible(f):
    # 一个机会池：训练、验证、历史阈值、容量分母及压力都独立先过滤第1–4轮。
    g=f.loc[guard.rounds(f).ge(5)].copy()
    return d.drop_negative_total_rows(g)[0]

def split(f, win):
    va=f.loc[f.season.eq(win[:7]) & f.kickoff_utc.dt.strftime("%Y-%m").eq(win[-7:])]
    end=pd.Timestamp(win[-7:]+"-01",tz="UTC")
    if len(va):end=min(end,va._decision.min())
    all_tr=f.loc[f._ready.lt(end) & f._decision.lt(end)]
    rolling=all_tr.loc[all_tr._ready.ge(end-pd.DateOffset(months=36))]
    if len(va):need(len(rolling)>=10000 and rolling.y_unb.nunique()==2 and not all_tr.match_id.isin(va.match_id).any(),"inadequate mature train slice")
    return rolling,all_tr,va,end

def formation(tr,va):
    # 只有可用且有变化的列才能谈删除信息。历史ESPN首发事实回填不等于实际T-20独立抓取。
    def evidence(x):
        ok=x.has_live_xi_mask.eq(1)
        return dict(xi_model_fixtures=int(x.loc[ok,"match_id"].nunique()),
                    xi_independent_at_t20=int(x.loc[x.confirmed_xi_at_cutoff.eq(True),"match_id"].nunique()) if "confirmed_xi_at_cutoff" in x else 0,
                    finite={k:int(x.loc[ok,k].notna().sum()) for k in DROP},
                    unique={k:int(x.loc[ok,k].nunique(dropna=True)) for k in DROP})
    a,b=evidence(tr),evidence(va)
    yes=any(a["unique"][k]>1 and b["unique"][k]>1 for k in DROP)
    return dict(train=a,valid=b,meaningful=yes)

def fit_code_paths():
    return {Path(m.__file__).relative_to(ROOT).as_posix():Path(m.__file__) for m in (d,rt,cd,b4,b4.base,b4.b3,guard,ev)} | {
        "frozen_predict":ROOT/"prediction/frozen_live_heads.py",
        "policy":ROOT/"products/policy.py","reference":EVIDENCE/"baseline_receipt.json"}

def fit_identity(src,smoke):
    return dict(source=src, config=cd.CFG_SHA, features=features(), seeds=list(SEEDS), card_seed=42,
               model="same DUAL_eq + C_resid_reg_xgb", round_min=5, card_history=["36m","all_mature_4_seasons"],
               clocks="provider recorded_at<=T-20; not real first-seen; native historical XI actual lineup fallback",smoke=smoke,
               active_sha=sha(ROOT/"model/registry/deployments/active.json"),
               code={k:sha(p) for k,p in fit_code_paths().items()})

def worker(smoke,threads,prepare_card=True,*,portable=False):
    global STATE
    f,src=source("dev",smoke,portable=portable)
    d.c.valid_source(f)
    cfg=b4.base.load_config(ROOT/"configs/research_base_v1.yaml")
    need(b4.base.semantic(cfg)==cd.CFG_SHA,"recipe changed")
    f=b4.base.prepare(f,"big5_live",cfg,allow_m008_floor_proxy=True)
    need(set(f.season)==set(COHORT),"missing development seasons")
    diag=coverage(f)
    f=eligible(f)
    # 报价配对理论先验仅依赖同场合约；整个开发池一次预处理，后续窗只是索引切片。
    card=b4.enrich(b4.contract_quotes(f.loc[f.mcat.eq("card")]),"B04_B_5state_init_score") if prepare_card else None
    state=fit_identity(src,smoke)
    STATE=(f,card,cfg,state,threads,diag)

def card_fit(tr,va,cols,cfg,*,freeze=None):
    # 复用同一平滑先验、两折前向和强约束残差树。只冻结最外层训练参数。
    import xgboost as xgb
    state,models={},[]
    if freeze is None:
        prior,proof=cd.smooth(tr,va,cols)
        p,folds=rt.predict_pair(tr,va,cols,cfg,prior,(rt.XGB,))
    else:
        scaler,solver=cd.StandardScaler,cd.minimize
        def save_scaler(*a,**k):
            s=scaler(*a,**k);state["scaler"]=s;return s
        def save_coef(*a,**k):
            v=solver(*a,**k);state["coef"]=v.x.reshape(len(cols)+1,5);return v
        with patch.object(cd,"StandardScaler",side_effect=save_scaler),patch.object(cd,"minimize",side_effect=save_coef):
            prior,proof=cd.smooth(tr,va,cols)
        x=b4._extract_f64(tr,cols)
        state["fill"]=np.nansum(x,axis=0)/np.maximum(1,np.isfinite(x).sum(0))
        s=state.pop("scaler");state["mean"]=s.mean_;state["scale"]=s.scale_
        train=xgb.train
        def save(*a,**k):
            model=train(*a,**k);models.append(model);return model
        with patch.object(xgb,"train",side_effect=save):
            p,folds=rt.predict_pair(tr,va,cols,cfg,prior,(rt.XGB,))
        need(len(models)==1,"unexpected card freeze fits")
        freeze.mkdir()
        np.savez(freeze/"prior.npz",**state)
        models[0].save_model(freeze/"xgb.json")
    need(proof["physical_head_fits"]==1 and len(folds)==2 and
         all(pd.Timestamp(q["max_ready"])<pd.Timestamp(q["first_held"]) for q in folds),"inner folds")
    return p[rt.XGB],folds

def dual_fit(tr,va,cols,cfg,seeds,threads,freeze=None,*,window_label=""):
    if freeze is None:
        p,mask,n=d.prepare(tr,va,cols,cfg,seeds,threads=threads,window_label=window_label)
        return d.validate_members(p,mask,va.unit.to_numpy()),n
    # 复用旧权威 fit_seed；从该次训练直接导出 Booster，重载线上唯一推理函数。
    import lightgbm as lgb
    import xgboost as xgb
    train=b4.enrich(b4.contract_quotes(tr),"B04_B_5state_init_score")
    va=b4.enrich(b4.contract_quotes(va),"B04_B_5state_init_score")
    mask=b4.geometry(train)[2]
    y=np.searchsorted(d.a.UNIT,tr.unit.to_numpy())
    prior=b4.causal_hist_freq_prior_fn(y,mask)
    unique,idx=np.unique(mask,return_index=True)
    freeze.mkdir()
    write(freeze/"prior.json",{"legal_mask_priors":{str(int(m)):list(v) for m,v in zip(unique,prior(train.iloc[idx],unique))}})
    predictions=[]
    for (exp,family),prefix in zip(d.MEMBERS,("b04b_lgbm_seed_","b04c_xgb_seed_")):
        cache={}
        for seed in seeds:
            m=lgb if family=="lightgbm" else xgb
            real=m.train; models=[]
            def capture(*args,**kw):
                obj=real(*args,**kw);models.append(obj);return obj
            with patch.object(m,"train",side_effect=capture):
                fn,n=b4.fit_seed(tr,exp,cols,cfg,seed,family,"cpu",train,_train_cache=cache)
            need(n==1 and len(models)==1,"dual freeze fits")
            z=models[0]
            (freeze/(prefix+str(seed))).write_bytes(z.model_to_string().encode() if family=="lightgbm" else bytes(z.save_raw(raw_format="ubj")))
            predictions.append(fn(va))
    got=predict(va,cols,assets(freeze),None,b4.geometry(va)[2],seeds=seeds)
    need(np.allclose(got,np.mean(predictions,axis=0),rtol=0,atol=1e-12),"frozen dual mismatch")
    return got,2*len(seeds)

def assets(path):
    return {p.name:p.read_bytes() for p in path.iterdir() if p.is_file()}

def prediction_meta(va,win):
    meta_cols=[c for c in dict.fromkeys(d.META+["quote_time","quote_timing","bookmaker","source_bookmaker","quote_timestamp","legal_mask"]) if c in va.columns]
    out=va[meta_cols].copy()
    if "quote_timing" not in out.columns:
        out["quote_timing"]="T-20"
    if "source_bookmaker" not in out.columns and "bookmaker" in out.columns:
        out["source_bookmaker"]=out["bookmaker"]
    if "quote_timestamp" not in out.columns and "quote_time" in out.columns:
        out["quote_timestamp"]=out["quote_time"]
    out["window_id"]=win
    return out

def smoke_slice(tr,all_tr,va):
    # 烟测抽整场，保留时间分布与全部互补盘口。
    ids=all_tr.match_id.drop_duplicates()
    keep=ids.iloc[np.linspace(0,len(ids)-1,min(len(ids),180),dtype=np.int64)]
    return tr.loc[tr.match_id.isin(keep)],all_tr.loc[all_tr.match_id.isin(keep)],va.loc[va.match_id.isin(va.match_id.drop_duplicates().iloc[:32])]

def fit_window(win, smoke=False, narrow=False, final=False):
    f,card,cfg,identity,threads,_=STATE
    t=time.monotonic()
    if final:
        all_tr=f.loc[f._ready.lt(END)&f._decision.lt(END)]
        tr=all_tr.loc[all_tr._ready.ge(END-pd.DateOffset(months=36))]
        va=tr.iloc[:64].copy()
        # 挑完整场次用作被冻结模型的回读验收，不触碰压力行。
        va=tr.loc[tr.match_id.isin(va.match_id)]
        cut=END
    else:
        tr,all_tr,va,cut=split(f,win)
    # 短烟测只抽整场，覆盖真实历史时间折，不冒充正式窗口指标。
    if smoke:
        tr,all_tr,va=smoke_slice(tr,all_tr,va)
    cols=identity["features"]; seeds=(42,) if smoke else SEEDS;seal=final or smoke
    # 验证市场几何同源；复用全池训练语义，仅牌专头替换。
    tc,vc,ac=(card.loc[card.index.intersection(x.index,sort=False)] for x in (tr,va,all_tr))
    need(len(tc)>0 and len(vc)>0 and len(ac)>0,"empty card window")
    dest=DEST/("smoke" if smoke else "formal")/win
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent,prefix=".window-") as td:
        stage=Path(td)/"sealed";stage.mkdir()
        out=prediction_meta(va,win)
        pcols=list(_FIVE_P);m=va.mcat.eq("card").to_numpy()
        folds={};counts=0
        with threadpool_limits(limits=1,user_api="blas"),threadpool_limits(limits=threads,user_api="openmp"),xgb_device_ctx(XGB_DEVICE),d.tree_threads(threads):
            dual,n=dual_fit(tr,va,cols,cfg,seeds,threads,stage/"dual54" if seal else None);counts+=n
            base,f1=card_fit(tc,vc,cols,cfg,freeze=stage/"card36" if seal else None);counts+=4
            same=tc.index.equals(ac.index)
            if same:
                alt=base;f2=f1
            else:
                alt,f2=card_fit(ac,vc,cols,cfg,freeze=stage/"cardall" if seal else None);counts+=4
            # 同一组逐行概率：非牌头绝不改变；如果训练历史相同则直接复用。
            for tag,cardp in (("base",base),("long",alt)):
                p=dual.copy();p[m]=cardp
                out[[tag+"_"+k for k in pcols]]=p
            folds.update(base=f1,long=f2)
            if narrow:
                cc=[k for k in cols if k not in DROP]
                p,n=dual_fit(tr,va,cc,cfg,seeds,threads,stage/"dual51" if seal else None);counts+=n
                z,folds["narrow"]=card_fit(tc,vc,cc,cfg,freeze=stage/"card51" if seal else None);counts+=4
                p[m]=z;out[["narrow_"+k for k in pcols]]=p
        legal=out.legal_mask.to_numpy(np.int64)
        for tag in ("base","long",* (("narrow",) if narrow else ())):
            rt.aa.check_probs(out[[tag+"_"+k for k in pcols]].to_numpy(),
                              (legal[:,None]&(1<<np.arange(5)))!=0,out.unit.to_numpy())
        if seal:
            x=b4.enrich(b4.contract_quotes(va),"B04_B_5state_init_score")
            for tag,du,ca,cc in [("base","dual54","card36",cols),("long","dual54","card36" if same else "cardall",cols)]+\
                    ([("narrow","dual51","card51",[k for k in cols if k not in DROP])] if narrow else []):
                p=predict(x,cc,assets(stage/du),assets(stage/ca),legal,seeds=seeds)
                need(np.allclose(p,out[[tag+"_"+k for k in pcols]].to_numpy(),rtol=0,atol=1e-12),"frozen official inference parity")
        out.to_parquet(stage/"predictions.parquet",index=False)
        mi=psutil.Process().memory_info()
        rec=dict(identity=identity,audit_env={k:version(k) for k in ("numpy","pandas","lightgbm","xgboost","scipy","scikit-learn","pyarrow")},
                 window=win,smoke=smoke,final=final,narrow=narrow,physical_fits=counts,illegal_mass=0,
                 train_rows=len(tr),all_train_rows=len(all_tr),valid_rows=len(va),rolling_card_rows=len(tc),all_card_rows=len(ac),identical_card_history=same,
                 cutoff=cut.isoformat(),max_ready=all_tr._ready.max().isoformat(),folds=folds,
                 seconds=round(time.monotonic()-t,2),peak_mib=round(getattr(mi,"peak_wset",mi.rss)/2**20,1),
                 files={p.relative_to(stage).as_posix():sha(p) for p in stage.rglob("*") if p.is_file()})
        write(stage/"receipt.json",rec);stage.rename(dest)
    return rec

def _norm_identity(ident):
    # 跨平台（本机/Colab/Kaggle）与瘦身包续跑不锁本机库版本号、调度壳与瘦身 receipt 哈希，仅校验原始数据 rows/配方/核心模型签名。
    out = {k: v for k, v in ident.items() if k != "libs"}
    if isinstance(out.get("code"), dict):
        out["code"] = {k: v for k, v in out["code"].items() if k != "runner"}
    if isinstance(out.get("source"), dict):
        out["source"] = {k: v for k, v in out["source"].items() if k != "receipt"}
    return out

def same_identity(signed,actual,*,portable=False):
    signed,actual=_norm_identity(signed),_norm_identity(actual)
    if portable:
        paths=fit_code_paths()
        need(set(signed["code"])==set(actual["code"])==set(paths)
             and all(text_signed(p,signed["code"][k]) and text_signed(p,actual["code"][k]) for k,p in paths.items())
             and all(text_signed(ROOT/"model/registry/deployments/active.json",x["active_sha"]) for x in (signed,actual)),
             "formal code/deployment signature mismatch")
        actual["code"]=signed["code"]
        actual["active_sha"]=signed["active_sha"]
    return signed==actual

def verified(win, identity, narrow, final=False, *, formal=None,portable=False):
    path=(DEST/"formal" if formal is None else formal)/win
    r=json.loads((path/"receipt.json").read_bytes())
    need(same_identity(r["identity"],identity,portable=portable) and r["window"]==win and not r["smoke"]
         and r["final"]==final and r["narrow"]==narrow and r["illegal_mass"]==0
         and r["physical_fits"]==14+4*(not r["identical_card_history"])+14*narrow
         and set(r["files"])=={p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file() and p!=path/"receipt.json"}
         and pd.Timestamp(r["max_ready"])<pd.Timestamp(r["cutoff"])
         and all(sha(path/k)==h for k,h in r["files"].items()), "resume identity/hash mismatch")
    return r

def formal_plan(formal,identity):
    # 由原评估签名锁定窗口清单，分片缺文件时立即停，避免把缺文件误当空窗。
    manifest=json.loads((formal/"evaluation"/"receipt.json").read_bytes())
    skipped=set(manifest["skipped_no_eligible_opportunity"])
    partitions=manifest["partition_sha"]
    active=[w for w in d.WINDOWS if w not in skipped]
    need(same_identity(manifest["identity"],identity,portable=True)
         and len(d.WINDOWS)==31 and len(active)==28 and len(skipped)==3 and skipped<=set(d.WINDOWS)
         and set(SIX)<=set(active) and set(partitions)==set(active)|{"freeze"}, "formal window manifest mismatch")
    return active,partitions,manifest["identity"]

def narrow_context(formal,win,identity,partitions,smoke):
    base=formal/win/"receipt.json"
    need(sha(base)==partitions[win],f"formal receipt changed: {win}")
    rec=verified(win,identity,win in SIX or win=="freeze",win=="freeze",formal=formal,portable=True)
    cols=[k for k in identity["features"] if k not in DROP]
    need(len(cols)==51 and set(DROP)<=set(identity["features"]), "51F feature contract")
    context=dict(schema="v4_t20_narrow31_v1",window=win,base_receipt=partitions[win],smoke=smoke,
                 features=cols,seeds=[42] if smoke else list(SEEDS),runner=d.code_sha(__file__))
    return rec,context

# 仅跳过展示列 quote_timing 校验前后预测完全等价，兼容已封存分片的旧 runner SHA。
COMPAT_NARROW_RUNNERS={"84c2d96f607737c1b9f3ad600189ed0140b67929117a568a322d55218a6a8c83"}

def verify_narrow(path,context,base):
    r=json.loads((path/"receipt.json").read_bytes())
    p=path/"predictions.parquet"
    smoke=context["smoke"]
    rc=r.get("context",{})
    ctx_ok=(isinstance(rc,dict)
            and {k:v for k,v in rc.items() if k!="runner"}=={k:v for k,v in context.items() if k!="runner"}
            and (rc.get("runner")==context.get("runner")
                 or ("runner" in context and rc.get("runner") in COMPAT_NARROW_RUNNERS)))
    need(ctx_ok and r["physical_fits"]==2*len(context["seeds"])+4
         and r["illegal_mass"]==0 and r["cutoff"]==base["cutoff"]
         and pd.Timestamp(r["max_ready"])<pd.Timestamp(r["cutoff"])
         and (smoke or all(r[k]==base[k] for k in ("valid_rows","train_rows","rolling_card_rows")))
         and r["files"]=={p.name:sha(p)} and {f.name for f in path.iterdir()}=={p.name,"receipt.json"},
         f"narrow31 resume identity/hash mismatch: {path.name}")
    return r

def align_narrow(base,meta):
    # 逐行核对同一合同、赔率和标签，跳过非核心展示列 quote_timing，确保附加概率不会落到另一场或另一盘口。
    need(base.match_id.dtype==meta.match_id.dtype==np.int64,"narrow31 requires int64 match_id")
    cols=[c for c in meta.columns if c!="quote_timing"]
    pd.testing.assert_frame_equal(base[cols].reset_index(drop=True),meta[cols].reset_index(drop=True),
                                  check_dtype=False,check_exact=True,obj="narrow31 signed rows")

def narrow_worker(source_root,threads,identity):
    global SOURCE
    SOURCE=source_root  # spawn 不会继承主进程的 --source-root 赋值。
    worker(False,threads,portable=True)
    need(same_identity(identity,STATE[3],portable=True),"source changed before narrow31")

def fit_narrow31(dest,formal,win,base,context):
    path=dest/win
    if path.exists():
        return verify_narrow(path,context,base)
    start=time.monotonic()
    f,card,cfg,_,threads,_=STATE
    tr,all_tr,va,cut=split(f,win)
    need((len(tr),len(va),cut.isoformat())==(base["train_rows"],base["valid_rows"],base["cutoff"]),
         f"narrow31 split differs from signed window: {win}")
    if context["smoke"]:
        tr,_,va=smoke_slice(tr,all_tr,va)
    tc,vc=(card.loc[card.index.intersection(x.index,sort=False)] for x in (tr,va))
    m=va.mcat.eq("card").to_numpy()
    need(len(tc)>0 and len(vc)>0 and va.index[m].equals(vc.index)
         and (context["smoke"] or len(tc)==base["rolling_card_rows"]), "narrow31 rolling card slice")
    out=prediction_meta(va,win)
    signed=pd.read_parquet(formal/win/"predictions.parquet",columns=list(out.columns))
    if context["smoke"]:
        signed=signed.loc[signed.match_id.isin(va.match_id)]
    align_narrow(signed,out)
    cols=context["features"]
    seeds=tuple(context["seeds"])
    with threadpool_limits(limits=1,user_api="blas"),threadpool_limits(limits=threads,user_api="openmp"),xgb_device_ctx(XGB_DEVICE):
        p,n=dual_fit(tr,va,cols,cfg,seeds,threads,window_label=win)
        print(f"[{time.strftime('%H:%M:%S')}] {win} [{n}/{n+4}] 双树完成，开始牌头，已用 {time.monotonic()-start:.1f}s",flush=True)
        with d.tree_threads(threads):
            p[m],folds=card_fit(tc,vc,cols,cfg)
    legal=out.legal_mask.to_numpy(np.int64)
    rt.aa.check_probs(p,(legal[:,None]&(1<<np.arange(5)))!=0,out.unit.to_numpy())
    need(n==2*len(seeds),"narrow31 dual fit count")
    out[NARROW_PROBS]=p
    with TemporaryDirectory(dir=dest,prefix=".window-") as td:
        stage=Path(td)/"sealed";stage.mkdir()
        pred=stage/"predictions.parquet"
        out.to_parquet(pred,index=False)
        rec=dict(context=context,physical_fits=n+4,illegal_mass=0,cutoff=cut.isoformat(),max_ready=tr._ready.max().isoformat(),
                 train_rows=len(tr),valid_rows=len(va),rolling_card_rows=len(tc),folds=folds,
                 seconds=round(time.monotonic()-start,2),xgb_device=XGB_DEVICE,
                 audit_env={k:version(k) for k in ("numpy","pandas","lightgbm","xgboost","scipy","scikit-learn","pyarrow")},
                 files={pred.name:sha(pred)})
        write(stage/"receipt.json",rec)
        try:
            stage.rename(path)
        except OSError:
            if not path.is_dir():
                raise
            # 同一分片若被两个进程补跑，保留先发布且验签通过的结果。
            return verify_narrow(path,context,base)
    return rec

def preflight(smoke,threads):
    worker(smoke,threads,False)
    f,_,_,identity,_,diag=STATE
    checks={}
    for w in d.WINDOWS:
        tr,ac,va,_=split(f,w)
        checks[w]=dict(train_rows=len(tr),all_rows=len(ac),valid_rows=len(va),formation=formation(tr,va),
                       extra_card_rows=int(ac.mcat.eq("card").sum()-tr.mcat.eq("card").sum()))
    allow51=all(checks[w]["formation"]["meaningful"] for w in SIX)
    planned=14*(sum(q["valid_rows"]>0 for q in checks.values())+1)+4*(sum(q["valid_rows"]>0 and q["extra_card_rows"]>0 for q in checks.values())+1)+14*7*allow51
    print(json.dumps(dict(identity=identity,coverage=diag,windows=checks,allow51=allow51,physical_fits=0,
                          planned_fit_upper_bound=planned),ensure_ascii=False),flush=True)
    return allow51,checks

def pressure(identity,narrow,rec,*,formal=None,base_only=False):
    # 先核全部冻结权重；压力输入在本函数前从未读取。
    z,source_id=source("stress",portable=base_only)
    need(set(z.season)=={STRESS} and z.decision_at.ge(END).all() and z.quote_time.le(z.decision_at).all(),"pressure role/clock")
    z=eligible(z)
    g=guard.s.prepare(z)
    f=b4.enrich(b4.contract_quotes(g),"B04_B_5state_init_score")
    folder=(DEST/"formal" if formal is None else formal)/"freeze"
    out=g.copy()
    arms=[("base","dual54","card36",features())]
    if not base_only:
        arms.append(("long","dual54","card36" if rec["identical_card_history"] else "cardall",features()))
    if narrow:
        arms.append(("narrow","dual51","card51",[k for k in features() if k not in DROP]))
    for tag,dual,card,cols in arms:
        p=predict(f,cols,assets(folder/dual),assets(folder/card),g.legal_mask.to_numpy(np.int64))
        rt.aa.check_probs(p,(g.legal_mask.to_numpy(np.int64)[:,None]&(1<<np.arange(5)))!=0,g.unit.to_numpy())
        out[[tag+"_"+k for k in _FIVE_P]]=p
    return out,source_id

def reference(*,portable=False):
    # 复制轻量原始证据以消除对另一个 worktree 的运行依赖；不改任何基线数字。
    rec=json.loads((EVIDENCE/"baseline_receipt.json").read_bytes())
    need(rec["windows"]==list(SIX),"wrong V3.4 windows")
    check=text_signed if portable else lambda path,h:sha(path)==h
    need(check(ROOT/"model/registry/deployments/active.json","9fa28881b2d6a3cca3cf278d06808ce19d682d0039589adfcf60977c87bdc2ac"),
         "active deployment identity changed")
    rows=[]
    for n,h in ev.SPEC.items():
        p=EVIDENCE/n
        need(check(p,h),"archived baseline checksum")
        a=pd.read_csv(p);b=a[a.iloc[:,0].str.startswith("现役 V3.4 原生")]
        need(len(b)==1,"no unique V3.4 reference")
        row=b.iloc[0].to_dict();row[a.columns[0]]+="〔旧盘口，独立参照〕";rows.append(row)
    return rows

def report(identity,allow51,recs,checks,*,formal=None,supplements=None):
    extended=supplements is not None
    formal=DEST/"formal" if formal is None else formal
    pdir=DEST/NARROW31 if extended else formal
    dest=pdir/"evaluation"
    partitions={w:sha(formal/w/"receipt.json") for w in recs}
    if extended:
        partitions.update({f"{NARROW31}/{w}":sha(pdir/w/"receipt.json") for w in supplements})
        identity=_norm_identity(identity)
    def verify_report():
        r=json.loads((dest/"receipt.json").read_bytes())
        need(r["identity"]==identity and r["partition_sha"]==partitions
             and r["stress_source"]["receipt"]==sha(SOURCE/"stress"/"receipt.json")
             and all(sha(dest/k)==h for k,h in r["files"].items()),"evaluation changed")
    if dest.exists():
        verify_report()
        return
    parts=[]
    for w in d.WINDOWS:
        if w not in recs:
            continue
        part=pd.read_parquet(formal/w/"predictions.parquet")
        if extended:
            if w in supplements:
                extra=pd.read_parquet(pdir/w/"predictions.parquet")
                align_narrow(part,extra.drop(columns=NARROW_PROBS))
                part[NARROW_PROBS]=extra[NARROW_PROBS].to_numpy()
            need(len(part)==recs[w]["valid_rows"] and part.window_id.eq(w).all()
                 and np.isfinite(part[NARROW_PROBS].to_numpy()).all(),f"incomplete narrow31 probabilities: {w}")
        parts.append(part)
    g=pd.concat(parts,ignore_index=True)
    g=guard.s.prepare(g)
    z,stress_id=pressure(identity,allow51,recs["freeze"],formal=formal,base_only=extended)
    q=pd.concat([g,z],ignore_index=True)
    obs=guard.verify_scope(q);rows=[];obsrows=[];picked=[];stressrows=[]
    for tag,name in zip(("base","long","narrow"),NAMES):
        if extended and tag=="long":
            continue
        if tag=="narrow" and not allow51:
            rows.append({guard.s.NEW[0]:name+"〔阵型不可识别，停训〕",guard.s.NEW[-1]:"未拟合/未评估"})
            obsrows.append({ev.OBS[0]:name+"〔停训〕"})
            continue
        prob=q[[tag+"_"+k for k in _FIVE_P]].to_numpy(copy=True)
        if tag=="narrow" and not extended:
            # 六窗干预：非干预月沿用同源54F成熟历史；不称51F全31窗策略。
            other=q.season.isin(DEV)&~q.window_id.isin(SIX)
            prob[other]=q.loc[other,["base_"+k for k in _FIVE_P]].to_numpy()
        need(np.isfinite(prob).all(),"incomplete probabilities")
        f=q[guard.deep._input_fields(q)].assign(rowid=q.index.to_numpy(np.int64),ev_unit=prob@d.a.UNIT)
        f[list(_FIVE_P)]=prob;f=mirror_five_state(f)
        for scope,idx in (("all",q.index),("observed_only",q.index[obs])):
            ids,_=guard.select_rows(f.loc[idx],.70)
            pick=q.loc[ids]
            stress=pick.loc[pick.season.eq(STRESS)]
            st=guard.p.stats(stress)
            stressrows.append(dict(arm=name,pool=scope,n=st["n"],unbeaten_pct=100*st["unb"] if len(stress) else None,
                                   pure_unit=st["pure"],actual_water=st["w"],pure_dd=st["dd"],actual_water_dd=st["wdd"],
                                   roi_pct=100*st["roi"] if len(stress) else None))
            pressure_text=f"{st['n']}单 · {100*st['unb']:.2f}% · {st['pure']:+g}U / {st['w']:+.2f}W" if len(stress) else "0单（独立重放）"
            picked.append(pick[d.s.KEY+["season","unit","hk_odds","pnl_w","decision_at"]].assign(arm=tag,pool=scope))
            for desc,wins in [("共同6窗",SIX)]+([("31窗",d.WINDOWS)] if extended or tag!="narrow" else []):
                valid=pick.loc[pick.season.isin(DEV)&pick.window_id.isin(wins)]
                pool=q.loc[idx].loc[lambda x:x.season.isin(DEV)&x.window_id.isin(wins)]
                weeks=guard.p.source_denoms(pool)[scope]["weeks"]
                row=guard.row15(name+" · "+desc,valid,weeks,pressure_text)
                if scope=="all":rows.append(row)
                else:obsrows.append(dict(zip(ev.OBS,[row[guard.s.NEW[0]],len(valid),row["不败率"],row["纯 unit"],row["实水 PnL"],row["实际 ROI"]])))
    ref=reference(portable=extended);rows.append(ref[0]);obsrows.append(ref[1])
    with TemporaryDirectory(dir=pdir,prefix=".eval-") as td:
        stage=Path(td)/"ready";stage.mkdir()
        pd.DataFrame(rows,columns=guard.s.NEW).to_csv(stage/"all15.csv",index=False,encoding="utf-8-sig",float_format="%.2f")
        pd.DataFrame(obsrows,columns=ev.OBS).to_csv(stage/"observed6.csv",index=False,encoding="utf-8-sig",float_format="%.2f")
        pd.DataFrame(stressrows).to_csv(stage/"pressure_both.csv",index=False,encoding="utf-8-sig",float_format="%.2f")
        pd.concat(picked,ignore_index=True).to_parquet(stage/"selected.parquet",index=False)
        fits=supplements if extended else recs
        write(stage/"receipt.json",dict(identity=identity,stress_source=stress_id,pressure_for_selection=False,actual_fits=sum(x["physical_fits"] for x in fits.values()),
              skipped_no_eligible_opportunity=[w for w,c in checks.items() if c["valid_rows"]==0],
              partition_sha=partitions,files={p.name:sha(p) for p in stage.iterdir()}))
        try:
            stage.rename(dest)
        except OSError:
            if not extended or not dest.is_dir():
                raise
            verify_report()

def run_narrow31(args,formal):
    global STATE
    begin=time.monotonic()
    requested={w.strip() for w in args.windows.split(",") if w.strip()} if args.windows else set(d.WINDOWS)
    need(requested and requested<=set(d.WINDOWS)|{"freeze"},"unknown narrow31 window")
    print(f"[{time.strftime('%H:%M:%S')}] [0/?] 核对原生开发底表和正式窗口签名",flush=True)
    _,_,src=source_manifest("dev",portable=True)
    identity=fit_identity(src,False)
    active,partitions,identity=formal_plan(formal,identity)
    targets=[w for w in active if w in requested and w not in SIX]
    if args.narrow_smoke:
        need(len(requested)==len(targets)==1,"narrow31 smoke requires one unsigned window")
    dest=DEST/("smoke_51f_31w" if args.narrow_smoke else NARROW31)
    dest.mkdir(parents=True,exist_ok=True)
    jobs={};supplements={}
    for w in targets:
        base,context=narrow_context(formal,w,identity,partitions,args.narrow_smoke)
        if (dest/w).exists():
            supplements[w]=verify_narrow(dest/w,context,base)
        else:
            jobs[w]=(base,context)
    total=len(targets)
    print(f"[{time.strftime('%H:%M:%S')}] [{len(supplements)}/{total}] 签名通过，待补 {len(jobs)} 窗，已用 {time.monotonic()-begin:.1f}s",flush=True)
    def done(w,r):
        supplements[w]=r
        n=len(supplements)
        eta=r["seconds"]*(total-n)/min(args.workers,max(1,total-n))
        print(f"[{time.strftime('%H:%M:%S')}] [{n}/{total}] {w} {r['seconds']}s fits={r['physical_fits']}，预计剩余 {eta:.0f}s",flush=True)

    if jobs and args.workers==1:
        narrow_worker(SOURCE,args.threads,identity)
        for w,(base,context) in jobs.items():
            done(w,fit_narrow31(dest,formal,w,base,context))
        STATE=None
    elif jobs:
        ex=ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),
                               initializer=narrow_worker,initargs=(SOURCE,args.threads,identity))
        try:
            pending={ex.submit(fit_narrow31,dest,formal,w,base,context):w for w,(base,context) in jobs.items()}
            for job in as_completed(pending):
                done(pending[job],job.result())
        except BaseException:
            ex.shutdown(wait=False,cancel_futures=True)
            raise
        else:
            ex.shutdown(wait=True)
    if args.skip_report or args.narrow_smoke:
        return

    missing=[w for w in active if w not in SIX and not (dest/w/"receipt.json").is_file()]
    need(not missing,f"WAIT_NARROW31: 缺少正式补跑窗口 {', '.join(missing)}")
    print(f"[{time.strftime('%H:%M:%S')}] [0/1] 开始同窗汇总及冻结压力推理",flush=True)
    recs={}
    for w in (*active,"freeze"):
        base,context=narrow_context(formal,w,identity,partitions,False)
        recs[w]=base
        if w not in SIX and w!="freeze" and w not in supplements:
            supplements[w]=verify_narrow(dest/w,context,base)
    checks={w:{"valid_rows":recs[w]["valid_rows"] if w in recs else 0} for w in d.WINDOWS}
    report(identity,True,recs,checks,formal=formal,supplements=supplements)
    print(f"[{time.strftime('%H:%M:%S')}] [1/1] 评估已验签，累计 {time.monotonic()-begin:.1f}s",flush=True)

def main():
    global STATE, SOURCE, DEST
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--mode",choices=("preflight","smoke","full","narrow31"),default="preflight")
    p.add_argument("--workers",type=int,default=2);p.add_argument("--threads",type=int,default=6)
    p.add_argument("--windows",default="",help="逗号分隔的分片窗口列表（含 freeze）；空表示全量")
    p.add_argument("--skip-report",action="store_true",help="分片节点只产出窗口文件，跳过最终汇总报告")
    p.add_argument("--source-root",type=Path);p.add_argument("--dest-root",type=Path)
    p.add_argument("--formal-root",type=Path,help="narrow31 只读签名目录，默认优先使用输出根下的 formal")
    p.add_argument("--narrow-smoke",action="store_true",help="narrow31 单窗整场抽样，只写独立烟测目录")
    p.add_argument("--xgb-device",choices=("auto","cpu","cuda"),default=os.environ.get("V4_XGB_DEVICE","auto"),help="XGBoost 训练设备：auto（自动探测 CUDA 优先 GPU）/ cpu / cuda")
    args=p.parse_args()
    global XGB_DEVICE
    XGB_DEVICE = resolve_xgb_device(args.xgb_device)
    os.environ["V4_XGB_DEVICE"] = XGB_DEVICE
    if args.source_root:SOURCE=args.source_root
    if args.dest_root:DEST=args.dest_root
    need((args.workers,args.threads) in ((2,6),(3,4),(4,3),(1,6),(1,4),(1,2),(2,2)) and args.workers*args.threads<=12,"CPU budget")
    if args.mode=="narrow31":
        local=DEST/"formal"
        run_narrow31(args,args.formal_root or (local if local.is_dir() else FORMAL))
        return
    if args.mode=="smoke":
        worker(True,args.threads);print(fit_window(SIX[-1],smoke=True),flush=True);return
    narrow,checks=preflight(False,args.threads)
    if args.mode=="preflight":return
    if not args.skip_report:
        need((SOURCE/"stress"/"receipt.json").is_file(),"WAIT_SOURCE: 完整压力代际尚未发布，避免先拟合后卡住")
    identity=STATE[3];STATE=None
    req_wins={x.strip() for x in args.windows.split(",") if x.strip()} if args.windows else None
    recs={};missing=[]
    active_wins=[w for w in d.WINDOWS if checks[w]["valid_rows"]>0]
    target_wins=[w for w in active_wins if req_wins is None or w in req_wins]
    for w in target_wins:
        n=narrow and w in SIX
        if (DEST/"formal"/w).exists():recs[w]=verified(w,identity,n)
        else:missing.append(w)
    begin=time.monotonic()
    if missing:
        if args.workers == 1:
            # 单 worker（如 Colab 12GB RAM）直接在主进程原地运行，避免 spawn 子进程多复制一份 25 万行底表导致 OOM。
            worker(False, args.threads)
            for w in missing:
                r = fit_window(w, narrow=narrow and w in SIX)
                recs[r["window"]] = r; n = len(recs)
                print(f"[{time.strftime('%H:%M:%S')}] [{n}/{len(target_wins)}] {r['window']} {r['seconds']}s fits={r['physical_fits']} ETA~{(time.monotonic()-begin)*(len(target_wins)-n)/max(1,n):.0f}s", flush=True)
            STATE = None
        else:
            ex=ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context("spawn"),initializer=worker,initargs=(False,args.threads))
            try:
                jobs={ex.submit(fit_window,w,narrow=narrow and w in SIX):w for w in missing}
                for job in as_completed(jobs):
                    r=job.result();recs[r["window"]]=r;n=len(recs)
                    print(f"[{time.strftime('%H:%M:%S')}] [{n}/{len(target_wins)}] {r['window']} {r['seconds']}s fits={r['physical_fits']} ETA~{(time.monotonic()-begin)*(len(target_wins)-n)/max(1,n):.0f}s",flush=True)
            except BaseException:
                ex.shutdown(wait=False,cancel_futures=True);raise
            else:ex.shutdown(wait=True)
    need_freeze = (req_wins is None) or ("freeze" in req_wins)
    if need_freeze:
        if (DEST/"formal"/"freeze").exists():recs["freeze"]=verified("freeze",identity,narrow,True)
        else:
            worker(False, min(12,args.workers*args.threads))
            need(_norm_identity(STATE[3])==_norm_identity(identity),"source changed before freeze")
            recs["freeze"]=fit_window("freeze",narrow=narrow,final=True);STATE=None
    if not args.skip_report:
        for w in active_wins:
            if w not in recs:recs[w]=verified(w,identity,narrow and w in SIX)
        if "freeze" not in recs:recs["freeze"]=verified("freeze",identity,narrow,True)
        report(identity,narrow,recs,checks)
if __name__=="__main__":main()

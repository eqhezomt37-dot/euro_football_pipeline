"""严格 T-20 牌盘诊断。冻结 L/D 是基线；单域重拟是新配方，永不冒充历史六族。"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from scripts import kaggle_m3_batch4_runner as b4
from scripts import v34_phase1a_evaluate as ev
from scripts import v34_phase1a_train as t
from scripts import v34_phase1b as b
from scripts import v34_phase1b_contract as c
from scripts import v34_phase1b_fusion_0fit as fusion

OUT = t.ROOT / "artifacts/v4_cards_catchup"
PACK = t.ROOT / "artifacts/m3_final_val/t20_pack"
CERT = "295f80ffe22bab307a2853207e59bd712c1b8cd74d36850ca00e40c9f5a9cafd"
PACK_SHA = "223d317e728d4551851249e07a0e1328c95b62e7b371f3ddd8c32e26ad1c4b36"
CFG_SHA = "73122db62d5eb1f3ed7d2f2bd3531a3722a74ca45e4fed34f3cba3e7b96d3e69"
L, D, S, F = fusion.L, fusion.D, "CardSmooth", "D+CardSmooth50"
FA = tuple(t.SPEC.family_weights)
check = t.check


def checked_inputs():
    r = c.read(c.OUT/c.RECEIPT)
    check(r["contract_sha256"] == CERT == c.fingerprint({k:v for k,v in r.items() if k!="contract_sha256"})
          and r["windows"] == list(c.WINDOWS), "changed frozen Phase1B contract")
    portal = c.OUT/"tt_s_only/full_31w_evaluation/complete.json"
    check(t.sha_file(portal)==fusion.SIGNED_EVALUATION, "changed frozen baseline evaluation")
    pack = PACK/"big5_live_dev_clean.parquet"; cfg=b4.base.load_config(PACK/"research_base_v1.yaml")
    z=c.read(PACK/"manifest.json")
    check(z["source_parquet_sha256"]==r["t_source_sha256"]==t.sha_file(t.ROOT/c.T_PATH)
          and z["clock_semantics"]=="strict_t20_rebuilt_4season" and z["tracks"]["big5_live"]["sha256"]==PACK_SHA
          and set(z["tracks"]["big5_live"]["seasons"])==set(t.DEV)
          and b4.base.semantic(cfg)==CFG_SHA, "changed strict source/pack/config")
    for rel in t.D_FILES:
        p=t.ROOT/rel; rec=c.read(p.with_suffix(".receipt.json")); ident=rec["identity"]
        check(rec["status"]=="DONE" and ident["data_sha256"]==PACK_SHA and ident["config_sha256"]==CFG_SHA
              and len(ident["seeds"])==5 and t.sha_file(p)==r["d_sources"][rel], "D arm identity drift")
    # 冻结哈希与 season-only 元数据双保险；非 Dev 表在打开特征/标签前拒绝。
    for p in (pack,t.ROOT/c.T_PATH,*(t.ROOT/v for v in t.D_FILES)):
        check(set(pq.read_table(p,columns=["season"]).column(0).unique().to_pylist())<=set(t.DEV),
              "exposure or unknown season")
    return r,pack,cfg


def frozen(w,r):
    if w in t.WINDOWS:
        wd=t.OUT/w
        check(c.verify_window(wd,w)==r["reused"][w], "old anchor identity differs")
        pp=wd/"predictions.parquet"
        a=pd.read_parquet(pp,filters=[("arm","in",[L,D])])
        left=a[a.arm.eq(L)]; saved=a[a.arm.eq(D)]
    else:
        wd=c.OUT/"tt_s_only"/w
        check(b.strict_verified(w,wd.parent,r), "missing or changed TT-S")
        pp=wd/"TT-S.parquet";left=pd.read_parquet(pp);saved=None
    check(left.window_id.eq(w).all() and left.arm.eq(L).all() and len(left)==r["records"][w]["t20_rows"],
          "bad frozen L identity")
    right=t.d_pred(left.assign(unit=left.pure_unit,_when=left.decision_at),w,t.ROOT)
    if saved is not None:
        cols=[*ev.KEY,"score","score_raw",*t.PROBS]
        pd.testing.assert_frame_equal(saved[cols].sort_values(ev.KEY).reset_index(drop=True),
            right[cols].sort_values(ev.KEY).reset_index(drop=True),check_exact=True)
    x=fusion.align(left,right)
    keys=x.loc[x.mcat.eq("card"),ev.KEY]
    idx=pd.MultiIndex.from_frame(keys)
    dprobs=right.set_index(ev.KEY).loc[idx,t.PROBS].to_numpy()
    x=x.loc[x.mcat.eq("card")].reset_index(drop=True)
    check(np.allclose(dprobs@t.UNIT,x[D],rtol=0,atol=2e-15),"D projection mismatch")
    return x,dprobs,{"file":str(pp.relative_to(t.ROOT)),"sha256":t.sha_file(pp),
                     "d_probability_reference":("reconstructed_vs_archived_exact" if saved is not None
                                                else "reconstructed_from_signed_member_oof"),
                     "strict_rows_before_card_filter":len(left)}


def fit_boundary(tr,va,w):
    check(len(tr)>0 and len(va)>0 and not tr.empty and set(tr.mcat)==set(va.mcat)=={"card"},
          "wrong market subset")
    for f in (tr,va):
        check(f.match_id.dtype==np.dtype("int64") and f.match_id.gt(0).all() and f.season.isin(t.DEV).all()
              and f._decision.eq(f.kickoff_utc-pd.Timedelta(minutes=20)).all(), "ID, season or strict clock")
    cut=min(pd.Timestamp(w.split("_")[1]+"-01",tz="UTC"),va._decision.min())
    check(not set(tr.match_id).intersection(va.match_id) and tr._ready.notna().all() and tr._ready.lt(cut).all()
          and tr.kickoff_utc.add(pd.Timedelta(minutes=150)).le(tr._ready).all()
          and va.kickoff_utc.dt.strftime("%Y-%m").eq(w.split("_")[1]).all()
          and va.season.eq(w.split("_")[0]).all(), "maturity, fixture or window leakage")
    return cut


def align_candidate(va,x,w):
    y=va.assign(window_id=w,market_key=va.market,side_tag=va.side).set_index(ev.KEY,verify_integrity=True)
    idx=pd.MultiIndex.from_frame(x[ev.KEY])
    check(idx.is_unique and idx.symmetric_difference(y.index).empty,"candidate and anchors have different card rows")
    q=y.loc[idx]
    for a,bb in (("line","line"),("unit","pure_unit"),("hk_odds","hk_odds"),("season","season"),
                 ("_decision","decision_at"),("kickoff_utc","kickoff_utc")):
        check(np.array_equal(q[a].to_numpy(),x[bb].to_numpy()),"candidate alignment conflict: "+a)
    return y.index.get_indexer(idx)


def log_prior(f):
    # 与 B04_B 同一输入／逐行缺失回退；不使用赛果。绝不从市场缺供推导一个正态概率。
    bits=(b4.geometry(f)[2][:,None] & (1<<np.arange(5)))>0
    p=f[b4.MP].to_numpy(dtype="float64",copy=True)
    missing=~np.isfinite(p).all(axis=1); p[missing]=bits[missing]/bits[missing].sum(axis=1,keepdims=True)
    check(np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-8,rtol=0),"bad B04_B prior")
    return np.log(np.maximum(p,1e-35)),bits,int(missing.sum())


def smooth(tr,va,cols):
    """预注册：B04_B 五态 CE+理论先验偏置。线性残差，训练内标准化和均值填补，固定 L2=0.10。"""
    p0,bits,missing=log_prior(tr); p1,bits1,missing1=log_prior(va)
    y=np.searchsorted(t.UNIT,tr.unit.to_numpy())
    check(tr.unit.isin(t.UNIT).all() and bits[np.arange(len(tr)),y].all(), "invalid label/grid")
    xx=b4._extract_f64(tr,cols); vv=b4._extract_f64(va,cols)
    # 全缺列取 0，其他 NaN 经训练均值填补；验证缺失不能改变训练均值或方差。
    finite=np.isfinite(xx)
    check(not np.isinf(xx).any() and not np.isinf(vv).any(),"infinite feature")
    means=np.nansum(xx,axis=0)/np.maximum(1,finite.sum(axis=0))
    xx=np.where(finite,xx,means); scale=StandardScaler().fit(xx)
    xx=np.column_stack([scale.transform(xx),np.ones(len(tr))])
    vv=np.column_stack([scale.transform(np.where(np.isfinite(vv),vv,means)),np.ones(len(va))])
    def objective(flat):
        w=flat.reshape(xx.shape[1],5); z=xx@w+p0
        loss=(logsumexp(z,axis=1)-z[np.arange(len(y)),y]).mean()+.05*np.square(w[:-1]).sum()
        d=softmax(z,axis=1);d[np.arange(len(y)),y]-=1
        grad=xx.T@d/len(y);grad[:-1]+=.1*w[:-1]
        return loss,grad.ravel()
    sol=minimize(objective,np.zeros(xx.shape[1]*5),jac=True,method="L-BFGS-B",
                 options={"maxiter":150,"gtol":1e-7,"ftol":1e-10})
    check(sol.success, "card smooth solver did not converge: "+str(sol.message))
    logits=vv@sol.x.reshape(xx.shape[1],5)+p1
    p=b4._restrict(softmax(logits,axis=1),b4.geometry(va)[2])
    check(np.isfinite(p).all() and (p>=0).all() and (p[~bits1]==0).all()
          and np.allclose(p.sum(axis=1),1,atol=1e-12,rtol=0), "invalid five-state output")
    return p,{"physical_head_fits":1,"optimizer_iterations":int(sol.nit),
              "prior_fallback_train":missing,"prior_fallback_valid":missing1,"l2":.1,"objective":"B04_B_CE_linear_offset"}

def family_scores(raw, scales, spec=t.SPEC):
    """按冻结的「每视角×族尾段 SD → 裁剪 → 视角等权」提取族分。禁止从已聚合分反解。"""
    views,fw=tuple(spec.views),dict(spec.family_weights)
    check(set(raw)=={(v,f) for v in views for f in fw},"missing view/family trace")
    scores={}
    for f in fw:
        vv=[]
        for v in views:
            arr=np.asarray(raw[v,f],dtype=float).reshape(-1)
            sd=float(scales["view_family_sd"].get(f"{v}|{f}",np.nan))
            check(np.isfinite(sd) and sd>0 and np.isfinite(arr).all(),"missing/nonfinite source scale or raw")
            vv.append(np.clip(arr/max(sd,1e-6),-3,3))
        scores[f]=np.mean(vv,axis=0)
    for name,fs in (("NonTree",("lin_reg","cls_bt","krr_nys")),("Tree",("lgb_reg","xgb_reg","lgb_cls")),
                    ("All",tuple(fw))):
        scores[name]=sum(fw[f]*scores[f] for f in fs)/sum(fw[f] for f in fs)
    return scores


def exact_gate(actual,anchor):
    """仅相同端点、同键、同序且逐值相等才准称历史分量；不调容差救回失败重建。"""
    actual,anchor=map(np.asarray,(actual,anchor))
    check(actual.shape==anchor.shape and np.isfinite(actual).all() and np.array_equal(actual,anchor),
          "BLOCKED: reconstructed score_raw is not frozen L-TT-S")


def card_counterfactual(w,r,x,*,mini=False):
    # 仅牌训练和牌尾段标尺，故前缀、抖动序列、L1c、ref_round 和 SD 均未必是历史配方；
    # 所有结果永久加 CF 标签，即使偶然同值也不反推原始训练身份。
    tr,va,head,tail,cut=t.strict_source(t.ROOT,w,r)
    ct=tr.loc[tr.mcat.eq("card")].copy()
    hv=ct.index.isin(head); tv=ct.index.isin(tail)
    if mini:
        # 小样本只按时钟/市场结构选：固定最早18个可估计 C1 的head及10个tail比赛，不看标签。
        canonical=ct.kind.ne("hcap") & ct.side_tag.eq("over")
        ids=list(ct.loc[hv & canonical].sort_values(["kickoff_utc","match_id"],kind="stable").match_id.unique()[:18])
        ids+=list(ct.loc[tv & canonical].sort_values(["kickoff_utc","match_id"],kind="stable").match_id.unique()[:10])
        check(len(set(ids))==28,"mini fixture support for C1 canonical over rows missing")
        ct=ct.loc[ct.match_id.isin(ids)];hv=ct.index.isin(head);tv=ct.index.isin(tail)
    cv=va.loc[va.mcat.eq("card")].reset_index(drop=True);ct=ct.reset_index(drop=True)
    # 得晚于尾段决策时点的边界行可用于最终模型，不能硬塞进 head 或 cal-tail。
    check(hv.any() and tv.any() and not (hv&tv).any()
          and ct.loc[hv,"_ready"].max()<ct.loc[tv,"_when"].min()
          and ct._ready.max()<cut<=cv._when.min(),"card CF prefix leakage")
    base=t.vr.make_v34_score_stages; capture={}; counts={"physical_group_fits":0}
    def hook(*aa,**kk):
        stage=base(*aa,**kk)
        def fit_scale(*args,**kwargs):
            scale=stage.fit_scale(*args,**kwargs); bundle=scale.bundle
            def traced(raw,meta):
                capture.update(family_scores(raw,scale.ref_scales))
                output=bundle(raw,meta)
                check(np.allclose(capture["All"],output["score_raw_odd"],rtol=0,atol=2e-15),
                      "CF contributions do not recompose their own authoritative aggregate")
                return output
            scale.bundle=traced
            return scale
        return replace(stage,fit_scale=fit_scale)
    import sys
    class Milestones:
        """原训练器每个 cell 输出的日志合并为四个可读里程碑，不遮蔽异常。"""
        def __init__(self):self.n=0;self.zero=self.last=time.perf_counter()
        def write(self,text):
            if " 36/36 " in text:
                self.n+=1; now=time.perf_counter(); elapsed=now-self.zero
                print(f"[{self.n}/4] {w} 牌单域种子/拟合阶段 DONE | 本步 {now-self.last:.1f}s | 预计剩余 {elapsed*(4-self.n)/self.n:.1f}s",file=sys.__stdout__,flush=True)
                self.last=now
            return len(text)
        def flush(self):pass
    with patch.object(t.vr,"make_v34_score_stages",hook), contextlib.redirect_stdout(Milestones()):
        pred=t.train(w,"TT-S",(ct,cv,ct.index[hv],ct.index[tv],cut),{L:(t.T20,cv)},None,counts)[0]
    si=pd.MultiIndex.from_frame(pred[ev.KEY]); idx=pd.MultiIndex.from_frame(x[ev.KEY])
    check(si.is_unique and idx.symmetric_difference(si).empty,"card CF validation keys")
    ii=si.get_indexer(idx); frozen_l=x[L].to_numpy()
    dd=np.abs(pred.score_raw.to_numpy()[ii]-frozen_l)
    try:
        exact_gate(pred.score_raw.to_numpy()[ii],frozen_l); parity="equal_scores_only_not_identity"
    except ValueError:
        parity="BLOCKED_different_card_only_estimand"
    return {("MINI-CF-" if mini else "CF-")+k:v[ii] for k,v in capture.items()},dict(physical_group_fits=counts["physical_group_fits"],
        validation_mode=("plumbing_only_28_training_fixtures" if mini else "full_window_card_only_counterfactual"),
        exact_historical_decomposition="BLOCKED_no_frozen_36_components_or_scales",proxy_vs_frozen_parity=parity,
        different_rows=int(np.count_nonzero(dd)),max_abs_diff=float(dd.max()),train_card_rows=len(ct))


def tables(x,arms):
    out=[]; corr=[]
    for scope in ("observed","model_derived"):
        g=x[x.price_origin.eq(scope)]
        if g.empty:continue
        for arm in arms:
            k=int(np.ceil(g.match_id.nunique()*.10))
            pk=ev.sorted_best(g,arm).head(k)
            ic=fusion.grouped_rank_corr(g,arm,"pure_unit")
            ok=ev.metrics(pk)
            out.append(dict(scope=scope,arm=arm,pool_rows=len(g),pool_matches=g.match_id.nunique(),
                            ic_matches=int(ic.count()),fixture_equal_ic=ic.mean(),top_k=k,**ok))
        for a,b0 in itertools.combinations(arms,2):
            rho=fusion.grouped_rank_corr(g,a,b0)
            corr.append(dict(scope=scope,a=a,b=b0,n=len(g),rho_pool=g[a].corr(g[b0],method="spearman"),
                             ic_fixtures=int(rho.count()),rho_fixture_equal=rho.mean()))
    return pd.DataFrame(out),pd.DataFrame(corr)


def read_pack(pack,cfg,w):
    f,plan=b4._track_plan(pack,PACK_SHA,"big5_live",json.dumps(cfg),True,0,True)
    ti,vi={wid:(i,j) for wid,i,j in plan}[w]
    tr=f.loc[ti]; va=f.loc[vi]
    tr,va=tr.loc[tr.mcat.eq("card")],va.loc[va.mcat.eq("card")]
    cut=fit_boundary(tr,va,w)
    # 先沿冻结全市场窗索引取牌，不重新生成窗口。先验只引用同场同市场同期同来源的报价，
    # 不需要非牌盘口；验证与训练分开加工，且算子不消费结算标签。
    cols=list(cfg["tracks"]["big5_live"]["full_features"])
    check(len(cols)==len(set(cols))==54,"V4 54F order/identity")
    def prepare(sub):
        q=b4.contract_quotes(sub)
        return b4.enrich(q,"B04_B_5state_init_score")
    return prepare(tr),prepare(va),cols,cut


def progress(i,n,what,start,step):
    elapsed=time.perf_counter()-start
    print(f"[{i}/{n}] {what} DONE | 本步 {time.perf_counter()-step:.1f}s | 预计剩余 {elapsed*(n-i)/i:.1f}s",
          flush=True)


def validated_result(p,w,route):
    rec=c.read(p/"complete.json")
    check(rec.get("route")==route and rec.get("window")==w and rec.get("status")=="DIAGNOSTIC_ONLY"
          and rec.get("contract_sha256")==CERT and rec.get("script_sha256")==t.sha_file(Path(__file__))
          and set(rec.get("outputs",{}))=={"predictions.parquet","metrics.csv","correlations.csv"},
          "incomplete, stale or different window generation; do not silently retrain")
    for fn,digest in rec["outputs"].items():
        check(t.sha_file(p/fn)==digest,"cached output changed: "+fn)
    return rec


def run_one(arg):
    w,route,batch=arg
    check(w in c.WINDOWS and route in ("smooth","card-cf","mini-cf"),"unknown route/window")
    proc=psutil.Process()
    if os.name=="nt":proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    start=time.perf_counter()
    out=OUT/batch/route/w
    # 同一签名批次从一窗→六窗→31窗时逐字节复用；崩溃/改版/半成品拒绝覆盖或擅自重训。
    if out.exists():
        rec=validated_result(out,w,route)
        print(f"[1/1] {w} 复用已验签窗口（0 新拟合） DONE | 本步 {time.perf_counter()-start:.1f}s | 预计剩余 0s",flush=True)
        return rec["wall_seconds"],rec["peak_rss_mib"]
    out.mkdir(parents=True,exist_ok=False)
    fit_info={"smooth_head_fits":0,"cf_group_calls":0}
    try:
        r,pack,cfg=checked_inputs()
        x,pd0,anchor=frozen(w,r)
        progress(1,3,w+" 冻结两臂验签并逐键对齐",start,start); step=time.perf_counter()
        arms=[L,D]; proof={}
        with threadpool_limits(limits=1):
            if route=="smooth":
                tr,va,cols,cut=read_pack(pack,cfg,w)
                order=align_candidate(va,x,w)
                p,model=smooth(tr,va,cols)
                p=p[order]; pf=(p+pd0)*.5
                for j,col in enumerate(t.PROBS):
                    x[S+"_"+col]=p[:,j]; x[F+"_"+col]=pf[:,j]
                x[S]=p@t.UNIT; x[F]=pf@t.UNIT
                check(np.allclose(x[F],(x[S]+x[D])*.5,atol=1e-14,rtol=0),"fusion projection drift")
                arms.extend((S,F));fit_info["smooth_head_fits"]=model["physical_head_fits"]
                proof={"solver":model,"fit_card_rows":len(tr),"fit_card_fixtures":tr.match_id.nunique(),
                       "train_ready_max":tr._ready.max().isoformat(),"decision_cutoff":cut.isoformat(),
                       "feature_order":cols,"pack_sha256":PACK_SHA,"interpretation":"B-prior card-only linear head vs global 5+5-seed D; not a family-only treatment"}
            else:
                vals,proof=card_counterfactual(w,r,x,mini=(route=="mini-cf"));fit_info["cf_group_calls"]=proof["physical_group_fits"]
                for k,v in vals.items():x[k]=v
                arms.extend(vals)
        progress(2,3,w+" 完成牌单域候选，历史身份独立记录",start,step); step=time.perf_counter()
        # 小样本流程探针不发布假性能指标，仅保留两条冻结基线和 CF 的数值一致性诊断。
        m,co=tables(x,[L,D] if route=="mini-cf" else arms)
        x.to_parquet(out/"predictions.parquet",index=False);m.to_csv(out/"metrics.csv",index=False,encoding="utf-8-sig")
        co.to_csv(out/"correlations.csv",index=False,encoding="utf-8-sig")
        result=dict(status="DIAGNOSTIC_ONLY",route=route,window=w,anchor=anchor,cohort="strict_T20_Dev_card",
                    historical_family_attribution="BLOCKED_missing_all_market_tail_scales_and_global_L1c_trace",
                    exposure_rows=0,pricing="observed/model_derived separate",evidence=proof,**fit_info,
                    contract_sha256=CERT,script_sha256=t.sha_file(Path(__file__)),
                    wall_seconds=time.perf_counter()-start,peak_rss_mib=t.strict_peak_mib(proc),
                    outputs={f:t.sha_file(out/f) for f in ("predictions.parquet","metrics.csv","correlations.csv")})
        t.json_write(out/"complete.json",result); progress(3,3,w+" 诊断回执",start,step)
        return result["wall_seconds"],result["peak_rss_mib"]
    except Exception as e:
        t.json_write(out/"failed.json",dict(error=str(e),window=w,route=route,status="BLOCKED",
                    completed_fits_only=fit_info,**{"wall_seconds":time.perf_counter()-start,"peak_rss_mib":t.strict_peak_mib(proc)}))
        raise


def summarize(batch,route,windows):
    """分开报告历史全期等覆盖与逐窗等覆盖。后者累加每窗 K，不偷换为独立全期 Top519。"""
    root=OUT/batch/route; chunks=[]; receipts={}
    for w in windows:
        p=root/w;validated_result(p,w,route)
        receipts[w]=t.sha_file(p/"complete.json");chunks.append(pd.read_parquet(p/"predictions.parquet"))
    x=pd.concat(chunks,ignore_index=True)
    check(x.match_id.dtype==np.dtype("int64") and not x.duplicated(ev.KEY).any()
          and x.groupby("match_id").window_id.nunique().eq(1).all(),"mixed or repeated fixtures")
    arms=[L,D,*([S,F] if route=="smooth" else ["CF-"+k for k in (*FA,"NonTree","Tree","All")])]
    global_k,cor=tables(x,arms);global_k["coverage_rule"]="pooled_ceil_10pct_retrospective"
    ledger=[]
    for scope,g in x.groupby("price_origin",sort=True):
        for arm in arms:
            pk=pd.concat([ev.sorted_best(a,arm).head(int(np.ceil(a.match_id.nunique()*.10)))
                          for _,a in g.groupby("window_id",sort=True)])
            ic=fusion.grouped_rank_corr(g,arm,"pure_unit")
            ledger.append(dict(scope=scope,arm=arm,pool_rows=len(g),pool_matches=g.match_id.nunique(),
                               ic_matches=int(ic.count()),fixture_equal_ic=ic.mean(),top_k=len(pk),
                               coverage_rule="per_window_ceil_10pct_retrospective",**ev.metrics(pk)))
    dest=root/("summary_"+str(len(windows))+"w")
    if dest.exists():
        old=c.read(dest/"complete.json")
        check(old.get("inputs")==receipts and old.get("windows")==list(windows)
              and old.get("route")==route and set(old.get("outputs",{}))=={"metrics.csv","correlations.csv"}
              and all(t.sha_file(dest/k)==v for k,v in old["outputs"].items()),"summary inputs/outputs differ")
        return
    dest.mkdir(exist_ok=False)
    pd.concat([global_k,pd.DataFrame(ledger)],ignore_index=True).to_csv(dest/"metrics.csv",index=False,encoding="utf-8-sig")
    cor.to_csv(dest/"correlations.csv",index=False,encoding="utf-8-sig")
    t.json_write(dest/"complete.json",dict(status="DIAGNOSTIC_ONLY",route=route,windows=list(windows),inputs=receipts,
                 outputs={fn:t.sha_file(dest/fn) for fn in ("metrics.csv","correlations.csv")}))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scope",choices=["smoke","six","all"],default="smoke")
    ap.add_argument("--route",choices=["smooth","card-cf","mini-cf","exact"],default="smooth")
    ap.add_argument("--batch",required=True,help="批次名；仅签名逐字节一致的完成窗可在同批复用，禁止覆盖半成品")
    ap.add_argument("--workers",type=int,default=1)
    ap.add_argument("--rss-per-worker-mib",type=float,help="并发必须来自同路线实际 smoke 峰值")
    args=ap.parse_args()
    import re
    check(re.fullmatch(r"[A-Za-z0-9_-]{1,60}",args.batch) and 1<=args.workers<=8,"invalid batch/worker limit")
    if args.route=="exact":
        raise SystemExit("BLOCKED: signed TT-S artifacts lack per-view-family duals and full-tail SD; card-only L1c is not global L1c. No fits started.")
    check(args.route!="mini-cf" or args.scope=="smoke","mini CF is a one-window plumbing check only")
    windows=(t.SMOKE,) if args.scope=="smoke" else t.WINDOWS if args.scope=="six" else c.WINDOWS
    n=min(args.workers,len(windows))
    if n>1:
        unit=args.rss_per_worker_mib;free=psutil.virtual_memory().available/2**20
        check(unit is not None and np.isfinite(unit) and unit>0 and n*unit*1.35+2048 <= free,
              "parallel run requires measured same-route worker RSS and 35% + 2GiB headroom")
    jobs=[(w,args.route,args.batch) for w in windows]
    if n==1:
        for j in jobs:run_one(j)
    else:
        with ProcessPoolExecutor(max_workers=n) as ex:list(ex.map(run_one,jobs))
    if len(windows)>1:summarize(args.batch,args.route,windows)


if __name__=="__main__":
    main()

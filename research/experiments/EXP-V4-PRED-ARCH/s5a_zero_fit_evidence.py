"""Stage-5A frozen-data evidence. Zero fits; writes only compact CSV/JSON receipts."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
import importlib.util
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MAIN = Path(r"D:\euro_football_pipeline")
OUT = HERE / "receipts/stage5a_arch_review"
U = np.array([-1., -.5, 0., .5, 1.], dtype=np.float64)
P5 = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
VIEWS = ["L6d", "L6c", "L3c", "L7d", "Lfh", "L1c"]
KEY = ["match_id", "market_key", "side_tag", "line", "is_half", "is_star"]
SEASONS = {"2022-23", "2023-24", "2024-25", "2025-26"}


def progress(i, label, started):
    print(f"[{i}/7] {label} | elapsed={time.perf_counter()-started:.1f}s", flush=True)


def read(path, training=False):
    with pq.ParquetFile(path) as f:
        if f.schema_arrow.field("match_id").type != pa.int64():
            raise ValueError(f"match_id not physical int64: {path}")
        df = f.read().to_pandas()
    if df.match_id.dtype != np.dtype("int64"):
        raise ValueError(f"match_id not int64 after read: {path}")
    if not df.season.isin(SEASONS).all() or df.season.eq("2026-27").sum() != 0:
        raise ValueError(f"season boundary failed: {path}")
    if df.match_id.le(0).any():
        raise ValueError(f"nonpositive match_id: {path}")
    df["kickoff_utc"] = pd.to_datetime(df.kickoff_utc, utc=True, errors="raise")
    if df.kickoff_utc.ge(pd.Timestamp("2026-07-01", tz="UTC")).any():
        raise ValueError(f"physical 2026-27 rows detected: {path}")
    if not training:
        df["water"] = np.where(df.unit.gt(0), df.unit * df.hk_odds, df.unit)
    return df


def dedup_top(df, score, pct):
    z = df.sort_values([score, *KEY], ascending=[False] + [True] * len(KEY), kind="stable")
    z = z.drop_duplicates("match_id")
    return z.head(max(1, int(np.ceil(len(z) * pct / 100))))


def metrics(z):
    z = z.sort_values(["kickoff_utc", *KEY], kind="stable")
    w = z.water.to_numpy(dtype=np.float64)
    path = np.r_[0., w.cumsum()]
    return {"n": int(len(z)), "unbeaten": float(z.unit.ge(0).mean()) if len(z) else np.nan,
            "avg_unit": float(z.unit.mean()) if len(z) else np.nan,
            "water_per_pick": float(z.water.mean()) if len(z) else np.nan,
            "maxdd_w": float((np.maximum.accumulate(path)-path).max())}


def icc1(frame, key="match_id"):
    # Unequal cluster-size one-way random-effects ICC(1), calculated from ANOVA mean squares.
    groups = [g.unit.to_numpy(dtype=np.float64) for _, g in frame.groupby(key, sort=False)]
    n, k = len(frame), len(groups)
    if n <= k or k < 2:
        return np.nan
    sizes = np.asarray([len(g) for g in groups], dtype=np.float64)
    means = np.asarray([g.mean() for g in groups], dtype=np.float64)
    grand = float(frame.unit.mean())
    msb = float(np.sum(sizes * (means-grand)**2) / (k-1))
    msw = float(sum(np.square(g-g.mean()).sum() for g in groups) / (n-k))
    n0 = float((n - np.square(sizes).sum()/n) / (k-1))
    den = msb + (n0-1)*msw
    return float((msb-msw)/den) if den else np.nan


def c1(ds, label):
    rows = []
    for group_name, group in [("all", ds), *[(f"mcat:{v}", g) for v,g in ds.groupby("mcat", sort=True)],
                              *[(f"is_star:{int(v)}", g) for v,g in ds.groupby("is_star", sort=True)]]:
        for side_name, z in [("all", group), ("oneside", group.loc[group.side_tag.isin(["home", "over"])])]:
            n, k = len(z), int(z.match_id.nunique())
            mbar = n/k if k else np.nan
            ic = icc1(z) if n else np.nan
            rows.append(dict(dataset=label, group=group_name, side=side_name, n_rows=n, n_fixtures=k,
                             m_bar=mbar, icc1=ic,
                             n_eff=n/(1+(mbar-1)*max(0.,ic)) if n and np.isfinite(ic) else np.nan))
    return rows


def c2_v4(df, clock):
    rows=[]
    for scope, z in [("all",df), *[(str(k),g) for k,g in df.groupby("mcat",sort=True)]]:
        base = z.ev_unit_lgbm.to_numpy(float)/2 + z.ev_unit_xgb.to_numpy(float)/2
        for model,col in [("B04_B","ev_unit_lgbm"),("B04_C_xgb","ev_unit_xgb"),("DUAL_eq","ev_unit")]:
            v=z[col].to_numpy(float)
            rec=dict(clock=clock,scope=scope,model=model,p90=np.quantile(v,.90),p95=np.quantile(v,.95),
                     p99=np.quantile(v,.99),max=float(v.max()),std=float(v.std()))
            for q in (.90,.95,.99):
                rec[f"dual_to_mean_component_p{int(q*100)}"] = (
                    float(np.quantile(v,q) / ((np.quantile(z.ev_unit_lgbm.to_numpy(float),q)
                                               + np.quantile(z.ev_unit_xgb.to_numpy(float),q))/2))
                    if model=="DUAL_eq" else np.nan)
            rows.append(rec)
    return rows


def c2_v34(df, clock):
    cols=["view_"+v+"_zpen" for v in VIEWS]
    avg=df[cols].mean(axis=1).to_numpy(float)
    out=[]
    for model,v in [("V34_FULL",df.v34_score_zpen.to_numpy(float)),("V34_6view_avg",avg)]:
        out.append(dict(clock=clock,scope="all",model=model,std=float(v.std()),p95=float(np.quantile(v,.95)),p99=float(np.quantile(v,.99))))
    full=df.v34_score_zpen.to_numpy(float)
    tail=avg
    out.append(dict(clock=clock,scope="all",model="V34_6view_to_full_ratio",
        std=float(tail.std()/full.std()),p95=float(np.quantile(tail,.95)/np.quantile(full,.95)),
        p99=float(np.quantile(tail,.99)/np.quantile(full,.99))))
    return out


def disagreement_rows(df, clock):
    rows=[]
    d=df.assign(disagreement=np.abs(df.ev_unit_lgbm-df.ev_unit_xgb))
    for pct in (5,10):
        z=dedup_top(d,"ev_unit",pct).copy()
        z["disagreement_bin"]=pd.qcut(z.disagreement.rank(method="first"),4,labels=["Q1_low","Q2","Q3","Q4_high"])
        for b,g in z.groupby("disagreement_bin",observed=True,sort=False):
            met=metrics(g)
            rows.append(dict(clock=clock,top_pct=pct,bin=str(b),**met,
                             unit_per_pick=met["avg_unit"],mean_disagreement=float(g.disagreement.mean())))
    return rows


def c3_v4(df, clock):
    rows=[]
    for model,col in [("B04_B","ev_unit_lgbm"),("B04_C_xgb","ev_unit_xgb"),("DUAL_eq","ev_unit")]:
        for pct in (1,2,5,10,20):
            for mode in ("before", "after"):
                z=df.sort_values([col,*KEY],ascending=[False]+[True]*len(KEY),kind="stable")
                if mode=="after": z=z.drop_duplicates("match_id")
                z=z.head(max(1,int(np.ceil(len(z)*pct/100))))
                rows.append(dict(clock=clock,model=model,top_pct=pct,dedup=mode,n=len(z),
                    mean_ev=float(z[col].mean()),avg_unit=float(z.unit.mean()),
                    overconfidence_gap=float(z[col].mean()-z.unit.mean()),unbeaten=float(z.unit.ge(0).mean()),
                    water_per_pick=float(z.water.mean())))
        z=dedup_top(df,col,5)
        for mcat,g in z.groupby("mcat",sort=True):
            rows.append(dict(clock=clock,model=model,top_pct=5,dedup="after",scope=f"mcat:{mcat}",n=len(g),
                mean_ev=float(g[col].mean()),avg_unit=float(g.unit.mean()),
                overconfidence_gap=float(g[col].mean()-g.unit.mean()),unbeaten=float(g.unit.ge(0).mean()),
                water_per_pick=float(g.water.mean())))
    return rows


def c3_v34(df, clock):
    return [dict(clock=clock,model=model,top_pct=pct,**metrics(dedup_top(df,model,pct)))
            for model in ("fam_tree_zpen","fam_linkern_zpen","v34_score_zpen") for pct in (1,2,5,10)]


def ll_rows(df, clock):
    rows=[]
    for scope,z in [("all",df),*[(str(k),g) for k,g in df.groupby("mcat",sort=True)]]:
        yi=np.searchsorted(U,z.unit.to_numpy(float))
        for model in ("DUAL_eq","B04_B"):
            p=z[P5 if model=="DUAL_eq" else [c+"_lgbm" for c in P5]].to_numpy(float)
            # B04_B columns have names p_loss_lgbm ...
            y=np.eye(5)[yi]
            p=np.clip(p,1e-15,1.)
            ll5=float(-np.log(p[np.arange(len(p)),yi]).mean())
            pu=p[:,2:].sum(1); yu=(z.unit.to_numpy(float)>=0).astype(float)
            llunb=float(-(yu*np.log(np.clip(pu,1e-15,1))+(1-yu)*np.log(np.clip(1-pu,1e-15,1))).mean())
            rows.append(dict(clock=clock,scope=scope,model=model,n=len(z),real_FL=float((yi==0).mean()),
                real_HL=float((yi==1).mean()),real_P=float((yi==2).mean()),real_HW=float((yi==3).mean()),real_FW=float((yi==4).mean()),
                pred_FL=float(p[:,0].mean()),pred_HL=float(p[:,1].mean()),pred_P=float(p[:,2].mean()),
                pred_HW=float(p[:,3].mean()),pred_FW=float(p[:,4].mean()),LL_5=ll5,LL_unb=llunb,
                LL_conditional=ll5-llunb, fine_share=(ll5-llunb)/ll5 if ll5 else np.nan))
    return rows


def c4_rank(df,clock):
    rows=[]
    for scope,z in [("all",df),*[(str(k),g) for k,g in df.groupby("mcat",sort=True)]]:
        for model,pct,score in [(m,p,s) for m in ("DUAL_eq","B04_B") for p in (1,2,5,10)
                               for s in ("ev_unit","p_unb","ev_water_proxy")]:
            x=z.copy()
            if model=="B04_B":
                x["ev_unit"]=x.ev_unit_lgbm
                x["p_unb"]=x.p_loss_lgbm.mul(0).add(x.p_push_lgbm+x.p_half_win_lgbm+x.p_win_lgbm)
            else: x["p_unb"]=x.p_push+x.p_half_win+x.p_win
            x["ev_water_proxy"]=x.ev_unit*x.hk_odds
            top=dedup_top(x,score,pct)
            rows.append(dict(clock=clock,scope=scope,model=model,top_pct=pct,score=score,**metrics(top)))
    return rows


def source_spec():
    # Exact frozen source excerpts and line citations from the requested commit/current branch.
    citations=[]
    for rev,path,needles in [
        ("6f711fa","model/core/v2_engine.py",("objective", "max_depth", "num_leaves", "reg_lambda")),
        ("HEAD","research/experiments/EXP-V4-PRED-ARCH/p3_models_and_runner.py",("params = dict", "objective=", "num_boost_round")),
        ("HEAD","research/experiments/EXP-V4-PRED-ARCH/e1_early_v2_24fit_runner.py",("RECIPES =", "B04_B", "B04_C_xgb")),
    ]:
        proc=subprocess.run(["git","show",f"{rev}:{path}"],cwd=ROOT,capture_output=True,text=True,encoding="utf-8",check=True)
        lines=proc.stdout.splitlines()
        for i,line in enumerate(lines,1):
            if any(n in line for n in needles):
                citations.append({"ref":f"{rev}:{path}:{i}","excerpt":line.strip()[:240]})
    return {"status":"SOURCE_EXCERPTS_VERIFIED","note":"仅列源码命中行；训练窗口/特征裁剪需结合对应 runner 与配置逐项解释，未由 OOF 反推。","citations":citations}


def clean_write_csv(name, rows):
    df=pd.DataFrame(rows)
    if df.empty: raise ValueError(f"empty receipt {name}")
    # 不同诊断类型共用一张长表时，非适用字段写明确的 NA 文本，避免伪造零值。
    df=df.replace({np.nan:"NA"})
    if df.isna().any().any(): raise ValueError(f"NaN values remain in {name}")
    path=OUT/name; df.to_csv(path,index=False,encoding="utf-8-sig")
    if not path.read_bytes().startswith(b"\xef\xbb\xbf"): raise ValueError(f"CSV BOM missing: {path}")
    return {"path":str(path),"rows":len(df),"columns":list(df.columns)}


def c6_line_type(line):
    frac=np.mod(np.abs(np.asarray(line,dtype=np.float64)),1.)
    return np.select([frac==0,frac==.5,np.isin(frac,[.25,.75])],
                     ["whole","half","quarter"],default="other_derived")


def c6_tail_rows(df,clock):
    rows=[]
    z=df.assign(disagreement=np.abs(df.ev_unit_lgbm-df.ev_unit_xgb),
                line_type=c6_line_type(df.line))
    for pct in (5,10):
        top=dedup_top(z,"ev_unit",pct).copy()
        top["disagreement_bin"]=pd.qcut(top.disagreement.rank(method="first"),4,
                                         labels=["Q1_low","Q2","Q3","Q4_high"])
        for bucket,g in top.groupby("disagreement_bin",observed=True,sort=False):
            rows.append(dict(clock=clock,top_pct=pct,scope="all_top",bin=str(bucket),n=len(g),
                goal_share=float(g.mcat.eq("goal").mean()),corner_share=float(g.mcat.eq("corner").mean()),
                card_share=float(g.mcat.eq("card").mean()),half_share=float(g.line_type.eq("half").mean()),
                whole_share=float(g.line_type.eq("whole").mean()),quarter_share=float(g.line_type.eq("quarter").mean()),
                mean_hk_odds=float(g.hk_odds.mean()),mean_ev_unit=float(g.ev_unit.mean()),
                unbeaten=float(g.unit.ge(0).mean()),water_per_pick=float(g.water.mean())))
        # 市场内中位数二分，避免市场构成差异决定 low/high 标签。
        for market in ("card","corner"):
            g=top.loc[top.mcat.eq(market)].copy()
            if g.empty: continue
            cut=float(g.disagreement.median())
            g["disagreement_bin"]=np.where(g.disagreement.le(cut),"low_disagreement","high_disagreement")
            for bucket,h in g.groupby("disagreement_bin",sort=True):
                rows.append(dict(clock=clock,top_pct=pct,scope=f"{market}_internal",bin=bucket,n=len(h),
                    goal_share="NA",corner_share="NA",card_share="NA",half_share="NA",whole_share="NA",quarter_share="NA",
                    mean_hk_odds=float(h.hk_odds.mean()),mean_ev_unit=float(h.ev_unit.mean()),
                    unbeaten=float(h.unit.ge(0).mean()),water_per_pick=float(h.water.mean())))
    return rows


def c6_policy_frame(df,score,clock,*,candidate=False):
    c=df[[*KEY,"market","kind","mcat","season","sales_day","kickoff_utc","decision_at",
          "label_available_at","legal_mask","hk_odds","unit","water"]].copy()
    for name in ("decision_at","label_available_at","kickoff_utc"):
        c[name]=pd.to_datetime(c[name],utc=True,errors="raise").astype("datetime64[ns, UTC]")
    planned=((c.kickoff_utc-pd.Timedelta(hours=4)).dt.normalize()+pd.Timedelta(hours=11)
             if clock=="Early" else c.kickoff_utc-pd.Timedelta(minutes=20))
    if not c.decision_at.eq(planned).all(): raise ValueError(f"{clock}: planned cutoff mismatch")
    if clock=="Early":
        keep=c.decision_at.lt(c.kickoff_utc)
        c=c.loc[keep].copy(); score=np.asarray(score,dtype=np.float64)[keep.to_numpy()]
    elif not c.decision_at.lt(c.kickoff_utc).all(): raise ValueError("T20 row is not pre-kickoff")
    c["eligible"]=c.legal_mask.gt(0)
    c["opportunity_key"]=(c.market_key.astype(str)+"|"+c.kind.astype(str)+"|"+c.side_tag.astype(str)+"|"+
                          c.line.astype(float).astype(str)+"|"+c.is_star.astype(str))
    c["ev_unit"]=score
    c["model_id"]="DUAL_eq"
    if candidate:
        # 只读适配：候选命名空间与真实历史键隔离；候选成熟时间右删失，避免候选 EV 混入 q25 历史分布。
        c["opportunity_key"]="CURRENT|"+c.opportunity_key.astype(str)
        censor=c.kickoff_utc.max()+pd.Timedelta(minutes=151)
        c["label_available_at"]=censor
    else:
        # 历史与当前候选不可共用 selector 的 (decision_at, match_id) 时钟键。
        # 对 match_id 做单调平移：同场仍同 ID、跨场顺序不变，且与当前池完全不重叠。
        offset=int(df.match_id.max())+1
        if int(c.match_id.max())+offset > np.iinfo(np.int64).max:
            raise OverflowError("synthetic history match_id exceeds int64")
        c["match_id"]=(c.match_id.to_numpy(dtype=np.int64)+np.int64(offset)).astype(np.int64)
    return c


def c6_policy_cell(df,clock,policy,current_score,history_score,*,baseline=False):
    if baseline:
        s4_path=HERE/"s4_champion_attribution.py"
        spec=importlib.util.spec_from_file_location("s5a_s4_reuse",s4_path)
        s4=importlib.util.module_from_spec(spec); sys.modules[spec.name]=s4; spec.loader.exec_module(s4)
        # policy_picks 固定选取 window_id；本实验用 expanding 历史，该列不参与任何分组计算。
        base=df if "window_id" in df else df.assign(window_id="C6_expanding_only")
        picked=s4.policy_picks(base,current_score,clock,policy,"DUAL_eq")
    else:
        cand=c6_policy_frame(df,current_score,clock,candidate=True)
        hist=c6_policy_frame(df,history_score,clock,candidate=False)
        gate=.70 if clock=="Early" else .60
        picked,_=policy.select_v4_online(cand,mode="early_batch" if clock=="Early" else "live_wave",
            cap=5,hard_cap=5,ev_min=.02,q25_mode="prior_positive_ev_q25",q_quantile=.25,
            history_maturity="mature_only",history_scope="expanding",history_unit="wave_fixture_best",
            history_ev_floor=.02,history_water_min=gate,exec_water_min=gate,model_id="DUAL_eq",
            history_model_id="DUAL_eq",history=hist,warmup_action="ev_only")
    picked=picked.copy()
    if len(picked): picked["water"]=np.where(picked.unit.gt(0),picked.unit*picked.hk_odds,picked.unit)
    return picked


def c6_policy_rows(frames,policy):
    rows=[]
    for clock,df in frames.items():
        # S4 mirror-pair contract and projection are reused verbatim.
        spec=importlib.util.spec_from_file_location("s5a_s4_mirror",HERE/"s4_champion_attribution.py")
        s4=importlib.util.module_from_spec(spec); sys.modules[spec.name]=s4; spec.loader.exec_module(s4)
        p=df[P5].to_numpy(dtype=np.float64)
        legal=s4.valid_mask(df.legal_mask)
        ai,bi,_=s4.mirror_pairs(df)
        q=s4.mirror(p,ai,bi,legal)
        original=df.ev_unit.to_numpy(dtype=np.float64)
        mirrored=original.copy(); pair_ix=np.r_[ai,bi]
        mirrored[pair_ix]=s4.symmetric_ev(q[pair_ix])
        cells={}
        for current_name,current_score in (("original",original),("mirror",mirrored)):
            for history_name,history_score in (("original",original),("mirror",mirrored)):
                name=f"{current_name}_{history_name}"
                cells[name]=c6_policy_cell(df,clock,policy,current_score,history_score,
                                            baseline=(current_name==history_name=="original"))
        base=cells["original_original"]
        base_keys={tuple(x) for x in base[KEY].itertuples(index=False,name=None)}
        base_water=float(base.water.sum()) if len(base) else 0.
        for name,picks in cells.items():
            m=metrics(picks) if len(picks) else {"n":0,"unbeaten":np.nan,"avg_unit":np.nan,
                                                   "water_per_pick":np.nan,"maxdd_w":0.}
            keys={tuple(x) for x in picks[KEY].itertuples(index=False,name=None)}
            ordered=picks.sort_values(["kickoff_utc",*KEY],kind="stable") if len(picks) else picks
            water_total=float(ordered.water.to_numpy(dtype=np.float64).sum()) if len(picks) else 0.
            rows.append(dict(clock=clock,water_gate=.70 if clock=="Early" else .60,
                current_score=name.split("_")[0],history_q25=name.split("_")[1],picks=m["n"],
                unbeaten=m["unbeaten"],unit=float(ordered.unit.to_numpy(dtype=np.float64).sum()) if len(picks) else 0.,
                water=water_total,water_per_pick=m["water_per_pick"],
                maxdd_w=m["maxdd_w"],switch_in=len(keys-base_keys),switch_out=len(base_keys-keys),
                net_water_diff=0. if name=="original_original" else water_total-base_water))
        # 对角格必须精确复现 Stage-4 r5_mirror 的官方 policy 回执。
        ref_path=HERE/"receipts/stage4_champion_attrib/r5_mirror.csv"
        if not ref_path.is_file(): raise FileNotFoundError(f"missing Stage-4 control receipt: {ref_path}")
        ref=pd.read_csv(ref_path,encoding="utf-8-sig")
        for variant,name in (("original","original_original"),("mirror","mirror_mirror")):
            expected=ref.loc[ref.clock.eq(clock)&ref.model.eq("DUAL_eq")&ref.variant.eq(variant)]
            if len(expected)!=1: raise ValueError(f"missing unique r5 reference: {clock}/{variant}")
            actual=next(row for row in rows[-4:] if row["clock"]==clock
                        and row["current_score"]==variant and row["history_q25"]==variant)
            water_delta=round(actual["water"]-float(expected.iloc[0].water),12)
            if actual["picks"]!=int(expected.iloc[0].picks) or water_delta!=0.:
                raise AssertionError(f"C6 diagonal differs from r5_mirror: {clock}/{variant}; "
                                     f"picks={actual['picks']}/{expected.iloc[0].picks}, "
                                     f"water_delta_1e-12={water_delta}")
    return rows


def run_c6():
    started=time.perf_counter()
    progress(1,"读取 Early/T-20 冻结 OOF",started)
    cache=ROOT/"artifacts/m3_v34_h2h/cache"
    frames={"Early":read(cache/"v4_early_dual_oof.parquet"),
            "T20":read(cache/"v4_live_t20_dual_oof.parquet")}
    progress(2,"生成低/高分歧反例分层",started)
    c6a=[*c6_tail_rows(frames["Early"],"Early"),*c6_tail_rows(frames["T20"],"T20")]
    progress(3,"加载指定主工作目录权威 policy.py",started)
    if not (MAIN/"products/policy.py").is_file(): raise FileNotFoundError(MAIN/"products/policy.py")
    sys.path.insert(0,str(MAIN))
    spec=importlib.util.spec_from_file_location("s5a_authoritative_policy",MAIN/"products/policy.py")
    policy=importlib.util.module_from_spec(spec); sys.modules[spec.name]=policy; spec.loader.exec_module(policy)
    if not callable(getattr(policy,"select_v4_online",None)): raise ValueError("authoritative selector missing")
    progress(4,"运行 original/mirror × 历史 q25 2×2",started)
    c6b=c6_policy_rows(frames,policy)
    progress(5,"写入两张 C6 回执并更新总览",started)
    OUT.mkdir(parents=True,exist_ok=True)
    receipts={"c6_disagreement_confounding.csv":clean_write_csv("c6_disagreement_confounding.csv",c6a),
              "c6_mirror_2x2_decomposition.csv":clean_write_csv("c6_mirror_2x2_decomposition.csv",c6b)}
    for path in OUT.glob("*.csv"):
        if not path.read_bytes().startswith(b"\xef\xbb\xbf"): raise ValueError(f"CSV BOM missing: {path.name}")
        if pd.read_csv(path,encoding="utf-8-sig",keep_default_na=False).isna().any().any():
            raise ValueError(f"CSV NaN self-check failed: {path.name}")
    summary_path=OUT/"s5a_evidence_summary.json"
    summary=json.loads(summary_path.read_text(encoding="utf-8-sig")) if summary_path.exists() else {}
    summary["c6"]={"status":"PASS","new_fits":0,"new_calibration_fits":0,"new_strategy_fits":0,
        "policy_source":str(MAIN/"products/policy.py"),"receipts":receipts,
        "checks":{"all_inputs_int64":all(f.match_id.dtype==np.dtype("int64") for f in frames.values()),
                  "all_inputs_2026_27_zero":all(int(f.season.eq("2026-27").sum())==0 for f in frames.values()),
                  "csv_bom":True,"csv_nan":False,"png_files":0,
                  "r5_diagonal_picks_water_error_zero_at_1e-12":True},
        "elapsed_seconds":round(time.perf_counter()-started,2)}
    if not summary["c6"]["checks"]["all_inputs_int64"] or not summary["c6"]["checks"]["all_inputs_2026_27_zero"]:
        raise ValueError("C6 input invariant failed")
    summary_path.write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8-sig")
    progress(6,"C6 自检通过",started)
    print(json.dumps(summary["c6"],ensure_ascii=False,indent=2),flush=True)


def main():
    started=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=True)
    if any(OUT.iterdir()): raise FileExistsError(f"receipt directory must be empty: {OUT}")
    progress(1,"加载 Early/J1/T-20 V4 OOF、Early/J1 V3.4 OOF 与两张 Dev 表",started)
    cache=ROOT/"artifacts/m3_v34_h2h/cache"
    v4={k:read(cache/f"v4_{f}_dual_oof.parquet") for k,f in [("Early","early"),("J1","live_j1"),("T20","live_t20")]}
    v34={k:read(cache/f"v34_{f}_full_oof.parquet") for k,f in [("Early","early"),("J1","live_j1")]}
    dev={"Early":read(MAIN/"artifacts/v4_early_contract_v2/big5_early_dev_43f_v2.parquet",True),
         "T20":read(MAIN/"artifacts/m3_final_val/t20_pack/big5_live_dev_clean.parquet",True)}
    progress(2,"计算 Dev 聚类样本结构和 ICC(1)",started)
    r1=c1(dev["Early"],"Early")+c1(dev["T20"],"T20")
    progress(3,"计算融合压缩、模型分歧和高分区偏差",started)
    r2=[]; r3=[]
    for clock in ("Early","J1","T20"):
        r2+=c2_v4(v4[clock],clock)
        if clock!="T20": r2+=c2_v34(v34[clock],clock)
        if clock in ("Early","T20"): r2+=disagreement_rows(v4[clock],clock)
        r3+=c3_v4(v4[clock],clock)
        if clock!="T20": r3+=c3_v34(v34[clock],clock)
    progress(4,"计算五态交叉熵分解与排序诊断",started)
    r4=[]
    for clock in ("Early","T20"):
        r4+=ll_rows(v4[clock],clock); r4+=c4_rank(v4[clock],clock)
    progress(5,"读取并定位 V3.4/V4 源码参数",started)
    spec=source_spec()
    progress(6,"写入五份轻量回执",started)
    receipts={"c1_effective_sample_size.csv":clean_write_csv("c1_effective_sample_size.csv",r1),
              "c2_fusion_compression_and_disagreement.csv":clean_write_csv("c2_fusion_compression_and_disagreement.csv",r2),
              "c3_tail_overconfidence.csv":clean_write_csv("c3_tail_overconfidence.csv",r3),
              "c4_five_state_decomposition.csv":clean_write_csv("c4_five_state_decomposition.csv",r4)}
    spec_path=OUT/"c5_v34_vs_v4_source_spec.json"
    spec_path.write_text(json.dumps(spec,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8-sig")
    receipts[spec_path.name]={"path":str(spec_path),"citations":len(spec["citations"])}
    # Acceptance invariants over every loaded data set and every generated CSV.
    all_frames=[*v4.values(),*v34.values(),*dev.values()]
    assert all(f.match_id.dtype==np.dtype("int64") for f in all_frames)
    assert all(int(f.season.eq("2026-27").sum())==0 for f in all_frames)
    assert all(p.read_bytes().startswith(b"\xef\xbb\xbf") for p in OUT.glob("*.csv"))
    assert all(not pd.read_csv(p,encoding="utf-8-sig",keep_default_na=False).isna().any().any() for p in OUT.glob("*.csv"))
    summary={"status":"PASS","new_fits":0,"new_calibration_fits":0,"new_strategy_fits":0,
        "exposure_2026_27_rows":0,"match_id_dtype":"int64","csv_encoding":"utf-8-sig",
        "inputs":{k:{"rows":len(v),"match_id_dtype":str(v.match_id.dtype),"seasons":sorted(v.season.unique().tolist())} for k,v in {**{f"V4_{a}":b for a,b in v4.items()},**{f"V34_{a}":b for a,b in v34.items()},**{f"Dev_{a}":b for a,b in dev.items()}}.items()},
        "receipts":receipts,"elapsed_seconds":round(time.perf_counter()-started,2),
        "checks":{"all_inputs_int64":True,"all_inputs_2026_27_zero":True,"csv_bom":True,"csv_numeric_no_nan":True,"png_files":0}}
    (OUT/"s5a_evidence_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8-sig")
    progress(7,"自检通过并完成回执",started)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    if "--c6" in sys.argv:
        run_c6()
    else:
        main()

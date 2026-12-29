"""一次冻结、分账回放：Owner 授权历史重构，不假称线上严格快照。"""
import os
for _key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_key]="1"

import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from products.policy import Big5LivePolicy, run_big5_live_policy
from products.settlement import settlement_pnl
from scripts import v4_cards_stress_2627 as s
from scripts import v34_phase1a_train as t

h,a=s.h,s.a
OUT=a.BASE/"full_template_v34_v4_v1"
TRAIN=("2022-23",*s.DEV)
L="V3.4原生"
WATCH=frozenset(("全场让角","半场主让角*","半场大小角","全场主队角球*","半场大小球","半场让球"))
STATIC_META=["pool_tag","season","match_id","pair_id","mcat","kind","market","market_key","side_tag","line","is_star","is_half",
             "kickoff_utc","decision_as_of_utc","live_cutoff_utc","quote_time","snapshot_id","hk_odds","opp_hk_odds",
             "price_origin","quote_timing","quote_bookmaker","bookmaker","league","rel_round","team_played_min"]
LABELS=["label_available_at","unit","y_win","y_unb","y_push"]

def input_frame(role,cols,*,labels=False):
    # 训练进程只向 Parquet 提交开发季分区条件；压力季预测路径不读取结果列。
    periods=TRAIN if role=="dev" else (s.EXP,)
    a.check(role in {"dev","stress"} and (role=="dev")==labels,"非法数据角色")
    q=pd.read_parquet(s.RAW,columns=list(dict.fromkeys(STATIC_META+cols+(LABELS if labels else []))),
                      filters=[("season","in",list(periods))])
    a.check(q.season.isin(periods).all(),"读取了其他赛季")
    for col in ("kickoff_utc","decision_as_of_utc","live_cutoff_utc","quote_time"):
        q[col]=s.utc(q[col])
    cutoff=q.kickoff_utc-pd.Timedelta(minutes=20)
    a.check(q.match_id.dtype==np.int64 and not q.duplicated(s.KEY).any()
            and not q.quote_time.gt(cutoff).any(),"强键/报价在截止之后")
    mask=q.pool_tag.isin(["Real_Asian","Derived_Star"])&q.price_origin.isin(["observed","model_derived"])&q.quote_time.notna()
    mask &= q.hk_odds.gt(0)&np.isfinite(q.hk_odds)&q.opp_hk_odds.gt(0)&np.isfinite(q.opp_hk_odds)
    f=q.loc[mask].copy().reset_index(drop=True)
    f["decision_at"]=f.kickoff_utc-pd.Timedelta(minutes=20)
    a.check(f.decision_at.eq(f.decision_as_of_utc).all() and f.decision_at.eq(f.live_cutoff_utc).all(),"决策时钟错位")
    f["_decision"]=f.decision_at; f["_when"]=f.decision_at
    f["side"]=f.side_tag
    f["source_bookmaker"]=f.bookmaker
    f["quote_timestamp"]=f.quote_time
    if labels:
        a.check(role=="dev","暴露标签不得进入学习/特征构造")
        f["label_available_at"]=s.utc(f.label_available_at)
        a.check(f.label_available_at.notna().all(),"开发季成熟时刻缺失")
        f["_ready"]=pd.concat([f.kickoff_utc+pd.Timedelta(minutes=150),f.label_available_at],axis=1).max(axis=1)
        f=f.loc[f.kickoff_utc.lt(h.CUTOFF)&f._ready.lt(h.CUTOFF)].reset_index(drop=True)
        a.check(f.unit.isin(a.UNIT).all(),"开发季标签非法")
    return f

def f14(f,static):
    # 只用既有冻结参数计算；不将旧3列 float32 硬转为通过，不在本季拟合。
    from model.features.v32_new_features import compute_event_edge_features
    from verification.v4_inference_bundle import validate_feature_schema
    frozen=static["verified_bytes"]["feature_generators"]["F14"]; schema=static["model"]["feature_schema"]
    edges=compute_event_edge_features(f,db_path=s.R/"data/europe_football.sqlite3",
                as_of_utc=dict(zip(f.match_id,f.decision_at)),frozen_f14_bytes=frozen,s_tier_dtype="float64")
    a.check(len(edges)==len(f) and all(edges.dtypes=="float64"),"冻结F14输出错位")
    f=f.assign(**{k:edges[k].to_numpy() for k in edges})
    validate_feature_schema(schema,f[[x[0] for x in schema]])
    return f

def cols_of(static):
    cols=[x[0] for x in static["model"]["feature_schema"]]
    return list(dict.fromkeys(cols+["eff_line"]+list(t.F)))

def dev_source(out,static):
    a.check(a.sha(s.RAW)==s.RAW_SHA,"授权正式底表字节已改")
    cols=cols_of(static); f=input_frame("dev",cols,labels=True)
    # 底表与旧 J1 参考口径不同，此处固定新授权源，不借用旧表标签。
    # F14 的预训练截止点必须早于目标；因此不得在早期开发季历史行上消耗七月冻结的未来参数。
    # 保留源表开发时的历史动态特征值与存储精度，学习器按原配方数值抽取。
    f["label_available_at"]=f["_ready"]
    fname=out/"dev_only.parquet"
    a.check(not fname.exists(),"开发季冻结文件已存在")
    f.to_parquet(fname,index=False)
    expected=pd.read_parquet(fname,columns=["season","match_id","_ready"])
    a.check(expected.match_id.dtype==np.int64 and expected.season.isin(TRAIN).all() and s.utc(expected._ready).lt(h.CUTOFF).all(),"冻结开发表重读失败")
    rec={"source_sha":s.RAW_SHA,"dev_sha":a.sha(fname),"rows":len(f),"seasons":sorted(f.season.unique()),
         "max_ready":str(f._ready.max()),"max_decision":str(f._decision.max()),"exposure_rows":0,
         "clock":"authorized historical reconstruction, NOT production strict archive","cutoff":h.CUTOFF.isoformat()}
    (out/"dev.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2),"utf-8")
    return f,rec

def verified_dev(out):
    p=out/"dev_only.parquet"; rec=json.loads((out/"dev.json").read_bytes())
    a.check(rec["source_sha"]==s.RAW_SHA and rec["dev_sha"]==a.sha(p)
         and rec["exposure_rows"]==0 and set(rec["seasons"])<=set(TRAIN),"开发季归档身份变化")
    f=pd.read_parquet(p)
    a.check(f.match_id.dtype==np.int64 and len(f)==rec["rows"] and f.season.isin(TRAIN).all()
        and s.utc(f._ready).lt(h.CUTOFF).all() and s.utc(f.kickoff_utc).lt(h.CUTOFF).all(),"冻结开发季越界")
    return f,rec

def attach_target_labels(f):
    # 预测全部结束后才从独立列投影读取固定压力季结算结果，不能回流训练。
    labels=pd.read_parquet(s.RAW,columns=s.KEY+LABELS,filters=[("season","==",s.EXP)]).set_index(s.KEY,verify_integrity=True)
    order=pd.MultiIndex.from_frame(f[s.KEY]); selected=labels.loc[order]
    a.check(selected.unit.isin(a.UNIT).all(),"未成熟结算不能伪造0")
    f=f.copy(); f["unit"]=selected.unit.to_numpy()
    observed=s.utc(selected.label_available_at).reset_index(drop=True)
    a.check(observed.notna().all(),"成熟时刻缺失")
    f["label_available_at"]=pd.concat([f.kickoff_utc+pd.Timedelta(minutes=150),observed],axis=1).max(axis=1)
    return s.prepare(f)

def score_stress(out,static,*,sample=False,include_card=True):
    from model.core.v2_engine import predict_v2_spec_bundle
    from model.core.serving import load_v2_model_package
    f=input_frame("stress",cols_of(static),labels=False)
    if sample:
        f=f.loc[f.match_id.eq(f.match_id.iloc[0])].reset_index(drop=True)
    a.check("unit" not in f and "label_available_at" not in f,"预测载入结算资料")
    f=f14(f,static)
    e=h.b4.enrich(h.b4.contract_quotes(f),"B04_B_5state_init_score")
    feat=[x[0] for x in static["model"]["feature_schema"]]
    geom=h.b4.geometry(e)[2]; probs=h.predict_dual(e,feat,static)
    card=out/"frozen_card"; pnew=probs.copy(); has_card=include_card and (card/"manifest.json").is_file() and not sample
    if has_card:
        _,rec=verified_dev(out); prior,booster=h.load_card(card,feat,rec["dev_sha"])
        flag=f.mcat.eq("card"); pnew[flag]=h.predict_card(e.loc[flag],feat,prior,booster)
        a.check(np.array_equal(probs[~flag],pnew[~flag]),"球/角预测改动")
    legal=(geom[:,None]&(1<<np.arange(5)))!=0
    for p in [probs,pnew]:
        a.check(np.isfinite(p).all() and (p>=0).all() and not p[~legal].any() and np.allclose(p.sum(1),1,atol=1e-12,rtol=0),"非法五态")
    f["legal_mask"]=geom; f[a.D]=probs@a.UNIT
    if has_card:f[a.X]=pnew@a.UNIT
    legacy=out/"frozen_legacy"/"model_package.joblib"
    if legacy.is_file() and not sample:
        sent=json.loads((legacy.parent/"receipt.json").read_bytes()); _,rec=verified_dev(out)
        a.check(sent["dev_sha"]==rec["dev_sha"] and sent["model_sha"]==a.sha(legacy)
                and pd.Timestamp(sent["max_ready"])<h.CUTOFF,"旧模型冻结身份/成熟时间错误")
        package=load_v2_model_package(legacy)
        package=package["bundle"]
        v=f.copy();v.loc[v.mcat.ne("goal"),"luck_overperf"]=0
        if package.get("canonical_centerer") is not None:v=package["canonical_centerer"].transform(v)
        pred=predict_v2_spec_bundle(package,v,return_bundle=True)
        f["legacy_raw"]=pred["score_raw_odd"]; f["score_policy"]=pred["score_policy"]
    return (f if sample else attach_target_labels(f)),{"illegal_mass":0.0,"card":has_card,"legacy":("legacy_raw" in f)}

def load_legacy(dev):
    portal=s.R/"artifacts/v4_phase1b_fusion0fit"; proof=a.signed(portal/"complete.json",a.FUSION)
    inputs=a.signed(portal/"input_sha256.json",proof["outputs"]["input_sha256.json"])
    frames=[]; missing=[]; used={}
    for raw,digest in inputs.items():
        p=Path(raw);w=p.parent.name
        if p.name not in {"TT-S.parquet","predictions.parquet"}:continue
        tries=(p,t.OUT/w/p.name,s.R/"artifacts/v4_phase1b_live31w/tt_s_only"/w/p.name)
        found=next((z for z in tries if z.is_file()),None)
        if found is None:missing.append(w);continue
        a.check(a.sha(found)==digest,"旧模型逐窗签名不符")
        f=pd.read_parquet(found);f=f.loc[f.arm.eq("L-TT-S")].copy()
        a.check(f.clock.eq(t.T20).all() and f.season.isin(s.DEV).all() and not f.duplicated(s.KEY).any(),"旧模型时钟/强键")
        frames.append(f);used[str(found)]=digest
    a.check(len(used)+len(missing)==31,"旧模型历史签名总数异常")
    if not frames:return None,missing,used
    v=pd.concat(frames,ignore_index=True)
    d=dev.loc[dev.match_id.isin(v.match_id.unique())].set_index(s.KEY,verify_integrity=True)
    v=v.set_index(s.KEY,verify_integrity=True)
    a.check(v.index.symmetric_difference(d.index).empty and np.array_equal(d.loc[v.index,"unit"],v.pure_unit)
        and np.array_equal(d.loc[v.index,"hk_odds"],v.hk_odds),"旧模型与双树同场价格/结果不符")
    v["legacy_raw"]=v.score_raw;v["score_policy"]=v.score
    return v.reset_index(),missing,used

def native(f):
    v=f.copy()
    v["round_no"]=v.team_played_min+1
    if "market" not in v:v["market"]=v.market_key
    a.check("score_policy" in v,"缺原生分数")
    z=run_big5_live_policy(v,score_col="score_policy",config=Big5LivePolicy(threshold=1.82,min_hk=.76,zpen_gamma=.15,
              away_corner_floor=1.55,watchlist_markets=WATCH))["official"]
    return z.assign(hit=z.pure_unit.gt(0),unbeaten=z.pure_unit.ge(0))

def topk(frame,arms,scope,cohort):
    # 精确比较同一场、同一报价的模型排序；不使用收益筛选，也不把 V3.4 分数叫概率/EV。
    result=[]
    available=frame.loc[frame.price_origin.eq("observed")] if scope=="observed_only" else frame
    for market in ("all",*s.MARKETS):
        x=available if market=="all" else available.loc[available.mcat.eq(market)]
        if not len(x):continue
        for period in (*s.DEV,s.EXP):
            q=x.loc[x.season.eq(period)]
            if q.empty:continue
            for arm in arms:
                a.check(np.isfinite(q[arm]).all(),"缺预测不能参加同池Top-K")
                z=q.sort_values([arm,*s.KEY],ascending=[False]+[True]*len(s.KEY),kind="stable").drop_duplicates("match_id")
                k=int(np.ceil(q.match_id.nunique()*.1));z=z.head(k)
                result.append({"scope":scope,"cohort":cohort,"season":period,"market":market,"arm":arm,
                    "fixtures":q.match_id.nunique(),"K":k,"mean_hk":z.hk_odds.mean(),"nonloss":z.pure_unit.ge(0).mean(),
                    "U":z.pure_unit.sum(),"W":z.pnl_w.sum()})
    return result

def archived_topk(dev):
    # 31窗已有等量 Top10% 逐单结果，完整保留，不能从入选名单反推出全候选或市场内排名。
    folder=s.R/"artifacts/v4_phase1b_fusion0fit"; proof=a.signed(folder/"complete.json",a.FUSION)
    path=folder/"neutral_picks.parquet";a.check(a.sha(path)==proof["outputs"]["neutral_picks.parquet"],"等量逐单签名不符")
    n=pd.read_parquet(path); n=n.loc[n.arm.isin(["L-TT-S",a.D])&n.scope.isin(["observed","all"])]
    a.check(n.match_id.dtype==np.int64 and n.season.isin(s.DEV).all(),"历史等量输入越界")
    sizes=n.groupby(["scope","window_id","arm"]).size().unstack("arm")
    a.check(sizes.notna().all().all() and sizes.nunique(axis=1).eq(1).all(),"旧Top-K两臂数量不齐")
    result=[]
    for (scope,period,arm),z in n.groupby(["scope","season","arm"]):
        pool=dev.loc[dev.season.eq(period)]
        if scope=="observed":pool=pool.loc[pool.price_origin.eq("observed")]
        result.append({"scope":"observed_only" if scope=="observed" else scope,"cohort":"签名31窗逐窗等量前10%","season":period,
                "market":"all","arm":"legacy_raw" if arm=="L-TT-S" else arm,"fixtures":pool.match_id.nunique(),
                "K":len(z),"mean_hk":z.hk_odds.mean(),"nonloss":z.pure_unit.ge(0).mean(),"U":z.pure_unit.sum(),"W":z.pnl_w.sum()})
    return result


def card_diag(picks,label,period):
    z=picks.loc[picks.mcat.eq("card")]
    if "decision_at" in z:z=z.sort_values(["decision_at","match_id"],kind="stable")
    def longest(f):
        failed=f.pure_unit.lt(0);return int(failed.groupby((~failed).cumsum()).sum().max()) if len(f) else 0
    over=z.loc[z.side_tag.eq("over")];under=z.loc[z.side_tag.eq("under")]
    return {"方案":label,"赛季":period,"全部单数":len(picks),"牌单数":len(z),
           "牌单占比%":100*len(z)/len(picks) if len(picks) else None,
           "大牌单数":int(z.side_tag.eq("over").sum()),"小牌单数":int(z.side_tag.eq("under").sum()),
           "大牌占牌单%":100*len(over)/len(z) if len(z) else None,"小牌占牌单%":100*len(under)/len(z) if len(z) else None,
           "牌最长连黑":longest(z),"小牌最长连黑":longest(under),
           "让盘单数":int(z.side_tag.isin(["home","away"]).sum()),
           "牌不败率%":100*z.pure_unit.ge(0).mean() if len(z) else None,
           "牌去走胜率%":100*z.pure_unit.gt(0).sum()/z.pure_unit.ne(0).sum() if z.pure_unit.ne(0).sum() else None,
           "牌纯U":z.pure_unit.sum(),"牌W":z.pnl_w.sum()}

def report(out,static,with_stress):
    dev,flags=s.dev_inputs(); source,src=a.archived(); cells,_=a.matrix(src)
    flags.update(archived_summary_sha256=a.sha(source),frozen_d_model_asset_id=h.MODEL_ID,
                 frozen_f14_sha256=__import__("hashlib").sha256(static["verified_bytes"]["feature_generators"]["F14"]).hexdigest(),
                 archived_neutral_sha256=a.sha(s.R/"artifacts/v4_phase1b_fusion0fit/neutral_picks.parquet"))
    v,missing,used=load_legacy(dev); stress=None; scored={}; picks={}; exp={}
    if with_stress:stress,scored=score_stress(out,static)
    started=time.perf_counter()
    for i,k in enumerate(cells,1):
        scope,gate,cap,arm=k
        tick=time.perf_counter()
        if arm in dev:
            picks[k]=s.select_history(dev,scope,gate,cap,arm)
            if stress is not None and arm in stress:
                joined=pd.concat([dev,stress],ignore_index=True,sort=False)
                p=s.select_history(joined,scope,gate,cap,arm);exp[k]=p.loc[p.season.eq(s.EXP)]
        spent=time.perf_counter()-tick
        print(f"[{i}/{len(cells)}] 历史分账 {scope}/{gate}/{cap}/{arm} | 本步 {spent:.1f}s | 预计剩余 {(time.perf_counter()-started)*(len(cells)-i)/i:.1f}s",flush=True)
    main,years,extra=s.tables(dev,None,cells,picks,stress,exp)
    top=archived_topk(dev); drift=[]
    for k,z in picks.items():
        label=cells[k]["main"][s.NEW[0]]
        for period in s.DEV:drift.append(card_diag(z.loc[z.season.eq(period)],label,period))
        if k in exp:drift.append(card_diag(exp[k],label,s.EXP))
    if v is not None:
        v["sales_day"]=(s.utc(v.decision_at)-pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
        z=native(v); zexp=native(stress) if stress is not None and "legacy_raw" in stress else None
        # 缺25窗绝不把6窗统计冒充31窗。完整31窗时使用原生完整表，与V4独立策略分账。
        label=L if not missing else f"{L}（仅{31-len(missing)}窗，不可比全31窗）"
        weeks=113 if not missing else pd.to_datetime(v.sales_day).dt.to_period("W-SUN").nunique()
        row=s.old.report_row(label,z,weeks); rr={k:row.get(k) for k in s.NEW}
        rr[s.NEW[4]]=" / ".join(f"{z.loc[z.season.eq(y),'pure_unit'].sum():+g}" for y in s.DEV)
        rr["均水"]=z.hk_odds.mean() if len(z) else None
        rr["连黑 / 连亏日"]=f"{row['最长连黑单']} / {row['最长连亏日']}"
        rr[s.NEW[-1]]=f"{len(zexp)}单 · {zexp.pure_unit.sum():+g}U / {zexp.pnl_w.sum():+.2f}W" if zexp is not None else "待核：无冻结旧模型本季预测"
        main=pd.concat([main,pd.DataFrame([rr],columns=s.NEW)],ignore_index=True)
        for period in (*s.DEV,s.EXP):
            dq=v.loc[v.season.eq(period)] if period in s.DEV else stress
            dq=dq if dq is not None and (period in s.DEV or zexp is not None) else None
            zp=z.loc[z.season.eq(period)] if period in s.DEV else zexp
            denom=dq.match_id.nunique() if dq is not None else None
            stats=s.old.report_row(label,zp,1) if zp is not None else None
            years.loc[len(years)]={"方案 / 版本":label,"赛季":period,"有效场次":denom,"出单数":len(zp) if zp is not None else None,
                "出单率%":100*len(zp)/denom if denom else None,"球单数":int(zp.mcat.eq("goal").sum()) if zp is not None else None,
                "角单数":int(zp.mcat.eq("corner").sum()) if zp is not None else None,"牌单数":int(zp.mcat.eq("card").sum()) if zp is not None else None,
                "均水":zp.hk_odds.mean() if zp is not None and len(zp) else None,
                **{i:stats[i] if stats is not None else None for i in ("不败率",a.U,a.W,"实际 ROI")},
                "状态":"已核对原生规则" if zp is not None else "缺旧模型","分母":"旧模型实际可核对窗口"}
            if zp is not None:drift.append(card_diag(zp,label,period))
        joint=dev.merge(v[s.KEY+["legacy_raw"]],on=s.KEY,how="inner",validate="one_to_one")
        for scope in ("all","observed_only"):
            top+=topk(joint,[a.D,"legacy_raw"]+([a.X] if a.X in joint else []),scope,f"共同{31-len(missing)}窗")
    if stress is not None:
        for scope in ("all","observed_only"):
            top+=topk(stress,[arm for arm in (a.D,a.X,"legacy_raw") if arm in stress],scope,"本季历史重构（不是线上原快照）")
    for k,cell in cells.items():
        label=cell["main"][s.NEW[0]]
        if k not in picks:
            for y in s.DEV:drift.append({"方案":label,"赛季":y,"状态":"缺逐单预测名单"})
        if k not in exp:drift.append({"方案":label,"赛季":s.EXP,"状态":"缺同模型连续历史或冻结预测"})
    raw,q=s.quote_frame()
    out.mkdir(parents=True,exist_ok=True)
    a.check(not any((out/k).exists() for k in ("main_15col.csv","season_4yr.csv","topk_v34_vs_v4.csv","drift_2627_cards.csv","summary.json")),"报告已存在，禁止覆盖")
    d=pd.DataFrame(drift)
    market=s.drift_table(raw,dev,years.loc[years["方案 / 版本"].isin([c["main"][s.NEW[0]] for c in cells.values()])],s.R/"data/europe_football.sqlite3")
    # 市场均线和赛果单列，不从选单结果倒推赔率。
    mr=market.loc[market["市场"].eq("card")&market["诊断"].str.startswith("每场")]
    files={"main_15col.csv":main,"season_4yr.csv":years,"topk_v34_vs_v4.csv":pd.DataFrame(top),
           "drift_2627_cards.csv":d,"market_line_context.csv":mr}
    for name,x in files.items():x.to_csv(out/name,index=False,encoding="utf-8-sig",float_format="%.4f")
    card_manifest=out/"frozen_card"/"manifest.json"; legacy_receipt=out/"frozen_legacy"/"receipt.json"; dev_receipt=out/"dev.json"
    frozen_sources={str(p.relative_to(out)):a.sha(p) for p in (card_manifest,legacy_receipt,dev_receipt) if p.is_file()}
    rec={"role":"read_only_stress","clock":"authorized reconstructed historical input; snapshot IDs absent; never strict online verification; new V3.4 package uses native production recipe, not historical TT-S identical weights",
         "raw":q,"flags":flags,"V34_missing_windows":missing,"V34_history_sha":used,"stress_model_checks":scored,
         "frozen_sources":frozen_sources,"card_fits":json.loads(card_manifest.read_bytes())["physical_fits"] if card_manifest.is_file() else 0,
         "legacy_logical_packages":json.loads(legacy_receipt.read_bytes())["logical_frozen_packages"] if legacy_receipt.is_file() else 0,
         "dev_ledger":extra,"output_sha256":{name:a.sha(out/name) for name in files},
         "missing_card_history":not flags["card_31w_complete"],"stress_predictions_fixtures":stress.match_id.nunique() if stress is not None else None,"historical_fits_this_report":0,
         "status":"PARTIAL" if missing or not flags["card_31w_complete"] or len(exp)!=len(cells) or not scored.get("legacy") else "RECONSTRUCTED_COMPLETE"}
    (out/"summary.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2,default=str),"utf-8")
    print(rec["status"],flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--step",choices=["preflight","prepare-dev","freeze-card","freeze-v34","report-dev","report"],required=True);cfg=p.parse_args()
    out=cfg.out;a.check(a.sha(s.RAW)==s.RAW_SHA,"正式底表身份变化")
    static=h.frozen_d(); start=time.perf_counter()
    print(f"[0/1] {cfg.step} | 本步 0.0s | 预计剩余待测",flush=True)
    if cfg.step=="preflight":
        f=input_frame("dev",cols_of(static),labels=True)
        print("dev",len(f),f.season.value_counts().to_dict(),str(f._ready.max()),"zero exposure")
    elif cfg.step=="prepare-dev":
        out.mkdir(parents=True,exist_ok=True);dev_source(out,static)
    elif cfg.step=="freeze-card":
        f,rec=verified_dev(out);h.freeze_card(out/"frozen_card",authorized_frame=f,source_sha=rec["dev_sha"])
    elif cfg.step=="freeze-v34":
        from model.pipelines.train import run_train
        _,rec=verified_dev(out); dest=out/"frozen_legacy";dest.mkdir(exist_ok=False)
        package=run_train("v34_live_clean",input_path=out/"dev_only.parquet",output_path=dest/"model_package.joblib",
               max_kickoff_utc=(h.CUTOFF-pd.Timedelta(microseconds=1)).isoformat(),run_id="research-v34-prejuly",
               releases_dir=dest/"release_evidence",kappa_profile="poisson")
        (dest/"receipt.json").write_text(json.dumps(dict(dev_sha=rec["dev_sha"],max_ready=rec["max_ready"],
                  model_sha=a.sha(package),logical_frozen_packages=1,role="historical_research_not_deployment"),indent=2),"utf-8")
    else:
        report(out,static,cfg.step=="report")
    print(f"[1/1] {cfg.step} | 本步 {time.perf_counter()-start:.1f}s | 预计剩余 0s",flush=True)
if __name__=="__main__":main()

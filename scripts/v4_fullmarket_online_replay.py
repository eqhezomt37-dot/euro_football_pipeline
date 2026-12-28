"""0-fit 历史合同回放。只输出开发季分组账，不输出逐场名单或调整任何线上参数。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
import time
from pathlib import Path

from scripts import v4_fullmarket_resid_archive as frozen
from scripts import v34_phase1a_d_native as native
from products.policy import select_v4_online
from products.settlement import settlement_pnl

import numpy as np
import pandas as pd
import psutil

cd, t, aa, check = frozen.cd, frozen.cd.t, frozen.aa, frozen.check
D, X, MIX = frozen.D, frozen.X, frozen.MIX
ARMS = (D, X, MIX)
SEASONS, MARKETS = cd.fusion.SEASONS, frozen.MARKETS
PORTAL = cd.c.OUT / "tt_s_only"
NATIVE_SHA = "4a6947ea7664a3c37d7a343c148a83f90f0156f17d552d93b471c142cdf52230"
PROFILES = ((.60, 5), (.70, 5), (.76, 5), (.60, 3), (.70, 3), (.76, 3))
TITLES = ("方案 / 版本", "注数", "周均单数", "各季出单占比 (23/24/25)", "球 / 角 / 牌占比", "不败率",
          "去走胜率", "纯 unit", "纯 unit 回撤", "实水 PnL", "实水回撤", "实际 ROI", "最长连黑单", "最长连亏日", "2026-27 纯 unit")
_WORKER_DF = None


def load_inputs():
    """复用原双树冻结成员的逐位 EV（不是重新从概率投影）；补牌头前验签及逐强键对账。"""
    record, _, _ = cd.checked_inputs()
    check(t.sha_file(frozen.CARD/"summary.json")==frozen.CARD_SHA and
          t.sha_file(PORTAL/"d_native_receipt.json")==NATIVE_SHA, "card or historic label identity")
    signed = cd.c.read(frozen.CARD/"summary.json")
    receipt = cd.c.read(PORTAL/"d_native_receipt.json")
    check(signed["windows"]==list(cd.c.WINDOWS) and signed["pack_sha256"]==cd.PACK_SHA
          and receipt["source_files"]==record["d_sources"], "contract drift")
    cols = list(dict.fromkeys(native.KEY+native.META+t.PROBS+["ev_unit","pool_tag"]))
    b,c = [t.restrict_dev(t.ROOT/p,cols) for p in t.D_FILES]
    g = native.combine(b,c).rename(columns={"ev_unit":D,"unit":"pure_unit"})
    g["pool_tag"] = b.set_index(native.KEY,verify_integrity=True).loc[pd.MultiIndex.from_frame(g[native.KEY]),"pool_tag"].to_numpy()
    g["pnl_w"]=settlement_pnl(g.pure_unit,g.hk_odds)
    g["hit"]=g.pure_unit.gt(0)
    g["unbeaten"]=g.pure_unit.ge(0)
    # B/C 强键和时钟已逐位校验。直接读取冻结 T-20 报价来源列，禁止用未来报价。
    qq = pd.read_parquet(t.ROOT/cd.c.T_PATH,columns=native.KEY+["price_origin","strict_quote_time","quote_timestamp","_decision"],
                         filters=[("season","in",list(SEASONS))]).set_index(native.KEY,verify_integrity=True)
    qt=qq.loc[pd.MultiIndex.from_frame(g[native.KEY])]
    check(np.array_equal(qt.price_origin.to_numpy(),g.price_origin.to_numpy()), "quote origin changed")
    for col in ("kickoff_utc","decision_at","label_available_at"):
        g[col]=t.utc(g[col]).astype("datetime64[ns, UTC]")
        check(g[col].notna().all(), "missing stored "+col)
    for col in ("strict_quote_time","quote_timestamp"):
        src=t.utc(qt[col]).reset_index(drop=True)
        check(src.le(g.decision_at).all(), "missing or future "+col)
    check(g.decision_at.eq(t.utc(qt._decision).reset_index(drop=True)).all()
          and g.decision_at.eq(g.kickoff_utc-pd.Timedelta(minutes=20)).all(), "wrong T-20 anchor")
    g["sales_day"]=(g.decision_at-pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
    g["opportunity_key"]=(g.market_key.astype(str)+"|"+g.kind.astype(str)+"|"+g.side_tag.astype(str)
                          +"|"+g.line.astype(float).astype(str)+"|"+g.is_star.astype(str))
    g["eligible"]=g.legal_mask.gt(0)
    observed=g.price_origin.eq("observed")
    check(len(g)==184534 and int(observed.sum())==89590 and g.match_id.nunique()==5247
          and set(g.window_id)==set(cd.c.WINDOWS) and g.match_id.dtype==np.dtype("int64")
          and not g.duplicated(["decision_at","match_id","opportunity_key"]).any()
          and not g.duplicated(aa.KEY).any() and g.groupby("match_id").decision_at.nunique().eq(1).all()
          and g.eligible.all() and set(g.price_origin)=={"observed","model_derived"}
          and observed.eq(g.is_star.eq(0)&g.pool_tag.eq("Real_Asian")&g.kind.isin(["hcap","total"])).all(),
          "wrong historical universe/identity/observed pool")
    parts=[]
    for w in cd.c.WINDOWS:
        p=frozen.CARD/(w+".parquet")
        check(t.sha_file(p)==signed["evidence"][w]["prediction_sha256"],"card file hash "+w)
        a=pd.read_parquet(p, filters=[("season","==",w.split("_")[0])])
        check(aa.key_digest(a)==signed["evidence"][w]["key_sha256"],"card key hash "+w)
        parts.append(a)
    mask=g.mcat.eq("card")
    old=g.loc[mask]
    new=aa.align_keys(pd.concat(parts,ignore_index=True),old)
    for col in ("season","mcat","line","hk_odds","pure_unit","pnl_w"):
        check(np.array_equal(new[col].to_numpy(),old[col].to_numpy()),"card anchor mismatch "+col)
    for col in ("decision_at","kickoff_utc"):
        check(np.array_equal(t.utc(new[col]).array.asi8,old[col].array.asi8),"card clock mismatch "+col)
    check(np.allclose(new[D],old[D],atol=2e-15,rtol=0),"old card model mismatch")
    legal=(old.legal_mask.to_numpy(dtype="int64")[:,None] & (1 << np.arange(5)))!=0
    for arm in (X,MIX):
        p5=new[[arm+"_"+col for col in t.PROBS]].to_numpy()
        aa.check_probs(p5,legal,old.pure_unit.to_numpy())
        check(np.allclose(p5@t.UNIT,new[arm],atol=2e-15,rtol=0),"card score/probability drift")
        g[arm]=g[D].copy()
        g.loc[mask,arm]=new[arm].to_numpy()
    floor_n=int(g.label_available_at.eq(g.kickoff_utc+pd.Timedelta(minutes=150)).sum())
    return g, receipt, dict(rows=len(g),observed_rows=int(observed.sum()),derived_rows=int((~observed).sum()),
        fixtures=g.match_id.nunique(),windows=len(cd.c.WINDOWS),label_at_150min_rows=floor_n,
        clock_evidence="OOF label_available_at; no independent live label-arrival log",
        strict_snapshot_sha256=record["t_source_sha256"],base_shas=record["d_sources"],
        card_summary_sha256=frozen.CARD_SHA,policy_sha256=receipt["policy_source_sha256"],old_receipt_sha256=NATIVE_SHA)


def replay(g, arm, gate, cap, *, include_wave_receipts=False):
    # 唯一线上算子；决策入参绝不携带赛果。仅返回后按输入行号作历史结算。
    cols=["match_id","opportunity_key","kickoff_utc","decision_at","label_available_at","eligible","legal_mask","hk_odds"]
    inp=g[cols].assign(ev_unit=g[arm],rowid=g.index.to_numpy(dtype="int64"))
    z,meta=select_v4_online(inp,mode="live_wave",cap=cap,hard_cap=cap,ev_min=.02,
         q25_mode="prior_positive_ev_q25",q_quantile=.25,history_maturity="mature_only",
         history_scope="expanding",history_unit="wave_fixture_best",history_ev_floor=.02,
         history_water_min=gate,exec_water_min=gate,q_comparison=">=",pool_rule_id="ALL20_LEGAL",
         model_id=arm,warmup_action="ev_only",oracle_hindsight=False,
         include_wave_receipts=include_wave_receipts)
    chosen=g.loc[z.rowid.to_numpy()].copy()
    check(not chosen.match_id.duplicated().any() and len(chosen)==len(z)
          and chosen.groupby("sales_day").size().le(cap).all()
          and np.array_equal(z.sales_day.to_numpy(),chosen.sales_day.to_numpy()),"non-causal day or duplicate")
    return chosen,len(meta["waves"])


def _init_worker(slim_df):
    """子进程单线程初始化，仅挂载回放所需的精简只读列，避免线程爆炸与重复传大表。"""
    for env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_key] = "1"
    global _WORKER_DF
    _WORKER_DF = slim_df


def _run_one_task(task):
    sc, gate, cap, arm = task
    tick = time.perf_counter()
    df = _WORKER_DF if sc == "all" else _WORKER_DF.loc[_WORKER_DF.price_origin.eq("observed")]
    z, waves = replay(df, arm, gate, cap, include_wave_receipts=False)
    return task, z.index.to_numpy(dtype="int64"), waves, time.perf_counter() - tick


def check_baseline(z,receipt):
    """同老回执逐一核对，防止重建时的浮点平分、时钟和销售日偏差。"""
    p=PORTAL/"d_native_selected.parquet"
    check(t.sha_file(p)==receipt["sha256"],"old roster signature")
    old=aa.align_keys(pd.read_parquet(p),z)
    for col in ("line","hk_odds","pure_unit","pnl_w"):
        check(np.array_equal(z[col].to_numpy(),old[col].to_numpy()),"native roster mismatch "+col)
    check(np.array_equal(z.sales_day.to_numpy(),old.policy_sales_day.to_numpy())
          and len(z)==receipt["full_summary"]["picks"],"native sales day or volume")


def report_row(name,z,weeks):
    s=frozen.stats(z,weeks)
    def split(vals):
        return " / ".join(f"{100*v/len(z):.1f}%" if len(z) else "—" for v in vals)
    pct=lambda v: round(v*100,2) if v is not None else None
    return dict(zip(TITLES,(name,s["rows"],round(s["per_week"],2),split(s["seasons"]),split(s["markets"]),
        pct(s["unbeaten_rate"]),pct(s["nonpush_hit"]),s["pure_unit"],round(s["max_daily_dd_pure_unit"],2),
        round(s["pnl_w"],2),round(s["max_daily_dd_pnl_w"],2),pct(s["roi"]),s["longest_black"],s["longest_losing_days"],"封存未读")))


def interval(ref,cur):
    # 完整连续日历而非“有单日”；同窗同块配对，不要求两臂挑中同一场。
    bounds={}
    for w in cd.c.WINDOWS:
        start=pd.Timestamp(w[-7:]+"-01",tz="UTC")
        bounds[w]=tuple((x-pd.Timedelta(hours=4,minutes=20)).date().isoformat()
                        for x in (start,start+pd.offsets.MonthBegin(1)-pd.Timedelta(microseconds=1)))
    def daily(g):
        return g.groupby(["window_id","sales_day"]).agg(hit=("unbeaten","sum"),n=("match_id","size"),
                                                         U=("pure_unit","sum"),W=("pnl_w","sum"))
    a,b=daily(ref).align(daily(cur),join="outer",fill_value=0)
    comp={}
    for k in ("hit","U","W"):
        args=(np.column_stack([a.n,b.n]) if k=="hit" else None)
        if not len(a) or (k=="hit" and min(a.n.sum(),b.n.sum())==0):
            comp[k]=dict(status="INSUFFICIENT_EVIDENCE",point_estimate=None,ci_low=None,ci_high=None)
            continue
        v=aa.bootstrap(a.index.get_level_values(0),a.index.get_level_values(1),
            np.column_stack([a[k],b[k]]),args,window_bounds=bounds,block_days=7,n_boot=2000,seed=42)
        comp[k]={q:v[q] for q in ("status","point_estimate","ci_low","ci_high")}
    return comp


def run(out,smoke=False,workers=6):
    start=time.perf_counter()
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    print("[0/1] 正在验签 31 窗基线、牌头及严格报价时点",flush=True)
    g,receipt,inputs=load_inputs()
    weeks=len(pd.to_datetime(g.sales_day).dt.isocalendar()[["year","week"]].drop_duplicates())
    check(weeks==113,"changed sales-week universe")
    spec=[("all",.60,5,D)] if smoke else [(sc,h,c,a) for sc in ("all","observed_only") for h,c in PROFILES for a in ARMS]
    inp_sec=time.perf_counter()-start
    eff_workers=1 if smoke or len(spec)<=1 else max(1,min(int(workers),len(spec)))
    report=dict(status="RUNNING",mode="BASELINE_SMOKE" if smoke else "HISTORICAL_REPLAY",
        complete=False,physical_fits=0,exposure_rows=0,weekly_denominator=weeks,workers=eff_workers,inputs=inputs,
        comparisons=[],input_seconds=inp_sec,scopes={"all":"原始全池，派生报价不是成交实证",
        "observed_only":"仅真报价，单独重放历史和本波；不等于全池出单后筛真报价"})
    print(f"[0/{len(spec)}] 验签完成 | {inp_sec:.1f}s | 开始按冻结合同逐波重放（{eff_workers} 进程）",flush=True)
    # 先并行跑完所有独立回放组合（仅传决策必需列，绝不传赛果列），再按固定顺序汇总与做 7 日块检验。
    slim_cols=["match_id","opportunity_key","kickoff_utc","decision_at","label_available_at",
               "eligible","legal_mask","hk_odds","sales_day","price_origin",*ARMS]
    slim=g[slim_cols].copy()
    raw_results={}
    if eff_workers==1:
        _init_worker(slim)
        for task in spec:
            t_key,idx,waves,sec=_run_one_task(task)
            raw_results[t_key]=(idx,waves,sec)
    else:
        with ProcessPoolExecutor(max_workers=eff_workers,initializer=_init_worker,initargs=(slim,)) as pool:
            for t_key,idx,waves,sec in pool.map(_run_one_task,spec):
                raw_results[t_key]=(idx,waves,sec)
    refs={}
    for i,(sc,gate,cap,arm) in enumerate(spec,1):
        idx,waves,sec=raw_results[(sc,gate,cap,arm)]
        z=g.loc[idx].copy()
        if (sc,gate,cap,arm)==("all",.6,5,D):
            check_baseline(z,receipt)
        key=(sc,gate,cap)
        name=f"{sc} · {'P19' if cap==5 else 'P11'} · {gate:.2f} · {arm}"
        row=dict(scope=sc,gate=gate,cap=cap,arm=arm,waves=waves,main=report_row(name,z,weeks),
            market={m:report_row(m,z[z.mcat.eq(m)],weeks) for m in MARKETS},
            source={s:report_row(s,z[z.price_origin.eq(s)],weeks) for s in ("observed","model_derived")},
            season={s:report_row(s,z[z.season.eq(s)],weeks) for s in SEASONS})
        if arm==D:
            refs[key]=z
        else:
            row["paired_7d_vs_D"]=interval(refs[key],z)
            if arm==MIX:
                del refs[key]
        row["seconds"]=sec
        report["comparisons"].append(row)
        report.update(seconds=time.perf_counter()-start,peak_mib=t.strict_peak_mib(psutil.Process()),
                      complete=i==len(spec),status="PASS" if i==len(spec) else "RUNNING")
        print(f"[{i}/{len(spec)}] {name} | {len(z)} 单 | 回放 {sec:.2f}s | 累计 {report['seconds']:.1f}s",flush=True)
    t.json_write(out/"summary.json",report)
    for cat in ("main","market","source","season"):
        rows=[]
        for v in report["comparisons"]:
            if cat=="main":
                rows.append(v["main"])
            else:
                rows.extend([{**d,TITLES[0]:v["main"][TITLES[0]]+" · "+k} for k,d in v[cat].items()])
        pd.DataFrame(rows,columns=TITLES).to_csv(out/(cat+".csv"),index=False,encoding="utf-8-sig")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path);p.add_argument("--smoke",action="store_true")
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args();run(args.out,args.smoke,args.workers)

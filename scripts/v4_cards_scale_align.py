"""单一预注册 0-fit 历史诊断：月初成熟配对 RMS 对齐；只输出汇总，不改线上策略。"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

# Windows 子进程在导入 NumPy 前锁线程；避免每个进程再启动多套 BLAS 线程。
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import pandas as pd
import psutil
from scripts import v4_fullmarket_online_replay as r

D, X = r.D, r.X
A = "C_card_prior_month_rms"
AO = A + "_observed"
OLD = r.cd.OUT / "online_policy_replay_31w_v1" / "summary.json"
OLD_SHA = "8497fb7e0fa2cadce103c61e911a0feebf80231b8cad2d3e255057afedd650a1"
SCOPES = ("all", "observed_only")
SCORES = ["mcat", "match_id", "decision_at", "kickoff_utc", "label_available_at", D, X]


def aligned_scores(rows):
    """同范围内每月共用一个正比例；对齐的是排序/门槛输入，绝不伪造新概率或期望值。"""
    # 仅该范围内的合法预测对，不看赛果、收益、是否曾入选。两臂逐行同权。
    g = rows[SCORES]
    card = g.mcat.eq("card")
    old, new = g[D], g[X]
    if not np.isfinite(g[[D, X]]).all().all() or not old[~card].equals(new[~card]):
        raise ValueError("非有限分数或非牌分数不一致")
    dec = pd.to_datetime(g.decision_at, utc=True)
    ko = pd.to_datetime(g.kickoff_utc, utc=True)
    label = pd.to_datetime(g.label_available_at, utc=True)
    if not (dec.notna() & ko.notna() & dec.lt(ko)).all():
        raise ValueError("非法决策时钟")
    month = dec.dt.tz_localize(None).dt.to_period("M").dt.start_time.dt.tz_localize("UTC")
    valid = card & label.notna() & label.ge(ko)
    ready = label.where(label.ge(ko + pd.Timedelta(minutes=150)), ko + pd.Timedelta(minutes=150))
    scores = new.copy()
    records = []
    for at in sorted(month.unique()):
        # 月初前已预测、已成熟；边界相等以及未知成熟时点一律排除。
        h = valid & dec.lt(at) & ready.lt(at)
        active = card & month.eq(at)
        n = int(h.sum())
        a = float(np.dot(old[h], old[h])) if n else 0.
        b = float(np.dot(new[h], new[h])) if n else 0.
        scale = float(np.sqrt(a / b)) if min(a, b) > 0 else 1.
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("非法刻度")
        scores.loc[active] = new[active] * scale
        records.append(dict(month_start=at.isoformat(), n=n, fixtures=int(g.loc[h,"match_id"].nunique()),
                            latest_ready=ready[h].max().isoformat() if n else None,
                            scale=scale, cold_or_degenerate=min(a, b) <= 0))
    return scores, records


def score_diagnostics(g):
    """看候选池尺度，再看固定真/推算报价与价格闸门下同场首位转换；后者不是完整策略。"""
    distributions = []
    transitions = []
    for label, pool in [("all", g), *list(g.groupby("price_origin"))]:
        for m, z in pool.groupby("mcat"):
            for arm in (D, X, A):
                v = z[arm]
                distributions.append(dict(price_slice=label, alignment_reference="all", market=m, arm=arm, n=len(v),
                    fixtures=int(z.match_id.nunique()), mean=float(v.mean()), sd=float(v.std(ddof=0)),
                    rms=float(np.sqrt(np.mean(v**2))), **{f"q{q}":float(v.quantile(q/100)) for q in (50,90,95,99)}))
    # 同一个可用盘口集合、同一场。只看同场首位的市场转换，不引入全日容量或事后筛选。
    base = g.loc[g.eligible & g.hk_odds.ge(.60)]
    def top(arm):
        return base.sort_values(["match_id",arm,"opportunity_key"],ascending=[True,False,True],
                 kind="stable").drop_duplicates("match_id").set_index("match_id")[["mcat","price_origin"]]
    dtop = top(D).add_suffix("_before")
    for arm in (X, A):
        paired = dtop.join(top(arm).add_suffix("_after"),validate="one_to_one")
        transitions.extend(paired.value_counts().rename("fixtures").reset_index().assign(arm=arm).to_dict("records"))
    return distributions, transitions


def selected_bridge(ref, z):
    """主格可逐合同对账：换盘不算增减场；净差由增删和同场换盘组成。"""
    k = r.native.KEY
    old = ref.set_index("match_id",drop=False,verify_integrity=True)
    new = z.set_index("match_id",drop=False,verify_integrity=True)
    both = old.index.intersection(new.index)
    same = old.loc[both,k].eq(new.loc[both,k]).all(axis=1)
    groups = (("removed",old.loc[~old.index.isin(both)]),("added",new.loc[~new.index.isin(both)]),
              ("switch_old",old.loc[same.index[~same]]),("switch_new",new.loc[same.index[~same]]),
              ("unchanged",old.loc[same.index[same]]))
    return pd.concat([a.groupby("price_origin",observed=True).agg(n=("pure_unit","size"),U=("pure_unit","sum"),
                W=("pnl_w","sum")).reset_index().assign(group=which) for which,a in groups]).to_dict("records")


def new_task(task):
    key, idx, waves, sec = r._run_one_task(task)
    return key, idx, waves, sec, r.t.strict_peak_mib(psutil.Process())


def run(out, smoke=False, workers=6):
    start = perf_counter()
    out = Path(out)
    if not (1 <= workers <= 6):
        raise ValueError("仅允许 1–6 进程")
    out.mkdir(exist_ok=False, parents=True)
    def progress(i,n,label,tick):
        dt = perf_counter()-start
        print(f"[{i}/{n}] {label} | 本步 {perf_counter()-tick:.1f}s | 预计剩余 {dt*(n-i)/max(1,i):.0f}s",flush=True)
    print("[0/1] 正在验签 31 窗冻结预测与原回放汇总",flush=True)
    r.check(r.t.sha_file(OLD) == OLD_SHA, "旧基线汇总 SHA 不符")
    old = r.cd.c.read(OLD)
    g, native, inputs = r.load_inputs()
    r.check(old["complete"] and len(old["comparisons"])==36 and inputs==old["inputs"],"输入不一致")
    weeks = old["weekly_denominator"]
    full, factors = aligned_scores(g)
    g[A] = full
    obs = g.price_origin.eq("observed")
    g.loc[obs, AO], obs_factors = aligned_scores(g.loc[obs])
    # 不给子进程任何比赛结果；只对新增候选调用权威选择器。原版与未对齐两臂直接搬既有回执。
    spec = [(s,h,c,A if s=="all" else AO) for s in SCOPES for h,c in r.PROFILES]
    slim_cols = ["match_id","opportunity_key","kickoff_utc","decision_at","label_available_at","eligible",
                 "legal_mask","hk_odds","sales_day","price_origin",A,AO]
    slim = g[slim_cols]
    if smoke:
        # 单窗仅测新路径能运行；决策历史在此冒烟中截短，不能当整段成绩。
        t0 = perf_counter()
        month = list(r.cd.c.WINDOWS)[1]
        slim = slim.loc[g.window_id.eq(month)]
        r._init_worker(slim)
        _, idx, waves, _, peak = new_task(spec[0])
        rec = dict(status="SMOKE",window=month,selected=len(idx),waves=waves,
            seconds=perf_counter()-start,peak_mib=peak,physical_fits=0,baseline_replays=0)
        r.t.json_write(out/"summary.json", rec)
        progress(1,1,f"局部冒烟完成，{len(idx)} 条",t0)
        return rec
    progress(1,15,"输入与月冻结因果系数已就绪",start)
    tick = perf_counter()
    distributions, transitions = score_diagnostics(g)
    frozen_ref_file = r.PORTAL / "d_native_selected.parquet"
    r.check(r.t.sha_file(frozen_ref_file)==native["sha256"],"原 1849 单签名不符")
    old_sel = pd.read_parquet(frozen_ref_file)
    # 从输入强键取回有出处的销售日与三市场，禁止用事后“最优合同”重造旧名单。
    ref = old_sel[r.native.KEY].merge(g,on=r.native.KEY,how="left",validate="one_to_one",sort=False)
    r.check_baseline(ref,native)
    results = {}
    peaks = {}
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if workers==1:
        r._init_worker(slim)
        for i,task in enumerate(spec,1):
            key,idx,waves,sec,peak = new_task(task)
            results[key]=(idx,waves,sec); peaks[str(key)]=peak
            progress(i+1,15,f"新增候选 {key[:3]} 完成",perf_counter()-sec)
    else:
        with ProcessPoolExecutor(max_workers=workers,initializer=r._init_worker,initargs=(slim,)) as pool:
            jobs = [pool.submit(new_task,k) for k in spec]
            for i,fut in enumerate(as_completed(jobs),1):
                key,idx,waves,sec,peak = fut.result()
                results[key]=(idx,waves,sec); peaks[str(key)]=peak
                progress(i+1,15,f"新增候选 {key[:3]} 完成",perf_counter()-sec)
    tick=perf_counter()
    archived = [v for v in old["comparisons"] if v["arm"] in (D,X)]
    r.check(len({(v["scope"],v["gate"],v["cap"],v["arm"]) for v in archived})==24,"原结果不完整")
    comparisons = list(archived)
    daily=[]
    bridge=[]
    for sc,h,c,arm in spec:
        idx,waves,sec = results[sc,h,c,arm]
        z = g.loc[idx]
        name=f"{sc} · {'P19' if c==5 else 'P11'} · {h:.2f} · {A}"
        m=dict(scope=sc,gate=h,cap=c,arm=A,waves=waves,seconds=sec,main=r.report_row(name,z,weeks),
               market={k:r.report_row(k,z[z.mcat.eq(k)],weeks) for k in r.MARKETS},
               source={k:r.report_row(k,z[z.price_origin.eq(k)],weeks) for k in ("observed","model_derived")},
               season={k:r.report_row(k,z[z.season.eq(k)],weeks) for k in r.SEASONS})
        # 绝对区间：同一批日块，零分子参考臂保留相同分母。不是与旧臂成对比较。
        neutral=z.assign(unbeaten=False,pure_unit=0.,pnl_w=0.)
        m["absolute_7d"]=r.interval(neutral,z)
        if (sc,h,c)==("all",.6,5):
            m["paired_7d_vs_D"]=r.interval(ref,z)
            bridge=selected_bridge(ref,z)
        comparisons.append(m)
        daily.append(z.groupby(["window_id","sales_day","price_origin"]).agg(n=("match_id","size"),
                  nonloss=("unbeaten","sum"),U=("pure_unit","sum"),W=("pnl_w","sum")).reset_index()
                  .assign(scope=sc,gate=h,cap=c,arm=A))
    progress(14,15,"完成三季、盘源与连续七日块评估",tick)
    tick=perf_counter()
    for cat in ("main","source","season","market"):
        rows=[]
        for v in comparisons:
            if cat=="main": rows.append(v["main"])
            else: rows.extend([{**d,r.TITLES[0]:v["main"][r.TITLES[0]]+" · "+k} for k,d in v[cat].items()])
        pd.DataFrame(rows,columns=r.TITLES).to_csv(out/(cat+".csv"),index=False,encoding="utf-8-sig")
    pd.concat(daily,ignore_index=True).to_csv(out/"candidate_daily.csv",index=False)
    pd.DataFrame(distributions).to_csv(out/"score_distribution.csv",index=False)
    pd.DataFrame(transitions).to_csv(out/"same_fixture_transitions.csv",index=False)
    rec=dict(status="PASS",complete=True,design="one positive prior-month paired-row RMS ratio; independent by scope",
       semantics="policy ranking and EV thresholds use the transformed score; five-state probabilities, quoted odds and settlement unchanged",
       physical_fits=0,exposure_rows=0,baseline_replays=0,archived_rows=24,new_replays=12,inputs=inputs,
       stored_label_floor_rows=inputs["label_at_150min_rows"],baseline_sha256=OLD_SHA,
       selector_sha256=r.t.sha_file(Path(r.t.ROOT)/"products/policy.py"),
       replay_sha256=r.t.sha_file(Path(r.__file__)),candidate_script_sha256=r.t.sha_file(Path(__file__)),
       factors={"all":factors,"observed_only":obs_factors},main_paired_roster_bridge=bridge,comparisons=comparisons,
       ci_contract="7-day paired delta vs D only for archived all/P19/.60 roster; other original arms have no signed daily ledger. Absolute 95% intervals for every new cell. hit in fractions, U/W in cumulative units.",
       seconds=perf_counter()-start,parent_peak_mib=r.t.strict_peak_mib(psutil.Process()),workers=workers,
       max_single_worker_peak_mib=max(peaks.values()))
    r.t.json_write(out/"summary.json",rec)
    progress(15,15,"36 格历史成绩与证据落盘",tick)
    return rec


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--workers",type=int,default=6)
    ap.add_argument("--smoke",action="store_true")
    args=ap.parse_args()
    run(args.out,smoke=args.smoke,workers=args.workers)

"""31个冻结 Dev 窗的离线预测融合；不拟合，不搜索权重，不运行线上策略。"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from scripts import v34_phase1b as b
from scripts import v34_phase1a_evaluate as ev
from scripts.v34_phase1b_contract import T_PATH
from infrastructure.eval_protocol import window_calendar_block_bootstrap
from products.settlement import settlement_pnl

np, pd, t = b.np, b.pd, b.t
L, D = "L-TT-S", "D-Live"
R, Z = "F-Rank50", "F-Z50"
ARMS = (L, D, R, Z, "F-Rank70L", "F-Rank70D")
SCOPES = ("observed", "all", "model_derived")
SEASONS = ("2023-24", "2024-25", "2025-26")
OLD_B = Path(r"D:\euro_football_phase1b_live31w\artifacts\v4_phase1b_live31w")
OUT = t.ROOT / "artifacts/v4_phase1b_fusion0fit"
SIGNED_EVALUATION = "f991f527266fd1870fa74bd59df9f28881fb71ac2fea823de4c1e5d3d8702261"
KEY = ev.KEY
FIT_COUNT = 0


def align(left, right):
    """先验证两个预测确为同一集合、时钟、结算与价格，再按机会主键连接。"""
    for x in (left, right):
        t.check(x.match_id.dtype == np.dtype("int64") and not x[KEY].isna().any().any()
                and not x.duplicated(KEY).any(), "missing/duplicate key or non-int64 ID")
        t.check(x.season.isin(SEASONS).all() and x.clock.eq(t.T20).all()
                and t.utc(x.decision_at).eq(t.utc(x.kickoff_utc)-pd.Timedelta(minutes=20)).all(),
                "wrong cohort or clock")
    cols = ["line","hk_odds","pure_unit","kickoff_utc","decision_at","sales_day","season","league",
            "market","mcat","kind","is_half","is_star","pnl_w","y_win","y_unb"]
    a, d = [x.set_index(KEY, verify_integrity=True).sort_index() for x in (left,right)]
    pd.testing.assert_frame_equal(a[cols], d[cols], check_exact=True)
    t.check(np.isfinite(a[["score","score_raw"]]).all().all() and np.isfinite(d[["score","score_raw"]]).all().all()
            and np.array_equal(a.pnl_w, settlement_pnl(a.pure_unit,a.hk_odds)), "invalid score or settlement")
    x = a[cols].assign(**{L:a.score_raw,D:d.score_raw,"legacy_policy_score":a.score}).reset_index()
    x["hit"] = x.pure_unit.gt(0).astype("int64")
    x["unbeaten"] = x.pure_unit.ge(0).astype("int64")
    return x


def inputs():
    src = b.strict_out(OLD_B)
    portal = src / "full_31w_evaluation"
    pre = b.read(OLD_B/b.RECEIPT)
    cert = b.read(portal/"complete.json")
    hashes = {}
    def verified(path, expected):
        actual = t.sha_file(path)
        t.check(actual == expected, "SHA mismatch: "+str(path))
        hashes[str(path)] = actual
    verified(portal/"complete.json", SIGNED_EVALUATION)
    t.check(pre["status"]==cert["status"]=="PASS" and pre["contract_sha256"]==cert["contract_sha256"]==
            b.fingerprint({k:v for k,v in pre.items() if k!="contract_sha256"})
            and pre["windows"]==list(b.WINDOWS) and cert["windows"]==31 and cert["arms"]==[L,D],
            "31-window protocol mismatch")
    hashes[str(OLD_B/b.RECEIPT)]=t.sha_file(OLD_B/b.RECEIPT)
    for name,digest in cert["outputs"].items():
        verified(portal/name,digest)
    native_doc=b.read(src/"d_native_receipt.json")
    t.check(native_doc["status"]=="PASS" and native_doc["source_files"]==pre["d_sources"], "D receipt differs")
    verified(src/"d_native_selected.parquet",native_doc["sha256"])
    hashes[str(src/"d_native_receipt.json")]=t.sha_file(src/"d_native_receipt.json")
    for fn,h in {**pre["d_sources"],T_PATH:pre["t_source_sha256"]}.items():
        path=b.DATA/fn
        t.check(set(t.pq.read_table(path,columns=["season"]).column(0).unique().to_pylist())<=set(t.DEV),
                "non-Dev source must not have its payload opened")
        verified(path,h)
    b.parity_gate(pre,OLD_B)
    hashes[str(OLD_B/"tt_s_parity"/t.SMOKE/"train_receipt.json")]=t.sha_file(OLD_B/"tt_s_parity"/t.SMOKE/"train_receipt.json")
    frames=[]
    for w in b.WINDOWS:
        if w in t.WINDOWS:
            proof=b.verify_window(b.OLD/w,w)
            t.check(proof==pre["reused"][w],w+": invalid accepted anchor")
            file=b.OLD/w/"predictions.parquet"
            f=pd.read_parquet(file,filters=[("arm","in",[L,D]),("season","==",w.split("_")[0])])
            left,right=f[f.arm.eq(L)],f[f.arm.eq(D)]
            hashes[str(file)]=proof["aggregate_sha256"]
        else:
            t.check(b.strict_verified(w,src,pre),w+": unverified strict prediction")
            file=src/w/"TT-S.parquet"
            left=pd.read_parquet(file)
            # 与 strict_eval 同一 d_pred：仅需已冻结验证行的身份/标签/元数据，不重建训练/校准表。
            right=t.d_pred(left.assign(unit=left.pure_unit,_when=left.decision_at),w,b.DATA)
            hashes[str(file)]=b.read(src/w/"TT-S.receipt.json")["sha256"]
        t.check(set(left.window_id)==set(right.window_id)=={w} and set(left.arm)=={L} and set(right.arm)=={D}
                and len(left)==pre["records"][w]["t20_rows"],w+": bad window")
        x=align(left,right)
        t.check(x.match_id.nunique()==pre["records"][w]["t20_fixtures"] and
                x.price_origin.value_counts().to_dict()==pre["records"][w]["t20_price_origin"],w+": count drift")
        frames.append(x)
    x=pd.concat(frames,ignore_index=True)
    t.check(len(x)==184534 and x.match_id.nunique()==5247 and not x.duplicated(KEY).any()
            and x.groupby("match_id").window_id.nunique().eq(1).all()
            and x.price_origin.value_counts().to_dict()=={"observed":89590,"model_derived":94944},"frozen universe drift")
    return x, portal, hashes


def transforms(x):
    """主/敏感性权重固定。每场只看本场共同时点；历史标准化只消费已结束窗口的预测分数。"""
    t.check(x.groupby("match_id").decision_at.nunique().eq(1).all(), "fixture spans multiple decisions")
    order=sorted(x.window_id.unique())
    cols=[L,D]
    pct=x.groupby("match_id",sort=False)[cols].rank(method="average",pct=True)
    out=x.copy()
    for arm,wl in ((R,5),(ARMS[4],7),(ARMS[5],3)):
        out[arm]=(wl*pct[L]+(10-wl)*pct[D])/10
    used=[]
    moments=[]; last=None
    for w in order:
        vals=x.loc[x.window_id.eq(w),cols]
        times=x.loc[vals.index,"decision_at"]
        t.check(last is None or last < times.min(),"overlapping time windows")
        if not moments:
            group=vals.groupby(x.loc[vals.index,"match_id"])
            z=(vals-group.transform("mean"))/group.transform("std",ddof=0).replace(0.,np.nan)
            z=z.fillna(0.)
        else:
            # 稳定合并既往窗口均值与中心矩；从不读标签、同窗其他场或未来预测。
            n,sum_z=sum(a for a,_,_ in moments),sum(a*m for a,m,_ in moments)
            mu=sum_z/n
            sd=np.sqrt(sum(ss+a*(m-mu)**2 for a,m,ss in moments)/n)
            t.check(np.isfinite(sd).all() and (sd>0).all(), "degenerate historical standard deviation")
            z=(vals-mu)/sd
        out.loc[vals.index,Z]=z.mean(axis=1)
        used.append(dict(window_id=w,prior_rows=sum(a for a,_,_ in moments),
                         source="previous_windows_population_sd" if moments else "first_window_fixture_population_sd",
                         last_prior_decision=None if last is None else str(last)))
        m=vals.mean().to_numpy()
        moments.append((len(vals),m,((vals.to_numpy()-m)**2).sum(axis=0)))
        last=times.max()
    t.check(np.isfinite(out[list(ARMS)]).all().all(),"invalid fused scores")
    return out,used


def grouped_rank_corr(x, first, second):
    """每场平均秩的 Pearson；零方差场不伪装为 0，最后比赛等权。"""
    by=x.match_id
    ranks=x[[first,second]].groupby(by).rank(method="average")
    z=ranks-ranks.groupby(by).transform("mean")
    prod=(z.iloc[:,0]*z.iloc[:,1]).groupby(by).sum()
    ss=(z*z).groupby(by).sum()
    return prod/np.sqrt(ss.iloc[:,0]*ss.iloc[:,1]).replace(0.,np.nan)


def correlation(x):
    rows=[]
    for cohort,book in [("pooled",x),*x.groupby("season")]:
        for scope,g in scopes(book):
            for lcol,scale in ((L,"neutral_raw"),("legacy_policy_score","stored_score")):
                within=grouped_rank_corr(g,lcol,D)
                rows.append(dict(cohort=cohort,scope=scope,score_definition=scale,rows=len(g),
                                 fixtures=g.match_id.nunique(),pearson=g[lcol].corr(g[D]),
                                 spearman=g[lcol].corr(g[D],method="spearman"),
                                 fixture_equal_rank_corr=within.mean(),valid_fixtures=within.count()))
    return pd.DataFrame(rows)


def scopes(x):
    return [(s,x if s=="all" else x.loc[x.price_origin.eq(s)]) for s in SCOPES]

def evaluate(x):
    rows,picks=[],[]
    for (w,season),book in x.groupby(["window_id","season"],sort=True):
        for scope,g in scopes(book):
            for arm in ARMS:
                v=g.assign(score_raw=g[arm])
                # 直接沿用原始三项权威计算；不对融合套用任一方的生产策略。
                ic=ev.rank_ic(v)
                best=ev.sorted_best(v,"score_raw")
                k=int(np.ceil(len(best)*.1))
                pick=best.head(k)
                at=best.score_raw.iloc[k-1]
                above=int((best.score_raw>at).sum())
                tied=int(best.score_raw.eq(at).sum())
                rec=dict(window_id=w,season=season,scope=scope,arm=arm,eligible_rows=len(g),
                         eligible_fixtures=len(best),**ic,**ev.metrics(pick),
                         cutoff_score=float(at),at_cutoff=tied,selected_at_cutoff=k-above,
                         ambiguous_selected=(k-above if tied>k-above else 0))
                rows.append(rec)
                keep=[*KEY,"line","is_half","is_star","season","sales_day","market","mcat","league","hk_odds",
                      "score_raw","pure_unit","pnl_w","hit","unbeaten"]
                picks.append(pick[keep].assign(scope=scope,arm=arm))
    m=pd.DataFrame(rows)
    p=pd.concat(picks,ignore_index=True)
    pooled=[]
    for cohort,g in [("pooled",m),*m.groupby("season")]:
        for (scope,arm),a in g.groupby(["scope","arm"]):
            n=a.rows.sum()
            pooled.append(dict(cohort=cohort,scope=scope,arm=arm,windows=len(a),rows=int(n),
                eligible_rows=int(a.eligible_rows.sum()),eligible_fixtures=int(a.eligible_fixtures.sum()),
                fixture_equal_spearman=((a.fixture_equal_spearman*a.n_ic_fixtures).sum()/a.n_ic_fixtures.sum() if a.n_ic_fixtures.sum() else np.nan),
                n_ic_fixtures=int(a.n_ic_fixtures.sum()),hit_n=int(a.hit_n.sum()),unbeaten_n=int(a.unbeaten_n.sum()),
                hit_rate=a.hit_n.sum()/n,unbeaten_rate=a.unbeaten_n.sum()/n,
                pure_unit=a.pure_unit.sum(),pnl_w=a.pnl_w.sum(),water_per_pick=a.pnl_w.sum()/n,
                worst_window_dd_unit=a.max_daily_dd_pure_unit.max(),worst_window_dd_water=a.max_daily_dd_pnl_w.max(),
                chosen_on_ambiguous_cutoff=int(a.ambiguous_selected.sum())))
    return m,p,pd.DataFrame(pooled)


def prove_base(portal,p,m):
    """不仅对上总分；原两臂逐窗原选单、两类得分、日回撤和全池 IC 均须与签名表一致。"""
    table=pd.read_csv(portal/"metrics.csv")
    signed=pd.read_parquet(portal/"picks.parquet", filters=[("comparison","==",L+":"+D),("policy","==","neutral_top10")])
    for scope in SCOPES:
        name=scope+"_common"
        a=p.loc[p.scope.eq(scope)&p.arm.isin((L,D))]
        f=signed.loc[signed.scope.eq(name)]
        idcols=["arm",*KEY]
        cols=["line","pure_unit","pnl_w","hk_odds","score_raw"]
        pd.testing.assert_frame_equal(a.set_index(idcols,verify_integrity=True)[cols].sort_index(),
                                     f.set_index(idcols,verify_integrity=True)[cols].sort_index(),check_exact=True)
        a=m.loc[m.scope.eq(scope)&m.arm.isin((L,D))].set_index(["arm","window_id"]).sort_index()
        base=table.loc[table.comparison.eq(L+":"+D)].set_index(["arm","window_id"]).sort_index()
        for suffix,metrics in (("",["n_ic_fixtures","fixture_equal_spearman"]),
                               (":neutral_top10",["rows","hit_n","unbeaten_n","pure_unit","pnl_w",
                                                  "max_daily_dd_pure_unit","max_daily_dd_pnl_w"])):
            z=base.loc[base.scope.eq(name+suffix)]
            pd.testing.assert_frame_equal(a[metrics],z[metrics],check_dtype=False,check_exact=False,atol=1e-12,rtol=0)
    ref= pd.read_csv(portal/"coverage.csv")
    t.check(len(ref)==31 and ref.same_line.sum()==184534 and
            (ref[["changed","a_only","b_only","same_line_changed_price","fixtures_only_a","fixtures_only_b"]]==0).all().all(),
            "signed coverage contains mismatches")


def overlaps(picks):
    results,parts,slices=[],[],[]
    for scope,g in picks.loc[picks.arm.isin([L,D])].groupby("scope"):
        ll,dd=(g.loc[g.arm.eq(arm)].set_index(KEY,verify_integrity=True) for arm in (L,D))
        overlap=ll.index.intersection(dd.index)
        u=len(ll)+len(dd)-len(overlap)
        shared_fixture=len(set(ll.index.get_level_values("match_id"))&set(dd.index.get_level_values("match_id")))
        results.append(dict(scope=scope,L_n=len(ll),D_n=len(dd),common_contracts=len(overlap),union_contracts=u,
                            jaccard=len(overlap)/u,shared_fixtures=shared_fixture,
                            same_fixture_different_contract=shared_fixture-len(overlap)))
        for label,data in (("both",ll.loc[overlap]),("only_L",ll.drop(index=overlap)),("only_D",dd.drop(index=overlap))):
            h=data.reset_index()
            parts.append(dict(scope=scope,partition=label,**ev.metrics(h)))
            h["hk_band"]=pd.cut(h.hk_odds,[-np.inf,.60,.76,1.,np.inf],
                               labels=["<0.60","0.60..0.76","0.76..1.00",">=1.00"],right=False)
            for axis in ("mcat","market","league","hk_band"):
                for value,a in h.groupby(axis,observed=True):
                    slices.append(dict(scope=scope,partition=label,axis=axis,value=value,**ev.metrics(a)))
    return tuple(pd.DataFrame(a) for a in (results,parts,slices))


def paired(p):
    bounds={}
    for w in sorted(p.window_id.unique()):
        first=pd.Timestamp(w.split("_")[1]+"-01",tz="UTC")
        last=first+pd.offsets.MonthBegin(1)-pd.Timedelta(microseconds=1)
        bounds[w]=tuple((v.tz_convert("Asia/Shanghai")-pd.Timedelta(hours=12)).strftime("%Y-%m-%d") for v in (first,last))
    rows=[]
    for scope,g in p.groupby("scope"):
        for baseline,arm in [(L,D),*((s,f) for s in (L,D) for f in (R,Z)),
                             *(("zero",a) for a in ARMS)]:
            absolute=baseline=="zero"
            a=g.loc[g.arm.isin((baseline,arm))]
            for metric in (("unbeaten","water_per_pick") if absolute else ("hit","unbeaten","pure_unit","pnl_w")):
                field="pnl_w" if metric=="water_per_pick" else metric
                daily=a.groupby(["window_id","sales_day","arm"])[field].agg(["sum","size"]).unstack(fill_value=0)
                daily=daily.reindex(columns=pd.MultiIndex.from_product([["sum","size"],[baseline,arm]]),fill_value=0)
                num=daily["sum"].to_numpy(dtype="float64",copy=True)
                den=None
                if metric in ("hit","unbeaten","water_per_pick"):
                    den=daily["size"].to_numpy(dtype="float64",copy=True)
                    if absolute:
                        den[:,0]=den[:,1]
                res=window_calendar_block_bootstrap(daily.index.get_level_values(0),daily.index.get_level_values(1),
                    num,den,window_bounds=bounds,block_days=7,n_boot=2000,seed=42)
                res.pop("windows")
                rows.append(dict(scope=scope,reference=baseline,candidate=arm,metric=metric,
                                 estimand="marginal" if absolute else "candidate_minus_reference",
                                 ci_width=(res["ci_high"]-res["ci_low"] if res["status"]=="OK" else None), **res))
    return pd.DataFrame(rows)


def main(out=OUT):
    start=last=time.monotonic()
    def mark(i,title):
        nonlocal last
        now=time.monotonic()
        print(f"[{i}/5] {title} DONE | 本步 {now-last:.1f}s | 预计剩余 {(5-i)*(now-start)/i:.1f}s",flush=True)
        last=now
    x,portal,hashes=inputs()
    mark(1,"验证31窗原始输入、零行差及同价同钟")
    x,history=transforms(x)
    corr=correlation(x)
    mark(2,"生成冻结融合分数并计算独立相关性")
    m,p,pooled=evaluate(x)
    prove_base(portal,p,m)
    ov,parts,slices=overlaps(p)
    mark(3,"逐窗等覆盖选单与原始两臂选单逐键对账")
    inter=paired(p)
    frozen=b.read(portal/"calendar_intervals.json")
    for _,z in inter[(inter.reference==L)&(inter.candidate==D)].iterrows():
        old=next(s for s in frozen if s["comparison"]==L+":"+D and s["scope"]==z.scope+"_common" and s["metric"]==z.metric)
        for field in ("point_estimate","ci_low","ci_high","p_value","p_upper_bound"):
            val=z[field]
            t.check((pd.isna(val) and old.get(field) is None) or np.isclose(val,old.get(field,np.nan) if old.get(field) is not None else np.nan,atol=1e-12,rtol=0),
                    "frozen paired block replay differs: "+field)
    mark(4,"复算双基准配对7日块区间与分母")
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    outputs={}
    for name,df in (("window_metrics",m),("pooled_season_metrics",pooled),("correlations",corr),("overlap",ov),
                    ("overlap_partitions",parts),("overlap_slices",slices),("intervals",inter),("z_history",pd.DataFrame(history))):
        dest=out/(name+".csv")
        df.to_csv(dest,index=False,encoding="utf-8-sig")
        outputs[dest.name]=t.sha_file(dest)
    dest=out/"neutral_picks.parquet"
    p.to_parquet(dest,index=False);outputs[dest.name]=t.sha_file(dest)
    dest=out/"input_sha256.json"
    t.json_write(dest,hashes);outputs[dest.name]=t.sha_file(dest)
    rec=dict(status="PASS",purpose="historical, offline neutral equal coverage; not a production policy",
             baseline_sha="55a857c829ec1e7a125d82cfbbc936bc7b454d79",fit_count=FIT_COUNT,exposure_rows=0,
             windows=len(b.WINDOWS),fixtures=x.match_id.nunique(),rows=len(x),duplicate_keys=0,
             alignment_delta=0,input_hashes=len(hashes),arms=list(ARMS),main_blends=[R,Z],primary_scope="observed",
             comparison="candidate minus reference; rates are proportions, U and W totals; p is empirical sign-crossing tail",
             ties="average within-fixture ranks; full fixture before source split; original sorted_best and per-window ceil",
             resampling="paired stratified non-wrapping seven-calendar-day blocks, B=2000 seed=42; dates without picks kept",
             z_first_window=history[0]["window_id"],source_clock="strict_t20 quote; historical XI announcement time not established by this work",
             elapsed_seconds=round(time.monotonic()-start,3),peak_working_set_mib=round(b.psutil.Process().memory_info().peak_wset/2**20,2) if hasattr(b.psutil.Process().memory_info(),"peak_wset") else None,
             outputs=outputs)
    t.json_write(out/"complete.json",rec)
    mark(5,"写入轻量回执、独立选单明细与输出字节签名")
    return rec


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    main(parser.parse_args().out)

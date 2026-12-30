"""三项固定临场护栏：1-4轮因果重放 / 分市场观察 / 港水0.70和0.76。无训练。"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from products.policy import _batch_live_replay, mirror_five_state, _FIVE_P
from scripts import v4_live_policy_deepdive as deep

p, a, s = deep.p, deep.a, deep.s
SIX = {"2023-24_2023-11", "2023-24_2024-03", "2024-25_2024-11",
       "2024-25_2025-03", "2025-26_2025-11", "2025-26_2026-03"}
CELL = (60, .70, None)  # 当波可见数的30%，至少2，无额外硬上限。
BASE, HARD, WATER = "基线", "第5轮起重选", "最低港水0.76"
POST, FIRST = "基线中过滤前4轮（不补位）", "基线中仅前4轮（诊断）"


def rounds(g):
    """沿用 V3.4 原生 team_played_min + 1，不用赛后最终排名或日历估算。"""
    x = pd.to_numeric(g.team_played_min, errors="raise")
    a.check(x.notna().all() and x.ge(0).all() and x.eq(np.floor(x)).all(), "比赛轮次不可得")
    a.check(x.groupby(g.match_id).nunique().le(1).all(), "同场下两队最少已赛轮次不一致")
    return x.astype("int64") + 1


def select_rows(frame, water):
    # frame 已在含所有互补报价时镜像投影；此后才在独立来源池中进行水门/成熟历史/容量筛选。
    picked, threshold = _batch_live_replay(frame, ev_floor=.06, water_min=water,
        cells=[CELL], cap_mode="ratio", cap_ratio=.30)[CELL]
    a.check(not picked.match_id.duplicated().any() and picked.hk_odds.ge(water).all(), "重复比赛或不达水门")
    return picked.rowid.to_numpy(np.int64), threshold


def diag_rows(z):
    """先区分预测均值偏差和价格偏差；推算盘没有独立可观测成交报价。"""
    rows = []
    for keys, v in z.groupby(["season", "market_key", "kind", "mcat", "price_origin"], sort=True):
        rows.append(dict(zip(("season","market_key","kind","mcat","price_origin"),keys)) | {
            "n":len(v), "unbeaten_pct":100*v.unbeaten.mean(), "pure_u":v.unit.sum(), "water_w":v.pnl_w.sum(),
            "roi_pct":100*v.pnl_w.mean(), "mean_pred_minus_unit":(v.pred-v.unit).mean(),
            "brier_5state":v.bs.mean(), "nll":v.nll.mean()})
    return rows


def row15(label, z, weeks, pressure):
    m=p.stats(z); ys=p.periods(z,s.DEV); n=len(z)
    pct=lambda r:None if r is None else 100*r
    part=lambda vs:" / ".join(f"{100*i/n:.1f}%" if n else "—" for i in vs)
    return dict(zip(s.NEW,[label,n,n/weeks,part([ys[y]["n"] for y in s.DEV]),
        " / ".join(f"{ys[y]['pure']:+g}" for y in s.DEV),part(m["market"]),m["odds"],pct(m["unb"]),
        pct(m["hit"]),m["pure"],m["dd"],m["w"],pct(m["roi"]),f"{m['loss']} / {m['days']}d",pressure]))


def verify_scope(g):
    observed = g.price_origin.eq("observed")
    a.check(g.price_origin.isin(["observed","model_derived"]).all(), "未知报价来源")
    # 市场名含星号不是筛选证据；原始来源、盘型及星标均须一致。
    z=g[observed]
    a.check(z.pool_tag.eq("Real_Asian").all() and z.kind.isin(["hcap","total"]).all(), "真报价池来源或盘型错位")
    a.check((~z.is_star.astype(bool)).all() and not z.kind.eq("team_total").any()
            and not z.market_key.eq("corner_asian_half").any(), "真报价池混入派生")
    return observed


def run(out, h2h, smoke=False):
    start=time.monotonic()
    def log(n,detail):
        t=time.monotonic()-start
        print(f"[{time.strftime('%H:%M:%S')}] [{n}/8] {detail} | 已用{t:.1f}s | 预计剩余{((8-n)*t/n if n else 30):.0f}s",flush=True)
    log(0,"读取已签名开发OOF（0 fits）")
    out.mkdir(parents=True,exist_ok=False)
    g,_,identity=deep.authorized_source("aligned_v2")
    a.check(g.match_id.dtype==np.int64 and len(g.window_id.unique())==31 and set(g.season)==set(s.DEV)
            and g.decision_at.lt(p.template.h.CUTOFF).all() and g.label_available_at.lt(p.template.h.CUTOFF).all(),
            "非31窗、时间越界或ID错误")
    if smoke:g=g[g.window_id.eq(sorted(g.window_id.unique())[0])].copy()
    g["round_no"]=rounds(g)
    f=g[deep._input_fields(g)].assign(ev_unit=g[a.X],rowid=g.index.to_numpy(np.int64))
    for c in _FIVE_P:f[c]=g[a.X+"_"+c]
    f=mirror_five_state(f)  # 按 match / source / snapshot 独立配对；投影共享一次，不重新扫格。
    g["pred"]=f.ev_unit.to_numpy()
    probs=f[list(_FIVE_P)].to_numpy()
    labels=(2*g.unit+2).to_numpy(np.int64)
    a.check(np.isin(g.unit,[-1,-.5,0,.5,1]).all(), "未知五态结算")
    truth=probs[np.arange(len(g)),labels]
    g["bs"]=np.square(probs).sum(axis=1)-2*truth+1
    g["nll"]=-np.log(np.clip(truth,1e-15,1))
    observed=verify_scope(g);den=p.source_denoms(g)
    pressure="开发合同表；本轮冻结压力结果见四季表"
    main=[];guard=[];period=[];detail=[];counts=[];picks=[];overlap=[];bench=[]
    log(1,f"签名通过：{len(g)}行/{g.match_id.nunique()}场，镜像冻结")
    for j,name in enumerate(("all","observed_only")):
        qs=g if name=="all" else g[observed]
        # 必须从全部合格行去掉前4轮，重新累计可见场数与成熟历史，不把 post-filter 当真实护栏。
        zs={}
        for i,(arm,water,valid) in enumerate(((BASE,.7,qs.index),(HARD,.7,qs.index[qs.round_no.ge(5)]),(WATER,.76,qs.index))):
            ii,th=select_rows(f.loc[valid],water); zs[arm]=g.loc[ii].copy()
            log(2+3*j+i,f"{name}/{arm}：{len(ii)}场")
            if not smoke and arm in (BASE,WATER):
                want={("all",BASE):(1322,298,146.1055),("observed_only",BASE):(1326,257.5,103.31),
                      ("all",WATER):(1326,237,114.096),("observed_only",WATER):(1315,189,74.705)}[(name,arm)]
                a.check(len(ii)==want[0] and qs.loc[ii].unit.sum()==want[1]
                        and np.isclose(qs.loc[ii].pnl_w.sum(),want[2],atol=1e-4,rtol=0),"已冻结基线未复现")
        z=zs[BASE];zs[FIRST]=z[z.round_no.le(4)];zs[POST]=z[z.round_no.ge(5)]
        for arm,z in zs.items():
            q=p.stats(z); b=zs[BASE]
            overlap.append({"pool":name,"arm":arm,"n":len(z),"baseline_shared_fixtures":len(set(z.match_id)&set(b.match_id)),
                            "joined_same_contract":len(z.merge(b[s.KEY],on=s.KEY,how="inner"))})
            for ygroup,zz in [("31窗",z)]+([] if smoke else [("共同6窗",z[z.window_id.isin(SIX)])]):
                weeks=den[name]["weeks"] if ygroup=="31窗" else pd.to_datetime(qs[qs.window_id.isin(SIX)].sales_day).dt.to_period("W-SUN").nunique()
                label=f"{arm}（{ygroup}）"; item=row15(label,zz,weeks,pressure)
                if name=="all":main.append(item)
                else:guard.append({"方案":label,"真盘单数":len(zz),"不败率":item["不败率"],"纯U":item["纯 unit"],
                    "实水W":item["实水 PnL"],"实水ROI%":item["实际 ROI"]})
            for season,v in [(y,z[z.season.eq(y)]) for y in s.DEV]+[("开发合并",z)]:
                ms=p.stats(v); period.append({"报价池":name,"方案":arm,"赛季":season,"有效比赛":qs.match_id.nunique() if season=="开发合并" else qs.loc[qs.season.eq(season),"match_id"].nunique(),
                    "单数":len(v),"不败率":(100*ms["unb"] if len(v) else None),"纯U":ms["pure"],"实水W":ms["w"],"实水ROI%":(100*ms["roi"] if len(v) else None),"纯U日回撤":ms["dd"],"实水日回撤":ms["wdd"]})
            if arm in (BASE,HARD,WATER):
                picks.append(z[s.KEY+["season","decision_at","unit","hk_odds","pnl_w","round_no"]].assign(pool=name,arm=arm))
        # 按机会层和选单层分别列示误差，不按开发三季事后删除市场。
        for level,z in (("all_opportunities",qs),("selected",zs[BASE])):
            for r in diag_rows(z):r.update(pool=name,level=level);detail.append(r)
        counts.append(dict(pool=name,rows=len(qs),fixtures=qs.match_id.nunique(),
            quote_combos=qs.groupby(["pool_tag","price_origin","is_star","kind"],dropna=False).size().rename("n").reset_index().to_dict("records")))
        if not smoke:
            src=h2h/("h2h_6w_all.csv" if name=="all" else "h2h_6w_obs.csv")
            old=pd.read_csv(src,encoding="utf-8-sig"); v=old[old[s.NEW[0]].str.startswith("现役 V3.4 原生")]
            a.check(len(v)==1,"无唯一现役同6窗行")
            rec=v.iloc[0].to_dict();bench.append(dict(source=src.name,sha=a.sha(src),identity=a.sha(a.ROOT/"model/registry/deployments/active.json")))
            if name=="all":main.append(rec)
            else:guard.append(dict(zip(("方案","真盘单数","不败率","纯U","实水W","实水ROI%"),[rec[x] for x in (s.NEW[0],"注数","不败率","纯 unit","实水 PnL","实际 ROI")])))
    for rows,file in ((main,"table1_all15.csv"),(guard,"table2_obs6.csv"),(period,"table3_seasons.csv"),
                      (detail,"watchlist.csv"),(overlap,"selection_overlap.csv")):
        pd.DataFrame(rows).to_csv(out/file,index=False,encoding="utf-8-sig",float_format="%.5f")
    pd.concat(picks,ignore_index=True).to_parquet(out/"selected.parquet",index=False)
    manifest=a.BASE/"dual_31w_devonly_v2/frozen_d/manifest.json"
    p.write_json(out/"receipt.json",dict(input=identity,pools=counts,baseline_receipts=bench,physical_fits=0,
        contract={"ev":">0.06","history_quantile":">=q70","history":"60d mature_only wave_fixture_best","cap":"ceil(visible * 0.30) with min=2; no extra hard cap","hk":"history and execution >= 0.70 or >= 0.76","round":"team_played_min+1"},
        dev_windows=sorted(g.window_id.unique()),exposure_manifest_exists_at_finish=manifest.is_file(),exposure_rows=0,
        elapsed_s=time.monotonic()-start,peak_rss_mib=p.old.t.strict_peak_mib(p.psutil.Process()),
        outputs_sha256={x.name:a.sha(x) for x in out.iterdir() if x.is_file()}),exclusive=True)
    log(8,"三表、逐市场分季误差及逐单回执完成")



def append_pressure(out, candidates, manifest, dev_dir, official):
    """固定候选只做历史压力重放；先验签开发及预测原件。仅写新目录。"""
    start=time.monotonic()
    def log(n,what):
        t=time.monotonic()-start
        print(f"[{time.strftime('%H:%M:%S')}] [{n}/4] {what} | 已用{t:.1f}s | 预计剩余{(t*(4-n)/n if n else 20):.0f}s", flush=True)
    log(0,"读取同源压力母表、开发冻结产物和独立基线")
    out.mkdir(parents=True,exist_ok=True)
    a.check(not any(out.iterdir()),"不覆写已有压力产物")
    m=json.loads(manifest.read_bytes()); dev=json.loads((dev_dir/"receipt.json").read_bytes())
    a.check(m["fits"]==0 and not m["pressure_is_selection_input"] and m["raw_sha"]==s.RAW_SHA
            and m["frozen_dual_sha"]==a.sha(a.BASE/"dual_31w_devonly_v2/frozen_d/manifest.json")
            and m["frozen_card_sha"]==a.sha(p.template.OUT/"frozen_card/manifest.json")
            and m["parquet_sha"]==a.sha(candidates) and all(a.sha(dev_dir/k)==v for k,v in dev["outputs_sha256"].items()),
            "压力逐行档案或开发回执输出验签失败")
    raw=pd.read_parquet(candidates)
    a.check(raw.pure_unit.isin(a.UNIT).all(), "压力结果单位非法")
    tg=s.prepare(raw.assign(unit=raw.pure_unit))
    a.check(np.allclose(tg.pnl_w,raw.pnl_w,atol=1e-12,rtol=0), "压力结算重算不一致")
    a.check(set(tg.season)=={s.EXP} and len(tg)==24018 and tg.match_id.nunique()==604,"压力分母错误")
    # 分开先在全部同源双边报价上投影，再各按自己的历史和当前可见状态选；不从全部池选单截出真盘。
    g,_,ident=deep.authorized_source("aligned_v2")
    a.check(ident==dev["input"] and set(g.season)==set(s.DEV),"开发回放来源变化")
    # 完整最近60天成熟历史；可安全跳过更早开发行仅在跨季空档自身已超过60天时。
    first=tg.decision_at.min()
    before=g.label_available_at.ge(first-pd.Timedelta(days=60))
    frames=[];evals=[];idx=0
    for source in (g.loc[before],tg):
        if not len(source): continue
        q=source.copy().reset_index(drop=True); q["round_no"]=rounds(q);verify_scope(q)
        q.index=pd.RangeIndex(idx,idx+len(q));idx+=len(q)
        pp=q[[a.X+"_"+v for v in _FIVE_P]].to_numpy(dtype="float64")
        legal=(q.legal_mask.to_numpy(np.int64)[:,None] & (1<<np.arange(5)))!=0
        a.check(np.isfinite(pp).all() and np.all(pp>=0) and np.all(pp[~legal]==0)
                and np.allclose(pp.sum(1),1,atol=1e-12,rtol=0), "牌头/双树五态合同错误")
        fields=m["selector_identity_fields"]
        a.check(set(fields)<=set(q) and set(p.INPUT)<=set(fields),"政策同源身份不齐")
        f=q[fields].assign(ev_unit=pp@a.UNIT,rowid=q.index.to_numpy(np.int64))
        for j,n in enumerate(_FIVE_P):f[n]=pp[:,j]
        frames.append(mirror_five_state(f)[p.INPUT+["rowid","ev_unit"]]);evals.append(q)
    f=pd.concat(frames);q=pd.concat(evals); official_hash={}; measures={}; rows=[]; ledger=[]
    log(1,f"冻结压力 {len(tg)} 行、604场；沿用开发成熟历史 {int(before.sum())} 行")
    for j,scope in enumerate(("all","observed_only")):
        z=q if scope=="all" else q[q.price_origin.eq("observed")]; cohorts={}
        for arm,water,ok in ((BASE,.70,z.index),(HARD,.70,z.index[z.round_no.ge(5)]),(WATER,.76,z.index)):
            ids,_=select_rows(f.loc[ok],water)
            cohorts[arm]=z.loc[ids].loc[lambda d:d.season.eq(s.EXP)]
        b=cohorts[BASE];cohorts[FIRST]=b[b.round_no.le(4)];cohorts[POST]=b[b.round_no.ge(5)]
        for arm,v in cohorts.items():
            ms=p.stats(v);measures[scope,arm]=ms
            # 基线及不补位诊断与AGY独立档案（三表仅显示到2位）的固定对照不可漂移。
            if arm in (BASE,POST):
                expected={("all",BASE):(165,17,.71),("all",POST):(116,8,-2.91),
                          ("observed_only",BASE):(164,14.5,-2.56),("observed_only",POST):(115,10,-1.75)}[scope,arm]
                a.check((ms["n"],ms["pure"])==expected[:2] and abs(ms["w"]-expected[2])<.00501,
                        f"独立四季基线不复现：{scope}/{arm} {ms['n']}/{ms['pure']}/{ms['w']}")
            rows.append(dict(zip(("报价池","方案","赛季","有效比赛","单数","不败率","纯U","实水W","实水ROI%","纯U日回撤","实水日回撤"),
                  (scope,arm,s.EXP,int(z.loc[z.season.eq(s.EXP),"match_id"].nunique()),len(v),100*ms["unb"],
                   ms["pure"],ms["w"],100*ms["roi"],ms["dd"],ms["wdd"]))))
            if arm in (BASE,HARD,WATER):ledger.append(v[s.KEY+["unit","decision_at","hk_odds","pnl_w","round_no"]].assign(pool=scope,arm=arm))
        log(2+j,f"{scope}：固定三项重放；逐项核对基线与不补位参考")
    headline=pd.read_csv(dev_dir/"table1_all15.csv");season=pd.read_csv(dev_dir/"table3_seasons.csv")
    of=official/"main_15col_all.csv"; agy=pd.read_csv(of);offv=agy.loc[agy[s.NEW[0]].str.startswith("现役 V3.4"),s.NEW[-1]]
    a.check(len(offv)==1,"没有唯一现役压力参考")
    for i,v in headline[s.NEW[0]].items():
        if str(v).startswith("现役 V3.4"): headline.at[i,s.NEW[-1]]=offv.iloc[0];continue
        arm=next((k for k in (BASE,HARD,WATER,POST,FIRST) if v==k+"（31窗）" or v==k+"（共同6窗）"),None)
        a.check(arm is not None,"未识别开发对照");x=measures["all",arm]
        headline.at[i,s.NEW[-1]]=f"{x['n']}单 · {100*x['unb']:.2f}% · {x['pure']:+g}U / {x['w']:+.2f}W"
    for file in ("main_15col_all.csv","main_15col_obs.csv","season_4yr.csv"):official_hash[file]=a.sha(official/file)
    for data,file in ((headline,"table1_all15.csv"),(pd.read_csv(dev_dir/"table2_obs6.csv"),"table2_obs6.csv"),
             (pd.concat([season,pd.DataFrame(rows)],ignore_index=True),"table3_seasons.csv"),(pd.DataFrame(rows),"pressure_both_pools.csv")):
        data.to_csv(out/file,index=False,float_format="%.5f",encoding="utf-8-sig")
    pd.concat(ledger,ignore_index=True).to_parquet(out/"selected_2627.parquet",index=False)
    p.write_json(out/"receipt.json",dict(role="frozen contracts historical reconstruction; no selection or fitting",
        inputs_sha={"pressure_frame":m["parquet_sha"],"pressure_manifest":a.sha(manifest),"dev_receipt":a.sha(dev_dir/"receipt.json"),
            "agy_tables":official_hash},memory_dev_rows_60d=int(before.sum()),fits=0,rows=len(tg),fixtures=tg.match_id.nunique(),
        elapsed_s=time.monotonic()-start,outputs_sha256={x.name:a.sha(x) for x in out.iterdir() if x.is_file()}),exclusive=True)
    log(4,"四季并表与独立逐单回执完成")


if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--h2h",type=Path,help="经AGY核准的同6窗现役基线目录")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--pressure",nargs=4,type=Path,metavar=("ROWS","MANIFEST","DEV_DIR","AGY_4YR"))
    args=parser.parse_args()
    if args.pressure:append_pressure(args.out,*args.pressure)
    elif args.h2h:run(args.out,args.h2h,args.smoke)
    else:parser.error("指定 --h2h 或 --pressure")
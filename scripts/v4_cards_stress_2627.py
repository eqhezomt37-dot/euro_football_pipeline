"""冻结双树 / 单牌头的历史透视报表。报告未知值，不把名单缺失视作零单。"""
import os
for _name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_name]="1"

import argparse
import json
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from products.settlement import effective_cards, settlement_pnl
from scripts import v4_cards_076_evidence as a
from scripts import v4_cards_stress_head as h
from scripts import v4_fullmarket_online_replay as old

R=a.ROOT; OUT=a.BASE/"stress_2627_new15col_v1"
CACHE=Path("D:/euro_football_pipeline_v34_h2h/artifacts/m3_v34_h2h/cache/v4_live_t20_dual_oof.parquet")
RAW=R/"model/artifacts/datasets/big5_v32_live_t20_train_clean.parquet"
RAW_SHA="d731ab748c45cf02718f93e952160b7f887c3dd07d6cfe70a062db0ba984df95"
DEV=("2023-24","2024-25","2025-26"); EXP="2026-27"
MARKETS=("goal","corner","card"); STRAT=(a.D,a.X); KEY=a.KEY
NEW=["方案 / 版本","注数","周均单数","各季出单占比 (23/24/25)","分季纯U (23/24/25)","球 / 角 / 牌占比","均水",
     "不败率","去走胜率","纯 unit","纯 unit 回撤","实水 PnL","实际 ROI","连黑 / 连亏日","26-27 (单数 · 纯U / 实水W)"]
def utc(x): return pd.to_datetime(x,utc=True,format="mixed",errors="raise").astype("datetime64[ns, UTC]")


def integer_split(n, displayed):
    # 只有显示的一位小数能唯一反推整数、且三市场合计正确时才接受。
    possible=[[i for i in range(n+1) if n and f"{100*i/n:.1f}%"==p.strip()] for p in displayed.split("/")]
    if not n: return [0,0,0]
    if len(possible)!=3 or any(len(x)!=1 for x in possible):return [None]*3
    unique=[v[0] for v in possible]
    a.check(sum(unique)==n,"三市场单数不合");return unique


def prepare(g):
    g=g.copy().reset_index(drop=True)
    a.check(g.match_id.dtype==np.int64 and g.match_id.gt(0).all() and not g.duplicated(KEY).any(),"比赛 ID/强键异常")
    for c in ("kickoff_utc","decision_at","label_available_at"):g[c]=utc(g[c])
    a.check(g.decision_at.eq(g.kickoff_utc-pd.Timedelta(minutes=20)).all()
        and g.label_available_at.ge(g.kickoff_utc+pd.Timedelta(minutes=150)).all(),"时钟或成熟门槛异常")
    g["sales_day"]=(g.decision_at-pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
    g["opportunity_key"]=g.market_key+"|"+g.kind+"|"+g.side_tag+"|"+g.line.astype(float).astype(str)+"|"+g.is_star.astype(str)
    g["eligible"]=g.legal_mask.gt(0);a.check(g.eligible.all(),"混入非法盘口")
    g["pure_unit"]=g.unit;g["pnl_w"]=settlement_pnl(g.unit,g.hk_odds)
    g["unbeaten"]=g.unit.ge(0);g["hit"]=g.unit.gt(0)
    return g


def dev_inputs():
    a.check(a.sha(CACHE)==a.DUAL,"双树 OOF 身份不符")
    g=prepare(pd.read_parquet(CACHE))
    a.check(len(g)==184534 and g.match_id.nunique()==5247 and set(g.season)==set(DEV)
            and g.price_origin.eq("observed").sum()==89590,"31窗机会池变化")
    g[a.D]=.5*(g.ev_unit_lgbm+g.ev_unit_xgb)
    a.check(np.allclose(g[a.D],g.ev_unit,rtol=0,atol=2e-15),"双树 EV 身份变化")
    g.drop(columns=["ev_unit"],inplace=True)
    source,_=a.archived()
    flags={"dual_oof":str(CACHE),"dual_sha256":a.DUAL,"archived_summary":str(source),"card_31w_complete":False}
    folder=old.frozen.CARD; summary=folder/"summary.json"
    if summary.is_file():
        rec=a.signed(summary,old.frozen.CARD_SHA)
        parts=[]
        for w in old.cd.c.WINDOWS:
            p=folder/(w+".parquet")
            a.check(a.sha(p)==rec["evidence"][w]["prediction_sha256"],"牌预测签名变化："+w)
            parts.append(pd.read_parquet(p,columns=KEY+[a.X]))
        scored=pd.concat(parts).set_index(KEY,verify_integrity=True)[a.X]
        mask=g.mcat.eq("card");idx=pd.MultiIndex.from_frame(g.loc[mask,KEY])
        a.check(idx.is_unique and idx.symmetric_difference(scored.index).empty,"牌 OOF 强键不齐")
        g[a.X]=g[a.D];g.loc[mask,a.X]=scored.reindex(idx).to_numpy()
        flags["card_31w_complete"]=True
    return g,flags


def select_history(g,scope,gate,cap,arm):
    frame=g if scope=="all" else g.loc[g.price_origin.eq("observed")]
    z,_=old.replay(frame,arm,gate,cap,include_wave_receipts=False)
    return z


def verify_selected(z,row):
    # 必须与既有签名回执的分季注数/纯U/实水/回撤全对，才允许回填实际选单的均水。
    for data,s in [(z,row["main"]),*((z.loc[z.season.eq(t)],row["season"][t]) for t in DEV)]:
        got=old.report_row("",data,113)
        for c in ("注数","不败率","去走胜率","纯 unit","纯 unit 回撤","实水 PnL","实水回撤","最长连黑单","最长连亏日"):
            a.check(got[c]==s[c],f"名单与归档不符：{row['scope']} {row['gate']} {row['cap']} {row['arm']} {c} {got[c]} != {s[c]}")


def tables(dev, raw, cells, rosters, stress=None, stress_rosters=None):
    rows=[];years=[];extras=[]
    stress_rosters=stress_rosters or {}
    for key,item in cells.items():
        scope,gate,cap,arm=key; main=item["main"]; selected=rosters.get(key)
        if selected is not None: verify_selected(selected,item)
        total=main[a.N]; splits=[item["season"][s] for s in DEV]
        a.check(sum(z[a.N] for z in splits)==total and sum(z[a.U] for z in splits)==main[a.U],"分季账不合")
        label=main[NEW[0]]; exp=stress_rosters.get(key)
        extras.append({"name":label,"dev_water_drawdown":main[a.WDD],"mean_odds_source":"selected roster" if selected is not None else "MISSING_SELECTED_ROSTER"})
        r={k:main.get(k) for k in NEW};r[NEW[4]]=" / ".join(f"{z[a.U]:+g}" for z in splits)
        r["均水"]=None if selected is None or selected.empty else round(selected.hk_odds.mean(),4)
        r["连黑 / 连亏日"]=f"{main['最长连黑单']} / {main['最长连亏日']}"
        r[NEW[-1]]="待核：未获严格预测" if exp is None else f"{len(exp)}单 · {exp.pure_unit.sum():+g}U / {exp.pnl_w.sum():+.2f}W"
        rows.append(r)
        for ss in (*DEV,EXP):
            d=dev if ss in DEV else stress
            scope_opps=None if d is None else d.loc[d.season.eq(ss)&(True if scope=="all" else d.price_origin.eq("observed"))]
            denom=None if scope_opps is None else int(scope_opps.match_id.nunique())
            pick=(None if selected is None else selected.loc[selected.season.eq(ss)]) if ss in DEV else exp
            stats=item["season"][ss] if ss in DEV else (old.report_row("",exp,1) if exp is not None else None)
            n=None if stats is None else stats[a.N]
            market_counts=[None]*3 if stats is None else (integer_split(n,stats[NEW[5]]) if pick is None else [int(pick.mcat.eq(m).sum()) for m in MARKETS])
            years.append({"方案 / 版本":label,"赛季":ss,"有效场次":denom,"出单数":n,"出单率%":round(100*n/denom,2) if denom and n is not None else None,
                          "球单数":market_counts[0],"角单数":market_counts[1],"牌单数":market_counts[2],
                          "均水":round(pick.hk_odds.mean(),4) if pick is not None and len(pick) else None,
                          **{k:(stats[k] if stats else None) for k in ("不败率",a.U,a.W,"实际 ROI")},
                          "状态":"已回放核对" if pick is not None else ("已验签汇总；缺逐单均水" if ss in DEV else "严格输入未完成，不是0单"),
                          "分母":"历史固定合同全池，不另加前四轮筛选" if denom is not None else "严格合格分母待核"})
    return pd.DataFrame(rows,columns=NEW),pd.DataFrame(years),extras

def quote_frame():
    cols=["match_id","season","kickoff_utc","decision_as_of_utc","live_cutoff_utc","quote_time","snapshot_id",
          "source_quote_ids","team_played_min","label_available_at","mcat","kind","market_key","side_tag","line","is_half","is_star","price_origin"]
    a.check(a.sha(RAW)==RAW_SHA,"原始本季表指纹变化，需重新确认范围")
    raw=pd.read_parquet(RAW,columns=cols,filters=[("season","in",[*DEV,EXP])])
    for key in ("kickoff_utc","decision_as_of_utc","live_cutoff_utc","quote_time","label_available_at"): raw[key]=utc(raw[key])
    zz=raw.loc[raw.season.eq(EXP)];cut=zz.kickoff_utc-pd.Timedelta(minutes=20)
    a.check(zz.match_id.dtype==np.int64 and len(zz)==25436 and zz.match_id.nunique()==608,"新季原表口径变化")
    flags=dict(rows=len(zz),fixtures=int(zz.match_id.nunique()),R5_fixtures=int(zz.loc[zz.team_played_min.ge(4),"match_id"].nunique()),
        late_quote=int(zz.quote_time.gt(cut).sum()),no_quote_time=int(zz.quote_time.isna().sum()),
        ontime_quote=int(zz.quote_time.le(cut).sum()),no_snapshot_id=int(zz.snapshot_id.isna().sum()),
        scheduled_t20=int((zz.decision_as_of_utc.eq(cut)&zz.live_cutoff_utc.eq(cut)).sum()),
        raw_sha256=RAW_SHA,warning="时钟字段与真实可见特征不是同一证据；R5 与旧全池范围单列")
    return raw,flags


def drift_table(raw,dev,annual,db_path):
    """描述性诊断：一场一条全场真大小盘；去双边、半场、让盘、推算盘。赛果只在此处分表读取。"""
    from model.features.match_spine import open_readonly_db
    from model.features.v2_loaders import load_settlement_events
    market_names={"goal":"goal_line","corner":"corner_line","card":"card_line"}
    ss=raw.loc[raw.price_origin.eq("observed")&raw.side_tag.eq("over")&raw.kind.eq("total")
             &raw.is_half.eq(0)&raw.is_star.eq(0)&raw.market_key.eq(raw.mcat.map(market_names))
             &raw.quote_time.le(raw.kickoff_utc-pd.Timedelta(minutes=20))&
             (raw.season.eq(EXP)|raw.match_id.isin(dev.match_id.unique()))].copy()
    a.check(not ss.duplicated(["season","match_id","mcat"]).any() and np.isfinite(ss.line).all(),"重复或无值全场盘口")
    ids=set(map(int,ss.match_id)); scores={}
    with closing(open_readonly_db(db_path)) as conn:
        cur=conn.cursor()
        ev=load_settlement_events(cur,ids)
        idlist=sorted(ids)
        for lo in range(0,len(idlist),600):
            batch=idlist[lo:lo+600]
            query="SELECT fixture_id,kickoff_utc,home_goals,away_goals,home_corners,away_corners,home_yellows,away_yellows,home_reds,away_reds FROM fixtures WHERE fixture_id IN ("+",".join("?"*len(batch))+")"
            for fixture,ko,hg,ag,hc,ac,hy,ay,hr,ar in cur.execute(query,batch):
                def pair(x,y): return None if x is None or y is None else x+y
                cards=None
                if None not in (hy,ay,hr,ar) and (hr+ar==0 or ev.get(fixture)):
                    cards=effective_cards(hy,hr,events=ev.get(fixture),team="home")+effective_cards(ay,ar,events=ev.get(fixture),team="away")
                scores[fixture]=(pd.to_datetime(ko,utc=True),{"goal":pair(hg,ag),"corner":pair(hc,ac),"card":cards})
    vals=[]
    for row in ss[["match_id","mcat","kickoff_utc"]].itertuples(index=False):
        v=scores.get(row.match_id); vals.append(v[1][row.mcat] if v is not None and v[0]==row.kickoff_utc else None)
    ss["result"]=vals
    out=[]
    for label,mask in (("与原合同同范围",np.ones(len(ss),bool)),("R5+另账",ss.team_played_min.ge(4))):
        for market in MARKETS:
            ids_m=ss.mcat.eq(market)&mask
            for period in ("Dev合计",*DEV,EXP):
                group=ss.loc[ids_m & (ss.season.isin(DEV) if period=="Dev合计" else ss.season.eq(period))]
                pair_rows=group.loc[group.result.notna()]
                out.append({"诊断":"每场真盘与实际结果（相同已知场）","范围":label,"赛季":period,"市场":market,
                    "可见报价场数":len(group),"盘口与赛果均可核对场数":len(pair_rows),
                    "平均盘口线":pair_rows.line.mean(),"实际场均":pair_rows.result.mean(),
                    "赛果未知场":len(group)-len(pair_rows),"备注":"原表报价截时；非54列特征验收。实际牌数按黄+2红−两黄变红，红牌缺事件不补。"})
    for name,data in annual.groupby("方案 / 版本",sort=False):
        for market,col in zip(MARKETS,("球单数","角单数","牌单数")):
            for period in ("Dev合计",*DEV,EXP):
                group=data.loc[data["赛季"].isin(DEV) if period=="Dev合计" else data["赛季"].eq(period)]
                denom=group["有效场次"].sum(min_count=len(group)); n=group[col].sum(min_count=len(group))
                out.append({"诊断":"自然出单","范围":name,"赛季":period,"市场":market,"有效场次":denom,"市场单数":n,
                    "占有效场次%":100*n/denom if pd.notna(denom) and denom>0 else None,"备注":"未获严格预测时留空，不能判掉单或连黑。"})
    res=pd.DataFrame(out)
    for c in ("平均盘口线","实际场均","占有效场次%"):
        base=res.loc[res["赛季"].eq("Dev合计")].set_index(["诊断","范围","市场"])[c]
        ref=base.reindex(pd.MultiIndex.from_frame(res[["诊断","范围","市场"]])).to_numpy()
        res[c+"较Dev变化"]=np.where(res["赛季"].eq(EXP),res[c]-ref,np.nan)
    return res


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--freeze-only",action="store_true",help="仅冻结牌头。绝不读取暴露季。")
    parser.add_argument("--no-replay",action="store_true",help="只复用汇总，若无逐单名单则均水未知。")
    parser.add_argument("--strict-evidence",type=Path,help="独立赛中可得证据 JSON 清单；绝不可从目标特征表反填")
    parser.add_argument("--strict-sha",help="AGY 独立验收的证据清单 SHA-256")
    parser.add_argument("--card-dir",type=Path,default=OUT/"frozen_card")
    cfg=parser.parse_args()
    if cfg.freeze_only:
        a.check(not cfg.strict_evidence and not cfg.strict_sha, "训练进程不可读取压力季")
        print("[0/1] 验证开发季再冻结一套牌头",flush=True)
        print(json.dumps(h.freeze_card(cfg.card_dir),ensure_ascii=False,default=str),flush=True);return
    a.check(bool(cfg.strict_evidence)==bool(cfg.strict_sha),"必须同时给独立证据与权威签名")
    cfg.out.mkdir(parents=True,exist_ok=True)
    # 允许冻结权重先落在子目录；已落盘报告不可覆写，更换 --out 重跑。
    a.check(not any((cfg.out/n).exists() for n in ("main_15col.csv","season_4yr.csv","drift_2627.csv","receipt.json")),"输出目录已有结果")
    now=time.perf_counter();tick=now
    def progress(i,n,msg):
        nonlocal tick
        t=time.perf_counter();print(f"[{i}/{n}] {msg} | 本步 {t-tick:.1f}s | 预计剩余 {(t-now)*(n-i)/max(i,1):.1f}s",flush=True);tick=t
    dev,flags=dev_inputs();src,obj=a.archived(); cells,_=a.matrix(obj)
    static=h.frozen_d();flags["verified_weight_count"]=len(static["verified_bytes"]["model_weights"])
    flags["verified_F14_sha256"]=__import__("hashlib").sha256(static["verified_bytes"]["feature_generators"]["F14"]).hexdigest()
    raw,quality=quote_frame()
    rosters={};z_new={};stress=None
    if cfg.strict_evidence:
        from scripts.v4_cards_strict_scores import strict_scores,maturity
        stress,mature=strict_scores(cfg.strict_evidence,cfg.strict_sha,raw,cfg.card_dir,static)
        idx=pd.Index(dev.match_id.unique()); mm=mature.set_index("match_id",verify_integrity=True)
        a.check(mm.index.dtype==np.int64 and idx.symmetric_difference(mm.index).empty,"需全量31窗Dev真实成熟来源")
        dm=dev.copy(); days=dev.groupby("match_id").kickoff_utc.first()
        mm["kickoff_utc"]=days.reindex(mm.index); dm["label_available_at"]=dm.match_id.map(maturity(mm))
        # 两套账分别建立：旧Dev指标核验原历史合同；本季按实际成熟状态承续，而不是重置分位数。
    tasks=[k for k in cells if k[3] in dev] if not cfg.no_replay or stress is not None else []
    progress(1,len(tasks)+3,"开发季回执与固定权重已验签")
    for i,k in enumerate(tasks,2):
        scope,gate,cap,arm=k
        rosters[k]=select_history(dev,scope,gate,cap,arm)
        if stress is not None and arm in stress:
            both=pd.concat([dm,stress],ignore_index=True,sort=False)
            z=select_history(both,scope,gate,cap,arm); z_new[k]=z.loc[z.season.eq(EXP)]
        verify_selected(rosters[k],cells[k])
        progress(i,len(tasks)+3,f"{scope}/{gate:.2f}/Cap{cap}/{arm}")
    main_df,years,extra=tables(dev,raw,cells,rosters,stress,z_new)
    drift=drift_table(raw,dev,years,R/"data/europe_football.sqlite3")
    progress(len(tasks)+2,len(tasks)+3,"完成同场盘口与赛果对账")
    for frame,name in ((main_df,"main_15col.csv"),(years,"season_4yr.csv"),(drift,"drift_2627.csv")):
        frame.to_csv(cfg.out/name,index=False,encoding="utf-8-sig",float_format="%.4f")
    missing=[]
    if not h.PACK.exists():missing.append("签名开发季训练包缺失（不以不同SHA的同名包代替）")
    if not flags["card_31w_complete"]:missing.append("31窗牌残差全机会OOF缺失：不能补其均水/滚动成熟底池")
    if stress is not None and len(z_new)!=len(cells):missing.append("本季部分模型组合未获得同模型成熟历史或冻结牌头")
    if stress is None:missing.append("缺独立逐行赛前54列及F14、报价与成熟时点证据；未做严格本季推理")
    receipt=dict(status="PARTIAL" if missing else "COMPLETE",read_only_stress=True,dev_summary_sha=a.sha(src),
        flags=flags,stress=quality,strict_2026_fixture_count=None if stress is None else stress.match_id.nunique(),
        stress_picks_evaluated=None if stress is None else {str(k):len(v) for k,v in z_new.items()},physical_fits_this_command=0,
        missing=missing,dev_ledger=extra,columns=NEW,rows=[len(main_df),len(years),len(drift)],wall_sec=round(time.perf_counter()-now,2),
        output_sha256={f:a.sha(cfg.out/f) for f in ["main_15col.csv","season_4yr.csv","drift_2627.csv"]})
    (cfg.out/"receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2,default=str),"utf-8")
    progress(len(tasks)+3,len(tasks)+3,"只读完成："+receipt["status"])


if __name__=="__main__":
    main()

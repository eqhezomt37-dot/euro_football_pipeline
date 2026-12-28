"""Phase 1A: 五臂同盘口、同场排序、等数量选择与连续日历比较。不拟合，不回写底表。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from infrastructure.eval_protocol import validate_canonical_pairs, window_calendar_block_bootstrap
from products.policy import Big5LivePolicy, run_big5_live_policy
from products.settlement import settlement_pnl

ARMS = ("L-JJ","L-JT","L-TT-H","L-TT-S","D-Live")
KEY = ["window_id","match_id","market_key","side_tag","price_origin"]
P = ["p_loss","p_half_loss","p_push","p_half_win","p_win"]


def orient(a):
    """在每个原钟下验双边；比较两钟只剥去 clock/decision，绝不抹去盘口/方向/来源。"""
    a = a.copy().reset_index(drop=True)
    if a.duplicated(KEY).any() or not a.season.isin(["2023-24","2024-25","2025-26"]).all():
        raise ValueError("重复机会/非 Dev 行")
    if (not np.isfinite(a[["score","score_raw","pure_unit","hk_odds"]]).all().all()
            or not a.pure_unit.isin([-1,-.5,0,.5,1]).all() or (a.hk_odds<=0).any()):
        raise ValueError("非法分数、结算或报价")
    v = a[["match_id","clock","decision_at","market_key","side_tag","line","price_origin"]].rename(
        columns={"match_id":"fixture_id","market_key":"market","side_tag":"side"}).assign(
        period=np.where(a.is_half.astype(bool),"half","full"))
    keys = validate_canonical_pairs(v)
    for k,(i,j) in keys.items():
        if abs(a.at[i,"pure_unit"] + a.at[j,"pure_unit"]) > 1e-9:
            raise ValueError("同盘双边结算不反对称")
    ticks = np.zeros(len(v), dtype=np.int64)
    for k, pair in keys.items():
        if k[5] is None: raise ValueError("ALL20 排除 BTTS")
        ticks[list(pair)] = k[5]
    a["home_ticks"] = ticks
    a["pnl_w"] = settlement_pnl(a.pure_unit.to_numpy(),a.hk_odds.to_numpy())
    a["hit"] = (a.pure_unit>0).astype("int64")
    a["unbeaten"] = (a.pure_unit>=0).astype("int64")
    a["sales_day"] = pd.to_datetime(a.sales_day).dt.strftime("%Y-%m-%d")
    return a


def metrics(a):
    vals = dict(rows=len(a), fixtures=int(a.match_id.nunique()), pure_unit=float(a.pure_unit.sum()),
        pnl_w=float(a.pnl_w.sum()), hit_n=int(a.hit.sum()), unbeaten_n=int(a.unbeaten.sum()),
        hit_rate=float(a.hit.mean()) if len(a) else None, unbeaten_rate=float(a.unbeaten.mean()) if len(a) else None)
    for c in ("pure_unit","pnl_w"):
        path = np.r_[0.,a.groupby("sales_day",sort=True)[c].sum().cumsum().to_numpy()]
        vals["max_daily_dd_"+c] = float(np.max(np.maximum.accumulate(path)-path))
    return vals


def sorted_best(a,score):
    return a.sort_values([score,"match_id","market_key","side_tag","line","price_origin"],
        ascending=[False,True,True,True,True,True],kind="stable").drop_duplicates("match_id")


def direction(a):
    # 分数只用于同盘口相对排序。平分计半；真实走水不作方向标签。
    pair = ["match_id","market_key","home_ticks","price_origin"]
    order=a.sort_values("side_tag",kind="stable").groupby(pair,sort=False)
    left,right=order.first(),order.last()
    valid=left.pure_unit.ne(0)
    gap=left.score_raw-right.score_raw
    pts=np.where(gap==0,0.5,(np.sign(gap)==np.sign(left.pure_unit)).astype(float))
    return dict(n_pairs=int(valid.sum()),tie_n=int((valid & gap.eq(0)).sum()),
                direction_hit=float(pts[valid].mean()) if valid.any() else None)


def rank_ic(a):
    vals=[]
    for _,g in a.groupby("match_id"):
        if g.pure_unit.nunique()>1 and g.score_raw.nunique()>1:
            vals.append(g.score_raw.rank().corr(g.pure_unit.rank()))
    return dict(n_ic_fixtures=len(vals), fixture_equal_spearman=float(np.mean(vals)) if vals else None)


def evaluate(paths,out,active, d_native=None, data_root=None, *, arm_names=ARMS):
    arms={}; pick_records=[]; rows=[]; missing=[]; intervals=[]; qc=[]; bridges=[]; aa=[]; waterfalls=[]
    for p in paths:
        f=p if isinstance(p,pd.DataFrame) else pd.read_parquet(p)
        if set(f.arm)!=set(arm_names) or f.window_id.nunique()!=1: raise ValueError("缺臂/混窗")
        win=f.window_id.iloc[0]
        if win in arms: raise ValueError("重复窗口")
        g={name:orient(x) for name,x in f.groupby("arm")}
        arms[win]=g
        for name,frame in g.items():
            for origin,x in [("all",frame),*list(frame.groupby("price_origin"))]:
                rows.append(dict(window_id=win,arm=name,comparison="within_clock",scope=origin,
                    **direction(x),**rank_ic(x),**metrics(x)))
        # 固定相邻对照。盘口变化时不声称为同一预测目标；分别统计覆盖、换线和换价。
        for old,new in zip(arm_names,arm_names[1:]):
            left,right=g[old],g[new]
            comp=old+":"+new
            m=left[KEY+["home_ticks","hk_odds","pure_unit"]].merge(right[KEY+["home_ticks","hk_odds","pure_unit"]],
                on=KEY,how="outer",indicator=True,suffixes=("_a","_b"),validate="one_to_one")
            common=m._merge.eq("both");same=common & m.home_ticks_a.eq(m.home_ticks_b)
            if (m.loc[same,"pure_unit_a"]!=m.loc[same,"pure_unit_b"]).any(): raise ValueError("同盘口标签不一致")
            m["line_state"]=np.select([same,common,m._merge.eq("left_only")],
                ["same","changed","left_only"],default="right_only")
            qc.append(dict(window_id=win,comparison=comp,
                rows_a=len(left),rows_b=len(right),fixtures_a=left.match_id.nunique(),fixtures_b=right.match_id.nunique(),
                fixtures_common=len(set(left.match_id)&set(right.match_id)),fixtures_only_a=len(set(left.match_id)-set(right.match_id)),
                fixtures_only_b=len(set(right.match_id)-set(left.match_id)),same_line=int(same.sum()),changed=int((common&~same).sum()),
                a_only=int(m._merge.eq("left_only").sum()),b_only=int(m._merge.eq("right_only").sum()),
                same_line_changed_price=int((same & ~np.isclose(m.hk_odds_a,m.hk_odds_b,atol=1e-7,rtol=0)).sum())))
            if old=="L-JJ" and new=="L-JT":
                # 精确的记账桥，不是因果: 先换标的结算，再换报价，最后在共同候选重排；新/失去的覆盖分开。
                for source in ("all","observed","model_derived"):
                    aa0,bb0=(sorted_best(f if source=="all" else f.loc[f.price_origin.eq(source)],"score_raw") for f in (left,right))
                    k=int(np.ceil(min(len(aa0),len(bb0))*.1))
                    pa,pb=(z.head(k)[KEY].merge(m,on=KEY,validate="one_to_one") for z in (aa0,bb0))
                    a=pa.loc[pa._merge.eq("both")];b=pb.loc[pb._merge.eq("both")]
                    for unit in ("pure_unit","pnl_w"):
                        value=lambda u,h: np.asarray(u,dtype=float) if unit=="pure_unit" else settlement_pnl(np.asarray(u),np.asarray(h))
                        sumat=lambda f,t,h: float(value(f["pure_unit_"+t],f["hk_odds_"+h]).sum())
                        start=sumat(pa,"a","a");end=sumat(pb,"b","b")
                        dropped=-sumat(pa.loc[pa._merge.eq("left_only")],"a","a")
                        admitted=sumat(pb.loc[pb._merge.eq("right_only")],"b","b")
                        line=sumat(a,"b","a")-sumat(a,"a","a")
                        price=sumat(a,"b","b")-sumat(a,"b","a")
                        rerank=sumat(b,"b","b")-sumat(a,"b","b")
                        residual=end-start-(dropped+line+price+rerank+admitted)
                        if abs(residual)>1e-9: raise ValueError("cross-clock accounting bridge does not close")
                        waterfalls.append(dict(window_id=win,scope=source,metric=unit,top_k=k,from_j1=start,
                            lost_coverage=dropped,line_settlement=line,price=price,rerank_on_common=rerank,
                            gained_coverage=admitted,to_t20=end,residual=residual,
                            n_lost_keys=len(pa)-len(a),n_gained_keys=len(pb)-len(b)))
            for origin in ("all","observed","model_derived"):
                for state in ("common","same","changed"):
                    scope=origin+"_"+state
                    sub=m.loc[(common if state=="common" else m.line_state.eq(state)) & (True if origin=="all" else m.price_origin.eq(origin)),KEY]
                    sides=[x.merge(sub,on=KEY,validate="one_to_one") for x in (left,right)]
                    for name,x in zip((old,new),sides):
                        rows.append(dict(window_id=win,arm=name,comparison=comp,scope=scope,
                            **direction(x),**rank_ic(x),**metrics(x)))
                    # 同共同场次，无水门、无 Cap、每场一次；每窗共同场次前 10%，向上取整。
                    best=[sorted_best(x,"score_raw") for x in sides]
                    k=int(np.ceil(min(map(len,best))*.1))
                    for name,x in zip((old,new),best):
                        data=x.head(k)
                        if state=="same" and len(data):
                            paired=data[KEY].merge(m.loc[same],on=KEY,validate="one_to_one")
                            u=paired.pure_unit_a.to_numpy()
                            wa=settlement_pnl(u,paired.hk_odds_a.to_numpy())
                            wb=settlement_pnl(u,paired.hk_odds_b.to_numpy())
                            bridges.append(dict(window_id=win,comparison=comp,fixed_selection=name,scope=scope,
                                n=len(u),pure_unit=float(u.sum()),at_a_pnl_w=float(wa.sum()),at_b_pnl_w=float(wb.sum()),
                                price_only_delta_pnl_w=float((wb-wa).sum())))
                        pick_records.append(data.assign(comparison=comp,scope=scope,policy="neutral_top10"))
                        rows.append(dict(window_id=win,arm=name,comparison=comp,scope=scope+":neutral_top10",**metrics(data)))
        # 仅 V3.4 臂有冻结的原生生产策略，不能把原生门槛套给 V4 的 EV。
        for name in arm_names[:-1]:
            frame=g[name].copy()
            frame["score_policy"]=frame.score
            frame["round_no"]=frame.team_played_min+1
            cfg=Big5LivePolicy(threshold=active["track_thresholds"]["live"]["regular"],min_hk=active["min_hk"],
                zpen_gamma=.15,away_corner_floor=min(active["live_market_regular_thresholds"].values()),
                watchlist_markets=frozenset(active["watchlist_only_markets"]))
            official=run_big5_live_policy(frame,score_col="score_policy",config=cfg)["official"]
            if name=="L-JJ" and data_root is not None:
                from model.core.raw_oof_store import RawOOFStore
                from model.configs import V34_LIVE_CLEAN as spec
                s=RawOOFStore(Path(data_root)/"research/experiments/EXP-V33-ODDS-SHIFT/raw_oof_j1")
                fr=s.load_window_raw("J1_CLOSING_on_CLOSING",win)
                scoring={"components":[dict(name=spec.name,weight=1.,views=list(spec.views),family_weights=dict(spec.family_weights),
                    zpen_gamma=spec.zpen_gamma,mkt_zcal=False)]}
                refscore=s._replay_frame(fr["valid_raw"],fr["cal_tail_raw"],scoring,family_weights=None,views=None,families=None,
                    zpen_gamma=None,mkt_zcal=None,component_weights=None)
                # 以不可变 RawOOF 唯一身份连接独立策略分；从不按顺序猜键。
                kid=["match_id","pair_id","side_tag"]
                anchor=frame.drop(columns="score_policy").merge(fr["valid_raw"][kid].assign(score_policy=refscore),
                    on=kid,how="outer",validate="one_to_one",indicator=True)
                if not anchor._merge.eq("both").all(): raise ValueError("incomplete J1 parity cohort")
                refpick=run_big5_live_policy(anchor,score_col="score_policy",config=cfg)["official"]
                one,two=(df.set_index(KEY).sort_index() for df in (official,refpick))
                if len(one.index.symmetric_difference(two.index)) or not np.array_equal(one[["pure_unit","pnl_w"]],two[["pure_unit","pnl_w"]]):
                    raise ValueError("J1 official keys/settlements diverge from frozen RawOOF")
                aa.append(dict(window_id=win,n_ref=len(two),n_new=len(one),unmatched_keys=0,
                    pure_unit=float(one.pure_unit.sum()),pnl_w=float(one.pnl_w.sum()),
                    max_score_gap=float(np.max(abs(frame.set_index(kid).score_policy.sort_index()-anchor.set_index(kid).score_policy.sort_index())))))
            pick_records.append(official.assign(comparison="native_v34",scope="all",policy="native"))
            rows.append(dict(window_id=win,arm=name,comparison="native_v34",scope="all",**metrics(official)))
        missing.append(dict(window_id=win,arm="D-Live",scope="production_native",status="NOT_APPLICABLE",
            reason="D-Live 不是部署模型；冻结P19仅作独立研究策略账，不套V3.4门槛。"))
        if d_native is not None:
            frozen=d_native.loc[d_native.window_id.eq(win)]
            join=KEY+["line","is_half","is_star"]
            if frozen.duplicated(join).any(): raise ValueError("duplicate P19 native key")
            native=frozen[join+["policy_sales_day"]].merge(g["D-Live"],on=join,how="left",validate="one_to_one",indicator=True)
            if not native._merge.eq("both").all(): raise ValueError("P19 pick absent from frozen Dual OOF")
            # 选单用全31窗真实历史决定；与其余臂的计分按统一销售日，不移用P19预算日。
            native=native.drop(columns="_merge")
            pick_records.append(native.assign(comparison="native_d_p19_research",scope="all",policy="research_native"))
            rows.append(dict(window_id=win,arm="D-Live",comparison="native_d_p19_research",scope="all",**metrics(native)))
        else:
            missing.append(dict(window_id=win,arm="D-Live",scope="research_native",status="NOT_SUPPLIED",
                reason="无已验签全31窗P19选单；六个稀疏窗禁止重建历史。"))
    picks=pd.concat(pick_records,ignore_index=True)
    bounds={}
    for win,book in arms.items():
        y,m=map(int,win.rsplit("_",1)[1].split("-"))
        # 冻结月窗；首末日以实际 BJT 销售日拓展，不能漏掉 UTC 月边界附近的销售日。
        month_start=pd.Timestamp(year=y,month=m,day=1,tz="UTC")
        month_end=month_start+pd.offsets.MonthBegin(1)-pd.Timedelta(microseconds=1)
        as_sales=lambda t: (t.tz_convert("Asia/Shanghai")-pd.Timedelta(hours=12)).strftime("%Y-%m-%d")
        bounds[win]=(as_sales(month_start),as_sales(month_end))
    for comp,b in picks[picks.policy.eq("neutral_top10")].groupby("comparison"):
        base,cand=comp.split(":")
        for scope,s in b.groupby("scope"):
            for metric in ("pure_unit","pnl_w","hit","unbeaten"):
                daily=s.groupby(["window_id","sales_day","arm"])[metric].agg(["sum","size"]).unstack(fill_value=0)
                daily=daily.reindex(columns=pd.MultiIndex.from_product([["sum","size"],[base,cand]]),fill_value=0)
                # 没有选中的窗口保留原月界（不是缺数）；样本窗口不连续，不跨窗拼块。
                result=window_calendar_block_bootstrap(daily.index.get_level_values(0),daily.index.get_level_values(1),
                    daily["sum"].to_numpy(),daily["size"].to_numpy() if metric in ("hit","unbeaten") else None,
                    window_bounds=bounds,block_days=7,n_boot=2000,seed=42)
                intervals.append(dict(comparison=comp,scope=scope,metric=metric,**result))
    out.mkdir(parents=True,exist_ok=True)
    picks.to_parquet(out/"picks.parquet",index=False)
    for filename,records in [("metrics",rows),("coverage",qc),("price_bridge",bridges),("clock_waterfall",waterfalls),("native_j1_parity",aa),("policy_scope",missing)]:
        pd.DataFrame(records).to_csv(out/(filename+".csv"),encoding="utf-8-sig",index=False)
    pooled=[]
    for (arm,comp,scope),book in pd.DataFrame(rows).groupby(["arm","comparison","scope"]):
        count=int(book.rows.sum())
        agg=dict(arm=arm,comparison=comp,scope=scope,windows=book.window_id.nunique(),rows=count,
            fixtures=int(book.fixtures.sum()),pure_unit=float(book.pure_unit.sum()),pnl_w=float(book.pnl_w.sum()),
            hit_n=int(book.hit_n.sum()),unbeaten_n=int(book.unbeaten_n.sum()),
            hit_rate=float(book.hit_n.sum()/count) if count else None,
            unbeaten_rate=float(book.unbeaten_n.sum()/count) if count else None,
            worst_observed_window_daily_dd_pure_unit=float(book.max_daily_dd_pure_unit.max()),
            worst_observed_window_daily_dd_pnl_w=float(book.max_daily_dd_pnl_w.max()))
        for col,weight in [("direction_hit","n_pairs"),("fixture_equal_spearman","n_ic_fixtures")]:
            n=int(book[weight].sum())
            agg[weight]=n
            agg[col]=float((book[weight]*book[col]).sum()/n) if n else None
        pooled.append(agg)
    pd.DataFrame(pooled).to_csv(out/"pooled_metrics.csv",encoding="utf-8-sig",index=False)
    (out/"calendar_intervals.json").write_text(json.dumps(intervals,ensure_ascii=False,indent=2),encoding="utf-8-sig")


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("predictions",nargs="+",type=Path)
    parser.add_argument("--data-root",type=Path); parser.add_argument("--d-native",type=Path); parser.add_argument("--out",type=Path,required=True); args=parser.parse_args()
    cfg=json.loads((Path(__file__).resolve().parents[1]/"model/registry/deployments/active.json").read_text(encoding="utf-8-sig"))
    evaluate(args.predictions,args.out,cfg, None if args.d_native is None else pd.read_parquet(args.d_native),args.data_root)

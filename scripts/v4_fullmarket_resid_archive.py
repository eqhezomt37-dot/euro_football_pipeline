"""只复核冻结历史：同一机会池的预测、固定名单及原有等量诊断；不输出名单、不运行策略。"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from scripts import v4_cards_arch_ablation as aa

cd, check, KEY = aa.cd, aa.check, aa.KEY
L, D = cd.L, cd.D
X, MIX = "C_resid_reg_xgb", "C_resid_dual"
ARM = (L, D, X, MIX)
MARKETS = ("goal", "corner", "card")
CARD_SHA = "51642950153f0744a515822f39249f6e83269966a15f7af476e016a006bc6851"
CARD = cd.OUT / "resid_dual_31w_v1"


def frozen_window(w, record):
    """旧六窗与新增25窗仍走各自签名入口；新旧两侧逐强键确认时钟、价格与结算。"""
    if w in cd.t.WINDOWS:
        wd = cd.t.OUT/w
        check(cd.c.verify_window(wd,w) == record["reused"][w], "unsigned old anchor")
        src = wd/"predictions.parquet"
        saved = pd.read_parquet(src, filters=[("arm","in",[L,D]),("season","==",w.split("_")[0])])
        left, right = saved[saved.arm.eq(L)], saved[saved.arm.eq(D)]
    else:
        wd = cd.c.OUT/"tt_s_only"/w
        check(cd.b.strict_verified(w,wd.parent,record), "unsigned strict window")
        src = wd/"TT-S.parquet"
        left = pd.read_parquet(src, filters=[("season","==",w.split("_")[0])])
        right = cd.t.d_pred(left.assign(unit=left.pure_unit,_when=left.decision_at),w,cd.t.ROOT)
    x = cd.fusion.align(left,right)
    check(x.window_id.eq(w).all() and len(x)==record["records"][w]["t20_rows"]
          and x.price_origin.value_counts().to_dict()==record["records"][w]["t20_price_origin"],
          "strict window universe drift")
    right = aa.align_keys(right,x)
    x[aa.PROB] = right[aa.PROB].to_numpy()
    check(np.allclose(x[aa.PROB].to_numpy()@cd.t.UNIT,x[D],rtol=0,atol=2e-15),"base projection")
    return x, cd.t.sha_file(src)


def replace_card(base, card):
    check(base.mcat.isin(MARKETS).all() and card.mcat.eq("card").all(), "market universe")
    mask = base.mcat.eq("card")
    old = base.loc[mask]
    new = aa.align_keys(card,old)
    for col in ("line","hk_odds","pure_unit","pnl_w","season","kickoff_utc","decision_at","sales_day",L):
        check(np.array_equal(old[col].to_numpy(),new[col].to_numpy()),"card anchor conflict: "+col)
    check(np.allclose(old[D],new[D],rtol=0,atol=2e-15),"D anchor conflict")
    out = base.copy()
    for arm in (X,MIX):
        probs = new[[arm+"_"+k for k in aa.PROB]].to_numpy()
        score = new[arm].to_numpy()
        check(np.isfinite(probs).all() and (probs>=0).all()
              and np.allclose(probs.sum(1),1,rtol=0,atol=1e-12)
              and np.allclose(probs@cd.t.UNIT,score,rtol=0,atol=2e-15),"bad signed projection")
        out[arm] = out[D].copy()
        out.loc[mask,arm] = score
        check(np.array_equal(out.loc[~mask,arm],out.loc[~mask,D]),"non-card prediction changed")
    return out


def streak(loss):
    return int(loss.groupby((~loss).cumsum()).sum().max()) if len(loss) else 0


def stats(z, weeks):
    z = z.sort_values(["kickoff_utc","match_id"],kind="stable")
    n = len(z)
    q = cd.ev.metrics(z)
    win,loss = z.pure_unit.gt(0),z.pure_unit.lt(0)
    return dict(**q, wins=int(win.sum()),losses=int(loss.sum()), pushes=int(n-win.sum()-loss.sum()),
                per_week=n/weeks,nonpush_hit=float(win.sum()/(win|loss).sum()) if (win|loss).any() else None,
                seasons=[int(z.season.eq(s).sum()) for s in cd.fusion.SEASONS],
                markets=[int(z.mcat.eq(m).sum()) for m in MARKETS],
                roi=q["pnl_w"]/n if n else None,longest_black=streak(loss),
                longest_losing_days=streak(z.groupby("sales_day",sort=True).pure_unit.sum().lt(0)))


def run(out):
    start = time.perf_counter()
    out = Path(out)
    out.mkdir(exist_ok=False,parents=True)
    check(cd.t.sha_file(CARD/"summary.json")==CARD_SHA,"changed archived replacement identity")
    doc = cd.c.read(CARD/"summary.json")
    r,_,_ = cd.checked_inputs()
    check(doc["windows"]==list(cd.c.WINDOWS) and doc["pack_sha256"]==cd.PACK_SHA
          and all(doc["arms"][a]["illegal_mass"]==0 for a in (X,MIX)),"different dev pack/illegal mass")
    portal = cd.c.OUT/"tt_s_only/full_31w_evaluation"
    cert = cd.c.read(portal/"complete.json")
    sig = cert["outputs"]["picks.parquet"]
    check(cd.t.sha_file(portal/"picks.parquet")==sig, "frozen lists changed")
    archives, frames = {}, []
    for i,w in enumerate(cd.c.WINDOWS,1):
        f, base_sha = frozen_window(w,r)
        p = CARD/(w+".parquet")
        digest = cd.t.sha_file(p)
        check(digest==doc["evidence"][w]["prediction_sha256"],"card SHA "+w)
        a = pd.read_parquet(p,filters=[("season","==",w.split("_")[0])])
        check(aa.key_digest(a)==doc["evidence"][w]["key_sha256"],"strong key hash")
        joined = replace_card(f,a)
        frames.append(joined[joined.price_origin.eq("observed")])
        archives[w] = dict(base=base_sha,card=digest)
        if i in (1,10,20,31):
            dt=time.perf_counter()-start
            print(f"[{i}/31] 已核对预测与逐行盘源 | 已用 {dt:.1f}s | 预计剩余 {dt*(31-i)/i:.1f}s",flush=True)
    g = pd.concat(frames,ignore_index=True)
    check(len(g)==89590 and not g.duplicated(KEY).any() and g.groupby("match_id").window_id.nunique().eq(1).all(),
          "fixed observed universe changed")
    dates=pd.to_datetime(g.sales_day)
    wd=dates.dt.isocalendar()[["year","week"]].drop_duplicates()
    check((cd.t.utc(g.kickoff_utc).dt.tz_convert("Asia/Shanghai")-pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d").eq(g.sales_day).all(),"sales day mismatch")
    weeks=len(wd)
    fixed=pd.read_parquet(portal/"picks.parquet", filters=[("comparison","==",L+":"+D),
             ("policy","==","neutral_top10"),("scope","==","observed_common")])
    masks={a:aa.cohort(g,a) for a in ARM}
    for a in (L,D):
        listed=fixed.loc[fixed.arm.eq(a)]
        active=g.loc[masks[a]]
        check(len(active)==538,"old count")
        ordered=aa.align_keys(listed,active)
        for col in ("line","hk_odds","pure_unit","pnl_w"):
            check(np.array_equal(ordered[col].to_numpy(),active[col].to_numpy()),"old roster drift: "+col)
        check(np.array_equal(ordered.score_raw.to_numpy(),active[a].to_numpy()),"old roster score")
    base=g.loc[masks[D]]
    fx=g.loc[g.match_id.isin(base.match_id)]
    rows, frozen_cases, fixed_opportunities, market_contrib, market_standalone = {},{},{},{},{}
    for a in ARM:
        z=g.loc[masks[a]]
        check(len(z)==538 and z.match_id.nunique()==538,"unequal coverage")
        rows[a]=stats(z,weeks)
        # 同 538 个旧模型比赛，只比较每场原评估器首选；不是各模型自行选择的538场。
        pick=cd.ev.sorted_best(fx,a)
        frozen_cases[a]=stats(pick,weeks)
        check(set(pick.match_id)==set(base.match_id),"fixed fixtures changed")
        fixed_opportunities[a]=dict(rows=len(base),same_fixture_overlap=int(z.match_id.isin(base.match_id).sum()),
            same_contract_overlap=int(len(pd.MultiIndex.from_frame(z[KEY]).intersection(pd.MultiIndex.from_frame(base[KEY])))),
            baseline_keys_sha256=aa.key_digest(base),per_arm_keys_sha256=aa.key_digest(z),
            mean_pred_unit=float(base[a].mean()) if a!=L else None,
            mse_expected_unit=float(((base[a]-base.pure_unit)**2).mean()) if a!=L else None)
        market_contrib[a]={m:stats(z[z.mcat.eq(m)],weeks) for m in MARKETS}
        market_standalone[a]={}
        for m in MARKETS:
            gm=g[g.mcat.eq(m)]
            market_standalone[a][m]=stats(gm[aa.cohort(gm,a)],weeks)
    # 区间只量化固定回顾协议，不据此增设筛选器；使用完整连续日历，而不是出单日。
    bounds={}
    for w in cd.c.WINDOWS:
        first=pd.Timestamp(w[-7:]+"-01",tz="UTC")
        bounds[w]=tuple((d.tz_convert("Asia/Shanghai")-pd.Timedelta(hours=12)).date().isoformat()
                        for d in (first, first+pd.offsets.MonthBegin(1)-pd.Timedelta(microseconds=1)))
    intervals={}
    for ref in (D,L):
        for a in (X,MIX):
            m=np.column_stack([masks[ref],masks[a]]); active=m.any(axis=1)
            k=g.loc[active]; m=m[active].astype(float)
            comp={}
            for label,values,den in (("unbeaten",k.unbeaten,m),("U",k.pure_unit,None),("W",k.pnl_w,None)):
                ci=aa.bootstrap(k.window_id,k.sales_day,m*values.to_numpy()[:,None],den,window_bounds=bounds)
                comp[label]={key:ci[key] for key in ("point_estimate","ci_low","ci_high","status")}
            intervals[a+" minus "+ref]=comp
    result=dict(main=rows,weekly_denominator=weeks,source_rows=len(g),source_fixtures=int(g.match_id.nunique()),
          paired_7day_95=intervals, evaluator_sha256=cd.t.sha_file(Path(__file__)),
          frozen_D_fixtures=frozen_cases,frozen_D_opportunities=fixed_opportunities,
          main_composition=market_contrib, market_standalone=market_standalone,window_hashes=archives,
          frozen_contract=cd.CERT,frozen_eval_sha256=cd.fusion.SIGNED_EVALUATION,frozen_picks_sha256=sig,
          signed_card_summary_sha256=CARD_SHA, frozen_D_sources=r["d_sources"],physical_fits=0,exposure_rows=0,
          seconds=time.perf_counter()-start,peak_mib=cd.t.strict_peak_mib(psutil.Process()))
    cd.t.json_write(out/"summary.json",result)
    print("31窗固定来源、固定键核对完成",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    run(p.parse_args().out)

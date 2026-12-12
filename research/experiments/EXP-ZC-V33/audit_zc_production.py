"""按截售前 185 分钟回放传足轮空期。仅使用可追溯外盘，不把资料缺失期伪造为实盘。"""
from pathlib import Path
import sys
from time import monotonic
from itertools import groupby

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from model.pipelines import predict_addons as z

SOURCE = ROOT / "research/experiments/EXP-JC-v32-FULL-ECO/input/zc.parquet"


def data(last_year):
    df = pd.read_parquet(SOURCE, columns=["draw_num", "match_num", "main_fixture_id", "sale_end_time",
        "kickoff_utc", "main_home", "main_away", "domain"])
    df["sale"] = pd.to_datetime(df.sale_end_time).dt.tz_localize("Asia/Shanghai")
    df["year"] = df.sale.dt.year - (df.sale.dt.month < 7).astype(int)
    df = df.loc[df.year <= last_year].sort_values(["sale", "draw_num", "match_num"]).reset_index(drop=True)
    with z.open_readonly_db(z.DEFAULT_LOTTERY_DB) as conn:
        truth = pd.read_sql_query("SELECT m.draw_num,m.match_num,m.result,i.draw_time FROM zc_issue_matches m "
                                  "JOIN zc_issues i ON m.draw_num=i.draw_num", conn)
    df = df.merge(truth, on=["draw_num", "match_num"], how="left", validate="one_to_one")
    df["known"] = pd.to_datetime(df.draw_time, errors="coerce").dt.tz_localize("Asia/Shanghai") + pd.Timedelta(days=1)
    with z.open_readonly_db(z.DEFAULT_MAIN_DB) as conn:
        return z.zc_history(conn, df)


def summarize(rows):
    seen = [r for r in rows if r]
    hits = [h for r in seen for h in r]
    streak = max((len(list(g)) for h, g in groupby(hits) if not h), default=0)
    fail = [not any(r) for r in seen]
    issues = max((len(list(g)) for h, g in groupby(fail) if h), default=0)
    return (len(rows), len(seen), len(hits), sum(hits), round(np.mean(hits)*100, 2) if hits else None,
            round(len(hits)/max(len(rows),1), 2), sum(fail), round(np.mean(fail)*100, 2) if seen else None, streak, issues)


def main(last_year=2026, review=None, first_year=2023):
    start = monotonic()
    def progress(i, label):
        elapsed = monotonic()-start
        total = last_year-2022+2
        print(f"[{i}/{total}] {label} 耗时 {elapsed:.1f}s 预计剩余 {elapsed*(total-i)/i if i else 90:.0f}s", flush=True)
    progress(0, "启动只读回放")
    df = data(last_year)
    progress(1, f"真盘 {len(df)} 场")
    base, features, valid, ww, op, ah, elo = z.zc_features(df)
    y = df.result.map({"3":0,"1":1,"0":2}).fillna(-1).to_numpy(int)
    groups = [ix for ix in df.groupby("draw_num", sort=False).indices.values()
              if len(ix)==14 and z.in_zc_golden_window(df.sale.iloc[ix[0]]) and valid[ix].sum()>=9]
    progress(2, f"可计算 {len(groups)} 期")
    print("赛季 方案 轮空期 展示期 场 命中 准确率 场/期 全错期 全错率 最长逐场错 最长连续全错期")
    total = {k:[] for k in "ABCDEF"}
    for year in range(first_year,last_year+1):
        split = pd.Timestamp(year=year, month=7, day=1, tz="Asia/Shanghai")
        training = (df.year.lt(year) & df.known.lt(split)).to_numpy() & valid & (y>=0)
        med, mu, sd = z.fit_standardizer(features[training])
        theta = z.fit_temp_cal_1x2_theta(np.log(np.clip(base[training],1e-6,1)), y[training],
                    np.clip((features[training]-mu)/sd,-3.5,3.5), l2=400.)
        probs = z.zc_calibrate(base,features,dict(med=med,mu=mu,sd=sd,theta=theta))
        # 仅用较早且已开奖的期次冻结两种玩法的中位门槛。
        plans = []
        gates = [[],[],[]]
        for n, ix in enumerate(groups):
            if n and n % 100 == 0:
                print(f"[{year-2021}/{last_year-2020}] {year} 逐期组票 {n}/{len(groups)}，累计 {monotonic()-start:.1f}s，预计本步剩余 {(len(groups)-n)*.08:.0f}s", flush=True)
            if df.year.iloc[ix[0]] > year:
                continue
            ps = [tuple(probs[i]) if valid[i] else None for i in ix]
            r = z.solve_rj9_multi_rects(ps)
            f = z.solve_sfc14_rect1(ps)
            if df.year.iloc[ix[0]] == year:
                plans.append((ix, ps, r, f))
            elif df.known.iloc[ix[0]] < split:
                gates[0].append(r["p_pred"])
                gates[1].append(z.solve_rj9_rect1(ps)["h0"])
                if f:
                    gates[2].append(f["p_pred"])
        if not all(gates):
            raise ValueError("历史期次不足，不能估计门槛")
        g9, single, g14 = map(np.median,gates)
        stats = {k:[] for k in total}
        eligible = valid & (y>=0) & df.year.eq(year).to_numpy() & np.isfinite(ww).all(axis=1)
        def loss(p):
            return round(-np.log(p[eligible, y[eligible]]).mean(),5)
        old = z.predict_temp_cal_1x2(np.log(np.clip(ww,1e-6,1)), np.zeros_like(features),theta)
        print(year,"共同样本",sum(eligible),"旧单源代理/新融合LL",loss(old),loss(probs),"单票/多票/14门槛",single,g9,g14,
              "放行差异",sum(single<=r["p_pred"]<g9 for _,_,r,_ in plans))
        # 预警专项复用同一批季前冻结的概率、票面和门槛，避免出现两套回放口径。
        if review is not None:
            review(year, df, training, probs, ww, op, ah, elo, plans, g9, g14)
        for ix, ps, r, f in plans:
            if r["p_pred"]>=g9 or (f and f["p_pred"]>=g14):
                continue
            flags = [z.compute_zc_red_flags(ps[j],tot_line=df.ww_total_line.iloc[i],elo_diff=elo[i],
                     p_ww=ww[i],p_ww_open=op[i],p_ahgl=ah[i]) if ps[j] else [] for j,i in enumerate(ix)]
            for k in stats:
                refs = z.zc_references(ps,r,flags,k)
                stats[k].append([z.ZC_OPTS[y[i]] in opts for i,opts in zip(ix,refs) if opts and y[i]>=0])
        for k, rows in stats.items():
            print(year,k,*summarize(rows))
            total[k].extend(rows)
        progress(year-2020, str(year))
    for k,rows in total.items():
        print("合计",k,*summarize(rows))


if __name__=="__main__":
    main()

"""预警专项。固定基准放行集合，只在季前已知样本估计校正量。"""
from math import prod
from time import monotonic
import numpy as np
import pandas as pd
from audit_zc_production import main, z
from zc_engine import settle_dual_ledger_issue

DRAW_FLAGS = {"低大小球闷战(<=2.25)", "平赔悄然压低"}


def defend(rows, ps, flags, rule):
    """固定选场。加平超预算时，逐步删去其他位置相对损失最小的选项。"""
    rows = [[list(cell) for cell in row] for row in rows]
    cap = 512 if len(ps) == 9 else 2048
    protected = set()
    for i, fs in enumerate(flags):
        if len(fs) < (3 if rule == "C" else 2) or (rule == "B" and not DRAW_FLAGS.intersection(fs)):
            continue
        fav = z.ZC_OPTS[int(np.argmax(ps[i]))]
        targets = [j for j, row in enumerate(rows) if row[i] == [fav]]
        if rule == "D":
            # 多票只补一次；已有任一票覆盖平局则不变。
            if len(rows) == 1 or any("1" in row[i] for row in rows):
                continue
            targets = sorted(targets, key=lambda j: prod(map(len, rows[j])))[:1]
        for j in targets:
            rows[j][i].append("1")
            protected.add((j, i))
    while sum(prod(map(len, row)) for row in rows) > cap:
        choices = []
        for j, row in enumerate(rows):
            for i, cell in enumerate(row):
                if len(cell) <= 1 or (j, i) in protected:
                    continue
                weights = [ps[i][z.ZC_OPTS.index(v)] for v in cell]
                choices.append((min(weights)/sum(weights), j, i, int(np.argmin(weights))))
        if not choices:
            return None
        _, j, i, k = min(choices)
        rows[j][i].pop(k)
    return rows


def references(ps, plan, flags):
    """将选择场数、选项数分开比较；平局补选只用于轮空，不计正式票。"""
    current = z.zc_references(ps, plan, flags, "A")
    yield "A", current
    for k in (2, 3):
        yield f"warn{k}", [v+["1"] if len(v)==1 and "1" not in v and len(fs)>=k else v
                           for v, fs in zip(current, flags)]
    for n in (1, 2):
        ranked = [(sum(sorted(p, reverse=True)[:n]), i, [z.ZC_OPTS[j] for j in np.argsort(-np.array(p))[:n]])
                  for i, p in enumerate(ps) if p is not None]
        ranked.sort(reverse=True)
        for size in (3, 5):
            out = [[] for _ in ps]
            for _, i, opts in ranked[:size]:
                out[i] = opts
            yield f"{n}x{size}", out
        if n == 2:
            for limit in (.85, .90):
                out = [[] for _ in ps]
                for prob, i, opts in ranked[:5]:
                    if prob >= limit:
                        out[i] = opts
                yield f"pair{limit}", out


def adjust(p, fs, delta):
    """相同预警数的历史热门/平/冷偏差，加 100 场零偏差先验收缩。"""
    if not fs:
        return p
    order = [0,1,2] if p[0] >= p[2] else [2,1,0]
    q = np.maximum(np.array(p)[order] + delta[min(3,len(fs))], 1e-6)
    return tuple((q/q.sum())[order])


def review(year, df, training, probs, ww, op, ah, elo, plans, g9, g14):
    start = monotonic()
    line = df.ww_total_line.to_numpy()
    def signals(i):
        return z.compute_zc_red_flags(probs[i],tot_line=line[i],elo_diff=elo[i],
                                      p_ww=ww[i],p_ww_open=op[i],p_ahgl=ah[i])
    truth = df.result.to_numpy()
    sums = np.zeros((4,3))
    counts = np.zeros(4)
    for i in np.flatnonzero(training):
        k = min(3,len(signals(i)))
        if k:
            order = [0,1,2] if probs[i,0]>=probs[i,2] else [2,1,0]
            sums[k] += (np.eye(3)[z.ZC_OPTS.index(truth[i])]-probs[i])[order]
            counts[k] += 1
    delta = sums/(counts[:,None]+100)
    with z.open_readonly_db(z.DEFAULT_LOTTERY_DB) as conn:
        # 老库部分派奖期的汇总金额被加奖覆盖，必须优先从官方奖级明细分离基础奖。
        issues = pd.read_sql_query("SELECT draw_num,prize_list_json,rj9_amount,rj9_count,rj9_sale_amount FROM zc_issues",conn)
        prizes = {str(d["draw_num"]):d for d in issues.to_dict("records")}
    refs, games, tickets = [], [], []
    for num,(ix,ps,r,f) in enumerate(plans,1):
        draw = str(df.draw_num.iloc[ix[0]])
        res = truth[ix].tolist()
        flags = [signals(i) if p else [] for i,p in zip(ix,ps)]
        corrected = [adjust(p,fs,delta) if p else None for p,fs in zip(ps,flags)]
        for p,fs,y in zip(ps,flags,res):
            if not p or y not in z.ZC_OPTS or max(p[0],p[2])<.55:
                continue
            fav = int(np.argmax(p))
            games.append((year,draw,len(fs),p[fav],p[1],int(y==z.ZC_OPTS[fav]),int(y=="1"),
                          int(DRAW_FLAGS.union({"Elo实力偏虚"}).issubset(fs)),fav))
        nine = r["p_pred"] >= g9
        full = bool(f and f["p_pred"] >= g14)
        if not nine and not full:
            for rule,opts in references(ps,r,flags):
                scored = [(int(y in v),len(v)) for v,y in zip(opts,res) if v and y in z.ZC_OPTS]
                refs.append((year,draw,rule,len(scored),sum(h for h,n in scored),sum(n==2 for h,n in scored),
                             sum(h for h,n in scored if n==2)))
        for mode,on in [(9,nine),(14,full)]:
            if not on:
                continue
            indices = r["selected_indices"] if mode==9 else list(range(14))
            original = [s["selections"] for s in r["slips"]] if mode==9 else [f["selections"]]
            for rule in ("ABCDEF" if mode==9 else "ABCF"):
                rows, idx = original, indices
                if rule in "BCD":
                    rows = defend(original,[ps[i] for i in idx],[flags[i] for i in idx],rule) or original
                if rule in "EF":
                    alt = corrected if rule=="F" else [p if len(fs)<2 else None for p,fs in zip(ps,flags)]
                    if mode==9 and alt!=ps and sum(p is not None for p in alt)>=9:
                        plan = z.solve_rj9_multi_rects(alt)
                        rows,idx = [s["selections"] for s in plan["slips"]],plan["selected_indices"]
                    elif mode==14:
                        rows = [z.solve_sfc14_rect1(alt)["selections"]]
                cost = 2*sum(prod(map(len,row)) for row in rows)
                assert len(rows)<=4 and cost <= (1024 if mode==9 else 4096)
                ticket = dict(selected_indices=idx,slips=[dict(selections=row) for row in rows])
                ev = z.evaluate_zc_hits(res,ticket if mode==9 else None,dict(selections=rows[0]) if mode==14 else None)
                assert ev["all_finished"], draw
                h = ev["rj9_hits"] if mode==9 else ev["sfc_first_hits"]
                ledger = settle_dual_ledger_issue(prizes[draw],cost,rj9_hits=h) if mode==9 else {}
                pay = ledger.get("shadow_payout_yuan")
                tickets.append((year,draw,mode,rule,int(h>0),int(h>0 or ev["sfc_second_hits"]>0),
                                cost,pay,int(rows!=original or idx!=indices),h,ledger.get("diluted_payout_yuan")))
        if num%30==0 or num==len(plans):
            t=monotonic()-start
            print(f"[{num}/{len(plans)}] {year} 预警对照 耗时 {t:.1f} 秒 预计剩余 {t*(len(plans)-num)/num:.1f} 秒",flush=True)
    for name, rows, cols in [
        ("games",games,"year draw flags fav pd win tie triple side"),
        ("refs",refs,"year draw rule n h pairs ph"),
        ("tickets",tickets,"year draw mode rule h any cost pay changed hits diluted")]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(OUT/f"{year}_{name}.csv",index=False,encoding="utf-8-sig")


if __name__=="__main__":
    import sys
    from pathlib import Path
    OUT=Path("output/zc_flags_20261212")
    OUT.mkdir(exist_ok=True,parents=True)
    main(int(sys.argv[2]),review,int(sys.argv[1]))

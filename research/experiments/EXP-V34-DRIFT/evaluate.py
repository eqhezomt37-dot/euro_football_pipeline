"""V3.4 探索性回放。先运行 prepare.py，再运行本文件。"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REF = "2026-27"
KEY = ["match_id", "market_key", "line"]


def history(b, widths=(60,)):
    # 每场每玩法只取大方向一次。北京时间销售日中午冻结，迟到结果等到可用后再纳入。
    assert b.side_tag.eq("over").all() and not b.duplicated(KEY[:2]).any()
    b = b.copy()
    b["cut"] = pd.to_datetime(b.sales_day, utc=True) + pd.Timedelta(hours=4)
    b["available"] = pd.to_datetime(b.ready_at, utc=True).clip(
        lower=b.cut + pd.Timedelta(days=1)
    )
    b["gap"] = b.actual - b.eff_line
    b["err"] = b.unit - (b.W - b.L)
    b["strict"] = b.ref_cards_r5 - b.ref_cards_bayes
    b["busy"] = b.games_7d_dir
    cols = ["eff_line", "gap", "err"]
    parts = []
    for _, group in b.groupby(["league", "market_key"]):
        for season, t in group.groupby("season"):
            # 基准只用过往赛季、同联赛同玩法。按赛季前中后分段，样本不足不强行调整。
            past = group[(group.season < season) & (group.available <= t.cut.min())]
            past = past[past.season.isin(sorted(past.season.unique())[-3:])]
            t = t.sort_values(["available", "match_id"]).copy()
            end = t.available.searchsorted(t.cut, side="right")
            x = t[cols].to_numpy(float)
            n = np.isfinite(x)
            phase = lambda v: np.searchsorted([13, 29], v.round_no, side="right")
            ref = (
                past.groupby(phase(past))[cols].agg(["mean", "count"]).reindex(phase(t))
            )
            # 不同窗口共用历史前缀和与参照组，只移动左边界。
            counts = np.vstack([np.zeros(len(cols)), n.cumsum(axis=0)])
            sums = np.vstack([np.zeros(len(cols)), np.nan_to_num(x).cumsum(axis=0)])
            for w in widths:
                start = np.maximum(0, end - w)
                count = counts[end] - counts[start]
                total = sums[end] - sums[start]
                avg = total / np.maximum(1, count)
                t[f"bias_{w}"] = np.where(
                    count[:, 2] >= 20, total[:, 2] / (count[:, 2] + 20), np.nan
                )
                for j, col in enumerate(cols[:2]):
                    change = avg[:, j] - ref[col, "mean"].to_numpy()
                    ok = (count[:, j] >= 20) & (ref[col, "count"].to_numpy() >= 30)
                    t[f"d_{col}_{w}"] = np.where(ok, change, np.nan)
                t[f"n_{w}"] = count[:, 0]
            parts.append(t)
    out = pd.concat(parts, ignore_index=True)
    # 事后探索 A9：相同玩法、相同强方向跨联赛汇总，避免小联赛高分样本过少。
    for w in widths:
        out[f"strong_bias_{w}"] = np.nan
    strong = out.loc[out.score.abs().ge(1.2) & out.err.notna()]
    for _, rows in strong.groupby(["season", "market_key", np.sign(strong.score)]):
        rows = rows.sort_values(["available", "match_id"])
        end = rows.available.searchsorted(rows.cut, side="right")
        total = np.r_[0.0, rows.err.cumsum().to_numpy()]
        for w in widths:
            start = np.maximum(0, end - w)
            delta = (total[end] - total[start]) / (end - start + 20)
            out.loc[rows.index, f"strong_bias_{w}"] = np.where(
                end - start >= 20, delta, np.nan
            )
    return {
        w: out.rename(
            columns={
                f"{k}_{w}": k
                for k in ["bias", "strong_bias", "d_gap", "d_eff_line", "n"]
            }
        )
        for w in widths
    }


def variants(p, b):
    # 每场仅允许原选单，不补位。信号为正说明大方向占优，对小方向不利。
    f = p.merge(
        b[KEY + ["d_eff_line", "d_gap", "bias", "strict", "busy", "strong_bias"]],
        how="left",
        on=KEY,
        validate="1:1",
    )
    sign = f.side_tag.map({"over": 1, "under": -1})
    step = f.mcat.map({"goal": 0.20, "card": 0.20, "corner": 0.50})
    line = sign * f.d_eff_line >= step
    miss = sign * f.d_gap <= -step
    wrong = sign * f.bias <= -0.05
    both = miss & wrong
    strict = f.mcat.eq("card") & (sign * f.strict <= -0.5)
    busy = (
        f.mcat.eq("corner")
        & f.busy.ge(np.where(f.market_key.eq("corner_line"), 3, 2))
        & sign.eq(1)
    )
    # A8 的修正量只施加在条件全赢概率，走水、输半、赢半的概率保持不变。
    correction = (sign * f.bias / 2).clip(-0.05, 0.05).fillna(0)
    dt = (f.t + correction).clip(0, 1) - f.t
    f["adj_ev"] = f.ev + (1 + f.hk_odds) * (1 - f.r) * dt
    masks = {
        "A0 原策略": pd.Series(False, index=f.index),
        "A1 停主小1.75": f.market_key.eq("home_card_ft")
        & sign.eq(-1)
        & f.line.eq(1.75),
        "A2 均线变化": line,
        "A3 结果偏离": miss,
        "A4 预测误差": wrong,
        "A5 双确认": both,
        "A6 加裁判": both | (wrong & strict),
        "A7 加密集赛程": both | (wrong & busy),
        "A8 校准后转负": f.ev.ge(0) & f.adj_ev.lt(0),
        "A9 高分再确认": both & (sign * f.strong_bias <= -0.05),
        "H1 仅主小均线": line & f.market_key.eq("home_card_ft") & sign.eq(-1),
        "H2 仅主小双确认": both & f.market_key.eq("home_card_ft") & sign.eq(-1),
    }
    return {k: f.loc[~mask] for k, mask in masks.items()}


def rate_ci(f, weeks, draws):
    # 所有方案共用同一组周抽样，保留同日/同周的相关性。
    counts = (
        f.assign(red=f.unit.gt(0), dec=f.unit.ne(0))
        .groupby("sales_week")[["red", "dec"]]
        .sum()
    )
    result = counts.reindex(weeks, fill_value=0).to_numpy()[draws].sum(axis=1)
    return 100 * result[:, 0] / result[:, 1]


def report(b, p, games, ep, groups, sensitivity):
    from prepare import c

    dev = lambda x: x[x.season.ne(REF)]
    cur = lambda x: x[x.season.eq(REF)]
    weeks = sorted(dev(games).sales_week.unique())
    draws = np.random.default_rng(34).integers(len(weeks), size=(5000, len(weeks)))
    ci0 = rate_ci(dev(p), weeks, draws)
    out = [
        "# V3.4 盘口偏移与校准实验",
        "",
        "2026-12-13 · 独立离线研究。生产仍为 V3.3 C1。2026–27 截至 12 月 3 日为开放参考，未拼接 12 月 5–12 日线上记录。",
        "",
        "## 结论",
        "",
        "- 暂保留 V3.3。A8 短窗 30 场在四季都提升去走胜率，开发季移除 48 红 39 黑 9 走，少赚 2.25u。开放季移除 6 红 6 黑 2 走，最近 60 场和 100 场的方向不稳定。建议先记录短窗模拟结果，暂不接管选单。",
        "- A5 双确认在开放季删去 12 红 7 黑 2 走，前三季少赚 19.24u。多窗口一致才过滤也未稳定改善。A7 未额外触发，无法判断该规则有效。没有对未入选的大牌独立放宽门槛。",
        "- 同一市场的全部候选误差不能代表高分单。下表按大方向记正，负数代表实际更偏小。高分小方向以对应大方向评分 ≤−1.80 近似，只做诊断，未加水位限制。",
        "",
        "## 实验边界",
        "",
        "- 复用 36 个原始月窗，R5+ 有 32 个非空月窗。使用双种子临场 T−20 和逐月历史前缀 H0+F2，早盘 19:00，销售日北京时间 12:00 切日。历史缺少完整 6 小时逆势快照，无法还原全部撤单。",
        "- 单场只保留原选单与仓位，不补位、不反买，水位 ≥0.76、评分 ≥1.80。只调整全场球、全场角、客队全场角、全场牌及主客队牌大小盘。所有对照新增均为 0。派生盘水位为估算，合计为模拟结果。",
        "- 同联赛同玩法按销售日中午前已可用的近 60 场，至少 20 场。对照前 1–3 季同阶段（5–12、13–28、29+），至少 30 场。2022–23 只有盘口参照，无概率预测。主客分别计算。报价频率、公司和双泊松公式未作筛选条件。",
        "- A1 停主小 1.75。A2 盘口下移停小、上移停大。A3 实际减等效盘口的偏差上升停小、下降停大。变化门槛球和牌 0.20、角 0.50。A4 用大方向实际纯手数减预测 W−L，以 20 场零偏差先验收缩，逆向误差 ≥0.05 停推。A5 要求 A3 与 A4 同时成立。",
        "- A6 在 A5 外增加 A4 且裁判近五场牌数相对历史偏移至少 0.5 张、方向不利。A7 在 A5 外增加 A4 且全场双方近七天合计 ≥3 场或客队 ≥2 场的角球大单。两者为代理指标，不能证明政策或疲劳的因果影响。",
        "- A8 调整非边界全赢条件概率，幅度为收缩误差的一半，上下限 ±0.05，边界概率不变，仅过滤原 EV 非负且修正后转负的单。A9 为事后探索，在 A5 上另要求跨联赛同玩法同方向、绝对评分 ≥1.2 的历史误差也达到 0.05。H1/H2 分别只对主小执行 A2/A5。",
        "- 以下均为探索性对照。按同一批销售周配对抽样 5,000 次，区间未校正多重筛选。纯手数按仓位加权，赢半计红、输半计黑、走水不入胜率分母。",
        "",
    ]

    def table(head, rows):
        out.extend(["|" + head + "|", "|" + "---|" * len(head.split("|"))])
        for row in rows:
            assert len(row) == len(head.split("|"))
            out.append("|" + "|".join(map(str, row)) + "|")
        out.append("")

    def detail(t):
        z = c._metrics_full(t, 1, "stake_prod")
        return [
            len(t),
            t.unit.gt(0).sum(),
            t.unit.lt(0).sum(),
            t.unit.eq(0).sum(),
            *[
                z[k]
                for k in [
                    "win_dec",
                    "u_sum",
                    "u_dd",
                    "pnl",
                    "pnl_dd",
                    "roi",
                    "b_streak",
                    "d_streak",
                ]
            ],
        ]

    cols = "单|红|黑|走|去走胜率 %|纯手|纯回撤|PnL|日回撤|ROI %|连黑|连亏日"
    out.extend(["## 本季候选与高分方向", ""])
    table(
        "市场|样本|场|预测纯手均值|实际纯手均值|差值",
        [
            [
                k,
                lab,
                len(q),
                round((q.W - q.L).mean(), 3),
                round(q.unit.mean(), 3),
                round(q.err.mean(), 3),
            ]
            for k, t in cur(b).groupby("market_key")
            for lab, q in [("全部", t), ("高分偏小", t[t.score.le(-1.8)])]
            if len(q)
        ],
    )
    out.extend(["## 赛程与角球", ""])
    corners = b[b.market_key.eq("corner_line") & b.season.ne("2022-23")]
    table(
        "赛季|近七天两队合计至少三场|样本|角球均值|等效线|偏差",
        [
            [
                s,
                "是" if dense else "否",
                len(t),
                *t[["actual", "eff_line", "gap"]].mean().round(3),
            ]
            for (s, dense), t in corners.groupby(["season", corners.busy.ge(3)])
        ],
    )
    out.extend(["## 完整开发季", ""])
    hour = (
        pd.to_datetime(games.kickoff_utc, utc=True, format="mixed")
        .dt.tz_convert("Asia/Shanghai")
        .dt.hour
    )
    out.extend(
        [
            f"12–19 点开赛未覆盖 {hour.between(12, 18).sum()} 场。A8 短窗与两窗、三窗一致规则均为事后探索。两窗指至少两个窗口认为应停；三窗指全部同意。",
            "",
        ]
    )
    matrix, changes = [], []
    for n, x in groups.items():
        t = dev(x)
        z = c._metrics_full(t, len(weeks), "stake_prod")
        matrix.append([n, *z.values(), detail(cur(x))[5]])
        lo, hi = np.percentile(rate_ci(t, weeks, draws) - ci0, [2.5, 97.5])
        removed = dev(p)[~dev(p).match_id.isin(t.match_id)]
        top = pd.concat(
            [
                q.nlargest(int(t.season.eq(s).sum()), "score")
                for s, q in dev(p).groupby("season")
            ]
        )
        changes.append(
            [
                n,
                *detail(removed)[:4],
                round(lo, 2),
                round(hi, 2),
                detail(top)[4],
                detail(top)[7],
            ]
        )
    for i in [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]:
        best = (min if i in [7, 9, 11, 12] else max)(r[i] for r in matrix)
        for row in matrix:
            if row[i] == best:
                row[i] = f"**{best}**"
    table(
        "方案 / 版本|注数|周均单数|球 / 角 / 牌占比|不败率|去走胜率|纯 unit|纯 unit 回撤|实水 PnL|实水回撤|实际 ROI|最长连黑单|最长连亏日|2026-27 纯 unit",
        matrix,
    )
    table(
        "开发季移除|单|红|黑|走|胜率差下界 pp|上界 pp|原评分同季同量 Top-K 胜率 %|Top-K PnL",
        changes,
    )
    for s, g in sorted(games.groupby("season"), reverse=True):
        out.extend([f"## {s} · {len(g)} 场", ""])
        table(
            "方案|出单率 %|" + cols,
            [
                [
                    n,
                    round(100 * t.season.eq(s).sum() / len(g), 2),
                    *detail(t[t.season.eq(s)]),
                ]
                for n, t in groups.items()
            ],
        )
    out.extend(["## 同期盘口与实际场均", ""])
    v = b[b.sales_day.str[5:].between("07-01", "12-03") & b.season.ne("2022-23")]
    table(
        "赛季|玩法|场|均线|等效均线|实际|实际减等效|大方向预测误差",
        [
            [
                s,
                k,
                len(t),
                *t[["line", "eff_line", "actual", "gap", "err"]].mean().round(3),
            ]
            for (s, k), t in v.groupby(["season", "market_key"])
        ],
    )
    out.extend(["## 窗口敏感性", ""])
    table("场数|方案|开发季胜率 %|开发季 PnL|本季单数|本季胜率 %|本季 PnL", sensitivity)
    for label, fn in [("开发季", dev), ("开放参考", cur)]:
        out.extend([f"## {label}分项", ""])
        x = fn(p)
        e = fn(ep)
        same = (x.pair_id.astype(str) + "|" + x.side_tag).isin(
            e.pair_id.astype(str) + "|" + e.side_tag
        )
        sub = {
            "19:00 早盘 1u": e,
            "临场": x,
            "同玩法同向": x[same],
            "早有临无（按早盘）": e[~e.match_id.isin(x.match_id)],
            "临场新增": x[~x.match_id.isin(e.match_id)],
            **dict(list(x.groupby("price_origin"))),
        }
        table("轨道 / 来源|" + cols, [[k, *detail(t)] for k, t in sub.items()])
        rows = []
        for n, t in groups.items():
            j = fn(t)
            for cat in ["goal", "corner", "card"]:
                a = j[j.mcat.eq(cat)]
                rows.append(
                    [
                        n,
                        cat,
                        round(100 * len(a) / len(j), 2),
                        round(len(a) / fn(games).sales_week.nunique(), 2),
                        *detail(a),
                    ]
                )
        table("方案|品类|占比 %|周均|" + cols, rows)
    out.extend(
        [
            "## 复现",
            "",
            "在实验目录依次执行 `python -B -u prepare.py`、`python -B -u evaluate.py`。同批底表只改规则时直接执行第二条。输入快照、模型或盘口变化须重新准备。",
            "",
        ]
    )
    (HERE / "report.md").write_text("\n".join(out), encoding="utf-8")


def main():
    start = perf_counter()
    print("[0/4] 读取本批底表，预计 12 秒", flush=True)
    p = pd.read_parquet(HERE / "selected.parquet")
    games = pd.read_parquet(HERE / "games.parquet")
    base = pd.concat(
        [
            pd.read_parquet(HERE / name)
            for name in ("prior.parquet", "environment.parquet")
        ],
        ignore_index=True,
    )
    sensitivity = []
    by_width = history(base, (30, 100, 60))
    calibrated = []
    for i, (width, b) in enumerate(by_width.items(), 1):
        groups = variants(p, b)
        calibrated.append(groups["A8 校准后转负"])
        for n, t in groups.items():
            if n[:2] not in ("A0", "A3", "A4", "A5", "A8", "A9", "H1", "H2"):
                continue
            row = [width, n]
            for ref in [False, True]:
                q = t[t.season.eq(REF) == ref]
                if ref:
                    row.append(len(q))
                row.extend(
                    [
                        round(100 * q.unit.gt(0).sum() / q.unit.ne(0).sum(), 2),
                        round(
                            (
                                np.where(q.unit > 0, q.unit * q.hk_odds, q.unit)
                                * q.stake_prod
                            ).sum(),
                            2,
                        ),
                    ]
                )
            sensitivity.append(row)
        print(
            f"[{i}/4] {width} 场累计 {perf_counter() - start:.1f}s 预计余 {4 - i + 4}s",
            flush=True,
        )
    votes = sum(~p.match_id.isin(t.match_id) for t in calibrated)
    groups["A8 短窗30"] = calibrated[0]
    groups["A8 两窗同意"] = p.loc[votes < 2]
    groups["A8 三窗同意"] = p.loc[votes < 3]
    from prepare import early

    report(b, p, games, early(), groups, sensitivity)
    print(f"[4/4] 完成 {perf_counter() - start:.1f}s 预计余 0s", flush=True)


if __name__ == "__main__":
    main()

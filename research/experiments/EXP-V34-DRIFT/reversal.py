"""V3.4 第二阶段：固定 V3.3 原单，检验小转大是否优于跳过。"""

from time import perf_counter
import numpy as np
import pandas as pd
from evaluate import HERE, KEY, REF, history, variants


def recent(t, size=10, by_market=False):
    # 同一品类五大联赛合计，按销售日冻结。迟到的结算直到可用才进入窗口。
    out = pd.Series(False, index=t.index)
    for _, g in t.groupby(["season", "market_key" if by_market else "mcat"]):
        cut = pd.to_datetime(g.sales_day, utc=True) + pd.Timedelta(hours=4)
        ready = pd.to_datetime(g.ready_at, utc=True).clip(
            lower=cut + pd.Timedelta(days=1)
        )
        # 同一销售日的多场结算会在次日中午一起入窗，仍按原可用时间判定先后。
        q = g.assign(ready=ready).sort_values(["ready", "ready_at", "match_id"])
        end = q.ready.searchsorted(cut, side="right")
        sums = np.r_[0.0, q.unit.cumsum().to_numpy()]
        out.loc[g.index] = (end >= size) & (sums[end] < sums[np.maximum(end - size, 0)])
    return out


def pair(p, quotes):
    # 只在相同比赛、玩法、盘口上匹配真实存档的反向价格，不能用 1/原水位估算。
    x = p[p.mcat.isin(["corner", "card"]) & p.side_tag.eq("under")].copy()
    q = quotes[quotes.side_tag.eq("over")][KEY + ["unit", "hk_odds"]]
    x = x.merge(q, on=KEY, how="left", suffixes=("", "_big"), validate="1:1")
    found = x.hk_odds_big.notna()
    assert np.allclose(x.loc[found, "unit_big"], -x.loc[found, "unit"])
    x["eligible"] = x.hk_odds_big.ge(0.76)
    x["recent"] = recent(x)
    return x


def reverse(x):
    # 反向只评估同等风险下的结算，不沿用原单的信心评级。
    assert x.eligible.all()
    return x.assign(side_tag="over", hk_odds=x.hk_odds_big, unit=x.unit_big)


def best(t):
    return (
        t.sort_values(["score", "pair_id"], ascending=[False, True], kind="stable")
        .drop_duplicates("match_id")
        .assign(stake_prod=1.0)
    )


def adjusted(b):
    # 保留半赢、走水、半输的概率质量，沿用第一阶段 A8 的条件全赢概率调整。
    delta = (b.t + (b.bias / 2).clip(-0.05, 0.05).fillna(0)).clip(0, 1) - b.t
    return b.ev + (1 + b.hk_odds) * (1 - b.r) * delta


def adaptive(frames):
    # 短窗和长窗同向才全额采用短窗；反向缩至零。只使用赛前已知误差。
    a = frames[30].copy()
    slow = frames[100].bias
    assert a[KEY].equals(frames[100][KEY])
    a["bias"] = a.bias.where(a.bias * slow > 0, 0.0).where(a.bias.notna())
    return a


def learned(b):
    # 前向最小二乘校准。只用已结算的非边界样本估计短窗信号对全赢概率的解释力。
    # 每个品类用截至上季的样本估一个强度，固定 1 的岭惩罚，将系数限制在 0–1。
    a = b.copy()
    a["factor"] = 0.0
    for _, g in a[a.bias.notna() & a.t.notna()].groupby("mcat"):
        for season, t in g.groupby("season"):
            old = g[
                (g.season < season) & (g.available <= t.cut.min()) & g.unit.abs().eq(1)
            ]
            signal = (old.bias / 2).clip(-0.05, 0.05)
            residual = old.unit.gt(0).astype(float) - old.t
            coef = np.clip((signal * residual).sum() / (1 + signal.pow(2).sum()), 0, 1)
            a.loc[t.index, "factor"] = coef
    a["bias"] = a.factor * a.bias.clip(-0.10, 0.10)
    return a


def run(p, quotes, frames):
    x = pair(p, quotes)
    f = frames[30]
    scores = f[KEY + ["bias", "d_gap", "strong_bias"]].assign(over_ev=adjusted(f))
    x = x.merge(scores, on=KEY, how="left", validate="1:1")
    groups = {"V3.3": p}
    for w, b in [
        *frames.items(),
        ("自适应", adaptive(frames)),
        ("逐季拟合", learned(f)),
    ]:
        groups[f"A8-{w}"] = variants(p, b)["A8 校准后转负"]
    cross = ~x.match_id.isin(groups["A8-30"].match_id)
    # 统一固定门槛。从未观察到足够历史或缺少该玩法特征时，不触发条件反转。
    tests = {
        "全部": x.eligible,
        "近3单净亏": recent(x, 3),
        "近5单净亏": recent(x, 5),
        "近10单净亏": x.recent,
        "同玩法近5单净亏": recent(x, 5, True),
        "近30场低估大": x.bias.ge(0.05),
        "盘口与误差同向": x.bias.ge(0.05)
        & x.d_gap.ge(x.mcat.map({"card": 0.20, "corner": 0.50})),
        "高分方向也失准": x.bias.ge(0.05) & x.strong_bias.ge(0.05),
        "A8转负": cross,
        "A8转负且大侧正EV": cross & x.over_ev.gt(0),
    }
    trials = {}
    for cat, title in [("corner", "角"), ("card", "牌")]:
        for label, mask in tests.items():
            z = x[mask & x.eligible & x.mcat.eq(cat)]
            trials[title + label] = z
            if label in [
                "全部",
                "近3单净亏",
                "近5单净亏",
                "近10单净亏",
                "A8转负",
                "A8转负且大侧正EV",
            ]:
                rest = p[~p.match_id.isin(z.match_id)]
                groups[title + label + "停"] = rest
                groups[title + label + "反"] = pd.concat(
                    [rest, reverse(z)[p.columns]], ignore_index=True
                ).sort_values("score", ascending=False, kind="stable")
    # 独立选大只看原方案没有成交的场次，收动力度按 1u 单独核算。
    big = f[
        f.season.ne("2022-23")
        & f.mcat.isin(["corner", "card"])
        & f.hk_odds.ge(0.76)
        & ~f.match_id.isin(p.match_id)
    ].copy()
    big["cal_ev"] = adjusted(big)
    additions = {}
    for v in [1.8, 1.6, 1.4, 1.2]:
        for cond, flag in [
            ("原分", True),
            ("校准正EV", big.cal_ev.gt(0)),
            ("近期低估大", big.bias.ge(0.05)),
        ]:
            additions[f"{v} {cond}"] = best(big[big.score.ge(v) & flag])
    for k in ["1.8 原分", "1.6 原分", "1.4 校准正EV", "1.2 近期低估大"]:
        z = additions[k]
        if len(z):
            groups["新增" + k] = pd.concat(
                [p, z[p.columns.intersection(z.columns)]], ignore_index=True
            )
    assert all(t.match_id.is_unique for t in groups.values())
    return x, trials, groups, additions


def load_inputs():
    p = pd.read_parquet(HERE / "selected.parquet")
    ds = (
        HERE.parents[2]
        / "model/artifacts/datasets/big5_v32_live_t20_train_clean.parquet"
    )
    quotes = pd.read_parquet(
        ds,
        columns=KEY + ["side_tag", "hk_odds", "unit"],
        filters=[("side_tag", "=", "over")],
        use_threads=False,
    )
    quotes.match_id = quotes.match_id.astype("int64")
    b = pd.read_parquet(HERE / "environment.parquet")
    check = b.merge(quotes, on=KEY, validate="1:1", suffixes=("", "_q"))
    assert (
        len(check) == len(b)
        and np.allclose(check.hk_odds, check.hk_odds_q)
        and np.allclose(check.unit, check.unit_q)
    )
    base = pd.concat([pd.read_parquet(HERE / "prior.parquet"), b], ignore_index=True)
    return p, quotes, base


def quality(b):
    # 使用所有可校准的候选，检验全赢/边界/全输三种状态的概率，不受删单影响。
    z = b[b.t.notna() & b.bias.notna()].copy()
    y = np.column_stack([z.unit.eq(1), z.unit.abs().lt(1), z.unit.eq(-1)])
    for name, t in [
        ("原", z.t),
        ("修正", (z.t + (z.bias / 2).clip(-0.05, 0.05)).clip(0, 1)),
    ]:
        probs = np.column_stack([(1 - z.r) * t, z.r, (1 - z.r) * (1 - t)])
        assert np.allclose(probs.sum(axis=1), 1) and (probs >= 0).all()
        z["brier" + name] = ((probs - y) ** 2).sum(axis=1)
        z["nll" + name] = -np.log((probs * y).sum(axis=1).clip(1e-12))
    return z


def main():
    start = last = perf_counter()

    def log(i, label, eta):
        nonlocal last
        now = perf_counter()
        print(
            f"[{i}/5] {label} 本步 {now - last:.1f}s 累计 {now - start:.1f}s 预计余 {eta}s",
            flush=True,
        )
        last = now

    log(0, "读取 V3.3 双边报价", 22)
    p, q, base = load_inputs()
    games = pd.read_parquet(HERE / "games.parquet")
    frames = history(base, (30, 60, 100))
    log(1, "销售日历史", 17)
    x, trials, groups, adds = run(p, q, frames)
    assert len(p) == 1157 and len(x) == 1018 and x.eligible.sum() == 1017
    log(2, "反转、停推与新增", 15)
    from prepare import c, early

    ep = early()
    dev = lambda t: t[t.season.ne(REF)]
    cur = lambda t: t[t.season.eq(REF)]
    weeks = dev(games).sales_week.nunique()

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

    cols = "单|红|黑|走|去走胜率 %|纯手|纯回撤|模拟盈利|日回撤|ROI %|连黑|连亏日"
    out = [
        "# V3.4 第二阶段 · 小角和小牌失准后是否反买",
        "",
        "2026-12-13 · 生产沿用 V3.3 C1。全量反买、近期净亏后反买均未通过跨季验证。A8 仍只作过滤候选。",
        "",
        "## 线上六条小牌与历史重建分列",
        "",
        "12 月 5–12 日可得的五个销售日临场快照中，6 条正式小牌为 1 红 5 黑，原单 −3.225u，若全部反向为 +2.8895u。三条主小 1.75 原单 −2u，反向 +1.7995u。这段已观察，未计入后续回测。12 月 5–6 日部分记录缺概率字段，不硬套 A8。",
        "",
        "|销售日|主队|原单|实际|原港水|大港水|原单盈亏|反向盈亏|",
        "|---|---|---|---|---|---|---|---|",
        "|12-05|利兹联|主小 1.75|2|0.794|1.009|−0.5|+0.5045|",
        "|12-05|巴塞罗那|客小 2.25|5|0.762|1.052|−1|+1.052|",
        "|12-06|AC米兰|客小 1.5|4|0.772|1.038|−1|+1.038|",
        "|12-06|马德里竞技|全场小 4.5|2|0.775|1.025|+0.775|−1|",
        "|12-12|帕德博恩|主小 1.75|2|0.797|1.006|−0.5|+0.503|",
        "|12-12|马拉加|主小 1.75|4|1.013|0.792|−1|+0.792|",
        "",
        "按开球顺序且假设此前结果已入账，12 月 12 日之前最近 3 条小牌为两黑一红，纯手数 −1，短窗会触发。若用重建记录接续线上，最近 10 条仍为正。此处仅作事后复盘，不能用这两条验证选窗。",
        "",
        "## 固定条件",
        "",
        "- 复用[第一阶段](report.md)销售日、R5+、双种子和原仓位。5,041 场，早盘 19:00、临场 T−20，12–19 点开球 0 场。开放参考季截至 12 月 3 日。缺完整六小时逆势快照。前三个完整开发季按 102 周，开放季按 10 周。",
        "- 反转保持比赛、盘口线和仓位，使用大侧独立报价。全场为历史真实报价，单队为双泊松推算。1,018 单中只有一条开发季全场牌大侧港水 0.75 不达 0.76，成对比较排除，组合账保留原单。反向不要求原模型大侧评分达标，属于反事实对照。",
        "- 最近 3、5、10 单按同赛季五大联赛对应品类原小单的净纯手数判断，不计水位、不加仓。销售日中午冻结，剔除未到可结算时间的结果。同玩法再区分主客与半场。历史以原策略连续记录，反向结果不反馈给下一单。",
        "- 近 30 场、盘口与误差、高分确认和 A8 按第一阶段规则，仅覆盖全场市场。半场客角参加全量和近期亏损试验。两侧都不值得买时可以停推。停推在触发子集上的盈亏恒为 0。",
        "- 下表只看触发单，红黑走按原小单列示。反买后红黑互换，走水不变。所有金额均为模拟值。",
        "",
    ]

    def table(head, rows):
        out.extend(["|" + head + "|", "|" + "---|" * len(head.split("|"))])
        for row in rows:
            assert len(row) == len(head.split("|"))
            out.append("|" + "|".join(map(str, row)) + "|")
        out.append("")

    def fold(label):
        out.extend([f"<details><summary>{label}</summary>", ""])

    def end():
        out.extend(["</details>", ""])

    def pair_rows(tests):
        rows = []
        for k, j in tests.items():
            a = detail(j)
            r = detail(reverse(j))
            rows.append(
                [
                    k,
                    *a[:4],
                    a[4] if len(j) else "—",
                    a[7],
                    r[4] if len(j) else "—",
                    round(
                        (
                            np.where(
                                j.unit_big > 0, j.unit_big * j.hk_odds_big, j.unit_big
                            )
                            * j.stake_prod
                        ).sum(),
                        3,
                    ),
                    r[9] if len(j) else "—",
                ]
            )
        table("触发单|单|红|黑|走|原胜率 %|原盈利|反胜率 %|反盈利|反 ROI %", rows)

    for name, fn in [("2026–27 开放参考", cur), ("前三季合并", dev)]:
        out.extend(["## " + name, ""])
        pair_rows(
            {
                **dict(list(fn(x[x.eligible]).groupby("market_key"))),
                **{k: fn(z) for k, z in trials.items()},
            }
        )
    log(3, "分市场与触发单核对", 6)
    out.extend(
        [
            "## 概率层与策略层分开检验",
            "",
            "按大方向每场每玩法一行，比较全赢、边界、全输的三状态 Brier 和负对数损失，均越小越好。只使用有概率且短窗具备足够历史的样本。A8 自适应要求 30 与 100 场误差同向。逐季拟合按品类使用此前赛季非边界结果，拟合短窗修正的系数，岭惩罚 1，限制在 0–1，无历史时为 0。未重训基础模型。",
            "",
        ]
    )
    rows = []
    for w, b in [
        *frames.items(),
        ("自适应", adaptive(frames)),
        ("逐季拟合", learned(frames[30])),
    ]:
        z = quality(b)
        for (s, k), j in z.groupby([z.season.eq(REF), "mcat"]):
            rows.append(
                [
                    w,
                    REF if s else "开发",
                    k,
                    len(j),
                    *j[["brier原", "brier修正", "nll原", "nll修正"]].mean().round(6),
                ]
            )
    table("校准|样本|类别|数|原 Brier|新 Brier|原损失|新损失", rows)
    out.extend(
        [
            "## 独立买大",
            "",
            "只在原策略无推荐时从全场角、客队全场角、全场牌、主客队牌中按评分选一单，固定港水 ≥0.76、1u。近期低估大指近 30 场收缩误差 ≥0.05。只比较原盘，不扩玩法或改变水位。零单行没有可估计的胜率或 ROI。",
            "",
        ]
    )
    for label, fn in [("开发", dev), ("开放", cur)]:
        table(label + "新增|" + cols, [[k, *detail(fn(t))] for k, t in adds.items()])
    log(4, "概率层与独立大方向", 5)
    out.extend(["## 整体组合及分季", ""])
    matrix = []
    for k, t in groups.items():
        matrix.append(
            [
                k,
                *c._metrics_full(dev(t), weeks, "stake_prod").values(),
                detail(cur(t))[5],
            ]
        )
    for i in [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]:
        best_val = (min if i in [7, 9, 11, 12] else max)(r[i] for r in matrix)
        for row in matrix:
            if row[i] == best_val:
                row[i] = f"**{best_val}**"
    table(
        "方案 / 版本|注数|周均单数|球 / 角 / 牌占比|不败率|去走胜率|纯 unit|纯 unit 回撤|实水 PnL|实水回撤|实际 ROI|最长连黑单|最长连亏日|2026-27 纯 unit",
        matrix,
    )
    for s, g in games.groupby("season"):
        fold(f"{s} · {len(g)} 场")
        table(
            "方案|出单率 %|" + cols,
            [
                [
                    k,
                    round(100 * t.season.eq(s).sum() / len(g), 2),
                    *detail(t[t.season.eq(s)]),
                ]
                for k, t in groups.items()
            ],
        )
        pair_rows({k: z[z.season.eq(s)] for k, z in trials.items()})
        end()
    for label, fn in [("开发", dev), ("开放", cur)]:
        fold(label + " · 品类分账")
        rows = []
        for k, t in groups.items():
            v = fn(t)
            for cat, j in v.groupby("mcat"):
                rows.append(
                    [
                        k,
                        cat,
                        round(100 * len(j) / len(v), 2),
                        round(len(j) / fn(games).sales_week.nunique(), 2),
                        *detail(j),
                    ]
                )
        table("方案|类|占比 %|周均|" + cols, rows)
        end()
        fold(label + " · 原始早临与新增来源")
        v, e = fn(p), fn(ep)
        same = (v.pair_id.astype(str) + "|" + v.side_tag).isin(
            e.pair_id.astype(str) + "|" + e.side_tag
        )
        subs = {
            "早盘1u": e,
            "临场": v,
            "同玩法同向": v[same],
            "早有临无": e[~e.match_id.isin(v.match_id)],
            "临场新增": v[~v.match_id.isin(e.match_id)],
        }
        for k, t in adds.items():
            for (cat, source), j in fn(t).groupby(["mcat", "price_origin"]):
                subs[k + " " + cat + " " + source] = j
        table("轨道或来源|" + cols, [[k, *detail(j)] for k, j in subs.items()])
        end()
    out.extend(
        [
            "## 复现",
            "",
            "先按第一阶段生成本地底表，再运行 `python -B -u reversal.py`。12 月线上六单为另行只读核对的固定快照，不随脚本重拉。规则是事后探索，未接入推单。",
            "",
        ]
    )
    (HERE / "reversal.md").write_text("\n".join(out), encoding="utf-8")
    log(5, "报告完成", 0)


if __name__ == "__main__":
    main()

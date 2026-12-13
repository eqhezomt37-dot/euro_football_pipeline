"""V3.4 第四阶段：只在 V3.3 正式入选单上逐月训练二次判断模型。"""

from time import perf_counter
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from evaluate import HERE, KEY, REF, history, variants, rate_ci
from direction import prefix, difference

CORE = [
    "score",
    "penalty",
    "hk_odds",
    "r",
    "boundary",
    "is_s2_core",
    "agreed",
    "same_line",
    "early_delta",
    "team",
    "corner",
    "under",
]
ENV = ["gap_risk", "bias_risk", "strong_risk", "ref_risk", "tired", "covered"]
NAMES = ["原分", "原概率", "S1 截距", "S2 早临", "S3 环境", "S4 净收益"]


def features(p, ep, h):
    # 走水不进命中率分母，不能把不败率当作命中率。
    f = p.merge(
        h[KEY + ["d_gap", "bias", "strong_bias", "strict", "busy"]],
        on=KEY,
        how="left",
        validate="1:1",
    )
    f["prob"] = f.p_profit / (1 - f.p_unb + f.p_profit)
    f["penalty"] = f.score_raw_odd - f.score
    f["boundary"] = f.c * f.r
    f["team"] = f.kind.eq("team_total")
    f["corner"] = f.mcat.eq("corner")
    f["under"] = f.side_tag.eq("under")
    e = ep.set_index("match_id").reindex(f.match_id).reset_index()
    f["agreed"] = f.market_key.eq(e.market_key) & f.side_tag.eq(e.side_tag)
    f["same_line"] = f.agreed & f.line.eq(e.line)
    f["early_delta"] = (f.score - e.score).where(f.agreed, 0)
    sign = f.side_tag.map({"under": -1.0, "over": 1.0})
    f["covered"] = f.bias.notna()
    for output, col in [
        ("gap_risk", "d_gap"),
        ("bias_risk", "bias"),
        ("strong_risk", "strong_bias"),
    ]:
        f[output] = sign * f[col]
    f["ref_risk"] = (sign * f.strict).where(f.mcat.eq("card"), 0)
    f["tired"] = (sign * f.busy).where(f.corner, 0)
    f[ENV] = f[ENV].fillna(0.0)
    return f


def correct(X, y, base):
    # 以现役去走胜率为偏置项，固定 L2 强度，防止几十条新单大幅改变概率。
    def objective(w):
        z = base + X @ w
        return np.logaddexp(0, z).sum() - y @ z + 25 * (w @ w), X.T @ (
            expit(z) - y
        ) + 50 * w

    fit = minimize(objective, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B")
    assert fit.success
    return fit.x


def window(f, wid):
    tr, va = prefix(f, wid)
    tr &= f.prob.notna()
    va &= f.prob.notna()
    if (tr & f.unit.ne(0)).sum() < 150 or not va.any():
        return None
    a = f[tr | va]
    train = tr.loc[a.index].to_numpy()
    unit = a.unit.to_numpy()
    dec = train & (unit != 0)
    Z = a[CORE + ENV].astype(float).to_numpy()
    X = StandardScaler().fit(Z[train]).transform(Z).clip(-4, 4)
    X = np.column_stack([np.ones(len(a)), X])
    prior = logit(a.prob.to_numpy().clip(1e-6, 1 - 1e-6))
    ranks = [a.score.to_numpy(), a.prob.to_numpy()]
    for n in [1, len(CORE) + 1, X.shape[1]]:
        w = correct(X[dec, :n], (unit[dec] > 0).astype(float), prior[dec])
        ranks.append(expit(prior + X[:, :n] @ w))
    # 收益目标保留半赢、半输和走水，全部按 1u，避免重点仓位影响训练。
    pnl = np.where(unit > 0, unit * a.hk_odds.to_numpy(), unit)
    ridge = Ridge(alpha=200).fit(X[train, 1:], pnl[train])
    ranks.append(ridge.predict(X[:, 1:]))
    out = pd.DataFrame(index=a.index[~train])
    for name, r in zip(NAMES, ranks):
        out[name] = r[~train]
        # 阈值只看历史训练行。未使用当月分数分位数或最终出单量。
        out[name + "停"] = r[~train] < np.quantile(r[train], 0.15)
    return out


def replay(f):
    preds = pd.concat(
        [z for w in sorted(f.window_id.unique()) if (z := window(f, w)) is not None]
    )
    assert preds.index.is_unique
    f = f.join(preds)
    return f


def exposure(f):
    # 只用已经到达的推荐。同一决策时刻按原评分与场次 ID 排序，禁用全日赛果挑单。
    x = f[f.mcat.eq("card") & f.side_tag.eq("under")].sort_values(
        ["decision_as_of_utc", "score", "match_id"], ascending=[True, False, True]
    )
    rank = x.groupby("sales_day").cumcount()
    league = x.groupby(["sales_day", "league"]).cumcount()
    return {
        "每日小牌前2单": f[~f.index.isin(x.index[rank >= 2])],
        "每日小牌前3单": f[~f.index.isin(x.index[rank >= 3])],
        "每联赛每天首条小牌": f[~f.index.isin(x.index[league >= 1])],
    }


def selections(f):
    groups = {"V3.3": f}
    for k in NAMES:
        groups[k] = f[~f[k + "停"].eq(True)]
    groups["S2低于五成"] = f[~f["S2 早临"].lt(0.5)]
    groups["S4预期负值"] = f[~f["S4 净收益"].lt(0)]
    groups["A8"] = f[f.a8]
    for k in NAMES[3:]:
        groups["A8+" + k] = f[f.a8 | ~f[k + "停"].eq(True)]
    groups.update(exposure(f))
    return groups


def prepare_data():
    from prepare import early

    ep = early()
    base = pd.concat(
        [
            pd.read_parquet(HERE / file)
            for file in ["prior.parquet", "environment.parquet"]
        ],
        ignore_index=True,
    )
    h = history(base, (30,))[30]
    p = pd.read_parquet(HERE / "selected.parquet")
    f = features(p, ep, h)
    assert f.match_id.is_unique and len(f) == 1157
    return f, ep, variants(p, h)["A8 校准后转负"]


def same_volume(f, t):
    # 实际可执行的是历史门槛。对照只在月内按原评分保留同样多单，不作为线上选单。
    counts = t.groupby("window_id").size()
    ranked = f.sort_values(["score", "pair_id"], ascending=[False, True], kind="stable")
    k = ranked.window_id.map(counts).fillna(0)
    top = ranked[ranked.groupby("window_id").cumcount() < k].sort_index()
    assert len(top) == len(t)
    return top


def stress(f, period):
    # 从既定两本账同时扣掉同一日或同一周，不重训、不让赛果改变已经生成的决策。
    cash = np.where(f.unit.gt(0), f.hk_odds * f.unit, f.unit) * f.stake_prod
    gain = (-cash * (~f.a8)).groupby(f[period]).sum()
    return [
        round(gain.sum(), 3),
        gain.idxmax(),
        round(gain.max(), 3),
        round(gain.sum() - gain.max(), 3),
        round(gain.sum() - gain.min(), 3),
    ]


def report(f, ep):
    from prepare import c

    groups = selections(f)
    games = pd.read_parquet(HERE / "games.parquet")
    dev = lambda t: t[t.season.ne(REF)]
    cur = lambda t: t[t.season.eq(REF)]
    weeks = sorted(dev(games).sales_week.unique())
    draws = np.random.default_rng(3404).integers(len(weeks), size=(5000, len(weeks)))
    baseline = rate_ci(dev(f), weeks, draws)
    out = [
        "# V3.4 第四阶段 · 高分推荐的二次判断",
        "",
        "2026-12-13 · 保留 V3.3 C1，不上线二次筛选。A8 的本季收益改善集中在少数销售日，仅保留作前向观察。",
        "",
        "## 先看筛掉了什么",
        "",
        "- 开发季 S2 拦下 179 条，其中 2024–25 一季 103 条，70 红、28 黑、5 走。只看该季全场牌就误删了净 +31 纯手（按每单 1u）。S3 增加环境变量、S4 直接拟合净收益也没有稳定改善。",
        "- 2026 年 10 月 24 日 5 单全黑，A8 剔除其中 3 单。两边同时排除这天后，原策略 32 红 11 黑 7 走、模拟 +16.227u，A8 为 26 红 8 黑 5 走、+14.433u。去走胜率仍从 74.42% 升至 76.47%，但盈利差变为 −1.794u。这是敏感性分析，不代表应当跳过该日。",
        "- 训练仅用历史正式入选单。1,157 单中 930 单满足二次判断条件，覆盖 26 个月窗。未满 150 条可用非走单时保留原策略。入选机会、报价、仓位不变，所有方案均无新增。",
        "",
        "## A8 逐日与逐周检验",
        "",
        "差值为 A8 减原策略。分别剔除每个销售日或每个销售周，保留其余原始决策。最小、最大列为剔除一组后的差值范围。",
        "",
    ]

    def table(head, rows):
        out.extend(["|" + head + "|", "|" + "---|" * len(head.split("|"))])
        for row in rows:
            assert len(row) == len(head.split("|"))
            out.append("|" + "|".join(map(str, row)) + "|")
        out.append("")

    out.extend(
        [
            "### 同日小牌集中度",
            "",
            "只限制全场和主客队小牌，按 T−20 时间先后保留，同一时刻按评分降序、场次 ID 升序。其他市场不动。最差销售日按全组合港水净收益统计，按日和按周剔除分析见表后。",
            "",
        ]
    )
    rows = []
    for name, t in {"V3.3": f, "A8": f[f.a8], **exposure(f)}.items():
        for season, q in [("开发合计", dev(t)), *t.groupby("season")]:
            cash = np.where(q.unit.gt(0), q.hk_odds * q.unit, q.unit) * q.stake_prod
            daily = cash.groupby(q.sales_day).sum()
            rows.append(
                [
                    name,
                    season,
                    len(q),
                    daily.idxmin(),
                    round(daily.min(), 3),
                    int(daily.le(-3).sum()),
                    round(daily.sum(), 3),
                ]
            )
    table("方案|赛季|单|最差销售日|当日盈亏|亏损至少 3u 天数|合计盈利", rows)
    out.extend(["### 逐组剔除结果", ""])

    table(
        "赛季|单位|完整差 u|贡献最大|该组贡献|剔除后最小|剔除后最大",
        [
            [s, k, *stress(t, k)]
            for s, t in f.groupby("season")
            for k in ["sales_day", "sales_week"]
        ],
    )
    out.extend(
        [
            "## 规则",
            "",
            "- 复用[第一阶段](report.md)五大联赛 R5+、早盘 19:00、临场 T−20。北京时间 12:00 切日，12–19 点开球 0 场。每月冻结训练前缀，只用首个决策前已可用的结果。测试窗保持时间顺序。缺完整 6 小时逆势撤单快照。估算水位计入模拟盈亏。开放参考季截至 12 月 3 日，未拼接 12 月 5–12 日实单。",
            "- 原分、原概率、S1–S4 各自按历史训练集的第 15 百分位设定停推线，当月实际删单比例可变。原概率取盈利概率除以一减走水概率。S1 只校正截距，S2 加评分、水位、边界概率、早临同向、同线及评分差等，S3 再加偏移、裁判、赛程。S1–S3 用原去走概率作逻辑回归偏置，固定 L2 惩罚。S4 按每单 1u 拟合实际港水净收益。",
            "- S2 低于五成、S4 预期负值为绝对门槛。A8 为第一阶段近 30 场，A8+ 表示两者同时拦截才停推。组合为事后探索。开发季按销售周重抽 5,000 次，未校正多重比较。",
            "",
            "## 二次预测误差",
            "",
            "仅比较可预测且非走水的原单。Brier 越小越好。S4 预测的是收益，不参与概率比较。",
            "",
        ]
    )
    z = f[f["原分"].notna() & f.unit.ne(0)]
    rows = []
    for s, q in [("开发合计", dev(z)), *z.groupby("season")]:
        loss = q[NAMES[1:5]].sub(q.unit.gt(0).astype(float), axis=0).pow(2)
        for k in loss:
            rows.append(
                [
                    s,
                    k,
                    len(q),
                    round(loss[k].mean(), 6),
                    *difference(q, (loss[k] - loss["原概率"]).to_numpy()),
                ]
            )
    table("赛季|模型|非走单|Brier|相对原概率|95% 下限|上限", rows)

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
    out.extend(["## 完整开发季与开放参考", ""])
    matrix = []
    for name, t in groups.items():
        matrix.append(
            [
                name,
                *c._metrics_full(dev(t), len(weeks), "stake_prod").values(),
                detail(cur(t))[5],
            ]
        )
    for i in [1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]:
        best = (min if i in [7, 9, 11, 12] else max)(row[i] for row in matrix)
        for row in matrix:
            if row[i] == best:
                row[i] = f"**{best}**"
    table(
        "方案 / 版本|注数|周均单数|球 / 角 / 牌占比|不败率|去走胜率|纯 unit|纯 unit 回撤|实水 PnL|实水回撤|实际 ROI|最长连黑单|最长连亏日|2026-27 纯 unit",
        matrix,
    )
    out.extend(
        [
            "同量对照逐月保留同样多的原评分最高单，仅用于事后公平比较。胜率差相对未删单的 V3.3，单位为百分点。",
            "",
        ]
    )
    rows = []
    for name, t in groups.items():
        a = dev(t)
        removed = dev(f)[~dev(f).match_id.isin(a.match_id)]
        top = same_volume(dev(f), a)
        lo, hi = np.percentile(rate_ci(a, weeks, draws) - baseline, [2.5, 97.5])
        rows.append(
            [
                name,
                *detail(removed)[:4],
                detail(a)[4],
                detail(top)[4],
                detail(top)[7],
                round(lo, 2),
                round(hi, 2),
            ]
        )
    table("移除|单|红|黑|走|保留胜率 %|同量胜率 %|同量盈利|95% 下限|上限", rows)
    for s, g in sorted(games.groupby("season"), reverse=True):
        out.extend([f"## {s} · {len(g)} 场", ""])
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
    for label, fn in [("开发", dev), ("开放", cur)]:
        out.extend(
            ["<details><summary>" + label + " · 品类、1u 及早临对照</summary>", ""]
        )
        rows = []
        for name, t in groups.items():
            for k, j in fn(t).groupby("mcat"):
                rows.append(
                    [
                        name,
                        k,
                        round(100 * len(j) / len(fn(t)), 2),
                        round(len(j) / fn(games).sales_week.nunique(), 2),
                        *detail(j),
                    ]
                )
        table("方案|类别|占比 %|周均|" + cols, rows)
        table(
            "均注 1u|" + cols,
            [[k, *detail(fn(t).assign(stake_prod=1.0))] for k, t in groups.items()],
        )
        a, e = fn(f), fn(ep)
        table(
            "原轨道|" + cols,
            [
                [label, *detail(j)]
                for label, j in [
                    ("早盘 1u", e),
                    ("临场", a),
                    ("同玩法同向", a[a.agreed]),
                    ("早有临无", e[~e.match_id.isin(a.match_id)]),
                    ("临场新增", a[~a.match_id.isin(e.match_id)]),
                    *a.groupby("price_origin"),
                ]
            ],
        )
        out.extend(["</details>", ""])
    out.extend(
        [
            "## 复现",
            "",
            "先按第一阶段生成本地底表，执行 `python -B -u second_pass.py`。不依赖临时目录，不改生产模型或主库。",
            "",
        ]
    )
    (HERE / "second_pass.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    s = perf_counter()
    print("[0/3] 读取并冻结历史，预计 16 秒", flush=True)
    v, e, a = prepare_data()
    t = perf_counter()
    print(f"[1/3] 历史准备 {t - s:.1f}s，预计余 6 秒", flush=True)
    f = replay(v)
    f["a8"] = f.match_id.isin(a.match_id)
    assert f["原分"].count() == 930
    u = perf_counter()
    print(f"[2/3] 逐月预测 {u - t:.1f}s，预计余 5 秒", flush=True)
    report(f, e)
    print(
        f"[3/3] 报告 {perf_counter() - u:.1f}s，累计 {perf_counter() - s:.1f}s，剩余 0 秒",
        flush=True,
    )

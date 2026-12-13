"""V3.4 第三阶段。离线按月拟合，输入为第一阶段已核对的底表。"""

from time import perf_counter
import numpy as np
import pandas as pd
from scipy.stats import poisson
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from evaluate import HERE, KEY, REF, history

MODELS = [
    "V3.3",
    "M0 原特征",
    "M1 加环境",
    "M2 加交互",
    "M3 分方向",
    "M4 盘口",
    "M5 盘口加原分",
    "M6 再加环境",
]
CONTROLS = ["C0 同池原分", "C1 同池加盘口", "C2 M5去盘口"]


def price(line, mu):
    # settlement 与水位反解共享同一条连续等效线。相差 0.25 的唯一半结算态不属于全赢或全输。
    win = poisson.sf(np.floor(line + 0.25), mu)
    loss = poisson.cdf(np.ceil(line - 0.25) - 1, mu)
    return win / (win + loss)


def features():
    from prepare import c
    from model.core.feature_sets import V3_3_LIVE_CLEAN_CORE

    b = pd.concat(
        [
            pd.read_parquet(HERE / name)
            for name in ["prior.parquet", "environment.parquet"]
        ],
        ignore_index=True,
    )
    h = history(b, (30,))[30]
    cols = list(V3_3_LIVE_CLEAN_CORE)
    raw = pd.read_parquet(
        c.LIVE_DS,
        columns=[*KEY, *cols],
        filters=[("side_tag", "=", "over")],
        use_threads=False,
    )
    raw.match_id = raw.match_id.astype("int64")
    v = (
        h[h.season.ne("2022-23")]
        .drop(columns=cols, errors="ignore")
        .merge(raw, on=KEY, validate="1:1")
    )
    assert len(v) == 29687
    v.loc[v.mcat.ne("goal"), "luck_overperf"] = 0.0
    v["market_t"] = price(v.line, v.eff_line)
    v["odds_logit"] = logit(v.market_t)
    v["score_z"] = v.score_raw_odd
    # 未积累到历史门槛时按零变化处理；尺度与交互只由当时已知的赛前信息构造。
    v["ref_change"] = v.strict.where(v.mcat.eq("card"), 0)
    v["load7"] = v.busy.where(v.mcat.eq("corner"), 0)
    env = ["d_gap", "d_eff_line", "bias", "ref_change", "load7"]
    v[env] = v[env].fillna(0)
    v["ref_gap"] = v.ref_change * v.d_gap
    v["load_gap"] = v.load7 * v.d_gap
    v["load_shift"] = v.load7 * v.state_adj_corner_shift
    v["ref_market"] = v.ref_change * v.ref_mkt_unit
    mix = ["ref_gap", "load_gap", "load_shift", "ref_market"]
    flags = pd.get_dummies(v.market_key, prefix="mk", dtype=float)
    v = pd.concat([v, flags], axis=1)
    return v, cols + list(flags) + ["odds_logit"], env, mix


def prefix(v, wid):
    val = v.window_id.eq(wid)
    cutoff = v.loc[val, "decision_as_of_utc"].min()
    train = (v.ready_at <= cutoff) & (v.decision_as_of_utc < cutoff) & ~val
    return train, val


def predict(v, cols, env, mix, wid):
    # 使用全部历史前缀，包含最初 H0+F2 还在冷启动的原始特征。
    from model.core.canonical_center import CanonicalPrefixCenterer

    train, val = prefix(v, wid)
    assert not set(v.loc[train, "match_id"]).intersection(v.loc[val, "match_id"])
    rows = v.loc[train | val].copy()
    center = CanonicalPrefixCenterer().fit(v.loc[train])
    rows = center.transform(rows)
    train = train.loc[rows.index].to_numpy()
    u = rows.unit.to_numpy()
    use = rows[cols + env + mix + ["score_z", "foul_supply_demand_edge"]].fillna(0.0)
    scale = StandardScaler().fit(use.loc[train])
    X = scale.transform(use).clip(-6, 6)

    # 限定同一正则强度，按原始时间顺序拟合；分类器不看本月结算。
    def fit(names, target, mask):
        a = X[:, use.columns.get_indexer(names)]
        model = LogisticRegression(C=0.01, max_iter=200).fit(a[mask], target[mask])
        return model.predict_proba(a[~train])[:, 1]

    def shared(names):
        return fit(names, u == 1, train & (np.abs(u) == 1))

    t = v.loc[val].copy()
    t[MODELS[0]] = t.t
    for i, names in [(1, cols), (2, cols + env), (3, cols + env + mix)]:
        t[MODELS[i]] = shared(names)
    # 两个全赢事件分别建模，含边界行作为负样本，随后归一为非边界条件概率。
    over = fit(cols + env + mix, u == 1, train)
    under = fit(cols + env + mix, u == -1, train)
    t[MODELS[4]] = over / (over + under)
    t[MODELS[5]] = t.market_t
    # 不使用原模型的当月结果，分数为此前按月留出的预测。
    bridge = ["odds_logit", "score_z", "foul_supply_demand_edge"]
    t[MODELS[6]] = shared(bridge)
    t[MODELS[7]] = shared(bridge + env + mix)
    assert np.isfinite(t[MODELS].to_numpy()).all()
    return t


def difference(b, values):
    # 同场多玩法相关，按销售周整组抽样，计入大小不同的周。
    z = (
        pd.DataFrame({"week": b.sales_week, "delta": values})
        .groupby("week")
        .delta.agg(["sum", "size"])
        .to_numpy()
    )
    ids = np.random.default_rng(3403).integers(len(z), size=(5000, len(z)))
    totals = z[ids].sum(axis=1)
    return [
        round(a, 6)
        for a in [
            values.mean(),
            *np.percentile(totals[:, 0] / totals[:, 1], [2.5, 97.5]),
        ]
    ]


def report(raw):
    from prepare import c, early

    p = pd.read_parquet(HERE / "selected.parquet")
    games = pd.read_parquet(HERE / "games.parquet")
    ep = early()
    v = controls(raw)
    groups = filter_picks(p, v)
    names = MODELS + CONTROLS
    dev = lambda t: t[t.season.ne(REF)]
    cur = lambda t: t[t.season.eq(REF)]
    weeks = dev(games).sales_week.nunique()
    v["selected"] = pd.MultiIndex.from_frame(v[KEY]).isin(
        pd.MultiIndex.from_frame(p[KEY])
    )
    out = [
        "# V3.4 第三阶段 · 方向预测与盘口信息",
        "",
        "2026-12-13 · 保留生产 V3.3 C1，不替换概率头。M5 的整体概率误差降低，但原入选单未稳定改善。单独训练大小方向、加入环境交互都没有带来稳定增益。",
        "",
        "## 设计",
        "",
        "- 复用[第一阶段底表](report.md)，按月重拟合轻量逻辑回归，固定正则 C=0.01。训练只用决策早于该月首个决策且标签已可用的历史行。销售日北京时间 12:00 冻结环境。前四轮停推，早盘 19:00，临场 T−20。复用已留出的双种子分数，未重新训练生产六族模型。",
        "- 只评估全场进球、全场角球、客队全场角球、全场牌和主客队全场牌，同场同玩法只留大侧。36 个原始月窗有 32 个满足轮次条件，排除两个概率冷启动窗后剩 30 窗。2022–23 只作环境参照。2026–27 截至 12 月 3 日已查看，未加入 12 月 5–12 日线上实单。",
        "- 固定 V3.3 的边界概率 r，估计排除走水和半赢半输后的全赢条件概率。全赢、边界、全输三状态 Brier 及负对数损失越小越好。M4 从现有双泊松等效线计算非边界胜率。只动概率层，底层报价推算不变。",
        "- M0 用 54 个 V3.3 临场核心特征、玩法标识及盘口条件胜率，训练前缀中心化。M1 加入同联赛同玩法近 30 场均线变化、实际减盘口的变化、预测残差、裁判与赛程指标。M2 再加裁判与偏差、负荷与角球等交互。M3 用相同输入分开拟合大、小全赢事件再归一。缺历史按零变化处理。",
        "- M5 使用盘口条件胜率的对数几率、原始奇对称评分和犯规供需差。M6 在 M5 上加入环境与交互。C2 对照只删除 M5 的盘口项。C0 和 C1 均额外保留球角牌类别，两者仅相差盘口项。M5 与生产还存在训练池和正则差异，归因请看配对对照。",
        "- 策略对照固定原选单、仓位和水位，只有原本 EV 非负、重估后转负才移除，均无新增或反买。未覆盖的早期冷启动、让盘、半场等保留原单。推算水位收益为模拟值，缺完整 6 小时逆势撤单快照。",
        "",
    ]

    def table(header, rows):
        out.extend(["|" + header + "|", "|" + "---|" * len(header.split("|"))])
        for row in rows:
            assert len(row) == len(header.split("|"))
            out.append("|" + "|".join(map(str, row)) + "|")
        out.append("")

    out.extend(["## 方向概率误差", ""])
    for title, t in [("全部候选", v), ("原单覆盖", v[v.selected])]:
        rows = []
        for s, g in [("开发合计", dev(t)), *t.groupby("season")]:
            br, ll = loss(g)
            rows.extend(
                [
                    [
                        s,
                        k,
                        len(g),
                        g.match_id.nunique(),
                        round(br[:, i].mean(), 6),
                        round(ll[:, i].mean(), 6),
                    ]
                    for i, k in enumerate(names)
                ]
            )
        table(title + "|模型|候选|场|Brier|负对数损失", rows)
    out.extend(
        [
            "## 开发季配对复核",
            "",
            "按销售周配对重抽 5,000 次。负值表示前一个方案更好。未校正多次比较。原单覆盖只看可匹配概率的原推荐。",
            "",
        ]
    )
    rows = []
    for title, t in [
        ("全部", dev(v)),
        ("原单覆盖", dev(v[v.selected])),
        *dev(v).groupby("mcat"),
    ]:
        br, ll = loss(t)
        for i, j in [(2, 1), (3, 2), (4, 3), (6, 0), (6, 10), (7, 6), (9, 8)]:
            rows.append(
                [
                    title,
                    names[i] + " − " + names[j],
                    len(t),
                    *difference(t, br[:, i] - br[:, j]),
                    round((ll[:, i] - ll[:, j]).mean(), 6),
                ]
            )
    table("范围|对照|行|Brier 差|95% 下限|上限|损失差", rows)
    out.extend(
        [
            "## M5 改善集中在哪里",
            "",
            "按大侧绝对评分分组，仅作误差诊断。实际入选还要通过水位、玩法和同场竞争，不等同于评分过线。下表为开发季 M5 减 V3.3，负数表示改善。",
            "",
        ]
    )
    d = dev(v).copy()
    br, ll = loss(d)
    d["delta"] = br[:, 6] - br[:, 0]
    d["delta_ll"] = ll[:, 6] - ll[:, 0]
    band = pd.cut(d.score.abs(), [0, 1, 1.4, 1.8, np.inf], right=False)
    table(
        "绝对评分|候选|Brier 差|95% 下限|上限|损失差",
        [
            [
                str(k),
                len(t),
                *difference(t, t.delta.to_numpy()),
                round(t.delta_ll.mean(), 6),
            ]
            for k, t in d.groupby(band, observed=True)
        ],
    )
    table(
        "玩法|盘口小数部分|候选|Brier 差|损失差",
        [
            [key, frac, len(t), round(t.delta.mean(), 6), round(t.delta_ll.mean(), 6)]
            for (key, frac), t in d.groupby(["market_key", d.line.mod(1)])
        ],
    )
    rem = p[~p.match_id.isin(groups[MODELS[6]].match_id)]
    table(
        "M5 移除日期|场次 ID|玩法|方向|盘口|原结算",
        rem.sort_values("kickoff_utc")[
            ["sales_day", "match_id", "market_key", "side_tag", "line", "unit"]
        ].values.tolist(),
    )
    out.extend(["## 原单过滤 · 三个完整开发季", ""])
    matrix = []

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
    for name, t in groups.items():
        matrix.append(
            [
                name,
                *c._metrics_full(dev(t), weeks, "stake_prod").values(),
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
    for label, fn in [("开发", dev), ("开放", cur)]:
        rows = []
        for name, t in groups.items():
            a = fn(t)
            removed = fn(p)[~fn(p).match_id.isin(a.match_id)]
            top = pd.concat(
                [
                    g.nlargest(int(a.season.eq(s).sum()), "score")
                    for s, g in fn(p).groupby("season")
                ]
            )
            rows.append(
                [
                    name,
                    *detail(removed)[:4],
                    detail(a)[4],
                    detail(top)[4],
                    detail(top)[7],
                ]
            )
        table(
            label
            + "移除|单|红|黑|走|保留胜率 %|同季同量原分 Top-K 胜率 %|Top-K 模拟盈利",
            rows,
        )
        out.extend(["<details><summary>" + label + " · 分品类及早临</summary>", ""])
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
        a, e = fn(p), fn(ep)
        same = (a.pair_id.astype(str) + "|" + a.side_tag).isin(
            e.pair_id.astype(str) + "|" + e.side_tag
        )
        table(
            "原轨道|" + cols,
            [
                [label, *detail(j)]
                for label, j in [
                    ("早盘 1u", e),
                    ("临场", a),
                    ("同玩法同向", a[same]),
                    ("早有临无", e[~e.match_id.isin(a.match_id)]),
                    ("临场新增", a[~a.match_id.isin(e.match_id)]),
                    *a.groupby("price_origin"),
                ]
            ],
        )
        out.extend(["</details>", ""])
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
    out.extend(
        [
            "## 复现",
            "",
            "先运行第一阶段 prepare.py，再执行 `python -B -u direction.py`。同批预测改汇总可用 `python -B -u -c \"import direction as d; d.report(d.pd.read_parquet(d.HERE/'directions.parquet'))\"`。生产输入、训练配方或历史更新后须重建。",
            "",
        ]
    )
    (HERE / "direction.md").write_text("\n".join(out), encoding="utf-8")


def loss(v):
    # 所有对照固定同一 r，三状态概率向量按全赢、边界、全输排序。
    t = v[[k for k in MODELS + CONTROLS if k in v]].to_numpy()
    r = v.r.to_numpy()[:, None]
    q = np.stack([(1 - r) * t, np.broadcast_to(r, t.shape), (1 - r) * (1 - t)], axis=-1)
    y = np.column_stack([v.unit.eq(1), v.unit.abs().lt(1), v.unit.eq(-1)])[:, None, :]
    assert np.allclose(q.sum(axis=2), 1) and (q >= 0).all()
    return ((q - y) ** 2).sum(axis=2), -np.log((q * y).sum(axis=2).clip(1e-12))


def filter_picks(p, v):
    # 冻结原门槛与原仓位，候选只移除原 EV 非负、重估后转负的单；未覆盖行保持不变。
    models = [k for k in MODELS + CONTROLS if k in v]
    f = p.merge(v[KEY + models], how="left", on=KEY, validate="1:1")
    results = {}
    for name in models:
        t = f[name].where(f.side_tag.eq("over"), 1 - f[name])
        adj = f.ev + (1 + f.hk_odds) * (1 - f.r) * (t - f.t)
        if name == MODELS[0]:
            ok = f[name].notna()
            assert np.allclose(f.t[ok], t[ok], atol=1e-7)
            adj = f.ev
        results[name] = f[~(f.ev.ge(0) & adj.lt(0))]
    return results


def train_all():
    start = last = perf_counter()
    print("[0/31] 读取底表，预计 40 秒", flush=True)
    v, c, e, m = features()
    windows = sorted(v.loc[v.t.notna(), "window_id"].unique())
    assert len(windows) == 30
    parts = []
    for i, w in enumerate(windows, 1):
        now = perf_counter()
        print(
            f"[{i}/31] 准备 {w} 上步 {now - last:.1f}s 预计余 {(31 - i) * 0.8:.0f}s",
            flush=True,
        )
        last = now
        t = predict(v, c, e, m, w)
        parts.append(
            t[
                KEY
                + [
                    "unit",
                    "season",
                    "mcat",
                    "sales_week",
                    "window_id",
                    "r",
                    "t",
                    "score",
                    "hk_odds",
                    "side_tag",
                    "c",
                ]
                + MODELS
            ]
        )
    b = pd.concat(parts, ignore_index=True)
    assert len(b) == v.t.notna().sum() and not b.duplicated(KEY).any()
    b.to_parquet(HERE / "directions.parquet", index=False)
    print(
        f"[31/31] 训练结束 上步 {perf_counter() - last:.1f}s 总计 {perf_counter() - start:.1f}s 预计余 0s",
        flush=True,
    )
    return b


def controls(b):
    # 相同历史池与相同训练参数，仅切换盘口特征。复用已落盘预测，不重复训练 M0–M6。
    h = pd.read_parquet(HERE / "environment.parquet")
    h["odds_logit"] = logit(price(h.line, h.eff_line))
    flags = pd.get_dummies(h.mcat, dtype=float)
    raw = h[["score_raw_odd", "foul_supply_demand_edge"]].fillna(0.0)
    use = pd.concat([raw, flags, h.odds_logit], axis=1)
    for w in sorted(b.window_id.unique()):
        tr, va = prefix(h, w)
        X = StandardScaler().fit(use[tr]).transform(use).clip(-6, 6)
        train = tr & h.unit.abs().eq(1)
        for name, sl in zip(CONTROLS, [slice(None, -1), slice(None), slice(0, 2)]):
            fit = LogisticRegression(C=0.01, max_iter=200).fit(
                X[train, sl], h.unit[train].gt(0)
            )
            h.loc[va, name] = fit.predict_proba(X[va, sl])[:, 1]
    t = b.merge(h[KEY + CONTROLS], on=KEY, validate="1:1")
    assert len(t) == len(b) and t[CONTROLS].notna().all().all()
    return t


if __name__ == "__main__":
    predictions = train_all()
    print("[0/1] 汇总与配对复核，预计 12 秒", flush=True)
    start = perf_counter()
    report(predictions)
    print(f"[1/1] 报告完成 {perf_counter() - start:.1f}s，剩余 0 秒", flush=True)

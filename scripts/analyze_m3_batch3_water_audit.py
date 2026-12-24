"""M3 Batch 3 A01/A02：只读已签名 Dev OOF 与冻结底表。"""
from __future__ import annotations

import json
from dataclasses import replace
import os
from pathlib import Path
import sys
from time import perf_counter

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/m3_batch3_audit"
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from model.core.selector import SelectorPolicy
from model.features.water_lines import team_line_and_hk
from products.policy import select_big5_picks
from products.settlement import settlement_pnl
from scripts import analyze_m3_zero_retrain_b2 as b2
from scripts import eval_m3_batch_contract as ev

OOF = ROOT / "artifacts/m3_night_batch_v1"
DEV = ROOT / "output/v4/kaggle_research_pack"
KEY = ["match_id", "market_key", "side_tag", "line"]
MODELS = ("C1", "T02_UNIT", "T03_EV_unit", "UNIT_BLEND")
LABELS = dict(zip(MODELS, ("UNB (C1)", "UNIT (T02)", "5STATE EV_unit", "UNIT_BLEND")))
LANE_LABELS = {"big5_early": "Early", "big5_live": "Live"}
THRESHOLDS = (.50, .60, .65, .70, .75, .76, .80)
FLOORS = (0., .60, .65, .70, .75, .76, .80, .85)
EDGES = (-np.inf, *THRESHOLDS, .90, 1., 1.10, 1.30, np.inf)
BIN_LABELS = ["<0.50", *[f"[{a:.2f},{b:.2f})" for a, b in zip(EDGES[1:-2], EDGES[2:-1])], "≥1.30"]
PERCENTILES = (1, 5, 10, 25, 50, 75, 90, 95, 99)
STATES = dict(zip(ev.STATES, ("loss", "half_loss", "push", "half_win", "win")))
DIMENSIONS = ("mcat", "market_key", "is_half", "pool_tag", "is_star", "price_origin", "line_type", "season")
METRICS = {"rows": "推荐数", "units": "累计纯 Unit", "unit_per_pick": "每手纯 Unit",
           "water_pnl": "实水收益", "unit_max_daily_drawdown": "销售日纯 Unit 最大回撤"}


def ratio(n, d):
    return n / d if d else None


def water_bins(values, edges=EDGES):
    """有限水位逐一进入左闭右开的区间；非法水单独由审计入口报告或拦截。"""
    if not np.isfinite(values).all():
        raise ValueError("分箱输入须为有限水位")
    return np.searchsorted(edges, values, side="right") - 1


def water_summary(rows, probs=(10, 50, 90), thresholds=(.76, .70)):
    h = rows.hk_odds.to_numpy(dtype=np.float64)
    valid = h[np.isfinite(h)]
    return {
        "rows": len(rows), "matches": int(rows.match_id.nunique()),
        "mean": float(valid.mean()) if len(valid) else None,
        "quantiles": {f"P{p}": float(v) for p, v in zip(probs, np.percentile(valid, probs))} if len(valid) else {},
        "below": {f"{t:.2f}": {"n": int((h < t).sum()), "share": ratio(int((h < t).sum()), len(h))}
                  for t in thresholds},
    }


def histogram(rows):
    n = np.bincount(water_bins(rows.hk_odds), minlength=len(BIN_LABELS))
    assert n.sum() == len(rows)
    return [{"bin": label, "n": int(k), "share": ratio(int(k), len(rows))}
            for label, k in zip(BIN_LABELS, n)]


def distribution(rows):
    # CDF 保留每个实际不同报价，使图中 0.76 的右连续累积值可直接复核。
    x, count = np.unique(rows.hk_odds, return_counts=True)
    return {"hk": x.tolist(), "cdf": (count.cumsum() / len(rows)).tolist(),
            "rows": len(rows), "matches": int(rows.match_id.nunique())}


def basics(rows):
    h = rows.hk_odds
    counts = h.round(4).value_counts().rename_axis("hk").reset_index(name="n")
    counts = counts.sort_values(["n", "hk"], ascending=[False, True]).head(20)
    central = h.ge(.70) & h.lt(1.)
    fine_edges = np.arange(70, 101, 2) / 100
    fine = np.histogram(h[central], fine_edges)[0]
    return {
        **water_summary(rows, PERCENTILES, THRESHOLDS),
        "min": h.min(), "max": h.max(), "std_population": h.std(ddof=0),
        "invalid": {"nonpositive": int(h.le(0).sum()), "negative": int(h.lt(0).sum()),
                    "nan": int(h.isna().sum()), "inf": int(np.isinf(h).sum())},
        "most_frequent_hk_rounded_4dp": counts.assign(share=counts.n / len(rows)).to_dict("records"),
        "fixed_bins": histogram(rows),
        "central_share": float(central.mean()),
        "fine_bins_if_central_majority": [
            {"bin": f"[{a:.2f},{b:.2f})", "n": int(n), "share_of_l0": int(n) / len(rows)}
            for a, b, n in zip(fine_edges[:-1], fine_edges[1:], fine)
        ] if central.mean() >= .5 else [],
        "cdf_at_076": float(h.le(.76).mean()),
    }


def rank_rows(rows, score):
    return rows.sort_values([score, *KEY], ascending=[False, True, True, True, True], kind="stable")


def equal_count(before, after, score, budget=None):
    n = min(len(before), len(after), budget if budget is not None else len(before))
    return tuple(rank_rows(r, score).head(n) for r in (before, after))


def causal_work(rows, z, cfg):
    # 标尺缺任何一行时整场退出；扣罚在完整可评分批次上做一次，之后只改变水门。
    usable = z.notna().groupby(rows.match_id).transform("all")
    work = rows.loc[usable].assign(score=z[usable], round_no=rows.loc[usable, "season_round"])
    batch = work.assign(mcat=list(zip(work.decision_at, work.mcat)))
    return work.assign(score_policy=ev.apply_zpen(batch, "score", cfg.zpen_gamma).score)


def selection_stages(work, cfg, runner, floor):
    cfg = replace(cfg, min_hk=floor)
    return runner(work, score_col="score_policy", config=cfg)


def l3_candidates(stages, cfg, lane):
    # 用同一 selector 门槛，放宽同场上限来保留所有达标盘口。正式推荐另取单场首选。
    eligible = stages["eligible"]
    cap = int(eligible.groupby("match_id").size().max()) if len(eligible) else 1
    policy = SelectorPolicy(regular_threshold=cfg.threshold, watchlist=cfg.watchlist_markets, match_cap=cap)
    passed, _, _ = select_big5_picks(eligible, score_col="score_policy", policy=policy,
                                    away_corner_floor=cfg.away_corner_floor if lane == "big5_live" else None,
                                    prepared=True)
    return passed


def key_index(rows):
    index = pd.MultiIndex.from_frame(rows[KEY])
    if not index.is_unique or not rows.match_id.is_unique or rows.match_id.dtype != np.dtype("int64"):
        raise ValueError("推荐须为唯一完整键、每场一手及 int64 比赛 ID")
    return index


def classify(before, after, *, uncapped_after=None):
    """五类账本各自保留前后两侧，且每侧完整键各出现一次。"""
    ai, bi = key_index(before), key_index(after)
    ka, kb = ai.isin(bi), bi.isin(ai)
    a, b = before.loc[~ka], after.loc[~kb]
    same = a.match_id[a.match_id.isin(b.match_id)]
    sa, sb = a.match_id.isin(same), b.match_id.isin(same)
    groups = {"common_kept": (before.loc[ka], after.loc[kb]),
              "same_fixture_replaced": (a.loc[sa], b.loc[sb])}
    a, b = a.loc[~sa], b.loc[~sb]
    pairs = []
    if uncapped_after is not None:
        # 用放开日限的无水门账本重排。同日新增必须在原场当前首选之前，
        # 且原场在无水门的实际日限选单中缺席，才计为占额挤出。
        order = b2.capped(uncapped_after, len(uncapped_after), True)
        rank = {mid: i for i, mid in enumerate(order.match_id)}
        for day, dropped in a.loc[a.match_id.isin(order.match_id)].groupby("sales_day", sort=True):
            entered = sorted(b.loc[b.sales_day.eq(day), "match_id"], key=rank.__getitem__)
            lost = sorted(dropped.match_id, key=rank.__getitem__)
            for old, new in zip(lost, entered):
                if rank[new] < rank[old]:
                    pairs.append((old, new))
    oa = a.match_id.isin([old for old, _ in pairs])
    ob = b.match_id.isin([new for _, new in pairs])
    groups.update(cap_displaced=(a.loc[oa], b.loc[ob]),
                  net_added=(a.iloc[:0], b.loc[~ob]), net_removed=(a.loc[~oa], b.iloc[:0]))
    for side, expected in enumerate((ai, bi)):
        actual = key_index(pd.concat([pair[side] for pair in groups.values()]))
        if len(actual) != len(expected) or not actual.isin(expected).all():
            raise ValueError("五类归因完整键未闭合")
    return groups, pairs


def attribution_detail(rows):
    return {
        **ev.ledger(rows), "mean_hk": rows.hk_odds.mean(),
        "below_076_share": ratio(int(rows.hk_odds.lt(.76).sum()), len(rows)),
        "unit_per_pick": rows.unit.mean(), "mcat": rows.mcat.value_counts().to_dict(),
        "settlement": {label: int(rows.unit.eq(state).sum()) for state, label in STATES.items()},
        "keys": rows[KEY].to_dict("records"),
    }


def paired_ci(before, after, opportunity):
    n = len(before)
    if len(after) != n:
        raise ValueError("同量 CI 的两侧必须等量")
    if not n:
        return {}
    day = opportunity.drop_duplicates("match_id").set_index("match_id").sales_day
    a, b = (r.set_index("match_id") for r in (before, after))
    result = {}
    for col in ("unit", "_pnl"):
        # 先把共同机会的零填充贡献汇总至销售日。每个抽样固定重抽相同日数，
        # 公共 bootstrap 返回日均值，按日数/N 换算为固定共同单量的每手增益。
        daily = [r[col].reindex(day.index, fill_value=0).groupby(day, sort=True).sum() for r in (a, b)]
        daily = [v * len(v) / n for v in daily]
        result[col] = ev.paired_block_bootstrap(daily[0].index, *daily, n_resamples=2000, seed=42)
    return {"per_pick_fixed_n": result, "n": n, "opportunity_matches": len(day), "sales_days": day.nunique()}


def compare(before, after, *, uncapped_after=None, opportunity=None):
    groups, pairs = classify(before, after, uncapped_after=uncapped_after)
    a, b = b2.stats(before), b2.stats(after)
    n0, n1 = len(before), len(after)
    m0, m1 = a["unit_per_pick"], b["unit_per_pick"]
    # 基线有单时用原每手均值估算容量贡献；余量来自无水门后的每手变化。
    capacity = (n1 - n0) * m0 if n0 else None
    delta = b["units"] - a["units"]
    categories = {}
    for label, (left, right) in groups.items():
        categories[label] = {
            "before": attribution_detail(left), "after": attribution_detail(right),
            "unit_delta": float(right.unit.sum() - left.unit.sum()),
            "water_delta": float(right._pnl.sum() - left._pnl.sum()),
        }
    assert np.isclose(sum(v["unit_delta"] for v in categories.values()), delta)
    assert np.isclose(sum(v["water_delta"] for v in categories.values()), b["water_pnl"] - a["water_pnl"])
    return {"before": a, "after": b, "delta_n": n1 - n0, "delta_unit": delta,
            "delta_unit_per_pick": m1 - m0 if n0 and n1 else None,
            "capacity_unit": capacity, "quality_unit": delta - capacity if n0 and n1 else None,
            "categories": categories, "cap_displacement_matches": pairs,
            "paired_ci": paired_ci(before, after, opportunity) if opportunity is not None else {}}


def extreme_samples(base, lane, cfg):
    verified = b2.dev_check(DEV, cfg, lane, base)
    path = DEV / cfg["tracks"][lane]["data_file"]
    check = ["season", "hk_odds", "pool_tag", "is_star", "price_origin", "unit", "mcat", "is_half"]
    raw_fields = ["water_edge_eff", "mkt_water_skew", "eff_line", "quote_bookmaker", "quote_timing"]
    optional = ["opp_hk_odds", "exec_hk", "source_bookmaker", "odds_source"]
    schema = set(pq.ParquetFile(path).schema_arrow.names)
    dev = pd.read_parquet(path, columns=[*KEY, *check, *raw_fields, *[c for c in optional if c in schema]])
    ordered = base.sort_values(["hk_odds", *KEY], kind="stable")
    low = ordered.loc[ordered.hk_odds.lt(.60)]
    threshold = .60 if len(low) else .70
    pool = ordered.loc[ordered.hk_odds.lt(threshold)]
    sample_keys = ["pool_tag", "price_origin", "market_key", "side_tag"]
    # 每种报价来源/盘口/方向先取最低的一条，其余最低样本仍由最低 20 表完整覆盖。
    rep = pool.drop_duplicates(sample_keys).head(20) if len(pool) else ordered.head(20)
    sample = pd.concat([ordered.head(20), rep]).drop_duplicates(KEY)
    check_rows = sample[[*KEY, *check]].merge(dev, on=KEY, how="left", validate="one_to_one",
                                             indicator=True, suffixes=("", "_dev"))
    for col in check:
        if not check_rows[col].eq(check_rows[f"{col}_dev"]).all():
            raise ValueError(f"极端水位冻结字段不符 {lane} {col}")
    if not check_rows["_merge"].eq("both").all():
        raise ValueError(f"极端水位冻结候选键缺失 {lane}")
    check_rows["decimal_from_hk"] = 1 + check_rows.hk_odds
    # 只有底表确有对手边报价时才诊断双边隐含概率之和。
    opp = check_rows.get("opp_hk_odds", pd.Series(np.nan, index=check_rows.index))
    opp = opp.where(opp.gt(0))
    check_rows["implied_two_way_sum"] = 1 / (1 + check_rows.hk_odds) + 1 / (1 + opp)
    # 对单队大小球直接复用派生定价器，输入为冻结行保存的连续期望线。
    replay = []
    for row in check_rows.itertuples():
        model_total = (row.pool_tag == "Derived_Star" and row.price_origin == "model_derived"
                       and row.side_tag in ("over", "under") and np.isfinite(row.eff_line))
        line, over, under = team_line_and_hk(row.eff_line, row.mcat, bool(row.is_half)) if model_total else (None, None, None)
        if line is None:
            replay.append((None, None, None))
            continue
        hk = over if row.side_tag == "over" else under
        replay.append((float(line), hk, float(line) == row.line and abs(hk - row.hk_odds) <= 1e-9))
    check_rows[["theoretical_line_replayed", "theoretical_hk_replayed", "theoretical_exact_match"]] = pd.DataFrame(
        replay, index=check_rows.index)
    check_rows["lowest20"] = pd.MultiIndex.from_frame(check_rows[KEY]).isin(pd.MultiIndex.from_frame(ordered.head(20)[KEY]))
    check_rows["representative"] = pd.MultiIndex.from_frame(check_rows[KEY]).isin(pd.MultiIndex.from_frame(rep[KEY]))
    summary = {
        "lowest20_by_origin": check_rows.loc[check_rows.lowest20, "price_origin"].value_counts().to_dict(),
        "below_060_by_origin": low.price_origin.value_counts().to_dict(),
        "below_060_by_pool": low.pool_tag.value_counts().to_dict(),
        "below_060_by_market": low.market_key.value_counts().to_dict(),
        "matched_samples": len(check_rows),
        "paired_quote_samples": int(check_rows.implied_two_way_sum.notna().sum()),
        "paired_quote_sum_min": check_rows.implied_two_way_sum.min(),
        "paired_quote_sum_max": check_rows.implied_two_way_sum.max(),
        "theoretical_replayed": int(check_rows.theoretical_exact_match.notna().sum()),
        "theoretical_exact": int(check_rows.theoretical_exact_match.eq(True).sum()),
        "lowest20_theoretical_exact": int(check_rows.loc[check_rows.lowest20, "theoretical_exact_match"].eq(True).sum()),
        "optional_frozen_columns_absent": [c for c in optional if c not in schema],
    }
    return {**verified, **summary, "below_060_n": len(low), "below_070_n": int(ordered.hk_odds.lt(.70).sum()),
            "representative_below": threshold if len(pool) else None,
            "samples": check_rows.drop(columns=["_merge", *[f"{c}_dev" for c in check]]).to_dict("records")}


def split_ledger(rows):
    return {dim: {str(key): {**water_summary(group), **ev.ledger(group),
                             "unit_per_pick": group.unit.mean(), "small_sample": len(group) < 30}
                  for key, group in rows.groupby(dim, observed=True, sort=True, dropna=False)}
            for dim in DIMENSIONS}


def bin_performance(rows):
    codes = water_bins(rows.hk_odds)
    return [{"bin": label, **ev.ledger(part), "unit_per_pick": part.unit.mean()}
            for code, label in enumerate(BIN_LABELS) for part in [rows.loc[codes == code]]]


def audit_lane(base, scores, lane, watch, tick):
    cls, runner = ((ev.Big5EarlyPolicy, ev.run_big5_early_policy) if lane == "big5_early"
                   else (ev.Big5LivePolicy, ev.run_big5_live_policy))
    cfg = cls(min_hk=0., watchlist_markets=watch)
    scores = {**scores, "UNIT_BLEND": .5 * (scores["T02_UNIT"] + scores["T03_EV_unit"])}
    base = base.assign(line_type=b2.line_bins(base.line), _pnl=settlement_pnl(base.unit, base.hk_odds))
    # L1 只关心政策 eligible，因此用可用的占位评分。实际因果结果只读成熟历史 z。
    l1 = runner(base.assign(score_policy=0., round_no=base.season_round, market=base.market_name),
                score_col="score_policy", config=cfg)["eligible"]
    distribution_stats = basics(base)
    bin_edges = np.r_[0., np.round(np.arange(.02, 1.52, .02), 2)]
    base_counts, _ = np.histogram(base.hk_odds, bins=bin_edges)
    plots = {
        "histogram": {"edges": bin_edges.tolist(), "counts": base_counts.tolist(),
                      "outside_right": int(base.hk_odds.gt(bin_edges[-1]).sum()),
                      "rows": len(base), "matches": int(base.match_id.nunique())},
        "cdf": {**distribution(base), "quantiles": distribution_stats["quantiles"],
                "cdf_at_076": distribution_stats["cdf_at_076"]},
        "mcat": {k: distribution(g) for k, g in base.groupby("mcat", observed=True)},
        "top25": {}, "bin_performance": {}, "floor_sensitivity": {},
    }
    audit = {"basics": distribution_stats, "funnel": {}, "splits": {"L0": split_ledger(base)},
             "charts": plots}
    gains = {}
    for model in (*MODELS, "T03_EV_water"):
        scored = base.assign(raw_score=scores[model])
        top = ev.picks(scored)
        audit["splits"][model] = {"same_budget_top25": split_ledger(top)}
        if model == "T03_EV_water":
            tick(f"{lane} {model} 分层")
            continue
        plots["top25"][model] = distribution(top)
        z, warmup = ev.standardized_scores(scored, "UNB" if model == "C1" else "UNIT")
        # selector 依赖原始中文玩法名用于观察名单与临场客角门槛。
        work = causal_work(scored.assign(market=scored.market_name), z, cfg)
        tables, sensitivity, seen = {}, {}, {}
        for floor in FLOORS:
            stages = selection_stages(work, cfg, runner, floor)
            natural = stages["official"]
            day5, day3 = (b2.capped(natural, cap, True) for cap in (5, 3))
            signature = frozenset(key_index(day5))
            label = f"{floor:.2f}"
            duplicate = seen.get(signature)
            if duplicate is None:
                seen[signature] = label
            sensitivity[label] = {**b2.stats(day5), "unchanged_from": duplicate}
            if floor in (0., .76):
                l3 = l3_candidates(stages, cfg, lane)
                assert key_index(natural).isin(pd.MultiIndex.from_frame(l3[KEY])).all()
                tables[floor] = {"l3": l3, "natural": natural, "cap5": day5, "cap3": day3}
        after, before = tables[0.], tables[.76]
        plots["floor_sensitivity"][model] = sensitivity
        for key in ("natural", "cap5", "cap3"):
            audit["splits"][model][f"nofloor_{key}"] = split_ledger(after[key])
            audit["splits"][model][f"hk076_{key}"] = split_ledger(before[key])
        audit["funnel"][model] = {
            "L0": water_summary(base), "L1": water_summary(l1), "L2_top25_diagnostic": water_summary(top),
            "causal_input_rows": len(work), "causal_input_matches": work.match_id.nunique(), "warmup_windows": warmup,
            **{name: {"L3_threshold_pass": water_summary(t["l3"]),
                      "L3_one_per_match": water_summary(t["natural"]),
                      "L4_cap5": water_summary(t["cap5"]), "L4_cap3": water_summary(t["cap3"])}
               for name, t in [("hk076", before), ("nofloor", after)]},
        }
        if model in ("C1", "T03_EV_unit"):
            plots["bin_performance"][model] = {"nofloor_cap5": bin_performance(after["cap5"]),
                                               "top25": bin_performance(top)}
        result = {}
        for key in ("natural", "cap5", "cap3"):
            result[key] = compare(before[key], after[key], uncapped_after=after["natural"] if key.startswith("cap") else None)
            a, b = equal_count(before[key], after[key], "score_policy")
            # 同量截断额外引入全局排序，其剔除项不归给日限额占额。
            result[f"equal_{key}"] = compare(a, b, opportunity=work)
        floor_candidates = scored.loc[scored.hk_odds.ge(.76)]
        top_floor = ev.picks(floor_candidates, frac=1.)
        a, b = equal_count(top_floor, top, "raw_score", budget=len(top))
        result["equal_top25"] = compare(a, b, opportunity=base)
        result["top25_budget"] = {"requested_n": len(top), "used_n": len(a),
                                  "matches_with_floor_candidate": floor_candidates.match_id.nunique()}
        gains[model] = result
        tick(f"{lane} {model} 漏斗、敏感性与对账")
    return audit, gains


def draw_curves(ax, series, right):
    for label, dist in series.items():
        ax.step(dist["hk"], np.array(dist["cdf"]) * 100, where="post",
                label=f"{label} (n={dist['rows']:,})")
    ax.axvline(.76, color="#bf4140", linestyle="--", linewidth=1)
    # 在 1.5 以内保留线性刻度，并压缩长右尾，显示所有真实报价。
    ax.set_xscale("symlog", linthresh=1.5)
    ax.set(xlim=(0, right), ylim=(0, 103), xlabel="港水（1.50 以上压缩显示）", ylabel="累计占比（%）")
    ticks = [x for x in (0, .4, .76, 1., 1.5, 2., 3., 5., 7.) if x <= right]
    ax.set_xticks(ticks, [f"{x:g}" for x in ticks])
    ax.grid(alpha=.22)


def charts(audit, tick):
    # 缓存也放在限定产物目录内，并在图表生成后由临时目录自动清理。
    from tempfile import TemporaryDirectory

    folder = OUT / "charts"
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT, prefix="mpl-") as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager

        font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
        if font.is_file():
            font_manager.fontManager.addfont(str(font))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
        else:
            plt.rcParams["font.family"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]
        plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False,
                             "axes.spines.right": False, "font.size": 10})
        data = {LANE_LABELS[k]: v["charts"] for k, v in audit["tracks"].items()}
        cdf_right = max(1.5, float(np.ceil(max(d["cdf"]["hk"][-1] for d in data.values()))))

        def save(fig, name, title):
            fig.suptitle(title, fontsize=15, fontweight="bold")
            fig.savefig(folder / f"{name}.png", dpi=160, facecolor="white")
            plt.close(fig)
            tick(f"生成 {name}.png")

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.3), sharex=True, sharey=True, layout="constrained")
        for (lane, plot), ax in zip(data.items(), axes):
            h = plot["histogram"]
            ax.stairs(h["counts"], h["edges"], fill=True, alpha=.68)
            ax.bar(1.52, h["outside_right"], width=.026, color="#bd7967", label="右尾（>1.50）")
            ax.axvline(.76, color="#bf4140", linestyle="--", label="0.76 水门")
            ax.set(title=f"{lane}  n_rows={h['rows']:,}  n_matches={h['matches']:,}",
                   xlabel="港水，末栏合计右尾", xlim=(0, 1.55))
            ax.annotate(str(h["outside_right"]), (1.52, h["outside_right"]), xytext=(0, 5),
                        textcoords="offset points", ha="center", fontsize=8)
            ax.legend()
        axes[0].set_ylabel("候选数 / 0.02 档")
        save(fig, "01_water_hist_early_live", "ALL20 全池港水直方图")

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
        for (lane, plot), ax in zip(data.items(), axes):
            cdf = plot["cdf"]
            draw_curves(ax, {lane: cdf}, cdf_right)
            pts = (5, 10, 25, 50, 75, 90)
            ax.scatter([cdf["quantiles"][f"P{p}"] for p in pts], pts, s=16, color="#214f7a", zorder=4)
            ax.scatter(.76, 100 * cdf["cdf_at_076"], color="#bf4140", zorder=5)
            text = "\n".join([f"P{p}  {cdf['quantiles'][f'P{p}']:.3f}" for p in pts])
            ax.text(.03, .96, text + f"\nF(0.76)  {cdf['cdf_at_076']:.2%}", transform=ax.transAxes,
                    va="top", bbox={"facecolor": "white", "edgecolor": "#dddddd"})
            ax.set_title(lane)
        save(fig, "02_water_cdf_early_live", "ALL20 全池港水累计分布")

        for field, labels, name, title in [
            ("mcat", {"goal": "Goal / 进球", "corner": "Corner / 角球", "card": "Card / 牌数"},
             "03_water_by_mcat", "按市场大类比较港水分布"),
            ("top25", LABELS, "04_water_by_model_top25", "同量 Top25 港水分布"),
        ]:
            fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
            for (lane, plot), ax in zip(data.items(), axes):
                draw_curves(ax, {labels[k]: v for k, v in plot[field].items()}, cdf_right)
                ax.legend(loc="lower right")
                ax.set_title(lane)
            save(fig, name, title)

        fig, axes = plt.subplots(4, 2, figsize=(16, 12), sharex=True, layout="constrained")
        offsets = (-.30, -.10, .10, .30)
        x = np.arange(len(BIN_LABELS))
        for col, (lane, plot) in enumerate(data.items()):
            series = [(f"{model} / {label}", bins) for model, modes in plot["bin_performance"].items()
                      for mode, bins in modes.items()
                      for label in ["Top25" if mode == "top25" else "无水门日限 5"]]
            for i, (metric, label) in enumerate(list(METRICS.items())[:4]):
                ax = axes[i, col]
                for offset, (name, bins) in zip(offsets, series):
                    ax.bar(x + offset, [np.nan if b[metric] is None else b[metric] for b in bins],
                           width=.19, label=name, alpha=.87)
                ax.axhline(0, linewidth=.7, color="#657080")
                ax.set_ylabel(label)
                if i == 0:
                    ax.set_title(lane)
                    ax.legend(fontsize=8, ncol=2, loc="upper left")
            axes[-1, col].set_xticks(x, BIN_LABELS, rotation=40, ha="right")
        save(fig, "05_water_bin_performance", "分水位区间的推荐与收益")

        fig, axes = plt.subplots(5, 2, figsize=(13, 12), sharex=True, layout="constrained")
        for col, (lane, plot) in enumerate(data.items()):
            for i, (metric, label) in enumerate(METRICS.items()):
                ax = axes[i, col]
                for model, points in plot["floor_sensitivity"].items():
                    unique = [(list(points).index(k), d[metric]) for k, d in points.items() if d["unchanged_from"] is None]
                    ax.plot([x for x, _ in unique], [np.nan if y is None else y for _, y in unique],
                            marker="o", markersize=3, label=LABELS[model])
                ax.axvline(FLOORS.index(.76), linestyle="--", linewidth=.8, color="#bf4140")
                ax.set_ylabel(label)
                ax.grid(alpha=.22)
                if i == 0:
                    ax.set_title(lane)
                    ax.legend(ncol=2, fontsize=8)
            axes[-1, col].set_xticks(range(len(FLOORS)), ["无水门", *[f"{f:.2f}" for f in FLOORS[1:]]])
        save(fig, "06_water_floor_sensitivity", "水门敏感性 · 因果日限 5 手 · 相同选单只画首次")


def fmt(v, spec=".4f"):
    return "—" if v is None or not np.isfinite(v) else format(v, spec)


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows], ""]


def water_row(label, s):
    return [label, s["rows"], s["matches"], fmt(s["mean"]),
            *[fmt(s["quantiles"].get(f"P{p}")) for p in (10, 50, 90)],
            *[f"{x['n']} / {fmt(x['share'], '.2%')}" for x in s["below"].values()]]


def audit_markdown(report):
    lines = ["# A01 真实水位分布专项审计", "", report["scope"], "", *report["funnel_denominators"], ""]
    for lane, d in report["tracks"].items():
        a, ext = d["basics"], d["extremes"]
        lines += [f"## {LANE_LABELS[lane]}", "", f"共 {a['rows']:,} 条候选、{a['matches']:,} 场比赛。"
                  f"港水范围 {a['min']:.4f}–{a['max']:.4f}，均值 {a['mean']:.4f}，总体标准差 {a['std_population']:.4f}。",
                  f"非正／负／NaN／Inf 分别为 {' / '.join(map(str, a['invalid'].values()))}。"
                  f"主区间 [0.70, 1.00) 占 {a['central_share']:.2%}，CDF(0.76) = {a['cdf_at_076']:.2%}。", ""]
        lines += table(list(a["quantiles"]), [[fmt(x) for x in a["quantiles"].values()]])
        lines += table(["严格低于", "条数", "占 L0"], [[k, x["n"], fmt(x["share"], ".2%")] for k, x in a["below"].items()])
        lines += table(["固定区间", "条数", "占 L0"], [[k["bin"], k["n"], fmt(k["share"], ".2%")] for k in a["fixed_bins"]])
        if a["fine_bins_if_central_majority"]:
            lines += table(["精细区间", "条数", "占 L0"], [[k["bin"], k["n"], fmt(k["share_of_l0"], ".2%")]
                         for k in a["fine_bins_if_central_majority"]])
        lines += table(["高频港水（4 位）", "条数", "占 L0"], [[fmt(k["hk"]), k["n"], fmt(k["share"], ".2%")]
                       for k in a["most_frequent_hk_rounded_4dp"]])
        lines += ["### 五层漏斗", ""]
        for name, f in d["funnel"].items():
            lines += [f"#### {name}", "", f"完整成熟评分池 {f['causal_input_rows']:,} 条、{f['causal_input_matches']:,} 场。", ""]
            rows = [water_row(k, f[k]) for k in ("L0", "L1", "L2_top25_diagnostic")]
            rows += [water_row(f"{floor} {k}", v) for floor in ("hk076", "nofloor") for k, v in f[floor].items()]
            lines += table(["层", "候选", "比赛", "均值", "P10", "P50", "P90", "<0.76", "<0.70"], rows)
        lines += ["### L0 分层", "", "各模型同量 Top25 和双水门因果选单的完整分层见 JSON。† 表示少于 30 条。", ""]
        for dim, groups in d["splits"]["L0"].items():
            lines += table([dim, "条数", "比赛", "均水", "P10", "P50", "P90", "<0.76", "<0.70",
                            "纯 Unit", "每手 Unit", "实水收益"],
                           [[*water_row(k + (" †" if v["small_sample"] else ""), v),
                             fmt(v["units"], ".2f"), fmt(v["unit_per_pick"]), fmt(v["water_pnl"], ".2f")]
                            for k, v in groups.items()])
        lines += ["### 极低水样本", "", f"严格低于 0.60 共 **{ext['below_060_n']:,}** 条，"
                  f"严格低于 0.70 共 {ext['below_070_n']:,} 条。最低 20 条来源 {ext['lowest20_by_origin']}。"
                  f"低于 0.60 的来源 {ext['below_060_by_origin']}，市场 {ext['below_060_by_market']}。"
                  f"冻结底表已核对全池 {ext['matched_oof_rows']:,} 条盘口及 {ext['matched_samples']} 条抽样的赛季、结算和报价字段。"
                  f"单队理论价精确复算 {ext['theoretical_exact']}/{ext['theoretical_replayed']} 条，"
                  f"其中最低 20 条有 {ext['lowest20_theoretical_exact']} 条精确复算。", ""]
        if ext["paired_quote_samples"]:
            lines += [f"样本中 {ext['paired_quote_samples']} 条有冻结双边报价，隐含概率和 "
                      f"{fmt(ext['paired_quote_sum_min'])}–{fmt(ext['paired_quote_sum_max'])}。", ""]
        if ext["optional_frozen_columns_absent"]:
            lines += [f"该轨冻结底表缺少可选取证列 {', '.join(ext['optional_frozen_columns_absent'])}。", ""]
        lines += [
                  "港水换算欧赔为 1 + 港水。样本完整键及对应冻结水位一致，未见 OOF/底表错配证据。"
                  "Derived_Star 水位为理论价。单队大小球由相应时段的总盘和让盘反推双方均值，再算离散盘口的理论双边水位。"
                  "半场让角可由全场连续等效线折算至四分之一格点后算双边理论水。"
                  "线位离散化和双边定价可产生较低的一侧水位。冻结底表用于核对已保存报价，原始供应商逐笔报价不在本次样本证据内。", ""]
        lines += table(["样本", "比赛", "赛季", "市场", "方向", "线", "港水", "池", "星标", "来源",
                        "Unit", "water_edge_eff", "mkt_water_skew"],
                       [["最低" + ("/代表" if r["representative"] else "") if r["lowest20"] else "代表",
                         r["match_id"], r["season"], r["market_key"], r["side_tag"], r["line"], fmt(r["hk_odds"]),
                         r["pool_tag"], r["is_star"], r["price_origin"], fmt(r["unit"]), fmt(r["water_edge_eff"]),
                         fmt(r["mkt_water_skew"])] for r in ext["samples"]])
    lines += ["## 图表", "", *[f"- [{p.stem}](charts/{p.name})" for p in sorted((OUT / "charts").glob("0[1-6]_*.png"))]]
    return "\n".join(lines) + "\n"


def gain_markdown(report):
    lines = ["# A02 取消水门后的真实增益拆解", "", report["scope"], "", *report["definitions"], ""]
    for lane, models in report["tracks"].items():
        lines += [f"## {LANE_LABELS[lane]}", ""]
        for model, modes in models.items():
            lines += [f"### {model}", ""]
            values = [(k, v) for k, v in modes.items() if k != "top25_budget"]
            lines += table(["口径", "推荐数 0.76 → 无水门", "纯 Unit 0.76 → 无水门", "每手 Unit 0.76 → 无水门",
                            "实水收益 0.76 → 无水门", "Δ纯 Unit", "容量贡献", "质量贡献"],
                           [[k, f"{r['before']['rows']} → {r['after']['rows']}",
                             *[f"{fmt(r['before'][m])} → {fmt(r['after'][m])}" for m in ("units", "unit_per_pick", "water_pnl")],
                             *[fmt(r[x]) for x in ("delta_unit", "capacity_unit", "quality_unit")]] for k, r in values])
            conclusions = []
            for key in ("natural", "cap5", "cap3"):
                r = modes[key]
                c, q = r["capacity_unit"], r["quality_unit"]
                if c is None or q is None:
                    conclusion = "一侧为空，无法估计每手质量贡献"
                elif c > 0 and q > 0:
                    conclusion = "推荐容量与每手质量共同增加累计纯 Unit"
                elif c > 0:
                    conclusion = "容量贡献为正，每手质量贡献非正"
                elif q > 0:
                    conclusion = "每手质量贡献为正，容量贡献非正"
                else:
                    conclusion = "容量与每手质量均未带来净增益"
                conclusions.append(f"- {key}：{conclusion}，累计纯 Unit 变化 {fmt(r['delta_unit'], '+.2f')}。")
            lines += [*conclusions, ""]
            cis = []
            detail = []
            for k, r in values:
                ci = r["paired_ci"]
                if ci:
                    cis.append([k, ci["n"], ci["sales_days"], *[
                        f"{fmt(ci['per_pick_fixed_n'][m]['difference_mean'])} "
                        f"[{fmt(ci['per_pick_fixed_n'][m]['ci_low'])}, {fmt(ci['per_pick_fixed_n'][m]['ci_high'])}]"
                        for m in ("unit", "_pnl")]])
                for category, ledger in r["categories"].items():
                    a, b = ledger["before"], ledger["after"]
                    detail.append([k, category, f"{a['rows']} → {b['rows']}", fmt(ledger["unit_delta"]),
                                   fmt(ledger["water_delta"])])
            lines += table(["同量口径", "N", "销售日", "每手 Δ纯 Unit [95% CI]", "每手 Δ实水 [95% CI]"], cis)
            lines += table(["口径", "归因", "前 → 后", "Δ纯 Unit", "Δ实水"], detail)
    return "\n".join(lines) + "\n"


def json_ready(value):
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        # 冻结 Parquet 的来源字段可含列表，Arrow 经 pandas 读取后给出 ndarray。
        return json_ready(value.tolist())
    if isinstance(value, np.generic):
        return json_ready(value.item())
    if value is pd.NA or value is pd.NaT or isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def write_report(name, report, markdown):
    (OUT / f"{name}.json").write_text(json.dumps(json_ready(report), ensure_ascii=False, allow_nan=False, indent=2),
                                    encoding="utf-8-sig")
    (OUT / f"{name}.md").write_text(markdown(report), encoding="utf-8-sig")


def main(*, smoke=False):
    start = last = perf_counter()
    total = 6 if smoke else 21
    count = 0
    print(f"[0/{total}] 启动 {'Early 四窗冒烟' if smoke else 'Early / Live 双轨三季审计'}，预计耗时计算中", flush=True)

    def tick(message):
        nonlocal count, last
        now = perf_counter()
        count += 1
        eta = (now - start) / count * (total - count)
        print(f"[{count}/{total}] {message}，本步 {now - last:.1f}s，预计剩余 {eta:.1f}s", flush=True)
        last = now

    cfg = ev.frozen.load_config(ev.CONFIG)
    watch = ev.read_json(ev.ACTIVE)["watchlist_only_markets"]
    if not isinstance(watch, list) or not watch or not all(isinstance(v, str) and v.strip() for v in watch):
        raise ValueError("观察名单无效")
    scope = ("已签名三季 Dev OOF，Early / Live 独立回放。实水收益按候选保存港水结算，"
             "包含明确标识的理论派生价。UNIT_BLEND 为 T02_UNIT 和 T03_EV_unit 等权原分。")
    audit = {"scope": scope, "tracks": {}, "funnel_denominators": [
        "- L0 为已签名合法 ALL20 全池。签名加载器会拒绝非正或非有限港水。",
        "- L1 为全池经 min_hk=0 的政策 eligible，与因果标尺暖机独立。",
        "- L2 为同量全池原分 Top25，每场一手，取比赛数的 25% 向上取整。L2 独立于 L3。",
        "- L3 为成熟历史评分达标的候选，另列同场首选后的自然推荐。L4 按决定时点先到先取，"
        "同一决定时点按评分排序，主口径每日最多 5 手，参考为 3 手。各层低水占比以本层候选为分母。",
    ]}
    gains = {"scope": scope, "tracks": {}, "definitions": [
        "- 自然推荐及日限口径沿用相同因果门槛。分层账本按完整（比赛、市场、方向、盘口）键对账。",
        "- 同量因果对照按各自推荐评分截断到共同 N。Top25 以无水门全池比赛数的四分之一为共同目标，"
        "两侧各自取同场最高分，水门侧可选场次不足时下调共同 N。两种排序均作离线比较。",
        "- 置信区间使用对齐比赛的零填充贡献，按销售日配对重抽 2,000 次，按固定共同 N 归一化。",
        "- 日限挤出在无水门自然选单中仍存在，并能与同日更早或更高优先级的新入选场次配对。"
        "同场替换优先记一类。同量截断的进出计入净增／净减。",
        "- 容量贡献 = 单量变化 × 原每手纯 Unit。质量贡献 = 新单量 × 每手纯 Unit 变化。实水为净收益。",
    ]}
    for lane in ev.LANES[:1] if smoke else ev.LANES:
        base, scores, identity = b2.load_lane(OOF, lane, cfg)
        tick(f"{lane} 验签并对齐 OOF")
        if smoke:
            subset = base.window_id.isin(sorted(base.window_id.unique())[:4])
            base, scores = base.loc[subset], {k: v[subset] for k, v in scores.items()}
        result, gains["tracks"][lane] = audit_lane(base, scores, lane, frozenset(watch), tick)
        if not smoke:
            result["identity"] = identity
            result["extremes"] = extreme_samples(base, lane, cfg)
            audit["tracks"][lane] = result
            tick(f"{lane} 冻结底表低水核查")
    if not smoke:
        charts(audit, tick)
        write_report("a01_water_audit", audit, audit_markdown)
        write_report("a02_floor_gain_decomp", gains, gain_markdown)
        tick("完成 A01 / A02 JSON 和 Markdown")


if __name__ == "__main__":
    main()

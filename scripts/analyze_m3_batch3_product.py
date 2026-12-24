"""M3 Batch 3 C2/C3/C4：只读已签名 Dev OOF，分析纯 Unit 独立产品。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.core.selector import SelectorPolicy, select_official_picks
from products.policy import apply_eligibility_filter
from products.settlement import settlement_pnl
from scripts import analyze_m3_zero_retrain_b2 as b2
from scripts import eval_m3_batch_contract as ev
from scripts.analyze_m3_batch3_water_audit import FLOORS, STATES, fmt, json_ready, rank_rows, ratio, table

KEY = ["match_id", "market_key", "side_tag", "line"]
THRESHOLDS = (0., .02, .05, .08)
GAMMAS = (0., .05, .10, .20)
TARGET_RATE = .25
ANCHOR = .05
SCORE_TARGETS = {"C1": "UNB", "pred_unit": "UNIT", "ev_unit": "5STATE"}


def daily_cap(rows, lane, cap):
    # 同一场已在 shared selector 选出一手。Live 同时到达的比赛也按合同键排队。
    if lane == "big5_live":
        order = rows.sort_values(["decision_at", *KEY], kind="stable")
    elif lane == "big5_early":
        order = rank_rows(rows, "score_policy")
    else:
        raise ValueError(f"未知轨道 {lane}")
    return order if cap is None else order.groupby("sales_day", sort=False).head(cap)


def water_gate(rows, floor):
    return rows if floor == 0 else rows.loc[rows.hk_odds.ge(floor)]


def water_changes(counts):
    # 门槛升高只可能删行，因此计数相等即可证明完整候选键集合相等。
    return [{"from_hk": a, "to_hk": b, "removed_rows": counts[a] - counts[b],
             "removed_share": ratio(counts[a] - counts[b], counts[a]),
             "zero_candidate_difference": counts[a] == counts[b]}
            for a, b in zip(FLOORS, FLOORS[1:])]


def pick_metrics(rows):
    return {**b2.stats(rows), "settlement_shares": {
        label: ratio(int(rows.unit.eq(value).sum()), len(rows)) for value, label in STATES.items()},
        "mean_hk": float(rows.hk_odds.mean()) if len(rows) else None,
        "below_076_share": ratio(int(rows.hk_odds.lt(.76).sum()), len(rows))}


def daily_book(rows, days):
    daily = (rows.groupby("sales_day").agg(unit=("unit", "sum"), net=("_pnl", "sum"), picks=("unit", "size"))
             .reindex(days, fill_value=0))
    return daily


def capacity_metrics(rows, opportunities):
    # 分母由水门、分数门槛和暖机之前的合法全样本提供，保留所有零推荐日。
    days = pd.Index(opportunities.sales_day.unique(), name="sales_day").sort_values()
    daily = daily_book(rows, days)
    active = int(daily.picks.gt(0).sum())
    freq = daily.picks.clip(upper=5).value_counts()
    result = {**pick_metrics(rows), "legal_days": len(days), "active_days": active,
              "daily_pick_frequency": {str(i) if i < 5 else "5+": {
                  "days": int(freq.get(i, 0)), "share": ratio(int(freq.get(i, 0)), len(days))}
                  for i in range(6)}}
    for col in ("net", "unit"):
        profitable = int(daily[col].gt(0).sum())
        result[f"{col}_profit_day_rate_all"] = ratio(profitable, len(days))
        result[f"{col}_profit_day_rate_active"] = ratio(profitable, active)
    result["by_season"] = {str(season): {**b2.stats(rows.loc[rows.season.eq(season)]),
                                         "legal_days": part.sales_day.nunique()}
                           for season, part in opportunities.groupby("season", observed=True, sort=True)}
    return result


def historical_quantile(rows, target_rate=TARGET_RATE):
    """在每个决策时点用更早窗口已成熟的每场最高原始 EV 估计分位门槛。"""
    result = pd.Series(np.nan, index=rows.index, dtype=np.float64)
    # 以整场所有可选盘口中最晚成熟时间为准。每场最高分只进入历史一次。
    fixtures = (rows.groupby(["window_id", "match_id"], observed=True, as_index=False)
                .agg(ready_at=("ready_at", "max"), raw_score=("raw_score", "max")))
    for window, current in rows.groupby("window_id", observed=True, sort=True):
        prior = fixtures.loc[fixtures.window_id.lt(window)].sort_values("ready_at")
        decisions = pd.Index(current.decision_at.unique()).sort_values()
        counts = prior.ready_at.searchsorted(decisions, side="left")
        values = prior.raw_score.to_numpy(dtype=np.float64)
        # 同样的成熟历史只计算一次。严格大于门槛，历史同分时允许少出单。
        thresholds = {n: float(np.quantile(values[:n], 1 - target_rate)) for n in np.unique(counts) if n}
        lookup = pd.Series([thresholds.get(n, np.nan) for n in counts], index=decisions, dtype=np.float64)
        result.loc[current.index] = current.decision_at.map(lookup)
    return result


def policy_scores(rows, scores, gamma):
    # 缺少历史标尺时整场退出，避免少半场/少市场改变同场竞争空间。
    usable = scores.notna().groupby(rows.match_id).transform("all")
    work = rows.loc[usable].assign(score=scores.loc[usable])
    # Zpen 的同批分组只含当前决策时点可见的行。
    batch = work.assign(mcat=list(zip(work.decision_at, work.mcat)))
    return work.assign(score_policy=ev.apply_zpen(batch, "score", gamma).score)


def legacy_pass(rows, cfg, lane):
    # 保留所有达标行供桥接重排；Live 客角使用原有市场门槛。
    floors = (dict.fromkeys(("全场客队角球*", "半场客队角球*"), cfg.away_corner_floor)
              if lane == "big5_live" else None)
    cap = int(rows.groupby("match_id").size().max()) if len(rows) else 1
    return select_official_picks(rows, score_col="score_policy", prepared=True, policy=SelectorPolicy(
        regular_threshold=cfg.threshold, market_regular_thresholds=floors, match_cap=cap))


def eligible(rows, lane, watch, floor=0.):
    return apply_eligibility_filter(rows, min_hk=floor, watchlist_markets=watch,
                                    early_drop_derived_corner=lane == "big5_early")


def one_pick(rows):
    return select_official_picks(rows, score_col="score_policy", prepared=True,
                                 policy=SelectorPolicy(regular_threshold=-np.inf))


def water_analysis(rows, causal, lane, cfg):
    # Top25 固定以无水门比赛数的四分之一为目标。最严点位缺容量时，各点共用可达预算。
    requested = (rows.match_id.nunique() + 3) // 4
    budget = min(requested, water_gate(rows, FLOORS[-1]).match_id.nunique())
    policy_pool = eligible(causal, lane, cfg.watchlist_markets)
    passed = legacy_pass(policy_pool, cfg, lane)
    counts = {"all20": {}, "causal_eligible": {}, "causal_threshold_pass": {}}
    grid = {}
    for floor in FLOORS:
        pool = water_gate(rows, floor)
        # Top25 与政策候选独立，只按签名全池原分排名。
        top = ev.picks(pool, frac=1.).head(budget)
        gated = water_gate(passed, floor)
        natural = one_pick(gated)
        counts["all20"][floor] = len(pool)
        counts["causal_eligible"][floor] = len(water_gate(policy_pool, floor))
        counts["causal_threshold_pass"][floor] = len(gated)
        grid[f"{floor:.2f}"] = {"candidate_counts": {k: v[floor] for k, v in counts.items()},
                               "top25_fixed": pick_metrics(top), "natural": pick_metrics(natural),
                               "cap5": pick_metrics(daily_cap(natural, lane, 5))}
    return {"top25_requested": requested, "top25_used": budget, "grid": grid,
            "adjacent": {key: water_changes(values) for key, values in counts.items()}}


def bridge_ci(before, after, days, n_boot):
    left, right = (daily_book(rows, days) for rows in (before, after))
    result = {}
    for col in ("unit", "net", "picks"):
        # 一行一个日块。公共 bootstrap 输出日均差，乘销售日数得到累计差。
        ci = ev.paired_block_bootstrap(days, left[col], right[col], n_resamples=n_boot)
        result[col] = {"delta": ci["difference_mean"] * len(days),
                       "ci95": [ci[k] * len(days) for k in ("ci_low", "ci_high")]}

    def drawdown(units):
        path = np.cumsum(units, axis=-1)
        return (np.maximum.accumulate(np.maximum(path, 0), axis=-1) - path).max(axis=-1)

    # 回撤依赖顺序。用同一组日块重抽两侧，按原销售日顺序累计，保留抽中次数。
    a, b = (book.unit.to_numpy(dtype=np.float64) for book in (left, right))
    rng = np.random.default_rng(42)
    draws = np.empty(n_boot, dtype=np.float64)
    batch = max(1, 200_000 // len(days))
    for start in range(0, n_boot, batch):
        part = draws[start:start + batch]
        sample = np.sort(rng.integers(0, len(days), size=(len(part), len(days))), axis=1)
        part[:] = drawdown(b[sample]) - drawdown(a[sample])
    result["daily_drawdown"] = {"delta": float(drawdown(b) - drawdown(a)),
                                "ci95": np.quantile(draws, [.025, .975]).tolist()}
    return result


def analyze_lane(base, scores, lane, watch, n_boot, tick):
    cfg = (ev.Big5EarlyPolicy if lane == "big5_early" else ev.Big5LivePolicy)(watchlist_markets=watch)
    base = base.assign(market=base.market_name, round_no=base.season_round,
                       _pnl=settlement_pnl(base.unit, base.hk_odds))
    days = pd.Index(base.sales_day.unique(), name="sales_day").sort_values()
    c2, c3, c4 = {}, {}, {}
    capacity = {}
    for name, raw in scores.items():
        rows = base.assign(raw_score=raw)
        z, warmup = ev.standardized_scores(rows, "UNB" if name == "C1" else "UNIT")
        scaled = policy_scores(rows, z, cfg.zpen_gamma)
        c2[name] = {"warmup_windows": warmup, **water_analysis(rows, scaled, lane, cfg)}
        tick(f"{lane} {name} C2 水门")

        passed_z = legacy_pass(eligible(scaled, lane, watch, cfg.min_hk), cfg, lane)
        if name == "C1":
            baseline = one_pick(passed_z)
            c3[name] = pick_metrics(baseline)
            capacity[name] = {"legacy_unb": baseline}
            continue

        raw_work = policy_scores(rows, rows.raw_score, cfg.zpen_gamma)
        history_pool = eligible(raw_work, lane, watch, cfg.min_hk)
        # 桥接共用历史标尺已经可用的比赛；分位估计仍可读取更早的原分历史。
        common = scaled.match_id.unique()
        watch_all = history_pool.loc[history_pool.match_id.isin(common)]
        steps = {}

        def record(label, parent, picks):
            steps[label] = (parent, picks)

        record("historical_z_legacy_gate", "C1", one_pick(passed_z))
        # 只改变排序表达，原 UNB 尺度门槛达标集保持不变。
        passed_keys = pd.MultiIndex.from_frame(passed_z[KEY])
        raw_legacy = watch_all.loc[pd.MultiIndex.from_frame(watch_all[KEY]).isin(passed_keys)]
        record("raw_legacy_gate", "historical_z_legacy_gate", one_pick(raw_legacy))
        for floor in THRESHOLDS:
            record(f"fixed_gt_{floor:.2f}", "raw_legacy_gate", one_pick(watch_all.loc[watch_all.raw_score.gt(floor)]))

        quantile = historical_quantile(history_pool)
        record("historical_quantile", "raw_legacy_gate", one_pick(watch_all.loc[
            watch_all.raw_score.gt(quantile.reindex(watch_all.index))]))
        anchor_name = f"fixed_gt_{ANCHOR:.2f}"
        for gamma in GAMMAS:
            variant = policy_scores(rows, rows.raw_score, gamma)
            pool = eligible(variant.loc[variant.match_id.isin(common)], lane, watch, cfg.min_hk)
            label = "zpen_off" if gamma == 0 else f"zpen_{gamma:.2f}"
            record(label, anchor_name, one_pick(pool.loc[pool.raw_score.gt(ANCHOR)]))
        all20 = eligible(raw_work.loc[raw_work.match_id.isin(common)], lane, frozenset(), cfg.min_hk)
        record("all20", anchor_name, one_pick(all20.loc[all20.raw_score.gt(ANCHOR)]))

        c3[name] = {}
        for label, (parent, picks) in steps.items():
            ref_ci = bridge_ci(baseline, picks, days, n_boot)
            c3[name][label] = {"parent": parent, "metrics": pick_metrics(picks), "vs_c1": ref_ci,
                               "vs_parent": ref_ci if parent == "C1" else bridge_ci(steps[parent][1], picks, days, n_boot)}
        # 容量回放按产品各自的真实暖机条件：固定 EV 门槛从首窗即可决策。
        capacity[name] = {anchor_name: one_pick(history_pool.loc[history_pool.raw_score.gt(ANCHOR)]),
                          "historical_quantile": one_pick(history_pool.loc[
                              history_pool.raw_score.gt(quantile)])}
        tick(f"{lane} {name} C3 策略桥与配对区间")

    for model, policies in capacity.items():
        c4[model] = {name: {"unlimited" if cap is None else str(cap): capacity_metrics(daily_cap(picks, lane, cap), base)
                            for cap in (*b2.CAPS, None)} for name, picks in policies.items()}
    tick(f"{lane} C4 日容量与分季")
    return {"candidate_rows": len(base), "legal_sales_days": len(days), "C2": c2, "C3": c3, "C4": c4}


def find_receipt(folder, lane, exp):
    matches = sorted(folder.rglob(f"{lane}_{exp}.receipt.json"))
    if len(matches) > 1:
        raise ValueError(f"{lane} {exp} 回执有多份，请用 --oof-spec 指定")
    return matches[0] if matches else None


def source_paths(args, lane, spec):
    if spec is not None:
        paths = spec["tracks"][lane]
        if paths.keys() != SCORE_TARGETS.keys():
            raise ValueError("OOF spec 每轨须逐一指定 C1、pred_unit、ev_unit 回执")
        return {k: args.oof_spec.parent / paths[k] for k in SCORE_TARGETS}

    c1 = (find_receipt(args.batch1_dir, lane, "C1")
          or find_receipt(args.six_cell_dir, lane, "lightgbm_Full"))
    for folder, unit, states in ((args.b3_dir, "B1_02_lgbm_UNIT", "B1_03_lgbm_5STATE"),
                                  (args.b3_dir, "B2_02_mcat_UNIT", "B2_03_mcat_5STATE"),
                                  (args.batch1_dir, "T02_UNIT", "T03_5STATE")):
        pair = [find_receipt(folder, lane, exp) for exp in (unit, states)]
        if c1 is not None and all(pair):
            return dict(zip(SCORE_TARGETS, (c1, *pair)))
    raise FileNotFoundError(f"{lane} 缺少签名 C1 或成对 UNIT / 5STATE 回执")


def load_source(path, lane, name, cfg):
    receipt = ev.read_json(path)
    identity = receipt["identity"]
    exp = identity.get("exp_id", identity.get("cell"))
    target = SCORE_TARGETS[name]
    seeds = identity["seeds"]
    clock = cfg["tracks"][lane].get("historical_proxy_note", cfg["tracks"][lane]["clock"])
    if (not path.name.endswith(".receipt.json") or receipt.get("status", "DONE") not in ("DONE", "SKIPPED_REUSE")
            or identity["track"] != lane or identity["config_sha256"] != ev.frozen.semantic(cfg)
            or identity["data_sha256"] != cfg["tracks"][lane]["data_sha256"]
            or identity.get("verify_sha256") is not True or identity.get("smoke_windows") != 0
            or identity.get("clock") != clock
            or identity.get("maturity_evidence") not in ("explicit_publication", "m008_floor_proxy_150m")
            or identity.get("target_type", "UNB" if exp == "C1" else None) != target
            or (name == "C1" and exp != "C1")):
        raise ValueError(f"{path.name} 回执身份、模型目标、时钟或签名范围不符")

    if exp in ("C1", "T02_UNIT", "T03_5STATE"):
        frame, _, _ = ev.load_cell(path, lane, exp, cfg, ROOT / "output/v4/kaggle_research_pack")
    else:
        # Batch 3 支持多种子。先校验实际所有种子，再把聚合分交给双种子版公共归一化器。
        parquet = path.with_name(path.name.removesuffix(".receipt.json") + ".parquet")
        if ev.frozen.file_sha(parquet) != receipt["oof_sha256"]:
            raise ValueError(f"{path.name} OOF SHA256 不符")
        frame = pd.read_parquet(parquet)
        if (not seeds or len(set(seeds)) != len(seeds)
                or not all(type(seed) is int and 0 <= seed < 2**31 for seed in seeds)):
            raise ValueError(f"{path.name} 种子清单无效")
        # 5STATE 在 Batch 3 runner 中的逐种子列名为 prob_unb_seed_<seed>（与 raw_score 同口径）
        seed_prefix = "prob_unb_seed_" if target == "5STATE" else "raw_score_seed_"
        native_seeds = [f"{seed_prefix}{seed}" for seed in seeds]
        values = frame[native_seeds].to_numpy(dtype=np.float64)
        if (not np.isfinite(values).all() or (target == "5STATE" and ((values < 0) | (values > 1)).any())
                or not np.allclose(values.mean(axis=1), frame.raw_score, atol=1e-12, rtol=0)
                or not np.allclose(values.std(axis=1), frame.seed_std, atol=1e-12, rtol=0)):
            raise ValueError(f"{path.name} 种子与原分聚合不符")
        proxy = frame.assign(**dict.fromkeys(ev.SEEDS, frame.raw_score), seed_std=0.)
        checked = ev.normalize(proxy, lane, target)
        for col in [*native_seeds, "seed_std"]:
            checked[col] = frame[col].to_numpy()
        frame = checked

    windows = sorted(frame.window_id.unique())
    required = [*ev.GROUP, *ev.SLICES, "season_round", "market_name", "ready_at", "window_cutoff_utc"]
    if (windows != identity["windows"] or len(windows) != cfg["windowing"]["dev_window_count"]
            or frame[required].isna().any().any() or frame.market_name.isin(ev.frozen.ALL20).any()
            or frame.market_name.astype(str).str.strip().eq("").any()):
        raise ValueError(f"{path.name} 缺完整 Dev 窗口或选单元数据")
    if name == "ev_unit":
        native = b2.five_state_scores(frame)[0]
    else:
        native = frame.raw_score
    native_col = "prob_unb" if name == "C1" else name
    if not np.allclose(native, frame[native_col], atol=1e-12, rtol=0):
        raise ValueError(f"{path.name} {native_col} 与原分或五态结算不符")
    return frame.assign(_native=native), {**ev._scope(identity), "experiment": exp,
                                          "receipt": str(path), "oof_sha256": receipt["oof_sha256"]}


def load_lane(paths, lane, cfg):
    base, scores, sources = None, {}, {}
    for name, path in paths.items():
        frame, source = load_source(path, lane, name, cfg)
        if base is None:
            base = frame.sort_values(["window_id", *ev.KEY]).reset_index(drop=True)
            if not base.groupby("match_id").decision_at.nunique().eq(1).all():
                raise ValueError(f"{lane} 同场决策时钟冲突")
            frame = base
        else:
            # 五种子与两种子可比较，冻结候选和时钟证据必须完全相同。
            fields = ("windows", "clock", "maturity_evidence", "config_sha256", "data_sha256")
            if any(source[k] != sources["C1"][k] for k in fields):
                raise ValueError(f"{path.name} 签名范围与 C1 不同")
            _, frame = ev._aligned(base, frame)
            for col in ("ready_at", "decision_at", "season_round", "market_name", "window_cutoff_utc"):
                if not base[col].eq(frame[col]).all():
                    raise ValueError(f"{path.name} 候选字段 {col} 与 C1 不同")
        scores[name] = frame._native.to_numpy(copy=True)
        sources[name] = source
    return base, scores, sources


def markdown(report):
    lines = ["# M3 Batch 3 纯 Unit 独立产品分析", "", *[f"- {line}" for line in report["definitions"]], ""]
    for lane, result in report["tracks"].items():
        lines += [f"## {lane}", "", f"合法销售日 {result['legal_sales_days']} 天，候选 {result['candidate_rows']} 行。", ""]
        for name, source in result["sources"].items():
            lines.append(f"- {name} · `{source['experiment']}` · {len(source['seeds'])} 种子 · "
                         f"`{source['clock']}` · `{source['maturity_evidence']}`")
        lines += ["", "### C2 水门敏感性", ""]
        for model, block in result["C2"].items():
            lines += [f"#### {model}", "",
                      f"Top25 固定 {block['top25_used']} 手，目标 {block['top25_requested']} 手。", ""]
            lines += table(["水门", "选单", "推荐", "纯 Unit", "每手 Unit", "不败率", "赢盘率", "实水收益",
                            "日回撤", "逐手回撤", "连黑", "Win", "Half Win", "Push", "Half Loss", "Loss",
                            "均水", "低于 0.76"], [
                [floor, label, s["rows"], fmt(s["units"]), fmt(s["unit_per_pick"]), fmt(s["unbeaten"], ".2%"),
                 fmt(s["win_rate"], ".2%"), fmt(s["water_pnl"]), fmt(s["unit_max_daily_drawdown"]),
                 fmt(s["unit_max_pick_drawdown"]), s["longest_unit_losing_pick_streak"],
                 *[fmt(s["settlement_shares"][k], ".2%") for k in ("win", "half_win", "push", "half_loss", "loss")],
                 fmt(s["mean_hk"]), fmt(s["below_076_share"], ".2%")]
                for floor, entry in block["grid"].items() for label, s in entry.items() if label != "candidate_counts"])
            lines += table(["候选层", "相邻水门", "减少行数", "减少占比", "候选集零差异"], [
                [layer, f"{s['from_hk']:.2f} → {s['to_hk']:.2f}", s["removed_rows"],
                 fmt(s["removed_share"], ".2%"), "是" if s["zero_candidate_difference"] else "否"]
                for layer, changes in block["adjacent"].items() for s in changes])

        lines += ["### C3 独立评分与选单桥", ""]
        ref = result["C3"]["C1"]
        lines += [f"C1 基准共 {ref['rows']} 手，纯 Unit {fmt(ref['units'])}，实水收益 {fmt(ref['water_pnl'])}，"
                  f"日最大回撤 {fmt(ref['unit_max_daily_drawdown'])}。", ""]
        for model, block in result["C3"].items():
            if model == "C1":
                continue
            lines += [f"#### {model}", ""]
            lines += table(["策略", "上一步", "推荐", "纯 Unit", "实水收益", "日回撤"], [
                [name, row["parent"], s["rows"], fmt(s["units"]), fmt(s["water_pnl"]), fmt(s["unit_max_daily_drawdown"])]
                for name, row in block.items() for s in [row["metrics"]]])
            lines += table(["策略", "对照", "纯 Unit 差 [95% CI]", "实水差 [95% CI]", "推荐数差 [95% CI]",
                            "日回撤差 [95% CI]"], [
                [name, ref_name, *[f"{fmt(ci[k]['delta'])} [{', '.join(fmt(v) for v in ci[k]['ci95'])}]"
                                    for k in ("unit", "net", "picks", "daily_drawdown")]]
                for name, row in block.items() for ref_name, ci in
                {"C1": row["vs_c1"], row["parent"]: row["vs_parent"]}.items()])

        lines += ["### C4 每日容量与分季稳定性", ""]
        for model, policies in result["C4"].items():
            for name, grid in policies.items():
                lines += [f"#### {model} · {name}", ""]
                lines += table(["日限额", "推荐", "纯 Unit", "实水收益", "活跃日", "合法日", "实水盈利日率 全部",
                                "实水盈利日率 活跃", "Unit 盈利日率 全部", "Unit 盈利日率 活跃"], [
                    [cap, s["rows"], fmt(s["units"]), fmt(s["water_pnl"]), s["active_days"], s["legal_days"],
                     *[fmt(s[f"{col}_profit_day_rate_{den}"], ".2%") for col in ("net", "unit") for den in ("all", "active")]]
                    for cap, s in grid.items()])
                lines += table(["日限额", "0 手", "1 手", "2 手", "3 手", "4 手", "5+ 手"], [
                    [cap, *[f"{f['days']} ({fmt(f['share'], '.2%')})" for f in s["daily_pick_frequency"].values()]]
                    for cap, s in grid.items()])
                lines += table(["日限额", "赛季", "推荐", "纯 Unit", "每手 Unit", "日回撤", "最大连黑"], [
                    [cap, season, s["rows"], fmt(s["units"]), fmt(s["unit_per_pick"]),
                     fmt(s["unit_max_daily_drawdown"]), s["longest_unit_losing_pick_streak"]]
                    for cap, row in grid.items() for season, s in row["by_season"].items()])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof-spec", type=Path, help='JSON 格式 {"tracks": {"big5_early": '
                        '{"C1": "回执路径", "pred_unit": "回执路径", "ev_unit": "回执路径"}}}，相对路径基于 JSON 目录')
    parser.add_argument("--b3-dir", type=Path, default=ROOT / "artifacts/m3_batch3_v1")
    parser.add_argument("--batch1-dir", type=Path, default=ROOT / "artifacts/m3_night_batch_v1")
    parser.add_argument("--six-cell-dir", type=Path, default=ROOT / "artifacts/m3_six_cell_v1")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tracks", nargs="+", choices=ev.LANES, default=ev.LANES)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args(argv)
    if args.n_boot < 1 or len(set(args.tracks)) != len(args.tracks):
        parser.error("--n-boot 须为正数，--tracks 不可重复")
    spec = ev.read_json(args.oof_spec) if args.oof_spec else None
    cfg = ev.frozen.load_config(ev.CONFIG)
    watch = ev.read_json(ev.ACTIVE)["watchlist_only_markets"]
    if not isinstance(watch, list) or not watch or not all(isinstance(v, str) and v.strip() for v in watch):
        raise ValueError("观察名单无效")

    report = {"fit_calls": 0, "n_boot": args.n_boot, "quantile_target_rate": TARGET_RATE,
              "fixed_capacity_threshold": ANCHOR, "watchlist": watch, "tracks": {}, "definitions": [
        "分析范围为签名 Dev OOF。港水结算同时包含实际报价和冻结理论报价，时钟与成熟证据逐轨记录。",
        "C2 的 Top25 在签名 ALL20 全池按原分排序，每场最多一手，所有水门使用同一可达预算。"
        "自然推荐与 Cap5 沿用历史标准化、原轨道门槛和 Zpen。水门为港水大于等于门槛。",
        "C3 用 C1 原轨道策略作基准。UNIT 与 EV_unit 各自桥接，原门槛始终作用于因果标准化分。"
        "切换排序表达时先固定门槛达标键，再按原分尺度的扣罚分排序。固定与分位门槛均严格检验原分，Zpen 只影响排序。",
        f"C3 固定门槛 >{ANCHOR:.2f} 是 Zpen 与候选池消融锚点。ALL20 解除观察名单限制，继续执行目标轨道硬门禁。"
        f"历史分位用更早窗口、决策时点前成熟的同场最高原分，目标出单率 {TARGET_RATE:.0%}。",
        f"配对区间以全样本合法销售日为簇，零单日填零，重复抽样 {args.n_boot} 次，seed 42。回撤抽样保留销售日先后顺序。",
        "C4 在同一组选单上施加不同上限。Live 按决策时点及合同键排队，Early 按分数排序。"
        "全部口径含签名全样本零单日，活跃口径仅计有单日。固定 EV 门槛可从首窗出单。",
    ]}
    start = last = perf_counter()
    total, finished = 7 * len(args.tracks) + 1, 0
    print(f"[0/{total}] 启动纯 Unit 产品分析，预计耗时待首项完成", flush=True)

    def tick(message):
        nonlocal last, finished
        now = perf_counter()
        finished += 1
        eta = (now - start) / finished * (total - finished)
        print(f"[{finished}/{total}] {message}，本步 {now - last:.1f}s，预计剩余 {eta:.1f}s", flush=True)
        last = now

    for lane in args.tracks:
        frame, scores, sources = load_lane(source_paths(args, lane, spec), lane, cfg)
        tick(f"{lane} 已验证 OOF 签名与候选")
        report["tracks"][lane] = {"sources": sources, **analyze_lane(frame, scores, lane, frozenset(watch), args.n_boot, tick)}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "m3_batch3_product_summary.json").write_text(
        json.dumps(json_ready(report), ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8-sig")
    (args.out_dir / "m3_batch3_product_report.md").write_text(markdown(report), encoding="utf-8")
    tick("已写入 JSON 和 Markdown")


if __name__ == "__main__":
    main()

"""按 T-185 生产重建比较任14预算，只读历史输入与赛果。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from time import monotonic
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))
import audit_zc_production as _audit
_z = _audit.z
OUT_DIR = EXP_DIR / "outputs" / "budget_sfc14"
BUDGETS = (4096, 4374, 4608, 5184, 6144)
LEDGER_COLUMNS = (
    "season", "draw_num", "cohort", "budget_yuan", "selected", "stake_yuan", "p_pred",
    "first_hits", "second_hits", "hit_14", "only_13", "any_prize", "black", "probs_json",
)
CHALLENGE_COLUMNS = (
    "season", "draw_num", "budget_yuan", "ticket1_stake_yuan", "ticket2_stake_yuan",
    "first_hits", "second_hits", "hit_14", "only_13", "any_prize", "black", "hard_match",
)
ANY13_COLUMNS = (
    "season", "draw_num", "budget_yuan", "stake_yuan", "p_pred_any13", "p_pred_14",
    "baseline_p_pred_14", "baseline_p_pred_any13", "p_pred_gain_vs_baseline",
    "first_hits", "second_hits", "hit_14", "only_13", "any_prize", "black",
)


def score_ticket(results: list[str], plan: dict[str, Any]) -> dict[str, int]:
    """把任14票的官方奖级命中折叠成 14 中、仅 13 中、任一奖和全空四类。"""
    ev = _z.evaluate_zc_hits(results, None, plan)
    if not ev["all_finished"]:
        return {"first_hits": 0, "second_hits": 0, "hit_14": 0,
                "only_13": 0, "any_prize": 0, "black": 0}
    first = int(ev["sfc_first_hits"])
    second = int(ev["sfc_second_hits"])
    return {
        "first_hits": first,
        "second_hits": second,
        "hit_14": int(first > 0),
        "only_13": int(first == 0 and second > 0),
        "any_prize": int(first > 0 or second > 0),
        "black": int(first == 0 and second == 0),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总选中期次，连黑按各赛季当期已选票顺序统计。"""
    chosen = sorted((r for r in rows if r.get("selected", 1)), key=lambda r: int(r["draw_num"]))
    stakes = [int(r.get("stake_yuan", int(r.get("ticket1_stake_yuan", 0)) +
                       int(r.get("ticket2_stake_yuan", 0)))) for r in chosen]
    run = longest = 0
    for row in chosen:
        run = run + 1 if row["black"] else 0
        longest = max(longest, run)
    return {
        "issues": len(chosen),
        "hit_14": sum(r["hit_14"] for r in chosen),
        "only_13": sum(r["only_13"] for r in chosen),
        "any_prize": sum(r["any_prize"] for r in chosen),
        "black": sum(r["black"] for r in chosen),
        "longest_black": longest,
        "stake_yuan": sum(stakes),
        "mean_stake_yuan": (sum(stakes) / len(chosen)) if chosen else 0.0,
        "max_stake_yuan": max(stakes, default=0),
    }


def compare_hits(rows: list[dict[str, Any]], baseline: list[dict[str, Any]]) -> dict[str, int]:
    """按同赛季同预算基准期比较新增 / 失去任一奖与一等奖命中。"""
    base = {r["draw_num"]: r for r in baseline if r["selected"]}
    current = {r["draw_num"]: r for r in rows if r["selected"]}
    return {
        "new_any": sum(bool(r["any_prize"]) and not base.get(d, {}).get("any_prize", 0) for d, r in current.items()),
        "lost_any": sum(bool(r["any_prize"]) and not current.get(d, {}).get("any_prize", 0) for d, r in base.items()),
        "new_first": sum(bool(r["hit_14"]) and not base.get(d, {}).get("hit_14", 0) for d, r in current.items()),
        "lost_first": sum(bool(r["hit_14"]) and not current.get(d, {}).get("hit_14", 0) for d, r in base.items()),
    }


def solve_fixed_pick(probs: list[tuple[float, float, float]], fixed_match: int,
                     fixed_outcome: str, budget_yuan: int = 2048) -> dict[str, Any]:
    """在指定场固定一个结果，其余 13 场用任14生产 DP 配至预算内。"""
    max_bets = budget_yuan // 2
    ranked = [_z._ranked_opts(p) for p in probs]
    # 状态按注数保留最高其余场全中概率及各场复式数，固定场不参与预算扩张。
    states: dict[int, tuple[float, list[int]]] = {1: (1.0, [])}
    for match_idx, options in enumerate(ranked):
        if match_idx == fixed_match:
            continue
        masses = [sum(prob for _, prob in options[:k]) for k in (1, 2, 3)]
        next_states: dict[int, tuple[float, list[int]]] = {}
        for cost, (score, sizes) in states.items():
            for k, mass in enumerate(masses, start=1):
                next_cost = cost * k
                if next_cost > max_bets:
                    continue
                candidate = (score * mass, sizes + [k])
                if next_cost not in next_states or candidate[0] > next_states[next_cost][0]:
                    next_states[next_cost] = candidate
        states = next_states
    bets, (prob_product, sizes) = max(states.items(), key=lambda item: item[1][0])
    selections: list[list[str]] = []
    size_iter = iter(sizes)
    for match_idx, options in enumerate(ranked):
        if match_idx == fixed_match:
            selections.append([fixed_outcome])
        else:
            k = next(size_iter)
            selections.append([_z.ZC_OPTS[opt] for opt, _ in options[:k]])
    # 复核固定结果确属该场概率排序中的首选或次选，避免挑战票面越界。
    if fixed_outcome not in [_z.ZC_OPTS[opt] for opt, _ in ranked[fixed_match][:2]]:
        raise ValueError("固定结果必须是指定场的首选或次选")
    fixed_probability = probs[fixed_match][_z.ZC_OPTS.index(fixed_outcome)]
    stake = bets * 2
    return {"selections": selections, "bets": bets, "stake_yuan": stake,
            "p_pred": float(prob_product * fixed_probability)}


def build_pair(probs: list[tuple[float, float, float]], budget_yuan: int = 4096
               ) -> tuple[dict[str, Any], dict[str, Any], int]:
    """构造等预算互斥挑战：最弱场首选票与次选票，各占一半总预算。"""
    if len(probs) != 14 or any(p is None for p in probs):
        raise ValueError("两票挑战要求 14 场概率完整")
    if budget_yuan % 4:
        raise ValueError("总预算需能均分为两张偶数元票")
    hard_match = min(range(14), key=lambda i: max(probs[i]))
    ranked = _z._ranked_opts(probs[hard_match])
    per_ticket_budget = budget_yuan // 2
    first = solve_fixed_pick(probs, hard_match, _z.ZC_OPTS[ranked[0][0]], per_ticket_budget)
    second = solve_fixed_pick(probs, hard_match, _z.ZC_OPTS[ranked[1][0]], per_ticket_budget)
    if first["stake_yuan"] > per_ticket_budget or second["stake_yuan"] > per_ticket_budget:
        raise AssertionError("单票超出等分预算")
    if first["selections"][hard_match] == second["selections"][hard_match]:
        raise AssertionError("挑战票在指定场必须互斥")
    return first, second, hard_match


def _solve_at_least_n_minus_1(probs: list[tuple[float, float, float]], budget_yuan: int
                              ) -> dict[str, Any]:
    """按成本保存 (全中概率, 至少 n-1 场命中概率) 的非支配前沿。"""
    if not probs or any(p is None for p in probs):
        raise ValueError("要求每场概率完整")
    max_bets = budget_yuan // 2
    # 每项为（全中概率，至少 n-1 场命中概率，逐场选择数）。
    states: dict[int, list[tuple[float, float, tuple[int, ...]]]] = {
        1: [(1.0, 1.0, ())]
    }
    for p in probs:
        ranked = _z._ranked_opts(p)
        next_states: dict[int, list[tuple[float, float, tuple[int, ...]]]] = {}
        for cost, frontier in states.items():
            for all_prob, any_prob, sizes in frontier:
                for k in (1, 2, 3):
                    next_cost = cost * k
                    if next_cost > max_bets:
                        continue
                    q = sum(prob for _, prob in ranked[:k])
                    candidate = (all_prob * q,
                                 any_prob * q + all_prob * (1.0 - q),
                                 sizes + (k,))
                    next_states.setdefault(next_cost, []).append(candidate)

        # q ∈ [0,1] 时递推对 all 与 any 都单调；被两者同时支配的状态可安全删去。
        states = {}
        for cost, candidates in next_states.items():
            candidates.sort(key=lambda item: (-item[0], -item[1]))
            frontier = []
            best_any = -1.0
            for candidate in candidates:
                if candidate[1] > best_any:
                    frontier.append(candidate)
                    best_any = candidate[1]
            states[cost] = frontier

    best_cost, best = max(
        ((cost, state) for cost, frontier in states.items() for state in frontier),
        key=lambda item: item[1][1],
    )
    selections = [
        [_z.ZC_OPTS[opt] for opt, _ in _z._ranked_opts(p)[:k]]
        for p, k in zip(probs, best[2])
    ]
    return {"selections": selections, "bets": best_cost,
            "stake_yuan": best_cost * 2, "p_pred_any13": best[1], "p_pred_14": best[0]}


def solve_sfc14_any13(probs14: list[tuple[float, float, float] | None],
                      budget_yuan: int = 4096) -> dict[str, Any] | None:
    """任14 单票预算内最大化 14 中或 13 中的预测概率。"""
    if len(probs14) != 14 or any(p is None for p in probs14):
        return None
    return _solve_at_least_n_minus_1(probs14, budget_yuan)  # type: ignore[arg-type]


def ticket_hit_probs(probs: list[tuple[float, float, float]], plan: dict[str, Any]
                     ) -> tuple[float, float]:
    """在独立场次概率假设下，计算给定复式票的 P(14) 与 P(至少 13)。"""
    all_prob = any_prob = 1.0
    for p, selections in zip(probs, plan["selections"]):
        q = sum(p[_z.ZC_OPTS.index(outcome)] for outcome in selections)
        all_prob, any_prob = all_prob * q, any_prob * q + all_prob * (1.0 - q)
    return all_prob, any_prob


def load_truth(draw_nums: set[str]) -> dict[str, list[str]]:
    """从生产库只读读取挑战期赛果，并按比赛编号稳定排序。"""
    with _z.open_readonly_db(_z.DEFAULT_LOTTERY_DB) as conn:
        placeholders = ",".join("?" for _ in draw_nums)
        frame = pd.read_sql_query(
            f"SELECT draw_num, match_num, result FROM zc_issue_matches WHERE draw_num IN ({placeholders})",
            conn, params=sorted(draw_nums),
        )
    return {str(draw): group.sort_values("match_num").result.astype(str).tolist()
            for draw, group in frame.groupby("draw_num", sort=False)}


def run_pair_challenge(ledger_path: Path, output_path: Path) -> list[dict[str, Any]]:
    """复用冻结概率，在固定 4096 元期组逐期对照两张 2048 元互斥票。"""
    frame = pd.read_csv(ledger_path, encoding="utf-8-sig")
    frame = frame[(frame.cohort == "fixed_4096") & (frame.budget_yuan == 4096) & (frame.selected == 1)]
    truths = load_truth(set(frame.draw_num.astype(str)))
    rows: list[dict[str, Any]] = []
    for item in frame.itertuples(index=False):
        draw = str(item.draw_num)
        probs = [tuple(p) for p in json.loads(item.probs_json)]
        first, second, hard_match = build_pair(probs)
        results = truths.get(draw, [])
        if len(results) != 14 or not all(value in ("3", "1", "0", "*") for value in results):
            raise ValueError(f"{draw} 缺少完整赛果")
        a = score_ticket(results, first)
        b = score_ticket(results, second)
        first_hits = a["first_hits"] + b["first_hits"]
        second_hits = a["second_hits"] + b["second_hits"]
        hit_14 = int(first_hits > 0)
        only_13 = int(not hit_14 and second_hits > 0)
        rows.append({
            "season": int(item.season), "draw_num": draw, "budget_yuan": 4096,
            "ticket1_stake_yuan": first["stake_yuan"], "ticket2_stake_yuan": second["stake_yuan"],
            "first_hits": first_hits, "second_hits": second_hits, "hit_14": hit_14,
            "only_13": only_13, "any_prize": int(hit_14 or only_13),
            "black": int(not hit_14 and not only_13), "hard_match": hard_match + 1,
        })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=CHALLENGE_COLUMNS).to_csv(output_path, index=False, encoding="utf-8-sig")
    return rows


def run_any13_challenge(ledger_path: Path, output_path: Path) -> list[dict[str, Any]]:
    """用冻结概率在固定 4096 元期组重组单票，目标最大化预测 13+ 概率。"""
    frame = pd.read_csv(ledger_path, encoding="utf-8-sig")
    frame = frame[(frame.cohort == "fixed_4096") & (frame.budget_yuan == 4096) & (frame.selected == 1)]
    truths = load_truth(set(frame.draw_num.astype(str)))
    rows: list[dict[str, Any]] = []
    total = len(frame)
    started = monotonic()
    print(f"[0/{total}] 启动固定期组单票 13+ 优化", flush=True)
    for index, item in enumerate(frame.itertuples(index=False), start=1):
        draw = str(item.draw_num)
        probs = [tuple(p) for p in json.loads(item.probs_json)]
        plan = solve_sfc14_any13(probs)
        baseline_plan = _z.solve_sfc14_rect1(probs, budget_yuan=4096)
        results = truths.get(draw, [])
        if plan is None or baseline_plan is None or len(results) != 14 or not all(value in ("3", "1", "0", "*") for value in results):
            raise ValueError(f"{draw} 缺少完整概率或赛果")
        baseline_p14, baseline_p13 = ticket_hit_probs(probs, baseline_plan)
        if abs(baseline_p14 - float(item.p_pred)) > 2e-5:
            raise AssertionError(f"{draw} 的重算 P(14) 与冻结票面不一致")
        if plan["p_pred_any13"] + 1e-10 < baseline_p13:
            raise AssertionError(f"{draw} 的优化 P(13+) 低于原票 P(13+)")
        hit = score_ticket(results, plan)
        rows.append({
            "season": int(item.season), "draw_num": draw, "budget_yuan": 4096,
            "stake_yuan": plan["stake_yuan"], "p_pred_any13": plan["p_pred_any13"],
            "p_pred_14": plan["p_pred_14"], "baseline_p_pred_14": baseline_p14,
            "baseline_p_pred_any13": baseline_p13,
            "p_pred_gain_vs_baseline": plan["p_pred_any13"] - baseline_p13, **hit,
        })
        if index % 10 == 0 or index == total:
            elapsed = monotonic() - started
            remaining = elapsed * (total - index) / index
            print(f"[{index}/{total}] 完成 {draw}；累计耗时 {elapsed:.1f}s，预计剩余 {remaining:.1f}s", flush=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=ANY13_COLUMNS).to_csv(output_path, index=False, encoding="utf-8-sig")
    return rows


def _group_indices(df: pd.DataFrame) -> list[np.ndarray]:
    return [ix for ix in df.groupby("draw_num", sort=False).indices.values()
            if len(ix) == 14 and _audit.z.in_zc_golden_window(df.sale.iloc[ix[0]])]


def run(first_year: int = 2023, last_year: int = 2026, out_dir: Path = OUT_DIR) -> list[dict[str, Any]]:
    """复用 T-185 回放的季前校准，输出固定 4096 元期组与逐预算重选结果。"""
    out_rows: list[dict[str, Any]] = []

    def review(year, df, training, probs, ww, op, ah, elo, plans, g9, g14):
        indices = _group_indices(df)
        _, _, valid, *_ = _z.zc_features(df)
        split = pd.Timestamp(year=year, month=7, day=1, tz="Asia/Shanghai")

        # 各预算分别用该季之前已开奖期次的 T-185 预测中位数定 Top50% 门槛。
        gates: dict[int, list[float]] = {budget: [] for budget in BUDGETS}
        for ix in indices:
            known = df.known.iloc[ix[0]]
            if df.year.iloc[ix[0]] >= year or pd.isna(known) or known >= split:
                continue
            if not valid[ix].all():
                continue
            ps = [tuple(probs[i]) for i in ix]
            for budget in BUDGETS:
                plan = _audit.z.solve_sfc14_rect1(ps, budget_yuan=budget)
                if plan is not None:
                    gates[budget].append(float(plan["p_pred"]))
        thresholds = {budget: float(np.median(values)) for budget, values in gates.items() if values}
        if len(thresholds) != len(BUDGETS):
            raise ValueError(f"{year} 季前任14预算门槛样本不足: {sorted(thresholds)}")

        baseline_rows: list[dict[str, Any]] = []
        for ix, ps, _, baseline_plan in plans:
            draw = str(df.draw_num.iloc[ix[0]])
            results = [str(df.result.iloc[i]) for i in ix]
            results_known = all(value in ("3", "1", "0", "*") for value in results)
            # 4096 元重选必须逐期复现原审计票面和放行决定。
            if valid[ix].all():
                check_plan = _z.solve_sfc14_rect1(ps, budget_yuan=4096)
                if baseline_plan is None or check_plan["selections"] != baseline_plan["selections"]:
                    raise AssertionError(f"{year} 期 {draw} 的 4096 元票面与原审计不一致")
                selected_by_threshold = check_plan["p_pred"] >= thresholds[4096]
                original_selected = check_plan["p_pred"] >= g14
                if selected_by_threshold != original_selected:
                    raise AssertionError(f"{year} 期 {draw} 的 4096 元重选与原审计放行不一致")
            fixed_selected = bool(baseline_plan and baseline_plan["p_pred"] >= g14 and results_known)
            probs_json = json.dumps([list(map(float, p)) if p is not None else None for p in ps],
                                    ensure_ascii=False, separators=(",", ":"))
            for budget in BUDGETS:
                plan = baseline_plan if budget == 4096 else _audit.z.solve_sfc14_rect1(ps, budget_yuan=budget)
                valid_plan = plan is not None
                hit = score_ticket(results, plan) if valid_plan and results_known else {
                    "first_hits": 0, "second_hits": 0, "hit_14": 0, "only_13": 0, "any_prize": 0, "black": 0,
                }
                fixed = {
                    "season": year, "draw_num": draw, "cohort": "fixed_4096", "budget_yuan": budget,
                    "selected": int(fixed_selected and valid_plan),
                    "stake_yuan": int(plan["stake_yuan"]) if fixed_selected and valid_plan else 0,
                    "p_pred": float(plan["p_pred"]) if valid_plan else None,
                    "probs_json": probs_json,
                    **hit,
                }
                reselected_is_selected = bool(valid_plan and plan["p_pred"] >= thresholds[budget]
                                              and valid[ix].all() and results_known)
                reselected = {
                    **fixed, "cohort": "reselected_top50",
                    "selected": int(reselected_is_selected),
                    "stake_yuan": int(plan["stake_yuan"]) if reselected_is_selected else 0,
                }
                if not reselected["selected"]:
                    reselected.update({"stake_yuan": 0, "first_hits": 0, "second_hits": 0,
                                       "hit_14": 0, "only_13": 0, "any_prize": 0, "black": 0})
                out_rows.extend((fixed, reselected))
                if budget == 4096:
                    if reselected["selected"] != fixed["selected"] or reselected["stake_yuan"] != fixed["stake_yuan"]:
                        raise AssertionError(f"{year} 期 {draw} 的 4096 元重选账本与固定生产期组不一致")
                    baseline_rows.append(fixed)
        # 该季固定期组须与审计文件当前生产 A 档 4096 元票面数量一致。
        if sum(r["selected"] for r in baseline_rows) != 0:
            print(f"[{year}] 固定 4096 元生产期组 {sum(r['selected'] for r in baseline_rows)} 期；"
                  f"各预算重选期数 " + ", ".join(
                      f"{budget}:{sum(r['selected'] for r in out_rows if r['season']==year and r['cohort']=='reselected_top50' and r['budget_yuan']==budget)}"
                      for budget in BUDGETS), flush=True)

    # 按现有 T-185 回放逐季构造训练、预测和门槛，回调只消费其冻结结果。
    # 该回放原入口也计算任9票；预算试验只需任14，临时替换为无票面空结果并在回放后恢复。
    solve_rj9_multi = _z.solve_rj9_multi_rects
    solve_rj9_single = _z.solve_rj9_rect1
    _z.solve_rj9_multi_rects = lambda *_args, **_kwargs: {"p_pred": 0.0, "selected_indices": [], "slips": []}
    _z.solve_rj9_rect1 = lambda *_args, **_kwargs: {"h0": 0.0}
    try:
        _audit.main(last_year=last_year, review=review, first_year=first_year)
    finally:
        _z.solve_rj9_multi_rects = solve_rj9_multi
        _z.solve_rj9_rect1 = solve_rj9_single
    out_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = out_dir / "sfc14_budget_ledger.csv"
    with ledger_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out_rows)
    challenge_rows = run_pair_challenge(ledger_path, out_dir / "sfc14_two_ticket_challenge.csv")
    any13_rows = run_any13_challenge(ledger_path, out_dir / "sfc14_atleast13_challenge.csv")
    _write_report(out_rows, out_dir / "sfc14_budget_report.md", first_year, last_year,
                  challenge_rows, any13_rows)
    return out_rows


def _write_report(rows: list[dict[str, Any]], report_path: Path, first_year: int, last_year: int,
                  challenge_rows: list[dict[str, Any]] | None = None,
                  any13_rows: list[dict[str, Any]] | None = None) -> None:
    lines = [
        "# 任14预算敏感性复核",
        "",
        f"评估区间：{first_year}–{last_year}；T-185 输入及季前概率校准复用 `audit_zc_production.py`。",
        "",
        "固定期组保留 4,096 元生产 A 档门槛选中的期次，仅改变每期预算后重组单张任14复式；重选期组按每档预算分别用对应季前训练期的预测中位数重新定 Top50% 门槛。两组都只比较同一套逐期预测与真实赛果。",
        "",
        "14 中、仅 13 中、任一奖、全未中分别统计；任一奖未中连续期数按赛季内已出票期次排序。成本按 `stake_yuan` 计。预测概率按各场概率乘积计算，依赖 14 场结果在给定模型概率下相互独立的假设。当前研究不计任14奖金和 ROI：既有回放未提供经过本研究核验的逐期任14实际奖金额。",
        "",
        "| 赛季 | 期组 | 预算（元） | 覆盖 | 新增任一奖 / 失去 | 新增 14 中 / 失去 | 14 中 | 仅 13 中 | 任一奖 | 全未中 | 最长连黑 | 总支出（元） | 平均支出（元） |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for year in sorted({r["season"] for r in rows}):
        year_rows = [r for r in rows if r["season"] == year]
        for cohort in ("fixed_4096", "reselected_top50"):
            cr = [r for r in year_rows if r["cohort"] == cohort]
            baseline = [r for r in cr if r["budget_yuan"] == 4096]
            for budget in BUDGETS:
                br = [r for r in cr if r["budget_yuan"] == budget]
                s = summarize(br)
                delta = compare_hits(br, baseline)
                lines.append(
                    f"| {year} | {cohort} | {budget} | {s['issues']} | "
                    f"{delta['new_any']} / {delta['lost_any']} | {delta['new_first']} / {delta['lost_first']} | "
                    f"{s['hit_14']} | {s['only_13']} | {s['any_prize']} | {s['black']} | "
                    f"{s['longest_black']} | {s['stake_yuan']} | {s['mean_stake_yuan']:.1f} |"
                )
    for cohort in ("fixed_4096", "reselected_top50"):
        cr = [r for r in rows if r["cohort"] == cohort and r["budget_yuan"] == 4096]
        for budget in BUDGETS:
            br = [r for r in rows if r["cohort"] == cohort and r["budget_yuan"] == budget]
            s = summarize(br)
            delta = compare_hits(br, cr)
            lines.append(
                f"| 合计 | {cohort} | {budget} | {s['issues']} | "
                f"{delta['new_any']} / {delta['lost_any']} | {delta['new_first']} / {delta['lost_first']} | "
                f"{s['hit_14']} | {s['only_13']} | {s['any_prize']} | {s['black']} | "
                f"{s['longest_black']} | {s['stake_yuan']} | {s['mean_stake_yuan']:.1f} |"
            )
    challenge_rows = challenge_rows or []
    s = summarize(challenge_rows)
    lines.extend([
        "",
        "## 两票等预算挑战",
        "",
        "在固定 4096 元生产期组的每期，取 14 场中最高单项概率最低的一场作为最难场；第一票固定该场首选，第二票固定次选，两票在该场结果上互斥。其余 13 场分别用生产任14 DP 配票，每票预算上限 2048 元，组合总上限 4096 元。该构造可解释且不重复覆盖，但只按最难场拆分，不是两票并集的全局最优解。",
        "",
        "挑战统计按两票合并：有任一张中 14 算 14 中；否则任一张中 13 算仅 13 中。每票实际支出可能低于 2048 元；两票合计成本计入下表。奖金与 ROI 不纳入。",
        "",
        "| 期组 | 覆盖 | 14 中 | 仅 13 中 | 任一奖 | 全未中 | 最长连黑 | 总支出（元） | 平均支出（元） |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| 两张 2048 元互斥票 | {s['issues']} | {s['hit_14']} | {s['only_13']} | {s['any_prize']} | "
        f"{s['black']} | {s['longest_black']} | {s['stake_yuan']} | {s['mean_stake_yuan']:.1f} |",
        "",
    ])
    any13_rows = any13_rows or []
    a13 = summarize(any13_rows)
    mean_any13 = float(np.mean([r["p_pred_any13"] for r in any13_rows])) if any13_rows else 0.0
    mean_base_any13 = float(np.mean([r["baseline_p_pred_any13"] for r in any13_rows])) if any13_rows else 0.0
    mean_gain = float(np.mean([r["p_pred_gain_vs_baseline"] for r in any13_rows])) if any13_rows else 0.0
    lines.extend([
        "",
        "### 单票 13+ 概率优化",
        "",
        "预算仍为每期最多 4096 元；动态规划按注数保存 `(P(14), P(至少 13))` 非支配状态，逐场按 `new_all=all×q`、`new_any=any×q+all×(1−q)` 递推，并最大化最终至少 13 场命中概率。逐期核验均不低于原单票按相同场次独立假设重算的 P(13+)；此为重新组合的单张复式研究票。",
        "",
        "| 期组 | 覆盖 | 14 中 | 仅 13 中 | 任一奖 | 全未中 | 最长连黑 | 总支出（元） | 平均支出（元） | 原票平均 P(13+) | 优化票平均 P(13+) | 平均 P(13+) 增量 |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| 单票最大化 13+ | {a13['issues']} | {a13['hit_14']} | {a13['only_13']} | {a13['any_prize']} | "
        f"{a13['black']} | {a13['longest_black']} | {a13['stake_yuan']} | {a13['mean_stake_yuan']:.1f} | "
        f"{mean_base_any13:.6f} | {mean_any13:.6f} | {mean_gain:.6f} |",
        "",
        "| 赛季 | 挑战 | 覆盖 | 14 中 | 仅 13 中 | 任一奖 | 全未中 | 总支出（元） |",
        "|---:|:---|---:|---:|---:|---:|---:|---:|",
    ])
    season_set = {int(r["season"]) for r in any13_rows} | {int(r["season"]) for r in challenge_rows}
    for year in sorted(season_set):
        for label, challenge in (("单票 13+", any13_rows), ("两张 2048 元", challenge_rows)):
            yr = [r for r in challenge if int(r["season"]) == year]
            st = summarize(yr)
            lines.append(
                f"| {year} | {label} | {st['issues']} | {st['hit_14']} | {st['only_13']} | "
                f"{st['any_prize']} | {st['black']} | {st['stake_yuan']} |"
            )
    lines.extend([
        "",
        "单票 13+ 逐期结果见 `sfc14_atleast13_challenge.csv`；两票逐期结果见 `sfc14_two_ticket_challenge.csv`；预算逐期结果见 `sfc14_budget_ledger.csv`。",
        "",
    ])
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="T-185 任14预算敏感性复核")
    parser.add_argument("--first-year", type=int, default=2023)
    parser.add_argument("--last-year", type=int, default=2026)
    args = parser.parse_args()
    run(args.first_year, args.last_year)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

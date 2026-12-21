"""M3 独立产品评估卡：只读已准入、已结算的冻结配对，不是生产报表或晋级证据。

一行代表同一合法机会：Big5 按比赛/玩法/方向，WW/JC 按整票，ZC 按期。
调用方须先核实共同合法样本、结算、北京销售日、分层归属及 ZC 截售快照；
本模块不推断这些来源，不以候选是否有选单决定样本是否进入配对。
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date
import json
from numbers import Integral, Real
from typing import Any, Iterable, Mapping

import numpy as np

from v4.infrastructure.eval_protocol import probability_diagnostics, score_diagnostics
from v4.legacy.m3_protocol import COMPARISON_SEASONS, DEV_SEASONS, PRODUCTS, STRESS_SEASON

_PRODUCT_METRICS = {
    "big5_early": ("early_1900", "fixture_opportunity", "unbeaten_rate", "pure_units"),
    "big5_live": ("live_t20", "fixture_opportunity", "unbeaten_rate", "pure_units"),
    "ww_win_dd": ("early_1900", "settled_ticket", "hit_rate", "ticket_net_return"),
    "jc_big5_2x1": ("early_1900", "settled_2x1_ticket", "ticket_hit_rate", "ticket_net_return"),
    "zc_leadgen": ("sale_end_minus_180m", "settled_issue", "issue_hit_rate", "issue_net_return"),
}
BIG5 = ("big5_early", "big5_live")
ARMS = ("baseline", "candidate")
SEED, N_DRAWS, CONFIDENCE = 42, 2000, 0.95


def _require(row: Mapping, name: str) -> Any:
    if name not in row:
        raise ValueError(f"missing field: {name}")
    return row[name]


def _number(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _choice(value: Any, options: tuple, name: str) -> Any:
    if not isinstance(value, str) or value not in options:
        raise ValueError(f"{name} must be one of {options}")
    return value


def _normalize(row: Mapping, product: str, zc_game: str | None = None) -> dict:
    if not isinstance(row, Mapping):
        raise ValueError("opportunity must be a mapping")
    key = _require(row, "unit_id")
    if (isinstance(key, (bool, np.bool_)) or not isinstance(key, Integral)
            or not 0 < int(key) <= np.iinfo(np.int64).max):
        raise ValueError("unit_id must be a positive int64")
    opportunity = _require(row, "opportunity_id")
    if not isinstance(opportunity, str) or not opportunity.strip() or opportunity.strip() != opportunity:
        raise ValueError("opportunity_id must be a non-empty canonical string")
    sales_day = _require(row, "sales_day")
    if not isinstance(sales_day, str):
        raise ValueError("sales_day must be an ISO date string")
    day = date.fromisoformat(sales_day)
    if day.isoformat() != sales_day:
        raise ValueError("sales_day must have YYYY-MM-DD format")

    # 截止时钟之外已结算的事实是共同结果；WW 的 None 仅表示已知走单，不是未结算。
    outcome = _require(row, "outcome")
    if not isinstance(outcome, (bool, np.bool_)) and not (product == "ww_win_dd" and outcome is None):
        raise ValueError("outcome must be boolean (WW allows None for settled pushes)")
    result = {
        "unit_id": np.int64(key), "opportunity_id": opportunity, "sales_day": sales_day,
        "quarter": f"{day.year}-Q{(day.month - 1) // 3 + 1}",
        "season": _choice(_require(row, "season"), DEV_SEASONS + (STRESS_SEASON,), "season"),
        "domain": _choice(_require(row, "domain"), ("big5", "non_big5"), "domain"),
        "competition": _choice(_require(row, "competition"), ("cup", "league"), "competition"),
        "outcome": None if outcome is None else bool(outcome),
    }
    if product == "ww_win_dd":
        result["event"] = _choice(_require(row, "event"), ("win", "double_draw"), "event")
    if product == "zc_leadgen":
        if _require(row, "zc_game") != zc_game:
            raise ValueError("zc_game differs from the registered issue track")
        golden = _require(row, "golden_issue")
        if not isinstance(golden, (bool, np.bool_)):
            raise ValueError("golden_issue must be explicit")
        result["golden_issue"] = bool(golden)
    if product in BIG5:
        target = _require(row, "prediction_target")
        if not isinstance(target, (bool, np.bool_, Integral)) or target not in (0, 1):
            raise ValueError("prediction_target must be the common binary probability event")
        result["prediction_target"] = np.int8(target)

    for arm in ARMS:
        evidence = _require(row, arm)
        if not isinstance(evidence, Mapping):
            raise ValueError(f"{arm} must be a mapping")
        selected = _require(evidence, "selected")
        if not isinstance(selected, (bool, np.bool_)):
            raise ValueError("selected must explicitly be true or false")
        arm_data = {"selected": bool(selected), "payoff": None, "stake": None}
        if selected:
            arm_data["payoff"] = _number(_require(evidence, "payoff"), "payoff")
            if product in ("jc_big5_2x1", "zc_leadgen"):
                stake = _number(_require(evidence, "stake"), "stake")
                if stake <= 0 or (product == "jc_big5_2x1" and stake != 1000):
                    raise ValueError("stake must be positive; JC uses 1000 for the whole ticket")
                arm_data["stake"] = stake
        elif evidence.get("payoff") is not None or evidence.get("stake") is not None:
            raise ValueError("an unselected opportunity cannot have a realized payoff or stake")
        if product in BIG5:
            arm_data["score"] = _number(_require(evidence, "score"), "score")
            probability = _require(evidence, "probability")
            if probability is not None:
                probability = _number(probability, "probability")
            if probability is not None and not 0 <= probability <= 1:
                raise ValueError("probability must be in [0, 1]")
            arm_data["probability"] = probability
        result[arm] = arm_data
    return result


def _accuracy_counts(rows: list[dict], arm: str) -> tuple[int, int]:
    # ZC 主尺独立计算同线黄金期，不用普通期扩充命中分母。
    outcomes = [r["outcome"] for r in rows if r[arm]["selected"]
                and r["outcome"] is not None and r.get("golden_issue", True)]
    return sum(outcomes), len(outcomes)


def _arm_metrics(rows: list[dict], product: str, arm: str, k: int) -> dict:
    _, _, accuracy, returns = _PRODUCT_METRICS[product]
    wins, n = _accuracy_counts(rows, arm)
    selected = [r for r in rows if r[arm]["selected"]]
    daily = defaultdict(float)
    for r in selected:
        daily[r["sales_day"]] += r[arm]["payoff"]
    # 回撤按完整销售日结算总额，含初始 0；不根据同日行的任意排序算腿级回撤。
    equity = np.r_[0.0, np.cumsum([daily[d] for d in sorted(daily)], dtype=np.float64)]
    metrics = {
        "selected": len(selected), "accuracy_denominator": n, accuracy: wins / n if n else None,
        returns: float(equity[-1]), "daily_max_drawdown": float(np.max(np.maximum.accumulate(equity) - equity)),
    }
    if product == "ww_win_dd":
        metrics["settled_pushes"] = len(selected) - n
        # 命中日分母仅含有已结算有效单的销售日；仅走单日单列，无单日为轮空。
        active_days = {r["sales_day"] for r in selected if r["outcome"] is not None}
        selected_days = {r["sales_day"] for r in selected}
        winning_days = {r["sales_day"] for r in selected if r["outcome"] is True}
        metrics.update({
            "winning_active_day_rate": len(winning_days) / len(active_days) if active_days else None,
            "winning_active_days": len(winning_days),
            "winning_active_day_denominator": len(active_days),
            "push_only_days": len(selected_days - active_days),
            "no_selection_days": len({r["sales_day"] for r in rows} - selected_days),
        })
    if product in ("jc_big5_2x1", "zc_leadgen"):
        metrics["stake"] = sum(r[arm]["stake"] for r in selected)
    if product == "zc_leadgen":
        golden = [r for r in selected if r["golden_issue"]]
        golden_stake = sum(r[arm]["stake"] for r in golden)
        metrics.update({"golden_stake": golden_stake, "selected_golden_issues": n,
                        "selected_non_golden_issues": len(selected) - n,
                        "golden_stake_per_winning_issue": golden_stake / wins if wins else None})
        # 以共同合法黄金期为连续分母；当期未选也是未中奖，普通期不参与也不截断。
        legal_golden = [r for r in rows if r["golden_issue"]]
        current = longest = 0
        for r in legal_golden:
            current = 0 if r[arm]["selected"] and r["outcome"] else current + 1
            longest = max(longest, current)
        metrics["legal_golden_issues"] = len(legal_golden)
        metrics["longest_no_win_issue_streak"] = longest if legal_golden else None
    if product not in BIG5:
        return metrics

    # 同场最多一个候选，且两臂均凑足同一个 K。不足不补单；概率事件与策略不败分开。
    ranked = sorted(rows, key=lambda r: (-r[arm]["score"], r["unit_id"], r["opportunity_id"]))
    top = {}
    for r in ranked:
        top.setdefault(r["unit_id"], r["outcome"])
        if len(top) == k:
            break
    target = np.array([r["prediction_target"] for r in rows], dtype=np.int8)
    scores = np.array([r[arm]["score"] for r in rows], dtype=np.float64)
    varied = len(rows) > 1 and np.ptp(scores) > 0 and np.ptp(target) > 0
    metrics.update({
        "ic": float(np.corrcoef(scores, target)[0, 1]) if varied else None,
        "rank_ic": score_diagnostics(scores, target, ())["spearman_rank_ic"] if varied else None,
        "log_loss": None, "brier": None,
        "top_k": {"k": k, "status": "OK" if len(top) == k else "NOT_COMPARABLE_AT_K",
                  "unbeaten_rate": sum(top.values()) / k if len(top) == k else None},
    })
    probabilities = [r[arm]["probability"] for r in rows if r[arm]["probability"] is not None]
    metrics["probability_status"] = "NOT_PROVIDED" if rows else "INSUFFICIENT_EVIDENCE"
    if probabilities:
        if len(probabilities) != len(rows):
            raise ValueError(f"{arm} true probabilities must cover the whole comparison scope")
        metrics["probability_status"] = "AVAILABLE"
        probability = probability_diagnostics(probabilities, target)
        metrics.update({name: probability[name] for name in ("log_loss", "brier")})
    return metrics


def _summary(rows: list[dict], product: str, k: int, floor: float | None = None) -> dict:
    summary = {"eligible": len(rows), **{arm: _arm_metrics(rows, product, arm, k) for arm in ARMS}}
    if floor is not None:
        baseline, candidate = (summary[arm]["selected"] for arm in ARMS)
        ratio = candidate / baseline if baseline else None
        status = "INSUFFICIENT_EVIDENCE" if ratio is None else ("WARN" if ratio < floor else "OK")
        summary["coverage"] = {"candidate_over_baseline": ratio, "watch_line": floor, "status": status}
    return summary


def _paired_ci(rows: list[dict]) -> dict:
    """区块同抽同日，但逐臂重算命中分母，不用逐行差值混淆两臂出单量。"""
    by_day = defaultdict(list)
    for r in rows:
        by_day[r["sales_day"]].append(r)
    blocks = np.asarray([
        [(*_accuracy_counts(by_day[day], arm), sum(
            r[arm]["payoff"] for r in by_day[day] if r[arm]["selected"]
        )) for arm in ARMS]
        for day in sorted(by_day)
    ], dtype=np.float64)
    rng = np.random.default_rng(SEED)
    accuracy, payoff = [], []
    if len(blocks) >= 2:
        for _ in range(N_DRAWS):
            a, b = blocks[rng.integers(0, len(blocks), len(blocks))].sum(axis=0)
            payoff.append(b[2] - a[2])
            if a[1] and b[1]:
                accuracy.append(b[0] / b[1] - a[0] / a[1])

    def summarize(draws: list[float], point: float | None) -> dict:
        lo, hi = np.quantile(draws, ((1 - CONFIDENCE) / 2, (1 + CONFIDENCE) / 2)) if draws else (None, None)
        return {"difference": point, "ci_low": float(lo) if lo is not None else None,
                "ci_high": float(hi) if hi is not None else None, "draws_used": len(draws),
                "draws_undefined": N_DRAWS - len(draws)}

    a, b = blocks.sum(axis=0) if len(blocks) else np.zeros((2, 3))
    return {
        "unit": "sales_day", "seed": SEED, "n_resamples": N_DRAWS,
        "confidence_level": CONFIDENCE, "blocks": len(blocks), "direction": "candidate_minus_baseline",
        "accuracy": summarize(accuracy, float(b[0] / b[1] - a[0] / a[1]) if a[1] and b[1] else None),
        "return": summarize(payoff, float(b[2] - a[2]) if len(blocks) else None),
    }


_STABILITY = {
    "big5_early": ("daily_max_drawdown", False, "DAILY_DRAWDOWN_WORSENED"),
    "big5_live": ("daily_max_drawdown", False, "DAILY_DRAWDOWN_WORSENED"),
    "ww_win_dd": ("winning_active_day_rate", True, "WW_WINNING_ACTIVE_DAY_RATE_DECLINED"),
    "jc_big5_2x1": ("daily_max_drawdown", False, "DAILY_DRAWDOWN_WORSENED"),
    "zc_leadgen": ("longest_no_win_issue_streak", False, "ZC_NO_WIN_ISSUE_STREAK_WORSENED"),
}


def _decision(product: str, dev: dict, seasons: dict, ci: dict, accuracy_margin: float | None) -> dict:
    stability_metric, higher_is_better, stability_reject = _STABILITY[product]
    a, b = (dev[arm][stability_metric] for arm in ARMS)
    stability_delta = (b - a if higher_is_better else a - b) if a is not None and b is not None else None
    rejection = []
    if stability_delta is not None and stability_delta < 0:
        rejection.append(stability_reject)

    # JC 先看整票实赔净额及其日级回撤；命中及其配对区间仍输出，但不参与此判断。
    if product == "jc_big5_2x1":
        paid = ci["return"]
        if paid["difference"] is not None and paid["difference"] < 0:
            rejection.append("JC_NET_TICKET_RETURN_DECLINED")
        if rejection:
            return {"status": "REJECT", "reasons": rejection}
        hold = []
        if any(not s["eligible"] for s in seasons.values()):
            hold.append("DEV_SEASON_EVIDENCE_INCOMPLETE")
        if not dev["baseline"]["selected"]:
            hold.append("JC_B1_SETTLED_TICKET_EVIDENCE_INCOMPLETE")
        if paid["ci_low"] is None or paid["draws_undefined"]:
            hold.append("PAIRED_NET_RETURN_EVIDENCE_INCOMPLETE")
        return {"status": "HOLD" if hold else "PASS", "reasons": hold}

    delta = ci["accuracy"]["difference"]
    if delta is not None and delta < 0:
        rejection.insert(0, "ACCURACY_DECLINED")
    if rejection:
        return {"status": "REJECT", "reasons": rejection}
    hold = []
    if stability_delta is None:
        hold.append("PRODUCT_STABILITY_EVIDENCE_INCOMPLETE")
    if any(not s[arm]["accuracy_denominator"] for s in seasons.values() for arm in ARMS):
        hold.append("DEV_SEASON_EVIDENCE_INCOMPLETE")
    if accuracy_margin is None:
        hold.append("B1_ACCURACY_MARGIN_NOT_LOCKED")
    lower = ci["accuracy"]["ci_low"]
    # 缺有效分母的重抽样不得当作 0，也不以仅留下的有利子集证明非劣。
    if lower is None or ci["accuracy"]["draws_undefined"]:
        hold.append("PAIRED_ACCURACY_CI_INCOMPLETE")
    elif accuracy_margin is not None and lower < -accuracy_margin:
        hold.append("ACCURACY_NONINFERIORITY_NOT_SHOWN")
    if delta == 0 and stability_delta == 0:
        if product == "zc_leadgen":
            cost_a, cost_b = (dev[arm]["golden_stake_per_winning_issue"] for arm in ARMS)
            if cost_a is None or cost_b is None:
                hold.append("ZC_COST_PER_WIN_EVIDENCE_INCOMPLETE")
            elif cost_b > cost_a:
                hold.append("ZC_COST_PER_WIN_WORSENED_WITH_NO_UPSTREAM_IMPROVEMENT")
        elif ci["return"]["difference"] < 0:
            hold.append("RETURN_DECLINED_WITH_NO_UPSTREAM_IMPROVEMENT")
    return {"status": "HOLD" if hold else "PASS", "reasons": hold}


def build_eval_card(product: str, opportunities: Iterable[Mapping], *, top_k: int = 10,
                    zc_game: str | None = None, accuracy_margin: float | None = None) -> dict:
    """按一条产品线构建 JSON 安全卡。accuracy_margin 未经 B1 锁定时保持 None。

    每个 baseline / candidate 显式提交 selected；payoff 是已结算的纯 unit / 整票、
    整期净额。Big5 提交全合法池 score/probability，outcome 是策略不败，不能替代
    prediction_target；仅有裸分时全臂 probability 填 None，不伪造概率。ZC 任9 /
    任14 各自调用，逐行声明子线和黄金期，不拼接预算或期级分母。
    JC 命中率和命中区间仅供解释，accuracy_margin 不改变 JC 判断。
    """
    if product not in PRODUCTS:
        raise ValueError(f"unknown product: {product}")
    if product == "zc_leadgen":
        _choice(zc_game, ("rj9", "sfc14"), "zc_game")
    elif zc_game is not None:
        raise ValueError("zc_game is only valid for ZC")
    if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, Integral) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    k = int(top_k)
    if accuracy_margin is not None:
        accuracy_margin = _number(accuracy_margin, "accuracy_margin")
        if not 0 <= accuracy_margin <= 1:
            raise ValueError("accuracy_margin must be in [0, 1]")

    rows = sorted((_normalize(row, product, zc_game) for row in opportunities),
                  key=lambda r: (r["sales_day"], r["unit_id"], r["opportunity_id"]))
    keys = [(r["unit_id"], r["opportunity_id"]) if product in BIG5 else r["unit_id"] for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate canonical opportunity or settlement unit")

    dev = [r for r in rows if r["season"] in DEV_SEASONS]
    summary = _summary(dev, product, k, floor=0.90)
    seasons = {s: _summary([r for r in dev if r["season"] == s], product, k, floor=0.80) for s in DEV_SEASONS}
    comparison = _summary([r for r in dev if r["season"] in COMPARISON_SEASONS], product, k)
    stress = _summary([r for r in rows if r["season"] == STRESS_SEASON], product, k)
    ci = _paired_ci(dev)
    slices = {}
    for key, labels in (
        ("domain", ("big5", "non_big5")), ("competition", ("cup", "league")),
        ("quarter", sorted({r["quarter"] for r in dev})),
        ("event", ("win", "double_draw") if product == "ww_win_dd" else ()),
    ):
        slices[key] = {label: _summary([r for r in dev if r[key] == label], product, k) for label in labels}
    clock, unit, accuracy, returns = _PRODUCT_METRICS[product]
    return {
        "scope": "diagnostic_only", "product": product, "clock": clock, "settlement_unit": unit,
        "zc_game": zc_game, "accuracy_metric": accuracy, "return_metric": returns,
        "stability_metric": _STABILITY[product][0],
        "accuracy_role": "diagnostic_only" if product == "jc_big5_2x1" else "decision",
        "dev": {"seasons": seasons, "total": summary, "slices": slices, "paired_ci": ci},
        "v34_comparison": {"seasons": list(COMPARISON_SEASONS), "total": comparison},
        "stress": {"season": STRESS_SEASON, "role": "exposed_stress_only",
                   "tuning_allowed": False, "selection_allowed": False, "promotion_allowed": False,
                   "eligible_for_decision": False, "total": stress},
        "decision": _decision(product, summary, seasons, ci, accuracy_margin),
        "accuracy_margin": accuracy_margin,
    }


def render_eval_card(card: dict, *, format: str = "json") -> str:
    """同一诊断卡输出严格 JSON 或 Markdown；不合成五线总分。"""
    if format == "json":
        return json.dumps(card, ensure_ascii=False, allow_nan=False, indent=2)
    if format != "markdown":
        raise ValueError("format must be json or markdown")
    lines = [f"# {card['product']} · M3 评估卡", "",
             f"- 决策时钟：`{card['clock']}`", f"- 结算单位：`{card['settlement_unit']}`",
             f"- Dev 非劣效诊断：**{card['decision']['status']}**（非晋级/生产验收）"]
    if card["zc_game"]:
        lines.append(f"- ZC 子线：`{card['zc_game']}`")
    lines.extend(f"- {reason}" for reason in card["decision"]["reasons"])

    def add(label: str, section: dict) -> None:
        lines.extend(("", f"### {label}", "",
                      f"- 合法机会：{section['eligible']}"))
        for arm in ARMS:
            metrics = "; ".join(f"{k}={v}" for k, v in section[arm].items())
            lines.append(f"- {arm}：{metrics}")
        if "coverage" in section:
            coverage = section["coverage"]
            lines.append(f"- 覆盖观察：{coverage['status']}（候选/B1：{coverage['candidate_over_baseline']}）")

    add("四季 Dev", card["dev"]["total"])
    for season, section in card["dev"]["seasons"].items():
        add(season, section)
    for dimension, breakdown in card["dev"]["slices"].items():
        for label, section in breakdown.items():
            add(f"{dimension}/{label}", section)
    lines.extend(("", f"- Dev 配对区间（候选减基线）：{json.dumps(card['dev']['paired_ci'], allow_nan=False)}"))
    add("V3.4 历史对账（2023-24 至 2025-26）", card["v34_comparison"]["total"])
    add("2026-27 仅暴露压测，不参与评比、选参或晋级", card["stress"]["total"])
    return "\n".join(lines) + "\n"

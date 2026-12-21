"""复用固定 RawOOF 的五线诊断卡；不训练、不选参、不加载生产资产。

每次只处理一个产品/一期配方的冻结预测。调用方负责核验合法报价与成熟结算，
机会行的 opportunity_id 必须是预测快照里的完整 row_id，而非按列表位置对齐。
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from numbers import Integral
import re

import numpy as np
from scipy.stats import spearmanr

from v4.legacy import m3_eval_cards as legacy
from v4.infrastructure.eval_protocol import probability_diagnostics
from v4.infrastructure.fast_bootstrap import paired_cluster_bootstrap
from v4.legacy.m3_postprocess import FixedPrediction, StrategyReceipt, compare_fixed
from v4.legacy.m3_protocol import COMPARISON_SEASONS, DEV_SEASONS, STRESS_SEASON


@dataclass(frozen=True)
class StrategyArm:
    """已冻结策略（含阈值）的零重训收据；每个机会显式提交 selected。"""

    receipt: StrategyReceipt
    by_opportunity: Mapping[str, Mapping]


@dataclass(frozen=True)
class StressSlice:
    """预先冻结的暴露季诊断；不执行策略，也不参与 Dev 决策。"""

    prediction: FixedPrediction
    opportunities: Iterable[Mapping]
    arms: Sequence[StrategyArm]


def _fixed_rows(prediction: FixedPrediction, opportunities: Iterable[Mapping], seasons: tuple,
                zc_game: str | None) -> list[dict]:
    raw = prediction.raw
    snapshot = raw.snapshot
    if (snapshot.phase != "predict" or not set(raw.seasons) <= set(seasons)
            or len(prediction.scaled) != len(snapshot.rows)
            or (prediction.probability is not None and len(prediction.probability) != len(snapshot.rows))):
        raise ValueError("only aligned frozen prediction rows from the declared seasons are allowed")
    by_id = {row.row_id: i for i, row in enumerate(snapshot.rows)}
    day_ids = {}
    rows = []
    for fact in opportunities:
        if not isinstance(fact, Mapping):
            raise ValueError("opportunity must be a mapping")
        index = by_id.pop(legacy._require(fact, "opportunity_id"), None)
        if index is None or fact.get("season") != raw.seasons[index]:
            raise ValueError("legal opportunity roster does not match the fixed prediction identity/season")
        score = prediction.scaled[index]
        probability = None if prediction.probability is None else prediction.probability[index]
        frozen = {"selected": False, "score": score, "probability": probability}
        row = legacy._normalize({**fact, "baseline": frozen, "candidate": frozen},
                                snapshot.product, zc_game)
        day = row["sales_day"]
        if day not in day_ids:
            day_ids[day] = np.int64(date.fromisoformat(day).toordinal())
        row["day_id"] = day_ids[day]
        if snapshot.product in (*legacy.BIG5, "ww_win_dd"):
            if snapshot.rows[index].fixture_ids != (row["unit_id"],):
                raise ValueError("fixture ID does not match the prediction opportunity")
        rows.append(row)
    if by_id:
        raise ValueError("legal opportunity roster is missing fixed prediction keys; no implicit nonselection")
    rows.sort(key=lambda r: (r["sales_day"], r["unit_id"], r["opportunity_id"]))
    if snapshot.product not in legacy.BIG5 and len({r["unit_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate settlement unit")
    return rows


def _picked(row: dict, evidence: Mapping, product: str) -> dict:
    # 分数与概率取自冻结预测，策略收据只能改变是否出单及其结算。
    selected = evidence.get("selected")
    if not isinstance(selected, (bool, np.bool_)):
        raise ValueError("selected must explicitly be true or false")
    result = {**row["baseline"], "selected": bool(selected)}
    if selected:
        result["payoff"] = legacy._number(evidence.get("payoff"), "payoff")
        if product in ("jc_big5_2x1", "zc_leadgen"):
            stake = legacy._number(evidence.get("stake"), "stake")
            if stake <= 0 or (product == "jc_big5_2x1" and stake != 1000):
                raise ValueError("stake must be positive; JC uses 1000 for the whole ticket")
            result["stake"] = stake
    elif evidence.get("payoff") is not None or evidence.get("stake") is not None:
        raise ValueError("an unselected opportunity cannot have a realized payoff or stake")
    return result


def _prediction_metrics(rows: list[dict], ordered: list[dict], k: int) -> dict:
    score = np.asarray([r["baseline"]["score"] for r in rows], dtype=np.float64)
    outcome = np.asarray([r["prediction_target"] for r in rows], dtype=np.int8)
    varied = len(rows) > 1 and np.ptp(score) > 0 and np.ptp(outcome) > 0
    top = {}
    for row in ordered:
        top.setdefault(row["unit_id"], row["outcome"])
        if len(top) == k:
            break
    p = [r["baseline"]["probability"] for r in rows]
    result = {
        "ic": float(np.corrcoef(score, outcome)[0, 1]) if varied else None,
        # 组内秩不能用全局秩替代；Top-K 的稳定排序可复用。
        "rank_ic": float(spearmanr(score, outcome).statistic) if varied else None,
        "log_loss": None, "brier": None,
        "probability_status": "NOT_PROVIDED" if rows else "INSUFFICIENT_EVIDENCE",
    }
    if any(value is not None for value in p):
        if any(value is None for value in p):
            raise ValueError("fixed probabilities must cover the whole comparison scope")
        diagnostics = probability_diagnostics(p, outcome)
        result.update({name: diagnostics[name] for name in ("log_loss", "brier")})
        result["probability_status"] = "AVAILABLE"
    result["top_k"] = {"k": k, "status": "OK" if len(top) == k else "NOT_COMPARABLE_AT_K",
                       "unbeaten_rate": sum(top.values()) / k if len(top) == k else None}
    return result


def _quality_index(rows: list[dict], product: str, k: int, *, stress: bool = False):
    groups = defaultdict(list)
    ranks = defaultdict(list)
    memberships = {}
    for row in rows:
        tags = [("total", "")]
        if not stress:
            tags.extend((axis, row[axis]) for axis in ("season", "domain", "competition", "quarter"))
            if row["season"] in COMPARISON_SEASONS:
                tags.append(("comparison", ""))
            if product == "ww_win_dd":
                tags.append(("event", row["event"]))
        memberships[row["opportunity_id"]] = tags
        for tag in tags:
            groups[tag].append(row)
    # 全机会池仅排一次；各切面依稳定排名顺序切入，为所有策略共享。
    if product in legacy.BIG5:
        for row in sorted(rows, key=lambda r: (-r["baseline"]["score"], r["unit_id"], r["opportunity_id"])):
            for tag in memberships[row["opportunity_id"]]:
                ranks[tag].append(row)
    quality = {tag: _prediction_metrics(group, ranks[tag], k) for tag, group in groups.items()
               if product in legacy.BIG5}
    return groups, quality


def _arm_summary(group: list[dict], picked: Mapping[str, dict], product: str, k: int,
                 quality: dict | None) -> dict:
    if product not in legacy.BIG5:
        rows = [{**row, "candidate": picked[row["opportunity_id"]]} for row in group]
        return legacy._arm_metrics(rows, product, "candidate", k)
    # 沿用旧 Big5 结算与逐日回撤口径，避免每个策略重算预测排序／指标。
    daily = defaultdict(float)
    selected = wins = 0
    for row in group:
        action = picked[row["opportunity_id"]]
        if action["selected"]:
            selected += 1
            wins += row["outcome"]
            daily[row["sales_day"]] += action["payoff"]
    equity = np.r_[0.0, np.cumsum([daily[day] for day in sorted(daily)], dtype=np.float64)]
    return {"selected": selected, "accuracy_denominator": selected,
            "unbeaten_rate": wins / selected if selected else None,
            "pure_units": float(equity[-1]),
            "daily_max_drawdown": float(np.max(np.maximum.accumulate(equity) - equity)),
            **(quality if quality is not None else _prediction_metrics([], [], k))}


def _day_totals(rows: list[dict], picked: Mapping[str, dict]) -> np.ndarray:
    days = defaultdict(lambda: [0., 0., 0.])
    for row in rows:
        totals = days[row["day_id"]]
        action = picked[row["opportunity_id"]]
        if action["selected"]:
            totals[2] += action["payoff"]
            if row["outcome"] is not None and row.get("golden_issue", True):
                totals[0] += row["outcome"]
                totals[1] += 1
    return np.asarray([days[day] for day in sorted(days)], dtype=np.float64).reshape(-1, 3)


def _paired(days: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    n, seed, confidence = legacy.N_DRAWS, legacy.SEED, legacy.CONFIDENCE
    keys = ("difference", "ci_low", "ci_high", "draws_used", "draws_undefined")

    def summary(numerators, denominators=None):
        totals = numerators.sum(axis=0)
        if denominators is not None:
            counts = denominators.sum(axis=0)
            point = float(totals[1] / counts[1] - totals[0] / counts[0]) if counts.all() else None
        else:
            point = float(totals[1] - totals[0]) if len(days) else None
        # 旧卡只有两天或以上才抽样；观察分母为 0 时所有命中率抽样均未定义。
        if len(days) < 2 or point is None:
            return dict(zip(keys, (point, None, None, 0, n), strict=True))
        result = paired_cluster_bootstrap(days, numerators, denominators, n_resamples=n, seed=seed,
                                          confidence_level=confidence, zero_denominator="report")
        return {key: result[key] for key in keys}

    return {"unit": "sales_day", "seed": seed, "n_resamples": n, "confidence_level": confidence,
            "blocks": len(days), "direction": "candidate_minus_baseline",
            "accuracy": summary(np.column_stack((a[:, 0], b[:, 0])), np.column_stack((a[:, 1], b[:, 1]))),
            "return": summary(np.column_stack((a[:, 2], b[:, 2])))}


def build_eval_cards_fast(
    prediction: FixedPrediction,
    opportunities: Iterable[Mapping],
    arms: Sequence[StrategyArm],
    *,
    baseline_id: str,
    top_k: int = 10,
    zc_game: str | None = None,
    accuracy_margin: float | None = None,
    expected_quarters: Sequence[str] = (),
    stress: StressSlice | None = None,
) -> dict[str, dict]:
    """返回 challenger→独立诊断卡；输入为整池及每臂已执行的策略/阈值结果。

    预测可由 predict_postprocess 对冻结参数和缓存 RawOOF 生成一次；此处调用
    compare_fixed 校验全臂同一预测 SHA、fit_calls==0，不接训练器／策略回调。
    策略未提交的机会不伪装成不出单；不缩小比较池，也不返回部分池上的成绩。
    """
    product = prediction.raw.snapshot.product
    if product == "zc_leadgen":
        legacy._choice(zc_game, ("rj9", "sfc14"), "zc_game")
    elif zc_game is not None:
        raise ValueError("zc_game is only valid for ZC")
    if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, Integral) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    k = int(top_k)
    if accuracy_margin is not None:
        accuracy_margin = legacy._number(accuracy_margin, "accuracy_margin")
        if not 0 <= accuracy_margin <= 1:
            raise ValueError("accuracy_margin must be in [0, 1]")
    if (any(not isinstance(q, str) or not re.fullmatch(r"[0-9]{4}-Q[1-4]", q) for q in expected_quarters)
            or len(set(expected_quarters)) != len(expected_quarters)):
        raise ValueError("expected_quarters needs distinct YYYY-Q[1-4] keys")
    compare_fixed(prediction, (arm.receipt for arm in arms))
    rows = _fixed_rows(prediction, opportunities, DEV_SEASONS, zc_game)
    by_arm = {arm.receipt.strategy_id: arm for arm in arms}
    if baseline_id not in by_arm:
        raise ValueError("baseline_id must match a frozen strategy receipt")
    groups, quality = _quality_index(rows, product, k)
    quarter_labels = sorted(set(expected_quarters) | {r["quarter"] for r in rows})
    labels = {"domain": ("big5", "non_big5"), "competition": ("cup", "league"),
              "quarter": quarter_labels, "event": ("win", "double_draw") if product == "ww_win_dd" else ()}
    strict = product in (*legacy.BIG5, "jc_big5_2x1")
    required = [("domain", "big5"), ("competition", "league")]
    if not strict:
        required.extend((("domain", "non_big5"), ("competition", "cup")))
    required.extend(("quarter", key) for key in expected_quarters)
    required.extend(("season", key) for key in DEV_SEASONS)
    missing = [f"{dim}/{key}" for dim, key in required if not groups[dim, key]]
    out_of_scope = [f"{dim}/{key}" for dim, key in (("domain", "non_big5"), ("competition", "cup"))
                    if strict and groups[dim, key]]

    def collect(pool, arm_by_id):
        keys = {row["opportunity_id"] for row in pool}
        picked = {}
        for strategy, arm in arm_by_id.items():
            supplied = arm.by_opportunity
            if supplied.keys() - keys:
                raise ValueError("strategy receipt contains an unknown opportunity")
            picked[strategy] = {row["opportunity_id"]: _picked(row, supplied[row["opportunity_id"]], product)
                                for row in pool if row["opportunity_id"] in supplied}
        return picked

    picked = collect(rows, by_arm)
    stress_rows, stress_arms = [], {}
    if stress is not None:
        exposed = stress.prediction
        if (exposed.postprocess_sha != prediction.postprocess_sha
                or exposed.raw.base_fit_sha != prediction.raw.base_fit_sha
                or exposed.raw.snapshot.scope != prediction.raw.snapshot.scope):
            raise ValueError("stress diagnostic must reuse the same frozen product/recipe")
        stress_rows = _fixed_rows(exposed, stress.opportunities, (STRESS_SEASON,), zc_game)
        if {r["opportunity_id"] for r in rows} & {r["opportunity_id"] for r in stress_rows}:
            raise ValueError("stress and Dev opportunity IDs overlap")
        stress_sha = exposed.sha256
        for arm in stress.arms:
            r = arm.receipt
            if r.strategy_id in stress_arms or type(r.fit_calls) is not int or r.fit_calls != 0:
                raise ValueError("stress needs unique zero-fit strategy receipts")
            if r.prediction_sha != stress_sha:
                raise ValueError("stress receipt must bind the fixed exposed prediction SHA")
            stress_arms[r.strategy_id] = arm
        if stress_arms.keys() != by_arm.keys():
            raise ValueError("stress may only diagnose the same frozen strategies")
    stress_picks = collect(stress_rows, stress_arms)
    for strategy in by_arm:
        stress_picks.setdefault(strategy, {})
    sg, sq = _quality_index(stress_rows, product, k, stress=True)
    days = np.unique(np.asarray([row["day_id"] for row in rows], dtype=np.int64))
    tags = [("total", ""), ("comparison", ""), *(("season", s) for s in DEV_SEASONS)]
    tags.extend((dim, value) for dim, values in labels.items() for value in values)

    def cached(arm, pool, idx, scores, segment):
        if len(pool) != len(arm):
            return None
        return {tag: _arm_summary(idx[tag], arm, product, k, scores.get(tag)) for tag in segment}

    base = cached(picked[baseline_id], rows, groups, quality, tags)
    stress_base = cached(stress_picks[baseline_id], stress_rows, sg, sq, (("total", ""),))
    a = _day_totals(rows, picked[baseline_id]) if base is not None else None
    clock, unit, accuracy, returns = legacy._PRODUCT_METRICS[product]
    def copy_metrics(metrics):
        # 返回的卡片互不共享可编辑的嵌套字典。
        return {key: (value.copy() if isinstance(value, dict) else value) for key, value in metrics.items()}

    cards = {}
    for strategy, arm in picked.items():
        if strategy == baseline_id:
            continue
        other = cached(arm, rows, groups, quality, tags)
        report = {"scope": "diagnostic_only", "product": product, "clock": clock, "settlement_unit": unit,
                  "zc_game": zc_game, "accuracy_metric": accuracy, "return_metric": returns,
                  "stability_metric": legacy._STABILITY[product][0], "accuracy_margin": accuracy_margin,
                  "accuracy_role": "diagnostic_only" if product == "jc_big5_2x1" else "decision",
                  "fit_calls": 0, "prediction_sha": by_arm[strategy].receipt.prediction_sha,
                  "baseline_id": baseline_id, "strategy_id": strategy,
                  "evidence": {"eligible": len(rows), "baseline_receipts": len(picked[baseline_id]),
                               "candidate_receipts": len(arm), "missing_required_slices": missing,
                               "out_of_scope_slices": out_of_scope}}
        if base is None or other is None:
            report["decision"] = {"status": "HOLD", "reasons": ["MISSING_STRATEGY_OPPORTUNITY_RECEIPTS"]}
        else:
            def section(tag, floor=None):
                aa, bb = base[tag], other[tag]
                result = {"eligible": len(groups[tag]), "baseline": copy_metrics(aa), "candidate": copy_metrics(bb)}
                if floor is not None:
                    ratio = bb["selected"] / aa["selected"] if aa["selected"] else None
                    status = "INSUFFICIENT_EVIDENCE" if ratio is None else ("WARN" if ratio < floor else "OK")
                    result["coverage"] = {"candidate_over_baseline": ratio, "watch_line": floor, "status": status}
                return result
            total = section(("total", ""), 0.90)
            seasons = {s: section(("season", s), 0.80) for s in DEV_SEASONS}
            ci = _paired(days, a, _day_totals(rows, arm))
            report["dev"] = {"seasons": seasons, "total": total, "paired_ci": ci,
                             "slices": {dim: {v: section((dim, v)) for v in values} for dim, values in labels.items()}}
            report["v34_comparison"] = {"seasons": list(COMPARISON_SEASONS), "total": section(("comparison", ""))}
            report["decision"] = legacy._decision(product, total, seasons, ci, accuracy_margin)
            if missing or out_of_scope:
                report["decision"] = {"status": "HOLD", "reasons": (["MISSING_REQUIRED_SLICES"] if missing else [])
                                      + (["OUT_OF_PRODUCT_SCOPE_SLICES"] if out_of_scope else [])}
        sc = cached(stress_picks[strategy], stress_rows, sg, sq, (("total", ""),))
        report["stress"] = {"season": STRESS_SEASON, "role": "exposed_stress_only",
                            "tuning_allowed": False, "selection_allowed": False, "promotion_allowed": False,
                            "eligible_for_decision": False, "total": None if stress_base is None or sc is None else
                            {"eligible": len(stress_rows), "baseline": copy_metrics(stress_base["total", ""]),
                             "candidate": copy_metrics(sc["total", ""])}}
        cards[strategy] = report
    return cards

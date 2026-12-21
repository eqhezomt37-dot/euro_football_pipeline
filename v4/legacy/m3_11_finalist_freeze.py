"""M3.11 的离线多 seed 决策回执，不启动训练、不发布或写 active.json。

每次只审一条产品线（ZC 的 RJ9/SFC14 分开），配对 roster 与配方/资产身份须
由上游在看结果前锁定。实际合法报价、比赛/票/期结算、LOO 等仍由上游验收。
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from math import isfinite
from numbers import Integral, Real
import re

import numpy as np

from v4.infrastructure.contracts import digest_json
from v4.infrastructure.fast_bootstrap import paired_cluster_bootstrap, summarize_groups
from v4.legacy.m3_finalist_gate import (
    BIG5_SCOPE, JC, WW, ZC, GatePlan, Metrics, ScreenReceipt, SeedReceipt, SliceReceipt,
    _quarter_season, assess_finalist,
)
from v4.legacy.m3_protocol import DEV_SEASONS, PRODUCTS

SLICES = ("season", "league", "market")
CONFIDENCE = 0.95


@dataclass(frozen=True)
class ScopeRow:
    """完整机会键（场/票/期及报价身份）；cluster_id 是冻结销售日序号，ZC 则用期号。"""
    key: str
    cluster_id: int
    window: str
    season: str
    quarter: str
    domain: str
    competition: str
    league: str
    market: str
    golden_issue: bool = False


@dataclass(frozen=True)
class Result:
    """九十分钟结算/整票/整期；明确未选不等于结果缺失。收益用该产品锁定的同一单位。"""
    status: str  # NO_ACTION / WIN / HALF_WIN / LOSS / HALF_LOSS / PUSH / VOID / PENDING
    net_return: float | None = None


@dataclass(frozen=True)
class PairedRow:
    key: str
    baseline: Result | None
    candidate: Result | None


@dataclass(frozen=True)
class SeedRun:
    arm_id: str
    seed: int
    asset_sha: str | None  # 身份绑本 seed 的 B1 与候选逐窗产物、结算与季用途回执。
    seasons: tuple[str, ...]
    pairs: tuple[PairedRow, ...]
    future_rollover_used: bool | None = None  # ZC 须显式证明未消费未来滚存。


@dataclass(frozen=True)
class SliceLimit:
    """每个维度另行预注册，按既有产品主尺定单位；不内置未经批准的数值。"""
    primary_loss: float  # 非 JC：比例差；JC：实赔净收益差。
    stability_loss: float  # Big5/JC：回撤；WW：比率；ZC：连续期数。


def _text(value) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def _sha(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _finite(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and isfinite(value)


def _id64(value) -> bool:
    return (isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))
            and 0 <= value < 2**63)


def scope_sha256(rows: Sequence[ScopeRow]) -> str:
    """只绑定规范机会 roster，不用两臂结果交集反推分母。"""
    return digest_json([[r.key, int(r.cluster_id), r.window, r.season, r.quarter, r.domain,
                         r.competition, r.league, r.market, r.golden_issue]
                        for r in sorted(rows, key=lambda row: row.key)])


def _valid_result(row: Result, product: str) -> bool:
    if row.status in ("NO_ACTION", "PENDING"):
        return row.net_return is None
    if row.status in ("PUSH", "VOID"):
        return _finite(row.net_return) and row.net_return == 0
    finals = ("WIN", "LOSS", "HALF_WIN", "HALF_LOSS") if product in BIG5_SCOPE - {JC} else ("WIN", "LOSS")
    return row.status in finals and _finite(row.net_return)


def _arrays(roster, pairs, product):
    """每行保留两列原始分子/分母及收益；绝不只保留两臂同时选中的行。"""
    results = tuple((pairs[row.key].baseline, pairs[row.key].candidate) for row in roster)
    selected = np.asarray([[r.status != "NO_ACTION" for r in pair] for pair in results], dtype=np.int64)
    # 大五两线的“不败”纳入半赢及走盘、排除走废；副线命中仅以票/期有效输赢计。
    win_states = ("WIN", "HALF_WIN", "PUSH") if product in BIG5_SCOPE - {JC} else ("WIN",)
    loss_states = ("LOSS", "HALF_LOSS") if product in BIG5_SCOPE - {JC} else ("LOSS",)
    wins = np.asarray([[r.status in win_states for r in pair] for pair in results], dtype=np.float64)
    counts = np.asarray([[r.status in win_states + loss_states for r in pair] for pair in results], dtype=np.float64)
    golden = np.asarray([row.golden_issue for row in roster], dtype=np.bool_)
    if product == ZC:
        counts[~golden] = 0
        wins[~golden] = 0
    cash = np.asarray([[r.net_return if r.net_return is not None else 0.0 for r in pair]
                       for pair in results], dtype=np.float64)
    ids = np.asarray([r.cluster_id for r in roster], dtype=np.int64)
    return ids, wins, counts, cash, selected, golden


def _metrics(ids, wins, counts, cash, _selected, golden, product):
    sums = summarize_groups(ids, cash)
    activity = summarize_groups(ids, wins, counts) if product == WW else None
    daily = sums.numerators
    equity = np.vstack((np.zeros(2), daily.cumsum(axis=0)))
    drawdown = (np.maximum.accumulate(equity, axis=0) - equity).max(axis=0)
    if not np.isfinite(equity).all():
        raise ValueError("nonfinite cumulative product return")
    by_arm = []
    for j in (0, 1):
        day_rate, longest = None, None
        n = counts[:, j].sum()
        if activity is not None:
            active = np.count_nonzero(activity.denominators[:, j])
            day_rate = float(np.count_nonzero(activity.numerators[:, j]) / active) if active else None
        if product == ZC and golden.any():
            longest = current = 0
            # 一个合法黄金期一个期级机会；轮空仍计连续未中，不拿普通期截断。
            order = np.argsort(ids, kind="stable")
            for win in wins[order[golden[order]], j]:
                current = 0 if win else current + 1
                longest = max(longest, current)
        by_arm.append(Metrics(float(wins[:, j].sum() / n) if n else None,
                              float(drawdown[j]), float(equity[-1, j]), day_rate, longest))
    return tuple(by_arm)


def _primary(m: Metrics, product: str):
    return m.net_return if product == JC else m.accuracy


def _stability_loss(m: Metrics, product: str):
    if product == WW:
        return None if m.winning_active_day_rate is None else -m.winning_active_day_rate
    if product == ZC:
        return m.longest_no_win_issue_streak
    return m.drawdown


def _one_ci(arrays, product, draws, rng_seed):
    ids, wins, counts, cash, _, _ = arrays
    if np.unique(ids).size < 2 or (product != JC and np.any(counts.sum(axis=0) == 0)):
        return None
    return paired_cluster_bootstrap(ids, cash if product == JC else wins,
                                    None if product == JC else counts, n_resamples=draws,
                                    seed=rng_seed, confidence_level=CONFIDENCE,
                                    zero_denominator="report")


def _equal_seed_ci(arrays, product, draws, rng_seed):
    """同一抽样索引同时给 B1/候选/所有 seed；先逐 seed 重算比率，再等权取均值。"""
    groups = [summarize_groups(a[0], a[3] if product == JC else a[1],
                               None if product == JC else a[2]) for a in arrays]
    size = groups[0].cluster_ids.size
    numer = np.stack([g.numerators for g in groups])
    denom = None if product == JC else np.stack([g.denominators for g in groups])
    if size < 2 or (denom is not None and np.any(denom.sum(axis=1) == 0)):
        return None
    point = numer.sum(axis=1)
    if denom is not None:
        point /= denom.sum(axis=1)
    rng = np.random.Generator(np.random.PCG64(rng_seed))
    values = []
    batch = min(256, max(1, 250_000 // (size * len(groups))))
    for start in range(0, draws, batch):
        # 维度：seed × 抽样次 × day/issue × arm；同一 day/issue 对所有 seed 同抽。
        sample = rng.integers(0, size, size=(min(batch, draws - start), size), dtype=np.int64)
        totals = numer[:, sample, :].sum(axis=2)
        if denom is not None:
            den = denom[:, sample, :].sum(axis=2)
            valid = (den > 0).all(axis=(0, 2))
            totals = totals[:, valid, :] / den[:, valid, :]
        values.extend((totals[:, :, 1] - totals[:, :, 0]).mean(axis=0).tolist())
    if not np.isfinite(point).all() or not np.isfinite(values).all():
        raise ValueError("nonfinite equal-seed bootstrap")
    low, high = map(float, np.quantile(values, [.025, .975])) if values else (None, None)
    return {"statistic": "equal_seed_total" if denom is None else "equal_seed_ratio",
            "status": "OK" if len(values) == draws else "INSUFFICIENT_EVIDENCE",
            "difference": float((point[:, 1] - point[:, 0]).mean()), "ci_low": low, "ci_high": high,
            "draws_used": len(values), "draws_undefined": draws - len(values), "clusters": size,
            "n_resamples": draws, "confidence_level": CONFIDENCE, "seed": rng_seed}


def _cmp_slice(base, challenger, product, limit):
    primary = (_primary(base, product), _primary(challenger, product))
    stable = (_stability_loss(base, product), _stability_loss(challenger, product))
    if limit is None or None in (*primary, *stable):
        return "HOLD"
    return ("REJECT" if primary[0] - primary[1] > limit.primary_loss or
                        stable[1] - stable[0] > limit.stability_loss else "PASS")


def freeze_finalist(plan: GatePlan, candidate: str, screen: Sequence[ScreenReceipt],
                    roster: Sequence[ScopeRow], runs: Sequence[SeedRun], *,
                    expected_scope_sha: str | None, candidate_recipe_sha: str | None,
                    slice_limits: Mapping[str, SliceLimit] | None, zc_game: str | None = None,
                    n_resamples: int = 2000, bootstrap_seed: int = 42) -> dict:
    """只冻结完整且通过门禁的候选；未跑/未结算/证据不足标 HOLD。

    实验侧须在看结果前独立固定 plan、slice_limits、bootstrap 及 roster。
    """
    reasons, seed_reports = [], []

    def add(status, scope, reason):
        reasons.append({"status": status, "scope": scope, "reason": reason})

    def result(manifest=None):
        status = ("REJECT" if any(r["status"] == "REJECT" for r in reasons) else
                  "HOLD" if any(r["status"] == "HOLD" for r in reasons) else "PASS")
        return {"status": status, "reasons": reasons, "seeds": seed_reports,
                "equal_seed": mean_report, "manifest": manifest if status == "PASS" else None,
                "manifest_sha256": digest_json(manifest) if status == "PASS" and manifest else None}

    mean_report = None
    product = plan.product
    if (product not in PRODUCTS or (zc_game not in ("rj9", "sfc14") if product == ZC else zc_game is not None)
            or not _id64(bootstrap_seed) or not _id64(n_resamples) or n_resamples < 1
            or len(plan.seeds) < 2 or any(not _id64(seed) for seed in plan.seeds)
            or len(set(plan.seeds)) != len(plan.seeds)):
        add("REJECT", "plan", "产品、重复 / 不足两 seed、ZC 期制或配对 bootstrap 计划非法")
        return result()
    n_resamples, bootstrap_seed = int(n_resamples), int(bootstrap_seed)
    if expected_scope_sha is None or candidate_recipe_sha is None:
        add("HOLD", "plan", "缺预注册机会清单或候选配方身份")
    elif not _sha(expected_scope_sha) or not _sha(candidate_recipe_sha):
        add("REJECT", "plan", "机会清单或候选配方身份非法")
    limits = dict(slice_limits or {})
    if (set(limits) - set(SLICES) or any(not isinstance(v, SliceLimit) or
        not all(_finite(x) and x >= 0 for x in (v.primary_loss, v.stability_loss)) for v in limits.values())):
        add("REJECT", "slices", "退化门槛不合法")
        return result()
    if set(limits) != set(SLICES):
        add("HOLD", "slices", "未冻结季 / 联赛 / 玩法退化门槛")
    if not roster:
        add("HOLD", "scope", "缺少共同机会清单")
        return result()
    keys = {r.key for r in roster}
    if (len(keys) != len(roster) or any(not all(map(_text, (r.key, r.window, r.league, r.market)))
            or not _id64(r.cluster_id) or type(r.golden_issue) is not bool
            or r.season not in DEV_SEASONS or r.quarter not in plan.quarters or _quarter_season(r.quarter) != r.season
            or r.domain not in ("big5", "non_big5") or r.competition not in ("cup", "league")
            or (product in BIG5_SCOPE and (r.domain, r.competition) != ("big5", "league"))
            or (product != ZC and r.golden_issue) for r in roster)
            or (product == ZC and len({r.cluster_id for r in roster}) != len(roster))
            or set(r.window for r in roster) - set(plan.window_ids)):
        add("REJECT", "scope", "重复机会、非 Dev、异常切面/窗口、非本产品范围或不合法期级身份")
        return result()
    roster = sorted(roster, key=lambda r: r.key)
    scope_sha = scope_sha256(roster)
    if expected_scope_sha is not None and expected_scope_sha != scope_sha:
        add("REJECT", "scope", "机会清单与独立冻结身份不一致")
        return result()
    if set(r.window for r in roster) != set(plan.window_ids):
        add("HOLD", "scope", "未覆盖全部预注册窗口")
    axes = defaultdict(list)
    for i, row in enumerate(roster):
        for field in (*SLICES, "domain", "competition", "quarter"):
            axes[field, getattr(row, field)].append(i)
    created, candidate_arrays = [], []
    expected_runs = {(arm, seed) for arm in plan.finalist_ids for seed in plan.seeds}
    actual = [(run.arm_id, run.seed) for run in runs]
    if len(set(actual)) != len(actual) or set(actual) - expected_runs:
        add("REJECT", "runs", "决赛回执重复或含未注册候选 / seed")
        return result()
    if set(actual) != expected_runs:
        add("HOLD", "runs", "未交齐每个入围臂的所有预注册 seed")
    observed_assets = set()
    for run in sorted(runs, key=lambda v: (v.arm_id, v.seed)):
        tag = f"{run.arm_id}/{run.seed}"
        data = {r.key: r for r in run.pairs}
        if product == ZC and run.future_rollover_used is not None and run.future_rollover_used is not False:
            add("REJECT", tag, "ZC 禁用未来滚存")
            continue
        if (not _id64(run.seed) or set(run.seasons) - set(DEV_SEASONS)
                or len(data) != len(run.pairs) or set(data) - keys
                or any(not _valid_result(a, product) for row in run.pairs
                       for a in (row.baseline, row.candidate) if a is not None)):
            add("REJECT", tag, "回执含非 Dev、重复 / 越界机会、非法 seed 或非法结算")
            continue
        if (product == ZC and run.future_rollover_used is None) or run.asset_sha is None or set(data) != keys or any(
                a is None or a.status == "PENDING" for row in run.pairs for a in (row.baseline, row.candidate)):
            add("HOLD", tag, "缺逐窗资产、共同机会、真实结算或 ZC 未来滚存排除证据；未选须显式登记")
            continue
        if not _sha(run.asset_sha) or (run.arm_id, run.asset_sha) in observed_assets:
            add("REJECT", tag, "逐窗资产身份非法 / 将同一 seed 资产重报为另一个 seed")
            continue
        observed_assets.add((run.arm_id, run.asset_sha))
        try:
            arrays = _arrays(roster, data, product)
            base, challenger = _metrics(*arrays, product)
            interval = _one_ci(arrays, product, n_resamples, int(bootstrap_seed))
            ci = (interval["ci_low"], interval["ci_high"]) if interval and interval["status"] == "OK" else None
            coverage, old_slices, slice_reports = {}, [], []
            for (dimension, value), indices in sorted(axes.items()):
                sub = tuple(col[indices] for col in arrays)
                before, after = _metrics(*sub, product)
                if dimension == "season":
                    coverage[value] = tuple(map(int, sub[4].sum(axis=0)))
                if dimension in ("domain", "competition", "quarter", "season"):
                    old_slices.append(SliceReceipt(dimension, value, len(indices), before, after))
                if dimension in SLICES:
                    status = _cmp_slice(before, after, product, limits.get(dimension))
                    slice_reports.append({"axis": dimension, "key": value, "n": len(indices),
                                          "baseline": asdict(before), "candidate": asdict(after), "status": status})
                    if run.arm_id == candidate and status != "PASS":
                        add(status, tag, f"{dimension}/{value} 缺证据或超过主尺 / 稳定性退化门槛")
        except ValueError as err:
            add("REJECT", tag, str(err))
            continue
        created.append(SeedReceipt(run.arm_id, int(run.seed), plan.window_ids, run.seasons, scope_sha, base,
                                   challenger, ci if product != JC else None, coverage, tuple(old_slices),
                                   return_ci=ci if product == JC else None, paired_total=len(roster)))
        if run.arm_id == candidate:
            candidate_arrays.append(arrays)
            outcomes_sha = digest_json([(r.key, asdict(data[r.key].baseline), asdict(data[r.key].candidate))
                                        for r in roster])
            seed_reports.append({"seed": int(run.seed), "asset_sha": run.asset_sha, "outcomes_sha": outcomes_sha,
                                 "baseline": asdict(base), "candidate": asdict(challenger), "coverage": coverage,
                                 "future_rollover_used": run.future_rollover_used,
                                 "paired_ci": interval, "slices": slice_reports})

    # 复用旧门禁的双 seed 合同：首个预注册 seed 固定锚定，其余逐个进卡，
    # 所有 seed 都须达标，随后共同重抽并等权；不按结果挑任意一对。
    anchor = int(plan.seeds[0])
    gate_findings = set()
    for seed in plan.seeds[1:]:
        selected_seeds = (anchor, int(seed))
        old = assess_finalist(replace(plan, seeds=selected_seeds), candidate, tuple(screen),
                              tuple(row for row in created if row.seed in selected_seeds))
        for finding in old.findings:
            if (finding.verdict != "PASS" or "WARN" in finding.detail) and finding not in gate_findings:
                add(finding.verdict, finding.check, finding.detail)
                gate_findings.add(finding)
    if len(candidate_arrays) == len(plan.seeds):
        try:
            combined = _equal_seed_ci(candidate_arrays, product, n_resamples, int(bootstrap_seed))
        except ValueError as err:
            add("REJECT", "equal_seed", str(err))
            combined = None
        means = {}
        for arm in ("baseline", "candidate"):
            means[arm] = {metric: (sum(items) / len(items) if None not in items else None)
                          for metric in seed_reports[0][arm]
                          for items in ([report[arm][metric] for report in seed_reports],)}
        ratios = {season: [report["coverage"].get(season) for report in seed_reports]
                  for season in DEV_SEASONS}
        total_counts = [tuple(map(sum, zip(*report["coverage"].values()))) for report in seed_reports]
        coverage = {season: (sum(item[1] / item[0] for item in counts) / len(counts)
                             if all(item is not None and item[0] for item in counts) else None)
                    for season, counts in {**ratios, "total": total_counts}.items()}
        mean_report = {**means, "method": "arithmetic_mean_of_all_registered_seeds",
                       "seeds": tuple(int(seed) for seed in plan.seeds), "paired_ci": combined,
                       "coverage": coverage}
        if combined is None or combined["status"] != "OK":
            add("HOLD", "equal_seed", "无完整同抽区块的等权全 seed 区间")
        elif plan.lock is not None:
            threshold = plan.lock.return_floor if product == JC else plan.lock.accuracy_ci_loss
            if _finite(threshold) and combined["ci_low"] < (threshold if product == JC else -threshold):
                add("HOLD", "equal_seed", "等权全 seed 配对下界不能确认非劣效")

    manifest = None
    if not any(r["status"] in ("HOLD", "REJECT") for r in reasons):
        manifest = {"schema": 1, "kind": "B2_CANDIDATE_ONLY", "product": product, "zc_game": zc_game,
                    "candidate": candidate, "recipe_sha": candidate_recipe_sha, "scope_sha": scope_sha,
                    "windows": plan.window_ids, "seasons": DEV_SEASONS, "candidate_seeds": tuple(seed_reports),
                    "equal_seed": mean_report, "shadow_release_approved": False,
                    "prereg_sha": digest_json((asdict(replace(plan, seeds=tuple(map(int, plan.seeds)), neighbors=dict(plan.neighbors))), {axis: asdict(lock) for axis, lock in limits.items()},
                                              n_resamples, int(bootstrap_seed))),
                    "screen_sha": digest_json(tuple(asdict(row) for row in sorted(screen, key=lambda r: (r.arm_id, r.seed))))}
    return result(manifest)

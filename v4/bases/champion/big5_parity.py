"""Big5 冠军逐键复刻。输入为共享快照的表，不查库、不拟合、不发布。"""
from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal, ROUND_HALF_UP
from math import isfinite
from numbers import Integral

import numpy as np
import pandas as pd

from model.core.evaluation import settlement_pnl
from v4.data.clock import guard_research_season, planned_cutoff
from v4.infrastructure.contracts import Arm, DEV, assert_asof, digest_json
from v4.infrastructure.eval_protocol import align_exact_keys, evaluate_15col_bridge
from v4.infrastructure.manifest import ACCOUNTING_MODES
from v4.products.policy import run_big5_early_policy, run_big5_live_policy, strict_policy_config

RECIPES = {"big5_early": "F1_tree75", "big5_live": "F0_eq6"}
KEY = ["match_id", "market_key", "line", "side_tag"]
SCOPE = ["product", "recipe", "accounting_mode"]
ANCHORS = {
    "big5_early": dict(picks=714, unbeaten_rate=65.55, pure_unit=166., pure_unit_dd=9.),
    "big5_live": dict(picks=1382, unbeaten_rate=64.54, pure_unit=287.5, pure_unit_dd=8.,
                      pnl_u=153.15, max_dd_u=10.01),
}


@dataclass
class ParityBook:
    product: str
    recipe: str
    accounting_mode: str
    ledger: pd.DataFrame  # 全候选逐键收据，不只保存已入选项目
    metrics: dict


def _keys(frame):
    # 与公共评估同一身份；不借用三位小数格式化的显示键。
    return frame[KEY].set_axis(["match_id", "market", "line_key", "side"], axis=1)


def _utc(values):
    timestamps = [pd.Timestamp(t) for t in values]
    if any(pd.isna(t) or t.tzinfo is None for t in timestamps):
        raise ValueError("timestamps must be present and timezone aware")
    return pd.to_datetime(timestamps, utc=True)


def replay_big5(predictions, candidates, *, product, accounting_mode, thresholds, watchlist):
    """P1：接受带冻结 gamma 的 score_policy，或整批已按冻结标尺计算的
    score_raw_odd + peer_conflict_penalty。两种输入不可混用，均不接受裸概率。

    每张表声明 product / recipe / accounting_mode。单一快照内每个候选键只有一笔
    最终报价；多来源或多时点重键应在上游拆开复刻，不能在此去重。unit 来自90分钟
    五档结算档案；拒绝把未定结果当走盘。watchlist 必须从冻结配置显式传入。
    """
    if product not in RECIPES or accounting_mode not in ACCOUNTING_MODES - {"read_only_stress"}:
        raise ValueError("invalid Big5 product/accounting_mode")
    scope = (product, RECIPES[product], accounting_mode)
    for table in (predictions, candidates):
        if table.empty or any(col not in table or table[col].isna().any()
                              or not table[col].eq(value).all() for col, value in zip(SCOPE, scope)):
            raise ValueError("empty or mixed product/recipe/accounting_mode")
        if "fixture_id" in table and not all(isinstance(fid, Integral) and not isinstance(fid, bool)
                and fid == mid for mid, fid in zip(table.match_id, table.fixture_id)):
            raise ValueError("fixture_id mismatch")
        if not pd.api.types.is_numeric_dtype(table.line) or not np.isfinite(table.line).all():
            raise ValueError("expected exact numeric line")
    joined = align_exact_keys(_keys(candidates), _keys(predictions))
    frame = candidates.iloc[joined["baseline_indices"]].reset_index(drop=True).copy()
    frame["match_id"] = frame.match_id.astype(np.int64)
    if "fixture_id" in frame:
        frame["fixture_id"] = frame.fixture_id.astype(np.int64)
    if not isinstance(watchlist, (tuple, list, set, frozenset)) or any(not isinstance(k, str) or not k.strip() for k in watchlist):
        raise ValueError("expected frozen watchlist market names")
    cfg = replace(strict_policy_config(product, thresholds), watchlist_markets=frozenset(watchlist))
    scored = predictions.iloc[joined["candidate_indices"]]
    identifiers = ("window_id", "snapshot_id", "bookmaker", "quote_id")
    for col in identifiers:
        if col in scored:
            if col not in frame or scored[col].isna().any() or not scored[col].reset_index(drop=True).equals(frame[col]):
                raise ValueError(f"prediction/candidate identity mismatch: {col}")
    if "score_policy" in scored:
        if ({"score_raw_odd", "peer_conflict_penalty"} & set(scored)
                or "zpen_gamma" not in scored or not scored.zpen_gamma.eq(cfg.zpen_gamma).all()):
            raise ValueError("ambiguous score stage or mismatched frozen zpen_gamma")
        policy_score = scored.score_policy.to_numpy(dtype=np.float64)
    else:
        raw = scored.score_raw_odd.to_numpy(dtype=np.float64)
        penalty = scored.peer_conflict_penalty.to_numpy(dtype=np.float64)
        if not np.isfinite(penalty).all() or (penalty < 0).any():
            raise ValueError("invalid full-peer zpen evidence")
        policy_score = raw - cfg.zpen_gamma * penalty
    frame["score_policy"] = policy_score
    frame["kickoff_utc"] = _utc(frame.kickoff_utc)
    if accounting_mode == "causal_fixed":
        available, decisions = _utc(frame["available_at"]), _utc(frame["decision_at"])
        if product == "big5_live" and not (decisions == frame.kickoff_utc - pd.Timedelta(minutes=20)).all():
            raise ValueError("causal Live requires T-20")
        for a, d, k in zip(available, decisions, frame.kickoff_utc):
            assert_asof(available_at=a, decision_at=d, kickoff_at=k)
            sale_date = (k.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).date()
            if product == "big5_early" and d > planned_cutoff("early_1900", sales_day=sale_date):
                raise ValueError("causal Early after 19:00 anchor")
    # 冻结金标是三季 Dev。禁止把 26/27 压测混入该分母。
    guard_research_season(role="evaluate", fixture_at=frame.kickoff_utc.max())
    if not frame.season.isin(DEV).all() or not frame.price_origin.isin(("observed", "model_derived")).all():
        raise ValueError("unexpected baseline season or quote provenance")
    if (not np.isfinite(frame.score_policy).all() or not np.isfinite(frame.round_no).all()
            or not np.isfinite(frame.hk_odds).all() or (frame.hk_odds <= 0).any()
            or not frame.unit.isin((-1., -.5, 0., .5, 1.)).all()):
        raise ValueError("missing/invalid score, round, price or settlement")
    day = (frame.kickoff_utc.dt.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")
    if "sales_day" in frame and not frame.sales_day.astype(str).eq(day).all():
        raise ValueError("sales_day disagrees with Beijing noon boundary")
    frame["sales_day"] = day
    run = run_big5_early_policy if product == "big5_early" else run_big5_live_policy
    # 复用正式 selector，score_policy 已含 zpen；不可再扣，也不可由水门后的子集重估尺度。
    stages = run(frame, score_col="score_policy", config=cfg)
    eligible, official = stages["eligible"], stages["official"]
    # eligible_rank 是资格候选同场可复查的确定性排序；正式选单仍取 selector 的实际结果。
    order = eligible.sort_values(["score_policy", "match_id", "market_key", "market", "side_tag", "line"],
                                 ascending=[False, True, True, True, True, True], kind="stable")
    ranks = order[KEY].copy()
    ranks["eligible_rank"] = (order.groupby("match_id", sort=False).cumcount() + 1).astype("Int64")
    frame = frame.merge(ranks, on=KEY, how="left", validate="one_to_one")
    frame["eligible"] = frame.eligible_rank.notna()
    frame["selected"] = pd.MultiIndex.from_frame(frame[KEY]).isin(pd.MultiIndex.from_frame(official[KEY]))
    frame["pnl_u"] = settlement_pnl(frame.unit.to_numpy(), frame.hk_odds.to_numpy())
    cols = KEY + ["market", "season", "sales_day", "kickoff_utc", "price_origin", "hk_odds", "score_policy",
                  "eligible", "eligible_rank", "selected", "unit", "pnl_u"]
    # 上游存有更细的报价/冻结身份时也纳入差异，不得仅看相同数值。
    cols += [c for c in ("quote_id", "bookmaker", "snapshot_id", "window_id", "decision_at", "available_at")
             if c in frame]
    return ParityBook(*scope, frame[cols], evaluate_15col_bridge(frame.loc[frame.selected]))


def rebuild_big5_scores(asset_root, *, product):
    """P2 本机入口：现有 36 窗 RawOOF 重放器核验资产字节、以历史 cal-tail 冻结标尺；不重训。

    返回结果直接作为 P1 的 predictions，需与**独立来源**的真实 P1 账本逐键比。
    J1 仍是历史代理，不能通过该入口签发 causal_fixed 收据。
    """
    from v4.infrastructure.replay import load_scores
    track = {"big5_early": "early", "big5_live": "live_j1"}[product]
    trees, others = ("lgb_reg", "xgb_reg", "lgb_cls"), ("lin_reg", "cls_bt", "krr_nys")
    weights = {f: (.25 if f in trees else 1 / 12) if track == "early" else 1 / 6 for f in trees + others}
    panel, receipt = load_scores(track, [Arm("champion", None, None)], 36, asset_root, weights)
    dev = panel.loc[panel.season.isin(DEV)]
    identity = [col for col in ("window_id", "snapshot_id", "bookmaker", "quote_id") if col in dev]
    predictions = dev[KEY + identity].assign(score_policy=dev["score_champion"], product=product,
                                  recipe=RECIPES[product], accounting_mode="historical_parity",
                                  zpen_gamma=.30 if track == "early" else .15)
    return predictions, receipt


def compare_big5(actual, expected=None):
    """expected 是独立冻结逐键账本。汇总锚点仅适用于 historical_parity，不能代替逐键核验。"""
    target = ANCHORS[actual.product] if actual.accounting_mode == "historical_parity" else {}
    metrics_diff = {}
    for field, reference in target.items():
        value = actual.metrics[field]
        # 冻结报告实水字段公开到百分位；原始逐键比较仍按 1e-12，不用报表精度放宽。
        amount = (float(Decimal(str(value)).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))
                  if isfinite(value) and field in ("pnl_u", "max_dd_u") else value)
        if not isfinite(amount) or abs(amount - reference) > 1e-12:
            metrics_diff[field] = (reference, value)
    result = dict(status="BLOCKED", reason="missing independent golden ledger", anchor_diff=metrics_diff)
    if expected is None:
        return result
    if (actual.product, actual.recipe, actual.accounting_mode) != (expected.product, expected.recipe, expected.accounting_mode):
        raise ValueError("product/recipe/accounting_mode mismatch")
    a, b = actual.ledger.set_index(KEY), expected.ledger.set_index(KEY)
    if not a.index.is_unique or not b.index.is_unique or a.empty or b.empty:
        raise ValueError("empty or duplicate ledger")
    if set(a) != set(b):
        raise ValueError("incomplete comparison columns")
    extra, missing = sorted(a.index.difference(b.index)), sorted(b.index.difference(a.index))
    common = a.index.intersection(b.index).sort_values()
    a, b = a.loc[common], b.loc[common]
    changed = {}
    for col in a.columns:
        if col in ("score_policy", "hk_odds", "unit", "pnl_u"):
            equal = np.isclose(a[col], b[col], rtol=0, atol=1e-12)
        else:
            equal = (a[col].eq(b[col]).fillna(False) | (a[col].isna() & b[col].isna())).to_numpy(dtype=bool)
        for key in common[~equal]:
            changed.setdefault(key, {})[col] = (b.at[key, col], a.at[key, col])
    return dict(status="MISMATCH" if missing or extra or changed or metrics_diff else "MATCH",
                compared=len(common), paired_key_sha256=digest_json(common.tolist()),
                missing=missing, extra=extra, changed=changed, anchor_diff=metrics_diff)

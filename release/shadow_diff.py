"""M4 离线影子对账；输入是上游已冻结的逐键日志，只返回报告，不读写文件。

wave_id / opportunity_id 来自两臂共用的机会清单，不能包含选择、赔率、阈值
或模型版本。缺一臂整行是缺证，不能推断为没出单；双方都没交的键无法
从两份日志推知，调用方仍须先对照独立冻结的合法机会清单。报告不是上线批准。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
from math import fsum, isfinite, isclose
from numbers import Integral, Real
from typing import Iterable

import numpy as np

from dataprep.clock import _PRODUCT_CLOCK, utc_time
from infrastructure.contracts import PRODUCTS


_ZC_TRACKS = ("rj9", "sfc14")
_SINGLE = ("big5_early", "big5_live", "ww_win_dd")
_BIG5 = _SINGLE[:2]
_RETURN_BASIS = {
    "big5_early": "pure_unit", "big5_live": "pure_unit",
    "ww_win_dd": "net_ticket_unit", "jc_big5_2x1": "net_payout_yuan",
    "zc_leadgen": "net_issue_payout_yuan",
}
_OPPOSITES = {
    "home": "away", "away": "home", "over": "under", "under": "over",
    "yes": "no", "no": "yes", "win_home": "win_away", "win_away": "win_home",
    "dd_home": "dd_away", "dd_away": "dd_home", "had_h": "had_a", "had_a": "had_h",
    "hhad_h": "hhad_a", "hhad_a": "hhad_h", "3": "0", "0": "3",
}
_SETTLED = {"won", "half_won", "push", "half_lost", "lost", "void"}


def _identity(value: str) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


def _int64(value: Integral) -> np.int64:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or not 0 < int(value) < 2**63:
        raise ValueError("unit and fixture IDs must be positive signed Int64")
    return np.int64(value)


def _number(value: Real | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError("shadow numeric fields must be finite real numbers or None")
    return float(value)


@dataclass(frozen=True, kw_only=True)
class ShadowRow:
    """已评估的机会行，无论是否出单；settlement=None 表示结算未证，不补零。

    单场方向按一项记录；JC 方向与两场 ID 配对；ZC 可比较同序十四位方向，
    多票时用规范化整期选法 selection_key，不假定可从一组方向还原多票。
    price_basis 是报价类型/来源标识；任9/任14不用虚构单注报价。
    """
    product: str
    clock: str
    wave_id: str
    decision_at: datetime
    snapshot: str
    unit_id: int
    opportunity_id: str
    selected: bool
    zc_track: str | None = None
    fixture_ids: tuple[int, ...] = ()
    directions: tuple[str, ...] = ()
    selection_key: str | None = None
    line: float | None = None
    decimal_odds: float | None = None
    hk_odds: float | None = None
    price_basis: str | None = None
    quote_id: str | None = None
    score: float | None = None
    threshold: float | None = None
    score_basis: str | None = None
    threshold_inclusive: bool = True
    settlement: str | None = None
    net_return: float | None = None

    def __post_init__(self) -> None:
        if self.product not in PRODUCTS or _PRODUCT_CLOCK.get(self.product) != self.clock:
            raise ValueError("invalid shadow product / decision clock")
        if ((self.product == "zc_leadgen" and self.zc_track not in _ZC_TRACKS)
                or (self.product != "zc_leadgen" and self.zc_track is not None)):
            raise ValueError("separate rj9 / sfc14 tracks are required only for ZC")
        if not all(_identity(x) for x in (self.wave_id, self.snapshot, self.opportunity_id)):
            raise ValueError("shadow rows require frozen wave, snapshot and opportunity identities")
        if type(self.selected) is not bool or type(self.threshold_inclusive) is not bool:
            raise ValueError("selected and threshold_inclusive must be explicit booleans")
        uid, ids = _int64(self.unit_id), tuple(map(_int64, self.fixture_ids))
        directions = tuple(self.directions)
        if isinstance(self.directions, str) or not all(_identity(x) for x in directions):
            raise ValueError("directions must be a sequence of canonical direction strings")
        if self.selection_key is not None and not _identity(self.selection_key):
            raise ValueError("invalid canonical selection key")
        if self.product == "jc_big5_2x1":
            if len(ids) != 2 or len(set(ids)) != 2 or (directions and len(directions) != 2):
                raise ValueError("JC requires two distinct fixtures and directions aligned to them")
            order = sorted(range(len(ids)), key=ids.__getitem__)
            ids = tuple(ids[i] for i in order)
            directions = tuple(directions[i] for i in order) if directions else ()
        elif self.product in _SINGLE:
            if (ids and ids != (uid,)) or len(directions) > 1:
                raise ValueError("single-match lanes require their own fixture and at most one direction")
            ids = (uid,)
        elif ids or (directions and len(directions) != 14):
            raise ValueError("ZC uses issue ID and optional canonical directions for 14 slots")
        if self.selected and ((self.product == "zc_leadgen" and not self.selection_key)
                              or (self.product != "zc_leadgen" and not directions)):
            raise ValueError("selected logs require direction or the complete ZC issue recipe identity")
        object.__setattr__(self, "unit_id", uid)
        object.__setattr__(self, "fixture_ids", ids)
        object.__setattr__(self, "directions", directions)
        object.__setattr__(self, "decision_at", utc_time(self.decision_at, "shadow decision_at"))
        for name in ("line", "decimal_odds", "hk_odds", "score", "threshold", "net_return"):
            object.__setattr__(self, name, _number(getattr(self, name)))
        if any(x is not None and not _identity(x) for x in (self.price_basis, self.quote_id, self.score_basis)):
            raise ValueError("invalid price, quote or score basis identity")
        if ((self.decimal_odds is not None and self.decimal_odds < 1)
                or (self.hk_odds is not None and self.hk_odds < 0)
                or ((self.decimal_odds is not None or self.hk_odds is not None) and not self.price_basis)):
            raise ValueError("invalid odds or missing logged odds basis")
        if self.settlement is not None and (not self.selected or self.settlement not in _SETTLED):
            raise ValueError("settlement requires a selected row with a canonical result")
        if self.settlement in ("half_won", "half_lost") and self.product not in _BIG5:
            raise ValueError("only Big5 recognizes half settlement outcomes")
        if self.net_return is not None and self.settlement is None:
            raise ValueError("net return requires known settlement")

    @property
    def lane(self) -> tuple[str, str]:
        return self.product, self.zc_track or ""

    @property
    def key(self) -> tuple[str, str, tuple[np.int64, ...]]:
        # 整票按排序的场次对齐，不用两条链路可能不同的显示票号；期号则是官方键。
        return self.wave_id, self.opportunity_id, self.fixture_ids or (self.unit_id,)


def _index(rows: Iterable[ShadowRow]) -> dict:
    by_lane = {}
    for row in rows:
        if not isinstance(row, ShadowRow):
            raise ValueError("logs must contain ShadowRow records")
        group = by_lane.setdefault(row.lane, {})
        if row.key in group:
            raise ValueError("duplicate canonical opportunity within a shadow arm")
        group[row.key] = row
    return by_lane


def _hit(row: ShadowRow) -> bool | None:
    if row.settlement in (None, "void") or (row.product not in _BIG5 and row.settlement == "push"):
        return None
    return row.settlement in ("won", "half_won", "push")


def _edge(row: ShadowRow) -> bool | None:
    if row.score is None or row.threshold is None or not row.score_basis:
        return None
    return row.score >= row.threshold if row.threshold_inclusive else row.score > row.threshold


def _view(row: ShadowRow | None) -> dict | None:
    if row is None:
        return None
    return {
        "unit_id": int(row.unit_id), "clock": row.clock, "decision_at": row.decision_at.isoformat(),
        "snapshot": row.snapshot, "selected": row.selected, "directions": list(row.directions),
        "selection_key": row.selection_key, "line": row.line, "decimal_odds": row.decimal_odds,
        "hk_odds": row.hk_odds, "price_basis": row.price_basis, "quote_id": row.quote_id,
        "score": row.score, "score_basis": row.score_basis, "threshold": row.threshold,
        "threshold_inclusive": row.threshold_inclusive, "threshold_pass": _edge(row),
        "settlement": row.settlement, "net_return": row.net_return,
    }


def _compare(left: ShadowRow, right: ShadowRow, tolerance: float) -> list[str]:
    if (left.snapshot, left.decision_at) != (right.snapshot, right.decision_at):
        return ["input_mismatch"]
    flags = []
    if left.selected != right.selected:
        flags.append("missed_pick" if left.selected else "extra_pick")
    if left.selected and right.selected and (left.directions, left.selection_key) != (right.directions, right.selection_key):
        flip = any(_OPPOSITES.get(a) == b for a, b in zip(left.directions, right.directions))
        flags.append("direction_reversal" if flip else "selection_changed")
    if left.line != right.line:
        flags.append("line_missing" if None in (left.line, right.line) else "line_changed")
    prices_a, prices_b = (left.decimal_odds, left.hk_odds), (right.decimal_odds, right.hk_odds)
    if (((left.selected or right.selected) and left.product != "zc_leadgen"
          and (prices_a == (None, None) or prices_b == (None, None)))
            or any((a is None) != (b is None) for a, b in zip(prices_a, prices_b))):
        flags.append("quote_missing")
    if left.quote_id != right.quote_id:
        flags.append("quote_id_changed")
    if left.price_basis != right.price_basis and left.price_basis and right.price_basis:
        flags.append("price_basis_changed")
    # 不把相反方向、不同盘口或估价对实价的差误称为水位漂移。
    same_quote = (left.directions, left.line, left.price_basis) == (right.directions, right.line, right.price_basis)
    if same_quote and any(a is not None and b is not None and not isclose(a, b, abs_tol=tolerance, rel_tol=0)
                          for a, b in zip(prices_a, prices_b)):
        flags.append("odds_drift")
    if (left.threshold, left.threshold_inclusive) != (right.threshold, right.threshold_inclusive):
        flags.append("threshold_changed")
    edge_a, edge_b = _edge(left), _edge(right)
    if (edge_a is None) != (edge_b is None):
        flags.append("threshold_evidence_missing")
    elif edge_a is not None and edge_b is not None:
        if left.score_basis != right.score_basis:
            flags.append("threshold_basis_changed")
        elif edge_a != edge_b:
            flags.append("threshold_crossing")
    selected = tuple(row for row in (left, right) if row.selected)
    if any(row.settlement is None for row in selected):
        flags.append("settlement_missing")
    elif len(selected) == 2 and left.settlement != right.settlement:
        flags.append("settlement_changed")
    if any(row.settlement is not None and row.net_return is None for row in selected):
        flags.append("net_return_missing")
    if (left.net_return is not None and right.net_return is not None
            and not isclose(left.net_return, right.net_return, abs_tol=tolerance, rel_tol=0)):
        flags.append("net_return_changed")
    return flags


def _lane_diff(left: dict, right: dict, product: str, tolerance: float) -> dict:
    rows, hits, returns, flags = [], [], [], Counter()
    common = 0
    for key in sorted(left.keys() | right.keys()):
        a, b = left.get(key), right.get(key)
        if a is None or b is None:
            detail = ["missing_incumbent_receipt" if a is None else "missing_candidate_receipt"]
        else:
            detail = _compare(a, b, tolerance)
            if "input_mismatch" not in detail:
                common += 1
                hit_pair = _hit(a), _hit(b)
                if a.selected and b.selected and None not in hit_pair:
                    hits.append(hit_pair)
                # 同机会确认没出单是已知零；未知结算/派彩不变成零。
                cash_pair = (a.net_return if a.selected else 0.0, b.net_return if b.selected else 0.0)
                if None not in cash_pair:
                    returns.append(cash_pair)
        flags.update(detail)
        wave, opportunity, ids = key
        rows.append({"wave_id": wave, "opportunity_id": opportunity, "identity_ids": list(map(int, ids)),
                     "incumbent": _view(a), "candidate": _view(b), "flags": detail})
    hit_a, hit_b = (map(sum, zip(*hits)) if hits else (None, None))
    ret_a, ret_b = (map(fsum, zip(*returns)) if returns else (None, None))
    incomplete = any(name.startswith("missing_") or name.endswith("_missing") or name == "input_mismatch"
                     for name in flags)
    return {
        "status": ("NOT_PROVIDED" if not rows else "HOLD" if incomplete else "DIFF" if flags else "MATCH"),
        "incumbent_received": len(left), "candidate_received": len(right), "common_inputs": common,
        "different_rows": sum(bool(row["flags"]) for row in rows), "flag_counts": dict(sorted(flags.items())),
        "common_hit": {"denominator": len(hits), "incumbent_hits": hit_a, "candidate_hits": hit_b,
                       "rate_delta": (hit_b - hit_a) / len(hits) if hits else None,
                       "meaning": "unbeaten" if product in _BIG5 else "hit"},
        "common_return": {"denominator": len(returns), "incumbent_total": ret_a, "candidate_total": ret_b,
                          "delta": ret_b - ret_a if returns else None, "unit": _RETURN_BASIS[product]},
        "rows": rows,
    }


def reconcile_shadow(incumbent: Iterable[ShadowRow], candidate: Iterable[ShadowRow], *,
                     tolerance: float = 1e-12) -> dict:
    """全外核对 V3.4 / V4；共同分母仅用同冻结输入。无总体合分或通过发布的结论。"""
    tolerance = _number(tolerance)
    if tolerance is None or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    left, right = _index(incumbent), _index(candidate)
    products = {}
    for product in PRODUCTS:
        tracks = _ZC_TRACKS if product == "zc_leadgen" else ("",)
        reports = {track: _lane_diff(left.get((product, track), {}), right.get((product, track), {}),
                                     product, tolerance) for track in tracks}
        products[product] = reports if product == "zc_leadgen" else reports[""]
    return {"scope": "READ_ONLY_SHADOW_DIFF", "coverage_scope": "provided_log_union_only",
            "incumbent": "V3.4", "candidate": "V4", "products": products}


def shadow_json(report: dict) -> str:
    return json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)


def shadow_markdown(report: dict) -> str:
    lines = ["# V4 / V3.4 影子对账", "", "仅对账，不代表发布通过。Δ = V4 − V3.4。", "",
             "分母仅限已提供的日志；尚未对照外部完整机会清单。", "",
             "| 产品 | 状态 | 同输入 | 差异行 | 共同命中 n / Δ | 共同净收益 n / Δ | 告警 |",
             "| --- | --- | ---: | ---: | --- | --- | --- |"]
    for product, value in report["products"].items():
        reports = value.items() if product == "zc_leadgen" else (("", value),)
        for track, lane in reports:
            hit, ret = lane["common_hit"], lane["common_return"]
            hit_delta = "无证" if hit["rate_delta"] is None else f'{hit["rate_delta"]:+.2%}'
            ret_delta = "无证" if ret["delta"] is None else f'{ret["delta"]:+.6g} {ret["unit"]}'
            flags = "、".join(f"{k}={v}" for k, v in lane["flag_counts"].items()) or "—"
            name = f"{product}/{track}" if track else product
            lines.append(f'| {name} | {lane["status"]} | {lane["common_inputs"]} | {lane["different_rows"]} | '
                         f'{hit["denominator"]} / {hit_delta} | {ret["denominator"]} / {ret_delta} | {flags} |')
    return "\n".join(lines) + "\n"

"""扩池统一特征表的只读准入契约；不拉取报价、不重建特征、不启动训练。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from math import isfinite
from numbers import Integral, Real
from typing import Literal

import numpy as np

from dataprep.clock import fixture_int64, guard_research_season, history_ready_at, utc_time
from infrastructure.contracts import DEV_SEASONS, PRODUCTS, STRESS_SEASON

MARKETS = ("goals", "corners", "cards")
# 固定可用历史范围；未锁定的实验方案不参与基础行准入或授权训练。
_HISTORY = tuple(f"{y}-{(y + 1) % 100:02d}" for y in range(2019, int(STRESS_SEASON[:4])))


@dataclass(frozen=True)
class LegalQuote:
    """上游冻结的真实报价身份证明，绑定到完整候选键和市场范围。"""

    quote_id: str
    candidate_id: str
    fixture_id: int
    league: str
    market: str
    available_at: datetime
    route: Literal["observed", "legal_real_t20"]


@dataclass(frozen=True)
class WaveRow:
    # candidate_id 由上游完整候选键产生，含时钟/玩法/方向/盘口等，不能只有赛果 ID。
    candidate_id: str
    fixture_id: int
    league: str
    market: str
    season: str
    decision_at: datetime
    kickoff_at: datetime
    legal_quote: LegalQuote | None
    feature_available_at: datetime | None
    label_ready_at: datetime | None


@dataclass(frozen=True)
class AdmittedKey:
    fixture_id: np.int64
    candidate_id: str
    league: str
    market: str
    season: str
    quote_id: str
    decision_at: datetime
    quote_available_at: datetime
    quote_route: str


Domain = Literal["big5", "non_big5", "cup", "uefa", "national"]
Purpose = Literal["train", "calibration", "selection", "stress"]
MissingMask = Literal["MISSING", "PERMANENT_MISSING"]
GapScope = tuple[Domain, str, str, str]  # domain, league, market, season

# 按仓库已有 5Dollar/ESPN 名称归类，不复制供应商 ID，不按「杯」字猜赛事。
# 别名仅用于分类、不代表供应商覆盖或自动合并；逐键比较前仍由上游统一 league。
BIG5_LEAGUES = ("英超", "西甲", "意甲", "德甲", "法甲")
_LEAGUES: dict[Domain, tuple[str, ...]] = {
    "big5": BIG5_LEAGUES,
    "non_big5": ("英冠", "西乙", "意乙", "德乙", "法乙", "葡超", "荷甲"),
    "cup": ("英足总杯", "英格兰足总杯", "英联赛杯", "英格兰联赛杯", "国王杯", "德国杯", "意大利杯", "法国杯"),
    "uefa": ("欧冠", "欧联", "欧协联", "欧协联22/23"),
    "national": (
        "欧国联", "欧国联A", "欧国联B", "欧国联C", "欧国联D", "中北美欧国联",
        "欧洲杯", "欧洲杯2024", "欧洲杯预选赛", "欧洲杯2024预选赛",
        "世界杯", "世界杯2022", "世界杯2026", "世预赛附加赛",
        "欧洲区世预赛", "南美世预赛", "亚洲世预赛", "非洲世预赛", "中北美世预赛",
        "美洲杯", "非洲杯", "非洲杯预选赛", "亚洲杯", "国际友谊赛",
    ),
}
_DOMAINS = {league: domain for domain, leagues in _LEAGUES.items() for league in leagues}


def classify_domain(league: str) -> Domain:
    """按上游规范赛事名称区分五域，未知赛事不得归入非五大兜底。"""
    if not isinstance(league, str) or league not in _DOMAINS:
        raise ValueError(f"unmapped canonical league: {league!r}")
    return _DOMAINS[league]


@dataclass(frozen=True)
class PermanentGap:
    """可信上游登记的不可恢复缺口；真实新证据须先修订缺口登记。"""

    features: frozenset[str] = frozenset()
    no_legal_quote: bool = False


@dataclass(frozen=True)
class ExpandedRow:
    """特征值及源已由上游冻结；wave.feature_available_at 是整行有效特征时点。"""

    domain: Domain
    wave: WaveRow
    features: Mapping[str, Real | Decimal | str | None]
    missing_masks: Mapping[str, MissingMask]


@dataclass(frozen=True)
class AdmittedFeatures:
    key: AdmittedKey
    domain: Domain
    values: tuple[Real | Decimal | str | None, ...]
    masks: tuple[MissingMask | None, ...]


@dataclass(frozen=True)
class MaskedOpportunity:
    fixture_id: np.int64
    candidate_id: str
    scope: GapScope
    reason: str


@dataclass(frozen=True)
class ExpandedAdmission:
    product: str
    purpose: Purpose
    label_cutoff: datetime
    feature_names: tuple[str, ...]
    eligible: tuple[AdmittedFeatures, ...]
    masked: tuple[MaskedOpportunity, ...]


def admit_expanded_rows(
    rows: Sequence[ExpandedRow], *, product: str, purpose: Purpose,
    feature_names: Sequence[str], permanent_gaps: Mapping[GapScope, PermanentGap],
    declared_seasons: Sequence[str], label_cutoff: datetime,
) -> ExpandedAdmission:
    """按 (域、赛事、玩法) 逐候选核验真实报价、因果特征和标签成熟。

    永久缺口由逐季来源证明登记，未登记不推断；报价缺失的行只入缺口账。
    调用方先冻结产品实验范围；这里不替代产品自己的候选池规则。
    允许普通/永久缺失特征保留 Null 与掩码，不能把零、NaN、或另一盘口当替代。
    """
    if purpose not in ("train", "calibration", "selection", "stress"):
        raise ValueError("unknown expanded admission purpose")
    names = tuple(feature_names)
    if (isinstance(feature_names, (str, bytes)) or not names
            or any(not isinstance(name, str) or not name or name != name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("feature_names must be unique canonical columns")
    name_set = set(names)
    permitted = {"train": _HISTORY, "calibration": _HISTORY, "selection": DEV_SEASONS,
                 "stress": (STRESS_SEASON,)}[purpose]
    seasons = set(declared_seasons)
    if product not in PRODUCTS:
        raise ValueError("未知产品")
    if not seasons or len(seasons) != len(declared_seasons) or not seasons.issubset(permitted):
        raise ValueError("声明赛季越界：2026-27 只可作独立压测")
    for scope, gap in permanent_gaps.items():
        if not isinstance(scope, tuple) or len(scope) != 4:
            raise ValueError("permanent gap must be scoped by (domain, league, market, season)")
        domain, league, market, season = scope
        if not isinstance(season, str) or season not in (*_HISTORY, STRESS_SEASON):
            raise ValueError("permanent gap season must be registered")
        if (domain != classify_domain(league) or market not in MARKETS
                or not isinstance(gap, PermanentGap) or not isinstance(gap.features, frozenset)
                or not gap.features <= name_set
                or type(gap.no_legal_quote) is not bool):
            raise ValueError("permanent gap must be scoped and use registered features")

    cutoff = utc_time(label_cutoff, "label_cutoff")
    eligible, masked, seen = [], [], set()
    fixture_facts = {}
    for row in rows:
        wave = row.wave
        scope = (row.domain, wave.league, wave.market, wave.season)
        if row.domain != classify_domain(wave.league) or wave.market not in MARKETS:
            raise ValueError("declared domain or market does not match canonical competition")
        gap = permanent_gaps.get(scope, PermanentGap())
        if gap.no_legal_quote and wave.legal_quote is not None:
            raise ValueError("legal quote contradicts frozen permanent gap")
        if set(row.features) != name_set or set(row.missing_masks) != {
            name for name in names if row.features[name] is None
        }:
            raise ValueError("feature columns and explicit null masks must agree")
        values, masks = tuple(row.features[n] for n in names), tuple(row.missing_masks.get(n) for n in names)
        for name, value, mask in zip(names, values, masks, strict=True):
            if name in gap.features:
                if value is not None or mask != "PERMANENT_MISSING":
                    raise ValueError("permanent feature gap must retain a null and permanent mask")
            elif value is None:
                if mask != "MISSING":
                    raise ValueError("permanent mask requires a registered gap")
            elif (not isinstance(value, (Real, Decimal, str))
                  or (isinstance(value, (Real, Decimal)) and not isfinite(value))):
                raise ValueError("feature value must be finite scalar or explicitly null")

        kickoff = utc_time(wave.kickoff_at, "kickoff_at")
        facts = (row.domain, wave.league, wave.season)
        if fixture_facts.setdefault(wave.fixture_id, facts) != facts:
            raise ValueError("fixture has inconsistent frozen competition or season")
        if wave.season not in seasons:
            raise ValueError("输入赛季越界：2026-27 只可作独立压测")
        guard_research_season(role="read_only_stress" if purpose == "stress" else "evaluate",
                              season=wave.season, fixture_at=kickoff)
        fid = fixture_int64(wave.fixture_id)
        cid = wave.candidate_id
        if not isinstance(cid, str) or not cid or cid != cid.strip():
            raise ValueError("候选身份无效")
        if (fid, cid) in seen:
            raise ValueError("重复候选，不允许悄悄重计分母")
        seen.add((fid, cid))
        decision = utc_time(wave.decision_at, "decision_at")
        if decision >= kickoff:
            raise ValueError("决策时点不早于开球")
        # 即使缺盘也不能用赛前的自报时间伪造成熟赛果。
        label = None
        if wave.label_ready_at is not None:
            reported = utc_time(wave.label_ready_at, "label_ready_at")
            if reported < kickoff:
                raise ValueError("label maturity precedes kickoff")
            label = history_ready_at(kickoff, reported)

        quote = wave.legal_quote
        if quote is None:
            reason = "PERMANENTLY_MISSING_LEGAL_QUOTE" if gap.no_legal_quote else "MISSING_LEGAL_QUOTE"
        else:
            available = utc_time(quote.available_at, "quote.available_at")
            if (not isinstance(quote.quote_id, str) or not quote.quote_id or quote.quote_id != quote.quote_id.strip()
                    or isinstance(quote.fixture_id, bool) or not isinstance(quote.fixture_id, Integral)
                    or (quote.fixture_id, quote.candidate_id, quote.league, quote.market) !=
                    (fid, cid, wave.league, wave.market) or quote.route not in ("observed", "legal_real_t20")
                    or available > decision):
                raise ValueError("报价跨候选/联赛/玩法、时点不合法或属于非真盘代理")
            if wave.feature_available_at is None or label is None:
                reason = "MISSING_FEATURE_OR_LABEL_EVIDENCE"
            elif utc_time(wave.feature_available_at, "feature_available_at") > decision:
                raise ValueError("特征或标签时点非法")
            elif label > cutoff or (purpose in ("train", "calibration") and label == cutoff):
                reason = "LABEL_NOT_READY_AT_CUTOFF"
            else:
                key = AdmittedKey(fid, cid, wave.league, wave.market, wave.season,
                                  quote.quote_id, decision, available, quote.route)
                eligible.append(AdmittedFeatures(key, row.domain, values, masks))
                continue
        masked.append(MaskedOpportunity(fid, cid, scope, reason))
    return ExpandedAdmission(product, purpose, cutoff, names, tuple(eligible), tuple(masked))


@dataclass(frozen=True)
class PairedDenominator:
    roster_count: int
    admission_masked_count: int  # 准入前已排除，不算作臂漏交或共同质量分母。
    common: tuple[AdmittedKey, ...]
    baseline_missing: tuple[AdmittedKey, ...]
    candidate_missing: tuple[AdmittedKey, ...]
    baseline_extra: tuple[AdmittedKey, ...]
    candidate_extra: tuple[AdmittedKey, ...]
    status: Literal["OK", "HOLD"]


def pair_common_denominator(
    roster: ExpandedAdmission, baseline: Sequence[AdmittedKey], candidate: Sequence[AdmittedKey],
) -> PairedDenominator:
    """两臂只能在独立冻结 Dev 原分母的完整共同键上配对，缺交/多交保持 HOLD。"""
    if roster.purpose != "selection":
        raise ValueError("paired Dev comparison requires a frozen selection roster")
    ordered = tuple(row.key for row in roster.eligible)
    expected, base, cand = set(ordered), set(baseline), set(candidate)
    if any(key.season not in DEV_SEASONS for key in expected | base | cand):
        raise ValueError("paired comparison accepts Dev keys only; stress is isolated")
    if any(len(keys) != len(rows) for keys, rows in ((expected, ordered), (base, baseline), (cand, candidate))):
        raise ValueError("duplicate candidate would inflate the paired denominator")
    common = tuple(key for key in ordered if key in base and key in cand)
    baseline_missing = tuple(key for key in ordered if key not in base)
    candidate_missing = tuple(key for key in ordered if key not in cand)
    baseline_extra = tuple(key for key in baseline if key not in expected)
    candidate_extra = tuple(key for key in candidate if key not in expected)
    status = "OK" if common and not (baseline_missing or candidate_missing or baseline_extra or candidate_extra) else "HOLD"
    return PairedDenominator(len(ordered), len(roster.masked), common, baseline_missing, candidate_missing,
                             baseline_extra, candidate_extra, status)

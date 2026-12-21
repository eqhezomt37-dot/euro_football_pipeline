"""M3.06 真实 T-20 / 终盘代理的离线配对合同，不训练或修改报价。

调用方先做 OD01/Q017、逐窗同预算与合法候选冻结。这里只接受已核准的双边
报价和赛程身份；不从历史下载时间、phase 标签或结果文件推断可用性。
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from math import isfinite
from numbers import Integral, Real

import numpy as np

from v4.data.clock import history_ready_at, planned_cutoff, utc_time
from v4.legacy.m3_protocol import DEV_SEASONS, MARKETS, STRESS_SEASON

J1_SIGMA = 0.008
REAL_T20 = "legal_real_t20"
CLOSING = "closing_proxy_training_only"
_FIT_SEASONS = ("2019-20", "2020-21", "2021-22", *DEV_SEASONS)


def _finite(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _identity(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip()


@dataclass(frozen=True, order=True)
class QuoteKey:
    # 一行是一组已核准的整双边报价，line_quarters 不是浮点近似键。
    # pair_id 是既有训练特征的配对 ID；它不能替代庄家/阶段/盘口等完整身份。
    fixture_id: np.int64
    pair_id: str
    league: str
    season: str
    market: str
    offer: str
    period: str
    bookmaker: str
    line_quarters: int
    schedule_id: str
    kickoff_at: datetime

    def __post_init__(self) -> None:
        if (isinstance(self.fixture_id, bool) or not isinstance(self.fixture_id, Integral)
                or not 0 < self.fixture_id < 2**63):
            raise ValueError("fixture_id must be a positive Int64")
        if (not all(map(_identity, (self.pair_id, self.league, self.offer, self.bookmaker, self.schedule_id)))
                or self.market not in MARKETS or self.period not in ("full", "half")
                or self.season not in (*_FIT_SEASONS, STRESS_SEASON)
                or isinstance(self.line_quarters, bool) or not isinstance(self.line_quarters, Integral)):
            raise ValueError("invalid canonical quote key")
        object.__setattr__(self, "fixture_id", np.int64(self.fixture_id))
        object.__setattr__(self, "line_quarters", int(self.line_quarters))
        object.__setattr__(self, "kickoff_at", utc_time(self.kickoff_at, "kickoff_at"))

    @property
    def decision_at(self) -> datetime:
        return planned_cutoff("live_t20", kickoff_at=self.kickoff_at)


@dataclass(frozen=True)
class Quote:
    key: QuoteKey
    quote_id: str
    source: str
    route: str
    time_evidence: str
    quote_evidence: str
    available_at: datetime
    source_at: datetime | None
    price_a_decimal: float  # 规范首侧，大/主；对面小/客。不得按赔率值重新选向。
    price_b_decimal: float
    collected_at: datetime | None = None

    def __post_init__(self) -> None:
        if (not isinstance(self.key, QuoteKey) or not _identity(self.quote_id) or not _identity(self.source)
                or self.quote_evidence not in ("Q01", "Q02")
                or any(not _finite(p) or p <= 1 for p in (self.price_a_decimal, self.price_b_decimal))):
            raise ValueError("requires an observed/reconstructed legal two-sided quotation")
        available = utc_time(self.available_at, "quote.available_at")
        source_at = None if self.source_at is None else utc_time(self.source_at, "quote.source_at")
        collected = None if self.collected_at is None else utc_time(self.collected_at, "quote.collected_at")
        if source_at is not None and (source_at > available or source_at >= self.key.kickoff_at
                                      or (collected is not None and collected < source_at)):
            raise ValueError("illegal quote time order")
        if self.route == REAL_T20:
            if (source_at is None or self.time_evidence not in ("T1", "T2", "T3A")
                    or available > self.key.decision_at
                    or (self.time_evidence == "T1" and (collected is None or collected > available))):
                raise ValueError("real T-20 requires causal quote evidence, not a closing proxy")
        elif self.route != CLOSING or self.time_evidence != "T3B":
            raise ValueError("closing is a distinct T3B training-only route")
        # 历史 T2/T3A 下载可晚于保守恢复时点，不冒充当时确实在线采到。
        object.__setattr__(self, "available_at", available)
        object.__setattr__(self, "source_at", source_at)
        object.__setattr__(self, "collected_at", collected)

    @property
    def age_seconds(self) -> float | None:
        # 仅诊断真实 T-20。角、牌不设统一硬年龄门禁。
        return (self.key.decision_at - self.source_at).total_seconds() if self.route == REAL_T20 else None

    @property
    def skew(self) -> float:
        # 与 water_lines.de_vig_prob 的十进制双边去水公式相同。
        first, second = 1.0 / self.price_a_decimal, 1.0 / self.price_b_decimal
        return first / (first + second) - 0.5


def _quote_index(quotes: Iterable[Quote], route: str) -> dict[QuoteKey, Quote]:
    index = {}
    for quote in quotes:
        if quote.route != route:
            raise ValueError(f"unexpected quote route, expected {route}")
        if quote.key in index:
            raise ValueError("duplicate canonical quote: freeze one identity before pairing")
        index[quote.key] = quote
    return index


@dataclass(frozen=True)
class QuotePairs:
    pairs: tuple[tuple[Quote, Quote], ...]  # 真实 T-20、终盘，不互相回填。
    missing_closing: tuple[QuoteKey, ...]
    missing_t20: tuple[QuoteKey, ...]


def pair_quotes(t20: Iterable[Quote], closing: Iterable[Quote]) -> QuotePairs:
    """只配完全相同庄家、玩法、时段、盘口线及赛程；另列双向未配键。"""
    real, proxy = _quote_index(t20, REAL_T20), _quote_index(closing, CLOSING)
    return QuotePairs(tuple((real[key], proxy[key]) for key in sorted(real.keys() & proxy.keys())),
                      tuple(sorted(real.keys() - proxy.keys())), tuple(sorted(proxy.keys() - real.keys())))


@dataclass(frozen=True)
class MarketResiduals:
    market: str
    residuals: tuple[float, ...]
    mean_absolute_delta: float | None
    sigma: float | None


@dataclass(frozen=True)
class TrainFold:
    pairs: QuotePairs
    markets: tuple[MarketResiduals, ...]
    cutoff: datetime


def fit_residuals(t20: Iterable[Quote], closing: Iterable[Quote], *,
                  train_cutoff: datetime, label_ready: Mapping[int, datetime],
                  validation: Iterable[Quote]) -> TrainFold:
    """只用共同历史 fit 键估计先验。validation 只用于查边界，不取水位或结果。"""
    cutoff = utc_time(train_cutoff, "train_cutoff")
    val = _quote_index(validation, REAL_T20)
    if not val or any(key.season not in DEV_SEASONS or key.decision_at < cutoff for key in val):
        raise ValueError("requires a later, strictly isolated Dev validation cohort")
    val_ids = {key.fixture_id for key in val}
    t20, closing = tuple(t20), tuple(closing)
    for quote in (*t20, *closing):
        key = quote.key
        ready = label_ready.get(key.fixture_id)
        if (key.season not in _FIT_SEASONS or key.fixture_id in val_ids or quote.available_at >= cutoff
                or (quote.collected_at is not None and quote.route == CLOSING and quote.collected_at >= cutoff)
                or ready is None or utc_time(ready, "label_ready") < key.kickoff_at
                or history_ready_at(key.kickoff_at, ready) >= cutoff):
            raise ValueError("non-causal, exposed or same-fixture row in fit")
    pairs = pair_quotes(t20, closing)
    if not pairs.pairs:
        raise ValueError("no common legal T-20/closing fit pairs")
    stats = []
    for market in MARKETS:
        values = tuple(real.skew - proxy.skew for real, proxy in pairs.pairs if real.key.market == market)
        sigma = float(np.std(values, ddof=1)) if len(values) >= 2 else None
        # 常数差不产生有效的高斯 sigma；独立报告非零均绝对差，绝不拿它替代标准差。
        stats.append(MarketResiduals(market, values, float(np.mean(np.abs(values))) if values else None,
                                     sigma if sigma and isfinite(sigma) and len(set(values)) > 1 else None))
    return TrainFold(pairs, tuple(stats), cutoff)


@dataclass(frozen=True)
class TrainingSkew:
    key: QuoteKey
    input_quote_id: str
    input_route: str
    mkt_water_skew: tuple[float, float]  # 只变训练特征；真实报价与结算均不重写。


def training_skews(fold: TrainFold, arm: str, *, seed: int) -> tuple[TrainingSkew, ...]:
    """以同一已冻结 fit 对批量生成 J0/J1/J2/J3 或无扰动真 T-20 特征。

    J1 复用旧版字符串 pair_id 排序与 seed 约定，假定每对已按主/大在先定向；
    旧版完整训练集合/顺序不同仍需实证 A/A。J3 仅提供经验扰动接口，不自动晋级。
    """
    if arm not in ("real_t20", "j0", "j1", "j2", "j3"):
        raise ValueError("unknown M3.06 training arm")
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    pairs = sorted(fold.pairs.pairs, key=lambda p: p[0].key.pair_id)
    if not pairs or any(real.key != proxy.key or real.key.season not in _FIT_SEASONS
                        or real.route != REAL_T20 or proxy.route != CLOSING for real, proxy in pairs):
        raise ValueError("training routing requires legal, matched and non-exposed fit pairs")
    if len({p[0].key.pair_id for p in pairs}) != len(pairs):
        raise ValueError("one exact quote pair per frozen pair_id required for jitter")
    rng = np.random.default_rng(int(seed) * 1_000_003 + 20261214)
    normal = rng.normal(0.0, J1_SIGMA if arm == "j1" else 1.0, size=len(pairs)) if arm in ("j1", "j2") else ()
    stats = {stat.market: stat for stat in fold.markets}
    rows = []
    for i, (real, proxy) in enumerate(pairs):
        quote = real if arm == "real_t20" else proxy
        skew = quote.skew
        if arm in ("j1", "j2", "j3"):
            market = stats[quote.key.market]
            if arm == "j1":
                shift = normal[i]
            elif arm == "j2":
                if market.sigma is None:
                    raise ValueError(f"HOLD: insufficient/constant common {market.market} residuals for sigma")
                shift = normal[i] * market.sigma
            else:
                if len(market.residuals) < 2:
                    raise ValueError(f"HOLD: insufficient common {market.market} residuals for empirical perturbation")
                # 保留训练历史差值的零点与方向，不先取绝对值再猜分布。
                shift = market.residuals[rng.integers(len(market.residuals))]
            skew = float(np.clip(skew + shift, -0.49, 0.49))
        rows.append(TrainingSkew(quote.key, quote.quote_id, quote.route, (skew, -skew)))
    return tuple(rows)


@dataclass(frozen=True)
class Comparison:
    status: str
    denominator: int
    common: tuple[Quote, ...]
    missing: dict[str, tuple[QuoteKey, ...]]
    # 每市场 (共同样本数, 平均配对差值)；不跨玩法混合打总分。
    deltas: dict[str, dict[str, tuple[int, float | None]]]


def paired_differences(evaluation: Iterable[Quote], arms: Mapping[str, Mapping[Quote, float]], *,
                       baseline: str, stress_only: bool = False) -> Comparison:
    """仅在原始真实 T-20 报价和冻结结算线比较各臂每机会指标。

    evaluation 必须是独立冻结的资格分母；缺少任一臂的行仍登记 HOLD，不把交集
    冒充完整覆盖。arms 提交的是同方向/同量纲指标值；不在此做产品决策。
    """
    roster = _quote_index(evaluation, REAL_T20)
    seasons = (STRESS_SEASON,) if stress_only else DEV_SEASONS
    if not roster or any(key.season not in seasons for key in roster):
        raise ValueError("evaluation must be isolated Dev or expressly read-only stress")
    if len(arms) < 2 or baseline not in arms:
        raise ValueError("comparison requires a baseline and a challenger")
    frozen = set(roster.values())
    for values in arms.values():
        if not set(values) <= frozen or not all(map(_finite, values.values())):
            raise ValueError("arm contains a changed, proxy, non-finite or non-roster evaluation row")
    common_set = frozen.intersection(*(set(values) for values in arms.values()))
    common = tuple(roster[key] for key in sorted(roster) if roster[key] in common_set)
    missing = {arm: tuple(key for key in sorted(roster) if roster[key] not in values)
               for arm, values in arms.items()}
    deltas = {}
    for arm, values in arms.items():
        if arm == baseline:
            continue
        deltas[arm] = {}
        for market in MARKETS:
            diff = tuple(float(values[q]) - float(arms[baseline][q]) for q in common if q.key.market == market)
            if not all(map(_finite, diff)):
                raise ValueError("non-finite paired difference")
            # 缩放后累计，避免有限的较大指标直接求和溢出。
            mean = sum(v / len(diff) for v in diff) if diff else None
            deltas[arm][market] = (len(diff), mean)
    return Comparison("HOLD" if len(common) != len(roster) else "STRESS_ONLY" if stress_only else "DIAGNOSTIC",
                      len(roster), common, missing, deltas)

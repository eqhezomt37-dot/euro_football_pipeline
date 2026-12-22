"""Pure contracts: strict config, point-in-time rules and content identities."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from hashlib import sha256
import json
import math
from numbers import Integral, Real
from pathlib import Path
import re
from typing import Protocol, Sequence

import numpy as np

# 核心产品/赛季身份不取决于某次研究的预注册状态。
_PRODUCT_CLOCK = {
    "big5_early": "early_1900", "big5_live": "live_t20", "ww_win_dd": "early_1900",
    "jc_big5_2x1": "early_1900", "zc_leadgen": "sale_end_minus_180m",
}
PRODUCTS = tuple(_PRODUCT_CLOCK)

VIEWS = frozenset(("L6d", "L6c", "L3c", "L7d", "Lfh", "L1c"))
FAMILIES = frozenset(("lin_reg", "cls_bt", "krr_nys", "lgb_reg", "xgb_reg", "lgb_cls"))
DEV = ("2023-24", "2024-25", "2025-26")
REFERENCE = "2026-27"
DEV_SEASONS = ("2022-23", *DEV)
STRESS_SEASON = REFERENCE
TRACKS = frozenset(("early", "live_j1"))


def season_is_exposed(season: str) -> bool:
    """统一校验连续赛季标签；26/27 及以后仅供只读压测。"""
    match = re.fullmatch(r"([0-9]{2}|[0-9]{4})[-/]([0-9]{2}|[0-9]{4})", season) if isinstance(season, str) else None
    if not match:
        raise ValueError(f"invalid season: {season!r}")
    start, end = match.groups()
    year = int(start) + (2000 if len(start) == 2 else 0)
    if int(end) != ((year + 1) % 100 if len(end) == 2 else year + 1):
        raise ValueError(f"invalid consecutive season: {season!r}")
    return year >= 2026


def digest_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(value) -> bytes:
    """规范 UTF-8 JSON；行终止符由各文件格式自行决定。"""
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def digest_json(value) -> str:
    return sha256(canonical_json_bytes(value)).hexdigest()


def _parse_json(raw: bytes) -> dict:
    def unique(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate JSON key: {k}")
            out[k] = v
        return out
    def reject_constant(value):
        raise ValueError(f"non-finite JSON number: {value}")
    result = json.loads(raw.decode("utf-8-sig"),
                        object_pairs_hook=unique, parse_constant=reject_constant)
    if not isinstance(result, dict):
        raise ValueError("JSON root must be an object")
    return result


def read_json(path: Path) -> dict:
    return _parse_json(path.read_bytes())


def read_frozen_active(path: Path, expected_sha: str) -> tuple[dict, str]:
    """同一份字节快照解析与验签；语义身份跨平台，原始字节身份用于回执。"""
    raw = path.read_bytes()
    active = _parse_json(raw)
    if digest_json(active) != expected_sha:
        raise ValueError("active configuration differs from the frozen baseline; never silently rebase")
    return active, sha256(raw).hexdigest()


@dataclass(frozen=True)
class Arm:
    id: str
    views: tuple[str, ...] | None
    families: tuple[str, ...] | None


def _subset(value, allowed, name):
    if value is None:
        return None
    if (not isinstance(value, list) or not value
            or any(not isinstance(x, str) or x not in allowed for x in value)
            or len(set(value)) != len(value)):
        raise ValueError(f"invalid {name}: {value}")
    return tuple(value)


def _family_weights(value):
    """Validate optional track family weights; downstream replay normalizes positive weights."""
    if value is None:
        return
    if (not isinstance(value, dict) or not value
            or any(not isinstance(key, str) or key not in FAMILIES for key in value)):
        raise ValueError(f"invalid family_weights: {value}")
    for weight in value.values():
        if (isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(weight) or weight <= 0):
            raise ValueError(f"invalid family_weights: {value}")


def validate_plan(plan: dict) -> tuple[Arm, ...]:
    if plan.get("schema") != 2 or plan.get("mode") != "screen_only":
        raise ValueError("only schema 2 offline screen plans are supported")
    if tuple(plan.get("dev_seasons", ())) != DEV or plan.get("reference_season") != REFERENCE:
        raise ValueError("this frozen baseline protocol has fixed seasons")
    if plan.get("expected_windows") != 36:
        raise ValueError("frozen V3.4 baseline requires 36 windows")
    active_sha = plan.get("active_semantic_sha256")
    if ("active_sha256" in plan or not isinstance(active_sha, str)
            or not re.fullmatch(r"[0-9a-f]{64}", active_sha)):
        raise ValueError("active semantic SHA256 is required; raw SHA256 is not a plan identity")
    if not re.fullmatch(r"[0-9a-f]{40}", plan.get("base_commit", "")):
        raise ValueError("base commit SHA is required")
    if set(plan.get("anchors", {})) != {"early", "live_j1"}:
        raise ValueError("both frozen anchors are required")
    tracks = plan.get("tracks", {})
    if tracks and set(tracks) != TRACKS:
        raise ValueError("track family weights must declare early and live_j1 together")
    for track, config in tracks.items():
        if not isinstance(config, dict) or set(config) - {"family_weights"}:
            raise ValueError(f"unsupported {track} track fields")
        _family_weights(config.get("family_weights"))
    arms = []
    for row in plan["arms"]:
        if set(row) != {"id", "views", "families"}:
            raise ValueError("unsupported arm fields")
        ident = row["id"]
        if not isinstance(ident, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", ident):
            raise ValueError("invalid arm id")
        arms.append(Arm(ident, _subset(row["views"], VIEWS, "views"),
                        _subset(row["families"], FAMILIES, "families")))
    if not arms or arms[0] != Arm("champion", None, None):
        raise ValueError("first arm must be the unchanged champion")
    if len(arms) > 12 or len({a.id for a in arms}) != len(arms):
        raise ValueError("duplicate arm or screen budget exceeded")
    return tuple(arms)


def assert_asof(*, available_at: datetime, decision_at: datetime, kickoff_at: datetime) -> None:
    """For new pre-match snapshots; legacy OOF without proof remains unverified."""
    if any(t.tzinfo is None or t.utcoffset() is None
           for t in (available_at, decision_at, kickoff_at)):
        raise ValueError("all timestamps must be timezone aware")
    # Python 同时区 datetime 比较可能忽略 DST 回拨的 fold；先按同一 UTC 时间轴比较。
    available, decision, kickoff = (t.astimezone(timezone.utc) for t in (available_at, decision_at, kickoff_at))
    if not available <= decision < kickoff:
        raise ValueError("point-in-time violation")


def assert_anchor(actual: dict, expected: dict) -> None:
    required = {"picks", "unbeaten_rate", "pure_unit", "pure_unit_dd"}
    if set(expected) != required:
        raise ValueError("incomplete baseline anchor")
    for key in required:
        if actual.get(key) != expected[key]:
            raise ValueError(f"baseline A/A failed: {key}: {actual.get(key)} != {expected[key]}")


# 实盘标准盘口候选键；不把票 ID、报价记录 ID 或输出修订混成同一个身份。
# 理论推算轴的非四分之一盘口保留原模型口径，不强行折算成此处的报价键。
@dataclass(frozen=True)
class CandidateKey:
    fixture_id: int
    clock: str
    decision_at: datetime
    market: str
    period: str
    direction: str
    target: str
    line_quarters: int | None

    @classmethod
    def from_quote(cls, *, fixture_id: int, clock: str, available_at: datetime,
                   decision_at: datetime, kickoff_at: datetime, market: str,
                   period: str, direction: str, target: str,
                   line: Real | Decimal | None) -> CandidateKey:
        """时点合法后归一到 UTC/Int64；盘口缺失不折成 0。"""
        assert_asof(available_at=available_at, decision_at=decision_at, kickoff_at=kickoff_at)
        if isinstance(fixture_id, bool) or not isinstance(fixture_id, Integral) or not 0 < fixture_id < 2**63:
            raise ValueError("fixture_id 必须是正 Int64；旧溢出值应先在来源层修复")
        if any(not isinstance(x, str) or not x.strip() or x != x.strip()
               for x in (clock, market, period, direction, target)):
            raise ValueError("候选身份字段必须是规范化的非空字符串")
        ticks = None
        if line is not None:
            if isinstance(line, bool) or not isinstance(line, (Real, Decimal)):
                raise ValueError("盘口必须为数值或 null")
            # 用精确比值校验，不让 Decimal 精度或浮点舍入把非四分之一值磨平。
            try:
                numerator, denominator = (int(line), 1) if isinstance(line, Integral) else line.as_integer_ratio()
            except (OverflowError, ValueError) as exc:
                raise ValueError("盘口必须是有限的四分之一刻度") from exc
            ticks, remainder = divmod(numerator * 4, denominator)
            if remainder or not -(2**63) <= ticks < 2**63:
                raise ValueError("盘口必须是有限的四分之一刻度")
        return cls(int(fixture_id), clock, decision_at.astimezone(timezone.utc),
                   market, period, direction, target, ticks)


def validate_product_recipes(recipes: dict) -> None:
    """验证五线配方清单；仅验结构与身份，不代替冻结包字节/预测结果的逐键复刻。

    以产品名为键，值声明 clock、predictor、model_id、feature_cols、key_dtypes；
    副线另声明 target / n_classes。model_id 是该线实际绑定的包或模型版本身份。
    """
    from collections.abc import Mapping
    import polars as pl
    from model.heads.goal_margin import WW_55_COLS

    if not isinstance(recipes, Mapping) or set(recipes) != set(_PRODUCT_CLOCK):
        raise ValueError("必须逐一声明全部五条独立产品线")
    # Big5 不在副线表内：不把其研究目标或特征数锁死。
    addon_recipes = {"ww_win_dd": ("ww_ensemble_55f", ("goal_margin", 7)),
                     "jc_big5_2x1": ("jc_linear_55f", ("goal_margin", 7)),
                     "zc_leadgen": ("zc_linear_5f", ("1x2", 3))}
    model_ids = set()
    for product, clock in _PRODUCT_CLOCK.items():
        recipe = recipes[product]
        if not isinstance(recipe, Mapping) or recipe.get("clock") != clock:
            raise ValueError(f"{product}: clock 与产品不匹配")
        # 各线可共享公共特征，但不能共用一个模型包或把 Early/Live 时钟互换。
        model_id = recipe.get("model_id")
        if (not isinstance(model_id, str) or not model_id.strip() or model_id != model_id.strip()
                or model_id in model_ids):
            raise ValueError(f"{product}: model_id 缺失或跨产品共用")
        model_ids.add(model_id)
        key_types = recipe.get("key_dtypes")
        if not isinstance(key_types, Mapping) or not ({"match_id", "fixture_id"} & key_types.keys()):
            raise ValueError(f"{product}: 缺少比赛键类型")
        for name in {"match_id", "fixture_id"} & key_types.keys():
            dtype = key_types[name]
            if not (dtype is np.int64 or dtype is pl.Int64 or dtype == "int64"):
                raise ValueError(f"{product}: {name} 必须显式为 int64")
        cols = recipe.get("feature_cols")
        if (not isinstance(cols, (tuple, list)) or not cols
                or not all(isinstance(c, str) and c and c == c.strip() for c in cols)
                or len(set(cols)) != len(cols)):
            raise ValueError(f"{product}: feature_cols 须为有序非重复列名")
        predictor, target = addon_recipes.get(product, (product, None))
        if product in ("ww_win_dd", "jc_big5_2x1") and tuple(cols) != tuple(WW_55_COLS):
            raise ValueError(f"{product}: 需要现役有序 55F；16F 壳与错序列均不可用")
        if product == "zc_leadgen" and len(cols) != 5:
            raise ValueError(f"{product}: 需要独立 5F")
        if recipe.get("predictor") != predictor:
            raise ValueError(f"{product}: predictor 不匹配")
        if target is not None and (type(recipe.get("n_classes")) is not int
                                   or (recipe.get("target"), recipe["n_classes"]) != target):
            raise ValueError(f"{product}: target / n_classes 必须是 {target}")


# 算法族只声明接口；引擎和原生适配器均可独立使用。
Scalar = int | float | str | None
Matrix = tuple[tuple[Scalar, ...], ...]


class Predictor(Protocol):
    def __call__(self, features: Matrix, /) -> Sequence[Sequence[float]]: ...


class Trainer(Protocol):
    def __call__(self, features: Matrix, labels: tuple[Scalar, ...], weights: tuple[float, ...],
                 /, *, seed: int) -> Predictor: ...


@dataclass(frozen=True)
class Family:
    name: str
    version: str
    fit: Trainer


@dataclass(frozen=True)
class Settlement:
    product: str
    unit_id: np.int64
    scope: str
    sales_day: date
    decision_at: datetime
    status: str
    outcome: bool | None
    stake_cents: int
    gross_cents: int | None
    event: str | None = None
    true_quote: bool | None = None
    quoted_gross_cents: int | None = None
    zc_game: str | None = None
    golden_issue: bool = False
    budget_cents: int | None = None
    paid_units: int = 0
    winning_units: tuple[tuple[str, int], ...] = ()
    evidence_id: str | None = None

    @property
    def net_cents(self) -> int | None:
        return None if self.gross_cents is None else self.gross_cents - self.stake_cents

    @property
    def future_rollover_used(self) -> bool:
        # 接口只吃本期比赛结果和本期官方单注奖金，无开奖或奖池字段可回流决策。
        return False


def ticket_integer(value: int, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def ticket_scope(season: str) -> str:
    if season in DEV_SEASONS:
        return "DEV"
    if season == STRESS_SEASON:
        return "STRESS_ONLY"
    raise ValueError("receipt season must belong to frozen Dev or stress scope")

"""M3.02–M3.06 只读预注册门禁，不启动筛选、训练或搜参。

冻结配方、逐联赛规范赛季归属与报价来源身份由可信上游提供。本模块核对
实际输入与登记字段，可拦截明确泄漏，不用统一的 7 月历法猜各联赛赛季，
也不能识别上游错标的历史赛季。结构通过不等于实证验收或执行授权。
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from numbers import Integral
from pathlib import Path
import re
from typing import Literal

import numpy as np

from matchdata.clock import utc_time
from infrastructure.contracts import digest_json, read_json
from legacy.m3_protocol import (
    DEV_SEASONS, MARKETS, PRODUCTS, SCREEN_ARMS_MAX, SCREEN_ARMS_MIN, STRESS_SEASON,
    load_protocol, validate_screen_arms,
)

_PLAN_DIR = Path(__file__).resolve().parents[1] / "configs" / "plans"
_PHASES = ("M3.02", "M3.03", "M3.04", "M3.05", "M3.06")
_EXTRA_EVIDENCE = {
    "M3.04": ("DEP01", "Q024"),
    "M3.05": ("Q006", "Q007", "Q008", "admitted_architecture_and_feature_candidates"),
    "M3.06": ("OD01", "Q017", "frozen_common_legal_real_t20_validation_set"),
}
_SHA = re.compile(r"[0-9a-f]{64}")
Purpose = Literal["train", "selection", "stress"]


class WaveHold(ValueError):
    """缺冻结身份或有效臂不足：等待证据，不能自动补臂。"""


@dataclass(frozen=True)
class WaveGroup:
    group_id: str
    stage: str
    products: tuple[str, ...]
    arm_ids: tuple[str, ...]
    evidence_ids: tuple[str, ...] = ()
    keep_first_distinct_to_min: bool = False
    market: str | None = None


def load_wave_groups() -> dict[str, WaveGroup]:
    """读取已有两份 M3.02–M3.06 模板；M3.04 尚无注册组，不临时造臂。"""
    groups = {}
    for name in ("m3_arch_feature_specs.json", "m3_window_odds_specs.json"):
        spec = read_json(_PLAN_DIR / name)
        constraints = spec["constraints"]
        if (spec["status"] != "PREREGISTRATION_ONLY"
                or (constraints["min_arms"], constraints["max_arms"]) != (SCREEN_ARMS_MIN, SCREEN_ARMS_MAX)
                or tuple(constraints["dev_seasons"]) != DEV_SEASONS
                or constraints["stress"]["season"] != STRESS_SEASON
                or constraints["stress"].get("fit_allowed", False) is not False
                or any(constraints["stress"].get(flag) is not False for flag in
                       ("tuning_allowed", "selection_allowed", "promotion_allowed"))):
            raise ValueError(f"模板与 M3 防泄漏或预算合同不符：{name}")
        for row in spec["groups"]:
            arm_ids = tuple(arm["arm_id"] for arm in row["arms"])
            validate_screen_arms(arm_ids)
            group_id, stage, products = row["group_id"], row["stage"], tuple(row["products"])
            market = row.get("market")
            if (group_id in groups or stage not in _PHASES or not products
                    or len(set(products)) != len(products) or set(products) - set(PRODUCTS)
                    or (market is not None and market not in MARKETS)):
                raise ValueError(f"模板组身份或产品/玩法范围错误：{group_id}")
            # 原模板牌盘起季仅作参考，逐联赛的合规报价由数据回执动态裁决。
            evidence = (*row.get("questions", ()), *row.get("activation", ()))
            groups[group_id] = WaveGroup(group_id, stage, products, arm_ids, evidence,
                                         row.get("b1_dedup", {}).get("selection") == "first_distinct_to_min_arms",
                                         market)
    return groups


def validate_wave_dependencies(stage: str, receipts: Mapping[str, str], *,
                               group: WaveGroup | None = None) -> None:
    """验证必需前置回执身份。只有之前的波位是依赖，同位 .04/.06 不互相等待。"""
    if stage not in _PHASES or (group is not None and group.stage != stage):
        raise ValueError("M3 波次与组不匹配")
    cfg = load_protocol()["protocol"]
    required = set(cfg["execution"]["m3_01_prerequisites"]) | set(cfg["execution"]["required_code_gates"])
    for slot in (slot for wave in cfg["waves"] for slot in wave):
        if stage in slot:
            break
        required.update(slot)
    required.update(_EXTRA_EVIDENCE.get(stage, ()))
    if group is not None:
        required.update(group.evidence_ids)
    for name in sorted(required):
        value = receipts.get(name)
        if value is None:
            continue
        if not isinstance(value, str) or not _SHA.fullmatch(value):
            raise ValueError(f"无效冻结前置回执：{name}")
    if missing := sorted(name for name in required if receipts.get(name) is None):
        raise WaveHold("缺少冻结前置回执：" + ", ".join(missing))


@dataclass(frozen=True)
class FrozenArms:
    kept: tuple[str, ...]
    aliases: tuple[tuple[str, str], ...]


def _validate_recipe_payload(value: object) -> None:
    # 待比的是实际行为，不是每次运行随机变化的标识或事后成绩。
    if isinstance(value, dict):
        for key, subvalue in value.items():
            if not isinstance(key, str) or key.casefold() in {"arm_id", "run_id", "score", "result", "results"}:
                raise ValueError("有效配方不得含展示身份、运行身份或结果")
            _validate_recipe_payload(subvalue)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _validate_recipe_payload(item)


def resolve_frozen_arms(group: WaveGroup, product: str, window_ids: Sequence[str],
                        effective_recipes: Mapping[str, Mapping[str, dict]]) -> FrozenArms:
    """比较逐窗已解析有效配方，不能把 arm 名称、结果或运行 ID 当成差异。

    recipe 是规范化的有效行为（含实际训练键/参数，按组合同），不是模板名或
    结果。映射键排序不影响身份；单位、显式默认值与数字表示（如 1/1.0）须先
    由调用方归一，保留真正有语义的序列顺序，不从模板别名猜等价。
    """
    validate_screen_arms(group.arm_ids)
    if product not in group.products:
        raise ValueError("当前产品未在该实验组预注册")
    windows = tuple(window_ids)
    if (isinstance(window_ids, (str, bytes)) or not windows or len(set(windows)) != len(windows)
            or any(not isinstance(w, str) or not w or w != w.strip() for w in windows)):
        raise ValueError("需要唯一、有序的已登记窗")
    if set(effective_recipes) - set(group.arm_ids):
        raise ValueError("冻结配方含未登记臂")
    if set(effective_recipes) != set(group.arm_ids):
        raise WaveHold("未提供所有登记臂的冻结配方，不能按结果择臂")
    by_identity: dict[str, str] = {}
    aliases, kept = [], []
    for arm in group.arm_ids:
        by_window = effective_recipes[arm]
        if set(by_window) != set(windows) or any(not isinstance(x, dict) or not x for x in by_window.values()):
            raise WaveHold(f"{arm} 缺完整逐窗有效配方")
        payload = [by_window[window] for window in windows]
        _validate_recipe_payload(payload)
        identity = digest_json(payload)
        if identity in by_identity:
            aliases.append((arm, by_identity[identity]))
        else:
            by_identity[identity] = arm
            kept.append(arm)
    if group.keep_first_distinct_to_min:
        kept = kept[:SCREEN_ARMS_MIN]  # 只用预登记顺序补足最低臂数，不基于结果使用备选。
    if len(kept) < SCREEN_ARMS_MIN:
        raise WaveHold("有效配方去重后不足 4 臂")
    validate_screen_arms(kept)
    return FrozenArms(tuple(kept), tuple(aliases))


def validate_wave_arms(resolved: FrozenArms, selected: Sequence[str]) -> None:
    """实际首轮臂必须等于去重后的冻结收据，别名（含 B1 重复）不能占预算。"""
    validate_screen_arms(selected)
    if tuple(selected) != resolved.kept:
        raise ValueError("实际初筛臂与去重后的冻结配方不符（含 B1 重复或未冻结臂）")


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


@dataclass(frozen=True)
class WaveAdmission:
    group_id: str
    product: str
    label_cutoff: datetime
    purpose: Purpose
    eligible: tuple[AdmittedKey, ...]
    masked: tuple[tuple[np.int64, str, str], ...]  # match id / candidate id / 原因


def admit_wave_rows(rows: Sequence[WaveRow], *, group: WaveGroup, product: str,
                    purpose: Purpose, declared_seasons: Sequence[str],
                    label_cutoff: datetime) -> WaveAdmission:
    """按同一场、同一候选与 (league, market) 的真实合规报价准入。

    早季缺盘记掩码、不纳入分母；22/23 不作为统一牌盘截点。J1 等历史代理
    只允许作为另外登记的训练变换，不能冒充共同准入报价。
    """
    if product not in group.products or purpose not in ("train", "selection", "stress"):
        raise ValueError("未知产品/用途或未注册产品")
    data = load_protocol()["protocol"]["data"]
    oldest = int(data["legal_history_start"][:4])
    open_year = int(STRESS_SEASON[:4])
    permitted = {
        "train": {f"{start}-{(start + 1) % 100:02d}" for start in range(oldest, open_year)},
        "selection": set(DEV_SEASONS),
        "stress": {STRESS_SEASON},
    }[purpose]
    season_set = set(declared_seasons)
    if (not season_set or len(season_set) != len(declared_seasons) or not season_set <= permitted
            or any(row.season not in season_set for row in rows)):
        raise ValueError("声明或实际输入赛季越界：2026-27 只可作独立压测，不进入训练/选参")
    cutoff = utc_time(label_cutoff, "label_cutoff")
    eligible, masked, seen = [], [], set()
    for row in rows:
        if (isinstance(row.fixture_id, bool) or not isinstance(row.fixture_id, Integral)
                or not 0 < row.fixture_id < 2**63):
            raise ValueError("fixture_id 必须是正 Int64")
        match_id = np.int64(row.fixture_id)
        if (row.market not in MARKETS or (group.market is not None and group.market != row.market)
                or any(not isinstance(x, str) or not x or x != x.strip()
                       for x in (row.league, row.candidate_id))):
            raise ValueError("候选联赛/玩法/身份无效或越出组范围")
        identity = (match_id, row.candidate_id)
        if identity in seen:
            raise ValueError("重复候选，不允许悄悄重计分母")
        seen.add(identity)
        decision = utc_time(row.decision_at, "decision_at")
        kickoff = utc_time(row.kickoff_at, "kickoff_at")
        if decision >= kickoff:
            raise ValueError("决策时点不早于开球")
        quote = row.legal_quote
        if quote is None:
            masked.append((*identity, "MISSING_LEGAL_QUOTE"))
            continue
        available = utc_time(quote.available_at, "quote.available_at")
        if (not isinstance(quote.quote_id, str) or not quote.quote_id or quote.quote_id != quote.quote_id.strip()
                or isinstance(quote.fixture_id, bool) or not isinstance(quote.fixture_id, Integral)
                or (quote.fixture_id, quote.candidate_id, quote.league, quote.market) !=
                (match_id, row.candidate_id, row.league, row.market)
                or quote.route not in ("observed", "legal_real_t20")
                or (group.stage == "M3.06" and purpose != "train" and quote.route != "legal_real_t20")
                or available > decision):
            raise ValueError("报价跨候选/联赛/玩法、时点不合法或属于非真盘代理")
        if row.feature_available_at is None or row.label_ready_at is None:
            masked.append((*identity, "MISSING_FEATURE_OR_LABEL_EVIDENCE"))
            continue
        feature = utc_time(row.feature_available_at, "feature_available_at")
        label = utc_time(row.label_ready_at, "label_ready_at")
        if feature > decision or label < kickoff:
            raise ValueError("特征或标签时点非法")
        if label > cutoff or (purpose == "train" and label == cutoff):
            masked.append((*identity, "LABEL_NOT_READY_AT_CUTOFF"))
            continue
        eligible.append(AdmittedKey(match_id, row.candidate_id, row.league, row.market,
                                    row.season, quote.quote_id, decision, available, quote.route))
    return WaveAdmission(group.group_id, product, cutoff, purpose, tuple(eligible), tuple(masked))


def common_wave_keys(arms: Mapping[str, WaveAdmission]) -> tuple[AdmittedKey, ...]:
    """配对分母取全部臂共同真实机会，保持 B1 顺序，拒绝压测与筛选混用。"""
    validate_screen_arms(tuple(arms))
    if any(arm.purpose != "selection" for arm in arms.values()):
        raise ValueError("共同选参分母只接受 Dev selection 回执")
    if len({(arm.group_id, arm.product, arm.label_cutoff) for arm in arms.values()}) != 1:
        raise ValueError("共同分母不能混用组、产品或结算回执时点")
    key_sets = [set(arm.eligible) for arm in arms.values()]
    if any(len(keys) != len(arm.eligible) or any(key.season not in DEV_SEASONS for key in keys)
           for arm, keys in zip(arms.values(), key_sets, strict=True)):
        raise ValueError("共同选择分母含重复机会或非 Dev 输入")
    common = set.intersection(*key_sets)
    if not common:
        raise WaveHold("无共同真实配对机会")
    return tuple(key for key in arms["B1"].eligible if key in common)

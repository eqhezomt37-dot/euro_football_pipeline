"""传足 Champion 离线对账：P1 读冻结概率，P2 读独立 5F 与已冻结标尺。不读库、不训练、不出票。"""
from __future__ import annotations

from collections import defaultdict
from math import prod
from typing import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import re

import numpy as np

from dataprep.clock import fixture_int64, planned_cutoff, ticket_dates, utc_time
from infrastructure.contracts import Settlement, digest_json, ticket_integer, ticket_scope
from products.policy import ZCPolicy, run_zc_policy, settle_zc_issue, strict_policy_config

ZC = "zc_leadgen"
ZC_UNIT_CENTS = 200
ZC_GAMES, ZC_RESULTS = ("rj9", "sfc14"), ("3", "1", "0")
CLOCK = "sale_end_minus_180m"
# predict_addons.zc_features 的 X_z 按位置输出；这里命名，不另抄公式。
FIVE = ("total_265_minus_line", "base_home_minus_elo", "blended_home_open_minus_now",
        "draw_now_minus_open", "home_1x2_minus_ahgl")
BJT = timezone(timedelta(hours=8))


@dataclass(frozen=True)
class ZCSlip:
    slip_id: np.int64
    positions: tuple[int, ...]  # 官方 1–14 位，不按球队或排序重编号。
    selections: tuple[tuple[str, ...], ...]
    multiple: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "slip_id", fixture_int64(self.slip_id))
        positions = tuple(ticket_integer(p, "position", minimum=1) for p in self.positions)
        choices = tuple(tuple(s) for s in self.selections)
        if (len(positions) not in (9, 14) or len(positions) != len(choices)
                or max(positions) > 14 or len(set(positions)) != len(positions)):
            raise ValueError("ZC slip must bind 9 or 14 distinct official positions")
        if any(not s or len(s) != len(set(s)) or not set(s) <= set(ZC_RESULTS) for s in choices):
            raise ValueError("each position requires unique 3/1/0 selections")
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "selections", choices)
        object.__setattr__(self, "multiple", ticket_integer(self.multiple, "multiple", minimum=1))

    @property
    def paid_units(self) -> int:
        return prod(map(len, self.selections)) * self.multiple


@dataclass(frozen=True)
class ZCDraw:
    issue_id: np.int64
    receipt_id: str
    available_at: datetime
    results: tuple[str | None, ...]
    rj9_cents: int | None = None
    sfc_first_cents: int | None = None
    sfc_second_cents: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "issue_id", fixture_int64(self.issue_id))
        if not isinstance(self.receipt_id, str) or not self.receipt_id or self.receipt_id != self.receipt_id.strip():
            raise ValueError("receipt identity must be a canonical non-empty string")
        object.__setattr__(self, "available_at", utc_time(self.available_at, "draw available_at"))
        results = tuple(self.results)
        if len(results) != 14 or any(r not in (*ZC_RESULTS, "*", None) for r in results):
            raise ValueError("draw needs all 14 official slots; None is distinct from cancellation '*'")
        object.__setattr__(self, "results", results)
        for name in ("rj9_cents", "sfc_first_cents", "sfc_second_cents"):
            if (amount := getattr(self, name)) is not None:
                object.__setattr__(self, name, ticket_integer(amount, name))


def settle_zc(*, issue_id: int, season: str, game: str, golden_issue: bool,
              frozen_at: datetime, sale_end_at: datetime, as_of: datetime, budget_cents: int,
              slips: Iterable[ZCSlip], draw: ZCDraw | None) -> Settlement:
    """独立按期按玩法结算；复式和倍数按实际购买注计，预算必须在截止前冻结。"""
    if game not in ZC_GAMES or type(golden_issue) is not bool:
        raise ValueError("ZC requires registered game and explicit frozen golden-issue flag")
    issue = fixture_int64(issue_id)
    sale_end = utc_time(sale_end_at, "sale_end_at")
    cutoff = planned_cutoff("sale_end_minus_180m", sale_end_at=sale_end)
    frozen = utc_time(frozen_at, "frozen_at")
    if frozen > cutoff:
        raise ValueError("ticket and budget must be frozen by sale_end minus 180 minutes")
    decision, reading, day = ticket_dates(cutoff, as_of)
    slips = tuple(slips)
    if (len(slips) > (4 if game == "rj9" else 1)
            or len({s.slip_id for s in slips}) != len(slips)
            or any(len(s.positions) != (9 if game == "rj9" else 14) for s in slips)):
        raise ValueError("slip layout or identity does not match the registered track")
    cap = ticket_integer(budget_cents, "budget_cents", minimum=1)
    units = sum(s.paid_units for s in slips)
    stake = units * ZC_UNIT_CENTS
    if stake > cap:
        raise ValueError("actual stake exceeds the frozen issue budget")
    base = (ZC, issue, ticket_scope(season), day, decision)
    fields = dict(zc_game=game, golden_issue=golden_issue, budget_cents=cap, paid_units=units)
    if draw is not None and (draw.issue_id != issue or draw.available_at <= sale_end):
        raise ValueError("draw evidence must come from this issue after sale closes")
    if not slips:
        return Settlement(*base, "NO_ACTION", None, 0, 0, **fields)
    if draw is None or draw.available_at > reading or None in draw.results:
        return Settlement(*base, "PENDING_RESULT", None, stake, None, **fields)

    wins: dict[str, int] = defaultdict(int)
    amounts = {"rj9": draw.rj9_cents, "first": draw.sfc_first_cents, "second": draw.sfc_second_cents}
    for slip in slips:
        if game == "rj9":
            rj9 = {"selected_indices": [p - 1 for p in slip.positions],
                   "slips": [{"selections": slip.selections}]}
            hit = settle_zc_issue(draw.results, rj9, None)
            wins["rj9"] += hit["rj9_hits"] * slip.multiple
        else:
            # 原算子按官方位置结算，不能使用输入票面的排列顺序。
            by_position = dict(zip(slip.positions, slip.selections))
            sfc = {"selections": [by_position[p] for p in range(1, 15)]}
            hit = settle_zc_issue(draw.results, None, sfc)
            wins["first"] += hit["sfc_first_hits"] * slip.multiple
            wins["second"] += hit["sfc_second_hits"] * slip.multiple

    # 缺中奖奖级不能当 0；官方 0 也不证明反事实试验有可核对的单注奖。
    gross = None if any(n and not amounts[k] for k, n in wins.items()) else sum(
        n * amounts[k] for k, n in wins.items() if n
    )
    return Settlement(*base, "SETTLED" if gross is not None else "PENDING_CASH",
                      bool(sum(wins.values())), stake, gross, winning_units=tuple(wins.items()),
                      evidence_id=draw.receipt_id, **fields)


def _hash(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("missing frozen SHA-256")
    return value


def _prob(p):
    if p is None:
        return None  # 原始位置保留，缺赔率不得补等概率。
    x = np.asarray(p, dtype=np.float64)
    if (x.shape != (3,) or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1
            or abs(x.sum() - 1.) > 1e-8):
        raise ValueError("invalid frozen 1X2 probabilities")
    return tuple(map(float, x))


@dataclass(frozen=True)
class Slot:
    position: int
    fixture_id: np.int64
    available_at: datetime
    features: tuple[float, ...]
    base_1x2: tuple[float, ...] | None

    def __post_init__(self):
        if type(self.position) is not int or not 1 <= self.position <= 14:
            raise ValueError("expected official positions 1..14")
        object.__setattr__(self, "fixture_id", fixture_int64(self.fixture_id))
        object.__setattr__(self, "available_at", utc_time(self.available_at))
        x = np.asarray(self.features, dtype=np.float64)
        if x.shape != (5,) or not np.isfinite(x).all():
            raise ValueError("need exactly five finite source outputs from zc_features")
        object.__setattr__(self, "features", tuple(map(float, x)))
        object.__setattr__(self, "base_1x2", _prob(self.base_1x2))


@dataclass(frozen=True)
class FrozenIssue:
    issue_id: np.int64
    sale_end_at: datetime
    slots: tuple[Slot, ...]
    source_sha256: str
    prior_results: tuple[tuple[int, datetime], ...] = ()
    feature_cols: tuple[str, ...] = FIVE
    future_rollover_allowed: bool = False
    official_season: str | None = None  # 只认期档；不得根据赛程或期号猜期季。

    def __post_init__(self):
        if self.official_season is not None:
            ticket_scope(self.official_season)
        issue = fixture_int64(self.issue_id)
        object.__setattr__(self, "issue_id", issue)
        object.__setattr__(self, "sale_end_at", utc_time(self.sale_end_at))
        _hash(self.source_sha256)
        if self.future_rollover_allowed is not False or tuple(self.feature_cols) != FIVE:
            raise ValueError("requires independent ordered ZC 5F and future_rollover_allowed=False")
        object.__setattr__(self, "feature_cols", FIVE)
        slots = tuple(sorted(self.slots, key=lambda s: s.position))
        if (tuple(s.position for s in slots) != tuple(range(1, 15))
                or len({s.fixture_id for s in slots}) != 14):
            raise ValueError("official 14-slot fixture roster must be unique and complete")
        if any(s.available_at > self.cutoff for s in slots):
            raise ValueError("feature input after sale_end_minus_180m")
        object.__setattr__(self, "slots", slots)
        history = tuple(sorted((fixture_int64(i), utc_time(t)) for i, t in self.prior_results))
        if len({i for i, _ in history}) != len(history) or any(
                i >= issue or t > self.cutoff for i, t in history):
            raise ValueError("current/future/unavailable issue result cannot enter the decision")
        object.__setattr__(self, "prior_results", history)

    @property
    def cutoff(self):
        return planned_cutoff(CLOCK, sale_end_at=self.sale_end_at)

    def export(self):
        """返回可序列化的冻结底表和独立摘要；SHA 指纹不是原始来源已经验真的声明。"""
        header = dict(product="zc_leadgen", predictor="zc_linear_5f", target="1x2",
                      clock=CLOCK, feature_cols=FIVE, fixture_id_dtype="int64",
                      source_sha256=self.source_sha256, future_rollover_allowed=False,
                      sale_end_at=self.sale_end_at.isoformat(), decision_at=self.cutoff.isoformat(),
                      issue_id=int(self.issue_id), official_season=self.official_season,
                      scope=ticket_scope(self.official_season) if self.official_season else None,
                      prior_results=[(int(i), t.isoformat()) for i, t in self.prior_results])
        rows = [dict(position=s.position, fixture_id=int(s.fixture_id), features=s.features,
                     base_1x2=s.base_1x2, available_at=s.available_at.isoformat()) for s in self.slots]
        return {"manifest": header, "rows": rows, "sha256": digest_json([header, rows])}


def predict_frozen_5f(issue, *, bundle, expected_parameters_sha256):
    """P2：从导出的 5F 和基础概率调用现役冻结校准器，不拟合。指纹检验实际数值参数。"""
    from model.pipelines.predict_addons import zc_calibrate

    arr = {}
    for key, size in (("med", 5), ("mu", 5), ("sd", 5), ("theta", 19)):
        a = np.asarray(bundle[key], dtype=np.float64)
        if a.shape != (size,) or not np.isfinite(a).all() or (key == "sd" and a.min() <= 0):
            raise ValueError(f"invalid frozen 5F calibration parameter: {key}")
        arr[key] = a
    if digest_json({k: v.tolist() for k, v in arr.items()}) != _hash(expected_parameters_sha256):
        raise ValueError("5F calibration parameter SHA mismatch")
    base = np.asarray([s.base_1x2 or (np.nan,) * 3 for s in issue.slots], dtype=np.float64)
    valid = np.array([s.base_1x2 is not None for s in issue.slots])
    result = [None] * 14
    if valid.any():
        pred = zc_calibrate(base[valid], np.array([s.features for s in issue.slots])[valid], arr)
        for i, p in zip(np.flatnonzero(valid), pred, strict=True):
            result[i] = _prob(p)
    return tuple((s.fixture_id, result[i]) for i, s in enumerate(issue.slots))


@dataclass(frozen=True)
class Plan:
    issue: FrozenIssue
    policy: ZCPolicy
    rj9: tuple[ZCSlip, ...]
    sfc14: tuple[ZCSlip, ...]
    golden: bool
    prediction_sha256: str
    parameters_sha256: str
    frozen_at: datetime


def replay_p1(issue, *, predictions, policy: ZCPolicy, frozen_at, parameters_sha256):
    """P1：预测必须逐场绑定；遵循现役求解器、历史冻结预算和黄金季门槛。"""
    from model.pipelines.predict_addons import in_zc_golden_window

    frozen = utc_time(frozen_at, "probabilities and policy frozen_at")
    if frozen > issue.cutoff or any(s.available_at > frozen for s in issue.slots):
        raise ValueError("prediction/policy freeze must follow inputs and not exceed the decision cutoff")
    if any(t > frozen for _, t in issue.prior_results):
        raise ValueError("historical result became visible after prediction freeze")
    _hash(parameters_sha256)
    cfg = strict_policy_config("zc_leadgen", asdict(policy))
    if not 1 <= cfg.rj9_max_slips <= 4:
        raise ValueError("historical rj9 allows at most four slips")
    items = [(fixture_int64(fid), _prob(p)) for fid, p in predictions]
    keyed = dict(items)
    if len(items) != 14 or set(keyed) != {s.fixture_id for s in issue.slots}:
        raise ValueError("predictions must match the 14 frozen fixture keys exactly")
    probs = [keyed[s.fixture_id] for s in issue.slots]
    when = issue.cutoff.astimezone(BJT)
    result = run_zc_policy(probs, config=cfg, as_of_bjt=when)
    r, f = result["rj9"], result["sfc14"]
    r9 = tuple(ZCSlip(j, tuple(i + 1 for i in r["selected_indices"]), s["selections"])
               for j, s in enumerate(r["slips"], 1)) if r else ()
    f14 = (ZCSlip(1, tuple(range(1, 15)), f["selections"]),) if f else ()
    for src, slips, cap in ((r, r9, cfg.rj9_budget), (f, f14, cfg.sfc14_budget)):
        if src and not (2 * sum(s.paid_units for s in slips) == src["stake_yuan"] <= cap):
            raise ValueError("solver receipt disagrees with frozen issue budget")
    h = digest_json([(int(s.fixture_id), p) for s, p in zip(issue.slots, probs)])
    return Plan(issue, cfg, r9, f14, in_zc_golden_window(when), h, parameters_sha256, frozen)


def settle_plan(plan, *, season, as_of, draw: ZCDraw | None, official_roster=()):
    """开奖与票面分开输入；即使中奖也不代填官方奖金。先验期次和官方场序再算复式。"""
    issue = plan.issue
    if issue.official_season is None or season != issue.official_season:
        raise ValueError("settlement season must match the frozen official issue season")
    roster = tuple(fixture_int64(i) for i in official_roster)
    frozen_roster = tuple(s.fixture_id for s in issue.slots)
    if draw is not None and roster != frozen_roster:
        raise ValueError("official fixture order differs from frozen issue")
    rows = []
    common = dict(issue_id=issue.issue_id, official_season=season, roster=frozen_roster,
                  prediction_sha256=plan.prediction_sha256, table_sha256=issue.export()["sha256"],
                  policy_sha256=digest_json(asdict(plan.policy)), frozen_at=plan.frozen_at,
                  parameters_sha256=plan.parameters_sha256, future_rollover_allowed=False)
    for game, slips, cap in (("rj9", plan.rj9, plan.policy.rj9_budget),
                             ("sfc14", plan.sfc14, plan.policy.sfc14_budget)):
        ledger = settle_zc(issue_id=issue.issue_id, season=season, game=game,
                           golden_issue=plan.golden, frozen_at=plan.frozen_at,
                           sale_end_at=issue.sale_end_at, as_of=as_of, budget_cents=cap * 100,
                           slips=slips, draw=draw)
        rows.append(dict(common, scope=ledger.scope, game=game, status=ledger.status,
                         budget_cents=ledger.budget_cents, paid_units=ledger.paid_units,
                         slips=tuple((s.positions, s.selections, s.multiple) for s in slips),
                         winning_units=ledger.winning_units, stake_cents=ledger.stake_cents,
                         gross_cents=ledger.gross_cents, net_cents=ledger.net_cents,
                         receipt_id=ledger.evidence_id))
    return tuple(rows)


def reconcile(expected, actual):
    """逐期、逐玩法核对全部字段；现金未知时即使两边都是空也不是 PASS。"""
    def index(rows):
        result, seasons, scopes = {}, {}, set()
        for row in rows:
            key = (fixture_int64(row["issue_id"]), row["game"])
            if key in result or key[1] not in {"rj9", "sfc14"}:
                raise ValueError("invalid or duplicate issue/game")
            season, scope = row.get("official_season"), row.get("scope")
            if season is not None and scope is not None:
                if ticket_scope(season) != scope or seasons.setdefault(key[0], season) != season:
                    raise ValueError("inconsistent official issue season/scope")
                scopes.add(scope)
            result[key] = row
        if len(scopes) > 1:
            raise ValueError("Dev and stress require separate reconciliation")
        return result
    left, right = index(expected), index(actual)
    differences, pending = [], []
    # 对账全集由双方提交；两边都没传的历史期数仍需外部期次清单验收。
    required = {"status", "roster", "budget_cents", "paid_units", "slips", "winning_units",
                "stake_cents", "gross_cents", "net_cents", "receipt_id", "prediction_sha256",
                "parameters_sha256", "policy_sha256", "table_sha256", "frozen_at",
                "future_rollover_allowed"}
    keys = left.keys() | right.keys()
    for i in sorted({k[0] for k in keys}):
        for game in ("rj9", "sfc14"):
            if (i, game) not in left and (i, game) not in right:
                pending.append((i, game))
    for key in sorted(keys):
        a, b = left.get(key), right.get(key)
        if a is None or b is None:
            differences.append((key, "missing_actual" if b is None else "missing_expected"))
            continue
        for k in sorted(a.keys() | b.keys()):
            if k not in a or k not in b or a[k] != b[k]:
                differences.append((key, k))
        if any(not required.issubset(r) or r.get("status") not in {"SETTLED", "NO_ACTION"}
               or r.get("gross_cents") is None or not r.get("official_season") or not r.get("scope")
               for r in (a, b)):
            pending.append(key)
    return {"status": "DIFF" if differences else "BLOCKED" if pending or not left else "MATCH",
            "differences": differences, "pending": pending}

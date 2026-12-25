"""WW / JC 冻结副线的内存复刻。只接收调用方提供的档案，不读库、加载包或出票。"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import prod
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
import json
from numbers import Integral, Real
import re

import numpy as np

from model.heads.goal_margin import WW_55_COLS
from dataprep.expanded_domain_contract import BIG5_LEAGUES
from dataprep.clock import fixture_int64, planned_cutoff, ticket_dates, utc_time
from infrastructure.contracts import Settlement, ticket_integer, ticket_scope, validate_product_recipes
from infrastructure.eval_protocol import ww_day_stability
from products.policy import run_jc_policy, run_ww_policy, settle_jc_ticket, settle_ww_pick

WW, JC = "ww_win_dd", "jc_big5_2x1"
JC_STAKE_CENTS = 100_000
WW_OPTIONS = ("win_home", "win_away", "dd_home", "dd_away")
JC_OPTIONS = ("had_h", "had_a", "hhad_h", "hhad_a", "double_draw")
BJT = timezone(timedelta(hours=8))
PRICES = ("had_h", "had_d", "had_a", "hhad_h", "hhad_d", "hhad_a")
_MARKER = {JC: "jc", WW: "ww"}


def _time(v):
    return utc_time(datetime.fromisoformat(v.replace("Z", "+00:00")) if isinstance(v, str) else v)


def _mid(value):
    # 现役审计 JSON 使用十进制字符串；不经过 float，保留 Windows 大 ID。
    if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*", value):
        value = int(value)
    return fixture_int64(value)


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def _p7(values):
    a = np.asarray(values, dtype=np.float64)
    if (a.shape != (7,) or not np.isfinite(a).all() or (a < 0).any()
            or not np.isclose(a.sum(), 1., rtol=0, atol=1e-8)):
        raise ValueError("seven probabilities must sum to one")
    return a.tolist()


def export_55f(archive, recipes, product):
    """独立 early_ww / early_jc 审计档案 -> UTF-8 底表字节与绑定清单；不写盘。"""
    validate_product_recipes(recipes)
    if product not in _MARKER or _MARKER[product] not in archive:
        raise ValueError("missing independent lane archive")
    recipe = recipes[product]
    digest = archive["hash"]
    if recipes[WW if product == JC else JC].get("bundle_sha256") == digest:
        raise ValueError("WW and JC may not share frozen model bytes")
    if (not re.fullmatch(r"[0-9a-f]{64}", digest) or digest != recipe["bundle_sha256"]
            or list(archive["feature_cols"]) != list(WW_55_COLS)):
        raise ValueError("archive schema/bundle does not match frozen 55F recipe")
    as_of = _time(archive["as_of"])
    day = (as_of - timedelta(hours=4)).date()
    anchor = planned_cutoff("early_1900", sales_day=day)
    if not anchor - timedelta(minutes=5) <= as_of <= anchor:
        raise ValueError("outside frozen early decision window")
    rows, seen = [], set()
    pcol = "p7_" + _MARKER[product]
    for r in archive["rows"]:
        mid = _mid(r["match_id"])
        if mid in seen or r["league"] not in BIG5_LEAGUES:
            raise ValueError("duplicate fixture or non-Big5 row")
        seen.add(mid)
        ko = _time(r["kickoff_utc"])
        if ko <= as_of or (ko.astimezone(BJT).date().isoformat() != r["kickoff_bjt"][:10]):
            raise ValueError("kickoff is stale or local date disagrees")
        feat = r["features"]
        if (len(feat) != len(WW_55_COLS) or
                any(x is not None and (isinstance(x, bool) or not isinstance(x, Real)
                    or not np.isfinite(x)) for x in feat)):
            raise ValueError("expected 55 ordered numeric features (explicit null allowed)")
        p7 = _p7(r[pcol])
        if "p7" in r and _p7(r["p7"]) != p7:
            raise ValueError("generic p7 disagrees with lane head")
        rows.append(dict(match_id=int(mid), features=[None if x is None else float(x) for x in feat],
                         prior7=_p7(r["prior7"]), p7=p7))
    if not rows:
        raise ValueError("empty archive is not a parity receipt")
    meta = dict(schema_version=1, product=product, model_id=recipe["model_id"], bundle_sha256=digest,
                decision_at=as_of.isoformat(), match_id_dtype="int64", feature_cols=list(WW_55_COLS),
                predictor=recipe["predictor"], target="goal_margin", n_classes=7, row_count=len(rows))
    payload = _json({"schema": meta, "rows": rows})
    return payload, {**meta, "table_sha256": sha256(payload).hexdigest()}


def rescore_p1(archive, recipes, product, *, bundle, bundle_bytes_sha256, atol=1e-12):
    """调用原生七档头与档案逐行对账；对象须由调用方从已核哈希的可信冻结包解出。"""
    payload, manifest = export_55f(archive, recipes, product)
    if (bundle_bytes_sha256 != manifest["bundle_sha256"] or
            list(bundle["feature_cols"]) != manifest["feature_cols"] or not 0 <= atol <= 1e-8):
        raise ValueError("unexpected bundle or tolerance")
    from model.heads.jc import score_jc_probs
    from model.heads.ww import score_ww_probs
    rows = json.loads(payload)["rows"]
    x = np.asarray([r["features"] for r in rows], dtype=np.float32)
    prior = np.asarray([r["prior7"] for r in rows], dtype=np.float64)
    scored = (score_jc_probs if product == JC else score_ww_probs)(prior, x, bundle)
    if np.shape(scored) != prior.shape:
        raise ValueError("rescored rows/classes mismatch")
    delta = np.abs(np.array([_p7(p) for p in scored]) - np.array([r["p7"] for r in rows]))
    return dict(manifest=manifest, max_abs_error=float(delta.max()),
                differing_ids=[_mid(r["match_id"]) for r, d in zip(rows, delta) if d.max() > atol])


def replay_p2(archive, recipes, product, *, sporttery_batch=None):
    """复用现役选择器；JC 只接受可与当天原始在售批次逐腿核对的 jc_inputs。"""
    _, manifest = export_55f(archive, recipes, product)
    decision = _time(manifest["decision_at"])
    rows = [dict(r, match_id=_mid(r["match_id"]), p7=r["p7_" + _MARKER[product]])
            for r in archive["rows"]]
    if product == WW:
        for r in rows:
            if any(r.get(k) is not None and (not np.isfinite(float(r[k])) or float(r[k]) <= 1.)
                   for k in ("b365_h","b365_d","b365_a","b365_eh_h1_draw","b365_eh_a1_draw")):
                raise ValueError("invalid WW decimal odds")
            if _time(r["odds_collected_at"]) > decision:
                raise ValueError("late WW price")
        tickets = run_ww_policy(rows)
        for t in tickets:
            t["match_id"] = _mid(t["match_id"])
    else:
        if not sporttery_batch:
            raise ValueError("missing original sporttery on-sale batch")
        # 原生选择器按北京时间字符串读取时间；先验证原始时区并统一规范化，不能截掉时差。
        day = decision.astimezone(BJT).date()
        anchor = planned_cutoff("early_1900", sales_day=day)
        batch = []
        for q in sporttery_batch:
            stamp = datetime.fromisoformat(q["snapshot_time_bjt"])
            stamp = _time(stamp if stamp.tzinfo else stamp.replace(tzinfo=BJT))
            if not anchor-timedelta(minutes=5) <= stamp < anchor or stamp > decision:
                raise ValueError("quote outside early on-sale batch")
            batch.append(dict(q, snapshot_time_bjt=stamp.astimezone(BJT).isoformat()))
        if len({q["snapshot_time_bjt"] for q in batch}) != 1:
            raise ValueError("mixed on-sale batch")
        # 身份桥来自冻结 jc_inputs；不运行未来版队名别名表，不以模糊队名重绑。
        by_num = {str(q["match_num_str"]): q for q in batch}
        archived = {_mid(r["match_id"]): r for r in archive["jc_inputs"]}
        numbers = [str(r["match_num_str"]) for r in archived.values()]
        if (not archived or len(archived) != len(archive["jc_inputs"]) or len(by_num) != len(batch)
                or len(set(numbers)) != len(numbers) or not set(archived) <= {r["match_id"] for r in rows}):
            raise ValueError("ambiguous or missing frozen fixture bridge")
        prepared, q_by_mid = [], {}
        for r in rows:
            if r["match_id"] not in archived:
                continue
            saved = archived[r["match_id"]]
            if _p7(saved["p7_jc"]) != r["p7"] or _p7(saved["p7"]) != r["p7"]:
                raise ValueError("JC ticket input probabilities differ from its own archived head")
            q = by_num.get(str(saved["match_num_str"]))
            if (q is None or not q.get("match_num_str") or str(q.get("sell_status")) != "1"
                    or q.get("league_abbr") != r["league"] or q.get("match_date") != r["kickoff_bjt"][:10]
                    or any(saved.get(k) != q.get(k) for k in (*PRICES, "hhad_goal_line"))):
                raise ValueError("archived price/line/official fixture mismatch")
            for k in PRICES:
                if q.get(k) not in ("", None) and not (1 < float(q[k]) < np.inf):
                    raise ValueError("invalid decimal quote")
            if q.get("hhad_goal_line") not in ("", None) and not float(q["hhad_goal_line"]).is_integer():
                raise ValueError("non-integral HHAD line")
            prepared.append({**r, **{k:q.get(k) for k in (*PRICES, "hhad_goal_line", "match_num_str")}})
            q_by_mid[r["match_id"]] = q
        tickets = run_jc_policy(prepared)
        for t in tickets:
            for leg in t["legs"]:
                mid = leg["match_id"] = _mid(leg["match_id"])
                q = q_by_mid[mid]
                fields = ("had_d", "hhad_d") if leg["option"] == "double_draw" else (leg["option"],)
                leg["frozen_quotes"] = tuple(Quote(f"{q['match_num_str']}:{k}:{q['snapshot_time_bjt']}", mid,
                    k, Decimal(str(q[k])), _time(q["snapshot_time_bjt"]), "observed") for k in fields)
    return manifest, tickets


def _identity(value: str) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError("receipt identity must be a canonical non-empty string")


@dataclass(frozen=True)
class Quote:
    receipt_id: str
    fixture_id: np.int64
    option: str
    decimal_odds: Decimal
    available_at: datetime
    basis: str = "observed"

    def __post_init__(self) -> None:
        _identity(self.receipt_id)
        object.__setattr__(self, "fixture_id", fixture_int64(self.fixture_id))
        object.__setattr__(self, "available_at", utc_time(self.available_at, "quote available_at"))
        if self.basis not in {"observed", "estimated"}:
            raise ValueError("unknown price basis")
        if not isinstance(self.decimal_odds, Decimal) or not self.decimal_odds.is_finite() or self.decimal_odds <= 1:
            raise ValueError("decimal_odds must be a finite Decimal > 1")


@dataclass(frozen=True)
class Leg:
    fixture_id: np.int64
    option: str
    goal_line: int = 0
    quotes: tuple[Quote, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "fixture_id", fixture_int64(self.fixture_id))
        object.__setattr__(self, "quotes", tuple(self.quotes))

    def true_prices(self, decision: datetime) -> tuple[Decimal, ...]:
        expected = {"had_d", "hhad_d"} if self.option == "double_draw" else {self.option}
        if (any(q.fixture_id != self.fixture_id or q.option not in expected for q in self.quotes)
                or len({q.option for q in self.quotes}) != len(self.quotes)
                or len({q.receipt_id for q in self.quotes}) != len(self.quotes)):
            raise ValueError("quotes must bind the frozen leg and its underlying selections")
        if any(q.available_at > decision for q in self.quotes):
            raise ValueError("future quote cannot enter a frozen ticket")
        if {q.option for q in self.quotes if q.basis == "observed"} != expected:
            return ()
        return tuple(q.decimal_odds for q in self.quotes)


@dataclass(frozen=True)
class MatchResult:
    fixture_id: np.int64
    available_at: datetime
    score_90: tuple[int, int] | None = None
    cancelled: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "fixture_id", fixture_int64(self.fixture_id))
        object.__setattr__(self, "available_at", utc_time(self.available_at, "result available_at"))
        if type(self.cancelled) is not bool or self.cancelled == (self.score_90 is not None):
            raise ValueError("match record must be an approved cancellation or a 90-minute score")
        if self.score_90 is not None:
            if len(self.score_90) != 2:
                raise ValueError("score_90 must have two components")
            object.__setattr__(self, "score_90", tuple(ticket_integer(x, "score") for x in self.score_90))


@dataclass(frozen=True)
class OfficialTicketCash:
    ticket_id: np.int64
    receipt_id: str
    available_at: datetime
    outcome: str
    gross_cents: int

    def __post_init__(self) -> None:
        _identity(self.receipt_id)
        object.__setattr__(self, "ticket_id", fixture_int64(self.ticket_id))
        object.__setattr__(self, "available_at", utc_time(self.available_at, "cash available_at"))
        object.__setattr__(self, "gross_cents", ticket_integer(self.gross_cents, "gross_cents"))
        if self.outcome not in {"won", "lost", "void"}:
            raise ValueError("invalid official ticket outcome")


def _match(leg: Leg, result: MatchResult | None, decision: datetime, as_of: datetime) -> MatchResult | None:
    if result is not None:
        if result.fixture_id != leg.fixture_id:
            raise ValueError("result belongs to a different fixture")
        if result.available_at <= decision:
            raise ValueError("ticket result was already known before decision")
        if result.available_at <= as_of:
            return result
    return None


def _quoted_gross(stake: int, prices: tuple[Decimal, ...]) -> int | None:
    # 未提供庄家取整证据时只接受整分值，不能静默按自己的规则四舍五入。
    amount = stake * prod(map(Fraction, prices))
    return amount.numerator if amount.denominator == 1 else None


def _visible_cash(cash: OfficialTicketCash | None, ticket_id: np.int64, decision: datetime,
                  as_of: datetime) -> OfficialTicketCash | None:
    if cash is None:
        return None
    if cash.ticket_id != ticket_id or cash.available_at <= decision:
        raise ValueError("official gross must bind this ticket and postdate freeze")
    return cash if cash.available_at <= as_of else None


def _official_amount(cash: OfficialTicketCash, state: str, stake: int) -> int:
    if cash.outcome != state:
        raise ValueError("official outcome conflicts with the completed ticket")
    expected = {"lost": 0, "void": stake}.get(state)
    if ((expected is not None and cash.gross_cents != expected)
            or (state == "won" and cash.gross_cents <= 0)):
        raise ValueError("official gross conflicts with the ticket outcome")
    return cash.gross_cents


def settle_ww(*, ticket_id: int, season: str, leg: Leg, result: MatchResult | None,
              stake_cents: int, decision_at: datetime, as_of: datetime,
              cash: OfficialTicketCash | None = None) -> Settlement:
    """胜/双平独立判断；估价不用于实付，取消不默认退款。"""
    if leg.option not in WW_OPTIONS or leg.goal_line != 0:
        raise ValueError("unsupported WW option")
    decision, reading, day = ticket_dates(decision_at, as_of)
    stake = ticket_integer(stake_cents, "stake_cents", minimum=1)
    prices = leg.true_prices(decision)
    current = _match(leg, result, decision, reading)
    event = "win" if leg.option.startswith("win") else "double_draw"
    ticket_id = fixture_int64(ticket_id)
    base = (WW, ticket_id, ticket_scope(season), day, decision)
    cash = _visible_cash(cash, ticket_id, decision, reading)
    evidence = dict(event=event, true_quote=bool(prices))
    if current is None:
        return Settlement(*base, "PENDING_RESULT", None, stake, None, **evidence)
    if cash is not None:
        if cash.available_at < current.available_at:
            raise ValueError("official cash precedes the known match result")
        evidence["evidence_id"] = cash.receipt_id
    if current.cancelled:
        gross = _official_amount(cash, "void", stake) if cash is not None else None
        return Settlement(*base, "VOID", None, stake, gross, **evidence)
    # 仅复用现役分类，忽略它的浮点 pnl_u；没有真价也可核实胜/双平命中。
    hit = settle_ww_pick({"option": leg.option, "display_odds": float("nan")},
                         current.score_90)["result"] == "won"
    if cash is not None:
        gross = _official_amount(cash, "won" if hit else "lost", stake)
    else:
        gross = (_quoted_gross(stake, prices) if prices else None) if hit else 0
    return Settlement(*base, "SETTLED" if gross is not None else "PENDING_CASH", hit,
                      stake, gross, **evidence)


def settle_jc(*, ticket_id: int, season: str, legs: tuple[Leg, Leg],
              results: tuple[MatchResult | None, MatchResult | None],
              decision_at: datetime, as_of: datetime, cash: OfficialTicketCash | None = None) -> Settlement:
    """固定 ¥1000 整票；开奖回执的实付优先，真实报价乘积只是诊断。"""
    ticket_id = fixture_int64(ticket_id)
    decision, reading, day = ticket_dates(decision_at, as_of)
    if len(legs) != 2 or len(results) != 2 or legs[0].fixture_id == legs[1].fixture_id:
        raise ValueError("JC requires exactly two distinct fixture legs and corresponding results")
    for leg in legs:
        if (leg.option not in JC_OPTIONS or type(leg.goal_line) is bool
                or not isinstance(leg.goal_line, Integral)
                or leg.goal_line not in ((0,) if leg.option.startswith("had_") else (-1, 1))):
            raise ValueError("unsupported JC leg option or line")
    prices = tuple(leg.true_prices(decision) for leg in legs)
    current = [_match(leg, result, decision, reading) for leg, result in zip(legs, results)]
    cash = _visible_cash(cash, ticket_id, decision, reading)
    base = (JC, ticket_id, ticket_scope(season), day, decision)
    fields = {"true_quote": all(prices)}
    if any(r is None for r in current):
        return Settlement(*base, "PENDING_RESULT", None, JC_STAKE_CENTS, None, **fields)
    if cash is not None and cash.available_at < max(r.available_at for r in current):
        raise ValueError("official cash precedes the known match results")
    if any(r.cancelled for r in current):
        if cash is None:
            return Settlement(*base, "PENDING_CASH", None, JC_STAKE_CENTS, None, **fields)
        # 取消后降串、退款等规则只接受官方整票结算，不自定腿倍率。
        state = cash.outcome
    else:
        state = settle_jc_ticket(
            {"combined_odds": float("nan"), "legs": [
                {"match_id": str(leg.fixture_id), "option": leg.option, "goal_line": leg.goal_line}
                for leg in legs
            ]},
            {str(r.fixture_id): r.score_90 for r in current},
        )["result"]
        if state == "won" and all(len(p) == 1 for p in prices):
            fields["quoted_gross_cents"] = _quoted_gross(JC_STAKE_CENTS, (prices[0][0], prices[1][0]))
    if cash is not None:
        gross = _official_amount(cash, state, JC_STAKE_CENTS)
        fields["evidence_id"] = cash.receipt_id
    else:
        gross = 0 if state == "lost" else None
    if state == "void":
        return Settlement(*base, "VOID", None, JC_STAKE_CENTS, gross, **fields)
    return Settlement(*base, "SETTLED" if gross is not None else "PENDING_CASH",
                      state == "won", JC_STAKE_CENTS, gross, **fields)


def settle_selected(product, ticket, *, ticket_id, season, results, decision_at, as_of,
                    cash=None, ww_stake_cents=None):
    """90分钟赛果、票款仅在结算层进入；金额单位分。真实收益不使用展示/假想赔率。"""
    common = dict(ticket_id=ticket_id, season=season, decision_at=decision_at, as_of=as_of, cash=cash)
    if product == WW:
        mid = _mid(ticket["match_id"])
        if ww_stake_cents is None:
            # 无注额不能伪造一个单位给实收账；90 分钟命中仍可独立核实。
            cutoff, reading, day = ticket_dates(_time(decision_at), _time(as_of))
            if ticket["option"] not in WW_OPTIONS:
                raise ValueError("unsupported WW option")
            result = _match(Leg(mid, ticket["option"]), results.get(mid), cutoff, reading)
            _visible_cash(cash, _mid(ticket_id), cutoff, reading)
            hit = None if result is None or result.cancelled else settle_ww_pick(
                {"option":ticket["option"], "display_odds":float("nan")}, result.score_90)["result"] == "won"
            return dict(product=WW, scope=ticket_scope(season), ticket_id=_mid(ticket_id), sales_day=day.isoformat(),
                        hit=hit, void=bool(result and result.cancelled), net_cents=None,
                        stake_cents=None, cash_status="UNKNOWN", quoted_gross_cents=None)
        out = settle_ww(**common, leg=Leg(mid, ticket["option"]), result=results.get(mid),
                        stake_cents=ww_stake_cents)
    elif product == JC:
        legs = tuple(Leg(_mid(l["match_id"]), l["option"], l.get("goal_line", 0),
                         l["frozen_quotes"]) for l in ticket["legs"])
        if any(not l.true_prices(_time(decision_at)) for l in legs):
            raise ValueError("JC requires true pre-sale leg quotes")
        out = settle_jc(**common, legs=legs, results=tuple(results.get(l.fixture_id) for l in legs))
    else:
        raise ValueError("unsupported product")
    # 无实付回执不能在现金账标零，包括推定未中奖；报价整票回报另列。
    net = out.net_cents if out.evidence_id is not None else None
    return dict(product=product, scope=out.scope, ticket_id=out.unit_id, sales_day=out.sales_day.isoformat(),
                hit=out.outcome, void=out.status=="VOID", net_cents=net, stake_cents=out.stake_cents,
                cash_status="KNOWN" if net is not None else "UNKNOWN", quoted_gross_cents=out.quoted_gross_cents)


def summarize(product, settled):
    """单线单切面的共同分母；缺一张票款，整段净收益/回撤保持未知。"""
    rows = list(settled)
    if (product not in _MARKER or any(r["product"] != product for r in rows)
            or len({r["scope"] for r in rows}) > 1 or len({r["ticket_id"] for r in rows}) != len(rows)):
        raise ValueError("mixed or duplicate tickets")
    by_day = defaultdict(list)
    for r in rows:
        by_day[r["sales_day"]].append(r)
    daily = {d: (sum(r["net_cents"] for r in group) if all(r["net_cents"] is not None for r in group)
                 else None) for d, group in sorted(by_day.items())}
    complete = bool(rows) and None not in daily.values()
    peak = equity = dd = 0
    if complete:
        for net in daily.values():
            equity += net
            peak = max(peak, equity)
            dd = max(dd, peak-equity)
    out = dict(tickets=len(rows), daily_net_cents=daily, net_cents=equity if complete else None,
               max_day_drawdown_cents=dd if complete else None, missing_cash=sum(r["net_cents"] is None for r in rows))
    if product == WW:
        active = [r for r in rows if not r["void"]]
        days = {r["sales_day"] for r in active}
        known_hit = bool(days) and all(r["hit"] is not None for r in active)
        hit_day = len({r["sales_day"] for r in active if r["hit"]}) / len(days) if known_hit else None
        out.update(primary_metric="net_profitable_day_rate", active_days=len(days),
                   hit_day_rate=hit_day, net_profitable_day_rate=None)
        if active and known_hit and complete:
            out.update(ww_day_stability([dict(sales_day=r["sales_day"], hit=r["hit"],
                       net_pnl=r["net_cents"]) for r in active]))
    return out


def _quote_identity(leg):
    """票款不参与 P2；快照匹配号已在原始 receipt_id 中，不从赔率反推身份。"""
    identity = []
    for q in leg.get("frozen_quotes") or ():
        if isinstance(q, Mapping):
            fields = ("receipt_id", "fixture_id", "option", "decimal_odds", "available_at", "basis")
            if any(q.get(k) is None for k in fields):
                return None
            q = Quote(q["receipt_id"], _mid(q["fixture_id"]), q["option"], Decimal(str(q["decimal_odds"])),
                      _time(q["available_at"]), q["basis"])
        if not isinstance(q, Quote) or q.fixture_id != _mid(leg["match_id"]) or q.basis != "observed":
            return None
        identity.append(q)
    options = ["had_d", "hhad_d"] if leg["option"] == "double_draw" else [leg["option"]]
    if sorted(q.option for q in identity) != sorted(options):
        return None
    return tuple(sorted(identity, key=lambda q: q.option))


def compare_p2(product, expected, replayed):
    """票键守恒，同时比对名次、票面与关键数值；不把赛后可变字段带回 P2。"""
    unverified = set()
    def collect(tickets):
        keys = {}
        for rank, t in enumerate(tickets, 1):
            quotes = ()
            if product == WW:
                key = ((_mid(t["match_id"]), t["option"]),)
                detail = (t["prob"], t["display_odds"], t["odds_source"])
            elif product == JC:
                legs = t["legs"]
                if len(legs) != 2 or _mid(legs[0]["match_id"]) == _mid(legs[1]["match_id"]):
                    raise ValueError("JC requires two distinct fixtures")
                legs = sorted(legs, key=lambda l: _mid(l["match_id"]))
                key = tuple((_mid(l["match_id"]), l["option"], l.get("goal_line", 0)) for l in legs)
                quotes = tuple(_quote_identity(l) for l in legs)
                if None in quotes:
                    unverified.add(key)
                detail = (t["p_hit"], t["ev"], t["combined_odds"],
                          tuple((l["prob"], l["odds"]) for l in legs))
            else:
                raise ValueError("unsupported product")
            if key in keys:
                raise ValueError("duplicate ticket key")
            keys[key] = ((rank, detail), quotes)
        return keys
    a, b = collect(expected), collect(replayed)
    changed = []
    for k in sorted(a.keys() & b.keys()):
        (selection_a, qa), (selection_b, qb) = a[k], b[k]
        if selection_a != selection_b or any(x != y for x, y in zip(qa, qb) if x is not None and y is not None):
            changed.append(k)
    return {"missing": sorted(a.keys()-b.keys()), "extra": sorted(b.keys()-a.keys()), "changed": changed,
            **({"identity_unverified": sorted(unverified)} if product == JC else {})}

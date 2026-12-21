"""WW / JC 冻结副线的内存复刻。只接收调用方提供的档案，不读库、加载包或出票。"""
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
import json
from numbers import Real
import re

import numpy as np

from model.heads.goal_margin import WW_55_COLS
from model.pipelines.predict_addons import BIG5_LEAGUES
from .clock import fixture_int64, planned_cutoff, utc_time
from .contracts import validate_product_recipes
from .eval_protocol import ww_day_stability
from .m3_10_real_ticket_contract import (JC, WW, Leg, Quote, settle_jc, settle_ww)
from .policy import run_jc_policy, run_ww_policy, settle_ww_pick
from .m3_protocol import DEV_SEASONS, STRESS_SEASON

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


def settle_selected(product, ticket, *, ticket_id, season, results, decision_at, as_of,
                    cash=None, ww_stake_cents=None):
    """90分钟赛果、票款仅在结算层进入；金额单位分。真实收益不使用展示/假想赔率。"""
    common = dict(ticket_id=ticket_id, season=season, decision_at=decision_at, as_of=as_of, cash=cash)
    if product == WW:
        mid = _mid(ticket["match_id"])
        if ww_stake_cents is None:
            # 无注额不能伪造一个单位给实收账；90 分钟命中仍可独立核实。
            cutoff, reading = _time(decision_at), _time(as_of)
            result = results.get(mid)
            if (reading < cutoff or ticket["option"] not in {"win_home", "win_away", "dd_home", "dd_away"}
                    or season not in (*DEV_SEASONS, STRESS_SEASON)
                    or result is not None and (result.fixture_id != mid or result.available_at <= cutoff)
                    or cash is not None and (cash.ticket_id != _mid(ticket_id) or cash.available_at <= cutoff)):
                raise ValueError("invalid WW settlement identity, scope or time")
            visible = result is not None and result.available_at <= reading
            hit = None if not visible or result.cancelled else settle_ww_pick(
                {"option":ticket["option"], "display_odds":float("nan")}, result.score_90)["result"] == "won"
            return dict(product=WW, scope="STRESS_ONLY" if season == STRESS_SEASON else "DEV",
                        ticket_id=_mid(ticket_id), sales_day=(cutoff-timedelta(hours=4)).date().isoformat(),
                        hit=hit, void=bool(visible and result.cancelled), net_cents=None,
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


def compare_p2(product, expected, replayed):
    """票键守恒，同时比对名次、票面与关键数值；不把赛后可变字段带回 P2。"""
    def collect(tickets):
        keys = {}
        for rank, t in enumerate(tickets, 1):
            if product == WW:
                key = ((_mid(t["match_id"]), t["option"]),)
                detail = (t["prob"], t["display_odds"], t["odds_source"])
            elif product == JC:
                legs = t["legs"]
                if len(legs) != 2 or _mid(legs[0]["match_id"]) == _mid(legs[1]["match_id"]):
                    raise ValueError("JC requires two distinct fixtures")
                key = tuple(sorted((_mid(l["match_id"]), l["option"], l.get("goal_line", 0)) for l in legs))
                detail = (t["p_hit"], t["ev"], t["combined_odds"],
                          tuple(sorted((_mid(l["match_id"]), l["prob"], l["odds"]) for l in legs)))
            else:
                raise ValueError("unsupported product")
            if key in keys:
                raise ValueError("duplicate ticket key")
            keys[key] = (rank, detail)
        return keys
    a, b = collect(expected), collect(replayed)
    return {"missing": sorted(a.keys()-b.keys()), "extra": sorted(b.keys()-a.keys()),
            "changed": sorted(k for k in a.keys() & b.keys() if a[k] != b[k])}

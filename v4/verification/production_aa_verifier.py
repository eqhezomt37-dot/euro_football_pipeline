"""五级生产 A/A：只比较显式归档，不从已选单倒推全候选；不连接数据库。

一次比较独立产品的一个时钟批次。每侧提供 source_ref、相同 input_snapshot、
scope 及 stages。每个 stage 必须是 {complete: True, rows: [...]}；缺档与
已归档但合法为空不同。前三层的 key 是来源系统冻结的完整机会主键
（含盘口、方向、报价来源），fixture_id 是独立的 Int64 分量。后两层
以选单/票/期的 key 为主键，members 列出具体机会。业务字段逐项精确核对。
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, timedelta, timezone
import math
from numbers import Integral, Real

import numpy as np

from v4.data.clock import fixture_int64, history_ready_at, planned_cutoff, utc_time
from v4.infrastructure.contracts import digest_json
from v4.infrastructure.eval_protocol import coverage_funnel

STAGES = ("candidates", "eligible", "ranking", "selected", "settlement")
_CLOCKS = {"big5_early": "early_1900", "big5_live": "live_t20", "ww_win_dd": "early_1900",
           "jc_big5_2x1": "early_1900", "zc_leadgen": "sale_end_minus_180m"}


def sales_day_for(at: datetime) -> date:
    """北京时间正午（含）换销售日，不按 UTC 自然日。"""
    return (utc_time(at).astimezone(timezone(timedelta(hours=8))) - timedelta(hours=12)).date()


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ValueError(f"{name}: missing or noncanonical")
    return value


def _timestamp(value):
    return utc_time(datetime.fromisoformat(value) if isinstance(value, str) else value)


def _scope(source):
    s = source["scope"]
    product, clock = _text(s["product"], "product"), s["clock"]
    if product not in _CLOCKS or _CLOCKS[product] != clock:
        raise ValueError("product/clock mismatch")
    decision = _timestamp(s["decision_at"])
    day = sales_day_for(decision)
    if s["sales_day"] != day.isoformat():
        raise ValueError("sales_day: Beijing noon boundary")
    kwargs, anchor = {"sales_day": day}, {}
    if clock == "live_t20":
        kwargs["kickoff_at"] = _timestamp(s["kickoff_at"])
        anchor["fixture_id"] = int(fixture_int64(s["fixture_id"]))
    if clock == "sale_end_minus_180m":
        kwargs["sale_end_at"] = _timestamp(s["sale_end_at"])
        anchor["issue_id"] = _text(s["issue_id"], "issue_id")
    if decision != planned_cutoff(clock, **kwargs):
        raise ValueError("decision_at: incorrect wave anchor")
    return {"product": product, "clock": clock, "sales_day": day.isoformat(),
            "decision_at": decision.isoformat(), **anchor}


def _value(obj):
    if isinstance(obj, Mapping):
        if not all(isinstance(k, str) for k in obj):
            raise ValueError("non-string payload field")
        return {k: _value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_value(x) for x in obj]
    if isinstance(obj, datetime):
        return _timestamp(obj).isoformat()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        obj = float(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError("nonfinite evidence")
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    raise ValueError("non-JSON evidence")


def _candidate_id(row):
    return (int(fixture_int64(row["fixture_id"])), _text(row["key"], "key"))


def _row(stage, raw, scope, checked_at):
    row = dict(raw)
    if stage in STAGES[:3]:
        key = _candidate_id(row)
        if scope.get("fixture_id", key[0]) != key[0]:
            raise ValueError("fixture_id outside live wave")
    else:
        key = (_text(row["key"], "pick/ticket/issue key"),)
    if stage == "candidates" and (not isinstance(row.get("payload"), Mapping) or not row["payload"]):
        raise ValueError("missing candidate payload")
    if stage == "ranking":
        rank, score = row["rank"], row["score"]
        if isinstance(rank, bool) or not isinstance(rank, Integral) or rank < 1:
            raise ValueError("rank must be positive")
        if isinstance(score, bool) or not isinstance(score, Real) or not math.isfinite(score):
            raise ValueError("score missing or not finite")
    if stage == "selected":
        if not isinstance(row["members"], (list, tuple)):
            raise ValueError("members must be an ordered list")
        members = [_candidate_id(leg) for leg in row["members"]]
        if not members or len(set(members)) != len(members):
            raise ValueError("members missing or duplicated")
        if not isinstance(row.get("payload"), Mapping) or not row["payload"]:
            raise ValueError("missing selected payload")
    if stage == "settlement":
        if row["period"] != "regulation_90" or row["mature"] is not True:
            raise ValueError("not a mature 90-minute settlement")
        # 多腿票以最后一场开球为锚；真实首次可用时间不可只靠 150 分钟常数推算。
        last_kickoff, ready = _timestamp(row["last_kickoff_at"]), _timestamp(row["ready_at"])
        if last_kickoff <= _timestamp(scope["decision_at"]) or not history_ready_at(last_kickoff) <= ready <= checked_at:
            raise ValueError("maturity falls outside archived observation")
        if scope["clock"] == "live_t20" and last_kickoff != _timestamp(scope["decision_at"]) + timedelta(minutes=20):
            raise ValueError("settlement kickoff outside live wave")
        if not isinstance(row.get("result"), Mapping) or not row["result"] or any(
                value is None for value in row["result"].values()):
            raise ValueError("settlement result missing")
        row.update(last_kickoff_at=last_kickoff, ready_at=ready)
    return key, _value(row)


def _index(source, side, missing):
    """无论一侧缺几层都列全；缺失、重复主键和不完整母集都不允许给 PASS。"""
    tables, scope, snap, ref = {}, None, None, None
    try:
        ref = _text(source["source_ref"], "source_ref")
        snap = _text(source["input_snapshot"], "input_snapshot")
        scope = _scope(source)
        archive_at = _timestamp(source["checked_at"])
        if archive_at < _timestamp(scope["decision_at"]):
            raise ValueError("checked_at before decision")
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        missing.append(f"{side}.header: {exc}")
        return tables, scope, snap, ref
    stages = source.get("stages")
    for stage in STAGES:
        captured = stages.get(stage) if isinstance(stages, Mapping) else None
        label = f"{side}.{stage}"
        if not isinstance(captured, Mapping) or captured.get("complete") is not True or not isinstance(
                captured.get("rows"), (tuple, list)):
            missing.append(f"{label}: missing complete stage archive")
            continue
        table = {}
        for ix, raw in enumerate(captured["rows"]):
            try:
                key, row = _row(stage, raw, scope, archive_at)
                if key in table:
                    raise ValueError(f"duplicate primary key {key}")
                table[key] = row
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                missing.append(f"{label}[{ix}]: {exc}")
        tables[stage] = table
    if all(s in tables for s in STAGES[:3]):
        try:
            funnel = coverage_funnel(set(tables["candidates"]),
                                    {s: set(tables[s]) for s in ("eligible", "ranking")})
            if funnel["status"] != "OK":
                missing.append(f"{side}.candidates: no observed opportunities")
        except ValueError as exc:
            missing.append(f"{side}.funnel: {exc}")
        if tables["eligible"].keys() != tables["ranking"].keys():
            missing.append(f"{side}.ranking: eligible roster not fully ranked")
    if "selected" in tables and "ranking" in tables:
        for k, row in tables["selected"].items():
            if any(_candidate_id(m) not in tables["ranking"] for m in row["members"]):
                missing.append(f"{side}.selected{k}: member not ranked")
    if "selected" in tables and "settlement" in tables:
        for k in sorted(tables["selected"].keys() ^ tables["settlement"].keys()):
            missing.append(f"{side}.settlement{k}: selected/settled roster incomplete")
    return tables, scope, snap, ref


def verify_production_aa(production, replay):
    """精确逐键比对，BLOCKED 优先于 DIFF；PASS 仅表明该批归档内容五级对齐。"""
    missing, differences = [], []
    left, a, inp, prod_ref = _index(production, "production", missing)
    right, b, rep_inp, rep_ref = _index(replay, "replay", missing)
    if prod_ref is not None and prod_ref == rep_ref:
        missing.append("source_ref: production/replay need distinct provenance")
    if a != b or inp != rep_inp:
        missing.append("scope/input_snapshot: cannot compare across batches")
    if a == b and a is not None and inp == rep_inp and inp is not None:
        for stage in STAGES:
            if stage not in left or stage not in right:
                continue
            p, r = left[stage], right[stage]
            for k in sorted(p.keys() | r.keys()):
                if k not in p or k not in r:
                    differences.append({"stage": stage, "key": list(k), "field": "__row__",
                                        "absent_in": "production" if k not in p else "replay"})
                    continue
                for field in sorted(p[k].keys() | r[k].keys()):
                    if field not in p[k] or field not in r[k] or digest_json(p[k][field]) != digest_json(r[k][field]):
                        differences.append({"stage": stage, "key": list(k), "field": field,
                                            "production": p[k].get(field), "replay": r[k].get(field)})
    return {"status": "BLOCKED" if missing else "DIFF" if differences else "PASS",
            "scope": a, "input_snapshot": inp, "missing": missing, "differences": differences,
            "counts": {side: {s: len(t[s]) for s in STAGES if s in t}
                       for side, t in (("production", left), ("replay", right))}}

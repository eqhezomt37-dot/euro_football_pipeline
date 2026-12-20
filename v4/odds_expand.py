"""D59/D63: 将单个 5Dollar 比赛/市场的 Bet365 原始逐笔展开为 Polars 事实行。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
from math import isfinite
import re

import polars as pl

from .contracts import digest_json
from .polars_ops import UTC_US, normalize_ids


# 源市场名以 sync_odds_history_5dollar.CORE_MARKETS 为准；不导入采集器。
_MARKETS = {
    "1x2": ("1x2", "full", ("home", "draw", "away"), False),
    "asian": ("asian_handicap", "full", ("home", "away"), True),
    "asian_half": ("asian_handicap_half", "half", ("home", "away"), True),
    "goalline": ("goal_line", "full", ("over", "under"), True),
    "goalline_half": ("goal_line_half", "half", ("over", "under"), True),
    "corner": ("corner_line", "full", ("over", "under"), True),
    "corner_half": ("corner_line_half", "half", ("over", "under"), True),
    "corner_asian": ("corner_asian", "full", ("home", "away"), True),
    "cards": ("card_line", "full", ("over", "under"), True),
    "cards_asian": ("card_asian", "full", ("home", "away"), True),
    "btts": ("btts", "full", ("yes", "no"), False),
}
_TIMESTAMP = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:[0-5]\d"
    r"(?:\.\d{1,6}0*)?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)",
    re.ASCII,
)
_PRICE_COLUMNS = tuple(f"{side}_decimal" for side in ("home", "draw", "away", "over", "under", "yes", "no"))

ODDS_TICK_SCHEMA = {
    "fixture_id": pl.Int64,
    "market": pl.String,
    "period": pl.String,
    "source": pl.String,
    "bookmaker": pl.String,
    "recorded_at": UTC_US,
    "available_at": UTC_US,
    "line_quarters": pl.Int64,
    **dict.fromkeys(_PRICE_COLUMNS, pl.Float64),
    "source_quote_id": pl.String,
    "quote_key": pl.String,
    "record_key": pl.String,
    "raw_tick_json": pl.String,
    "source_anomalies_json": pl.String,
    "validation_flags": pl.List(pl.String),
    "structural_valid": pl.Boolean,
}


def _stamp(raw: object) -> datetime | None:
    # 归档时区必须显式给出；拒绝精度丢失、非法日期及赛后推导。
    if isinstance(raw, str):
        if not _TIMESTAMP.fullmatch(raw):
            return None
        try:
            raw = datetime.fromisoformat(raw)
        except ValueError:
            return None
    if isinstance(raw, datetime) and raw.utcoffset() is not None:
        try:
            return raw.astimezone(timezone.utc)
        except (OverflowError, ValueError):
            return None
    return None


def _raw_json(value: object) -> str:
    # 按 JSON 类型保留证据，Decimal 数字不因为重序列化而被强制转 Float64/字符串。
    if isinstance(value, float) and isfinite(value):
        value = Decimal(str(value))
    if isinstance(value, Decimal) and value.is_finite():
        if value == 0:
            return "0"
        sign, digits, exponent = value.as_tuple()
        last = len(digits)
        while digits[last - 1] == 0:
            last -= 1
        return str(Decimal((sign, digits[:last], exponent + len(digits) - last)))
    if isinstance(value, Mapping):
        return "{" + ",".join(f"{_raw_json(k)}:{_raw_json(v)}" for k, v in sorted(value.items())) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(map(_raw_json, value)) + "]"
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _decimal(value: object) -> Decimal | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal, str)):
        return None
    try:
        return Decimal(str(value))
    except InvalidOperation:
        return None


def _line(raw: object) -> int | None:
    n = _decimal(raw)
    if (n is None or not n.is_finite() or not -(2**61) <= n < 2**61
            or (n != 0 and n.adjusted() < -1)):
        return None
    numerator, denominator = n.as_integer_ratio()
    ticks, remainder = divmod(numerator * 4, denominator)
    return ticks if not remainder else None


def _price(raw: object) -> float | None:
    # 5Dollar 此接口的水位是十进制赔率；不对小于 1 的值猜测港水或加 1。
    n = _decimal(raw)
    if n is None or not n.is_finite() or n <= 1:
        return None
    value = float(n)
    return value if isfinite(value) and value > 1 else None


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return obj


def _unpack(payload: object) -> tuple[list, Mapping, str | None]:
    if isinstance(payload, str):
        try:
            payload = json.loads(payload, parse_float=Decimal, object_pairs_hook=_unique_object)
        except ValueError:
            return [payload], {}, "invalid_json"
    if isinstance(payload, list):
        return payload, {}, None
    if isinstance(payload, Mapping) and isinstance(payload.get("data"), Mapping):
        data = payload["data"]
        if isinstance(data.get("ticks"), list):
            return data["ticks"], data, None
    # 空列表是明确的无记录；缺 ticks/错误形状是独立诊断，不能转空列表。
    return [payload], {}, "invalid_envelope"


def expand_5dollar_ticks(
    payload: object,
    *,
    fixture_id: int | str,
    market: str,
    kickoff_at: datetime | str | None = None,
) -> pl.DataFrame:
    """展开归档 ticks_json 数组或 API data.ticks；一行保留同庄同刻整组报价。

    market 为 5Dollar 源字段。fixture_id、market 是外层身份，错误时拒收整批。
    recorded_at 仅为源报价时间，available_at 不从记录/拉取时间猜；此函数不作
    赛前决策准入。kickoff_at 已知才可额外标记开球及赛后脏 tick。双边或三边
    缺值不补价。完整重复按 record_key 去重，同槽异价全留并标记；同刻不同盘
    不是重复。跨批合并也须按 record_key 去重、按 quote_key 复查冲突。
    """
    if market not in _MARKETS:
        raise ValueError(f"unknown 5Dollar market: {market!r}")
    fixture = normalize_ids(pl.DataFrame({"fixture_id": [str(fixture_id)]}), "fixture_id").item()
    kickoff = _stamp(kickoff_at)
    if kickoff_at is not None and kickoff is None:
        raise ValueError("kickoff_at requires a valid timestamp with explicit offset")

    market_key, period, sides, lined = _MARKETS[market]
    ticks, meta, envelope_error = _unpack(payload)
    wrapped_bm = meta.get("bookmaker")
    if isinstance(wrapped_bm, Mapping):
        wrapped_bm = wrapped_bm.get("slug") or wrapped_bm.get("name")
    rows: dict[str, dict] = {}
    groups: dict[str, set] = {}
    for raw in ticks:
        tick = raw if isinstance(raw, Mapping) else {}
        flags = [envelope_error] if envelope_error else []
        if not isinstance(raw, Mapping) and envelope_error is None:
            flags.append("invalid_tick")
        declared_bm = tick.get("bookmaker")
        if declared_bm is None:
            declared_bm = wrapped_bm if wrapped_bm is not None else "bet365"
        bookmaker = str(declared_bm).strip().casefold()
        bad_wrapped_bm = wrapped_bm is not None and str(wrapped_bm).strip().casefold() != "bet365"
        if bookmaker != "bet365" or bad_wrapped_bm:
            flags.append("bookmaker_mismatch")
        bad_market = next((item["market"] for item in (meta, tick) if item.get("market") not in (None, market)), None)
        if bad_market is not None:
            flags.append("market_mismatch")
        bad_fixture = next(
            (item["fixture_id"] for item in (meta, tick)
             if item.get("fixture_id") is not None and str(item["fixture_id"]) != str(fixture)), None,
        )
        if bad_fixture is not None:
            flags.append("fixture_mismatch")

        at = _stamp(tick.get("recorded_at"))
        if at is None:
            flags.append("missing_recorded_at" if tick.get("recorded_at") is None else "invalid_recorded_at")
        if tick.get("minute") is not None:
            flags.append("in_play_tick")
        if at is not None and kickoff is not None and at >= kickoff:
            flags.append("at_or_after_kickoff")

        raw_line = tick.get("line")
        quarter = _line(raw_line) if lined else None
        if lined and (quarter is None or (sides[0] == "over" and quarter < 0)):
            flags.append("missing_line" if raw_line is None else "invalid_line")
            quarter = None
        if not lined and raw_line is not None:
            # 无盘口玩法的原值仍随 JSON 保留，不用 0 伪造可连接的合约。
            flags.append("unexpected_line")
        prices = dict.fromkeys(_PRICE_COLUMNS)
        for side in sides:
            value = tick.get(side)
            price = _price(value)
            prices[f"{side}_decimal"] = price
            if price is None:
                flags.append(f"{'missing' if value is None else 'invalid'}_{side}")

        anomalies = {key: tick[key] for key in ("anomaly_flags", "anomaly", "flags") if key in tick}
        if any(anomalies.values()):
            flags.append("source_anomaly")
        contradictions = [("envelope_bookmaker", wrapped_bm if bad_wrapped_bm else None),
                          ("reported_market", bad_market), ("reported_fixture_id", bad_fixture)]
        anomalies.update({key: value for key, value in contradictions if value is not None})
        upstream = tick.get("quote_id", tick.get("tick_id"))
        source_quote_id = str(upstream) if isinstance(upstream, (str, int)) and not isinstance(upstream, bool) else None
        slot = None
        if at is not None and (quarter is not None or not lined):
            slot = digest_json([fixture, "5dollar", bookmaker, market_key, period, at.isoformat(), quarter])
        raw_json = _raw_json(raw)
        record_key = digest_json([fixture, market, bookmaker, raw_json, envelope_error, _raw_json(contradictions)])
        rows.setdefault(record_key, {
            "fixture_id": fixture, "market": market_key, "period": period,
            "source": "5dollar", "bookmaker": bookmaker, "recorded_at": at, "available_at": None,
            "line_quarters": quarter, **prices, "source_quote_id": source_quote_id,
            "quote_key": slot, "record_key": record_key, "raw_tick_json": raw_json,
            "source_anomalies_json": _raw_json(anomalies) if anomalies else None,
            "validation_flags": flags,
        })
        # 非目标来源、滚球及脏行保留但不污染同槽合法历史观察。
        if slot is not None and not flags:
            groups.setdefault(slot, set()).add(tuple(prices.values()))

    for row in rows.values():
        if len(groups.get(row["quote_key"], ())) > 1:
            row["validation_flags"].append("conflicting_quote")
        row["structural_valid"] = not row["validation_flags"]
    return pl.DataFrame(list(rows.values()), schema=ODDS_TICK_SCHEMA, strict=True).sort(
        "recorded_at", "line_quarters", "record_key", nulls_last=True,
    )


def expand_5dollar_history(
    history_rows: Sequence[Mapping],
    *,
    fixture_id: int | str,
    market: str,
    duplicate_api_ids: object = None,
    kickoff_at: datetime | str | None = None,
) -> pl.DataFrame:
    """按 match_links 规范 ID 合并主键及重复 API ID 的逐笔历史。"""
    canonical = normalize_ids(pl.DataFrame({"fixture_id": [str(fixture_id)]}), "fixture_id").item()
    duplicate_values = duplicate_api_ids
    if isinstance(duplicate_values, str):
        try:
            duplicate_values = json.loads(duplicate_values)
        except ValueError:
            duplicate_values = [part.strip() for part in duplicate_values.strip("[] ").split(",") if part.strip()]
    if duplicate_values in (None, ""):
        duplicate_values = ()
    elif not isinstance(duplicate_values, Sequence) or isinstance(duplicate_values, (str, bytes)):
        duplicate_values = (duplicate_values,)
    ids = {canonical}
    for value in duplicate_values:
        ids.add(normalize_ids(pl.DataFrame({"fixture_id": [str(value)]}), "fixture_id").item())

    expanded = []
    for row in history_rows:
        if not isinstance(row, Mapping) or "fixture_id" not in row or "ticks_json" not in row:
            raise ValueError("history row requires fixture_id and ticks_json")
        raw_id = normalize_ids(pl.DataFrame({"fixture_id": [str(row["fixture_id"])]}), "fixture_id").item()
        if raw_id not in ids:
            raise ValueError("history row is outside the canonical and duplicate API IDs")
        if row.get("market") not in (None, market):
            raise ValueError("history row market does not match the requested source market")
        frame = expand_5dollar_ticks(row["ticks_json"], fixture_id=canonical, market=market, kickoff_at=kickoff_at)
        if frame.height:
            expanded.append(frame)
    if not expanded:
        return pl.DataFrame(schema=ODDS_TICK_SCHEMA)

    # 原始 payload 在 canonical ID 下计算 record_key，精确重复可合并；同刻异价仍保留。
    merged = pl.concat(expanded, how="vertical").unique(subset=["record_key"], keep="first", maintain_order=True)
    rows = merged.to_dicts()
    prices = tuple(_PRICE_COLUMNS)
    quote_values: dict[str, set[tuple]] = {}
    for row in rows:
        flags = [flag for flag in row["validation_flags"] if flag != "conflicting_quote"]
        row["validation_flags"] = flags
        if row["quote_key"] is not None and not flags:
            quote_values.setdefault(row["quote_key"], set()).add(tuple(row[name] for name in prices))
    for row in rows:
        if row["quote_key"] is not None and not row["validation_flags"] and len(quote_values[row["quote_key"]]) > 1:
            row["validation_flags"].append("conflicting_quote")
        row["structural_valid"] = not row["validation_flags"]
    return pl.DataFrame(rows, schema=ODDS_TICK_SCHEMA, strict=True).sort(
        "recorded_at", "line_quarters", "record_key", nulls_last=True,
    )

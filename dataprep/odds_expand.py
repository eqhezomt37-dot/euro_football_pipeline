"""D59/D63: 将单个 5Dollar 比赛/市场的 Bet365 原始逐笔展开为 Polars 事实行。"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
from math import isfinite
import re

import polars as pl

from infrastructure.contracts import digest_json
from dataprep.polars_ops import UTC_US, normalize_ids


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
TOTAL_MARKETS = frozenset(key for key, _, sides, _ in _MARKETS.values() if sides[0] == "over")
TOTAL_DEPENDENTS = {
    total: tuple(f"{side}_{suffix}" for side in ("home", "away"))
    for total, suffix in (
        ("goal_line", "goal_ft"), ("goal_line_half", "goal_h1"),
        ("corner_line", "corner_ft"), ("corner_line_half", "corner_h1"),
        ("card_line", "card_ft"),
    )
}


def market_semantics(market, line, prices=(), *, peers=(), kind=None, price_floor=1.0):
    """校验盘口语义。总盘 <= 0 数学非法；0.25 半场总盘撞让盘仅记 SUSPECT；跨市场正常巧合放行。"""
    market = _MARKETS.get(market, (market,))[0]
    is_total = market in TOTAL_MARKETS or kind in ("total", "team_total")
    if is_total and line is not None and line <= 0:
        return "INVALID", ("negative_total" if line < 0 else "non_positive_total")
    if market == "goal_line_half" and line is not None and line == .25 and "asian_handicap_half" in peers:
        return "SUSPECT", "half_goal_025_peer_match"
    if any(price is not None and price_floor < price <= price_floor + .10 for price in prices):
        return "SUSPECT", "extreme_low_water"
    return "PASS", None

ODDS_TICK_SCHEMA = {
    "fixture_id": pl.Int64,
    "market": pl.String,
    "period": pl.String,
    "source": pl.String,
    "price_source": pl.String,  # 此入口仅展开供应商原始报价，不生成理论价。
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


def _mark_slot_conflicts(rows, *, include_flagged):
    # 已拒绝的来源不能制造合法报价冲突。单包保留既有脏行的诊断标志。
    observed = {}
    for row in rows:
        slot = row["quote_key"]
        if slot is not None and not row["validation_flags"]:
            observed.setdefault(slot, set()).add(tuple(row[k] for k in _PRICE_COLUMNS))
    conflicts = {slot for slot, prices in observed.items() if len(prices) > 1}
    for row in rows:
        flags = row["validation_flags"]
        if row["quote_key"] in conflicts and (include_flagged or not flags):
            flags.append("conflicting_quote")
        row["structural_valid"] = not flags
    return pl.DataFrame(rows, schema=ODDS_TICK_SCHEMA, strict=True).sort(
        "recorded_at", "line_quarters", "record_key", nulls_last=True)


def expand_5dollar_ticks(
    payload: object,
    *,
    fixture_id: int | str,
    market: str,
    kickoff_at: datetime | str | None = None,
    asian_half_ticks: object = None,
) -> pl.DataFrame:
    """展开归档 ticks_json 数组或 API data.ticks；一行保留同庄同刻整组报价。

    market 为 5Dollar 源字段。fixture_id、market 是外层身份，错误时拒收整批。
    recorded_at 仅为源报价时间，available_at 不从记录/拉取时间猜；此函数不作
    赛前决策准入。kickoff_at 已知才可额外标记开球及赛后脏 tick。双边或三边
    缺值不补价。完整重复按 record_key 去重，同槽异价全留并标记；同刻不同盘
    不是重复。跨批合并用 expand_5dollar_history 先核对来源，再去重和复查同槽异价。
    """
    if market not in _MARKETS:
        raise ValueError(f"unknown 5Dollar market: {market!r}")
    fixture = normalize_ids(pl.DataFrame({"fixture_id": [str(fixture_id)]}), "fixture_id").item()
    kickoff = _stamp(kickoff_at)
    if kickoff_at is not None and kickoff is None:
        raise ValueError("kickoff_at requires a valid timestamp with explicit offset")

    market_key, period, sides, lined = _MARKETS[market]
    ticks, meta, envelope_error = _unpack(payload)
    # 同场上下文由调用方传入；只用结构合法、同庄的半场让盘作串线证据。
    half_peers = set()
    if market == "goalline_half" and asian_half_ticks is not None:
        peers = expand_5dollar_ticks(asian_half_ticks, fixture_id=fixture, market="asian_half", kickoff_at=kickoff_at)
        for at, raw in peers.filter("structural_valid").select("recorded_at", "raw_tick_json").iter_rows():
            peer = json.loads(raw, parse_float=Decimal)
            half_peers.add((at, _decimal(peer["line"]), _decimal(peer["home"]), _decimal(peer["away"])))
    wrapped_bm = meta.get("bookmaker")
    if isinstance(wrapped_bm, Mapping):
        wrapped_bm = wrapped_bm.get("slug") or wrapped_bm.get("name")
    header_sources = {name: meta[name] for name in ("price_origin", "price_source") if name in meta}
    rows: dict[str, dict] = {}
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

        # 只给供应商原始报价贴 observed；传入的旧标记若表明是推算或未知，保留脏行但拒绝准入。
        origin = "observed"
        for item in (meta, tick):
            if any(item[name] != "observed" for name in ("price_origin", "price_source") if name in item):
                flags.append("price_source_mismatch")
                origin = None
                break
        at = _stamp(tick.get("recorded_at"))
        if at is None:
            flags.append("missing_recorded_at" if tick.get("recorded_at") is None else "invalid_recorded_at")
        if tick.get("minute") is not None:
            flags.append("in_play_tick")
        if at is not None and kickoff is not None and at >= kickoff:
            flags.append("at_or_after_kickoff")

        raw_line = tick.get("line")
        quarter = _line(raw_line) if lined else None
        matched = ()
        if half_peers and not flags and quarter is not None and all(_price(tick.get(side)) is not None for side in sides):
            fingerprint = (at, _decimal(raw_line), _decimal(tick["over"]), _decimal(tick["under"]))
            if fingerprint in half_peers:
                matched = ("asian_handicap_half",)
        status, reason = market_semantics(market, quarter / 4 if quarter is not None else None, peers=matched)
        if lined and (quarter is None or reason in ("negative_total", "non_positive_total")):
            flags.append("missing_line" if raw_line is None else "invalid_line")
            quarter = None
        elif status == "INVALID":
            flags.append(reason)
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
        # 正常 observed 包仍与归档共用身份；可疑包保留原声明及来源中性的配对键。
        if any(value != "observed" for value in header_sources.values()):
            anomalies["envelope_price_sources"] = header_sources
            anomalies["source_neutral_record_key"] = record_key
            record_key = digest_json([record_key, _raw_json(header_sources)])
        rows.setdefault(record_key, {
            "fixture_id": fixture, "market": market_key, "period": period,
            "source": "5dollar", "price_source": origin, "bookmaker": bookmaker, "recorded_at": at, "available_at": None,
            "line_quarters": quarter, **prices, "source_quote_id": source_quote_id,
            "quote_key": slot, "record_key": record_key, "raw_tick_json": raw_json,
            "source_anomalies_json": _raw_json(anomalies) if anomalies else None,
            "validation_flags": flags,
        })
    return _mark_slot_conflicts(list(rows.values()), include_flagged=True)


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
    # 只在原始身份完全相同时比来源；错比赛、错庄或错市场包不污染正常报价。
    audit_meta = pl.col("source_anomalies_json").str
    base_key = pl.coalesce(audit_meta.json_path_match("$.source_neutral_record_key"), pl.col("record_key"))
    source_claim = pl.coalesce(
        audit_meta.json_path_match("$.envelope_price_sources"), pl.col("price_source"),
    )
    merged = pl.concat(expanded, how="vertical").with_columns(
        (source_claim.n_unique().over(base_key) > 1).alias("source_conflict"),
    ).unique(subset=["record_key"], keep="first")
    rows = merged.to_dicts()
    for row in rows:
        flags = [flag for flag in row["validation_flags"] if flag != "conflicting_quote"]
        if row.pop("source_conflict"):
            flags.append("conflicting_price_source")
            if row["price_source"] is not None:
                evidence = json.loads(row["source_anomalies_json"] or "{}", parse_float=Decimal)
                evidence["pre_conflict_price_source"] = row["price_source"]
                row["source_anomalies_json"] = _raw_json(evidence)
            row["price_source"] = None  # 只投影市场/来源也不能冒充真报价。
        row["validation_flags"] = flags
    return _mark_slot_conflicts(rows, include_flagged=False)


# 现役 build_big5_v2._emit_pair 里的英文 market_key，不依赖可能重命名的展示文案。
_DERIVED_KEYS = frozenset(
    f"{side}_{metric}_{period}" for side in ("home", "away")
    for metric, period in (("goal", "ft"), ("goal", "h1"), ("corner", "ft"), ("corner", "h1"), ("card", "ft"))
) | {"corner_asian_half"}  # 半场让角虽属于 Real_Asian 池，本合同中的价格仍是理论派生价。
ALL_20_MARKETS = (_DERIVED_KEYS | {key for key, _, _, lined in _MARKETS.values() if lined})


def validate_candidate_quotes(frame: pl.DataFrame, *, mode: str = "research_all_20") -> None:
    """校验准入表（不是证实时点/可执行性的函数）。不筛掉坏行，不代填缺失来源。

    market_key 为规范英文键；直接来自本模块的源表用 market。price_source 指价格
    类别 observed / model_derived，不是 bookmaker。材料投影、连接后可再次调用以防丢标。
    historical_parity 只放行额外的历史 BTTS，不改写历史水位或放宽来源证明。
    """
    if mode not in ("research_all_20", "historical_parity"):
        raise ValueError("未知市场池模式")
    key = "market_key" if "market_key" in frame.columns else "market"
    if frame.schema.get(key) != pl.String or frame.schema.get("price_source") != pl.String:
        raise ValueError("缺少规范市场键或 price_source 字符串来源")
    id_cols = {"fixture_id", "match_id"} & set(frame.columns)
    if not id_cols:
        raise ValueError("须提供正 Int64 比赛键")
    for col in id_cols:
        if frame.schema[col] != pl.Int64 or frame[col].null_count() or (frame[col] <= 0).any():
            raise ValueError(f"{col} 必须为非空正 Int64")
    allowed = ALL_20_MARKETS if mode == "research_all_20" else ALL_20_MARKETS | {"btts"}
    if frame[key].null_count() or not frame[key].is_in(sorted(allowed)).all():
        raise ValueError(f"{mode}: 不允许此 market")
    derived = pl.col(key).is_in(sorted(_DERIVED_KEYS))
    source = pl.col("price_source")
    expected = pl.when(derived).then(pl.lit("model_derived")).otherwise(pl.lit("observed"))
    invalid = source.is_null() | (source != expected)
    # 同时携带旧数据的分类列时不允许相互矛盾；绝不能把未知或推算价冒充真价。
    if "price_origin" in frame.columns:
        invalid |= pl.col("price_origin").is_null() | (pl.col("price_origin") != source)
    if "pool_tag" in frame.columns:
        expected_pool = (pl.when(pl.col(key) == "btts").then(pl.lit("BTTS_Pool"))
                         .when(derived & (pl.col(key) != "corner_asian_half")).then(pl.lit("Derived_Star"))
                         .otherwise(pl.lit("Real_Asian")))
        invalid |= pl.col("pool_tag").is_null() | (pl.col("pool_tag") != expected_pool)
    # 防止 market_key 被覆盖后，仍把明示为 BTTS 的旧展示名或玩法带入 ALL_20。
    for alias in ("market", "kind"):
        if alias != key and alias in frame.columns:
            btts = pl.col(alias).str.to_lowercase().str.strip_chars().is_in(
                ("btts", "双方进球", "both teams to score"))
            invalid |= btts.fill_null(False) & (pl.col(key) != "btts")
    if frame.select(invalid.any()).item():
        raise ValueError("price_source / 历史来源或池标签与市场身份冲突")

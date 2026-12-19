"""V4 标准化角球报价，保留来源和盘口阶段供离线研究。"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from contextlib import closing
from pathlib import Path
import sys
from typing import Any

import polars as pl


QUOTE_SCHEMA = {
    "fixture_id": pl.Int64,
    "market": pl.String,
    "phase": pl.String,
    "line": pl.Float64,
    "side_a": pl.String,
    "price_a_decimal": pl.Float64,
    "side_b": pl.String,
    "price_b_decimal": pl.Float64,
    "source": pl.String,
    "bookmaker": pl.String,
    "raw_line": pl.Float64,
    "raw_price_a": pl.Float64,
    "raw_price_b": pl.Float64,
    "raw_price_format": pl.String,
    "timing_evidence": pl.String,
    "decision_snapshot_eligible": pl.Boolean,
}

_MARKETS = {
    "corner_asian": ("home", "away", "handicap"),
    "corner_line": ("over", "under", "total"),
    "corner_line_half": ("over", "under", "total"),
}
_TITAN_ROWS = {
    "corner_asian": "ah",
    "corner_line": "ou",
    "corner_line_half": "half_ou",
}
_TITAN_LINE_SIGN = {"corner_asian": -1.0, "corner_line": 1.0, "corner_line_half": 1.0}
_PHASE_KEYS = {"open": "opening", "close": "closing"}
_MAX_INT64 = (1 << 63) - 1


def _records(rows: Any) -> list[dict[str, Any]]:
    """接受 Polars frame 或映射记录，统一成小批记录供规则整理。"""
    if isinstance(rows, pl.DataFrame):
        return rows.to_dicts()
    return [dict(row) for row in rows]


def _fixture_id(value: Any) -> int:
    """ID 使用有符号 Int64，拒绝 bool、负数和越界值。"""
    if isinstance(value, bool):
        raise ValueError("fixture_id must be a nonnegative Int64")
    try:
        fixture_id = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("fixture_id must be a nonnegative Int64") from exc
    if fixture_id < 0 or fixture_id > _MAX_INT64 or str(value).strip() != str(fixture_id):
        raise ValueError("fixture_id must be a nonnegative Int64")
    return fixture_id


def _number(value: Any) -> float | None:
    """只接受有限数值，防止空值或非数值被转成盘口/赔率。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _parse_payload(value: Any) -> dict[str, Any]:
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, Mapping):
        raise ValueError("odds payload must be a JSON object")
    return dict(value)


def _quote(
    fixture_id: int,
    market: str,
    phase: str,
    raw_line: Any,
    raw_a: Any,
    raw_b: Any,
    *,
    source: str,
    bookmaker: str,
    raw_price_format: str,
) -> dict[str, Any] | None:
    line, price_a, price_b = map(_number, (raw_line, raw_a, raw_b))
    if line is None or price_a is None or price_b is None:
        return None
    if raw_price_format == "hong_kong":
        if price_a <= 0.0 or price_b <= 0.0:
            return None
    elif price_a <= 1.0 or price_b <= 1.0:
        return None
    side_a, side_b, _ = _MARKETS[market]
    # Titan 港水固定加 1；赔率格式由来源字段确定，不根据数值大小猜测。
    decimal_a = price_a + 1.0 if raw_price_format == "hong_kong" else price_a
    decimal_b = price_b + 1.0 if raw_price_format == "hong_kong" else price_b
    line_sign = _TITAN_LINE_SIGN[market] if source == "titan" else 1.0
    return {
        "fixture_id": fixture_id,
        "market": market,
        "phase": phase,
        "line": line * line_sign,
        "side_a": side_a,
        "price_a_decimal": decimal_a,
        "side_b": side_b,
        "price_b_decimal": decimal_b,
        "source": source,
        "bookmaker": bookmaker,
        "raw_line": line,
        "raw_price_a": price_a,
        "raw_price_b": price_b,
        "raw_price_format": raw_price_format,
        # 初盘/终盘标签没有精确报价时间，不能直接当 19:00 或 T-20 快照。
        "timing_evidence": "market_phase_only",
        "decision_snapshot_eligible": False,
    }


def _primary_rows(row: Mapping[str, Any], fixture_id: int) -> list[dict[str, Any]]:
    payload = _parse_payload(row.get("bet365_json"))
    quotes = []
    for market, (side_a, side_b, _) in _MARKETS.items():
        market_payload = payload.get(market)
        if not isinstance(market_payload, Mapping):
            continue
        for phase, payload_key in _PHASE_KEYS.items():
            values = market_payload.get(payload_key)
            if not isinstance(values, Mapping):
                continue
            quote = _quote(
                fixture_id, market, phase, values.get("line"), values.get(side_a), values.get(side_b),
                source="5dollar", bookmaker="Bet365", raw_price_format="decimal",
            )
            if quote:
                quotes.append(quote)
    return quotes


def _titan_rows(row: Mapping[str, Any], fixture_id: int) -> list[dict[str, Any]]:
    payload = _parse_payload(row.get("raw_json"))
    quotes = []
    for market, raw_key in _TITAN_ROWS.items():
        rows = payload.get(raw_key) or []
        if not isinstance(rows, list):
            continue
        for raw_quote in rows:
            if not isinstance(raw_quote, Mapping):
                continue
            bookmaker = str(raw_quote.get("bookmaker") or "").strip()
            if not bookmaker:
                continue
            for phase in ("open", "close"):
                # Titan 当前 half_ou 原始数组同时含 open/close；读取各行自己的公司标识。
                suffix = "open" if phase == "open" else "close"
                quote = _quote(
                    fixture_id, market, phase,
                    raw_quote.get(f"{suffix}_line"), raw_quote.get(f"{suffix}_h"), raw_quote.get(f"{suffix}_a"),
                    source="titan", bookmaker=bookmaker, raw_price_format="hong_kong",
                )
                if quote:
                    quotes.append(quote)
    return quotes


def _bookmaker_rank(bookmaker: str) -> tuple[int, str]:
    """按固定来源身份优先级选一组，不比较盘口/水位择优。"""
    normalized = bookmaker.strip().casefold()
    if normalized in {"36*", "bet365"}:
        return 0, normalized
    if normalized in {"crow*", "皇冠"}:
        return 1, normalized
    return 2, normalized


def standardize_corner_quotes(
    primary_rows: Iterable[Mapping[str, Any]] | pl.DataFrame,
    titan_rows: Iterable[Mapping[str, Any]] | pl.DataFrame,
) -> pl.DataFrame:
    """整理 Bet365 角球报价，主源有效时保留主源，缺项才发出 Titan 补充行。

    输出按 fixture/market/phase 分层保存来源。Titan 同一键固定优先选 36*，
    再选皇冠或其他公司，按优先级取一组且保留公司名；不比较报价择优。
    调用方不能把 phase-only 记录视为 19:00/T-20 快照。
    """
    primary_by_key: dict[tuple[int, str, str], dict[str, Any]] = {}
    for row in _records(primary_rows):
        fixture_id = _fixture_id(row.get("fixture_id"))
        for quote in _primary_rows(row, fixture_id):
            key = (fixture_id, quote["market"], quote["phase"])
            if key in primary_by_key:
                raise ValueError(f"duplicate primary corner quote for {key}")
            primary_by_key[key] = quote

    titan_by_key: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    for row in _records(titan_rows):
        if row.get("fivedollar_id") in (None, ""):
            continue
        fixture_id = _fixture_id(row["fivedollar_id"])
        for quote in _titan_rows(row, fixture_id):
            key = (fixture_id, quote["market"], quote["phase"])
            titan_by_key.setdefault(key, []).append(quote)

    supplements = []
    for key, quotes in titan_by_key.items():
        if key in primary_by_key:
            continue
        # 先按固定公司身份排序，不按盘口线或赔率选择更有利的一家。
        ordered = sorted(quotes, key=lambda quote: _bookmaker_rank(quote["bookmaker"]))
        names = [quote["bookmaker"].casefold() for quote in ordered]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate Titan corner bookmaker for {key}")
        supplements.append(ordered[0])
    return pl.DataFrame([*primary_by_key.values(), *supplements], schema=QUOTE_SCHEMA, strict=True)


def export_corner_overlay(
    db_path: str | Path,
    output_path: str | Path,
    season: str,
    league: str,
    *,
    exclude_fixture_ids: Iterable[int] = (),
) -> pl.DataFrame:
    """从指定 SQLite 只读导出单季单联赛的独立角球补充 Parquet。

    输出必须是新路径，已存在时拒绝覆盖。仅导出完赛比赛，保留 Bet365 主源与
    缺项时的 Titan 报价身份。该文件是研究用补充层，不回写原数据库。
    """
    shared_code = Path(__file__).resolve().parents[1] / "code"
    if str(shared_code) not in sys.path:
        sys.path.insert(0, str(shared_code))
    from core.common import FIVEDOLLAR_LEAGUES, open_readonly_db

    database = Path(db_path).resolve()
    target = Path(output_path).resolve()
    if league not in FIVEDOLLAR_LEAGUES or league not in {"英超", "西甲", "意甲", "德甲", "法甲"}:
        raise ValueError("league must be one of the five Big5 leagues")
    if target.suffix.casefold() != ".parquet":
        raise ValueError("output_path must end with .parquet")
    if not database.is_file():
        raise FileNotFoundError(database)
    target.parent.mkdir(parents=True, exist_ok=True)
    # 独占创建输出名，避免误覆盖既有研究资产。
    try:
        target_handle = target.open("xb")
    except FileExistsError as exc:
        raise FileExistsError(f"refusing to overwrite existing asset: {target}") from exc
    target_handle.close()

    try:
        with closing(open_readonly_db(database)) as conn:
            raw_primary_rows = conn.execute(
                """SELECT f.fixture_id, o.bet365_json
                   FROM fixtures AS f
                   LEFT JOIN fixture_odds AS o USING (fixture_id)
                   WHERE f.season = ? AND f.league_id = ? AND f.status = 'finished'
                   ORDER BY f.fixture_id""",
                (season, FIVEDOLLAR_LEAGUES[league]),
            ).fetchall()
            id_to_canonical = {_fixture_id(row[0]): _fixture_id(row[0]) for row in raw_primary_rows}
            season_parts = season.split("/")
            match_season = f"20{season_parts[0]}-{season_parts[1]}" if len(season_parts) == 2 else season
            match_link_exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='match_links'"
            ).fetchone()
            if match_link_exists:
                for api_id, duplicate_ids in conn.execute(
                    "SELECT api_id, duplicate_api_ids FROM match_links WHERE league=? AND season=?",
                    (league, match_season),
                ):
                    canonical_id = _fixture_id(api_id)
                    for duplicate_id in str(duplicate_ids or "").replace("[", "").replace("]", "").replace('"', "").split(","):
                        if duplicate_id.strip():
                            id_to_canonical[_fixture_id(duplicate_id.strip())] = canonical_id

            excluded = {_fixture_id(value) for value in exclude_fixture_ids}
            raw_primary_rows = [
                row for row in raw_primary_rows
                if _fixture_id(row[0]) not in excluded
                and id_to_canonical.get(_fixture_id(row[0]), _fixture_id(row[0])) not in excluded
            ]

            # 同源重复 API ID 折叠到 match_links.api_id；规范 ID 的报价优先，
            # 重复 ID 只填规范记录缺少的阶段，避免同场输出两次。
            grouped_primary: dict[int, list[tuple[int, str | None]]] = {}
            for raw_id, payload in raw_primary_rows:
                grouped_primary.setdefault(id_to_canonical.get(_fixture_id(raw_id), _fixture_id(raw_id)), []).append(
                    (_fixture_id(raw_id), payload)
                )
            primary_rows = []
            for canonical_id, candidates in grouped_primary.items():
                selected_payload: dict[str, dict[str, Any]] = {}
                candidates.sort(key=lambda item: item[0] != canonical_id)
                for raw_id, payload in candidates:
                    decoded = _parse_payload(payload)
                    for market in _MARKETS:
                        market_values = decoded.get(market)
                        if not isinstance(market_values, Mapping):
                            continue
                        side_a, side_b, _ = _MARKETS[market]
                        for phase, phase_key in _PHASE_KEYS.items():
                            if phase_key not in selected_payload.setdefault(market, {}):
                                phase_quote = market_values.get(phase_key)
                                if isinstance(phase_quote, Mapping):
                                    valid_quote = _quote(
                                        canonical_id, market, phase, phase_quote.get("line"),
                                        phase_quote.get(side_a), phase_quote.get(side_b),
                                        source="5dollar", bookmaker="Bet365", raw_price_format="decimal",
                                    )
                                    if valid_quote is not None:
                                        selected_payload[market][phase_key] = dict(phase_quote)
                primary_rows.append({
                    "fixture_id": canonical_id,
                    "bet365_json": json.dumps(selected_payload, ensure_ascii=False),
                })

            fixture_ids = [_fixture_id(row[0]) for row in raw_primary_rows]
            titan_rows = []
            # 按小批 ID 查询，兼容 SQLite 的参数上限。
            for start in range(0, len(fixture_ids), 400):
                batch = fixture_ids[start : start + 400]
                marks = ",".join("?" for _ in batch)
                titan_rows = conn.execute(
                    f"""SELECT fivedollar_id, raw_json
                        FROM titan_corner_odds
                        WHERE fivedollar_id IN ({marks}) AND fivedollar_id IS NOT NULL""",
                    tuple(map(str, batch)),
                ).fetchall() + titan_rows
        titan_inputs = []
        titan_rows.sort(key=lambda row: _fixture_id(row[0]) != id_to_canonical.get(_fixture_id(row[0]), _fixture_id(row[0])))
        for raw_id, raw_json in titan_rows:
            titan_id = _fixture_id(raw_id)
            titan_inputs.append({"fivedollar_id": id_to_canonical.get(titan_id, titan_id), "raw_json": raw_json})
        # 上游表可能同时保存规范/重复 ID 的 Titan 行，合并到 canonical 后去重同公司行。
        merged_titan: dict[int, dict[str, Any]] = {}
        for row in titan_inputs:
            fixture_id = _fixture_id(row["fivedollar_id"])
            if fixture_id not in merged_titan:
                merged_titan[fixture_id] = row
                continue
            old_payload = _parse_payload(merged_titan[fixture_id].get("raw_json"))
            new_payload = _parse_payload(row.get("raw_json"))
            for market_key, market_rows in new_payload.items():
                old_rows = old_payload.setdefault(market_key, [])
                if not isinstance(old_rows, list) or not isinstance(market_rows, list):
                    continue
                known = {
                    str(item.get("bookmaker", "")).casefold(): item
                    for item in old_rows if isinstance(item, Mapping)
                }
                for item in market_rows:
                    if not isinstance(item, Mapping):
                        continue
                    bookmaker = str(item.get("bookmaker", "")).casefold()
                    existing = known.get(bookmaker)
                    if existing is None:
                        copied = dict(item)
                        old_rows.append(copied)
                        known[bookmaker] = copied
                        continue
                    # 相同公司只从重复 ID 补规范 ID 缺失的 Open/Close 阶段。
                    if market_key not in _TITAN_ROWS.values():
                        continue
                    market = next(key for key, raw_key in _TITAN_ROWS.items() if raw_key == market_key)
                    for phase, suffix in (("open", "open"), ("close", "close")):
                        existing_valid = _quote(
                            fixture_id, market, phase,
                            existing.get(f"{suffix}_line"), existing.get(f"{suffix}_h"), existing.get(f"{suffix}_a"),
                            source="titan", bookmaker=str(existing.get("bookmaker") or ""),
                            raw_price_format="hong_kong",
                        ) is not None
                        duplicate_valid = _quote(
                            fixture_id, market, phase,
                            item.get(f"{suffix}_line"), item.get(f"{suffix}_h"), item.get(f"{suffix}_a"),
                            source="titan", bookmaker=str(item.get("bookmaker") or ""),
                            raw_price_format="hong_kong",
                        ) is not None
                        if not existing_valid and duplicate_valid:
                            for field in ("line", "h", "a"):
                                existing[f"{suffix}_{field}"] = item.get(f"{suffix}_{field}")
            merged_titan[fixture_id] = {"fivedollar_id": str(fixture_id), "raw_json": json.dumps(old_payload)}
        result = standardize_corner_quotes(primary_rows, merged_titan.values())
        result.write_parquet(target)
        return result
    except Exception:
        target.unlink(missing_ok=True)
        raise

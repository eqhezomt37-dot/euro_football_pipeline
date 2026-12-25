"""V4 标准化角球报价，保留来源和盘口阶段供离线研究。"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from contextlib import closing
from pathlib import Path
import sys
from typing import Any

# V3 水位纯函数也从此处导入；仅报价表路径要求安装下一代 Polars 依赖。
try:
    import polars as pl
except ModuleNotFoundError as exc:
    if exc.name != "polars":
        raise
    pl = None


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
} if pl is not None else None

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
    if pl is not None and isinstance(rows, pl.DataFrame):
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


def _primary_rows(raw: Any, fixture_id: int) -> list[dict[str, Any]]:
    payload = _parse_payload(raw)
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


def _titan_quotes(fixture_id: int, payloads: list[dict]):
    """规范 ID 的公司记录在前；重复 ID 只补同公司的首个有效阶段。"""
    for market, raw_key in _TITAN_ROWS.items():
        books = []
        known = {}
        for i, payload in enumerate(payloads):
            rows = payload.get(raw_key, [])
            if not isinstance(rows, list):
                if i == 0:  # 规范包该市场的容器有误，不可用重复包覆盖。
                    break
                continue
            for item in rows:
                if not isinstance(item, Mapping):
                    continue
                bookmaker = str(item.get("bookmaker") or "").strip()
                key = str(item.get("bookmaker", "")).casefold()
                if i and key in known:
                    name, phases = known[key]
                else:
                    name, phases = bookmaker, {}
                    books.append(phases)
                    known[key] = name, phases
                if not name:
                    continue
                for phase in _PHASE_KEYS:
                    if phase in phases:
                        continue
                    quote = _quote(
                        fixture_id, market, phase, item.get(f"{phase}_line"),
                        item.get(f"{phase}_h"), item.get(f"{phase}_a"),
                        source="titan", bookmaker=name, raw_price_format="hong_kong",
                    )
                    if quote is not None:
                        phases[phase] = quote
        # 保持原公司顺序、同公司开盘在终盘前；同包重复公司交给来源选择器拒收。
        for phases in books:
            for phase in _PHASE_KEYS:
                if phase in phases:
                    yield phases[phase]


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
        for quote in _primary_rows(row.get("bet365_json"), fixture_id):
            key = (fixture_id, quote["market"], quote["phase"])
            if key in primary_by_key:
                raise ValueError(f"duplicate primary corner quote for {key}")
            primary_by_key[key] = quote

    titan = (
        quote for row in _records(titan_rows) if row.get("fivedollar_id") not in (None, "")
        for quote in _titan_quotes(_fixture_id(row["fivedollar_id"]), [_parse_payload(row.get("raw_json"))])
    )
    return _select_corner_quotes(primary_by_key, titan)


def _select_corner_quotes(primary_by_key: dict, titan: Iterable[dict]) -> pl.DataFrame:
    if pl is None:
        raise ModuleNotFoundError("polars is required for corner quote tables")
    titan_by_key: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    for quote in titan:
        key = (quote["fixture_id"], quote["market"], quote["phase"])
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
            id_to_canonical = {}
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
            grouped_primary: dict[int, list[tuple[int, str | None]]] = {}
            fixture_ids = []
            for raw_id, payload in raw_primary_rows:
                fid = _fixture_id(raw_id)
                canonical = id_to_canonical.get(fid, fid)
                if fid not in excluded and canonical not in excluded:
                    fixture_ids.append(fid)
                    grouped_primary.setdefault(canonical, []).append((fid, payload))
            primary_by_key = {}
            for canonical_id, candidates in grouped_primary.items():
                candidates.sort(key=lambda item: item[0] != canonical_id)
                selected = {}
                for _, payload in candidates:
                    for quote in _primary_rows(payload, canonical_id):
                        selected.setdefault((quote["market"], quote["phase"]), quote)
                # 各场按原市场及开/终盘顺序输出，而非按缺项被重复 ID 补全的先后。
                for market in _MARKETS:
                    for phase in _PHASE_KEYS:
                        if (market, phase) in selected:
                            primary_by_key[canonical_id, market, phase] = selected[market, phase]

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
        grouped_titan: dict[int, list[dict]] = {}
        canonical_first = [(_fixture_id(fid), payload) for fid, payload in titan_rows]
        canonical_first.sort(key=lambda item: item[0] != id_to_canonical.get(item[0], item[0]))
        for fid, payload in canonical_first:
            grouped_titan.setdefault(id_to_canonical.get(fid, fid), []).append(_parse_payload(payload))
        titan = (quote for fid, packets in grouped_titan.items() for quote in _titan_quotes(fid, packets))
        result = _select_corner_quotes(primary_by_key, titan)
        result.write_parquet(target)
        return result
    except Exception:
        target.unlink(missing_ok=True)
        raise


# κ 的 profile 元数据供模型清单记录：默认与 V31 为已冻结的全局先验，fold_causal 由折内历史标签拟合。
# 定义：
#   大小盘: actual - line ~ +kappa_m * (p_over - 0.5)  => L_eff = L + kappa_m * (p_over - 0.5)
#   让盘 (H<0 主让客): (home - away) + H ~ +kappa_m * (p_home - 0.5) => H_eff = H - kappa_m * (p_home - 0.5)
DEFAULT_WATER_KAPPAS: dict[str, float] = {
    "asian_handicap": 2.61,
    "goal_line": 2.12,
    "asian_handicap_half": 1.33,
    "goal_line_half": 1.68,
    "corner_asian": 7.47,
    "corner_line": 11.23,
    "corner_line_half": 5.33,
    "corner_asian_half": 3.50,
    "card_asian": 4.32,
    "card_line": 7.31,
}

# 仅用 2022-23 ~ 2025-26 的 7,066 场比赛标定，对 2026-27 零泄露。
V31_WATER_KAPPAS: dict[str, float] = {
    "asian_handicap": 2.74,
    "goal_line": 2.42,
    "asian_handicap_half": 1.50,
    "goal_line_half": 1.51,
    "corner_asian": 8.92,
    "corner_line": 10.41,
    "corner_line_half": 4.99,
    "corner_asian_half": 3.77,
    "card_asian": 4.30,
    "card_line": 7.32,
}


def to_dec_odds(val: float | None, is_hk: bool = False) -> float | None:
    """将欧赔或港水统一转换为有效欧赔 (> 1.0)；无效返回 None。"""
    if val is None:
        return None
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    if is_hk:
        v += 1.0
    return v if v > 1.0 else None


def de_vig_prob(o1: float | None, o2: float | None, is_hk: bool = False) -> float | None:
    """按比例去水计算主方向（大/主）隐含公平胜率 p1。"""
    d1 = to_dec_odds(o1, is_hk=is_hk)
    d2 = to_dec_odds(o2, is_hk=is_hk)
    if d1 is None or d2 is None:
        return None
    inv1, inv2 = 1.0 / d1, 1.0 / d2
    tot = inv1 + inv2
    return (inv1 / tot) if tot > 0 else None


def effective_line(
    line: float | None,
    o1: float | None,
    o2: float | None,
    market: str,
    kappas: Mapping[str, float] | None = None,
    is_hk: bool = False,
) -> float | None:
    """结合双边水位计算去水连续等效盘口线。

    大小盘: o1=大, o2=小, L_eff = L + kappa * (p_over - 0.5)
    让盘 (H<0 主让客): o1=主, o2=客, H_eff = H - kappa * (p_home - 0.5)
    """
    if line is None:
        return None
    try:
        ln = float(line)
    except (TypeError, ValueError):
        return None
    if math.isnan(ln):
        return None
    p1 = de_vig_prob(o1, o2, is_hk=is_hk)
    if p1 is None:
        return ln
    km = (DEFAULT_WATER_KAPPAS if kappas is None else kappas).get(market, 0.0)
    is_hcap = "handicap" in market or "asian" in market
    return (ln - km * (p1 - 0.5)) if is_hcap else (ln + km * (p1 - 0.5))

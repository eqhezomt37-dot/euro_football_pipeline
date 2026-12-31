"""Read-only historical quote source. Prices and evidence time are separate fields."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
import sqlite3

import numpy as np
import pandas as pd

# 5Dollar native provider keys; no derived market enters the source reader.
MARKETS = dict(asian="asian_handicap", asian_half="asian_handicap_half", goalline="goal_line",
               goalline_half="goal_line_half", corner="corner_line", corner_half="corner_line_half",
               corner_asian="corner_asian", cards="card_line", cards_asian="card_asian")
MARKETS["1x2"] = "1x2"
MARKET_KEYS = MARKETS
NATIVE = {key: "hcap" if "asian" in key else "total" for key in MARKETS.values() if key != "1x2"}
_ODDS_COLS = ["match_id", "market_key", "recorded_at", "src_line", "src_first", "src_second", "src_draw"]

OBSERVED_SOURCE = "fixture_odds_history"
PROXY_SOURCE = "titan_corner_odds"
EARLY = "early_1900"
T20 = "strict_t20"
CORNER_AH_STRICT_5D = "strict_5d"
CORNER_AH_FULL_BACKFILL = "full_backfill"

# Bet365 历史半场大小球串入让球（含负线和看似正常的正线）。
# UTC 首条异常至 113 条总盘集中恢复，右端开放。只按原始报价时间判定。
_HALF_GOAL_FAULT_START = datetime(2024, 10, 7, 14, 9, tzinfo=timezone.utc)
_HALF_GOAL_RECOVERY = datetime(2024, 10, 25, 12, 44, 20, tzinfo=timezone.utc)


@dataclass(frozen=True)
class SourceQuote:
    recorded_at: datetime | None
    values: dict
    price_kind: str
    price_source: str
    bookmaker: str


def _utc(values) -> pd.Series:
    return pd.to_datetime(values, format="mixed", utc=True, errors="coerce").astype("datetime64[ns, UTC]")


def _num(frame: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    if col not in frame:
        return pd.Series(default, index=frame.index, dtype=float)
    return pd.to_numeric(frame[col], errors="coerce").astype(float)


def _read_batches(conn: sqlite3.Connection, sql: str, ids) -> object:
    uniq = list(dict.fromkeys(int(fid) for fid in ids))
    for start in range(0, len(uniq), 700):
        batch = uniq[start:start + 700]
        yield from conn.execute(sql.format(marks=",".join("?" for _ in batch)), batch)


def _valid_ticks(ticks: pd.DataFrame) -> pd.DataFrame:
    if ticks.empty:
        return pd.DataFrame(columns=_ODDS_COLS)
    out = ticks.copy()
    out["recorded_at"] = _utc(out["recorded_at"])
    for col in ("src_line", "src_first", "src_second", "src_draw"):
        out[col] = _num(out, col)
    three = out["market_key"].eq("1x2")
    valid = out["market_key"].notna() & out["recorded_at"].notna()
    valid &= np.isfinite(out["src_first"]) & out["src_first"].gt(1.0) & np.isfinite(out["src_second"]) & out["src_second"].gt(1.0)
    valid &= np.where(three, np.isfinite(out["src_draw"]) & out["src_draw"].gt(1.0), np.isfinite(out["src_line"]))
    return out.loc[valid]


def _read_odds_ticks(conn: sqlite3.Connection, ids, cutoffs: pd.Series | None = None) -> pd.DataFrame:
    """从 fixture_odds_history 只读解析 Bet365 赛前有效报价轨迹。"""
    sql = """
        SELECT fixture_id, market, j.value ->> 'recorded_at',
               j.value ->> 'line',
               COALESCE(j.value ->> 'home', j.value ->> 'over'),
               COALESCE(j.value ->> 'away', j.value ->> 'under'), j.value ->> 'draw'
        FROM fixture_odds_history AS f
        CROSS JOIN json_each(CASE WHEN json_valid(f.ticks_json) THEN f.ticks_json ELSE '[]' END) AS j
        WHERE fixture_id IN ({marks}) AND bookmaker='bet365' AND is_complete=1
          AND j.type='object' AND j.value ->> 'minute' IS NULL
          AND lower(COALESCE(j.value ->> 'bookmaker','bet365'))='bet365'
        ORDER BY fixture_id, market, CAST(j.key AS INTEGER)
    """
    id_list = list(ids)
    parts: list[pd.DataFrame] = []
    for start in range(0, len(id_list), 150):
        ticks = pd.DataFrame.from_records(_read_batches(conn, sql, id_list[start:start + 150]), columns=_ODDS_COLS)
        if ticks.empty:
            continue
        ticks["market_key"] = ticks["market_key"].map(MARKET_KEYS)
        ticks = _valid_ticks(ticks).sort_values("recorded_at", kind="stable")
        ticks = ticks.drop_duplicates(["match_id", "market_key", "recorded_at"], keep="first")
        if cutoffs is not None:
            cutoff = ticks["match_id"].map(cutoffs)
            ticks = ticks.loc[ticks["recorded_at"].le(cutoff)].drop_duplicates(["match_id", "market_key"], keep="last")
        parts.append(ticks)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=_ODDS_COLS)


def _extract_tick_pair(key: str, tick: dict) -> tuple[float | None, float | None, float | None, float | None]:
    """从单条 5Dollar 历史报价提取 (line, first_dec, second_dec, draw_dec)。"""
    try:
        if key == "1x2":
            return (
                np.nan,
                float(tick["home"]) if tick.get("home") is not None else None,
                float(tick["away"]) if tick.get("away") is not None else None,
                float(tick["draw"]) if tick.get("draw") is not None else None,
            )
        if key == "btts":
            return (
                0.5,
                float(tick["yes"]) if tick.get("yes") is not None else None,
                float(tick["no"]) if tick.get("no") is not None else None,
                np.nan,
            )
        if "asian" in key:
            return (
                float(tick["line"]) if tick.get("line") is not None else None,
                float(tick["home"]) if tick.get("home") is not None else None,
                float(tick["away"]) if tick.get("away") is not None else None,
                np.nan,
            )
        return (
            float(tick["line"]) if tick.get("line") is not None else None,
            float(tick["over"]) if tick.get("over") is not None else None,
            float(tick["under"]) if tick.get("under") is not None else None,
            np.nan,
        )
    except (TypeError, ValueError):
        return None, None, None, None


def _early_observed_rows(conn: sqlite3.Connection, matches: pd.DataFrame) -> pd.DataFrame:
    """严格提取 recorded_at <= cutoff_1900_utc 的 Bet365 历史报价；绝不向终盘回退。"""
    from ingest.sync_odds_history_5dollar import load_cutoff_market_quotes

    ids = matches.loc[matches["cutoff_1900_utc"].notna(), "match_id"].astype("int64").tolist()
    if not ids:
        return pd.DataFrame(columns=_ODDS_COLS)
    snapshots: dict[int, dict] = {}
    corrupt: list[int] = []
    for start in range(0, len(ids), 150):
        batch = ids[start:start + 150]
        try:
            snapshots.update(load_cutoff_market_quotes(conn, batch)["fixtures"])
        except (TypeError, ValueError):
            corrupt.extend(batch)
    rows: list[tuple] = []
    bad: list[tuple[int, str]] = []
    cutoff = matches.drop_duplicates("match_id").set_index("match_id")["cutoff_1900_utc"]
    for fid, markets in snapshots.items():
        cut_ts = cutoff.get(fid)
        if pd.isna(cut_ts):
            continue
        for key, tick in markets.items():
            if not isinstance(tick, dict) or not tick.get("recorded_at"):
                continue
            try:
                stamp = pd.Timestamp(tick["recorded_at"])
                stamp = stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")
            except (TypeError, ValueError):
                bad.append((int(fid), str(key)))
                continue
            line, first, second, draw = _extract_tick_pair(str(key), tick)
            if stamp <= cut_ts and str(tick.get("bookmaker") or "bet365").casefold() == "bet365":
                rows.append((int(fid), str(key), stamp, line, first, second, draw))
            else:
                bad.append((int(fid), str(key)))
    raw = pd.DataFrame(rows, columns=_ODDS_COLS)
    valid = _valid_ticks(raw)
    if not raw.empty:
        bad.extend(raw.loc[~raw.index.isin(valid.index), ["match_id", "market_key"]].itertuples(index=False, name=None))
    if bad:
        keys = pd.DataFrame(bad, columns=["match_id", "market_key"]).drop_duplicates()
        fb = _read_odds_ticks(conn, keys["match_id"].unique(), cutoff).merge(keys, on=["match_id", "market_key"])
        fb = fb.loc[fb["recorded_at"].le(fb["match_id"].map(cutoff))]
        fb = fb.sort_values("recorded_at", kind="stable").drop_duplicates(["match_id", "market_key"], keep="last")
        valid = pd.concat([valid, fb], ignore_index=True)
    if corrupt:
        fb = _read_odds_ticks(conn, corrupt, cutoff).sort_values("recorded_at", kind="stable")
        valid = pd.concat([valid, fb.drop_duplicates(["match_id", "market_key"], keep="last")], ignore_index=True)
    return valid.drop_duplicates(["match_id", "market_key"], keep="last").reset_index(drop=True)


def utc(v):
    try:
        t = datetime.fromisoformat(str(v).replace("Z","+00:00"))
        return t.astimezone(timezone.utc) if t.tzinfo and t.utcoffset() is not None else None
    except (ValueError, TypeError, OverflowError):
        return None


def stable(value):
    return sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def tick(blob, key, cutoff):
    """Last pregame record, not last good price. An invalid/closed or conflicting final tick is quarantined."""
    from model.features.v2_prematch import valid_v4_quote

    if cutoff.tzinfo is None:
        raise ValueError("unknown cutoff timezone")
    names = (("home","draw","away") if key=="1x2" else
             ("line","home","away") if NATIVE[key]=="hcap" else ("line","over","under"))
    best = None
    values = set()
    for x in json.loads(blob):
        if not isinstance(x,dict) or x.get("minute") is not None or str(x.get("bookmaker") or "bet365").casefold()!="bet365":
            continue
        sc = x.get("score")
        if sc is not None and (not isinstance(sc,dict) or any(v is not None for v in sc.values())):
            continue
        t=utc(x.get("recorded_at"))
        if t is None or t>cutoff or (best and t<best):
            continue
        if best is None or t>best:
            best=t;values.clear()
        try:
            v=tuple(float(x[n]) for n in names)
            ok=(all(math.isfinite(y) and y>1 for y in v) if key=="1x2" else valid_v4_quote(NATIVE[key],*v))
            if any(isinstance(x[n],bool) for n in names) or any(x.get(n) in (True,1,"1") for n in ("suspended","is_suspended","closed","is_closed")):
                ok=False
            values.add(v if ok else None)
        except (KeyError,ValueError,TypeError,OverflowError):
            values.add(None)
    if best is None:return None,"no_eligible_record"
    # 先确定截点末笔再隔离，禁止回退旧价或将故障父盘传给单队派生盘。
    if key == "goal_line_half" and _HALF_GOAL_FAULT_START <= best < _HALF_GOAL_RECOVERY:
        return None,"quarantined_half_goal_feed"
    if len(values)!=1:return None,"conflicting_last_timestamp"
    v=next(iter(values))
    if v is None:return None,"invalid_or_closed_last_tick"
    return (best, dict(zip(names,v))),"ok"


def _strict_observed(db, cuts):
    ids=list(cuts)
    out={i:{} for i in ids}; counters=Counter(); audit={}
    for start in range(0,len(ids),300):
        batch=ids[start:start+300];p=",".join("?" for _ in batch)
        for fid,m,book,blob,complete,fetched in db.execute(
            f"SELECT fixture_id,market,bookmaker,ticks_json,is_complete,fetched_at FROM fixture_odds_history WHERE fixture_id IN ({p}) AND lower(bookmaker)='bet365'",batch):
            if m not in MARKETS:continue
            if complete!=1:counters["incomplete_history"]+=1;continue
            k=MARKETS[m]; value,reason=tick(blob,k,cuts[fid]);counters[reason]+=1
            if value is None:continue
            if k in out[fid]:raise ValueError("ambiguous duplicate source row")
            t,b=value
            # Independent max-reduction on timestamps, without early-quote loader or tick() ordering.
            ts=[utc(r.get("recorded_at")) for r in json.loads(blob) if isinstance(r,dict)
                and r.get("minute") is None and str(r.get("bookmaker") or "bet365").casefold()=="bet365"
                and (r.get("score") is None or isinstance(r["score"],dict) and all(v is None for v in r["score"].values()))]
            source_last=max(ti for ti in ts if ti is not None and ti <= cuts[fid])
            sale_day=(cuts[fid]-timedelta(hours=4)).date()
            early=datetime.combine(sale_day,datetime.min.time(),tzinfo=timezone.utc)+timedelta(hours=11)
            counters["audited_endpoints"]+=1
            counters["later_than_early_cutoff"]+=int(source_last>early)
            counters["erroneous_early_locks"]+=int(t<=early<source_last)
            if t!=source_last:raise ValueError("last tick disagrees with independently rescanned raw source")
            out[fid][k]=SourceQuote(t,b,"observed",OBSERVED_SOURCE,"Bet365")
            audit[fid,k]=(t.isoformat(),stable(b),fetched)
    return out,dict(counters),audit


def _titan_hk_to_decimal(value: float | None) -> float | None:
    """Titan 让角报价字段为港水，按来源格式固定加 1 转欧赔。"""
    return 1.0 + value if value is not None and value > 0.0 else value


def _titan_corner_values(open_values: tuple, close_values: tuple, early_track: bool) -> tuple:
    """早盘只取 Titan 开盘值；临盘沿用收盘值，开盘缺失时不借用终盘。"""
    return open_values if early_track else close_values



def read_titan_quotes(db, ids, *, slot, strict=True):
    """Legacy conversion/priority shared by opening proxies and the frozen historical adapter."""
    from model.features.v2_loaders import _id_batches, _select_titan_quote, _sf
    if strict:
        from model.features.v2_prematch import valid_v4_quote

    if slot not in ("open", "close"):
        raise ValueError("Titan slot must be explicit")
    columns = {row[1] for row in db.execute("PRAGMA table_info(titan_corner_odds)")}
    selected_cols = tuple(name if name in columns else "NULL" for name in
                          (f"corner_ah_{slot}_line", f"corner_ah_{slot}_h", f"corner_ah_{slot}_a"))
    if selected_cols[0] == "NULL":
        return {}
    line_col = selected_cols[0]
    groups = defaultdict(list)
    for batch in _id_batches(ids):
        marks = ",".join("?" for _ in batch)
        for fid, book, line, home, away in db.execute(
            f"SELECT fivedollar_id, bookmaker, {', '.join(selected_cols)} "
            f"FROM titan_corner_odds WHERE fivedollar_id IN ({marks}) AND fivedollar_id IS NOT NULL "
            f"AND fivedollar_id != '' AND {line_col} IS NOT NULL "
            "AND (bookmaker LIKE '36%' OR bookmaker LIKE 'Crow%') "
            "ORDER BY CASE WHEN bookmaker LIKE '36%' THEN 0 ELSE 1 END", batch
        ):
            try:
                # 球探网符号与5Dollar相反，港水按来源格式固定 +1 转欧赔。
                quote = (-float(line), _titan_hk_to_decimal(_sf(home)), _titan_hk_to_decimal(_sf(away)))
                if quote[1] is None or quote[2] is None:
                    continue
                if strict and not valid_v4_quote("hcap", *quote):
                    continue
                groups[int(fid)].append((str(book), *quote))
            except (TypeError, ValueError, OverflowError):
                continue
    out = {}
    for fid, candidates in groups.items():
        selected = _select_titan_quote(candidates)
        if selected is not None:
            # 同一优先级冲突不凭行序猜测；旧冻结适配器故意沿用既有选择规则。
            if strict:
                peers = {row for row in candidates if row[0].startswith("36") == selected[3].startswith("36")}
                if len(peers) != 1:
                    continue
            out[fid] = selected
    return out


def _titan_corner_backfill(db, missing):
    """读取指定 fixture 的 Titan 角球收盘；只接受 36* 与 Crow* 的完整行。"""
    out = {}
    columns = {row[1] for row in db.execute("PRAGMA table_info(titan_corner_odds)")}
    required = {"fivedollar_id", "bookmaker", "corner_ah_close_line", "corner_ah_close_h", "corner_ah_close_a"}
    if not required.issubset(columns):
        return out
    for start in range(0, len(missing), 700):
        batch = missing[start:start + 700]
        marks = ",".join("?" for _ in batch)
        rows = db.execute(
            f"SELECT fivedollar_id, bookmaker, corner_ah_close_line, corner_ah_close_h, corner_ah_close_a "
            f"FROM titan_corner_odds WHERE fivedollar_id IN ({marks}) AND fivedollar_id IS NOT NULL "
            "AND corner_ah_close_line IS NOT NULL AND corner_ah_close_h IS NOT NULL AND corner_ah_close_a IS NOT NULL "
            "AND (bookmaker='36*' OR bookmaker='Crow*') ORDER BY fivedollar_id, CASE bookmaker WHEN '36*' THEN 0 ELSE 1 END", batch)
        for fid, book, line, home, away in rows:
            fid = int(fid)
            if fid in out and out[fid][1] == "Titan_365":
                continue
            try:
                def decimal(v):
                    v = float(v)
                    return 1.0 + v if v <= 1.3 else v
                out[fid] = (dict(line=-float(line), home=decimal(home), away=decimal(away)),
                            "Titan_365" if book == "36*" else "Titan_Crown")
            except (TypeError, ValueError, OverflowError):
                continue
    return out


def read_early_anchor_quotes(conn, cutoffs):
    """返回每场每市场不晚于所给 19:00 UTC 锚点的最新 Bet365 tick。"""
    if any(utc(cut) is None for cut in cutoffs.values()):
        raise ValueError("unknown early cutoff timezone")
    ids = list(cutoffs)
    rows = _read_odds_ticks(conn, ids)
    if rows.empty:
        return {}
    rows["_cut"] = rows.match_id.map(cutoffs)
    rows = rows.loc[rows.recorded_at.le(rows._cut)].sort_values("recorded_at", kind="stable")
    rows = rows.drop_duplicates(["match_id", "market_key"], keep="last")
    result = {}
    for row in rows.itertuples(index=False):
        key = str(row.market_key)
        values = (dict(home=row.src_first, draw=row.src_draw, away=row.src_second) if key == "1x2" else
                  dict(line=row.src_line, home=row.src_first, away=row.src_second) if NATIVE.get(key) == "hcap" else
                  dict(line=row.src_line, over=row.src_first, under=row.src_second))
        result.setdefault(int(row.match_id), {})[key] = SourceQuote(row.recorded_at, values, "observed", OBSERVED_SOURCE, "Bet365")
    return result


def read_quotes(db, cuts, *, mode, corner_ah_policy=CORNER_AH_STRICT_5D, allow_open_proxy: bool = False):
    """唯一历史报价批量入口。调用方显式指定时钟；开盘代理仅允许独立 Early 研究账。"""
    if mode not in (EARLY, T20):
        raise ValueError("explicit quote clock required")
    if corner_ah_policy not in (CORNER_AH_STRICT_5D, CORNER_AH_FULL_BACKFILL):
        raise ValueError("unknown corner AH policy")
    if type(allow_open_proxy) is not bool or (allow_open_proxy and mode != EARLY):
        raise ValueError("opening proxy is restricted to an explicit Early study")
    if any(utc(cut) is None for cut in cuts.values()):
        raise ValueError("unknown cutoff timezone")
    if mode == T20:
        out, counters, audit = _strict_observed(db, cuts)
        counters = Counter(counters)
        if corner_ah_policy == CORNER_AH_FULL_BACKFILL:
            missing = [fid for fid, markets in out.items() if "corner_asian" not in markets]
            for fid, (values, bookmaker) in _titan_corner_backfill(db, missing).items():
                out[fid]["corner_asian"] = SourceQuote(cuts[fid], values, "titan_close_backfill", PROXY_SOURCE, bookmaker)
                counters["titan_365_backfilled" if bookmaker == "Titan_365" else "titan_crown_backfilled"] += 1
        return out, dict(counters), audit
    if any(utc(cut).time() != datetime.min.replace(hour=11).time() for cut in cuts.values()):
        raise ValueError("Early cutoffs must be exactly 19:00 BJT")

    # 保留冻结 Early 默认读取口径与现有有效报价值，避免在取价重构时改变旧训练资产。
    # 旧 Early 的异常末笔回退与 T20 的严格拒收不是同一合同。
    matches = pd.DataFrame({"match_id": pd.Series(list(cuts), dtype="int64"),
                            "cutoff_1900_utc": _utc(pd.Series(list(cuts.values())))})
    row_factory = db.row_factory
    db.row_factory = sqlite3.Row
    try:
        observed = _early_observed_rows(db, matches)
    finally:
        db.row_factory = row_factory
    out = {int(fid): {} for fid in cuts}
    for row in observed.itertuples(index=False):
        key = str(row.market_key)
        values = (dict(home=row.src_first, draw=row.src_draw, away=row.src_second) if key == "1x2" else
                  dict(line=row.src_line, home=row.src_first, away=row.src_second) if key in NATIVE and NATIVE[key] == "hcap" else
                  dict(line=row.src_line, over=row.src_first, under=row.src_second))
        out[int(row.match_id)][key] = SourceQuote(row.recorded_at, values, "observed", OBSERVED_SOURCE, "Bet365")
    if allow_open_proxy:
        missing = [fid for fid in out if "corner_asian" not in out[fid]]
        # 只给本销售日 19:00 尚未开球且截点已知的场次补代理；不借代理补时钟资格。
        eligible = []
        for fid, value in _read_batches(
            db, "SELECT fixture_id, kickoff_utc FROM fixtures WHERE fixture_id IN ({marks})", missing
        ):
            kickoff = utc(value)
            if kickoff is None:
                continue
            expected = (kickoff - timedelta(hours=4)).replace(hour=11, minute=0, second=0, microsecond=0)
            if expected <= kickoff and utc(cuts[fid]) == expected:
                eligible.append(fid)
        for fid, (line, first, second, bookmaker, _) in read_titan_quotes(db, eligible, slot="open").items():
            # 报价原始时点未知；不能伪造 cutoff，也不能用 fetched_at 代替开盘时点。
            out[fid]["corner_asian"] = SourceQuote(None, dict(line=line, home=first, away=second),
                                                   "open_proxy", PROXY_SOURCE, bookmaker)
    counts = Counter(quote.price_kind for markets in out.values() for quote in markets.values())
    return out, dict(counts), {}


def quote_rows(quotes):
    """统一原始盘口双边行格式，保留原始供应商与时点。"""
    rows = [(fid, key, quote.recorded_at, *_extract_tick_pair(key, quote.values),
             quote.price_kind, quote.price_source, quote.bookmaker)
            for fid, markets in quotes.items() for key, quote in markets.items()]
    frame = pd.DataFrame(rows, columns=[*_ODDS_COLS, "price_kind", "price_source", "source_bookmaker"])
    frame["match_id"] = frame["match_id"].astype("int64")
    frame["recorded_at"] = _utc(frame["recorded_at"])
    return frame

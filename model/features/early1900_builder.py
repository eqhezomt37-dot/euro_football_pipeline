"""无前视泄漏的五大联赛早盘 19:00 重定价底表生成器。

设计原则：
  1. 严格只从 fixture_odds_history 读取 Bet365 且 recorded_at <= cutoff_1900_utc 的历史报价；
     绝不再从终盘底表回填缺失的 corner_asian 或伪造 19:00 时间戳。
  2. 默认使用零 κ 双泊松无参数公式重算主盘等效线 eff_line 与单队派生盘 / 半场主让角。
  3. 仅对早盘截止前存在滞后完赛影响的场次按 cutoff_1900_utc 因果重放球队/裁判/SOS 状态，
     并对盘口线发生变化的场次重算目标线历史与赛果结算标签。
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from contextlib import closing
import json
import sqlite3
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for _path in (_ROOT, _ROOT / "code"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np
import pandas as pd

from core.common import BIG5_LEAGUES
from core.settlement import SCORE_UNIT, effective_cards
from core.team_lookup import translate_name
from ingest.sync_odds_history_5dollar import MARKET_KEYS, load_cutoff_market_quotes
from model.core.resource_scheduler import set_process_priority_windows
from model.features.context_align import compute_match_referee_features
from model.features.match_spine import build_match_spine, open_readonly_db
from model.features.multi_season_state import build_multi_season_state
from model.features.v2_loaders import _extract_11v11_metrics, _fast_loads
from model.features.water_lines import (
    V31_WATER_KAPPAS,
    de_vig_prob,
    derive_market_eff_lines,
    derive_team_totals,
    effective_line,
    estimate_half_corner_hcap,
)
from model.pipelines.paths import DATASETS_DIR, PROJECT_ROOT

DEFAULT_BASE = DATASETS_DIR / "big5_v32_dataset.parquet"
DEFAULT_EARLY = DATASETS_DIR / "big5_v32_early1900_dataset.parquet"
DEFAULT_MAIN_DB = PROJECT_ROOT / "data/europe_football.sqlite3"

KEY = ["match_id", "market_key", "side_tag", "line"]
_CATS = {"goal": 1.3, "corner": 5.0, "card": 2.0}
_BUFFER = pd.Timedelta(minutes=150)
_ODDS_COLS = ["match_id", "market_key", "recorded_at", "src_line", "src_first", "src_second", "src_draw"]
_ACTUAL_COLS = ["hg", "ag", "hg_h1", "ag_h1", "hc", "ac", "hc_h1", "ac_h1", "hec", "aec"]
_OUTCOMES = {unit: outcome for outcome, unit in SCORE_UNIT.items()}


def _utc(values) -> pd.Series:
    return pd.to_datetime(values, format="mixed", utc=True, errors="coerce").astype("datetime64[ns, UTC]")


def _num(frame: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    if col not in frame:
        return pd.Series(default, index=frame.index, dtype=float)
    return pd.to_numeric(frame[col], errors="coerce").astype(float)


def _cutoffs_1900(frame: pd.DataFrame) -> pd.Series:
    """按北京时间 12:00 切销售日计算当日 19:00（UTC 11:00）早盘截点；12:00-19:00 已开球场次置 NaT。"""
    kickoff = _utc(frame["kickoff_utc"])
    cutoff = (kickoff - pd.Timedelta(hours=4)).dt.floor("D") + pd.Timedelta(hours=11)
    return cutoff.where(kickoff.ge(cutoff))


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


def _opening_source(conn: sqlite3.Connection, matches: pd.DataFrame) -> pd.DataFrame:
    """严格提取 recorded_at <= cutoff_1900_utc 的 Bet365 历史报价；绝不向终盘回退。"""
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


def _settle_units(value: np.ndarray, line: np.ndarray, side_sign: np.ndarray, theoretical: np.ndarray) -> np.ndarray:
    """向量复刻 settlement.settle 的 0.25 盘口拆注与派生盘口径。"""
    value, line = np.asarray(value, dtype=float), np.asarray(line, dtype=float)
    frac = np.mod(np.abs(line), 1.0)
    split = np.isclose(frac, 0.25) | np.isclose(frac, 0.75)
    first = line - np.where(split, 0.25, 0.0)
    second = line + np.where(split, 0.25, 0.0)
    units = np.where(split, (np.sign((value - first) * side_sign) + np.sign((value - second) * side_sign)) / 2.0,
                     np.sign((value - first) * side_sign))
    nonquarter = ~np.isclose(np.mod(np.abs(line) * 4.0, 1.0), 0.0)
    units[theoretical & nonquarter] = np.sign((value - line) * side_sign)[theoretical & nonquarter]
    units[~np.isfinite(value) | ~np.isfinite(line)] = np.nan
    return units


def _paired_hk_odds(df: pd.DataFrame, keys: tuple[str, ...] = ("pair_id",)) -> pd.Series:
    """在未去重的双边 pair_id 上向量化计算对侧港水。"""
    if df.empty or "hk_odds" not in df.columns or any(k not in df.columns for k in keys):
        return pd.Series(np.nan, index=df.index, dtype=float)
    hk = pd.to_numeric(df["hk_odds"], errors="coerce")
    g = hk.groupby([df[k] for k in keys], sort=False)
    cnt = g.transform("count")
    tot = g.transform("sum")
    return pd.Series(np.where(cnt.eq(2), tot - hk, np.nan), index=df.index, dtype=float)


def _clean_half_label(half_val, full_val) -> float | None:
    if half_val is None or full_val is None:
        return None
    try:
        hv, fv = float(half_val), float(full_val)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(hv) and np.isfinite(fv)) or hv < 0 or hv > fv:
        return None
    return hv


def _load_match_teams_and_actuals(
    db_path: Path, fixture_ids: list[int], league_by_fid: dict[int, str] | None = None,
) -> tuple[dict[int, tuple[str, str]], dict[int, dict[str, float | None]]]:
    """只读加载每场规范化队名与 10 个全/半场球角牌实绩。"""
    fids = sorted({int(x) for x in fixture_ids})
    teams: dict[int, tuple[str, str]] = {}
    actuals: dict[int, dict[str, float | None]] = {}
    with closing(open_readonly_db(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        for start in range(0, len(fids), 700):
            batch = fids[start:start + 700]
            marks = ",".join("?" for _ in batch)
            events_map = dict(conn.execute(
                f"SELECT fixture_id, events_json FROM fixture_events WHERE fixture_id IN ({marks})", batch
            ))
            for row in conn.execute(
                f"SELECT fixture_id, home_team, away_team, home_goals, away_goals, "
                f"home_corners, away_corners, home_yellows, away_yellows, home_reds, away_reds, raw_json "
                f"FROM fixtures WHERE fixture_id IN ({marks})",
                batch,
            ):
                fid = int(row["fixture_id"])
                lg = (league_by_fid or {}).get(fid, "")
                ht = translate_name(str(row["home_team"] or ""), league=lg) or str(row["home_team"] or "")
                at = translate_name(str(row["away_team"] or ""), league=lg) or str(row["away_team"] or "")
                teams[fid] = (ht, at)
                try:
                    raw = _fast_loads(row["raw_json"] or "{}")
                except (TypeError, ValueError):
                    raw = {}
                goals = raw.get("goals") or {}
                corners = raw.get("corners") or {}
                hg = int(row["home_goals"]) if row["home_goals"] is not None else goals.get("home")
                ag = int(row["away_goals"]) if row["away_goals"] is not None else goals.get("away")
                hc = int(row["home_corners"]) if row["home_corners"] is not None else corners.get("home")
                ac = int(row["away_corners"]) if row["away_corners"] is not None else corners.get("away")
                hg_h1 = _clean_half_label(goals.get("half_home"), hg)
                ag_h1 = _clean_half_label(goals.get("half_away"), ag)
                hc_h1 = _clean_half_label(corners.get("half_home"), hc)
                ac_h1 = _clean_half_label(corners.get("half_away"), ac)
                try:
                    events = _fast_loads(events_map.get(fid) or "[]")
                except (TypeError, ValueError):
                    events = []
                hec = effective_cards(row["home_yellows"], row["home_reds"], events=events, team="home") if row["home_yellows"] is not None else None
                aec = effective_cards(row["away_yellows"], row["away_reds"], events=events, team="away") if row["away_yellows"] is not None else None
                actuals[fid] = {
                    "hg": hg, "ag": ag, "hg_h1": hg_h1, "ag_h1": ag_h1,
                    "hc": hc, "ac": ac, "hc_h1": hc_h1, "ac_h1": ac_h1,
                    "hec": hec, "aec": aec,
                }
    return teams, actuals


def _read_ev11_metrics(spine: pd.DataFrame, db_path: Path) -> dict[int, dict]:
    """只读提取与离线构表同源的 11v11 单队事件指标。"""
    with closing(open_readonly_db(db_path)) as conn:
        cur = conn.cursor()
        events_by_fid: dict[int, list] = {}
        fixture_ids = [int(value) for value in spine["fixture_id"].dropna().unique()]
        batches = [fixture_ids[i:i + 500] for i in range(0, len(fixture_ids), 500)]
        for ids in batches:
            marks = ",".join("?" for _ in ids)
            for table in ("fixture_events", "web_odds_5d"):
                try:
                    for fid, payload in cur.execute(
                        f"SELECT fixture_id, events_json FROM {table} WHERE fixture_id IN ({marks}) AND events_json IS NOT NULL",
                        ids,
                    ):
                        if int(fid) not in events_by_fid:
                            parsed = _fast_loads(payload)
                            if isinstance(parsed, list) and parsed:
                                events_by_fid[int(fid)] = parsed
                except Exception:
                    continue
        has_source_raw = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='source_raw'").fetchone()
        if has_source_raw:
            for ids in batches:
                marks = ",".join("?" for _ in ids)
                for fid, payload in cur.execute(
                    f"SELECT source_id, payload FROM source_raw WHERE source='5Dollar' AND source_id IN ({marks})",
                    ids,
                ):
                    try:
                        events = (_fast_loads(payload).get("data") or {}).get("events")
                        if int(fid) not in events_by_fid and isinstance(events, list) and events:
                            events_by_fid[int(fid)] = events
                    except (TypeError, ValueError, AttributeError):
                        continue

    metrics: dict[int, dict] = {}
    for row in spine.itertuples(index=False):
        if str(row.status) != "finished":
            continue
        fid = int(row.fixture_id)
        hec = effective_cards(row.home_yellows, row.home_reds)
        aec = effective_cards(row.away_yellows, row.away_reds)
        metrics[fid] = _extract_11v11_metrics(
            events_by_fid.get(fid), row.home_goals, row.away_goals,
            row.home_corners, row.away_corners, hec, aec,
        )
    return metrics


def _directions(frame: pd.DataFrame):
    hcap = frame["kind"].eq("hcap")
    total = frame["kind"].eq("team_total")
    home_tt = frame["market_key"].str.startswith("home_")
    sign = np.where(frame["side_tag"].isin(("home", "over", "yes")), 1.0, -1.0)
    return hcap, total, home_tt, sign


def _project(frame: pd.DataFrame, home, away):
    hcap, team, home_tt, sign = _directions(frame)
    return sign * np.where(hcap, home - away, np.where(team, np.where(home_tt, home, away), home + away))


def _asof(left: pd.DataFrame, right: pd.DataFrame, keys: list[str], left_time: str, right_time: str, values: list[str]) -> pd.DataFrame:
    found = pd.DataFrame(np.nan, index=left.index, columns=values)
    if left.empty or right.empty:
        return found
    left_ok = left.dropna(subset=[left_time, *keys])[keys + [left_time]].copy()
    right_ok = right.dropna(subset=[right_time, *keys])[keys + [right_time, *values]].copy()
    if left_ok.empty or right_ok.empty:
        return found
    for key in keys:
        if left_ok[key].dtype != right_ok[key].dtype:
            left_ok[key] = left_ok[key].astype(str)
            right_ok[key] = right_ok[key].astype(str)
    left_ok["_row"] = left_ok.index
    joined = pd.merge_asof(
        left_ok.sort_values(left_time, kind="stable"),
        right_ok.sort_values(right_time, kind="stable"),
        by=keys or None, left_on=left_time, right_on=right_time, direction="backward",
    )
    return joined.set_index("_row")[values].reindex(left.index)


def _cum_asof(targets: pd.DataFrame, events: pd.DataFrame, keys: list[str], cols: list[str]) -> pd.DataFrame:
    data = events[keys + ["ready_at"] + cols].copy()
    data[cols] = data.groupby(keys, sort=False)[cols].cumsum()
    return _asof(targets, data, keys, "asof", "ready_at", cols).fillna(0.0)


def _ready_at_series(frame: pd.DataFrame) -> pd.Series:
    ready = _utc(frame["kickoff_utc"]) + _BUFFER
    for col in ("actual_end_at", "available_at", "label_available_at"):
        if col in frame:
            ts = _utc(frame[col])
            ready = ready.where(ts.isna(), pd.concat([ready, ts], axis=1).max(axis=1))
    return ready


def _opening_lookup(source: pd.DataFrame) -> pd.DataFrame:
    """基于 19:00 截点纯真实报价，按零 κ 无参数泊松构建主盘与派生盘查找表。"""
    empty_cols = [
        "match_id", "market_key", "recorded_at", "side_tag",
        "opening_line", "opening_eff", "opening_hk", "opening_water_skew", "price_origin",
        "source_quote_ids", "source_bookmaker", "odds_source", "bookmaker",
        "i1x2_home", "i1x2_draw", "i1x2_gap", "xm_hcap_cor", "xm_cor_goal", "xm_half_cor",
    ]
    if source.empty:
        out_empty = pd.DataFrame({c: pd.Series(dtype=object) for c in empty_cols})
        for num_c in ("opening_line", "opening_eff", "opening_hk", "opening_water_skew",
                      "i1x2_home", "i1x2_draw", "i1x2_gap", "xm_hcap_cor", "xm_cor_goal", "xm_half_cor"):
            out_empty[num_c] = pd.Series(dtype=float)
        return out_empty
    from dataprep.odds_expand import market_semantics

    odds = source[source["market_key"].ne("1x2")].copy()
    keys = ["match_id", "recorded_at", "src_line", "src_first", "src_second"]
    peer_rows = odds.loc[odds["market_key"].eq("asian_handicap_half") & odds["src_line"].between(0., .25), keys]
    identities = set(peer_rows.itertuples(index=False, name=None))
    candidates = odds.loc[odds["src_line"].lt(0) |
                          (odds["market_key"].eq("goal_line_half") & odds["src_line"].le(.25))]
    denied = [row.Index for row in candidates.itertuples() if market_semantics(
        row.market_key, row.src_line, peers=("asian_handicap_half",)
        if (row.match_id, row.recorded_at, row.src_line, row.src_first, row.src_second) in identities else ()
    )[0] == "INVALID"]
    # 派生和原始报价走同一尺寸的输入，避免坏数据进入反解或等效线。
    odds = odds.drop(index=denied)
    if odds.empty:
        out_empty = pd.DataFrame({c: pd.Series(dtype=object) for c in empty_cols})
        for num_c in ("opening_line", "opening_eff", "opening_hk", "opening_water_skew",
                      "i1x2_home", "i1x2_draw", "i1x2_gap", "xm_hcap_cor", "xm_cor_goal", "xm_half_cor"):
            out_empty[num_c] = pd.Series(dtype=float)
        return out_empty
    hcap = odds["market_key"].str.contains("asian")
    prob = odds["src_second"] / (odds["src_first"] + odds["src_second"])
    odds["eff"] = odds["src_line"].astype(float)

    eff_by_fid_mk: dict[tuple[int, str], float] = {}
    derived: list[tuple] = []
    for fid, group in odds.groupby("match_id", sort=False):
        by_market = group.set_index("market_key")
        quotes = dict(zip(by_market.index, by_market[["src_line", "src_first", "src_second"]].itertuples(index=False, name=None)))
        eff_lines = derive_market_eff_lines(quotes, include_half_corner=True)
        for mk, ev in eff_lines.items():
            eff_by_fid_mk[(int(fid), str(mk))] = float(ev)
        half_quote = None
        if "corner_asian" in quotes and "corner_asian_half" not in quotes:
            half_quote = estimate_half_corner_hcap(
                *quotes["corner_asian"], kappas={}, h_eff_override=eff_lines.get("corner_asian"),
                total_h1_mean=eff_lines.get("corner_line_half"),
            )
            if half_quote[0] is not None:
                quotes["corner_asian_half"] = (float(half_quote[0]), 1.0 + half_quote[1], 1.0 + half_quote[2])
        for key, (line, mu, over, under) in (derive_team_totals(quotes, include_half_corner=True, kappas={}) or {}).items():
            cat, period = key.split("_")[1:]
            sources = {"goal": ("goal_line", "asian_handicap"), "corner": ("corner_line", "corner_asian"),
                       "card": ("card_line", "card_asian")}[cat]
            markets = [f"{mk}_half" for mk in sources] if period == "h1" and cat == "goal" else list(sources)
            if period == "h1" and cat == "corner":
                markets.append("corner_line_half")
            stamp = by_market["recorded_at"].reindex(markets).max()
            p = de_vig_prob(1.0 + over, 1.0 + under)
            source_ids = [f"{int(fid)}:{m}:{pd.Timestamp(by_market.at[m, 'recorded_at']).isoformat()}"
                          for m in markets if m in by_market.index]
            derived.extend((
                (fid, key, stamp, "over", line, mu, over, p - 0.5, "model_derived", source_ids, ["Bet365"] * len(source_ids)),
                (fid, key, stamp, "under", line, mu, under, 0.5 - p, "model_derived", source_ids, ["Bet365"] * len(source_ids)),
            ))
        if "corner_asian" in quotes:
            line, home, away = (
                half_quote if half_quote is not None else estimate_half_corner_hcap(
                    *quotes["corner_asian"], kappas={}, h_eff_override=eff_lines.get("corner_asian"),
                    total_h1_mean=eff_lines.get("corner_line_half"),
                )
            )
            if line is not None:
                line = float(line)
                eff = eff_lines.get("corner_asian_half")
                if eff is None:
                    eff = effective_line(line, 1.0 + home, 1.0 + away, "corner_asian_half", kappas=V31_WATER_KAPPAS)
                p = de_vig_prob(1.0 + home, 1.0 + away)
                stamp = by_market.at["corner_asian", "recorded_at"]
                source_ids = [f"{int(fid)}:corner_asian:{pd.Timestamp(stamp).isoformat()}"]
                derived.extend((
                    (fid, "corner_asian_half", stamp, "home", line, eff, home, p - 0.5, "model_derived", source_ids, ["Bet365"]),
                    (fid, "corner_asian_half", stamp, "away", -line, -eff, away, 0.5 - p, "model_derived", source_ids, ["Bet365"]),
                ))

    odds["eff"] = [
        eff_by_fid_mk.get((int(fid), str(mk)), float(ln))
        for fid, mk, ln in zip(odds["match_id"], odds["market_key"], odds["src_line"])
    ]
    direct = []
    for side in (0, 1):
        mult = 1 if side == 0 else -1
        direct.append(odds[["match_id", "market_key", "recorded_at"]].assign(
            side_tag=np.where(hcap, ("home", "away")[side], ("over", "under")[side]),
            opening_line=np.where(hcap, mult, 1.0) * odds["src_line"],
            opening_eff=np.where(hcap, mult, 1.0) * odds["eff"],
            opening_hk=odds[["src_first", "src_second"][side]] - 1.0,
            opening_water_skew=mult * (prob - 0.5),
            price_origin="observed",
        ))
    direct_frame = pd.concat(direct, ignore_index=True)
    direct_frame["source_quote_ids"] = None
    direct_frame["source_bookmaker"] = None
    if derived:
        derived_frame = pd.DataFrame(derived, columns=[
            "match_id", "market_key", "recorded_at", "side_tag",
            "opening_line", "opening_eff", "opening_hk", "opening_water_skew", "price_origin",
            "source_quote_ids", "source_bookmaker",
        ])
        lookup = pd.concat((direct_frame, derived_frame), ignore_index=True)
    else:
        lookup = direct_frame
    lookup["odds_source"] = np.where(lookup["price_origin"].eq("model_derived"),
                                     "derived_from_fixture_odds_history", "fixture_odds_history")
    lookup["bookmaker"] = np.where(lookup["price_origin"].eq("observed"), "Bet365", None)

    one = source[source["market_key"].eq("1x2")].drop_duplicates("match_id").set_index("match_id")
    if not one.empty:
        inv = 1.0 / one[["src_first", "src_draw", "src_second"]]
        inv = inv.div(inv.sum(axis=1), axis=0)
        lookup["i1x2_home"] = lookup["match_id"].map(inv["src_first"]).fillna(0.44)
        lookup["i1x2_draw"] = lookup["match_id"].map(inv["src_draw"]).fillna(0.27)
        lookup["i1x2_gap"] = lookup["match_id"].map(inv["src_first"] - inv["src_second"]).fillna(0.15)
    else:
        lookup["i1x2_home"], lookup["i1x2_draw"], lookup["i1x2_gap"] = 0.44, 0.27, 0.15

    eff_piv = odds.pivot(index="match_id", columns="market_key", values="eff").reindex(
        columns=["corner_asian", "asian_handicap", "corner_line", "goal_line", "corner_line_half"]
    )
    lookup["xm_hcap_cor"] = lookup["match_id"].map(eff_piv["corner_asian"] - 2.0 * eff_piv["asian_handicap"]).fillna(0.0)
    lookup["xm_cor_goal"] = lookup["match_id"].map(eff_piv["corner_line"] / eff_piv["goal_line"].clip(lower=0.5)).fillna(3.8)
    lookup["xm_half_cor"] = lookup["match_id"].map(eff_piv["corner_line_half"] / eff_piv["corner_line"].clip(lower=1.0)).fillna(0.47)
    return lookup.reindex(columns=empty_cols)


def _opening_frame(frame: pd.DataFrame, opening_lookup: pd.DataFrame, result_values: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """用 19:00 查找表重定价全表盘口特征并按新盘口重算赛果。"""
    out = frame.merge(opening_lookup, on=["match_id", "market_key", "side_tag"], how="left", validate="many_to_one")
    out["opening_water_skew"] = pd.to_numeric(out["opening_water_skew"], errors="coerce").fillna(0.0)
    m = out["opening_line"].notna()
    real = out["pool_tag"].eq("Real_Asian") & ~out["market_key"].eq("corner_asian_half")
    derived = out["pool_tag"].eq("Derived_Star")
    coverage = {
        "real_asian_rows": int(real.sum()),
        "real_asian_opening_rows": int((real & m).sum()),
        "derived_rows": int(derived.sum()),
        "derived_opening_rows": int((derived & m).sum()),
        "opening_1x2_fixtures": int(out.loc[out["i1x2_home"].notna(), "match_id"].nunique()),
        "total_fixtures": int(out["match_id"].nunique()),
        "line_compared_rows": int(m.sum()),
        "same_line_rows": int(np.isclose(out.loc[m, "line"], out.loc[m, "opening_line"], atol=1e-9).sum()) if m.any() else 0,
        "same_line_pct": round(100.0 * float(np.isclose(out.loc[m, "line"], out.loc[m, "opening_line"], atol=1e-9).mean()), 2) if m.any() else 0.0,
        "opening_coverage_pct": round(100.0 * float(m.mean()), 2) if len(out) else 0.0,
    }
    out["opening_covered"] = m
    delta = out["opening_line"] - out["line"]
    hcap = out["kind"].eq("hcap")
    total = out["kind"].isin(("total", "team_total"))
    has_tgt_sharpe = "tgt_margin_sharpe" in out
    old_tgt_mean = _num(out, "tgt_margin_mean").copy()
    old_tgt_sharpe = _num(out, "tgt_margin_sharpe").copy() if has_tgt_sharpe else None
    old_line_adv = _num(out, "line_adv")
    if "hist_n" in out:
        has_history = _num(out, "hist_n").gt(0)
    else:
        margin_mean = _num(out, "margin_mean")
        has_history = (old_line_adv.notna() & old_line_adv.ne(0.0)) | (old_tgt_mean.notna() & old_tgt_mean.ne(0.0)) | (margin_mean.notna() & margin_mean.ne(0.0))
    direction = np.where(out["side_tag"].eq("under"), -1.0, 1.0)
    repriced_line_adv = np.where(hcap, old_line_adv + delta, np.where(total, old_line_adv - direction * delta, old_line_adv))
    out.loc[m, "line_adv"] = np.where(has_history[m], repriced_line_adv[m], 0.0)
    for col in ("tgt_margin_mean", "tgt_vs_hist_gap", "ev11_rate_edge", "ev11_r5_edge", "sos_edge_all"):
        if col in out:
            out.loc[m & hcap, col] += delta[m & hcap]
            out.loc[m & total, col] -= direction[m & total] * delta[m & total]
    if has_tgt_sharpe and old_tgt_sharpe is not None:
        denom = old_tgt_mean / old_tgt_sharpe.replace(0.0, np.nan)
        denom = denom.where(np.isfinite(denom) & (denom.abs() > 1e-9), 1.5)
        changed_target = m & (delta.abs() > 1e-12) & (hcap | total)
        out.loc[changed_target, "tgt_margin_sharpe"] = _num(out, "tgt_margin_mean").loc[changed_target] / denom[changed_target]
        unchanged_target = m & (delta.abs() <= 1e-12)
        out.loc[unchanged_target, "tgt_margin_sharpe"] = old_tgt_sharpe[unchanged_target]
    out.loc[m & hcap, "water_edge_eff"] += out.loc[m & hcap, "opening_eff"] - out.loc[m & hcap, "eff_line"]
    out.loc[m & total, "water_edge_eff"] += direction[m & total] * (out.loc[m & total, "eff_line"] - out.loc[m & total, "opening_eff"])
    sign = np.where(hcap, np.where(out["side_tag"].eq("home"), 1.0, -1.0),
                    np.where(out["side_tag"].isin(("over", "yes")), 1.0, -1.0))
    out.loc[m, "imp_1x2_h_prob"] = sign[m] * out.loc[m, "i1x2_home"]
    out.loc[m, "imp_1x2_d_prob"] = sign[m] * out.loc[m, "i1x2_draw"]
    out.loc[m, "imp_1x2_gap"] = sign[m] * out.loc[m, "i1x2_gap"]
    for col, src_col in (("xm_hcap_cor_dir", "xm_hcap_cor"), ("xm_cor_to_goal", "xm_cor_goal"), ("xm_half_cor_ratio", "xm_half_cor")):
        if col in out and src_col in out:
            out.loc[m, col] = sign[m] * out.loc[m, src_col]
    out.loc[m, "line"] = out.loc[m, "opening_line"]
    frac = (_num(out.loc[m], "line") - np.floor(_num(out.loc[m], "line"))).abs()
    out.loc[m, "is_int_line"] = frac.lt(1e-6).astype(int)
    out.loc[m, "is_quarter_line"] = ((frac - 0.25).abs().lt(1e-6) | (frac - 0.75).abs().lt(1e-6)).astype(int)
    out.loc[m, "eff_line"] = out.loc[m, "opening_eff"]
    out.loc[m, "hk_odds"] = out.loc[m, "opening_hk"]
    out["mkt_water_skew"] = out["opening_water_skew"]

    out = out.merge(result_values, on="match_id", how="left", validate="many_to_one")
    num = {col: pd.to_numeric(out[col], errors="coerce").to_numpy(float) for col in result_values.columns if col != "match_id"}
    mk = out["market_key"].astype(str)
    is_hcap = out["kind"].eq("hcap").to_numpy()
    is_total = out["kind"].eq("total").to_numpy()
    hcap_map = {"asian_handicap": ("hg", "ag"), "asian_handicap_half": ("hg_h1", "ag_h1"),
                "corner_asian": ("hc", "ac"), "corner_asian_half": ("hc_h1", "ac_h1"), "card_asian": ("hec", "aec")}
    total_map = {"goal_line": ("hg", "ag"), "goal_line_half": ("hg_h1", "ag_h1"),
                 "corner_line": ("hc", "ac"), "corner_line_half": ("hc_h1", "ac_h1"), "card_line": ("hec", "aec")}
    team_map = {"home_goal_ft": "hg", "away_goal_ft": "ag", "home_goal_h1": "hg_h1", "away_goal_h1": "ag_h1",
                "home_corner_ft": "hc", "away_corner_ft": "ac", "home_corner_h1": "hc_h1", "away_corner_h1": "ac_h1",
                "home_card_ft": "hec", "away_card_ft": "aec"}
    value = np.full(len(out), np.nan, dtype=float)
    for k, (hc_col, ac_col) in hcap_map.items():
        mask = is_hcap & mk.eq(k).to_numpy()
        if mask.any():
            diff = num[hc_col][mask] - num[ac_col][mask]
            value[mask] = np.where(out["side_tag"].eq("home").to_numpy()[mask], diff, -diff)
    for k, (hc_col, ac_col) in total_map.items():
        mask = is_total & mk.eq(k).to_numpy()
        if mask.any():
            value[mask] = num[hc_col][mask] + num[ac_col][mask]
    for k, col_name in team_map.items():
        mask = (~is_hcap) & (~is_total) & mk.eq(k).to_numpy()
        if mask.any():
            value[mask] = num[col_name][mask]
    settlement_line = np.where(is_hcap, -out["line"].to_numpy(float), out["line"].to_numpy(float))
    side_sign = np.where(out["side_tag"].eq("under"), -1.0, 1.0)
    units = _settle_units(value, settlement_line, side_sign, out["is_star"].astype(bool).to_numpy())
    if out["kind"].eq("btts").any():
        btts_mask = out["kind"].eq("btts").to_numpy()
        both = (num["hg"] >= 1) & (num["ag"] >= 1)
        valid_btts = btts_mask & np.isfinite(num["hg"]) & np.isfinite(num["ag"])
        units[valid_btts] = np.where(both[valid_btts] == out["side_tag"].eq("yes").to_numpy()[valid_btts], 1.0, -1.0)
    out.loc[m & np.isfinite(units), "unit"] = units[m & np.isfinite(units)]
    out["exec_hk"] = pd.to_numeric(out["opening_hk"], errors="coerce").fillna(out["hk_odds"])
    out["_opening_hk"] = pd.to_numeric(out["opening_hk"], errors="coerce")
    out["opp_hk_odds"] = _paired_hk_odds(out, keys=("pair_id",))
    drop_cols = [
        "opening_line", "opening_hk", "opening_eff", "opening_water_skew",
        "i1x2_home", "i1x2_draw", "i1x2_gap", "xm_hcap_cor", "xm_cor_goal", "xm_half_cor",
        *result_values.columns.drop("match_id"),
    ]
    return out.drop(columns=drop_cols, errors="ignore"), coverage


def _expand_opening_candidates(frame: pd.DataFrame, opening_lookup: pd.DataFrame) -> pd.DataFrame:
    """把终盘底表遗漏、但 19:00 有真实报价的候选键补回 Early 机会池。"""
    current = frame[KEY[:3]].drop_duplicates()
    missing = opening_lookup[KEY[:3]].drop_duplicates().merge(current, on=KEY[:3], how="left", indicator=True)
    missing = missing.loc[missing["_merge"].eq("left_only"), KEY[:3]]
    if missing.empty:
        return frame
    rows = []
    by_fixture = {int(fid): part for fid, part in frame.groupby("match_id", sort=False)}
    market_rows = frame.drop_duplicates(["market_key", "side_tag"]).set_index(["market_key", "side_tag"])
    for key in missing.itertuples(index=False, name=None):
        fid, market_key, side_tag = int(key[0]), str(key[1]), str(key[2])
        fixture = by_fixture.get(fid)
        exemplar = market_rows.loc[(market_key, side_tag)] if (market_key, side_tag) in market_rows.index else None
        if fixture is None or exemplar is None:
            continue
        template = fixture.loc[fixture["side_tag"].eq(side_tag) & fixture["mcat"].eq(exemplar["mcat"]) & fixture["kind"].eq(exemplar["kind"])]
        if template.empty:
            template = fixture.loc[fixture["mcat"].eq(exemplar["mcat"]) & fixture["kind"].eq(exemplar["kind"])]
        if template.empty:
            template = fixture
        row = template.iloc[0].copy()
        # 模板继承目标比赛的特征状态；市场定义沿用同键历史行，避免用终盘是否存在筛掉早盘报价。
        row["market_key"] = market_key
        for col in ("market", "mcat", "kind", "pool_tag", "is_half", "is_star"):
            if col in exemplar.index:
                row[col] = exemplar[col]
        row["side_tag"] = side_tag
        row["pair_id"] = f"{fid}_{market_key}_early1900"
        rows.append(row)
    if not rows:
        return frame
    added = pd.DataFrame(rows).reindex(columns=frame.columns)
    added["_opening_candidate_added"] = True
    base = frame.copy()
    base["_opening_candidate_added"] = False
    return pd.concat([base, added], ignore_index=True)


def _market_actuals(rows: pd.DataFrame, results: pd.DataFrame, fixture_key: str = "match_id", venue=None) -> np.ndarray:
    ids = rows[fixture_key]
    hcap, team, home_tt, sign = _directions(rows)
    half = _num(rows, "is_half", 0.0).eq(1)
    goal = rows["mcat"].eq("goal")
    corner = rows["mcat"].eq("corner")
    home, away = [
        np.select(
            [goal & half, goal, corner & half, corner, rows["mcat"].eq("card")],
            [ids.map(results[f"{side}{key}"]) for key in ("g_h1", "g", "c_h1", "c", "ec")],
            default=np.nan,
        )
        for side in ("h", "a")
    ]
    own_home = home_tt if venue is None else venue
    raw = np.where(
        hcap,
        (home - away) * np.where(venue, 1.0, -1.0) if venue is not None else (home - away) * sign,
        np.where(team, np.where(own_home, home, away), home + away),
    )
    both = rows["kind"].eq("btts") & np.isfinite(home) & np.isfinite(away)
    return np.where(both, (home >= 1.0) & (away >= 1.0), raw)


def _opening_labels(out: pd.DataFrame, results: pd.DataFrame) -> None:
    covered = out["opening_covered"]
    hcap, _, _, sign = _directions(out)
    line = _num(out, "line")
    hk = _num(out, "hk_odds")
    actual = _market_actuals(out, results)
    unit = _settle_units(actual, np.where(hcap, -line, line), np.where(hcap, 1.0, sign), out["is_star"].astype(bool).to_numpy())
    units = pd.Series(unit, index=out.index).where(covered)
    shiftable = covered & ~out["is_star"].astype(bool) & (hcap | out["kind"].eq("total"))
    shiftable &= hcap | out["side_tag"].eq("under") | line.ge(0.50)
    shift_line = line + np.where(hcap, 0.25, -0.25 * sign)
    kappa = pd.Series([V31_WATER_KAPPAS.get(str(m), 2.5) for m in out["market_key"]], index=out.index).clip(lower=0.8)
    p = (1.0 / ((1.0 + hk) * 1.055)).clip(0.08, 0.90)
    shift_hk = (1.0 / ((p + 0.25 / kappa).clip(0.08, 0.92) * 1.055) - 1.0).clip(lower=0.05).round(3)
    shift_unit = _settle_units(actual, np.where(hcap, -shift_line, shift_line), np.where(hcap, 1.0, sign), np.zeros(len(out), dtype=bool))
    out["shift_line"] = shift_line.where(shiftable)
    out["shift_hk"] = shift_hk.where(shiftable)
    for prefix, values in (("", units), ("shift_", pd.Series(shift_unit, index=out.index).where(shiftable))):
        out[f"{prefix}unit"] = values
        out[f"{prefix}outcome"] = values.map(_OUTCOMES)
        out[f"{prefix}y_win"] = values.gt(0.0).where(values.notna()).astype(float)
        out[f"{prefix}y_unb"] = values.ge(0.0).where(values.notna()).astype(float)
        out[f"{prefix}y_push"] = values.eq(0.0).where(values.notna()).astype(float)


def _target_history(out: pd.DataFrame, changed: pd.Series, matches: pd.DataFrame, teams: dict, results: pd.DataFrame) -> None:
    rows = out.loc[changed & out["kind"].isin(("hcap", "total", "team_total")),
                   ["match_id", "market_key", "mcat", "side_tag", "line", "kind", "is_half"]].copy()
    if rows.empty:
        return
    team_keys = pd.DataFrame(teams.values(), index=list(teams), columns=["home", "away"])
    fixture = matches.set_index("match_id")[["league", "season", "kickoff_utc", "cutoff_1900_utc"]].join(team_keys)
    ready = _utc(fixture["kickoff_utc"]) + _BUFFER
    rows = rows.join(fixture, on="match_id").reset_index(names="row_id")
    _, team_total, home_tt, _ = _directions(rows)
    is_total = rows["kind"].eq("total")
    home_focus = np.where(team_total, home_tt, rows["side_tag"].eq("home"))
    eligible = fixture.loc[fixture.index.intersection(results.dropna(how="all").index)]
    past = pd.concat([
        eligible[["league", "season"]].assign(team=eligible[venue], venue_home=venue == "home")
        for venue in ("home", "away")
    ]).reset_index(names="past_id")
    past["ready_at"] = past["past_id"].map(ready)
    look = pd.concat([
        rows.loc[home_focus | is_total].assign(team=rows["home"]),
        rows.loc[~home_focus | is_total].assign(team=rows["away"]),
    ], ignore_index=True)
    look = look.dropna(subset=["team"]).merge(past.dropna(subset=["team"]), on=["league", "season", "team"])
    look = look.loc[look["ready_at"].le(look["cutoff_1900_utc"])]
    look = look.drop_duplicates(["row_id", "past_id"]).sort_values(["ready_at", "past_id"], kind="stable")
    total_history = look["kind"].eq("total")
    tail = look.loc[total_history].groupby("row_id", sort=False).tail(15)
    look = pd.concat([look.loc[~total_history], tail], ignore_index=True)
    values = _market_actuals(look, results, "past_id", look["venue_home"])
    sign = np.where(look["side_tag"].eq("under"), -1.0, 1.0)
    is_hcap = look["kind"].eq("hcap")
    line = _num(look, "line")
    settle_line = np.where(is_hcap, -line, line)
    look["margin"] = (values - settle_line) * sign
    look["unit"] = _settle_units(values, np.rint(settle_line * 4.0) / 4.0, sign, np.zeros(len(look), dtype=bool))
    hist = look.groupby("row_id").agg(n=("unit", "count"), unit=("unit", "sum"), avg=("margin", "mean"), std=("margin", "std"))
    hist = hist.reindex(rows["row_id"])
    out.loc[hist.index, "tgt_unit_mean"] = (hist["unit"] / (hist["n"] + 4.0)).fillna(0.0)
    out.loc[hist.index, "tgt_margin_mean"] = hist["avg"].fillna(0.0)
    std = hist["std"] * np.sqrt((hist["n"] - 1.0) / hist["n"])
    if "tgt_margin_sharpe" in out:
        out.loc[hist.index, "tgt_margin_sharpe"] = hist["avg"].fillna(0.0) / (std.fillna(0.0) + 0.5)
    if "margin_mean" in out:
        out.loc[hist.index, "tgt_vs_hist_gap"] = hist["avg"].fillna(0.0) - _num(out, "margin_mean").loc[hist.index]


def _legacy_rates(spine: pd.DataFrame, targets: pd.DataFrame, old_metrics: dict[int, dict]) -> pd.DataFrame:
    old = pd.DataFrame.from_dict(old_metrics, orient="index")
    columns = [f"{venue}_{cat}" for venue in ("home", "away") for cat in _CATS]
    if old.empty:
        return pd.DataFrame({key: [_CATS[key.split("_", 1)[1]]] * len(targets) for key in columns}, index=targets.index)
    old = old[old["has_ev11"].gt(0.5)].reset_index(names="fixture_id")
    hist = spine.merge(old, on="fixture_id")
    hist["ready_at"] = _ready_at_series(hist)
    parts = []
    for short, field in (("h", "norm_home"), ("a", "norm_away")):
        part = hist[["league", "season", "ready_at", field]].rename(columns={field: "team"})
        part = part.assign(**{cat: hist[f"{short}_{stat}90"] for cat, stat in zip(_CATS, ("g", "c", "k"))}, n=1.0)
        parts.append(part)
    hist = pd.concat(parts, ignore_index=True).sort_values("ready_at", kind="stable").reset_index(drop=True)
    groups = ["league", "season", "team"]
    cat_list = list(_CATS)
    rolling_cols = [f"{cat}_sum15" for cat in cat_list]
    # 使用原生 GroupBy.rolling 替代逐组 Python lambda transform，数值完全等价。
    rolled = hist.groupby(groups, sort=False)[cat_list].rolling(15, min_periods=1).sum()
    hist[rolling_cols] = rolled.droplevel([0, 1, 2]).reindex(hist.index).to_numpy()
    hist["n15"] = hist.groupby(groups, sort=False).cumcount().add(1).clip(upper=15)
    rolling_cols.append("n15")
    prior = hist.groupby(groups, sort=False).tail(15).copy()
    prior["season_start"] = pd.to_numeric(prior["season"].astype(str).str.slice(0, 4), errors="coerce") + 1
    target = targets.rename(columns={"cutoff_1900_utc": "asof"}).copy()
    target["asof"] = _utc(target["asof"])
    result = pd.DataFrame(index=targets.index)
    for venue, key in (("home", "norm_home"), ("away", "norm_away")):
        ask = target.rename(columns={key: "team"})
        team = _asof(ask, hist, groups, "asof", "ready_at", rolling_cols)
        rate = team[[f"{cat}_sum15" for cat in _CATS]].set_axis(_CATS, axis=1).div(team["n15"].replace(0.0, np.nan), axis=0)
        ask = ask.assign(season_start=pd.to_numeric(ask["season"].astype(str).str.slice(0, 4), errors="coerce"))
        prev = _cum_asof(ask, prior, ["league", "season_start", "team"], [*_CATS, "n"])
        prev = prev[list(_CATS)].div(prev["n"].replace(0.0, np.nan), axis=0)
        rate = rate.combine_first(prev).fillna(_CATS)
        result[[f"{venue}_{name}" for name in _CATS]] = rate.to_numpy()
    return result


def _sos_team_means(spine: pd.DataFrame, old_metrics: dict[int, dict], targets: pd.DataFrame, category: str, actuals=None) -> pd.DataFrame:
    actual_col = {"goal": ("home_goals", "away_goals"), "corner": ("home_corners", "away_corners"),
                  "card": ("home_yellows", "away_yellows")}[category]
    default = _CATS[category]
    matches = spine.loc[spine["status"].eq("finished")].copy()
    matches["ready_at"] = _ready_at_series(matches)
    old = pd.DataFrame.from_dict(old_metrics, orient="index")
    old.index.name = "fixture_id"
    team_games: dict[tuple[str, str, str], list[tuple[pd.Timestamp, str, float]]] = {}
    conceded: dict[tuple[str, str, str], list[tuple[pd.Timestamp, float]]] = {}
    metric_name = {"goal": "g90", "corner": "c90", "card": "k90"}[category]
    for game in matches.itertuples(index=False):
        home_value, away_value = getattr(game, actual_col[0]), getattr(game, actual_col[1])
        if category == "card" and actuals is not None and game.fixture_id in actuals.index:
            card_row = actuals.loc[game.fixture_id]
            home_value, away_value = card_row.get("hec"), card_row.get("aec")
        for team, opponent, raw, against in ((game.norm_home, game.norm_away, "h_", away_value),
                                             (game.norm_away, game.norm_home, "a_", home_value)):
            tkey = (game.league, game.season, team)
            conceded.setdefault(tkey, []).append((game.ready_at, against))
            metrics = old.loc[game.fixture_id] if game.fixture_id in old.index else None
            if metrics is not None and metrics.get("has_ev11", 0.0) > 0.5:
                value = metrics.get(raw + metric_name)
                if pd.notna(value):
                    team_games.setdefault(tkey, []).append((game.ready_at, opponent, float(value)))

    def packed(items):
        items.sort(key=lambda item: item[0])
        times = np.array([item[0].value for item in items], dtype=np.int64)
        values = np.array([item[-1] for item in items], dtype=float)
        return times, values, np.r_[0.0, np.cumsum(np.nan_to_num(values))], np.r_[0, np.cumsum(np.isfinite(values))]

    game_index = {key: packed(items) for key, items in team_games.items()}
    concede_index = {key: packed(items) for key, items in conceded.items()}
    rows = []
    for target in targets.itertuples(index=False):
        cutoff = pd.to_datetime(target.cutoff_1900_utc, utc=True, errors="coerce")
        cut_ns = cutoff.value if pd.notna(cutoff) else np.iinfo(np.int64).min

        def team_mean(team):
            key = (target.league, target.season, team)
            if key not in game_index:
                return default
            times, _, _, _ = game_index[key]
            count = int(np.searchsorted(times, cut_ns, side="right"))
            if not count:
                return default
            adjusted = []
            for _, opponent, raw in team_games[key][max(0, count - 15):count]:
                opp_key = (target.league, target.season, opponent)
                if opp_key not in concede_index:
                    opponent_mean = default
                else:
                    opp_times, _, sums, valid_counts = concede_index[opp_key]
                    n = int(np.searchsorted(opp_times, cut_ns, side="right"))
                    valid_n = int(valid_counts[n])
                    opponent_mean = float(sums[n] / valid_n) if valid_n else default
                adjusted.append(raw - opponent_mean + default)
            return float(np.mean(adjusted)) if adjusted else default

        rows.append((target.fixture_id, team_mean(target.norm_home), team_mean(target.norm_away)))
    return pd.DataFrame(rows, columns=["fixture_id", "sos_home", "sos_away"]).set_index("fixture_id")


def _repair_asof(out: pd.DataFrame, base: pd.DataFrame, matches: pd.DataFrame, spine: pd.DataFrame, main_db: Path, actuals=None) -> pd.Series:
    """对 19:00 截点与开球之间存在滞后完赛影响的场次，严格按 cutoff_1900_utc 回放历史状态。"""
    spine_ready = _ready_at_series(spine)
    finished = spine.loc[spine["status"].eq("finished"), ["league"]].assign(ready_at=spine_ready.loc[spine["status"].eq("finished")])
    finished["last_ready"] = finished["ready_at"]
    covered = matches[matches["match_id"].isin(out.loc[out["opening_covered"], "match_id"])]
    ask = covered.assign(kickoff=_utc(covered["kickoff_utc"]))
    previous = _utc(_asof(ask, finished, ["league"], "kickoff", "ready_at", ["last_ready"])["last_ready"])
    affected_mask = previous.gt(ask["cutoff_1900_utc"])
    # 杯赛与非五大完赛也会改变赛程负荷；用全赛事事实触发重放，成熟时间按 kickoff + 150 分钟。
    with closing(open_readonly_db(main_db)) as conn:
        all_finished_kickoffs = [row[0] for row in conn.execute(
            "SELECT kickoff_utc FROM fixtures WHERE lower(status)='finished' AND kickoff_utc IS NOT NULL"
        )]
    all_ready_ns = np.sort((_utc(pd.Series(all_finished_kickoffs)).dropna() + _BUFFER).astype("int64").to_numpy())
    if len(all_ready_ns):
        cutoff_ns = _utc(ask["cutoff_1900_utc"]).astype("int64").to_numpy()
        kickoff_ns = _utc(ask["kickoff_utc"]).astype("int64").to_numpy()
        before = np.searchsorted(all_ready_ns, cutoff_ns, side="right")
        by_kickoff = np.searchsorted(all_ready_ns, kickoff_ns, side="right")
        valid_cutoff = _utc(ask["cutoff_1900_utc"]).notna().to_numpy()
        affected_mask |= pd.Series((by_kickoff > before) & valid_cutoff, index=ask.index)
    ids = ask.loc[affected_mask, "match_id"]
    if ids.empty:
        return ids
    targets = spine.loc[spine["fixture_id"].isin(ids), ["fixture_id", "league", "season", "kickoff_utc", "norm_home", "norm_away"]].copy()
    targets["cutoff_1900_utc"] = targets["fixture_id"].map(ask.set_index("match_id")["cutoff_1900_utc"])
    replay = spine.assign(decision_as_of_utc=spine["fixture_id"].map(targets.set_index("fixture_id")["cutoff_1900_utc"]))
    state = build_multi_season_state(replay, db_path=main_db).set_index("fixture_id")
    ref = compute_match_referee_features(replay, db_path=main_db).set_index("fixture_id")
    ev_metrics = _read_ev11_metrics(spine, main_db)
    rates = _legacy_rates(spine, targets, ev_metrics).set_axis(targets["fixture_id"])
    sos_means = {cat: _sos_team_means(spine, ev_metrics, targets, cat, actuals) for cat in _CATS}
    mask = out["match_id"].isin(ids) & out["opening_covered"]
    part = out.loc[mask]
    st = part[["match_id"]].join(state, on="match_id")
    rf = part[["match_id"]].join(ref, on="match_id")
    ev = part[["match_id"]].join(rates, on="match_id")
    hcap, team, home_tt, sign = _directions(part)
    is_half_arr = part["is_half"].astype(bool).to_numpy()
    line = _num(part, "line").to_numpy(float)
    team_dir = sign * np.where(team & ~home_tt, -1.0, 1.0)
    ref_cards = rf["ref_eff_cards_bayes"].fillna(4.0)
    home, away = [np.select([part["mcat"].eq(cat) for cat in _CATS], [ev[f"{venue}_{cat}"] for cat in _CATS]) for venue in ("home", "away")]
    columns = {}
    # 19:00 因果重放不仅更新积分/裁判/SOS，也要覆盖被 150 分钟后成熟比赛污染的 EV11 与赛程列。
    rate_edge = np.zeros(len(part), dtype=float)
    rate_r5 = np.zeros(len(part), dtype=float)
    for cat, default in _CATS.items():
        selected = part["mcat"].eq(cat).to_numpy()
        rate_h = ev[f"home_{cat}"].to_numpy(float)
        rate_a = ev[f"away_{cat}"].to_numpy(float)
        factor = np.where(is_half_arr, 0.45, 1.0)
        if hcap.to_numpy().any():
            raw = (rate_h - rate_a) * factor
            rate_edge[selected & hcap.to_numpy()] = (raw + line)[selected & hcap.to_numpy()]
            # _legacy_rates 为 15 场滚动均值；R5 使用相同成熟边界下最近 5 场逐队均值。
        total_mask = selected & part["kind"].eq("total").to_numpy()
        team_mask = selected & team.to_numpy()
        sign = np.where(part["side_tag"].isin(("over", "yes", "home")).to_numpy(), 1.0, -1.0)
        total_raw = (rate_h + rate_a) * factor
        rate_edge[total_mask] = sign[total_mask] * (total_raw[total_mask] - line[total_mask])
        is_home_team = part["market_key"].str.startswith("home_").to_numpy()
        team_raw = np.where(is_home_team, rate_h, rate_a) * factor
        rate_edge[team_mask] = sign[team_mask] * (team_raw[team_mask] - 2.4)
    # 重算最近五场团队进攻均值；仅采用 ready_at <= 19:00 的已完赛记录。
    # 按队预排序，避免对每个目标逐次扫描整张赛程表。
    ev_history: dict[tuple[str, str, str, str], list[tuple[int, float]]] = {}
    schedule_history: dict[str, list[tuple[int, int]]] = {}
    finished_rows = spine.loc[spine["status"].eq("finished")]
    for row in finished_rows.itertuples(index=True):
        ready_ns = int(spine_ready.loc[row.Index].value)
        kick_ns = int(_utc(pd.Series([row.kickoff_utc])).iloc[0].value)
        metric = ev_metrics.get(int(row.fixture_id), {})
        if metric.get("has_ev11", 0.0) <= 0.5:
            continue
        for team_name, prefix in ((row.norm_home, "h_"), (row.norm_away, "a_")):
            if pd.notna(team_name):
                for cat, suffix in (("goal", "g90"), ("corner", "c90"), ("card", "k90")):
                    value = metric.get(prefix + suffix)
                    if value is not None and np.isfinite(value):
                        ev_history.setdefault((str(row.league), str(row.season), str(team_name), cat), []).append((ready_ns, float(value)))
    # 赛程负荷沿用全赛事事实：杯赛与非五大比赛也会影响休息天数和 7/14 日负荷。
    with closing(open_readonly_db(main_db)) as conn:
        schedule_rows = conn.execute(
            "SELECT kickoff_utc, status, home_team, away_team FROM fixtures WHERE lower(status)='finished' AND kickoff_utc IS NOT NULL"
        ).fetchall()
    for kickoff_value, _status, home_raw, away_raw in schedule_rows:
        kickoff = _utc(pd.Series([kickoff_value])).iloc[0]
        if pd.isna(kickoff):
            continue
        ready_ns, kick_ns = int((kickoff + _BUFFER).value), int(kickoff.value)
        for raw_team in (home_raw, away_raw):
            if raw_team:
                team_name = translate_name(str(raw_team)) or str(raw_team)
                schedule_history.setdefault(str(team_name), []).append((ready_ns, kick_ns))
    for items in schedule_history.values():
        items.sort(key=lambda item: item[0])
    for items in ev_history.values():
        items.sort(key=lambda item: item[0])
    schedule_index = {team_name: (np.array([item[0] for item in items], dtype=np.int64), np.array([item[1] for item in items], dtype=np.int64)) for team_name, items in schedule_history.items()}
    r5_by_fixture = {}
    schedule_by_fixture = {}
    for target in targets.itertuples(index=False):
        cutoff_ns = int(pd.Timestamp(target.cutoff_1900_utc).value)
        for cat in _CATS:
            side_values = []
            for team_name in (target.norm_home, target.norm_away):
                items = ev_history.get((str(target.league), str(target.season), str(team_name), cat), [])
                end = int(np.searchsorted([item[0] for item in items], cutoff_ns, side="right"))
                recent = [item[1] for item in items[max(0, end - 5):end]]
                side_values.append(float(np.mean(recent)) if recent else _CATS[cat])
            r5_by_fixture[(int(target.fixture_id), cat)] = (side_values[0], side_values[1])
        schedule_values = []
        for team_name in (target.norm_home, target.norm_away):
            ready, all_kickoffs = schedule_index.get(str(team_name), (np.array([], dtype=np.int64), np.array([], dtype=np.int64)))
            end = int(np.searchsorted(ready, cutoff_ns, side="right"))
            kickoffs = all_kickoffs[:end]
            target_ns = int(pd.Timestamp(target.kickoff_utc).value)
            if len(kickoffs):
                days = (target_ns - kickoffs) / 86_400_000_000_000.0
                schedule_values.append((min(14.0, float(days.min())), float((days <= 7.5).sum()), float((days <= 14.5).sum())))
            else:
                schedule_values.append((7.0, 0.0, 0.0))
        schedule_by_fixture[int(target.fixture_id)] = tuple(schedule_values)
    for cat in _CATS:
        selected = part["mcat"].eq(cat).to_numpy()
        r5_h = np.array([r5_by_fixture.get((int(fid), cat), (_CATS[cat], _CATS[cat]))[0] for fid in part["match_id"]])
        r5_a = np.array([r5_by_fixture.get((int(fid), cat), (_CATS[cat], _CATS[cat]))[1] for fid in part["match_id"]])
        factor = np.where(is_half_arr, 0.45, 1.0)
        r5_raw = np.where(hcap, (r5_h - r5_a) * factor + line,
                          np.where(team, np.where(part["market_key"].str.startswith("home_").to_numpy(), r5_h, r5_a) * factor - 2.4,
                                   (r5_h + r5_a) * factor - line))
        r5_sign = np.where(hcap, 1.0, np.where(part["side_tag"].isin(("over", "yes", "home")).to_numpy(), 1.0, -1.0))
        rate_r5[selected] = (r5_raw * r5_sign)[selected]
    columns["ev11_rate_edge"] = rate_edge
    columns["ev11_r5_edge"] = rate_r5

    schedule_edge = {"rest_days_dir": np.zeros(len(part)), "games_7d_dir": np.zeros(len(part)), "games_14d_dir": np.zeros(len(part))}
    home_values = np.array([schedule_by_fixture.get(int(fid), ((7.0, 0.0, 0.0), (7.0, 0.0, 0.0)))[0] for fid in part["match_id"]])
    away_values = np.array([schedule_by_fixture.get(int(fid), ((7.0, 0.0, 0.0), (7.0, 0.0, 0.0)))[1] for fid in part["match_id"]])
    side_sign = np.where(part["side_tag"].isin(("home", "over", "yes")).to_numpy(), 1.0, -1.0)
    home_sign = np.where(hcap, side_sign, np.where(team & ~home_tt, -side_sign, side_sign))
    away_sign = np.where(hcap, -side_sign, np.where(team & ~home_tt, side_sign, side_sign))
    for col, pos in (("rest_days_dir", 0), ("games_7d_dir", 1), ("games_14d_dir", 2)):
        schedule_edge[col] = home_sign * home_values[:, pos] + away_sign * away_values[:, pos]
    columns.update(schedule_edge)
    columns.update({
        "pts_gap_dir": team_dir * (st["home_pts"] - st["away_pts"]),
        "rank_diff_dir": team_dir * st["rank_diff"].fillna(0.0),
        "relegation_pressure_dir": team_dir * (st["home_gap_rel"].abs() - st["away_gap_rel"].abs()),
        "euro_race_dir": team_dir * (st["home_gap_euro"].abs() - st["away_gap_euro"].abs()),
        "xg_edge_all": _project(part, st["home_slow_xg"], st["away_slow_xg"]),
        "xg_edge_r5": _project(part, st["home_fast_r5_xg"], st["away_fast_r5_xg"]),
        "luck_overperf": _project(part, st["home_slow_xg"] - home, st["away_slow_xg"] - away),
        "ref_cards_bayes": sign * ref_cards,
        "ref_cards_r5": sign * rf["ref_cards_r5"].fillna(ref_cards),
        "ref_cards_r10": sign * rf["ref_cards_r10"].fillna(ref_cards),
        "ref_cards_std": sign * rf["ref_cards_std"].fillna(1.8),
        "ref_red_rate": sign * rf["ref_red_rate"].fillna(0.12),
        "ref_home_bias_dir": team_dir * rf["ref_home_card_bias"].fillna(0.0),
        "ref_fouls_bayes": sign * rf["ref_fouls_bayes"].fillna(23.0),
        "card_ref_inter": np.where(part["mcat"].eq("card"), sign * (ref_cards - 4.0), 0.0),
        "card_clash_edge": np.where(part["mcat"].eq("card"), sign * (home + away - 4.0) * ref_cards / 4.0, 0.0),
    })
    cat_values = np.zeros(len(part), dtype=float)
    for cat, values in sos_means.items():
        default = _CATS[cat]
        sos_h = part["match_id"].map(values["sos_home"]).fillna(default).to_numpy(float)
        sos_a = part["match_id"].map(values["sos_away"]).fillna(default).to_numpy(float)
        selected = part["mcat"].eq(cat).to_numpy()
        hr_h_raw = _num(part, f"home_h1_ratio_{cat}", 0.45).fillna(0.45).to_numpy(float)
        hr_a_raw = _num(part, f"away_h1_ratio_{cat}", 0.45).fillna(0.45).to_numpy(float)
        hr_h = np.where(is_half_arr, hr_h_raw, 1.0)
        hr_a = np.where(is_half_arr, hr_a_raw, 1.0)
        half_scale = np.where(is_half_arr, 0.5 * (hr_h_raw + hr_a_raw), 1.0)
        total_sos = np.where(
            hcap,
            sign * (sos_h * hr_h - sos_a * hr_a) + line,
            sign * np.where(
                team,
                np.where(home_tt, sos_h * hr_h, sos_a * hr_a) - line,
                (sos_h * hr_h + sos_a * hr_a) - np.where(part["kind"].eq("total"), line, 2.4 * half_scale),
            ),
        )
        cat_values[selected] = total_sos[selected]
    columns["sos_edge_all"] = cat_values
    if "ref_mkt_unit" in out:
        refs = ref["referee_norm"].replace("", np.nan)
        available = spine_ready.where(spine["status"].eq("finished"))
        available.index = spine["fixture_id"]
        keep = ~base["is_star"].astype(bool) & base["side_tag"].isin(("home", "over", "yes")) & base["unit"].notna()
        past = base.loc[keep, ["match_id", "mcat", "kind", "unit"]].copy()
        past = past.assign(referee=past["match_id"].map(refs), ready_at=past["match_id"].map(available), n=1.0)
        past = past.dropna(subset=["referee", "ready_at"]).sort_values("ready_at", kind="stable")
        current = part.assign(referee=part["match_id"].map(refs), asof=part["cutoff_1900_utc"])
        ref_hist = _cum_asof(current, past, ["referee", "mcat", "kind"], ["unit", "n"])
        columns["ref_mkt_unit"] = sign * ref_hist["unit"] / (ref_hist["n"] + 8.0)
    for col, values in columns.items():
        if col in out:
            out.loc[mask, col] = values
    return ids


def _save_frame(frame: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def build_early1900_dataset(
    base_dataset: Path | pd.DataFrame = DEFAULT_BASE,
    early_out: Path | None = DEFAULT_EARLY,
    main_db: Path = DEFAULT_MAIN_DB,
    *,
    spine: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """生成严格无前视泄漏的早盘 19:00 重定价底表（零终盘让角回填）。"""
    set_process_priority_windows(True)
    started = time.perf_counter()
    print("[1/5] 读取终盘基座并计算北京时间 19:00 截点...", flush=True)
    base = base_dataset.copy() if isinstance(base_dataset, pd.DataFrame) else pd.read_parquet(base_dataset)
    base = base.reset_index(drop=True)
    base["cutoff_1900_utc"] = _cutoffs_1900(base)
    matches = base[["match_id", "kickoff_utc", "league", "season", "cutoff_1900_utc"]].drop_duplicates("match_id")
    ids = matches["match_id"].astype("int64").tolist()

    print(f"[2/5] 从 fixture_odds_history 只读提取 <=19:00 Bet365 历史报价 (场次={len(ids):,})...", flush=True)
    with closing(open_readonly_db(Path(main_db))) as conn:
        conn.row_factory = sqlite3.Row
        source = _opening_source(conn, matches)
    # 严禁从 base 回填缺失 corner_asian：无 19:00 真实报价的场次严格留空，不伪造时间戳。
    teams, actuals = _load_match_teams_and_actuals(Path(main_db), ids, dict(zip(matches["match_id"], matches["league"])))
    lookup = _opening_lookup(source)
    base = _expand_opening_candidates(base, lookup)
    actual = pd.DataFrame.from_dict(actuals, orient="index").reindex(columns=_ACTUAL_COLS).rename_axis("match_id").astype(float)
    if actual.empty:
        actual.index = pd.Index([], dtype="int64", name="match_id")

    print(f"[3/5] 零 κ 双泊松重定价全表并重算对侧港水 (耗时 {time.perf_counter() - started:.1f}s)...", flush=True)
    prices = base[["match_id", "market_key", "side_tag"]].merge(
        lookup[["match_id", "market_key", "side_tag", "recorded_at"]], on=KEY[:3], how="left", validate="many_to_one",
    )["recorded_at"]
    needed = ("line_adv", "tgt_margin_mean", "tgt_vs_hist_gap", "ev11_rate_edge", "water_edge_eff", "unit",
              "imp_1x2_h_prob", "imp_1x2_d_prob", "imp_1x2_gap")
    for col in needed:
        if col not in base:
            base[col] = 0.0
    out, coverage = _opening_frame(base, lookup.drop(columns="recorded_at"), actual.reset_index())
    meta = lookup.set_index(["match_id", "market_key", "side_tag"])
    out_keys = pd.MultiIndex.from_frame(out[["match_id", "market_key", "side_tag"]])
    for column in ("price_origin", "source_quote_ids", "source_bookmaker"):
        if column in meta:
            out[column] = meta[column].reindex(out_keys).to_numpy()
    out["odds_source"] = np.where(out["price_origin"].eq("model_derived"),
                                  "derived_from_fixture_odds_history", "fixture_odds_history")
    out["bookmaker"] = out["price_origin"].map({"observed": "Bet365", "model_derived": None})
    out["quote_bookmaker"] = out["bookmaker"]
    out["decision_as_of_utc"] = out["cutoff_1900_utc"]
    covered = out["opening_covered"]

    print(f"[4/5] 按 19:00 截点修复滞后完赛状态与目标历史 (耗时 {time.perf_counter() - started:.1f}s)...", flush=True)
    before = time.perf_counter()
    if spine is None:
        spine = build_match_spine(db_path=Path(main_db), leagues=BIG5_LEAGUES)
    affected = _repair_asof(out, base, matches, spine, Path(main_db), actual) if len(spine) else pd.Series(dtype="int64")
    added_candidate = out.get("_opening_candidate_added", pd.Series(False, index=out.index)).fillna(False).astype(bool)
    changed = covered & (~np.isclose(base["line"].astype(float), out["line"].astype(float), atol=1e-12) | out["match_id"].isin(affected) | added_candidate)
    _target_history(out, changed, matches, teams, actual)
    asof_seconds = time.perf_counter() - before
    _opening_labels(out, actual)

    # 未覆盖 19:00 报价的行彻底清空盘口与收益字段，杜绝终盘混入早盘。
    for col in ("line", "eff_line", "hk_odds", "exec_hk", "opp_hk_odds", "_opening_hk", *needed):
        if col in out:
            out[col] = out[col].where(covered)
    for col, src_col in (("cur_line", "line"), ("hk", "hk_odds")):
        if col in out:
            out[col] = out[src_col]
    qt = _utc(prices).where(covered)
    for col in ("quote_time", "odds_collected_at"):
        if col in out:
            out[col] = qt
    out["quote_time"] = qt
    # 强不变量校验：任何已覆盖行的 quote_time 绝不允许晚于 cutoff_1900_utc。
    if covered.any():
        bad_ts = out.loc[covered, "quote_time"].gt(out.loc[covered, "cutoff_1900_utc"])
        if bool(bad_ts.any()):
            raise RuntimeError(f"检测到 {int(bad_ts.sum())} 行早盘报价晚于 19:00 截点，已中止落盘！")
    for col in ("price_origin", "source_quote_ids", "source_bookmaker", "bookmaker", "quote_bookmaker", "odds_source"):
        if col in out:
            out[col] = out[col].where(covered)
    out["quote_timing"] = np.where(covered, "early_1900", None)
    out["snapshot_id"] = None
    for col in ("open_bm_spread", "open_line_shift_abs"):
        if col in out:
            out[col] = 0.0
    out = out.drop(columns="_opening_candidate_added", errors="ignore")
    if "option" in out and {"home_team", "away_team"}.issubset(out.columns):
        hcap = out["kind"].eq("hcap")
        ln_str = out["line"].round(4).astype(str).str.replace(r"\.?0+$", "", regex=True)
        ln_str = ln_str.mask(out["line"].eq(0.0), "0")
        ln_str = ln_str.mask(hcap & out["line"].gt(0.0), "+" + ln_str)
        hcap_opt = pd.Series(np.where(out["side_tag"].eq("home"), out["home_team"], out["away_team"]), index=out.index) + out["market"].astype(str)
        tot_opt = out["market"].astype(str) + np.where(out["side_tag"].eq("over"), "大", "小")
        out["option"] = (pd.Series(np.where(hcap, hcap_opt, tot_opt), index=out.index) + " " + ln_str).where(covered)

    if early_out is not None:
        early_out = Path(early_out)
        _save_frame(out, early_out)
        coverage.update(
            rows=len(out),
            covered_rows=int(covered.sum()),
            fixtures=len(matches),
            covered_fixtures=int(out.loc[covered, "match_id"].nunique()),
            pre_1900_kickoff=int((matches["cutoff_1900_utc"].isna() & _utc(matches["kickoff_utc"]).notna()).sum()),
            corner_asian_fallback_fixtures=0,
            asof_affected_fixtures=len(affected),
            asof_seconds=round(asof_seconds, 3),
            elapsed_seconds=round(time.perf_counter() - started, 3),
        )
        early_out.with_suffix(".coverage.json").write_text(
            json.dumps(coverage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8-sig"
        )
        print(
            f"[5/5] 无泄漏早盘底表构建完成：{early_out.name} "
            f"(覆盖 {coverage['covered_rows']:,}/{coverage['rows']:,} 行, "
            f"{coverage['covered_fixtures']:,}/{coverage['fixtures']:,} 场, "
            f"corner_asian_fallback=0, 总耗时 {coverage['elapsed_seconds']}s)",
            flush=True,
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dataset", type=Path, default=DEFAULT_BASE, help="终盘输入底表路径")
    parser.add_argument("--early-out", type=Path, default=DEFAULT_EARLY, help="无泄漏早盘输出路径")
    parser.add_argument("--main-db", type=Path, default=DEFAULT_MAIN_DB, help="只读主库路径")
    args = parser.parse_args(argv)
    if args.base_dataset.resolve() == args.early_out.resolve():
        parser.error("输入底表与输出早盘路径不能相同")
    build_early1900_dataset(args.base_dataset, args.early_out, args.main_db)
    from scripts.generate_data_catalog import safe_update_data_catalog
    safe_update_data_catalog()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

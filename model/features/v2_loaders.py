"""V2 底表构建器的只读解析、加载与指纹工具。"""
from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from core.common import BIG5_LEAGUES, FIVEDOLLAR_LEAGUES, normalize_season
from core.common import decode_json as _fast_loads
from core.common import text_id_batches as _id_batches
from core.settlement import LABELS, SCORE_UNIT
from dataprep.events import _extract_11v11_metrics, _match_11v11, _py_mean, _py_nanmean
from model.features.match_spine import open_readonly_db, _parse_duplicate_api_ids
from model.core.cache_store import compute_files_fingerprint
from model.core.cache_store import file_sha256 as _file_sha256

_ROOT = Path(__file__).resolve().parents[2]
FIFA_CSV = _ROOT / "output" / "分析基础" / "球队FIFA国脚损耗.csv"
WIN_SET = {"全赢", "半赢"}
UNB_SET = {"全赢", "半赢", "走盘"}

def _py_std(values) -> float:
    """总体标准差（ddof=0），与 np.std 默认定义一致。"""
    if not values:
        return float("nan")
    avg = _py_mean(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / len(values))

def _sf(v: object) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None

TARGET_STATS = ("tgt_margin_mean", "tgt_margin_sharpe", "tgt_unit_mean", "tgt_vs_hist_gap")


def recent_total_history(home, away):
    """双队已入桶的大小盘按比赛身份去重，再按开球/ID 取最近 15 场。"""
    return sorted({r[5]: r for r in (*home, *away)}.values(), key=lambda r: (r[4], r[5]))[-15:]


def target_market_stats(history, kind, side, line, *, hist_mean=None, fallback_unit=0.0, settle_btts=False):
    """已有合法历史桶 → 当前盘口重结算；总体标准差和 n+4 与原底表相同。"""
    sign = 1.0 if side == "over" else -1.0
    if hist_mean is None:
        hist_mean = _py_mean([r[2] + r[1] if kind == "hcap" else sign * (r[2] - r[1])
                              for r in history]) if history else 0.0
    margins = [r[2] + line if kind == "hcap" else sign * (r[2] - line) for r in history]
    avg = float(_py_mean(margins)) if margins else 0.0
    std = float(_py_std(margins)) if margins else 1.0
    unit = fallback_unit
    if history and (kind != "btts" or settle_btts):
        # 原训练底表和赛前旧入口的 BTTS 回退不同；不改变现役，两侧 ALL20 完全相同。
        q = round(line * 4.0) / 4.0
        units = [SCORE_UNIT[_quarter_settle(r[2], -q if kind == "hcap" else q,
                                           "over" if kind == "hcap" or side == "over" else "under")]
                 for r in history]
        unit = sum(units) / (len(units) + 4.0)
    return dict(zip(TARGET_STATS, (avg, avg / (std + 0.5), unit, avg - hist_mean)))


def fifa_window_row(row, end_dt):
    """保留 CSV 原始时间戳；旧入口不因历史 CSV 缺时间列被改变。"""
    keys = ("FIFA窗口征召人数", "FIFA窗口主力出场人数", "FIFA窗口跨洲出场人数", "FIFA窗口国脚累计分钟")
    measures = [_sf(row.get(k)) for k in (*keys, "FIFA窗口出场人数", "FIFA窗口主力累计分钟")]
    values = [v or 0.0 for v in measures[:4]]
    # 仅实际出场类负荷要求最晚出场 UTC；纯征召 0 出场（callups>0, apps=0, mins=0）天然无出场时间。
    return dict(end_dt=end_dt, **dict(zip(("callups", "starters", "longhaul", "mins"), values)),
                latest_appearance_utc=row.get("最晚国脚出场UTC"),
                valid_load=all(v is not None and v >= 0 for v in measures),
                has_load=any(v is not None and v > 0 for v in measures[1:]))


def _strict_utc(value):
    try:
        ts = pd.Timestamp(value)
        if pd.isna(ts) or ts.tzinfo is None:
            raise ValueError
        return ts.tz_convert("UTC")
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"无效带时区时间戳：{value!r}") from exc


def fifa_window_features(windows, kickoff_dt, decision_cutoff_utc=None, *, season_window_ends=()):
    """开球决定窗口归属，截点决定负荷是否可用，两者不可互换。"""
    cutoff = _strict_utc(decision_cutoff_utc) if decision_cutoff_utc is not None else None
    def active(end):
        if end.tzinfo is None and kickoff_dt.tzinfo:
            end = end.replace(tzinfo=kickoff_dt.tzinfo)
        return 0.5 <= (kickoff_dt - end).total_seconds() / 86400.0 <= 14.0

    for w in windows:
        if not active(w["end_dt"]):
            continue
        values = (w["callups"], w["starters"], w["longhaul"], w["mins"] / 1000.0)
        if cutoff is not None:
            if not w.get("valid_load", True):
                raise ValueError("FIFA 窗口负荷字段缺失或非法")
            raw = w.get("latest_appearance_utc")
            if raw is None or (isinstance(raw, str) and not raw.strip()):
                if w.get("has_load", any(values[1:])):
                    raise ValueError("FIFA 窗口有负荷但缺最晚国脚出场UTC")
            elif _strict_utc(raw) + timedelta(minutes=150) > cutoff:
                raise ValueError("FIFA 窗口负荷尚未成熟")
        return values
    if cutoff is not None and any(active(end) for end in season_window_ends):
        raise ValueError("FIFA 已知活跃窗口缺球队记录，不能当作零负荷")
    return (0.0, 0.0, 0.0, 0.0)


EARLY_GUARDED_COLUMNS = ("fifa_callups_dir", "fifa_starters_dir", "fifa_longhaul_dir", "fifa_mins_dir",
                         "new_coach_w5_dir", "continuity_w_dir")


def coach_projection(home, away, h_sign, a_sign):
    """只消费相关队侧：单队盘口不能被另一队的 UNKNOWN 污染。"""
    return (h_sign * home if h_sign else 0.0) + (a_sign * away if a_sign else 0.0)


def select_active_coach_asof(tenures, cutoff_date):
    """日期精度不能证明上任当天可用。最新合法起点的不同教练冲突返回 UNKNOWN。"""
    day = date.fromisoformat(str(cutoff_date)[:10])
    active = set()
    for cid, _, start, end in tenures:
        if str(cid or "").strip().casefold() in ("", "none", "nan") or not start:
            continue
        start_day = date.fromisoformat(str(start)[:10])
        end_day = date.fromisoformat(str(end)[:10]) if end else date.max
        if start_day < day <= end_day:
            active.add((start_day, cid))
    if not active:
        return None
    latest = max(s for s, _ in active)
    ids = {cid for s, cid in active if s == latest}
    return ids.pop() if len(ids) == 1 else None


def coach_cutoff_day(kickoff, decision_cutoff_utc, league):
    # TM 任期是联赛当地日期，不能拿 UTC 或北京时间跨日误认新帅。
    zones = {"英超": "Europe/London", "西甲": "Europe/Madrid", "法甲": "Europe/Paris",
             "意甲": "Europe/Rome", "德甲": "Europe/Berlin"}
    day = _strict_utc(decision_cutoff_utc).tz_convert(zones[league]).date()
    return min(_strict_utc(kickoff).tz_convert(zones[league]).date(), day)


def load_settlement_events(cur, fids):
    """与训练底表相同：fixture_events 缺失时回退 5Dollar source_raw 和重复别名 ID。"""
    alias_by_canon: dict[int, list[int]] = defaultdict(list)
    all_event_fids = set(fids)
    has_match_links = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='match_links'").fetchone()
    if has_match_links:
        ml_cols = {r[1] for r in cur.execute("PRAGMA table_info(match_links)").fetchall()}
        if {"api_id", "duplicate_api_ids"} <= ml_cols:
            for api_id, dup_raw in cur.execute("SELECT api_id, duplicate_api_ids FROM match_links WHERE duplicate_api_ids IS NOT NULL"):
                if api_id is None or not str(api_id).strip().isdigit():
                    continue
                canon = int(str(api_id).strip())
                if canon not in fids:
                    continue
                for alias in _parse_duplicate_api_ids(dup_raw):
                    if alias.isdigit():
                        aid_int = int(alias)
                        alias_by_canon[canon].append(aid_int)
                        all_event_fids.add(aid_int)

    events_map: dict[int, list[dict]] = {}
    for ids in _id_batches(all_event_fids):
        marks = ",".join("?" for _ in ids)
        for table in ("fixture_events", "web_odds_5d"):
            try:
                for fid, ej in cur.execute(f"SELECT fixture_id, events_json FROM {table} WHERE fixture_id IN ({marks}) AND events_json IS NOT NULL", ids):
                    if int(fid) in events_map:
                        continue
                    try:
                        arr = _fast_loads(ej)
                        if isinstance(arr, list) and arr:
                            events_map[int(fid)] = arr
                    except (TypeError, ValueError):
                        pass
            except Exception:
                continue
    has_source_raw = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='source_raw'").fetchone()
    missing_event_ids = all_event_fids - set(events_map)
    if has_source_raw:
        for ids in _id_batches(missing_event_ids):
            marks = ",".join("?" for _ in ids)
            for fid, payload in cur.execute(
                f"SELECT source_id, payload FROM source_raw WHERE source='5Dollar' AND source_id IN ({marks})", ids
            ):
                try:
                    arr = (_fast_loads(payload).get("data") or {}).get("events")
                    if isinstance(arr, list) and arr:
                        events_map[int(fid)] = arr
                except (TypeError, ValueError, AttributeError):
                    continue
    for canon, aliases in alias_by_canon.items():
        if canon not in events_map:
            for aid_int in aliases:
                if aid_int in events_map:
                    events_map[canon] = events_map[aid_int]
                    break
    return events_map


def _select_tm_market_value(values: list[tuple[str, float]], season: str) -> float:
    """按赛季上限选最近身价；同赛季重复采集时保留该季最高报价。"""
    try:
        target_year = int(str(normalize_season(season))[:4])
    except (TypeError, ValueError):
        return 1e6
    eligible = [(int(ssn), float(value)) for ssn, value in values if int(ssn) <= target_year]
    return max(eligible, key=lambda item: item[0])[1] if eligible else 1e6

def _select_titan_quote(rows: list[tuple[str, float, float, float]]) -> tuple[float, float, float, str, float] | None:
    """只留 Bet365/Crown 报价，并在两者同时存在时优先 Bet365。"""
    eligible = [row for row in rows if str(row[0]).startswith("36") or str(row[0]).casefold().startswith("crow")]
    if not eligible:
        return None
    bookmaker, line, home, away = min(eligible, key=lambda row: 0 if str(row[0]).startswith("36") else 1)
    return float(line), float(home), float(away), str(bookmaker), float(str(bookmaker).casefold().startswith("crow"))

def _quarter_settle(value: float, line: float, side: str) -> str:
    """按四分之一档整数比较结算，等价于 settle_theoretical 对 0.25 线的处理。"""
    value4, line4 = round(float(value) * 4), round(float(line) * 4)
    thresholds = (line4 - 1, line4 + 1) if line4 % 4 in (1, 3) else (line4,)
    points = [
        (1 if value4 > t else -1 if value4 < t else 0)
        if side == "over" else
        (1 if value4 < t else -1 if value4 > t else 0)
        for t in thresholds
    ]
    return LABELS[sum(points) / len(points)]

def _bayes(hits: float, n: int, prior_p: float, prior_k: float) -> float:
    return (hits + prior_p * prior_k) / (n + prior_k)

def _ewm_unit(seq: list[str], half_life: float = 4.0) -> float:
    if not seq:
        return 0.0
    lam = math.log(2.0) / max(1.0, half_life)
    w_sum = v_sum = 0.0
    n = len(seq)
    for i, r in enumerate(seq):
        w = math.exp(-lam * (n - 1 - i))
        w_sum += w
        v_sum += w * SCORE_UNIT.get(r, 0.0)
    return v_sum / (w_sum + 2.0)

def _parse_iso_dt(s: str | None) -> datetime | None:
    if not s:
        return None
    txt = str(s).strip().replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(txt)
    except ValueError:
        try:
            return datetime.strptime(txt[:10], "%Y-%m-%d")
        except ValueError:
            return None

def _norm_form_str(f: str | None) -> str:
    if not f:
        return ""
    return "-".join(ch for ch in str(f).strip() if ch.isdigit())

def _form_profile(f: str) -> tuple[float, float]:
    """返回 (阵型防线人数, 阵型进攻人数)；未知返回 (4.0, 2.0)。"""
    parts = [int(x) for x in f.split("-") if x.isdigit()]
    if len(parts) >= 2:
        return float(parts[0]), float(parts[-1])
    return 4.0, 2.0

def _merge_espn_lineup_entry(existing: dict | None, fallback: dict) -> dict:
    """用回退源按字段补齐阵型、显式门将及缺失球员统计，不覆盖完整源已有数据。"""
    if existing is None:
        return fallback
    merged: dict = {}
    for side in ("home", "away"):
        cur_side = dict(existing[side])
        fb_side = fallback[side]
        if not cur_side.get("formation") and fb_side.get("formation"):
            cur_side["formation"] = fb_side["formation"]
        if not cur_side.get("_explicit_gk") and fb_side.get("_explicit_gk"):
            cur_side["gk"] = fb_side["gk"]
            cur_side["_explicit_gk"] = True
        p_stats = dict(cur_side.get("p_stats") or {})
        for aid, vals in (fb_side.get("p_stats") or {}).items():
            if aid not in p_stats:
                p_stats[aid] = vals
        cur_side["p_stats"] = p_stats
        merged[side] = cur_side
    return merged


def _load_espn_lineups(cur, target_eids: set[str]) -> dict[str, dict]:
    """优先从完整的 source_raw 读取 ESPN 首发与统计，再用 context_raw 补齐缺失场次与字段。"""
    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    out: dict[str, dict] = {}
    for ids in _id_batches(target_eids):
        marks = ",".join("?" for _ in ids)
        if "source_raw" in tables:
            for sid, pstr in cur.execute(
                f"SELECT source_id, payload FROM source_raw WHERE source='ESPN' AND source_id IN ({marks})", ids
            ):
                try:
                    payload = _fast_loads(pstr)
                except (TypeError, ValueError):
                    continue
                eid = str((payload.get("event") or {}).get("id") or sid)
                if isinstance(payload.get("summary"), dict):
                    _parse_espn_summary_obj(eid, payload["summary"], out)
        if "context_raw" in tables:
            for mid, pstr in cur.execute(
                f"SELECT match_id, payload FROM context_raw WHERE source='ESPN' AND kind='summary' AND match_id IN ({marks})", ids
            ):
                try:
                    fb_box: dict[str, dict] = {}
                    _parse_espn_summary_obj(str(mid), _fast_loads(pstr), fb_box)
                    if str(mid) in fb_box:
                        out[str(mid)] = _merge_espn_lineup_entry(out.get(str(mid)), fb_box[str(mid)])
                except (TypeError, ValueError):
                    continue
    return out

def _fixture_ids_i64(values: pd.Series) -> pd.Series:
    """统一 fixture ID 列为 int64，保留超过 32 位的合法赛事键。"""
    return pd.to_numeric(values, errors="raise").astype("int64")

def _db_stat_fingerprint(db_path: Path | str) -> tuple:
    """用主库及 SQLite WAL 的文件状态识别完全未变的只读增量调用。"""
    path = Path(db_path)
    # SQLite WAL 在 checkpoint 前承载最新提交；主库与 WAL 都必须纳入状态判断。
    generation = []
    for candidate in (path, Path(f"{path}-wal")):
        try:
            stat = candidate.stat()
        except FileNotFoundError:
            # SQLite 可在两次刷新之间关闭并移除 WAL。
            continue
        generation.append((str(candidate), stat.st_size, stat.st_mtime_ns))
    return tuple(generation)

def _reference_dependency_fingerprint(db_path: Path | str, *, root=None, fifa_csv=None) -> dict:
    """缓存 FIFA/映射参考文件及全赛事辅助表状态，任一变化都使增量缓存失效。"""
    root = Path(root) if root is not None else _ROOT
    fifa_csv = Path(fifa_csv) if fifa_csv is not None else FIFA_CSV
    reference_files = sorted((root / "data" / "reference").glob("*"))
    reference_files += sorted((root / "output" / "分析基础").glob("*.csv"))
    if fifa_csv not in reference_files:
        reference_files.append(fifa_csv)
    tables = ("fixtures", "player_links", "tm_player_absences_history", "tm_coach_tenures", "tm_clubs",
              "tm_player_roster", "tm_player_history_sync", "fixture_odds", "fixture_odds_multi",
              "web_odds_5d", "fixture_events", "titan_corner_odds", "lineup_snapshots",
              "context_raw", "source_raw")
    table_state = {}
    with open_readonly_db(db_path) as conn:
        for table in tables:
            exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
            if not exists:
                table_state[table] = "missing"
                continue
            columns = [row[1] for row in conn.execute(f"PRAGMA table_info({table})")]
            time_columns = [name for name in ("updated_at", "updated_at_utc", "collected_at", "fetched_at",
                                                "kickoff_utc", "created_at") if name in columns]
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            latest = [conn.execute(f"SELECT MAX({name}) FROM {table}").fetchone()[0] for name in time_columns]
            table_state[table] = {"columns": columns, "rows": int(count), "latest": latest}
    return {"files": compute_files_fingerprint(reference_files), "tables": table_state}


def _existing_table_columns(cur, table: str) -> set[str]:
    """只对明确存在的 SQLite 表读取列清单；表名仅由本模块固定表名传入。"""
    exists = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
    return {row[1] for row in cur.execute(f"PRAGMA table_info({table})")} if exists else set()

def _valid_generation(out_path: Path, ckpt_file: Path, ckpt_dir: Path, reference_fp: dict) -> bool:
    """增量读取前校验 Parquet 与滚动检查点属于同一代且内容哈希完好。"""
    manifest_path = ckpt_dir / "generation_manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return (
            manifest.get("schema_ver") == 1
            and manifest.get("reference_fp") == reference_fp
            and Path(manifest["parquet_path"]).resolve() == out_path.resolve()
            and Path(manifest["ckpt_path"]).resolve() == ckpt_file.resolve()
            and manifest.get("parquet_sha256") == _file_sha256(out_path)
            and manifest.get("ckpt_sha256") == _file_sha256(ckpt_file)
            and bool(manifest.get("generation_id"))
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False

def _write_generation_manifest(out_path: Path, ckpt_file: Path, ckpt_dir: Path, reference_fp: dict) -> None:
    """原子记录两个产物的共同 generation_id 与实际哈希。"""
    generation_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{os.urandom(3).hex()}"
    manifest = {
        "schema_ver": 1, "generation_id": generation_id,
        "parquet_path": str(out_path.resolve()), "parquet_sha256": _file_sha256(out_path),
        "ckpt_path": str(ckpt_file.resolve()), "ckpt_sha256": _file_sha256(ckpt_file),
        "reference_fp": reference_fp,
    }
    path = ckpt_dir / "generation_manifest.json"
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
    os.replace(tmp, path)

def _match_signatures(cur, spine: pd.DataFrame) -> dict[int, str]:
    """对每场的赛果、盘口、事件、名单与裁判输入签名，检测同 ID 历史修订。"""
    fields = [c for c in spine.columns if not c.startswith("_")]
    records = {int(row.fixture_id): {c: getattr(row, c) for c in fields} for row in spine.itertuples(index=False)}
    sources: dict[int, dict[str, list]] = {fid: defaultdict(list) for fid in records}

    def add_by_id(sql: str, values, table_key: str):
        for ids in _id_batches(values):
            marks = ",".join("?" for _ in ids)
            for key, *rest in cur.execute(sql.format(marks), ids):
                try:
                    lookup = int(key)
                except (TypeError, ValueError):
                    continue
                if lookup in records:
                    sources[lookup][table_key].append(rest)

    fids = records.keys()
    add_by_id("SELECT fixture_id, raw_json FROM fixtures WHERE fixture_id IN ({})", fids, "fixture")
    add_by_id("SELECT fixture_id, bet365_json FROM fixture_odds WHERE fixture_id IN ({})", fids, "fixture_odds")
    add_by_id("SELECT fixture_id, odds_json FROM fixture_odds_multi WHERE fixture_id IN ({})", fids, "multi_odds")
    for table in ("fixture_events", "web_odds_5d"):
        columns = _existing_table_columns(cur, table)
        if not columns:
            continue
        signature_cols = [name for name in ("bet365_json", "estimated_half_json", "events_json", "score_json", "espn_id")
                          if name in columns] if table == "web_odds_5d" else ["events_json"]
        if table == "web_odds_5d" and not ({"bet365_json", "events_json"} & columns):
            raise ValueError("web_odds_5d 存在，但缺少 bet365_json 和 events_json")
        if table == "fixture_events" and "events_json" not in columns:
            raise ValueError("fixture_events 存在，但缺少 events_json")
        select_cols = ", ".join(("fixture_id", *signature_cols))
        add_by_id(f"SELECT {select_cols} FROM {table} WHERE fixture_id IN ({{}})", fids, table)

    lineup_cols = _existing_table_columns(cur, "lineup_snapshots")
    if lineup_cols:
        signature_cols = [name for name in ("source", "league", "collected_at", "payload") if name in lineup_cols]
        if "fixture_id" not in lineup_cols:
            raise ValueError("lineup_snapshots 存在，但缺少 fixture_id")
        for ids in _id_batches(fids):
            marks = ",".join("?" for _ in ids)
            selected = ", ".join(("fixture_id", *signature_cols))
            for row in cur.execute(f"SELECT {selected} FROM lineup_snapshots WHERE fixture_id IN ({marks})", ids):
                sources[int(row[0])]["lineup_snapshots"].append(tuple(row[1:]))
    titan_cols = _existing_table_columns(cur, "titan_corner_odds")
    if titan_cols and "fivedollar_id" in titan_cols:
        # 开盘与收盘列都纳入输入签名，改动任一时点的 Titan 报价都会使缓存失效。
        titan_signature_cols = [
            name for name in (
                "bookmaker", "corner_ah_open_line", "corner_ah_open_h", "corner_ah_open_a",
                "corner_ah_close_line", "corner_ah_close_h", "corner_ah_close_a",
            ) if name in titan_cols
        ]
        selected = ", ".join(("fivedollar_id", *titan_signature_cols))
        add_by_id(f"SELECT {selected} FROM titan_corner_odds WHERE fivedollar_id IN ({{}})", fids, "titan")

    context_to_fids: dict[str, list[int]] = defaultdict(list)
    raw_match_to_fids: dict[str, list[int]] = defaultdict(list)
    pitch_to_fids: dict[str, list[int]] = defaultdict(list)
    for fid, rec in records.items():
        raw_match_to_fids[str(fid)].append(fid)
        pitch_id = rec.get("pitch_id")
        if pitch_id is not None and str(pitch_id):
            pitch_to_fids[str(pitch_id)].append(fid)
        for value in (rec.get("espn_event_id"), rec.get("pitch_id")):
            if value is not None and str(value):
                context_to_fids[str(value)].append(fid)
        espn_id = rec.get("espn_event_id")
        if espn_id is not None and str(espn_id):
            raw_match_to_fids[str(espn_id)].append(fid)
            raw_match_to_fids[f"ESPN-{espn_id}"].append(fid)
    context_ids = set(context_to_fids)
    # 先按源/类型过滤以利用 (source, kind, match_id) 索引，再按原表 rowid 恢复旧扫描顺序。
    context_rows = []
    if context_ids and _existing_table_columns(cur, "context_raw"):
        context_pairs = cur.execute("SELECT DISTINCT source, kind FROM context_raw").fetchall()
    else:
        context_pairs = []
    if context_pairs:
        for ids in _id_batches(context_ids):
            marks = ",".join("?" for _ in ids)
            for src, kind in context_pairs:
                context_rows.extend(cur.execute(
                    f"SELECT rowid, match_id, source, kind, payload FROM context_raw "
                    f"WHERE source=? AND kind=? AND match_id IN ({marks})",
                    (src, kind, *ids),
                ).fetchall())
    source_cols = _existing_table_columns(cur, "source_raw")
    if source_cols:
        if not {"source_id", "payload"}.issubset(source_cols):
            raise ValueError("source_raw 存在，但缺少 source_id 或 payload")
        if context_ids:
            for ids in _id_batches(context_ids):
                marks = ",".join("?" for _ in ids)
                source_filter = " AND source='ESPN'" if "source" in source_cols else ""
                for sid, payload in cur.execute(
                    f"SELECT source_id, payload FROM source_raw WHERE source_id IN ({marks}){source_filter}", ids
                ):
                    for fid in context_to_fids.get(str(sid), ()):
                        sources[fid]["source_raw"].append((payload,))
        # 只匹配原来的十进制赛事键；保留每场来源条目的 SQL 返回顺序和签名字节。
        fixture_by_text = {str(fid): fid for fid in fids}
        for ids in _id_batches(fixture_by_text):
            marks = ",".join("?" for _ in ids)
            source_filter = " AND (source IS NULL OR source!='ESPN')" if "source" in source_cols else ""
            for sid, payload in cur.execute(
                f"SELECT source_id, payload FROM source_raw WHERE source_id IN ({marks}){source_filter}", ids
            ):
                fid = fixture_by_text.get(str(sid))
                if fid is not None:
                    sources[fid]["source_raw_5d"].append((payload,))

    pitch_cols = _existing_table_columns(cur, "pitch_raw")
    if pitch_cols:
        required = {"match_id", "pitch_id", "payload"}
        if required.issubset(pitch_cols):
            signature_cols = [name for name in ("match_id", "pitch_id", "kind", "payload") if name in pitch_cols]
            keys = set(raw_match_to_fids) | set(pitch_to_fids)
            for ids in _id_batches(keys):
                marks = ",".join("?" for _ in ids)
                selected = ", ".join(signature_cols)
                for row in cur.execute(
                    f"SELECT {selected} FROM pitch_raw WHERE match_id IN ({marks}) OR pitch_id IN ({marks})",
                    (*ids, *ids),
                ):
                    raw_match_id = str(row[signature_cols.index("match_id")])
                    pitch_id = str(row[signature_cols.index("pitch_id")])
                    for fid in set(raw_match_to_fids.get(raw_match_id, ())) | set(pitch_to_fids.get(pitch_id, ())):
                        sources[fid]["pitch_raw"].append(tuple(row))
    for _, mid, src, kind, payload in sorted(context_rows, key=lambda row: row[0]):
        for fid in context_to_fids.get(str(mid), ()):
            sources[fid]["context_raw"].append((src, kind, payload))
    result = {}
    for fid, rec in records.items():
        raw = json.dumps([rec, sources[fid]], ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))
        result[fid] = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return result

def _plan_incremental(spine: pd.DataFrame, old_signatures: dict[int, str], current_signatures: dict[int, str], old_meta: dict[int, dict], snapshots: dict[str, dict]) -> dict:
    """区分无变化、末尾追加、可恢复赛季回滚及必须全量重算四种边界。"""
    old_ids, current_ids = set(old_signatures), set(current_signatures)
    new_ids, deleted_ids = current_ids - old_ids, old_ids - current_ids
    changed_ids = {fid for fid in old_ids & current_ids if old_signatures[fid] != current_signatures[fid]}
    if not (new_ids or deleted_ids or changed_ids):
        return {"action": "noop", "new_ids": set()}
    order = {int(fid): idx for idx, fid in enumerate(spine["fixture_id"].tolist())}
    if not deleted_ids and not changed_ids and old_ids.issubset(order):
        last_old = max((order[fid] for fid in old_ids), default=-1)
        if all(order[fid] > last_old for fid in new_ids):
            return {"action": "append", "new_ids": new_ids}
    impacted = {str(spine.loc[spine["fixture_id"] == fid, "season_norm"].iloc[0]) for fid in new_ids | changed_ids if (spine["fixture_id"] == fid).any()}
    impacted.update(str(old_meta[fid]["season_norm"]) for fid in deleted_ids | changed_ids if fid in old_meta)
    season_order = {str(row.season_norm): str(row.kickoff_utc) for row in spine.drop_duplicates("season_norm", keep="first").itertuples()}
    season = min(impacted, key=lambda item: season_order.get(item, "9999")) if impacted else ""
    first_season = str(spine.iloc[0]["season_norm"]) if not spine.empty else ""
    snapshot = snapshots.get(season)
    first_kickoff = season_order.get(season, "")
    if season and season != first_season and snapshot and snapshot.get("start_kickoff") and first_kickoff >= str(snapshot["start_kickoff"]):
        return {"action": "rollback", "season": season, "kickoff": str(snapshot["start_kickoff"])}
    return {"action": "full", "season": season}

def _parse_espn_summary_obj(eid: str, d: dict, out: dict[str, dict]) -> None:
    rosters = d.get("rosters") or []
    if not rosters:
        return
    comps = ((d.get("header") or {}).get("competitions") or [{}])[0].get("competitors") or []
    ha_by_tid: dict[str, str] = {}
    form_by_ha: dict[str, str] = {}
    for c in comps:
        ha = c.get("homeAway")
        tid = str((c.get("team") or {}).get("id") or c.get("id") or "")
        if ha in ("home", "away"):
            if tid:
                ha_by_tid[tid] = ha
            if c.get("formation"):
                form_by_ha[ha] = _norm_form_str(c.get("formation"))

    info: dict = {}
    for idx, rb in enumerate(rosters):
        tid = str((rb.get("team") or {}).get("id") or "")
        ha = rb.get("homeAway") or ha_by_tid.get(tid) or ("home" if idx == 0 else "away")
        if ha not in ("home", "away"):
            continue
        if not form_by_ha.get(ha) and rb.get("formation"):
            form_by_ha[ha] = _norm_form_str(rb.get("formation"))
        starters: list[str] = []
        gk_id = ""
        p_stats: dict[str, tuple[float | None, float | None]] = {}
        for entry in rb.get("roster") or []:
            if not entry.get("starter"):
                continue
            ath = entry.get("athlete") or {}
            aid = str(ath.get("id") or "").strip()
            if not aid:
                continue
            starters.append(aid)
            pos = str(((entry.get("position") or {}).get("abbreviation")) or "").upper()
            if pos in ("G", "GK") and not gk_id:
                gk_id = aid
            raw_stats = entry.get("stats") or []
            if raw_stats:
                # 犯规和牌分别保留缺失；其他统计字段不能证明纪律统计为 0。
                fouls: float | None = None
                cards: float | None = None
                for st in raw_stats:
                    nm = str(st.get("name") or "").lower()
                    val = _sf(st.get("value"))
                    if val is None:
                        continue
                    if "foul" in nm and "commit" in nm:
                        fouls = val
                    elif nm in ("yellowcards", "redcards"):
                        cards = (cards or 0.0) + val * (2.0 if nm == "redcards" else 1.0)
                p_stats[aid] = (fouls, cards)
        if len(starters) >= 8:
            info[ha] = {
                "starters": starters,
                "gk": gk_id or starters[0],
                "_explicit_gk": bool(gk_id),
                "formation": form_by_ha.get(ha, ""),
                "p_stats": p_stats,
            }
    if "home" in info and "away" in info:
        out[eid] = info

def _to_plain_state(state: dict) -> dict:
    """将含 lambda defaultdict 的滚动状态转为纯标准库 dict/deque/set，确保可安全 pickle。"""
    plain: dict = {}
    for k, v in state.items():
        if k == "team_concede_ssn":
            plain[k] = {sk: {mk: list(mv) for mk, mv in sv.items()} for sk, sv in v.items()}
        elif k == "team_season_xi_counts":
            plain[k] = {sk: dict(sv) for sk, sv in v.items()}
        elif isinstance(v, defaultdict):
            plain[k] = dict(v)
        else:
            plain[k] = v
    return plain

"""阶段 2（前置 2）：零泄露上下文对齐与清洗（球员 / 伤停 / 裁判）。

核心能力：
  1. TM ↔ ESPN 球员对齐与转会跨队索引（单队内归一化姓名优先 + 全局归一化姓名兜底）。
  2. 统一伤停枚举（suspension / muscle_injury / knee_acl / illness / other_injury）
     与新伤(<=14d) / 老伤号(>30d)折旧权重 + 0 场新援冷启动先验平滑。
  3. 零泄露跨年裁判基线：严格 kickoff_utc < target_kickoff，PitchAPI 优先 + ESPN 兜底，
     复用 effective_cards 与贝叶斯收缩计算场均牌数与犯规倾向。
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[2]
_CODE_DIR = str(_ROOT / "code")
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import math
import copy
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from core.common import DB
from core.common import decode_json as _fast_loads
from core.common import text_id_batches as _id_batches
from core.settlement import effective_cards
from core.team_lookup import normalize_person_name
from model.features.match_spine import open_readonly_db
from model.features.history_buffer import history_is_ready


def _py_std(values) -> float:
    """计算总体标准差（ddof=0），匹配 np.std 默认口径。"""
    if not values:
        return float("nan")
    avg = sum(values) / len(values)
    return math.sqrt(sum((value - avg) ** 2 for value in values) / len(values))


ABSENCE_CATEGORIES: tuple[str, ...] = (
    "suspension",
    "knee_acl",
    "muscle_injury",
    "illness",
    "other_injury",
)


def align_tm_espn_players(db_path: Path | str = DB) -> pd.DataFrame:
    """对齐 Transfermarkt 球员与 ESPN athlete.id；优先直接复用已落库的 1:1 player_links 表。"""
    conn = open_readonly_db(db_path)
    try:
        cur = conn.cursor()
        has_links = cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='player_links'"
        ).fetchone()
        if has_links:
            link_rows = cur.execute(
                "SELECT espn_athlete_id, espn_name, tm_player_id, tm_name, match_method "
                "FROM player_links WHERE espn_athlete_id IS NOT NULL AND tm_player_id IS NOT NULL"
            ).fetchall()
            if link_rows:
                return pd.DataFrame([
                    {
                        "espn_athlete_id": str(aid),
                        "athlete_name": aname or "",
                        "norm_name": normalize_person_name(aname or ""),
                        "league": "",
                        "tm_player_id": str(tmid),
                        "tm_player_name": tmname or "",
                        "match_scope": method or "player_links",
                    }
                    for aid, aname, tmid, tmname, method in link_rows
                ])

        team_index: dict[tuple[str, str], list[tuple[str, str, int]]] = defaultdict(list)
        global_index: dict[str, list[tuple[str, str, str, int]]] = defaultdict(list)

        # 1. 从 tm_player_roster 建索引（按出场数倒序优先）
        for pid, pname, lg, apps in cur.execute(
            "SELECT tm_player_id, player_name, league, COALESCE(appearances, 0) FROM tm_player_roster"
        ).fetchall():
            npname = normalize_person_name(pname)
            if not npname:
                continue
            team_index[(lg or "", npname)].append((str(pid), pname, int(apps)))
            global_index[npname].append((str(pid), pname, lg or "", int(apps)))

        # 2. 补充 tm_absences_snapshot 中的球员（防新援尚未进大名单）
        for pid, pname, lg, cname in cur.execute(
            "SELECT tm_player_id, player_name, league, club_name FROM tm_absences_snapshot"
        ).fetchall():
            npname = normalize_person_name(pname)
            if not npname or not pid:
                continue
            if not any(x[0] == str(pid) for x in global_index[npname]):
                team_index[(lg or "", npname)].append((str(pid), pname, 0))
                global_index[npname].append((str(pid), pname, lg or "", 0))

        # 3. 提取 ESPN summary 中的 athlete 列表
        espn_athletes: dict[str, tuple[str, str]] = {}
        for lg, payload_str in cur.execute(
            "SELECT competition, payload FROM context_raw WHERE source='ESPN' AND kind='summary'"
        ).fetchall():
            try:
                data = _fast_loads(payload_str)
            except (TypeError, ValueError):
                continue
            for r_block in data.get("rosters") or []:
                for entry in r_block.get("roster") or []:
                    ath = entry.get("athlete") or {}
                    aid = str(ath.get("id") or "").strip()
                    aname = str(ath.get("displayName") or "").strip()
                    if aid and aname and aid not in espn_athletes:
                        espn_athletes[aid] = (aname, lg or "")
    finally:
        conn.close()

    rows = []
    for aid, (aname, lg) in espn_athletes.items():
        npname = normalize_person_name(aname)
        team_cands = sorted(team_index.get((lg, npname), []), key=lambda x: -x[2])
        if team_cands:
            tm_pid, tm_pname, _ = team_cands[0]
            scope = "team_exact"
        else:
            glob_cands = sorted(global_index.get(npname, []), key=lambda x: -x[3])
            if glob_cands:
                tm_pid, tm_pname, _, _ = glob_cands[0]
                scope = "global_fallback" if len({x[0] for x in glob_cands}) == 1 else "global_multi"
            else:
                tm_pid, tm_pname = None, None
                scope = "unmatched"
        rows.append(
            {
                "espn_athlete_id": aid,
                "athlete_name": aname,
                "norm_name": npname,
                "league": lg,
                "tm_player_id": tm_pid,
                "tm_player_name": tm_pname,
                "match_scope": scope,
            }
        )
    return pd.DataFrame(rows)


def classify_absence_reason(absence_type: str | None, reason: str | None) -> str:
    """将 TM 伤停类型与原始文本统一映射为 5 类标准枚举。"""
    atype = (absence_type or "").strip().lower()
    text = (reason or "").strip().lower()
    if atype == "suspension" or any(
        k in text for k in ("suspension", "ban", "red card", "yellow card", "disqualified")
    ):
        return "suspension"
    if any(k in text for k in ("cruciate", "acl", "meniscus", "knee")):
        return "knee_acl"
    if any(
        k in text
        for k in ("muscle", "muscular", "hamstring", "calf", "thigh", "adductor", "groin", "fatigue")
    ):
        return "muscle_injury"
    if any(k in text for k in ("ill", "sick", "fever", "flu", "virus", "corona", "covid", "infection")):
        return "illness"
    return "other_injury"


def compute_absence_decay(days_absent: float | None, appearances: int = 0, prior_apps: float = 5.0) -> dict:
    """计算新/老伤号折旧权重与 0 场新援冷启动先验平滑权重。

    - 新伤 (<=14d): 1.0
    - 过渡期 (14d < d <= 30d): 线性降至 0.5
    - 老伤号 (>30d): 指数衰减至最低 0.1
    - 冷启动平滑: weight * (appearances + 0.5 * prior_apps) / (appearances + prior_apps)
    """
    if days_absent is None or (isinstance(days_absent, float) and math.isnan(days_absent)):
        raw_decay, stage = 1.0, "fresh"
    else:
        d = max(0.0, float(days_absent))
        if d <= 14.0:
            raw_decay, stage = 1.0, "fresh"
        elif d <= 30.0:
            raw_decay = 1.0 - 0.5 * (d - 14.0) / 16.0
            stage = "mid"
        else:
            raw_decay = max(0.1, 0.5 * math.exp(-(d - 30.0) / 60.0))
            stage = "chronic"

    apps = max(0, int(appearances or 0))
    cold_start_factor = (apps + 0.5 * prior_apps) / (apps + prior_apps)
    return {
        "injury_stage": stage,
        "decay_weight": round(raw_decay, 4),
        "cold_start_weight": round(raw_decay * cold_start_factor, 4),
        "is_cold_start": apps == 0,
    }


def build_unified_absences(db_path: Path | str = DB, as_of_date: str | None = None) -> pd.DataFrame:
    """合并 tm_player_absences_history 与 tm_absences_snapshot，输出标准化伤停与折旧表。"""
    ref_date = date.fromisoformat(as_of_date[:10]) if as_of_date else None
    conn = open_readonly_db(db_path)
    try:
        cur = conn.cursor()
        apps_map: dict[str, int] = {}
        for pid, apps in cur.execute(
            "SELECT tm_player_id, MAX(COALESCE(appearances, 0)) FROM tm_player_roster GROUP BY tm_player_id"
        ).fetchall():
            if pid:
                apps_map[str(pid)] = int(apps)

        rows = []
        # 1. 历史伤停（严格若指定 as_of_date 则只看 from_date <= as_of_date，零泄露）
        for pid, pname, atype, reason, from_d, until_d, days, missed in cur.execute(
            """
            SELECT tm_player_id, player_name, absence_type, reason, from_date, until_date, days, games_missed
            FROM tm_player_absences_history
            """
        ).fetchall():
            if ref_date and from_d and from_d[:10] > ref_date.isoformat():
                continue
            d_cnt = days
            if d_cnt is None and from_d and ref_date:
                try:
                    d_cnt = (ref_date - date.fromisoformat(from_d[:10])).days
                except ValueError:
                    d_cnt = None
            apps = apps_map.get(str(pid), 0)
            dec = compute_absence_decay(d_cnt, appearances=apps)
            rows.append(
                {
                    "source_table": "history",
                    "tm_player_id": str(pid or ""),
                    "player_name": pname or "",
                    "norm_name": normalize_person_name(pname),
                    "category": classify_absence_reason(atype, reason),
                    "raw_reason": reason or "",
                    "from_date": from_d or "",
                    "until_date": until_d or "",
                    "days_absent": d_cnt,
                    "games_missed": missed,
                    "appearances": apps,
                    **dec,
                }
            )

        # 2. 实时伤停快照
        for sdate, lg, atype, pid, pname, reason, until_d, missed in cur.execute(
            """
            SELECT snapshot_date, league, absence_type, tm_player_id, player_name, reason, until_date, matches_missed
            FROM tm_absences_snapshot
            """
        ).fetchall():
            if ref_date and sdate and sdate[:10] > ref_date.isoformat():
                continue
            apps = apps_map.get(str(pid or ""), 0)
            est_days = (int(missed) * 7) if missed is not None else None
            dec = compute_absence_decay(est_days, appearances=apps)
            rows.append(
                {
                    "source_table": "snapshot",
                    "tm_player_id": str(pid or ""),
                    "player_name": pname or "",
                    "norm_name": normalize_person_name(pname),
                    "category": classify_absence_reason(atype, reason),
                    "raw_reason": reason or "",
                    "from_date": sdate or "",
                    "until_date": until_d or "",
                    "days_absent": est_days,
                    "games_missed": missed,
                    "appearances": apps,
                    **dec,
                }
            )
    finally:
        conn.close()
    return pd.DataFrame(rows)


def _extract_referee_name(payload_str: str) -> str:
    try:
        data = _fast_loads(payload_str)
    except (TypeError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    data_inner = data.get("data") if isinstance(data.get("data"), dict) else {}
    raw = data.get("raw") if isinstance(data.get("raw"), dict) else {}
    raw_inner = raw.get("data") if isinstance(raw.get("data"), dict) else {}
    ref = data.get("referee") or data_inner.get("referee") or raw_inner.get("referee") or raw.get("referee")
    if isinstance(ref, dict):
        ref = ref.get("name") or ref.get("displayName") or ref.get("fullName")
    return normalize_person_name(ref) if isinstance(ref, str) and ref.strip() else ""


def _extract_pitch_fouls(payload_str: str) -> float:
    """从 PitchAPI stats payload 中提取双方全场犯规总数，缺失返回 NaN。"""
    try:
        data = _fast_loads(payload_str)
    except (TypeError, ValueError):
        return np.nan
    inner = (data.get("raw") or {}).get("data") if isinstance(data.get("raw"), dict) else data
    if not isinstance(inner, dict):
        return np.nan
    for period in inner.get("periods") or []:
        if period.get("period") != "All":
            continue
        for grp in period.get("groups") or []:
            for item in grp.get("items") or grp.get("stats") or []:
                key = str(item.get("key") or item.get("name") or "").lower()
                if "foul" in key:
                    hv = item.get("home")
                    av = item.get("away")
                    if hv is not None and av is not None:
                        try:
                            return float(hv) + float(av)
                        except (TypeError, ValueError):
                            pass
    return np.nan


def compute_match_referee_features(
    spine_df: pd.DataFrame,
    db_path: Path | str = DB,
    prior_matches: float = 15.0,
    *,
    init_state: dict | None = None,
    return_state: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict]:
    """严格零泄露计算每场比赛的裁判跨年历史基线（kickoff_utc < target_kickoff）。

    裁判来源：PitchAPI 优先（context_raw + pitch_raw），缺失时 ESPN 兜底。
    牌数口径：复用 settlement.effective_cards 计算。
    """
    if spine_df.empty:
        return (pd.DataFrame(), copy.deepcopy(init_state or {})) if return_state else pd.DataFrame()

    conn = open_readonly_db(db_path)
    try:
        cur = conn.cursor()
        pitch_ids = {str(x) for x in spine_df.get("pitch_id", pd.Series(dtype=object)).dropna() if str(x)}
        espn_ids = {str(x) for x in spine_df.get("espn_event_id", pd.Series(dtype=object)).dropna() if str(x)}
        fixture_ids = {str(int(x)) for x in spine_df.get("fixture_id", pd.Series(dtype=object)).dropna()}
        context_ids = pitch_ids | espn_ids
        pitch_refs: dict[str, str] = {}
        pitch_fouls: dict[str, float] = {}
        espn_refs: dict[str, str] = {}
        events_by_fixture: dict[str, list[dict]] = {}

        # 老比赛的事件可能只保存在 5Dollar 原始响应；牌数与 11v11 统一复用此事件流。
        has_source_raw = cur.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='source_raw'").fetchone()
        if fixture_ids and has_source_raw:
            for ids in _id_batches(fixture_ids):
                marks = ",".join("?" for _ in ids)
                for fid, payload in cur.execute(
                    f"SELECT source_id, payload FROM source_raw WHERE source='5Dollar' AND source_id IN ({marks})", ids
                ):
                    try:
                        events = (_fast_loads(payload).get("data") or {}).get("events")
                        if isinstance(events, list) and events:
                            events_by_fixture[str(fid)] = events
                    except (TypeError, ValueError, AttributeError):
                        continue

        for ids in _id_batches(context_ids):
            marks = ",".join("?" for _ in ids)
            for src, mid, kind, pstr in cur.execute(
                f"""SELECT source, match_id, kind, payload FROM context_raw
                    WHERE match_id IN ({marks}) AND ((source='PitchAPI' AND kind IN ('referee', 'stats'))
                       OR (source='ESPN' AND kind='referee'))""", ids
            ):
                if src == "PitchAPI" and kind == "referee":
                    name = _extract_referee_name(pstr)
                    if name:
                        pitch_refs[str(mid)] = name
                elif src == "PitchAPI" and kind == "stats":
                    fl = _extract_pitch_fouls(pstr)
                    if not math.isnan(fl):
                        pitch_fouls[str(mid)] = fl
                elif src == "ESPN" and kind == "referee":
                    name = _extract_referee_name(pstr)
                    if name:
                        espn_refs[str(mid)] = name

        # 补充 pitch_raw 中的裁判与 stats
        has_pitch_raw = cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pitch_raw'"
        ).fetchone()
        if has_pitch_raw:
            for ids in _id_batches(pitch_ids):
                marks = ",".join("?" for _ in ids)
                for pid, kind, pstr in cur.execute(f"SELECT pitch_id, kind, payload FROM pitch_raw WHERE pitch_id IN ({marks})", ids):
                    if kind == "fixture" and str(pid) not in pitch_refs:
                        name = _extract_referee_name(pstr)
                        if name:
                            pitch_refs[str(pid)] = name
                    elif kind == "stats" and str(pid) not in pitch_fouls:
                        fl = _extract_pitch_fouls(pstr)
                        if not math.isnan(fl):
                            pitch_fouls[str(pid)] = fl
    finally:
        conn.close()

    # 有决策时点时按有效冲刷水位处理，避免较晚开球的完赛事件污染较早决策。
    # min(decision_as_of_utc, kickoff_utc) 同时保留“本场开球前”的历史边界。
    ordered = spine_df.copy()
    ordered["_kickoff_ts"] = pd.to_datetime(ordered["kickoff_utc"], utc=True, errors="coerce")
    if "decision_as_of_utc" in ordered.columns:
        decision_ts = pd.to_datetime(ordered["decision_as_of_utc"], utc=True, errors="coerce")
        ordered["effective_as_of_utc"] = decision_ts.fillna(ordered["_kickoff_ts"]).where(
            decision_ts.fillna(ordered["_kickoff_ts"]) <= ordered["_kickoff_ts"], ordered["_kickoff_ts"]
        )
        ordered = ordered.sort_values(["effective_as_of_utc", "kickoff_utc", "fixture_id"], kind="stable")
    else:
        ordered["effective_as_of_utc"] = ordered["_kickoff_ts"]
        ordered = ordered.sort_values(["kickoff_utc", "fixture_id"], kind="stable")
    ordered = ordered.reset_index(drop=True)

    # 联赛先验滚动累计
    saved = copy.deepcopy(init_state or {})
    lg_cards_sum: dict[str, float] = defaultdict(float, saved.get("lg_cards_sum", {}))
    lg_cards_n: dict[str, int] = defaultdict(int, saved.get("lg_cards_n", {}))
    lg_fouls_sum: dict[str, float] = defaultdict(float, saved.get("lg_fouls_sum", {}))
    lg_fouls_n: dict[str, int] = defaultdict(int, saved.get("lg_fouls_n", {}))

    # 裁判个人跨年滚动累计（新增近 5/10 场手风、出红率、波动率与主客哨偏置）
    ref_cards_sum: dict[str, float] = defaultdict(float, saved.get("ref_cards_sum", {}))
    ref_cards_n: dict[str, int] = defaultdict(int, saved.get("ref_cards_n", {}))
    ref_cards_hist: dict[str, list[float]] = defaultdict(list, saved.get("ref_cards_hist", {}))
    ref_reds_sum: dict[str, float] = defaultdict(float, saved.get("ref_reds_sum", {}))
    ref_hbias_sum: dict[str, float] = defaultdict(float, saved.get("ref_hbias_sum", {}))
    ref_fouls_sum: dict[str, float] = defaultdict(float, saved.get("ref_fouls_sum", {}))
    ref_fouls_n: dict[str, int] = defaultdict(int, saved.get("ref_fouls_n", {}))

    out_rows: list[dict] = []
    # 完赛更新队列按 150 分钟缓冲，避免同日重叠比赛读取尚未结束的赛果。
    pending_updates: list[tuple[str, str, str, float | None, float | None, float | None, float]] = list(saved.get("pending_updates", ()))

    def _flush_pending(as_of=None, force: bool = False) -> None:
        eligible, waiting = [], []
        for update in pending_updates:
            avail_meta = update[7] if len(update) > 7 and isinstance(update[7], dict) else {}
            if force or history_is_ready(
                update[0],
                as_of,
                available_at=avail_meta.get("available_at"),
                actual_end_at=avail_meta.get("actual_end_at"),
                label_available_at=avail_meta.get("label_available_at"),
            ):
                eligible.append(update)
            else:
                waiting.append(update)
        pending_updates[:] = waiting
        for item in eligible:
            _, lg_u, ref_u, c_val, r_val, hb_val, f_val = item[:7]
            if c_val is not None:
                lg_cards_sum[lg_u] += c_val
                lg_cards_n[lg_u] += 1
                if ref_u:
                    ref_cards_sum[ref_u] += c_val
                    ref_cards_n[ref_u] += 1
                    ref_cards_hist[ref_u].append(c_val)
                    if r_val is not None:
                        ref_reds_sum[ref_u] += r_val
                    if hb_val is not None:
                        ref_hbias_sum[ref_u] += hb_val
            if not math.isnan(f_val):
                lg_fouls_sum[lg_u] += f_val
                lg_fouls_n[lg_u] += 1
                if ref_u:
                    ref_fouls_sum[ref_u] += f_val
                    ref_fouls_n[ref_u] += 1
    for row in ordered.itertuples(index=False):
        k_utc = row.kickoff_utc
        # drain 按每场实际决策水位判断，150 分钟未成熟的结果保持在队列中。
        _flush_pending(row.effective_as_of_utc)

        pid = str(row.pitch_id) if pd.notna(row.pitch_id) and row.pitch_id else ""
        eid = str(row.espn_event_id) if pd.notna(row.espn_event_id) and row.espn_event_id else ""
        explicit_ref = normalize_person_name(getattr(row, "referee", "") or "")
        ref_name = pitch_refs.get(pid) or espn_refs.get(eid) or explicit_ref
        ref_src = "PitchAPI" if pid in pitch_refs else ("ESPN" if eid in espn_refs else ("explicit" if explicit_ref else ""))

        lg = row.league
        lg_prior_c = (lg_cards_sum[lg] / lg_cards_n[lg]) if lg_cards_n[lg] > 0 else 4.0
        lg_prior_f = (lg_fouls_sum[lg] / lg_fouls_n[lg]) if lg_fouls_n[lg] > 0 else 23.0

        rn = ref_cards_n.get(ref_name, 0)
        rc_bayes = (
            (prior_matches * lg_prior_c + ref_cards_sum[ref_name]) / (prior_matches + rn)
            if ref_name
            else np.nan
        )
        r_hist = ref_cards_hist.get(ref_name, [])
        rc_r5 = (
            (5.0 * (rc_bayes if pd.notna(rc_bayes) else lg_prior_c) + sum(r_hist[-5:])) / (5.0 + len(r_hist[-5:]))
            if ref_name
            else np.nan
        )
        rc_r10 = (
            (5.0 * (rc_bayes if pd.notna(rc_bayes) else lg_prior_c) + sum(r_hist[-10:])) / (5.0 + len(r_hist[-10:]))
            if ref_name
            else np.nan
        )
        rc_std = float(_py_std(r_hist)) if len(r_hist) >= 4 else np.nan
        red_rate = (ref_reds_sum[ref_name] / (rn + 10.0)) if ref_name and rn > 0 else np.nan
        hbias_bayes = (ref_hbias_sum[ref_name] / (rn + prior_matches)) if ref_name and rn > 0 else np.nan

        fn = ref_fouls_n.get(ref_name, 0)
        rf_bayes = (
            (prior_matches * lg_prior_f + ref_fouls_sum[ref_name]) / (prior_matches + fn)
            if ref_name and fn > 0
            else np.nan
        )

        out_rows.append(
            {
                "fixture_id": row.fixture_id,
                "kickoff_utc": k_utc,
                "referee_norm": ref_name,
                "referee_source": ref_src,
                "ref_hist_n": rn,
                "ref_eff_cards_bayes": round(rc_bayes, 4) if pd.notna(rc_bayes) else np.nan,
                "ref_cards_r5": round(rc_r5, 4) if pd.notna(rc_r5) else np.nan,
                "ref_cards_r10": round(rc_r10, 4) if pd.notna(rc_r10) else np.nan,
                "ref_cards_std": round(rc_std, 4) if pd.notna(rc_std) else np.nan,
                "ref_red_rate": round(red_rate, 4) if pd.notna(red_rate) else np.nan,
                "ref_home_card_bias": round(hbias_bayes, 4) if pd.notna(hbias_bayes) else np.nan,
                "ref_fouls_bayes": round(rf_bayes, 4) if pd.notna(rf_bayes) else np.nan,
            }
        )

        # 仅在已完赛时入队，并等开球后 150 分钟才允许后续行读取。
        if row.status == "finished":
            events = events_by_fixture.get(str(row.fixture_id))
            hc = effective_cards(row.home_yellows, row.home_reds, events=events, team="home")
            ac = effective_cards(row.away_yellows, row.away_reds, events=events, team="away")
            total_c = float(hc + ac) if (hc is not None and ac is not None) else None
            total_r = float((row.home_reds or 0) + (row.away_reds or 0)) if (hc is not None and ac is not None) else None
            # 主客哨偏置：>0 表示该裁判偏向给客队更多牌（护主哨）
            hbias = float(ac - hc) if (hc is not None and ac is not None) else None
            total_f = pitch_fouls.get(pid, np.nan)
            avail_meta = {
                "available_at": getattr(row, "available_at", None),
                "actual_end_at": getattr(row, "actual_end_at", None),
                "label_available_at": getattr(row, "label_available_at", None),
            }
            pending_updates.append((str(k_utc), lg, ref_name, total_c, total_r, hbias, total_f, avail_meta))

    if not return_state:
        _flush_pending(force=True)
    result = pd.DataFrame(out_rows)
    if not return_state:
        return result
    state = {
        "lg_cards_sum": dict(lg_cards_sum), "lg_cards_n": dict(lg_cards_n),
        "lg_fouls_sum": dict(lg_fouls_sum), "lg_fouls_n": dict(lg_fouls_n),
        "ref_cards_sum": dict(ref_cards_sum), "ref_cards_n": dict(ref_cards_n),
        "ref_cards_hist": {k: list(v) for k, v in ref_cards_hist.items()},
        "ref_reds_sum": dict(ref_reds_sum), "ref_hbias_sum": dict(ref_hbias_sum),
        "ref_fouls_sum": dict(ref_fouls_sum), "ref_fouls_n": dict(ref_fouls_n),
        "pending_updates": [tuple(v) for v in pending_updates],
    }
    def _plain(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {_plain(k): _plain(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(_plain(v) for v in value)
        return value
    return result, _plain(state)

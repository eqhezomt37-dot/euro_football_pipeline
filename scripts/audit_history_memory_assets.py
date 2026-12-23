"""M3 历史记忆专项，离线审计 2019-20 至 2025-26 五大联赛。"""

from __future__ import annotations

from contextlib import closing
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "code")]
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from bases.research_base import load_research_base
from core.common import BIG5_LEAGUES, FIVEDOLLAR_LEAGUES, open_readonly_db
from core.team_lookup import load_display_names, loose_key, translate_name
from core.zc_elo import pull_elo
from ingest.sync_odds_history_5dollar import MARKET_KEYS, _load_closing_bet365
from model.core.resource_scheduler import set_process_priority_windows
from model.features import build_big5_v2 as base_builder, early1900_builder as early, match_spine, v32_new_features


DB = ROOT / "data/europe_football.sqlite3"
OUT = ROOT / "artifacts/m3_history_memory_v1"
FROZEN = ROOT / "artifacts/kaggle_research_pack"
ELO = ROOT / "data/raw/clubelo/EloRatings.csv"
SEASONS = tuple(f"{year}-{year + 1 - 2000:02d}" for year in range(2019, 2026))
DEV = SEASONS[3:]
PRE = ("2017-18", "2018-19")
TRACKS = ("big5_early", "big5_live")
KEY = ["match_id", "market_key", "side_tag"]
EXACT_KEY = [*KEY, "line"]
METRICS = ["y_unb", "unit", "outcome", "hk_odds", "price_origin", "label_available_at"]
TOL = 1e-9

# 冻结特征的 PitchAPI 依赖与历史底表中的辅助列分开登记。
PITCH_FULL = {"xg_edge_all", "luck_overperf", "ref_fouls_bayes"}
PITCH_COLUMNS = PITCH_FULL | {"xg_edge_r5", "ppda_edge", "field_tilt_edge", "box_touches_edge", "has_pitch_mask"}
FIFA_FULL = {"fifa_callups_dir", "fifa_starters_dir", "fifa_longhaul_dir", "fifa_mins_dir"}
FAMILIES = {
    "quote": "mkt_water_skew imp_1x2_h_prob imp_1x2_d_prob imp_1x2_gap xm_hcap_cor_dir xm_cor_to_goal xm_half_cor_ratio",
    "market_history": "margin_mean margin_sharpe margin_r3 tgt_margin_mean tgt_margin_sharpe line_adv tgt_unit_mean tgt_vs_hist_gap is_max100 r3_unit_min ref_mkt_unit",
    "event_history": "water_edge_eff ev11_rate_edge ev11_r5_edge sos_edge_all state_adj_event_edge state_adj_corner_shift ad_event_edge",
    "table": "pts_gap_dir rank_diff_dir relegation_pressure_dir euro_race_dir",
    "schedule": "rest_days_dir games_7d_dir games_14d_dir",
    "fifa": "fifa_callups_dir fifa_starters_dir fifa_longhaul_dir fifa_mins_dir",
    "referee": "ref_cards_bayes ref_cards_r5 ref_home_bias_dir card_ref_inter card_clash_edge",
    "pitch": "xg_edge_all luck_overperf ref_fouls_bayes",
    "coach": "new_coach_w5_dir continuity_w_dir",
    "lineup": "live_xi_overlap_dir live_unexpected_out_dir live_unexpected_in_dir live_gk_chg_dir live_form_chg_dir live_form_att_dir live_form_def_dir live_xi_foul_dir live_xi_cards_dir live_xi_mins_share_dir",
}
FAMILY = {col: family for family, names in FAMILIES.items() for col in names.split()}
STARTED = time.perf_counter()


def progress(n, message, total=7):
    elapsed = time.perf_counter() - STARTED
    eta = f"{elapsed * (total / n - 1):.1f}s" if n else "待首步结束"
    print(f"[{n}/{total}] {message}，耗时 {elapsed:.1f}s，预计剩余 {eta}", flush=True)


def dump(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8-sig")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def utc(series):
    return pd.to_datetime(series, format="mixed", utc=True, errors="raise")


def read_spine(conn):
    # 主样本使用既有桥接和重复 ID 消解，原始完赛分母另外保留。
    spine = match_spine.build_match_spine(DB, BIG5_LEAGUES, SEASONS)
    spine = spine.loc[spine.status.eq("finished")].reset_index(drop=True)
    spine["fixture_id"] = spine.fixture_id.astype("int64")
    raw = pd.read_sql_query(
        "SELECT fixture_id, league_id, season FROM fixtures WHERE status='finished' "
        "AND league_id IN (" + ",".join("?" for _ in BIG5_LEAGUES) + ") "
        "AND season IN (" + ",".join("?" for _ in SEASONS) + ")", conn,
        params=[*(FIVEDOLLAR_LEAGUES[lg] for lg in BIG5_LEAGUES), *(s[2:4] + "/" + s[-2:] for s in SEASONS)],
        dtype={"fixture_id": "int64", "league_id": "int64"},
    )
    raw["season"] = raw.season.map(dict(zip((s[2:4] + "/" + s[-2:] for s in SEASONS), SEASONS)))
    raw["league"] = raw.league_id.map({FIVEDOLLAR_LEAGUES[lg]: lg for lg in BIG5_LEAGUES})
    return spine, raw


def fd_warmup(conn):
    # FD 老季只有赛历日期。对能匹配 ESPN 的场次用 ESPN UTC 开球；其余仅对已隔季的
    # 预热使用当日最迟的北京时间日界，不作为目标赛程或逐时点证据。
    fd = pd.read_sql_query(
        "SELECT match_id AS fd_match_id, season, league, match_date AS kickoff_date, home_team, away_team, "
        "referee, fthg AS home_goals, ftag AS away_goals, hc AS home_corners, ac AS away_corners, "
        "hy AS home_yellows, ay AS away_yellows, hr AS home_reds, ar AS away_reds "
        "FROM fd_matches WHERE season IN (?,?) AND div_code IN ('E0','D1','SP1','I1','F1') "
        "AND fthg IS NOT NULL AND ftag IS NOT NULL ORDER BY match_id", conn, params=PRE,
    ).fillna({"referee": ""})
    names = load_display_names()
    for side in ("home", "away"):
        fd["norm_" + side] = [match_spine._norm_team(name, league, names, source="FD")
                             for name, league in zip(fd[side + "_team"], fd.league)]
    fd["fixture_id"] = -np.arange(1, len(fd) + 1, dtype=np.int64)
    fd["_date"] = pd.to_datetime(fd.kickoff_date).dt.date
    index = match_spine._build_fixture_index(fd.to_dict("records"))
    espn = {}
    for league, eid, payload in conn.execute(
        "SELECT competition, match_id, payload FROM context_raw WHERE source='ESPN' "
        "AND kind='fixture' AND season=?", (PRE[1],),
    ):
        if league not in BIG5_LEAGUES:
            continue
        event = json.loads(payload)
        stamp = event.get("date")
        home, away = match_spine._split_espn_name(event.get("name"))
        norm_home = match_spine._norm_team(home, league, names, source="ESPN")
        norm_away = match_spine._norm_team(away, league, names, source="ESPN")
        fid = match_spine._match_fixture(index, league, match_spine._parse_date(stamp), norm_home, norm_away)
        if fid is not None and stamp:
            espn[fid] = (str(eid), pd.Timestamp(stamp).isoformat())
    fd["espn_event_id"] = fd.fixture_id.map({fid: v[0] for fid, v in espn.items()})
    fd["kickoff_utc"] = fd.fixture_id.map({fid: v[1] for fid, v in espn.items()}).fillna(
        fd.kickoff_date + "T23:59:59+00:00")
    fd["status"] = "finished"
    return fd


def archive_quotes(conn, spine):
    # 同一逐笔先做有效性筛选，再分别取两个决策时钟上最近的记录。
    conn.row_factory = sqlite3.Row
    matches = spine.rename(columns={"fixture_id": "match_id"}).copy()
    matches["cutoff_1900_utc"] = early._cutoffs_1900(matches)
    match_index = matches.set_index("match_id")
    cutoff_t20 = utc(match_index.kickoff_utc) - pd.Timedelta(minutes=20)
    archived = _load_closing_bet365(conn, matches.match_id.tolist())
    closes, lookups = [], {"early_1900": [], "tick_t20": []}
    batches = list(range(0, len(matches), 250))
    began = time.perf_counter()
    for step, offset in enumerate(batches, 1):
        ids = matches.match_id.iloc[offset:offset + 250].tolist()
        for fid in ids:
            payload = archived.get(fid, {})
            for market in MARKET_KEYS.values():
                quote = (payload.get(market) or {}).get("closing")
                if isinstance(quote, dict):
                    quote_line, first, second, draw = early._extract_tick_pair(market, quote)
                    if first is not None and np.isfinite(first) and first > 1 and second is not None and np.isfinite(second) and second > 1 and (
                        market == "1x2" and draw is not None and draw > 1 or quote_line is not None and np.isfinite(quote_line)
                    ):
                        closes.append((fid, market, pd.NaT, quote_line, first, second, draw))
        ticks = early._read_odds_ticks(conn, ids)
        for label, cutoffs in (("early_1900", match_index.cutoff_1900_utc), ("tick_t20", cutoff_t20)):
            snap = ticks.loc[ticks.recorded_at.le(ticks.match_id.map(cutoffs))].drop_duplicates(
                ["match_id", "market_key"], keep="last")
            lookups[label].append(quote_rows(snap))
        if step % 5 == 0 or step == len(batches):
            elapsed = time.perf_counter() - began
            print(f"[{step}/{len(batches)}] 报价覆盖，耗时 {elapsed:.1f}s，预计剩余 {elapsed * (len(batches) / step - 1):.1f}s", flush=True)
    close = pd.DataFrame(closes, columns=early._ODDS_COLS)
    lookups["closing"] = [quote_rows(close)]
    return {tag: pd.concat(parts, ignore_index=True) for tag, parts in lookups.items()}


def quote_rows(snapshot):
    # 1x2 与 BTTS 是资产诊断范围，主研究池另做明确筛选。
    direct = []
    for market, sides in {"1x2": ("home", "draw", "away"), "btts": ("yes", "no")}.items():
        rows = snapshot.loc[snapshot.market_key.eq(market), ["match_id", "market_key"]]
        direct.extend(rows.assign(side_tag=side, price_origin="observed") for side in sides)
    core = early._opening_lookup(snapshot.loc[snapshot.market_key.ne("btts")])
    return pd.concat([core[[*KEY, "price_origin"]], *direct], ignore_index=True)


class HistoryCursor(sqlite3.Cursor):
    """只在现有读取入口限制历史样本，计算仍调用原构建器。"""

    def execute(self, sql, parameters=()):
        if "FROM fixtures WHERE status IN ('finished','complete','completed','FT','完赛')" in sql:
            sql = sql.replace("ORDER BY kickoff_utc ASC", "AND season IN (" + ",".join("?" for _ in self.seasons) + ") ORDER BY kickoff_utc ASC")
            parameters = (*parameters, *(s[2:4] + "/" + s[-2:] for s in self.seasons))
        if self.fundamentals_only:
            # 旧赛果、阵容、裁判、教练可以预热。赔率历史两组仍都从 2022-23 起步。
            gate = " AND fixture_id IN (SELECT fixture_id FROM fixtures WHERE season IN ('22/23','23/24','24/25','25/26'))"
            if "SELECT fixture_id, bet365_json FROM fixture_odds WHERE fixture_id IN" in sql:
                sql += gate
            if "SELECT fivedollar_id, bookmaker" in sql and "FROM titan_corner_odds" in sql:
                sql = sql.replace("ORDER BY CASE", gate.replace(" AND fixture_id IN", " AND fivedollar_id IN", 1) + " ORDER BY CASE")
        return super().execute(sql, parameters)


class HistoryConnection(sqlite3.Connection):
    def cursor(self, factory=HistoryCursor):
        cursor = super().cursor(factory)
        cursor.seasons = self.seasons
        cursor.fundamentals_only = self.fundamentals_only
        return cursor


def replay(spine, work, tag, event_seasons, fundamentals_only=False, *, tracks=TRACKS):
    # 研究进程内注入已过滤的脊柱，不改共享构建器与默认落盘目录。
    def read_scoped(path):
        if Path(path).resolve() != DB:
            raise ValueError(f"非任务数据库: {path}")
        conn = sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True, factory=HistoryConnection)
        conn.seasons = event_seasons
        conn.fundamentals_only = fundamentals_only
        conn.execute("PRAGMA query_only=ON")
        return conn

    def event_edges(rows, *, db_path, as_of_utc=None):
        if lane == "big5_early":
            as_of_utc = scoped.set_index("fixture_id").effective_as_of_utc.to_dict()
        return v32_new_features.build_s_tier_features(
            rows, None, db_path=db_path, include_live_xi=False, as_of_utc=as_of_utc,
            event_edge_only=True, _use_edge_cache=False,
        ).loc[:, v32_new_features.EVENT_EDGE_COLUMNS]

    stamp = time.perf_counter()
    for n, lane in enumerate(tracks, 1):
        print(f"[{n-1}/{len(tracks)}] {tag} {lane} 开始，已用 {time.perf_counter() - stamp:.1f}s", flush=True)
        scoped = spine
        if lane == "big5_early":
            scoped = spine.copy()
            kickoff = utc(scoped.kickoff_utc)
            cutoffs = early._cutoffs_1900(scoped)
            # 目标开球前的已知数据进入历史状态。无早盘决策的比赛继续推进赛果队列。
            scoped["decision_as_of_utc"] = cutoffs
            scoped["effective_as_of_utc"] = cutoffs.fillna(kickoff).map(pd.Timestamp.isoformat)
            # 旧构建器按 kickoff 遍历，禁止有效时钟倒退导致已冲刷的历史越界。
            ordered = scoped.assign(_kick=kickoff).sort_values(["_kick", "fixture_id"])
            if not utc(ordered.effective_as_of_utc).is_monotonic_increasing:
                raise RuntimeError("早盘有效时钟倒退")
        with (patch.object(base_builder, "build_match_spine", return_value=scoped),
              patch.object(base_builder, "open_readonly_db", read_scoped),
              patch.object(base_builder, "_reference_dependency_fingerprint", reference_fingerprint),
              patch.object(v32_new_features, "open_readonly_db", read_scoped),
              patch.object(v32_new_features, "compute_event_edge_features", event_edges)):
            data = base_builder.build_big5_v2_dataset(
                DB, out_path=work / f"{tag}_{lane}.parquet", checkpoint_dir=work,
                feature_version="v3", water_kappas="poisson",
            )
        if lane == "big5_early":
            data = early.build_early1900_dataset(data, None, DB, spine=spine)
        data = data.loc[data.season.isin(SEASONS) & data.mcat.isin(["goal", "corner"]) & data.market_key.ne("btts")].copy()
        elapsed = time.perf_counter() - stamp
        print(f"[{n}/{len(tracks)}] {tag} {lane} 完成，耗时 {elapsed:.1f}s，预计剩余 {elapsed * (len(tracks) / n - 1):.1f}s", flush=True)
        yield lane, data


@cache
def reference_fingerprint(path):
    # 所有重放共享同一只读输入，差异由传入脊柱决定。构建器仍检查每次 SQLite 代际。
    return base_builder._reference_dependency_fingerprint_impl(path, root=ROOT, fifa_csv=base_builder.FIFA_CSV)


def rate(n, total):
    return {"n": int(n), "denominator": int(total), "rate": float(n / total) if total else None}


def feature_sources(conn, spine):
    # 可用覆盖以现成比赛桥接和双边时点为准，原始档案起点单列。
    source = spine.set_index("fixture_id")
    kick = utc(spine.kickoff_utc)
    requests = spine.rename(columns={"fixture_id": "main_fixture_id", "home_team": "main_home", "away_team": "main_away"})
    requests = requests.assign(kickoff_utc=kick, cutoff_utc=kick, domain="M1")
    db_elo = pull_elo(conn, requests, club_only=True).set_index("main_fixture_id")
    csv = pd.read_csv(ELO, usecols=["date", "club", "elo"], dtype={"date": str})
    csv = csv.loc[csv.date.lt("2026-07-01")].rename(columns={"date": "snapshot_date"})

    class CsvElo:
        # pull_elo 的查表、别名与 as-of 计算完全复用，只替换同结构的本地输入。
        def cursor(self):
            return self

        def execute(self, sql):
            if sql != "SELECT snapshot_date, club, elo FROM elo_club_ratings":
                raise ValueError(sql)

        def fetchall(self):
            return list(csv.itertuples(index=False, name=None))

        def close(self):
            pass

        description = [(col,) for col in ("snapshot_date", "club", "elo")]

    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="pandas only supports SQLAlchemy connectable.*", category=UserWarning)
        csv_elo = pull_elo(CsvElo(), requests, club_only=True).set_index("main_fixture_id")
    clubs = pd.read_sql_query("SELECT tm_club_id, club_name, leagues FROM tm_clubs", conn)
    tenures = pd.read_sql_query("SELECT tm_club_id, start_date, end_date FROM tm_coach_tenures WHERE start_date < '2026-07-01'", conn)
    club_keys = {}
    for club in clubs.itertuples(index=False):
        for league in BIG5_LEAGUES:
            if not club.leagues or league in club.leagues:
                club_keys[(league, translate_name(club.club_name, league=league))] = str(club.tm_club_id)
                club_keys.setdefault((league, loose_key(club.club_name)), str(club.tm_club_id))
    intervals = {str(club): list(zip(g.start_date, g.end_date.fillna("9999-12-31")))
                 for club, g in tenures.groupby("tm_club_id")}
    coach = []
    for r in spine.itertuples(index=False):
        ids = [club_keys.get((r.league, norm), club_keys.get((r.league, loose_key(raw))))
               for norm, raw in ((r.norm_home, r.home_team), (r.norm_away, r.away_team))]
        coach.append(all(any(start <= r.kickoff_date <= end for start, end in intervals.get(cid, ())) for cid in ids))
    fifa = pd.read_csv(base_builder.FIFA_CSV, usecols=["赛季", "联赛", "球队", "窗口结束日期", "最晚国脚出场UTC"])
    fifa = fifa.loc[fifa["赛季"].isin(SEASONS)].rename(columns={"赛季": "season", "联赛": "league", "球队": "team"})
    fifa["end"] = utc(fifa["窗口结束日期"])
    fifa["last_match"] = utc(fifa["最晚国脚出场UTC"])
    windows = {key: list(zip(group.end, group.last_match)) for key, group in fifa.groupby(["season", "league", "team"])}
    fifa_covered = [all(any(pd.Timedelta(hours=12) <= ts - end <= pd.Timedelta(days=14) and
                            (pd.isna(last) or last <= ts) for end, last in windows.get((r.season, r.league, team), ()))
                        for team in (r.norm_home, r.norm_away)) for r, ts in zip(spine.itertuples(index=False), kick)]
    return pd.DataFrame({
        "FD": source.fd_match_id.notna(), "ESPN_fixture": source.espn_event_id.notna(), "ESPN_summary": source.espn_has_summary,
        "ClubElo_SQLite": db_elo.club_elo_diff.notna(), "ClubElo_CSV": csv_elo.club_elo_diff.notna(),
        "TM_coach_both": coach, "PitchAPI_stats": source.has_pitch_stats, "PitchAPI_advanced": source.has_pitch_adv,
        "5Dollar_events": source.has_events, "FIFA_both_in_window": fifa_covered,
    }, index=source.index).astype(bool)


def coverage(conn, spine, raw, lookups, full):
    source = feature_sources(conn, spine)
    common = {lane: [col for col in cols if col not in PITCH_FULL | FIFA_FULL] for lane, cols in full.items()}
    markets = sorted(set().union(*(set(frame.market_key) for frame in lookups.values())))
    keys = sorted(set().union(*(set(zip(frame.market_key, frame.side_tag)) for frame in lookups.values())))
    clocks = {}
    for clock, frame in lookups.items():
        clocks[clock] = {key: set(group.match_id) for key, group in frame.groupby(["market_key", "side_tag", "price_origin"])}
    matrix = {}
    index = spine.set_index("fixture_id")
    for (season, league), raw_group in raw.groupby(["season", "league"]):
        ids = set(index.index[(index.season == season) & (index.league == league)])
        total = len(ids)
        families = {key: rate(int(value), total) for key, value in source.loc[list(ids)].sum().items()}
        market_data = {}
        for market in markets:
            sides = sorted(side for mk, side in keys if mk == market)
            market_data[market] = {}
            for side in sides:
                row = {}
                for clock, quotes in clocks.items():
                    row[clock] = {}
                    for origin in ("observed", "model_derived"):
                        quoted = ids & quotes.get((market, side, origin), set())
                        row[clock][origin] = {
                            **rate(len(quoted), total),
                            "feature_family_joint": {family: rate(n, total) for family, n in source.loc[list(quoted)].sum().items()},
                        }
                market_data[market][side] = row
        matrix.setdefault(season, {})[league] = {
            "5dollar_finished_raw": len(raw_group), "5dollar_finished_dedup": total,
            "early_clock_eligible": int(early._cutoffs_1900(index.loc[list(ids)]).notna().sum()),
            "feature_family": families, "market": market_data,
        }
    starts = {"FD": "2017-18", "ESPN": "2018-19", "ClubElo_SQLite": conn.execute(
        "SELECT min(snapshot_date) FROM elo_club_ratings").fetchone()[0], "ClubElo_CSV": "2000-07-01",
        "TM_coach": conn.execute("SELECT min(start_date) FROM tm_coach_tenures").fetchone()[0],
        "PitchAPI": "2021-22", "FIFA": "2022-23"}
    return {
        "season_league": matrix, "asset_starts": starts, "common_markets_mcat": ["goal", "corner"],
        "common_legal_features": common,
        "excluded_pitch_features": {lane: [col for col in cols if col in PITCH_FULL] for lane, cols in full.items()},
        "excluded_fifa_features": {lane: [col for col in cols if col in FIFA_FULL] for lane, cols in full.items()},
        "other_pitch_columns": sorted(PITCH_COLUMNS - PITCH_FULL),
        "feature_family_by_column": FAMILY,
        "coverage_scope": "5Dollar 去重完赛分母。tick_t20/early_1900 按供应商记录时间，不等同可验证的接收时点。",
        "corner_classification": {"pool_real_asian_sides": 8, "vendor_observed_sides": 6,
                                  "model_derived_half_asian_sides": 2, "derived_star_team_total_sides": 8},
    }


def diff_stats(left, right):
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    both = np.isfinite(x) & np.isfinite(y)
    delta = y[both] - x[both]
    missing = np.isnan(x) ^ np.isnan(y)
    changed = int(missing.sum() + (np.abs(delta) > TOL).sum())
    return {"rows": len(x), "changed": changed, "changed_rate": changed / len(x) if len(x) else None,
            "missing_mask_changes": int(missing.sum()), "comparable": len(delta),
            "max_abs_diff": float(np.abs(delta).max()) if len(delta) else None,
            "mean_abs_diff": float(np.abs(delta).mean()) if len(delta) else None,
            "mean_diff": float(delta.mean()) if len(delta) else None}


def reconcile(left, right, features):
    # 先核对候选身份，再只用同线行衡量水位、特征和结算。
    a, b = (frame.set_index(KEY, verify_integrity=True) for frame in (left, right))
    shared = a.index.intersection(b.index, sort=False)
    a, b = a.reindex(shared), b.reindex(shared)
    same = a.line.eq(b.line) | (a.line.isna() & b.line.isna())
    a, b = a.loc[same], b.loc[same]
    metrics = {}
    for col in METRICS:
        x, y = a[col], b[col]
        if col == "label_available_at":
            x, y = utc(x), utc(y)
        metrics[col] = int((~(x.eq(y) | (x.isna() & y.isna()))).sum())
    return {"left_rows": len(left), "right_rows": len(right), "shared_candidate_keys": len(shared),
            "left_only_keys": len(left) - len(shared), "right_only_keys": len(right) - len(shared),
            "same_line_rows": len(a), "changed_line_rows": int((~same).sum()), "field_mismatches": metrics,
            "features": {col: diff_stats(a[col], b[col]) for col in features}}


def warmup_diff(cold, warm, features):
    if cold.duplicated(EXACT_KEY).any() or warm.duplicated(EXACT_KEY).any():
        raise ValueError("预热样本键重复")
    cold = cold.set_index(EXACT_KEY)
    warm = warm.set_index(EXACT_KEY)
    if len(cold) != len(warm) or not cold.index.isin(warm.index).all():
        raise ValueError("预热组改变冻结样本身份")
    warm = warm.reindex(cold.index)
    groups = {"overall": cold.season.notna(), "evaluation": cold.season.isin(DEV[1:]),
              **{season: cold.season.eq(season) for season in DEV}}
    values = {col: {label: diff_stats(cold.loc[mask, col], warm.loc[mask, col]) for label, mask in groups.items()}
              for col in features}
    changed = [col for col, stats in values.items() if stats["overall"]["changed"]]
    return {"rows": len(cold), "changed_features": changed,
            "no_retraining_needed_for_unchanged_features": [col for col, stats in values.items() if not stats["evaluation"]["changed"]],
            "features": values}


def warmup_conclusions(result):
    # 1% 只用于报告影响范围。另保留最大幅度，避免把低频大偏差当作零变化。
    for track in result["tracks"].values():
        groups = {}
        for family in dict.fromkeys(FAMILY.values()):
            rates = {col: stats["evaluation"]["changed_rate"] for col, stats in track["features"].items()
                     if FAMILY[col] == family and stats["evaluation"]["changed_rate"] is not None}
            if rates:
                maximum = max(rates.values())
                groups[family] = {"max_changed_rate": maximum, "feature_rates": rates,
                                  "warmup_only_retraining": "无需重复训练" if maximum < 0.01 else "单独消融判断"}
        track["evaluation_feature_families"] = groups
    result["near_unchanged_threshold"] = 0.01
    return result


def eligible(df, lane):
    return df.loc[df.opening_covered.eq(True)] if lane == "big5_early" else df


def admit_live(frame):
    # 老终盘表可能保留有盘口线而缺一侧欧赔的候选，结算标签齐全也不能放行。
    # 在历史研究入口成对剔除，禁止用同场其他时钟或庄家的价格补边。
    slot = [frame.match_id, frame.market_key]
    finite = np.isfinite(frame[["line", "hk_odds", "unit", "y_unb"]]).all(axis=1)
    usable_side = finite & frame.hk_odds.gt(0) & ~frame.duplicated(KEY, keep=False)
    paired = usable_side.groupby(slot, sort=False).transform("all")
    paired &= frame.side_tag.groupby(slot, sort=False).transform("size").eq(2)
    return frame.loc[paired].copy(), {
        "excluded_rows_by_season": {str(k): int(v) for k, v in frame.loc[~paired].groupby("season").size().items()},
        "invalid_price_or_label_rows": int((~finite | frame.hk_odds.le(0)).sum()),
        "duplicate_candidate_rows": int(frame.duplicated(KEY, keep=False).sum()),
    }


def table_receipt(frame, lane, frozen_path, path, cols, *, smoke=False):
    schema = pq.read_schema(frozen_path)
    missing = set(schema.names) - set(frame)
    extras = set(frame) - set(schema.names)
    if missing or extras - {"referee_valid"}:
        raise ValueError(f"{lane} 冻结 schema 缺列 {missing}，多列 {extras}")
    expected = set(SEASONS) if not smoke else {SEASONS[0], DEV[0]}
    if frame.match_id.dtype != np.dtype("int64") or frame.match_id.le(0).any() or set(frame.season) != expected:
        raise ValueError(f"{lane} ID／赛季不符")
    kick = utc(frame.kickoff_utc)
    if (kick.ge(pd.Timestamp("2026-07-01", tz="UTC"))).any() or (utc(frame.label_available_at) < kick + pd.Timedelta(minutes=150)).any():
        raise ValueError(f"{lane} 目标季／标签成熟下限不符")
    claimed = eligible(frame, lane)
    if claimed[["line", "hk_odds", "unit", "y_unb"]].isna().any().any() or claimed.duplicated(EXACT_KEY).any():
        raise ValueError(f"{lane} 可用行缺盘口或标签／重复键")
    if lane == "big5_early":
        timestamp = utc(claimed.quote_time)
        if timestamp.isna().any() or timestamp.gt(utc(claimed.cutoff_1900_utc)).any():
            raise ValueError("早盘报价越过时点")
    table = pa.Table.from_pandas(frame[schema.names], schema=schema, preserve_index=False, safe=True)
    if path.exists():
        raise FileExistsError(path)
    pq.write_table(table, path)
    assert pq.read_schema(path).equals(schema)
    return {"data_sha256": sha256(path), "rows": len(frame), "eligible_rows": len(claimed), "columns": len(schema),
            "seasons": {str(k): int(v) for k, v in frame.season.value_counts().sort_index().items()},
            "fixtures_by_season": {str(k): int(v) for k, v in frame.groupby("season").match_id.nunique().items()},
            "schema_compatible": True, "full_features": cols}


def coverage_md(result):
    lines = ["# 五大联赛本地历史资产覆盖", "", result["coverage_scope"], "",
             "## 赛季汇总", "", "| 赛季 | 5Dollar 原始完赛 | 去重完赛 | FD | ESPN summary | 库 Elo | CSV Elo | 双边主帅 | Pitch stats |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    source_keys = ("FD", "ESPN_summary", "ClubElo_SQLite", "ClubElo_CSV", "TM_coach_both", "PitchAPI_stats")
    seasons = result["season_league"]
    for season, leagues in seasons.items():
        total = sum(record["5dollar_finished_dedup"] for record in leagues.values())
        raw = sum(record["5dollar_finished_raw"] for record in leagues.values())
        refs = [f"{sum(record['feature_family'][col]['n'] for record in leagues.values()) / total:.2%}" for col in source_keys]
        lines.append(f"| {season} | {raw:,} | {total:,} | " + " | ".join(refs) + " |")
    lines += ["", "## 盘口覆盖", "", "以下是去重完赛分母上的覆盖率，每个盘口分别以双方报价成立计数。",
              "Real_Asian 的 8 个角球方向含 2 个半场让角推算方向。5Dollar 原生真盘覆盖 6 个角球方向。",
              "Derived_Star 另有 8 个主客队全场、半场角球方向。市场价格身份按来源分账。", "",
              "| 赛季 | 联赛 | 盘口 | 5Dollar 终盘 | 19:00 | 逐笔 T−20 | 价格来源 |", "| --- | --- | --- | ---: | ---: | ---: | --- |"]
    for season, leagues in seasons.items():
        for league, info in leagues.items():
            for market, sides in info["market"].items():
                if "card" not in market and "corner" not in market:
                    continue
                side = next(iter(sides.values()))
                origin = ("model_derived" if market.startswith(("home_", "away_")) or market == "corner_asian_half" else "observed")
                values = " | ".join(f"{side[clock][origin]['rate']:.2%}" for clock in ("closing", "early_1900", "tick_t20"))
                lines.append(f"| {season} | {league} | `{market}` | {values} | {origin} |")
    lines += ["", "## 跨全期特征", "", "`common_legal_features` 表示全期有上游历史来源。逐列实际到达时点仍按清单中的历史证据等级解释。", ""]
    for lane, cols in result["common_legal_features"].items():
        excluded = result["excluded_pitch_features"][lane]
        lines += [f"### {lane}", "", ", ".join(f"`{col}`" for col in cols), "",
                  "PitchAPI 起点排除 " + ", ".join(f"`{col}`" for col in excluded) + "。",
                  "FIFA 本地窗口表起点排除 " + ", ".join(f"`{col}`" for col in result["excluded_fifa_features"][lane]) + "。", ""]
    lines += ["2019-20 和 2020-21 的 PitchAPI 特征按无来源记录。矩阵 JSON 还列出各市场方向与各特征源的联合覆盖。"]
    return "\n".join(lines) + "\n"


def diff_md(result):
    lines = ["# 基本面历史预热变化", "", result["comparison"], "", "变化率含缺失掩码变化。最大绝对差和有符号均值差只在两组均为有限值的行上计算。", ""]
    for lane, data in result["tracks"].items():
        lines += [f"## {lane}", "", f"固定样本 {data['rows']:,} 行，变化特征 {len(data['changed_features'])} 个。", "",
                  "| 特征 | 总体 | 22/23 | 23/24 | 24/25 | 25/26 | 最大绝对差 | 均值差 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for col, stats in data["features"].items():
            pct = " | ".join(f"{stats[key]['changed_rate']:.4%}" if stats[key]["changed_rate"] is not None else "—" for key in ("overall", *DEV))
            delta = " | ".join(f"{stats['overall'][key]:.6g}" if stats["overall"][key] is not None else "—" for key in ("max_abs_diff", "mean_diff"))
            lines.append(f"| `{col}` | {pct} | {delta} |")
        unchanged = data["no_retraining_needed_for_unchanged_features"]
        lines += ["", "2023-24 至 2025-26 无变化，针对这些特征无需重复训练：" + ", ".join(f"`{col}`" for col in unchanged) + "。", ""]
        evaluated = {col: s["evaluation"]["changed_rate"] for col, s in data["features"].items() if s["evaluation"]["changed"]}
        lines += [f"评价窗有变化的特征 {len(evaluated)} 个，最大变化比例 {max(evaluated.values(), default=0):.4%}。", ""]
        lines += ["| 特征族 | 评价窗单列最大变化率 | 仅增加历史预热 |", "| --- | ---: | --- |"]
        for family, group in data["evaluation_feature_families"].items():
            lines.append(f"| `{family}` | {group['max_changed_rate']:.4%} | {group['warmup_only_retraining']} |")
        lines += ["", "特征族内所有列变化率低于 1% 时，单纯增加更旧预热无需重复训练。低频幅度仍按上表逐列核对。", ""]
    lines += ["## 回看周期判断", "", "两个分支沿用现有窗口，五场阵容、五场近期率和十五场长率的长度相同。评价窗中持续变化的特征族适合先做预热消融，并按平均绝对差确认其量级。有限窗的长度变更可另做单变量实验，现有结果不足以支持全体特征一起延窗。此次只测量特征变化，未衡量预测收益。"]
    return "\n".join(lines) + "\n"


def main(smoke=False):
    if not smoke and OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"已有产物，拒绝覆盖 {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    set_process_priority_windows(True)
    progress(0, "只读加载和验证赛季范围")
    cfg, cfg_hash = load_research_base()
    settings = cfg["tracks"]
    features = {lane: settings[lane]["full_features"] for lane in TRACKS}
    if set().union(*(set(cols) for cols in features.values())) != set(FAMILY):
        raise ValueError("冻结特征与来源登记不一致")
    frozen_paths = {lane: FROZEN / settings[lane]["data_file"] for lane in TRACKS}
    for lane, path in frozen_paths.items():
        if sha256(path) != settings[lane]["data_sha256"]:
            raise ValueError(f"{lane} 冻结文件指纹不符")
    with closing(open_readonly_db(DB)) as conn:
        spine, raw = read_spine(conn)
        pre = fd_warmup(conn)
        if smoke:
            spine = spine.loc[spine.league.eq("英超") & spine.season.isin((SEASONS[0], DEV[0]))].groupby("season").head(15)
            raw = raw.loc[raw.fixture_id.isin(spine.fixture_id)]
            pre = pre.loc[pre.league.eq("英超")].groupby("season").head(12)
        quotes = archive_quotes(conn, spine)
        cov = coverage(conn, spine, raw, quotes, features)
    progress(1, "报价和特征资产矩阵计算完成")
    active = pd.concat([pre.reindex(columns=spine.columns), spine], ignore_index=True)
    active["fixture_id"] = active.fixture_id.astype("int64")
    short = spine.loc[spine.season.isin(DEV)].copy()
    manifest = {
        "research_base_config_sha256": cfg_hash, "common_markets_mcat": ["goal", "corner"],
        "common_legal_features": cov["common_legal_features"], "excluded_pitch_features": cov["excluded_pitch_features"],
        "excluded_fifa_features": cov["excluded_fifa_features"],
        "label_maturity": "m008_floor_proxy_150m", "live_clock": settings["big5_live"]["historical_proxy_note"],
        "asof_status": "LEGACY_PROOF_INCOMPLETE", "cutoff_rules": {
            "early": "逐笔 recorded_at <= 北京销售日 19:00，主要状态按决策前 mature 事件重放；训练需标签严格早于训练截止",
            "live": "J1 归档收盘代理，历史状态按赛前开球时点重放；独立 T-20 tick 覆盖见矩阵",
            "proof_gap": "缺历史逐列可得时间、独立成熟证据和目标时点首发接收凭证。冻结兼容表限历史研究。",
        },
        "schema_aliases": {"side": "side_tag", "market_name": "market", "opening_covered": "Early only"},
        "consumer_scope": "冻结 prepare 原样只接受四个 Dev 赛季和完整 ALL_20；本表保持 parquet schema，供七季球角研究入口消费。",
        "true_snapshot_evidence": "历史期五大联赛无本地 odds_snapshots / lineup_snapshots 匹配凭证。",
        "prehistory": {"fd_rows": {str(k): int(v) for k, v in pre.groupby("season").size().items()},
                       "fd_with_matched_espn_kickoff": int(pre.espn_event_id.notna().sum()),
                       "FD_date_only": "截至当日末的保守合成时刻，仅用于隔季预热"},
        "frozen_overlap": {}, "files": {},
    }
    warmup = {"comparison": "固定 2022-23 至 2025-26 球／角样本。短组从 2022-23 启动，长组开启 2017-18 至 2021-22 基本面预热；双方市场历史同步从 2022-23 起步，原窗口长度不变。Elo 是可用资产，冻结 Full 无 Elo 特征。",
              "tolerance_abs": TOL, "tracks": {}}
    with tempfile.TemporaryDirectory(prefix=".replay-", dir=OUT) as temporary:
        work = Path(temporary)
        staged = work / "deliverables"
        data = staged / "data"
        data.mkdir(parents=True)
        cold = {lane: eligible(df, lane)[[*EXACT_KEY, "season", *features[lane]]].copy()
                for lane, df in replay(short, work, "cold", DEV)}
        progress(2, "短历史双轨完成")
        for lane, df in replay(active, work, "warm", SEASONS, fundamentals_only=True):
            baseline = cold.pop(lane)
            warmed = eligible(df.loc[df.season.isin(DEV)], lane)[baseline.columns]
            warmup["tracks"][lane] = warmup_diff(baseline, warmed, features[lane])
        del baseline, warmed, df
        progress(3, "固定样本预热实测完成")
        for lane, df in replay(active, work, "hist", SEASONS):
            # PitchAPI 起点前的常数回退不能伪装成可用统计值。
            if lane == "big5_live":
                df, manifest["live_candidate_gate"] = admit_live(df)
            df.loc[df.season.isin(SEASONS[:2]), sorted(PITCH_COLUMNS & set(df.columns))] = np.nan
            df.loc[df.season.isin(SEASONS[:3]), sorted(FIFA_FULL)] = np.nan
            if lane == "big5_early":
                # Early 的冻结 Full 不使用目标场归档首发或以收盘盘口构造的事件边。
                bypass = [col for col in df if col.startswith("live_") or col.startswith("tm_")]
                df.loc[:, [*bypass, *v32_new_features.EVENT_EDGE_COLUMNS]] = np.nan
            read_columns = [*EXACT_KEY, "season", *METRICS, *features[lane]]
            if lane == "big5_early":
                read_columns.append("opening_covered")
            frozen = pd.read_parquet(frozen_paths[lane], columns=read_columns, filters=[("mcat", "in", ["goal", "corner"])])
            if smoke:
                frozen = frozen.loc[frozen.match_id.isin(df.match_id)]
            overlap = df.loc[df.season.isin(DEV)]
            manifest["frozen_overlap"][lane] = {"overall": reconcile(eligible(frozen, lane), eligible(overlap, lane), features[lane]),
                "by_season": {season: reconcile(eligible(frozen.loc[frozen.season.eq(season)], lane),
                                                 eligible(overlap.loc[overlap.season.eq(season)], lane), features[lane])
                              for season in DEV}, "frozen_rows_before_open_filter": len(frozen),
                "rebuilt_rows_before_open_filter": len(overlap)}
            file = data / f"{lane}_hist1926.parquet"
            manifest["files"][file.name] = table_receipt(df, lane, frozen_paths[lane], file, features[lane], smoke=smoke)
        progress(6, "双轨历史表和冻结交集核对完成")
        if not smoke:
            dump(staged / "asset_coverage_matrix.json", cov)
            (staged / "asset_coverage_matrix.md").write_text(coverage_md(cov), encoding="utf-8")
            warmup_conclusions(warmup)
            dump(staged / "warmup_feature_diff.json", warmup)
            (staged / "warmup_feature_diff.md").write_text(diff_md(warmup), encoding="utf-8")
            dump(data / "manifest.json", manifest)
            for item in staged.iterdir():
                item.rename(OUT / item.name)
    print(json.dumps({"smoke": smoke, "files": manifest["files"],
                      "warmup_features_changed": {key: len(val["changed_features"]) for key, val in warmup["tracks"].items()}},
                     ensure_ascii=False), flush=True)
    progress(7, "本地资产审计完成")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--smoke"]):
        raise SystemExit("用法: python -B -u scripts/audit_history_memory_assets.py [--smoke]")
    main(smoke=sys.argv[1:] == ["--smoke"])

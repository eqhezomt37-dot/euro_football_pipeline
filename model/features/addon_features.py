"""主任、稳选共用的赛前特征。仅投影主队让球行，沿用原 V3.1 旁路底表公式。"""
from contextlib import closing
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.common import open_readonly_db
from core.zc_elo import pull_elo
from model.features.multi_season_state import _parse_pitch_metrics


def _read_batches(conn, sql, ids):
    ids = list(dict.fromkeys(int(fid) for fid in ids))
    for start in range(0, len(ids), 700):
        batch = ids[start:start + 700]
        yield from conn.execute(sql.format(marks=",".join("?" for _ in batch)), batch)


def _tables(conn):
    return {name for name, in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _read_events(conn, fids, tables):
    """读取可用事件源并规范到一场多事件表，按生产来源顺序回退。"""
    sources = []
    for table in ("fixture_events", "web_odds_5d"):
        if table in tables:
            sources.append(f"SELECT fixture_id AS fid, events_json AS payload FROM {table} WHERE fixture_id IN ({{marks}})")
    if "source_raw" in tables:
        sources.append("""SELECT CAST(source_id AS INTEGER) AS fid,
            json_extract(CASE WHEN json_valid(payload) THEN payload END, '$.data.events') AS payload
            FROM source_raw WHERE source='5Dollar' AND source_id IN ({marks})""")
    # 每场只解码一次，不在 SQLite 中为每个事件反复展开整份 JSON。
    remaining = set(fids)
    records = []
    for source in sources:
        if not remaining:
            break
        for fid, raw in _read_batches(conn, source, remaining):
            if not raw:
                continue
            try:
                events = json.loads(raw)
            except (TypeError, ValueError):
                continue
            counts = {"home": [], "away": []}
            first_red = float("inf")
            valid = False
            for event in events or ():
                if not isinstance(event, dict) or event.get("team") not in counts:
                    continue
                try:
                    minute = float(event["minute"])
                except (TypeError, KeyError, ValueError):
                    continue
                valid = True
                if event.get("type") == "red_card":
                    first_red = min(first_red, minute)
                elif event.get("type") == "goal":
                    counts[event["team"]].append(minute)
            if valid:
                records.append((int(fid), min(90., max(1., first_red)),
                                sum(t < first_red for t in counts["home"]),
                                sum(t < first_red for t in counts["away"])))
                remaining.discard(int(fid))
    return pd.DataFrame(records, columns=["match_id", "ev_minutes", "home_goal", "away_goal"])


def _load_history(spine, main_db, teams):
    matches = spine.drop(columns=["home_team", "away_team"]).rename(columns={"fixture_id": "match_id", "norm_home": "home_team", "norm_away": "away_team"}).copy()
    # 脊柱本身可能也带展示队名，历史归并始终使用已归一化的球队键。
    matches = matches.loc[:, ~matches.columns.duplicated(keep="last")]
    finished = matches[matches.status.eq("finished")]
    with closing(open_readonly_db(Path(main_db))) as conn:
        tables = _tables(conn)
        events = _read_events(conn, finished.match_id.astype("int64"), tables)
        cols = ["match_id", "home_xg", "away_xg"]
        stats = pd.DataFrame(columns=cols)
        if "match_stats" in tables:
            available = {r[1] for r in conn.execute("PRAGMA table_info(match_stats)")}
            if {"fixture_id", "home_xg", "away_xg"} <= available:
                sql = "SELECT fixture_id, home_xg, away_xg FROM match_stats WHERE fixture_id IN ({marks})"
                stats = pd.DataFrame.from_records(_read_batches(conn, sql, finished.match_id), columns=cols)
        # 对手强度需要全联赛事件，xG 只涉及本批次参赛队。
        finished = finished[finished.home_team.isin(teams) | finished.away_team.isin(teams)]
        if "context_raw" in tables and "pitch_id" in finished:
            pitch, _ = _parse_pitch_metrics(conn.cursor(), set(finished.pitch_id.dropna().astype(str)) - {""})
            pitch_vals = pd.DataFrame.from_dict(pitch, orient="index").reindex(columns=cols[1:])
            fallback = finished[["match_id", "pitch_id"]].join(pitch_vals, on="pitch_id")[cols]
            stats = stats.set_index("match_id").combine_first(fallback.set_index("match_id")).reset_index()
    needed = ["match_id", "league", "season_norm", "home_team", "away_team"]
    matches = matches[needed].merge(stats, on="match_id", how="left", validate="one_to_one")
    return matches.merge(events, on="match_id", how="left", validate="one_to_one")


def goal_rates(spine, db_path, teams):
    """上游已按本批次决策时点排除未成熟场次。xG 跨季，对手强度按当季留一法。"""
    past = _load_history(spine, db_path, teams)
    sides = []
    for side, opp in (("home", "away"), ("away", "home")):
        sides.append(pd.DataFrame(dict(league=past.league, season=past.season_norm,
            team=past[side+"_team"], opponent=past[opp+"_team"], xg=past[side+"_xg"],
            xga=past[opp+"_xg"], goals=past[side+"_goal"], against=past[opp+"_goal"], mins=past.ev_minutes)))
    rows = pd.concat(sides, ignore_index=True)
    xg = rows.groupby(["league", "team"])[["xg", "xga"]].mean()
    ev = rows.loc[rows.mins.gt(0)].copy()
    league = ev.groupby("league")[["goals", "mins"]].sum()
    prior = 90 * league.goals / league.mins
    keys = ["league", "season", "team"]
    team = ev.groupby(keys)[["against", "mins"]].sum()
    ev = ev.join(team, on=["league", "season", "opponent"], rsuffix="_opp")
    # 从对手累计失球和比赛分钟里扣除双方交手这一场，避免重复使用自身结果。
    mins = ev.mins_opp - ev.mins
    rate = 90 * (ev.against_opp - ev.goals) / mins.where(mins > 0)
    ev["adjusted"] = ev.goals + (ev.league.map(prior) - rate).fillna(0.) * ev.mins / 90
    adjusted = ev.groupby(keys).adjusted.sum()
    baseline = team.index.get_level_values("league").map(prior)
    loo = (90 * adjusted + 450 * baseline) / (team.mins + 450)
    return xg, loo, prior


def attach_history(rows, spine, db_path, cutoff):
    """复用已截断的历史；不按盘口行反复查库。"""
    ah = rows.loc[rows.market_key.eq("asian_handicap") & rows.side_tag.eq("home")].copy()
    if ah.empty:
        return
    xg, loo, prior = goal_rates(spine, db_path, set(ah.home_team) | set(ah.away_team))
    for side in ("home", "away"):
        teams = ah[side+"_team"]
        stats = xg.reindex(pd.MultiIndex.from_arrays([ah.league, teams]))
        ah[side+"_xg"] = stats.xg.to_numpy()
        ah[side+"_xga"] = stats.xga.to_numpy()
        key = pd.MultiIndex.from_arrays([ah.league, ah.season, teams])
        rates = loo.reindex(key).to_numpy()
        ah[side+"_rate"] = np.where(np.isfinite(rates), rates, ah.league.map(prior).fillna(1.3))
    ah["luck_overperf_goal"] = ah.luck_overperf
    ah["xga_edge_all"] = ah.away_xga - ah.home_xga
    ah["xg_xga_matchup"] = .5 * (ah.home_xg - ah.away_xg + ah.xga_edge_all)
    ah["sos_edge_loo"] = ah.home_rate - ah.away_rate + ah.line

    # Elo 别名表使用上游原文队名。优先按场次 ID 匹配，日期只取前一日及更早。
    ids = ah.fixture_id.astype("int64")
    with closing(open_readonly_db(db_path)) as conn:
        names = {int(fid): (h, a) for table in ("fixtures", "upcoming_fixtures")
                 for fid, h, a in _read_batches(conn,
                    f"SELECT fixture_id,home_team,away_team FROM {table} WHERE fixture_id IN ({{marks}})", ids)}
        request = pd.DataFrame(dict(main_fixture_id=ids, domain="M1", cutoff_utc=pd.Timestamp(cutoff),
                                    main_home=[names[i][0] for i in ids], main_away=[names[i][1] for i in ids]))
        ratings = pull_elo(conn, request, club_only=True).set_index("main_fixture_id")
    ah["elo_mean"] = ids.map(ratings.elo_mean).fillna(0.)
    ah["elo_diff_dir"] = ids.map(ratings.club_elo_diff).fillna(0.)
    ah["elo_win_prob_gap"] = 2 / (1 + 10 ** (-ah.elo_diff_dir / 400)) - 1
    for col in ("luck_overperf_goal", "xga_edge_all", "xg_xga_matchup", "sos_edge_loo",
                "elo_mean", "elo_diff_dir", "elo_win_prob_gap"):
        rows.loc[ah.index, col] = ah[col].astype(float)

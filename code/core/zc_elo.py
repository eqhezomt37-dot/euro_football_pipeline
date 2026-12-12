"""传足训练与实盘共用的赛前 Elo 匹配。只读调用方传入的主库连接。"""
import json
from pathlib import Path
import re

import pandas as pd

from core.team_lookup import name_key

ROOT = Path(__file__).resolve().parents[2]


def _normal_elo(value):
    return re.sub(r"[^a-z0-9]", "", name_key(value))


def _asof_elo(rows, source, side, key, date, rating):
    known = rows.loc[rows[side].notna(), [side, "asof_day"]].rename(columns={side: key}).copy()
    known["pos"] = known.index
    # 每天只有日期精度，因此严禁将同日快照误当成当晚已有。
    values = pd.merge_asof(known.sort_values("asof_day"), source.sort_values(date),
                           left_on="asof_day", right_on=date, by=key, allow_exact_matches=False)
    return values.set_index("pos")[rating].reindex(rows.index)


def pull_elo(main, requests, *, club_only=False):
    """俱乐部只用 ClubElo，国家队只用 eloratings 赛前字段，缺失以 NaN 保留。"""
    aliases = json.loads((ROOT / "data/reference/elo_team_aliases.json").read_text(encoding="utf-8-sig"))
    only = requests.dropna(subset=["main_fixture_id", "cutoff_utc"]).drop_duplicates(["main_fixture_id", "cutoff_utc"]).copy()
    only["asof_day"] = only.cutoff_utc.dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    club = only.loc[only.domain.isin(("M1", "M2", "M3"))].copy()
    national = only.loc[only.domain.eq("M4")].copy()

    rows = pd.read_sql_query("SELECT snapshot_date, club, elo FROM elo_club_ratings", main)
    club_aliases = aliases["club_aliases"]
    source_to_group = {raw: group for group, names in club_aliases.items() if isinstance(names, list) for raw in names}
    priority = {raw: i for names in club_aliases.values() if isinstance(names, list) for i, raw in enumerate(names)}
    rows["club_key"] = rows.club.map(source_to_group).fillna(rows.club)
    rows["priority"] = rows.club.map(priority).fillna(0)
    rows["snapshot_date"] = pd.to_datetime(rows.snapshot_date).astype("datetime64[ns]")
    rows = rows.sort_values("priority", kind="stable").drop_duplicates(["snapshot_date", "club_key"])
    names = pd.DataFrame({"raw": pd.unique(pd.concat([rows.club, rows.club_key]))})
    names["club_key"] = names.raw.map(source_to_group).fillna(names.raw)
    names["norm"] = names.raw.map(_normal_elo)
    names = names[["norm", "club_key"]].drop_duplicates()
    unique = names.loc[~names.norm.duplicated(keep=False)].set_index("norm").club_key.to_dict()
    solved = {name: source_to_group.get(value, value) if isinstance(value, str)
              else name if isinstance(value, list) else None for name, value in club_aliases.items()}
    prefixes = ("1fc", "afc", "vfb", "vfl", "tsg", "rcd", "rsc", "fc", "ac", "sc", "cf",
                "cd", "ud", "sd", "sv", "as", "ss", "us", "fk", "sk", "nk", "pk")
    for name in set(club.main_home) | set(club.main_away):
        if name not in solved:
            normalized = _normal_elo(name)
            stripped = next((normalized[len(p):] for p in prefixes if normalized.startswith(p)
                             and len(normalized) > len(p) + 3), normalized)
            solved[name] = unique.get(normalized) or unique.get(stripped)
    club["home_key"] = club.main_home.map(solved)
    club["away_key"] = club.main_away.map(solved)
    home = _asof_elo(club, rows, "home_key", "club_key", "snapshot_date", "elo")
    away = _asof_elo(club, rows, "away_key", "club_key", "snapshot_date", "elo")
    club["club_elo_diff"] = home - away
    if club_only:
        # 五大早盘同时需要水平与差值，严格使用决策日之前的同一对快照。
        club["elo_mean"] = (home + away) / 2
        return club[["main_fixture_id", "cutoff_utc", "club_elo_diff", "elo_mean"]]

    codes = pd.read_sql_query("SELECT team_code,team_name,aliases FROM elo_national_teams", main)
    code_names = codes.assign(name=(codes.team_code + "|" + codes.team_name + "|" + codes.aliases.fillna("")).str.split("|"))
    code_names = code_names.explode("name").assign(normalized=lambda x: x.name.map(_normal_elo))
    code_names = code_names.loc[code_names.normalized.ne(""), ["normalized", "team_code"]].drop_duplicates()
    resolve = code_names.loc[~code_names.normalized.duplicated(keep=False)].set_index("normalized").team_code.to_dict()
    resolve.update({_normal_elo(key): code for key, code in aliases["national_aliases"].items()})
    national["home_key"] = national.main_home.map(_normal_elo).map(resolve)
    national["away_key"] = national.main_away.map(_normal_elo).map(resolve)
    events = pd.read_sql_query(
        "SELECT match_date,team1_code,team2_code,team1_elo_pre,team2_elo_pre,is_neutral FROM elo_national_matches", main)
    events["match_date"] = pd.to_datetime(events.match_date).astype("datetime64[ns]")
    sides = pd.concat([
        events[["match_date", "is_neutral", "team1_code", "team2_code", "team1_elo_pre", "team2_elo_pre"]]
        .rename(columns={"team1_code": "home_key", "team2_code": "away_key",
                         "team1_elo_pre": "home_elo", "team2_elo_pre": "away_elo"}),
        events[["match_date", "is_neutral", "team1_code", "team2_code", "team1_elo_pre", "team2_elo_pre"]]
        .rename(columns={"team2_code": "home_key", "team1_code": "away_key",
                         "team2_elo_pre": "home_elo", "team1_elo_pre": "away_elo"}),
    ], ignore_index=True).drop_duplicates()
    grouped = sides.groupby(["match_date", "home_key"]).home_elo.agg(["min", "max"]).reset_index()
    rated = grouped.loc[grouped["min"].eq(grouped["max"])].rename(columns={"home_key": "team", "min": "elo"})
    national["national_elo_diff"] = (
        _asof_elo(national, rated, "home_key", "team", "match_date", "elo")
        - _asof_elo(national, rated, "away_key", "team", "match_date", "elo")
    )
    # 官方本场 pre 分数仅在切点与比赛同 UTC 日且队名日期唯一时使用，
    # 早于比赛日的传足快照采用上面的历史 pre 分数，防止纳入中间比赛。
    match_keys = ["match_date", "home_key", "away_key"]
    exact = sides.loc[~sides.duplicated(match_keys, keep=False)]
    national["match_date"] = national.kickoff_utc.dt.tz_localize(None).dt.normalize()
    national = national.merge(exact, on=match_keys, how="left", validate="many_to_one")
    same_day = national.asof_day.eq(national.match_date)
    national["national_elo_diff"] = (national.home_elo - national.away_elo).where(same_day).fillna(national.national_elo_diff)
    national["national_neutral"] = national.is_neutral.where(same_day)

    keys = ["main_fixture_id", "cutoff_utc"]
    return pd.concat([club[keys + ["club_elo_diff"]], national[keys + ["national_elo_diff", "national_neutral"]]])

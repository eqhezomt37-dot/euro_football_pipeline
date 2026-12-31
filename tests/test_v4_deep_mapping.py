"""V4 快照的完整性、来源命名空间与实际消费名单；不访问主库。"""
import json
import sqlite3
from contextlib import closing

import pytest

from model.features.v2_schedule_reader import (
    db_match_xi, discover_sales_day_matches, strict_match_xi, strict_snapshot_xi, validate_bound_xi,
)


KO = "2025-01-15T20:00:00+00:00"
AT = "2025-01-15T19:40:00+00:00"


def source(src="ESPN", sid=7):
    fid = "401234567" if src == "ESPN" else "vendor-fixture"
    obj = {"match_id": fid, "home_team": {"name": "Arsenal"}, "away_team": {"name": "Chelsea"}}
    for side, offset in (("home", 0), ("away", 11)):
        players = [{"player_id": str(101+i+offset) if src == "ESPN" else f"p_{i+offset}",
                    "position_id": 11 if i == 0 else 1, "shirt_number": str(i+1),
                    "name": f"Player {side} {i}"} for i in range(11)]
        obj[side] = {"confirmed": True, "formation": "4-3-3", "starters": players}
    return dict(id=sid, source=src, league="英超", source_fixture_identifier=fid,
                kickoff_utc=KO, collected_at=AT, raw_payload=json.dumps(obj))


def match(row):
    raw = json.loads(row["raw_payload"])
    m = {"fixture_id": 4300100200, "home": "Arsenal", "away": "Chelsea", "league": "英超", "kickoff_utc": KO,
         "lineup_provider": row["source"], "lineup_snapshot_id": row["id"], "lineup_fixture_id": raw["match_id"],
         "lineup_collected_at": AT, "lineup_status": "confirmed", "lineup_mapping_status": "canonical_espn",
         "lineup_source": row["source"]}
    for side, offset in (("home", 0), ("away", 11)):
        m[side + "_xi"] = [(str(101+i+offset), i==0) for i in range(11)]
        m[side + "_gk"] = str(101 + offset)
        m[side + "_formation"] = raw[side]["formation"]
    return m


def change(row, edit):
    obj = json.loads(row["raw_payload"])
    edit(obj)
    return {**row, "raw_payload": json.dumps(obj)}


def test_native_ids_gks_full_confirmation_and_reordered_consumption():
    r = source()
    m = match(r)
    assert strict_match_xi(m)
    assert strict_snapshot_xi("ESPN", json.loads(r["raw_payload"]))["home"]["gk"] == "101"
    validate_bound_xi(m, [r])
    m["home_xi"] = list(reversed(m["home_xi"]))
    validate_bound_xi(m, [r])  # 模型消费本侧集合，不把展示序当战术含义


@pytest.mark.parametrize("edit", [
    lambda o: o["home"].update(confirmed="false"),
    lambda o: o["away"].update(confirmed=False),
    lambda o: o["home"]["starters"].pop(),
    lambda o: o["home"]["starters"].append(dict(o["home"]["starters"][-1], player_id="9999")),
    lambda o: o["home"]["starters"][0].update(position_id=1),
    lambda o: o["home"]["starters"][1].update(position_id=11),
    lambda o: o["home"]["starters"][8].update(player_id="Jonathan Doe"),
    lambda o: o["home"]["starters"][2].update(player_id="p_external"),
    lambda o: o["home"]["starters"][1].update(player_id="101"),
    lambda o: o["away"]["starters"][2].update(player_id="105"),
    lambda o: o["away"]["starters"][2].update(player_id="000105"),
    lambda o: o["away"]["starters"][2].update(player_id=True),
])
def test_bad_raw_is_missing_not_partial_or_known_id_fallback(edit):
    row = change(source(), edit)
    assert strict_snapshot_xi("ESPN", json.loads(row["raw_payload"])) is None
    with pytest.raises(ValueError):
        validate_bound_xi(match(source()), [row])


@pytest.mark.parametrize("edit", [
    lambda m: m.update(home_gk="102"),
    lambda m: m["home_xi"].__setitem__(1, ("99999", False)),
    lambda m: m["home_xi"].__setitem__(1, ("102", True)),
    lambda m: m["home_xi"].__setitem__(1, ("102", "False")),
    lambda m: m.update(home_xi=m["away_xi"], away_xi=m["home_xi"],
                       home_gk=m["away_gk"], away_gk=m["home_gk"]),
    lambda m: m.update(lineup_status="predicted"),
    lambda m: m.update(lineup_mapping_status="guessed"),
    lambda m: m.update(lineup_source="PitchAPI"),
    lambda m: m.update(lineup_snapshot_id=8),
    lambda m: m.update(lineup_fixture_id="different-source-fixture"),
    lambda m: m.update(espn_match_id="another-espn-event"),
    lambda m: m.update(lineup_collected_at="2025-01-15T19:39:00Z"),
    lambda m: m.update(home="Chelsea", away="Arsenal"),
    lambda m: m.update(league="西甲"),
    lambda m: m.update(home_formation="1-2-7"),
])
def test_used_roster_cannot_borrow_a_complete_but_unrelated_document(edit):
    r = source(); m = match(r); edit(m)
    with pytest.raises(ValueError):
        validate_bound_xi(m, [r])


@pytest.mark.parametrize("src", ["API-Football", "PitchAPI"])
def test_non_espn_bare_ids_or_names_never_promoted_without_independent_same_fixture(src):
    espn, raw = source(), source(src, sid=9)
    m = match(raw)
    assert strict_snapshot_xi(src, json.loads(raw["raw_payload"])) is None
    with pytest.raises(ValueError):
        validate_bound_xi(m, [raw])
    validate_bound_xi(m, [raw, espn])
    # 即使外源数字碰巧等于全部 ESPN ID，撤掉 ESPN 人证后仍不可用。
    collision = {**raw, "raw_payload": json.dumps({**json.loads(espn["raw_payload"]), "match_id":"vendor-fixture"})}
    with pytest.raises(ValueError):
        validate_bound_xi(m, [collision])
    mismatch = change(raw, lambda o:o["away"]["starters"][2].update(shirt_number="98"))
    with pytest.raises(ValueError):
        validate_bound_xi(m, [mismatch, espn])
    with pytest.raises(ValueError):
        validate_bound_xi(m,[raw,{**espn,"kickoff_utc":"2025-01-16T20:00:00Z"}])
    with pytest.raises(ValueError):
        validate_bound_xi(m, [raw, {**espn, "source":"Transfermarkt"}])


def write_row(db, r):
    db.execute("INSERT INTO lineup_snapshots VALUES (?,?,?,?,?,?,?)",
               [r[k] for k in ("id","source","league","source_fixture_identifier","kickoff_utc","collected_at","raw_payload")])


def test_native_reader_exact_cutoff_stale_correction_and_equal_time_conflict():
    r=source(); m=match(r)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE lineup_snapshots(id INTEGER PRIMARY KEY, source, league, fixture_id, kickoff_utc,collected_at,payload)")
        write_row(db, r)
        assert db_match_xi(db, m, AT)
        assert not db_match_xi(db, m, "2025-01-15T19:39:59Z")
        assert not db_match_xi(db, dict(m, lineup_snapshot_id=777), AT)
        assert not db_match_xi(db, dict(m, home_xi=[("999", False)]*11), AT)
        late = change(r, lambda o:o["home"]["starters"][2].update(player_id="2345"))
        write_row(db, dict(late,id=8,collected_at="2025-01-15T19:41:00Z"))
        assert db_match_xi(db,m,AT) and not db_match_xi(db,m,"2025-01-15T19:41:00Z")
        write_row(db,dict(late,id=9,collected_at=AT))
        assert not db_match_xi(db,m,AT)


def test_empty_and_gk_only_are_distinct():
    validate_bound_xi({"lineup_status":"missing"}, [])
    with pytest.raises(ValueError):
        validate_bound_xi({"lineup_status":"missing","home_gk":"101"}, [])
    with pytest.raises(ValueError):
        validate_bound_xi({"lineup_status":"confirmed"}, [])

@pytest.mark.parametrize("mode", ["valid", "missing_goalkeeper", "late_change", "foreign_only"])
def test_optin_discovery_binds_original_without_changing_legacy(tmp_path, mode):
    from datetime import date, datetime
    path = tmp_path / "lineup.sqlite"
    first = source() if mode != "foreign_only" else source("PitchAPI")
    if mode == "missing_goalkeeper":
        first = change(first, lambda o: o["away"]["starters"][0].update(position_id=1))
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE lineup_snapshots(id INTEGER PRIMARY KEY, source, league, fixture_id, kickoff_utc, collected_at, payload)")
        db.execute("CREATE TABLE upcoming_fixtures(league,fixture_id,kickoff_utc,home_team,away_team)")
        db.execute("INSERT INTO upcoming_fixtures VALUES (?,?,?,?,?)", ("英超", "4300100200", KO, "Arsenal", "Chelsea"))
        write_row(db, first)
        if mode == "late_change":
            write_row(db, {**change(first, lambda o:o["home"].update(confirmed=False)),
                           "id":8, "collected_at": "2025-01-15T19:41:00Z"})
        db.commit()
    day, at = date(2025,1,15), datetime.fromisoformat(AT)
    state = {"max_round_by_league": {}, "odds_rows": [], "match_by_id": {}}
    old = discover_sales_day_matches(day,state,db_path=path,as_of_utc=at)[0]
    new = discover_sales_day_matches(day,state,db_path=path,as_of_utc=at,strict_lineups=True)[0]
    assert "lineup_provider" not in old and "lineup_mapping_status" not in old
    if mode in ("valid", "late_change"):
        assert new["lineup_provider"] == "ESPN" and new["lineup_snapshot_id"] == 7
        assert new["lineup_fixture_id"] == "401234567" and new["lineup_mapping_status"] == "canonical_espn"
        with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
            assert db_match_xi(db,new,AT)
    else:
        assert new["lineup_mapping_status"] == "missing" and new["lineup_status"] == "missing"
        assert new["home_xi"] is None and new["away_xi"] is None
        if mode == "missing_goalkeeper":
            assert old["lineup_status"] == "confirmed"  # 冻结 V3.4 不无声重解释


def test_same_normalized_name_or_placeholder_does_not_verify_foreign_shirts():
    r, peer = source("PitchAPI",9), source()
    for alias in ("UNKNOWN", "A", "same name"):
        def ambiguous(o):
            for p in o["home"]["starters"]:
                p["name"] = alias
        r2, peer2 = change(r, ambiguous), change(peer, ambiguous)
        with pytest.raises(ValueError):
            validate_bound_xi(match(r2), [r2,peer2])

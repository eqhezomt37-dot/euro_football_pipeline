import json
import sqlite3

from app.audit_data import classify, inspect_db, main


def test_new_exception_is_found_and_exact_ledger_entry_releases_it(tmp_path):
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE context_raw (source TEXT, match_id TEXT, kind TEXT, payload TEXT)')
    conn.execute('INSERT INTO context_raw VALUES (?,?,?,?)', (
        'ESPN', '746714', 'fixture',
        json.dumps({'id': '746714', 'date': '2026-05-17T19:00Z',
                    'status': {'type': {'name': 'STATUS_ABANDONED'}}}),
    ))
    findings = inspect_db(conn, root=tmp_path)
    issue = next(item for item in findings if item['id'] == 'espn-abandoned-746714')
    assert classify(findings, {'entries': []})['NEW_ISSUES'] == [issue]

    ledger = {'entries': [{'id': issue['id'], 'category': issue['category'],
                           'match_key': issue['match_key'], 'check': True}]}
    report = classify(findings, ledger)
    assert report['NEW_ISSUES'] == []
    assert report['KNOWN_EXCEPTIONS_MATCHED'] == [issue]
    conn.close()


def test_missing_exact_exception_is_stale():
    ledger = {'entries': [{'id': 'known', 'category': '比赛状态',
                           'match_key': 'ESPN|x|2026-01-01|STATUS_ABANDONED', 'check': True}]}
    report = classify([], ledger)
    assert [item['id'] for item in report['STALE_EXCEPTIONS']] == ['known']


def test_betarchives_main_bad_odds_and_nullable_pinnacle_and_unknown_status(tmp_path):
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE betarchives_odds (match_slug TEXT, market TEXT, line REAL, is_main INTEGER, opening REAL, closing REAL)')
    conn.execute("INSERT INTO betarchives_odds VALUES ('s1', 'corners', 9.5, 1, 1.0, 1.85)")
    conn.execute('CREATE TABLE fd_matches (match_id TEXT, pc_o25 REAL, pc_u25 REAL)')
    conn.execute("INSERT INTO fd_matches VALUES ('m1', 0.0, NULL)")
    conn.execute('CREATE TABLE context_raw (source TEXT, match_id TEXT, kind TEXT, payload TEXT)')
    conn.execute('INSERT INTO context_raw VALUES (?,?,?,?)', (
        'ESPN', '999', 'fixture',
        json.dumps({'id': '999', 'date': '2026-10-01T12:00Z',
                    'status': {'type': {'name': 'STATUS_WEIRD_NEW'}}}),
    ))
    ids = {item['id'] for item in inspect_db(conn, root=tmp_path)}
    assert 'betarchives-main-odds-bad' in ids
    assert 'fd-pinnacle-bad-odds' in ids
    assert 'unknown-match-status' in ids
    conn.close()


def test_audit_detects_big5_duplicate_matchup_and_updated_bl2_baseline(tmp_path):
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, league_id INTEGER, season TEXT, status TEXT, home_team TEXT, away_team TEXT)')
    conn.execute('CREATE TABLE fixture_odds (fixture_id INTEGER PRIMARY KEY)')
    # 五大联赛 686337048(德甲) 同赛季同主客出现 2 场完赛（串类杯赛信号）
    conn.execute("INSERT INTO fixtures VALUES (1, 686337048, '25/26', 'finished', 'Bayer Leverkusen', 'Bayern Munich')")
    conn.execute("INSERT INTO fixtures VALUES (2, 686337048, '25/26', 'finished', 'Bayer Leverkusen', 'Bayern Munich')")
    # 德乙 25/26 fixture_odds 仅 1 场 < 304
    conn.execute("INSERT INTO fixtures VALUES (3, 2408766419, '25/26', 'finished', 'Club A', 'Club B')")
    conn.execute('INSERT INTO fixture_odds VALUES (3)')

    findings = inspect_db(conn, root=tmp_path)
    ids = {item['id'] for item in findings}
    assert 'big5-duplicate-matchup' in ids
    assert 'bundesliga2-2526-odds-count' in ids
    conn.close()


def test_audit_profile_text_and_json_are_read_only(tmp_path, capsys):
    db = tmp_path / 'profile.sqlite3'
    conn = sqlite3.connect(db)
    conn.execute('CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, league_id INTEGER, season TEXT)')
    conn.execute('INSERT INTO fixtures VALUES (1, 4160026622, ?)', ('25/26',))
    conn.execute('CREATE INDEX idx_profile_fixture ON fixtures(league_id, season)')
    conn.commit()
    conn.close()
    ledger = tmp_path / 'ledger.json'
    ledger.write_text(json.dumps({'entries': []}), encoding='utf-8')

    assert main(['--profile', '--db', str(db), '--ledger', str(ledger)]) == 0
    assert 'season_league_coverage' in capsys.readouterr().out
    before = db.stat().st_mtime_ns
    assert main(['--profile', '--json', '--db', str(db), '--ledger', str(ledger)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['profile']['table_rows']['fixtures'] == 1
    assert report['profile']['secondary_indexes'][0]['name'] == 'idx_profile_fixture'
    assert report['profile']['season_league_coverage']['英超']['25/26'] == 1
    assert db.stat().st_mtime_ns == before


def test_audit_detects_fixtures_multi_team_id_drift(tmp_path):
    conn = sqlite3.connect(':memory:')
    conn.execute('CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, league_id INTEGER, home_id INTEGER, away_id INTEGER, home_team TEXT, away_team TEXT)')
    conn.execute("INSERT INTO fixtures VALUES (1, 4212821298, 1293297733, 2, 'Athletic Club', 'Real Madrid')")
    conn.execute("INSERT INTO fixtures VALUES (2, 4212821298, 908465535, 2, 'Athletic Club', 'Real Madrid')")
    ids = {item['id'] for item in inspect_db(conn, root=tmp_path)}
    assert 'fixtures-multi-team-id' in ids


def test_finished_revision_tracks_real_changes_only(tmp_path):
    from core.common import connect, save_fixture

    conn = connect(tmp_path / 'football.sqlite3')
    match = {'id': 12, 'status': 'scheduled', 'kickoff_utc': '2026-12-01T18:00:00Z',
             'teams': {'home': {'id': 1}, 'away': {'id': 2}}, 'goals': {'home': 0, 'away': 0}}
    save_fixture(conn, match, '26/27')
    # 赛前改期、同一时刻的不同时区写法及重复同步都不应制造漂移告警。
    match.update(status='finished', kickoff_utc='2026-12-01T19:00:00Z')
    save_fixture(conn, match, '26/27')
    match.update(kickoff_utc='2026-12-02T03:00:00+08:00')
    save_fixture(conn, match, '26/27')
    match.update(kickoff_utc='2026-12-01T18:30:00Z')
    match['teams']['away']['id'] = 3
    save_fixture(conn, match, '26/27')
    save_fixture(conn, match, '26/27')
    revisions = [r for r in inspect_db(conn) if r['id'] == 'finished-fixture-revision']
    assert len(revisions) == 1
    assert '18:30:00Z' in revisions[0]['detail'] and '客队 ID 2 → 3' in revisions[0]['detail']
    conn.rollback()
    assert not conn.execute('SELECT * FROM fixture_revisions').fetchall()
    conn.close()
    conn.close()

import sys
import csv
import json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'code'))
from export import big5_report
from core import common
from core import team_lookup


def test_translate_name_prefers_single_chinese_name(monkeypatch):
    monkeypatch.setattr(team_lookup, '_NAME_MAP', None)
    monkeypatch.setattr(team_lookup, 'NAME_CONFLICTS', [])
    assert team_lookup.translate_name('Manchester United') == '曼联'
    assert team_lookup.translate_name('曼联') == '曼联'
    # 查不到的名称原样返回，避免低级别杯赛球队变成空值
    assert team_lookup.translate_name('CD San José') == 'CD San José'


def test_translate_fixture_keeps_separator(monkeypatch):
    monkeypatch.setattr(team_lookup, '_NAME_MAP', None)
    assert team_lookup.translate_fixture('Blackburn Rovers at Burnley') == '布莱克本 at 伯恩利'
    assert team_lookup.translate_fixture('狼队 vs 布莱克本') == '狼队 vs 布莱克本'


def test_big5_matches_duplicates_and_bench(tmp_path, monkeypatch):
    monkeypatch.setattr(common, 'DB', tmp_path / 'test.db')
    monkeypatch.setattr(common, 'OUT', tmp_path / 'output')

    def fixture(mid, date, home, away, hg, ag):
        return {'id': mid, 'kickoff_utc': date,
                'teams': {'home': {'id': home, 'name': home}, 'away': {'id': away, 'name': away}},
                'round': 1, 'events': ([{'type': 'corner', 'minute': 8, 'team': 'away', 'count': 1},
                                         {'type': 'yellow_card', 'minute': 12, 'team': 'home', 'count': 1}]
                                        if mid != 3 else []),
                'goals': {'home': hg, 'away': ag, 'half_home': 0, 'half_away': 0},
                'corners': {'home': 5, 'away': 4, 'half_home': 2, 'half_away': 1},
                'cards': {'home': {'yellow': 1, 'red': 0}, 'away': {'yellow': 0, 'red': 0}},
                'odds': {'corner_line': {'closing': 9.5}, 'corner_asian': {'closing': -1},
                         'corner_line_half': {'closing': 4.5}, 'card_line': {'closing': 4.5},
                         'card_asian': {'closing': 0}, 'goal_line': {'closing': 2.75},
                         'asian_handicap': {'closing': -0.5}, 'goal_line_half': {'closing': 1.25},
                         'asian_handicap_half': {'closing': -0.25}}, 'statistics': {}}

    def espn(mid, date, home, away, hg, ag):
        competitors = [{'homeAway': side, 'id': team, 'score': str(score)}
                       for side, team, score in [('home', home, hg), ('away', away, ag)]]
        stats = [{'name': 'accuratePasses', 'displayValue': '8'}, {'name': 'totalPasses', 'displayValue': '10'},
                 {'name': 'yellowCards', 'displayValue': '2'}]
        return {'event': {'id': mid, 'date': date, 'competitions': [{'competitors': competitors}]},
                'summary': {'gameInfo': {'officials': [{'position': {'name': 'Referee'}, 'displayName': 'Ref'}]},
                            'keyEvents': [{'type': {'type': 'substitution'}, 'team': {'id': home},
                                           'clock': {'displayValue': "90'+2'"}, 'participants': [
                                               {'athlete': {'id': '77', 'displayName': 'Bench Player'}},
                                               {'athlete': {'id': '78', 'displayName': 'Starter'}}]}],
                            'boxscore': {'teams': [{'homeAway': side, 'statistics': stats} for side in ('home', 'away')]},
                            'rosters': [{'team': {'id': home}, 'formation': '4-3-3', 'roster': [
                                {'athlete': {'id': '77', 'displayName': 'Bench Player'}, 'starter': False,
                                 'formationPlace': '0', 'stats': [{'name': 'appearances', 'value': 0.0}]}]}]}}

    with common.connect() as db:
        db.execute('CREATE TABLE source_raw (source TEXT, league TEXT, season TEXT, payload TEXT)')
        entries = [
            ('5Dollar', {'data': fixture(1, '2026-01-01T19:45:00+00:00', '甲队', '乙队', 1, 0)}),
            ('5Dollar', {'data': fixture(2, '2026-01-01T20:00:00+00:00', '甲队', '乙队', 1, 0)}),
            ('5Dollar', {'data': fixture(3, '2026-01-08T20:00:00+00:00', '乙队', '甲队', 0, 1)}),
            ('ESPN', espn('11', '2026-01-01T20:00:00Z', 'A', 'B', 1, 0)),
            ('ESPN', espn('12', '2026-01-08T20:00:00Z', 'B', 'A', 0, 1)),
        ]
        db.executemany('INSERT INTO source_raw VALUES (?,?,?,?)',
                       [(source, '西甲', '26/27', json.dumps(payload, ensure_ascii=False)) for source, payload in entries])
        markets, matches, players = big5_report.big5_rows(db)
        assert len(markets) == len(matches) == len(players) == 2
        assert markets[0]['5Dollar比赛ID'] == 2
        assert markets[0]['5Dollar重复比赛ID'] == '1'
        assert markets[0]['半场主让角*'] == -0.5
        assert markets[0]['半场主队角大小*'] == 2.5
        assert markets[0]['主队角大小*'] == 5.25
        assert markets[0]['主队牌大小*'] == 2.25
        for total, home, away in (('全场角大小', '主队角大小*', '客队角大小*'),
                                  ('全场牌大小', '主队牌大小*', '客队牌大小*'),
                                  ('半场角大小', '半场主队角大小*', '半场客队角大小*'),
                                  ('全场球大小', '主队球大小*', '客队球大小*'),
                                  ('半场球大小', '半场主队球大小*', '半场客队球大小*')):
            assert markets[0][home] + markets[0][away] == markets[0][total]
        assert markets[0]['主队球大小*'] == 1.75
        assert markets[0]['半场主队球大小*'] == 0.75
        assert '主队预期进球xG' not in matches[0]
        assert matches[0]['轮次'] == 1 and matches[0]['裁判'] == 'Ref' and matches[0]['主队阵型'] == '4–3–3'
        assert matches[0]['对阵'] == '甲队 vs 乙队'
        assert matches[0]['主队下半场进球'] == 1 and matches[0]['主队下半场角球'] == 3
        assert '观众人数' not in matches[0]
        assert json.loads(matches[0]['角球事件JSON'])[0]['主客'] == '客队'
        assert json.loads(matches[0]['罚牌事件JSON'])[0]['类型'] == '黄牌'
        assert '主队角球事件0/汇总5' in matches[0]['角球事件核对']
        assert matches[0]['罚牌事件核对'] == '一致'
        assert json.loads(matches[1]['角球事件JSON']) == []
        assert '主队角球事件0/汇总5' in matches[1]['角球事件核对']
        assert matches[0]['主队传球成功率'] == 80
        assert '主队黄牌 1/2' in matches[0]['统计差异（5Dollar/ESPN）']
        assert players[0]['球员原名'] == 'Bench Player' and players[0]['出场'] == 0
        assert players[0]['是否首发'] is False
        assert players[0]['阵型位置'] == '0' and players[0]['换入时间'] == "90'+2'"
        assert players[0]['换下球员'] == 'Starter'
        # 同一比赛的进阶响应可能顺序不同，按球队 ID 区分主客并保留真零值。
        from core import pitch_data

        def pitch_response(url, **kwargs):
            class Response:
                ok = True

                def json(self):
                    if url.endswith('/leagues/l_0ErfuF/matches'):
                        return {'data': {'matches': [{
                            'id': 'm_test', 'status': 'finished', 'time_utc': '2026-01-01T20:00:00Z',
                            'score_home': 1, 'score_away': 0, 'home_team': {'id': 'a'}, 'away_team': {'id': 'b'},
                        }]}}
                    if url.endswith('/advanced'):
                        return {'data': {'match_id': 'm_test', 'teams': [
                            {'team': {'id': 'b'}, 'defending': {'ppda': 19}},
                            {'team': {'id': 'a'}, 'defending': {'ppda': 8, 'high_turnovers': 0}},
                        ]}}
                    return {'data': {'match_id': 'm_test', 'home_team': {'id': 'a'}, 'away_team': {'id': 'b'},
                                     'periods': [{'period': 'All', 'groups': [{'items': [
                                         {'key': 'big_chance', 'home': '2', 'away': '0'},
                                     ]}]}]}}
            return Response()

        monkeypatch.setattr(pitch_data.requests, 'get', pitch_response)
        big5_report.report_big5(db, 'test-key')
        assert db.execute('SELECT COUNT(*) FROM match_links').fetchone()[0] == 2
        assert db.execute('SELECT COUNT(*) FROM pitch_raw').fetchone()[0] == 2
        big5_dir = common.OUT / '五大联赛'
        assert len(list(big5_dir.glob('*.csv'))) == 3
        with next(big5_dir.glob('02_*.csv')).open(encoding='utf-8-sig', newline='') as stream:
            first, second = csv.DictReader(stream)
        assert first['主队PPDA'] == '8' and first['客队PPDA'] == '19'
        assert first['主队前场夺回球权'] == '0' and first['客队重大机会'] == '0'
        assert second['主队PPDA'] == '' and second['客队重大机会'] == ''
        columns = list(first)
        assert columns.index('客队全场角球') == columns.index('主队全场角球') + 1
        missing_events = fixture(3, '2026-01-08T20:00:00+00:00', '乙队', '甲队', 0, 1)
        del missing_events['events']
        db.execute("UPDATE source_raw SET payload=? WHERE source='5Dollar' AND json_extract(payload, '$.data.id')=3",
                   (json.dumps({'data': missing_events}, ensure_ascii=False),))
        _, matches, _ = big5_report.big5_rows(db)
        assert matches[1]['角球事件JSON'] is None
        assert '缺少数据' in matches[1]['角球事件核对']


def test_pitch_link_handles_small_time_difference():
    from core.pitch_data import pitch_links

    def local(match_id, date, home, away):
        return {'比赛ID': match_id, '联赛': '西甲', '开赛UTC': date,
                '主队': home, '客队': away, '主队全场进球': 2, '客队全场进球': 1}

    def remote(match_id, date, home, away):
        return {'id': match_id, 'status': 'finished', 'time_utc': date,
                'home_team': {'id': home}, 'away_team': {'id': away}, 'score_home': 2, 'score_away': 1}

    rows = [local('1', '2026-08-01T19:00Z', '甲', '丙'),
            local('2', '2026-08-02T19:00Z', '乙', '丁'),
            local('3', '2026-08-03T19:00Z', '甲', '乙')]
    games = [remote('a', '2026-08-01T19:00Z', 'A', 'C'),
             remote('b', '2026-08-02T19:00Z', 'B', 'D'),
             remote('c', '2026-08-03T19:05Z', 'A', 'B'),
             remote('d', '2026-08-03T19:05Z', 'C', 'D')]
    assert pitch_links(rows, '西甲', games)['3']['id'] == 'c'
    games[2]['score_home'] = 1
    assert '3' not in pitch_links(rows, '西甲', games)


def test_pitch_referee_fills_missing_and_checks_teams(tmp_path, monkeypatch):
    from core import pitch_data

    monkeypatch.setattr(common, 'DB', tmp_path / 'test.db')
    with common.connect() as db:
        db.execute('CREATE TABLE pitch_raw (match_id TEXT, pitch_id TEXT, kind TEXT, payload TEXT, fetched_at TEXT, PRIMARY KEY (match_id, kind))')
        advanced = {'home_id': 'a', 'raw': {'data': {'teams': [{'team': {'id': 'a'}}, {'team': {'id': 'b'}}]}}}
        db.executemany('INSERT INTO pitch_raw VALUES (?,?,?,?,?)', [
            (match_id, pitch_id, 'advanced', json.dumps(advanced), 'now')
            for match_id, pitch_id in [('missing', 'good'), ('invalid', 'bad'), ('existing', 'keep')]
        ])

        def response(url, **kwargs):
            class Response:
                ok = True
                def json(self):
                    pitch_id = url.rsplit('/', 1)[-1]
                    return {'data': {'id': pitch_id, 'home_team': {'id': 'a'},
                                     'away_team': {'id': 'wrong' if pitch_id == 'bad' else 'b'},
                                     'referee': 'Pitch Referee'}}
            return Response()

        monkeypatch.setattr(pitch_data.requests, 'get', response)
        rows = [{'比赛ID': 'missing', '裁判': ''}, {'比赛ID': 'invalid', '裁判': ''},
                {'比赛ID': 'existing', '裁判': 'ESPN Referee'}]
        pitch_data.fetch_referees(db, rows, 'test-key')
        pitch_data.add_pitch(db, rows)
        assert [row['裁判'] for row in rows] == ['Pitch Referee', '', 'Pitch Referee']
        assert db.execute("SELECT COUNT(*) FROM pitch_raw WHERE kind='fixture'").fetchone()[0] == 2


def test_sync_pitch_fixtures_caches_valid_data(tmp_path, monkeypatch):
    import sqlite3
    from ingest import sync_pitch_fixtures_and_officials as sync_context

    monkeypatch.setattr(sync_context, 'DB', tmp_path / 'context.db')
    monkeypatch.setattr(common, 'OUT', tmp_path / 'output')
    monkeypatch.setenv('PITCHAPI_KEY', 'test-key')
    monkeypatch.setattr(sync_context, 'COMPETITIONS', {'欧冠': 'league'})
    monkeypatch.setattr(sync_context, 'BIG5_LEAGUES', {})
    monkeypatch.setattr(sync_context, 'SECONDARY', {})
    paths = []

    def response(url, **kwargs):
        paths.append(url)
        class Response:
            ok = True
            def json(self):
                if url.endswith('/matches'):
                    return {'data': {'matches': [
                        {'id': 'one', 'status': 'finished', 'time_utc': '2026-10-01T19:00:00Z',
                         'home_team': {'id': 'h1', 'name': 'Home'}, 'away_team': {'id': 'a1', 'name': 'Away'}},
                        {'id': 'future', 'status': 'scheduled', 'time_utc': '2027-05-01T19:00:00Z',
                         'home_team': {'id': 'h1', 'name': 'Home'}, 'away_team': {'id': 'a1', 'name': 'Away'}},
                    ]}}
                if url.endswith('/matches/one'):
                    return {'data': {'id': 'one', 'home_team': {'id': 'h1'}, 'away_team': {'id': 'a1'},
                                     'referee': 'Ref One'}}
                if url.endswith('/lineups'):
                    return {'data': {'match_id': 'one', 'home': {'starters': [1]}, 'away': {'starters': [2]}}}
                return {'data': {'match_id': 'one', 'events': []}}
        return Response()

    monkeypatch.setattr(sync_context.requests, 'get', response)
    assert sync_context.main() == 0
    with sqlite3.connect(sync_context.DB) as db:
        assert db.execute("SELECT kind FROM context_raw WHERE match_id='one' ORDER BY kind").fetchall() == [
            ('events',), ('fixture',), ('lineups',), ('referee',)]
    paths.clear()
    assert sync_context.main() == 0
    # 完赛阵容、事件与已确认裁判均复用缓存，二次同步只查赛程列表
    assert len(paths) == 1 and paths[0].endswith('/matches')
def test_display_team_requires_unique_identity():
    from core.team_lookup import display_team

    names = ({'one': '曼联', 'two': '曼城'},
             {'espn:1': {'one'}, 'espn:2': {'one', 'two'}},
             {('英超', 'manutd'): {'one'}, ('英超', 'manchester'): {'one', 'two'}})
    assert display_team(names, 'ESPN', '1', '英超', 'Manchester United') == '曼联'
    assert display_team(names, 'ESPN', '', '英超', 'Man Utd') == '曼联'
    assert display_team(names, 'ESPN', '2', '英超', 'Manchester') == 'Manchester'
    # 非唯一来源 ID 即使遇到唯一别名，也必须保留原名。
    assert display_team(names, 'ESPN', '2', '英超', 'Man Utd') == 'Man Utd'
    assert display_team(names, 'ESPN', '', '英超', 'Manchester') == 'Manchester'


def test_sync_pitch_fixtures_caches_coach_and_referee(tmp_path, monkeypatch):
    import sqlite3
    from ingest import sync_pitch_fixtures_and_officials as sync_context

    monkeypatch.setattr(sync_context, 'DB', tmp_path / 'context.db')
    monkeypatch.setattr(common, 'OUT', tmp_path / 'output')
    monkeypatch.setenv('PITCHAPI_KEY', 'test-key')
    monkeypatch.setattr(sync_context, 'COMPETITIONS', {})
    monkeypatch.setattr(sync_context, 'BIG5_LEAGUES', {'英超': 'l_epl'})
    monkeypatch.setattr(sync_context, 'SECONDARY', {'荷甲': 'l_ned'})

    def response(url, **kwargs):
        class Response:
            ok = True
            def json(self):
                if url.endswith('/matches'):
                    return {'data': {'matches': [
                        {'id': 'm1', 'status': 'finished', 'time_utc': '2026-10-01T19:00:00Z',
                         'home_team': {'id': 'h1', 'name': 'Home'}, 'away_team': {'id': 'a1', 'name': 'Away'}},
                    ]}}
                if url.endswith('/matches/m1'):
                    return {'data': {'id': 'm1', 'home_team': {'id': 'h1'}, 'away_team': {'id': 'a1'},
                                     'referee': 'Ref Big5'}}
                if url.endswith('/lineups'):
                    return {'data': {'match_id': 'm1',
                                     'home_team': {'id': 'h1', 'name': 'Home'},
                                     'away_team': {'id': 'a1', 'name': 'Away'},
                                     'home': {'coach': 'Coach H', 'formation': '4-3-3', 'confirmed': True},
                                     'away': {'coach': 'Coach A', 'formation': '4-4-2', 'confirmed': True}}}
                return {'data': {}}
        return Response()

    monkeypatch.setattr(sync_context.requests, 'get', response)
    assert sync_context.main() == 0
    with sqlite3.connect(sync_context.DB) as db:
        kinds = db.execute("SELECT competition, kind FROM context_raw WHERE match_id='m1' ORDER BY competition, kind").fetchall()
    assert kinds == [('英超', 'coach'), ('英超', 'fixture'), ('英超', 'referee'),
                     ('荷甲', 'coach'), ('荷甲', 'fixture'), ('荷甲', 'referee')]
    assert (tmp_path / 'output' / '赛程与阵容' / '五大联赛裁判.csv').exists()
    assert (tmp_path / 'output' / '赛程与阵容' / '次级联赛裁判.csv').exists()


def test_history_base_and_tm_coach_parsers():
    from ingest import sync_coaches_tm, sync_football_data_history

    iso_day, iso_utc = sync_football_data_history.parse_kickoff('15/08/2025', '20:00')
    assert iso_day == '2025-08-15'
    assert iso_utc == '2025-08-15T19:00:00+00:00'  # 英国夏令时 BST = UTC+1

    assert sync_coaches_tm.parse_tm_date('01/07/2024') == '2024-07-01'
    assert sync_coaches_tm.parse_tm_date('Jul 1, 2024') == '2024-07-01'
    assert sync_coaches_tm.parse_tm_date('-') is None

    html = '''
    <table class="items"><tbody>
      <tr>
        <td><a href="/coach-a/profil/trainer/101">Coach A</a> 01/01/1980</td>
        <td>-</td>
        <td>01/07/2024</td>
        <td>-</td>
        <td>500 Days</td>
        <td>45</td>
        <td>1.85</td>
      </tr>
    </tbody></table>
    '''
    tenures = sync_coaches_tm.parse_coach_history(html)
    assert len(tenures) == 1
    coach_id, coach_name, dob, start_date, end_date, days, matches, ppg, is_current = tenures[0]
    assert coach_id == '101'
    assert coach_name == 'Coach A'
    assert dob == '1980-01-01'
    assert start_date == '2024-07-01'
    assert end_date is None
    assert days == 500
    assert matches == 45
    assert ppg == 1.85
    assert is_current == 1


def test_load_team_names_includes_confirmed_chinese_only(tmp_path, monkeypatch):
    from core import team_lookup

    ref_dir = tmp_path / 'data' / 'reference'
    ref_dir.mkdir(parents=True)
    (ref_dir / '球队对照.csv').write_text(
        '球队ID,球队类型,国家,赛季,本赛季赛事,标准中文名,标准英文名,中文名来源,核对状态\n'
        'T1,俱乐部,意大利,2026-27,意甲|欧联,AC米兰,Milan,人工整理,已确认\n'
        'T2,俱乐部,德国,2026-27,德乙,波鸿,Bochum,人工翻译,待核对\n',
        encoding='utf-8-sig',
    )
    (ref_dir / '球队别名.csv').write_text(
        '球队ID,来源,来源球队ID,名称,依据\n'
        'T1,PitchAPI,1,Milan,赛季赛程球队 ID\n'
        'T2,PitchAPI,2,Bochum,赛季赛程球队 ID\n',
        encoding='utf-8-sig',
    )
    monkeypatch.setattr(team_lookup, 'ROOT', tmp_path)
    index = team_lookup.load_team_names()
    assert team_lookup.resolve_team(index, '意甲', 'AC米兰') == 'T1'
    assert team_lookup.resolve_team(index, '意甲', 'Milan') == 'T1'
    assert team_lookup.resolve_team(index, '德乙', 'Bochum') == 'T2'
    assert team_lookup.resolve_team(index, '德乙', '波鸿') is None


def test_sealing_and_season_months_helpers():
    from datetime import datetime, timezone
    from core.common import season_months, should_seal_missing

    now_ts = datetime(2026, 11, 20, tzinfo=timezone.utc).timestamp()
    start_old = datetime(2026, 10, 1, tzinfo=timezone.utc).timestamp()
    # 满 14 天且赛后 4 天复查过 -> 封存
    assert should_seal_missing(start_old, start_old + 4 * 86400, now_ts, True) is True
    # 满 14 天但仅赛后 1 天查过 -> 不封存（防止漏上游次日补录）
    assert should_seal_missing(start_old, start_old + 1 * 86400, now_ts, True) is False
    # 缺少开赛时间 -> 不封存
    assert should_seal_missing(0, start_old + 4 * 86400, now_ts, True) is False
    # 未满 14 天 -> 不封存
    assert should_seal_missing(now_ts - 10 * 86400, now_ts - 5 * 86400, now_ts, True) is False

    now_dt = datetime(2026, 11, 20, tzinfo=timezone.utc)
    assert season_months(2026, now_dt=now_dt, back_months=1, forward_months=2) == [
        '202610', '202611', '202612', '202701'
    ]
    assert season_months(2026, now_dt=now_dt, back_months=1, forward_months=0, cap_to_now=True) == [
        '202610', '202611'
    ]
    assert len(season_months(2026, now_dt=now_dt, full=True)) == 12


def test_history_base_current_only_bootstrap_and_cache_reuse(tmp_path, monkeypatch):
    from ingest import sync_football_data_history as hb

    db_path = tmp_path / 'data' / 'test.sqlite3'
    db_path.parent.mkdir(parents=True)
    monkeypatch.setattr(hb, 'DB', db_path)
    monkeypatch.setattr(hb, 'LEAGUES', {'英超': 'E0'})
    monkeypatch.setattr(hb, 'write_csv', lambda *a, **kw: None)

    sample = (
        'Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG\n'
        'E0,15/08/2025,20:00,Arsenal,Chelsea,2,1,1,0\n'
    ).encode('utf-8')
    fetched_urls = []

    def fake_get(url, headers=None, timeout=None):
        fetched_urls.append(url)
        class Resp:
            content = sample
            def raise_for_status(self):
                pass
        return Resp()

    monkeypatch.setattr(hb.requests, 'get', fake_get)
    # 1) 空库跑 --current-only：自动兜底拉齐 2025-26 和 2026-27
    assert hb.main(current_only=True, cache_max_age=0) == 0
    assert any('/2526/E0.csv' in u for u in fetched_urls)
    assert any('/2627/E0.csv' in u for u in fetched_urls)

    # 2) 库里已有 2025-26 再跑 --current-only（不复用缓存）：跳过 2526，只刷 2627
    fetched_urls.clear()
    assert hb.main(current_only=True, cache_max_age=0) == 0
    assert not any('/2526/E0.csv' in u for u in fetched_urls)
    assert any('/2627/E0.csv' in u for u in fetched_urls)

    # 3) 10 分钟内再跑 --current-only（开启缓存复用）：命中本地新鲜缓存，0 次网络请求
    fetched_urls.clear()
    assert hb.main(current_only=True, cache_max_age=600) == 0
    assert fetched_urls == []


def test_run_pipeline_includes_incremental_tm_sync_before_export():
    from app import run_pipeline as rp

    scripts = [(script, extra) for _, script, extra in rp.STEPS]
    tm_step = ('ingest/sync_coaches_tm.py', ('--sync-changes',))
    abs_step = ('ingest/sync_absences_tm.py', ())
    export_step = ('export/export_context_features.py', ())
    assert tm_step in scripts
    assert abs_step in scripts
    assert export_step in scripts
    assert scripts.index(tm_step) < scripts.index(abs_step) < scripts.index(export_step)


def test_estimate_half_line():
    from decimal import Decimal
    from core.settlement import estimate_half_line, to_hk_odds

    assert to_hk_odds(1.85) == 0.85
    assert to_hk_odds('2.05') == 1.05
    assert to_hk_odds(1.0) is None
    assert to_hk_odds(0.95) is None
    assert to_hk_odds(None) is None
    assert to_hk_odds('bad') is None

    # 全场让球 -0.25：主队低水（1.80 vs 2.05）推半场 -0.25，高水（2.05 vs 1.80）推 0
    assert estimate_half_line('asian_handicap', -0.25, 1.80, 2.05) == Decimal('-0.25')
    assert estimate_half_line('asian_handicap', -0.25, 2.05, 1.80) == Decimal('0')
    # 全场进球 2.75：大球低水（1.72 vs 2.15）推 1.25，高水（2.10 vs 1.75）推 1
    assert estimate_half_line('goal_line', 2.75, 1.72, 2.15) == Decimal('1.25')
    assert estimate_half_line('goal_line', 2.75, 2.10, 1.75) == Decimal('1')
    # 全场角球按 0.5 档取整
    assert estimate_half_line('corner_line', 9.5, 1.90, 1.90) == Decimal('4.5')
    # 港式水位模式（hk=True）：内部 +1.0 还原为欧赔再算去水概率
    assert estimate_half_line('asian_handicap', -0.25, 0.80, 1.05, hk=True) == Decimal('-0.25')
    assert estimate_half_line('goal_line', 2.75, 0.72, 1.15, hk=True) == Decimal('1.25')
    assert estimate_half_line('corner_line', 9.5, 0.90, 0.90, hk=True) == Decimal('4.5')
    assert estimate_half_line('goal_line', 2.75, 0.0, 0.90, hk=True) is None
    # 无效输入返回 None
    assert estimate_half_line('goal_line', 2.75, None, 1.90) is None
    assert estimate_half_line('unknown', 2.5, 1.90, 1.90) is None


def test_sync_big5_fivedollar_odds(tmp_path, monkeypatch):
    import json
    from core import common
    from ingest import sync_big5

    db_path = tmp_path / 'data' / 'test.sqlite3'
    monkeypatch.setattr(common, 'DB', db_path)
    calls = []

    class FakeClient:
        def __init__(self, key, min_interval=0, retry_429=False):
            pass

        def get(self, path):
            calls.append(path)
            fid = int(path.split('/')[2])
            return {
                'success': 1,
                'data': {
                    'fixture_id': fid,
                    'odds': {'bet365': {'goal_line': {'closing': {'line': 2.75, 'over': 1.85, 'under': 1.95}}}},
                },
            }

    monkeypatch.setattr(sync_big5, 'Client', FakeClient)
    with common.connect() as conn:
        common.ensure_source_raw(conn)
        # 使用相对当前 UTC 时间的开球日期，避免测试随日历推进越过 364 天过滤窗口而误报。
        from datetime import datetime, timedelta, timezone
        now_utc = datetime.now(timezone.utc)
        ko_new = (now_utc - timedelta(days=30)).strftime('%Y-%m-%dT12:00:00Z')
        ko_old_1 = (now_utc - timedelta(days=300)).strftime('%Y-%m-%dT12:00:00Z')
        ko_old_2 = (now_utc - timedelta(days=299)).strftime('%Y-%m-%dT12:00:00Z')
        for lg, ss, sid, ko in (
            ('英超', '26/27', '2001', ko_new),
            ('英超', '25/26', '1001', ko_old_1),
            ('英超', '25/26', '1002', ko_old_2),
        ):
            conn.execute('INSERT INTO source_raw VALUES (?,?,?,?,?,?)',
                         ('5Dollar', lg, ss, sid, json.dumps({'data': {'kickoff_utc': ko}}), now_utc.strftime('%Y-%m-%d')))
        # 1001 已有水位，不应重复请求
        common.save_odds(conn, 1001, {'data': {'fixture_id': 1001, 'odds': {'bet365': {}}}})

        saved = sync_big5.sync_fivedollar_odds(conn, 'fake-key', limit=1)
        assert saved == 1
        # 应优先补 25/26 的 1002，再补 26/27 的 2001
        assert calls == ['/fixtures/1002/odds']
        assert conn.execute('SELECT count(*) FROM fixture_odds').fetchone()[0] == 2
        assert sync_big5.sync_fivedollar_odds(conn, 'fake-key', limit=10) == 1
        assert calls == ['/fixtures/1002/odds', '/fixtures/2001/odds']


def test_fivedollar_list_detail_and_odds_fallback(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from ingest import sync_big5

    monkeypatch.setattr(common, 'DB', tmp_path / 'batch.db')

    def odds_payload(fid):
        markets = {}
        for market, sides in common._ODDS_LINE_MARKETS.items():
            markets[market] = {
                period: {'line': 0.5, sides[0]: 1.9, sides[1]: 1.9}
                for period in ('opening', 'closing')
            }
        return {'success': 1, 'data': {'fixture_id': fid,
                'bookmakers': [{'name': 'Bet 365', 'slug': 'bet365', 'odds': markets}]}}

    def fixture(fid, events=True, odds=True):
        match = {
            'id': fid, 'kickoff_utc': (datetime.now(timezone.utc) - timedelta(days=1)).isoformat(),
            'teams': {'home': {'id': 1, 'name': 'H'}, 'away': {'id': 2, 'name': 'A'}},
            'goals': {'home': 1, 'away': 0, 'half_home': 1, 'half_away': 0},
            'corners': {'home': 4, 'away': 2, 'half_home': 2, 'half_away': 1},
            'cards': {'home': {'yellow': 1, 'red': 0}, 'away': {'yellow': 2, 'red': 0}},
            'statistics': {
                **{name: {'home': 1, 'away': 2} for name in ('attacks', 'dangerous_attacks', 'shots_off_target')},
                'first_half': {name: {'home': 1, 'away': 2} for name in
                               ('attacks', 'dangerous_attacks', 'shots_on_target', 'shots_off_target', 'possession')},
            },
        }
        if events:
            match['events'] = []
        if odds:
            match['odds'] = odds_payload(fid)['data']['bookmakers']
        return match

    rows = [fixture(100), fixture(101, events=False, odds=False)]
    calls = []

    class FakeClient:
        def __init__(self, key, min_interval=None, retry_429=False):
            pass

        def get(self, path, **params):
            calls.append((path, params))
            if path.startswith('/leagues/'):
                if path.endswith(str(common.FIVEDOLLAR_LEAGUES['英超']) + '/fixtures'):
                    if params.get('include') == 'stats,events,odds':
                        raise common.APIError('HTTP 400: include not supported')
                    return {'data': rows, 'pagination': {'has_more': False}}
                return {'data': [], 'pagination': {'has_more': False}}
            if path == '/fixtures/101':
                return {'success': 1, 'data': fixture(101)}
            if path == '/fixtures/101/odds':
                return odds_payload(101)
            raise AssertionError(path)

    monkeypatch.setattr(sync_big5, 'Client', FakeClient)
    with common.connect() as conn:
        common.ensure_source_raw(conn)
        sync_big5.sync_fivedollar(conn, 'fake-key')
        detail_calls = [path for path, _ in calls if path.startswith('/fixtures/') and not path.endswith('/odds')]
        assert detail_calls == ['/fixtures/101']
        assert [row[0] for row in conn.execute('SELECT fixture_id FROM fixture_odds')] == [100]
        assert sync_big5.sync_fivedollar_odds(conn, 'fake-key', limit=10) == 1
        assert [row[0] for row in conn.execute('SELECT fixture_id FROM fixture_odds ORDER BY fixture_id')] == [100, 101]
    assert any(params.get('include') == 'stats' for path, params in calls if path.endswith('/fixtures'))
    assert ('/fixtures/101/odds', {}) in calls


def test_list_payload_completeness_guards():
    from ingest.sync_big5 import has_complete_fixture_detail

    markets = {
        market: {period: {'line': 0.5, sides[0]: 1.9, sides[1]: 1.9}
                 for period in ('opening', 'closing')}
        for market, sides in common._ODDS_LINE_MARKETS.items()
    }
    fixture = {'id': 1, 'odds': [{'slug': 'bet365', 'odds': markets}]}
    assert common.normalize_list_odds_payload(fixture)['data']['fixture_id'] == 1
    fixture['odds'][0]['odds']['goal_line']['closing'].pop('under')
    assert common.normalize_list_odds_payload(fixture) is None
    assert common.normalize_list_odds_payload({'id': 1, 'odds': {'opening': {'line': 2.5}, 'closing': {'line': 2.5}}}) is None

    detail = {
        'goals': {'home': 0, 'away': 0, 'half_home': 0, 'half_away': 0},
        'corners': {'home': 0, 'away': 0, 'half_home': 0, 'half_away': 0},
        'cards': {'home': {'yellow': 0, 'red': 0}, 'away': {'yellow': 0, 'red': 0}},
        'statistics': {
            **{name: {'home': 0, 'away': 0} for name in ('attacks', 'dangerous_attacks', 'shots_off_target')},
            'first_half': {name: {'home': 0, 'away': 0} for name in
                           ('attacks', 'dangerous_attacks', 'shots_on_target', 'shots_off_target', 'possession')},
        }, 'events': [],
    }
    assert has_complete_fixture_detail(detail)
    del detail['events']
    assert not has_complete_fixture_detail(detail)


def test_fivedollar_interval_override_and_retry_after(monkeypatch):
    monkeypatch.delenv('FIVEDOLLAR_MIN_INTERVAL', raising=False)
    assert common.fivedollar_min_interval() == 1.6
    monkeypatch.setenv('FIVEDOLLAR_MIN_INTERVAL', '2.25')
    assert common.fivedollar_min_interval() == 2.25

    responses = [
        type('Response', (), {'status_code': 429, 'headers': {'Retry-After': '7'}, 'ok': False, 'text': ''})(),
        type('Response', (), {'status_code': 200, 'headers': {}, 'ok': True,
                              'json': lambda self: {'success': 1, 'data': {}}})(),
    ]
    class FakeSession:
        def __init__(self):
            self.headers = {}
        def get(self, *args, **kwargs):
            return responses.pop(0)

    sleeps = []
    monkeypatch.setattr(common.requests, 'Session', FakeSession)
    monkeypatch.setattr(common.time, 'sleep', sleeps.append)
    client = common.Client('fake-key', min_interval=0, retry_429=True)
    assert client.get('/test') == {'success': 1, 'data': {}}
    assert sleeps == [7.0]


def test_presnap_reuses_complete_list_odds_and_falls_back(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from ingest import sync_presnap

    monkeypatch.setenv('FIVEDOLLAR_API_KEY', 'fake-key')
    now = datetime.now(timezone.utc)
    complete_markets = {
        market: {period: {'line': 0.5, sides[0]: 1.9, sides[1]: 1.9}
                 for period in ('opening', 'closing')}
        for market, sides in common._ODDS_LINE_MARKETS.items()
    }
    fixtures = [
        {'id': 301, 'kickoff_utc': (now + timedelta(hours=3)).isoformat(),
         'teams': {'home': {'name': 'Home'}, 'away': {'name': 'Away'}},
         'odds': [{'slug': 'bet365', 'odds': complete_markets}]},
        {'id': 302, 'kickoff_utc': (now + timedelta(hours=4)).isoformat(),
         'teams': {'home': {'name': 'Home'}, 'away': {'name': 'Away'}},
         'odds': {'opening': {'line': 2.5}, 'closing': {'line': 2.5}}},
    ]
    calls = []

    class FakeClient:
        def __init__(self, key, min_interval=None, retry_429=False):
            pass

        def get(self, path, **params):
            calls.append((path, params))
            if path.startswith('/leagues/'):
                return {'data': fixtures if path.endswith(f'/{next(iter(sync_presnap.LEAGUES.values()))}/fixtures') else [],
                        'pagination': {'has_more': False}}
            if path == '/fixtures/302/odds':
                return {'success': 1, 'data': {'fixture_id': 302,
                        'bookmakers': [{'slug': 'bet365', 'odds': complete_markets}]}}
            raise AssertionError(path)

    monkeypatch.setattr(sync_presnap, 'Client', FakeClient)
    cand_count, upcoming, snapshots, failures, ok = sync_presnap._fetch_odds_data()
    assert cand_count == 2 and len(upcoming) == 2 and len(snapshots) == 2
    assert not failures and ok
    assert [path for path, _ in calls if path.endswith('/odds')] == ['/fixtures/302/odds']
    assert all(row[7] < row[4] for row in snapshots)


def test_normalize_season():
    assert common.normalize_season('21/22') == '2021-22'
    assert common.normalize_season('2022/2023') == '2022-23'
    assert common.normalize_season('2223') == '2022-23'
    assert common.normalize_season('2023-2024') == '2023-24'
    assert common.normalize_season('24-25') == '2024-25'
    assert common.normalize_season('25/26') == '2025-26'
    assert common.normalize_season('2026-27') == '2026-27'
    assert common.normalize_season(' 2026 ') == '2026'
    assert common.normalize_season('') == ''
    assert common.normalize_season(None) == ''


def test_effective_cards():
    from core.settlement import effective_cards

    assert effective_cards(None, 0) is None
    assert effective_cards(2, None) is None
    # 无事件回退：yellow + 2 * red
    assert effective_cards(3, 1) == 5
    # 同队同分钟两黄变红扣减 1 次（全场）
    events = [
        {'team': 'home', 'minute': 23, 'type': 'yellow_card'},
        {'team': 'home', 'minute': 67, 'type': 'yellow_card'},
        {'team': 'home', 'minute': 67, 'type': 'red_card', 'card_subtype': 'second_yellow'},
        {'team': 'away', 'minute': 80, 'type': 'red_card'},
    ]
    assert effective_cards(2, 2, events=events) == 5
    # 分主客队过滤：主队 2 黄 1 红含 1 次两黄变红 -> 3；客队 0 黄 1 红无两黄变红 -> 2
    assert effective_cards(2, 1, events=events, team='home') == 3
    assert effective_cards(0, 1, events=events, team='away') == 2
    # 支持 JSON 字符串形式
    assert effective_cards(2, 1, events=json.dumps(events), team='home') == 3


def test_run_pipeline_waves_and_full_history_flag(monkeypatch):
    """验证 run_pipeline 按依赖波次并发执行，且 --full 正确透传给历史基座脚本。"""
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from app import run_pipeline as rp

    recorded = []

    def fake_run(cmd, cwd=None):
        script_rel = str(Path(cmd[2]).relative_to(rp.CODE)).replace('\\', '/')
        recorded.append((script_rel, tuple(cmd[3:])))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(rp.subprocess, 'run', fake_run)
    monkeypatch.setattr(sys, 'argv', ['run_pipeline.py', '--full'])
    assert rp.main() == 0

    called_scripts = [s for s, _ in recorded]
    settlement_calls = [(script, extra) for script, extra in recorded if script == 'app/predictions.py']
    assert settlement_calls == [('app/predictions.py', ('--settle-v2',))]
    # 1) 验证 --full 模式下历史基座脚本同时收到 --full 与 --no-cache-reuse
    hb_calls = [args for s, args in recorded if s == 'ingest/sync_football_data_history.py']
    assert hb_calls == [('--full', '--no-cache-reuse')]
    assert called_scripts.index('ingest/sync_big5.py') < called_scripts.index('app/predictions.py')
    # 2) 验证关键波次依赖顺序：big5_report 在 PitchAPI 同步之前；PitchAPI 同步在 sync_teams 之前；
    #    sync_teams 在 sync_coaches_tm / sync_presnap 之前；两者都在 export_context_features 之前
    assert called_scripts.index('export/big5_report.py') < called_scripts.index('ingest/sync_pitch_fixtures_and_officials.py')
    assert called_scripts.index('ingest/sync_pitch_fixtures_and_officials.py') < called_scripts.index('ingest/sync_teams.py')
    assert called_scripts.index('ingest/sync_teams.py') < called_scripts.index('ingest/sync_coaches_tm.py')
    assert called_scripts.index('ingest/sync_teams.py') < called_scripts.index('ingest/sync_presnap.py')
    assert called_scripts.index('ingest/sync_coaches_tm.py') < called_scripts.index('export/export_context_features.py')
    assert called_scripts.index('ingest/sync_presnap.py') < called_scripts.index('export/export_context_features.py')


def test_sync_secondary_german_desc_early_stop(tmp_path, monkeypatch):
    """验证德乙完赛倒序分页：遇整页已入库且完赛即早停，不再请求后续页。"""
    from ingest import sync_secondary as ss

    db_path = tmp_path / 'sec.db'
    monkeypatch.setattr(common, 'DB', db_path)
    monkeypatch.setenv('FIVEDOLLAR_API_KEY', 'test-key')

    def make_match(mid, kickoff):
        return {
            'id': mid,
            'league': {'id': ss.GERMAN},
            'kickoff_utc': kickoff,
            'status': 'finished',
            'teams': {'home': {'id': 1, 'name': 'Home'}, 'away': {'id': 2, 'name': 'Away'}},
            'goals': {'home': 1, 'away': 0},
            'corners': {'home': 5, 'away': 3},
            'cards': {'home': {'yellow': 1, 'red': 0}, 'away': {'yellow': 2, 'red': 0}},
        }

    with common.connect() as conn:
        common.save_fixture(conn, make_match(202, '2026-09-10T18:00:00Z'), ss.SEASON)
        common.save_fixture(conn, make_match(201, '2026-09-01T18:00:00Z'), ss.SEASON)
        common.save_odds(conn, 202, {'data': {'fixture_id': 202, 'bookmakers': []}})
        common.save_odds(conn, 201, {'data': {'fixture_id': 201, 'bookmakers': []}})

    requested_pages = []

    class FakeClient:
        def __init__(self, key, min_interval=0.0, retry_429=False):
            pass

        def get(self, path, **params):
            if path.endswith('/fixtures'):
                page = params['page']
                requested_pages.append((params['order'], page))
                if page == 1:
                    return {'data': [make_match(203, '2026-09-20T18:00:00Z')], 'pagination': {'has_more': True}}
                if page == 2:
                    return {'data': [make_match(202, '2026-09-10T18:00:00Z')], 'pagination': {'has_more': True}}
                raise AssertionError(f'不应请求第 {page} 页')
            return {'data': {'fixture_id': 203, 'bookmakers': []}}

    monkeypatch.setattr(ss, 'Client', FakeClient)

    with common.connect() as conn:
        rows = list(ss.german_rows(conn))

    assert requested_pages == [('desc', 1), ('desc', 2)]
    assert len(rows) == 3


def test_presnap_cleanup_removes_stale_upcoming_fixtures(tmp_path, monkeypatch):
    from ingest import sync_presnap as sp

    db_path = tmp_path / 'pred.db'
    out_dir = tmp_path / 'out'
    (out_dir / '五大联赛').mkdir(parents=True)
    (out_dir / '次级联赛').mkdir(parents=True)
    monkeypatch.setattr(common, 'DB', db_path)
    monkeypatch.setattr(common, 'OUT', out_dir)

    with common.connect() as conn:
        sp._ensure_odds_tables(conn)
        # 测试 sync_presnap 清理已取消/移出 scheduled 的旧赛程
        conn.execute("INSERT INTO upcoming_fixtures VALUES ('英超', '999', '2026-12-01T15:00:00Z', 'OldH', 'OldA', '2026-11-27T00:00:00Z')")
        sp._write_odds_data(
            conn,
            [('英超', '100', '2099-12-01T15:00:00+00:00', 'H', 'A', '2026-11-27T01:00:00+00:00')],
            [],
            ok_leagues={'英超'},
        )
        rem = conn.execute("SELECT fixture_id FROM upcoming_fixtures WHERE league='英超'").fetchall()
        assert [r[0] for r in rem] == ['100']


def test_save_fixture_applies_fixture_overrides_on_replay():
    import sqlite3

    conn = sqlite3.connect(':memory:')
    conn.executescript('''
        CREATE TABLE fixtures (
            fixture_id INTEGER PRIMARY KEY, league_id INTEGER, kickoff_utc TEXT,
            season TEXT, status TEXT, home_id INTEGER, home_team TEXT,
            away_id INTEGER, away_team TEXT, home_corners INTEGER, away_corners INTEGER,
            home_yellows INTEGER, away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER,
            home_goals INTEGER, away_goals INTEGER, raw_json TEXT, fetched_at TEXT
        );
    ''')
    samples = [
        (613283891, 686337048, 'finished', 367052296, 'finished'),
        (1380401103, 686337048, 'finished', 367052296, 'finished'),
        (3942457414, 4212821298, 'finished', 1533388495, 'finished'),
        (1465339856, 3614399544, 'finished', 3614399544, 'canceled'),
        (1310320266, 3405541143, 'finished', 3405541143, 'canceled'),
    ]
    for fid, raw_lid, raw_status, _, _ in samples:
        payload = {
            'id': fid, 'league': {'id': raw_lid}, 'kickoff_utc': '2026-04-22T18:00:00Z',
            'status': raw_status, 'teams': {'home': {'id': 1, 'name': 'H'}, 'away': {'id': 2, 'name': 'A'}},
        }
        common.save_fixture(conn, payload, '25/26')
    got = {
        r[0]: (r[1], r[2])
        for r in conn.execute('SELECT fixture_id, league_id, status FROM fixtures').fetchall()
    }
    conn.close()
    for fid, _, _, exp_lid, exp_status in samples:
        assert got[fid] == (exp_lid, exp_status)


def test_run_pipeline_skips_dependents_on_failure_but_runs_independent_branches(monkeypatch):
    import sys
    from pathlib import Path
    from types import SimpleNamespace
    from app import run_pipeline as rp

    called = []

    def fake_run(cmd, cwd=None):
        script_rel = str(Path(cmd[2]).relative_to(rp.CODE)).replace('\\', '/')
        called.append((script_rel, tuple(cmd[3:])))
        return SimpleNamespace(returncode=1 if script_rel == 'ingest/sync_big5.py' else 0)

    monkeypatch.setattr(rp.subprocess, 'run', fake_run)
    monkeypatch.setattr(sys, 'argv', ['run_pipeline.py'])
    assert rp.main() == 1

    called_scripts = [s for s, _ in called]
    assert 'ingest/sync_big5.py' in called_scripts
    # 依赖 sync_big5 的 big5_report 及间接依赖 big5_report 的 predictions.py settle 必须跳过
    assert 'export/big5_report.py' not in called_scripts
    assert ('app/predictions.py', ('settle',)) not in called
    # 互不依赖的分支照常执行
    assert 'ingest/sync_espn_context.py' in called_scripts
    assert 'ingest/sync_secondary.py' in called_scripts
    assert 'ingest/sync_pitch_fixtures_and_officials.py' in called_scripts
    assert 'ingest/sync_presnap.py' in called_scripts
    assert 'export/export_context_features.py' in called_scripts


def test_big5_report_main_returns_nonzero_on_unmatched(tmp_path, monkeypatch):
    monkeypatch.setattr(common, 'DB', tmp_path / 'b5.db')
    monkeypatch.setattr(big5_report, 'load_keys', lambda: None)

    def raise_unmatched(_conn, _key=None):
        raise common.APIError('有 1 条 5Dollar 原始比赛未匹配，已停止导出以防遗漏。')

    monkeypatch.setattr(big5_report, 'report_big5', raise_unmatched)
    assert big5_report.main() == 1

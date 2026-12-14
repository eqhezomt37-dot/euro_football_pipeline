import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from app.predictions import (build_v2_forecast_id, build_v2_quote_id, export_v2_tables_csv, init_v2_tables,
                             record_v2_daily_bundle, reset_unsettled_v2_ledger, settle_v2_decisions)
from core.picks_common import (build_match_explanation_card, export_picks_bom_csv, format_quote_origin,
                               format_shift_072_hint, load_prematch_snapshots, render_daily_report_html)
from model.pipelines import monitor_v2
from model.pipelines import predict_daily
from model.pipelines.monitor_v2 import (build_weekly_monitor_report, render_weekly_monitor_md,
                                        rollback_deployment)


PROD = 'big5.closing_proxy_early.multi.v25_clean-v2.5.0'
SHADOW = 'big5.closing_proxy_early.multi.v24_clean-v2.4.0'


def _bundle(role='prod', prefix='x', count=1, decision_type='official_pick', units=None, day=None):
    date = day or datetime.now(timezone.utc).date().isoformat()
    forecasts, quotes, decisions, results = [], [], [], []
    for index in range(count):
        fid, qid, did = f'{prefix}-f{index}', f'{prefix}-q{index}', f'{prefix}-d{index}'
        match_id = f'{prefix}-m{index}'
        forecasts.append({'forecast_id': fid, 'run_date': date, 'as_of_utc': '2026-11-29T00:00:00+00:00',
            'model_id': PROD if role == 'prod' else SHADOW, 'role': role, 'track': 'early', 'match_id': match_id,
            'pair_id': 'goals', 'league': '英超', 'kickoff_utc': f'{date}T12:00:00+00:00', 'home_team': '主队',
            'away_team': '客队', 'mcat': 'goal_line', 'kind': 'total', 'is_half': 0, 'side_tag': 'over',
            'line': 2.5, 'score': 0.8, 'signal_tier': '常规精选', 'explanation_json': '{"理由":"中文"}'})
        quotes.append({'quote_id': qid, 'forecast_id': fid, 'match_id': match_id, 'pair_id': 'goals',
            'snapshot_id': f'{prefix}-snapshot', 'market_key': 'goal_line', 'side_tag': 'over',
            'quote_source': 'test', 'bookmaker': 'book', 'quote_time_utc': '2026-11-29T00:00:00+00:00',
            'hk_odds': 0.9, 'line': 2.5, 'pool_tag': 'real_main'})
        decisions.append({'decision_id': did, 'forecast_id': fid, 'quote_id': qid, 'run_date': date,
            'model_id': PROD if role == 'prod' else SHADOW, 'role': role, 'track': 'early',
            'match_id': match_id, 'pair_id': 'goals',
            'decision_type': decision_type, 'signal_tier': '常规精选', 'stake_units': 1, 'exec_hk': 0.9,
            'exec_line': 2.5, 'reason': '理由卡'})
        if units is not None:
            results.append({'decision_id': did, 'unit': units[index]})
    return forecasts, quotes, decisions, results


def test_v2_tables_and_daily_bundle_are_idempotent(tmp_path):
    db = tmp_path / 'ledger.sqlite'
    conn = sqlite3.connect(db)
    init_v2_tables(conn)
    init_v2_tables(conn)
    conn.close()
    bundle = _bundle('prod', 'p')
    shadow = _bundle('shadow', 's', decision_type='watchlist_only')
    combined = tuple(a + b for a, b in zip(bundle[:3], shadow[:3]))
    first = record_v2_daily_bundle(db, *combined)
    second = record_v2_daily_bundle(db, *combined)
    assert first == {'v2_forecasts': 2, 'v2_quotes': 2, 'v2_decisions': 2}
    assert second == first
    with sqlite3.connect(db) as conn:
        assert [conn.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
                for table in ('v2_forecasts', 'v2_quotes', 'v2_decisions')] == [2, 2, 2]


def test_v2_ids_keep_direction_role_and_run_separate(tmp_path):
    """方向、轨道和同日运行变化都进入可复用的稳定主键。"""
    forecasts, quotes, decisions = [], [], []
    for run_id in ('run-a', 'run-b'):
        for role in ('prod', 'shadow'):
            for side in ('home', 'away', 'over', 'under'):
                fid = build_v2_forecast_id(run_id, role, 'match-1', 'pair-1', side)
                qid = build_v2_quote_id('snapshot-1', 'book', 'match-1', 'goal_line', 2.5, side)
                forecasts.append({'forecast_id': fid, 'run_date': '2026-11-30', 'role': role,
                    'track': 'early', 'match_id': 'match-1', 'pair_id': 'pair-1', 'mcat': 'goal_line',
                    'kind': 'total', 'side_tag': side, 'line': 2.5})
                quotes.append({'quote_id': qid, 'forecast_id': fid, 'snapshot_id': 'snapshot-1',
                    'match_id': 'match-1', 'pair_id': 'pair-1', 'market_key': 'goal_line',
                    'side_tag': side, 'bookmaker': 'book', 'hk_odds': 0.9, 'line': 2.5})
                decisions.append({'decision_id': f'{fid}:decision', 'forecast_id': fid, 'quote_id': qid,
                    'role': role, 'match_id': 'match-1', 'pair_id': 'pair-1', 'decision_type': 'official_pick',
                    'exec_hk': 0.9, 'exec_line': 2.5})
    assert len({row['forecast_id'] for row in forecasts}) == len(forecasts)
    assert len({row['quote_id'] for row in quotes}) == 4
    assert len({row['decision_id'] for row in decisions}) == len(decisions)
    db = tmp_path / 'directions.sqlite'
    record_v2_daily_bundle(db, forecasts, quotes, decisions)
    with sqlite3.connect(db) as conn:
        assert conn.execute('SELECT COUNT(*) FROM v2_forecasts').fetchone()[0] == 16
        assert conn.execute('SELECT COUNT(*) FROM v2_quotes').fetchone()[0] == 4
        assert conn.execute('SELECT COUNT(*) FROM v2_decisions').fetchone()[0] == 16


def test_v2_decision_rejects_quote_for_opposite_side(tmp_path):
    forecasts, quotes, decisions, _ = _bundle(prefix='wrong-side')
    quotes[0]['side_tag'] = 'under'
    with pytest.raises(ValueError, match='另一方向'):
        record_v2_daily_bundle(tmp_path / 'wrong-side.sqlite', forecasts, quotes, decisions)


def _derived_market_bundle():
    specs = [
        ('home_goal_ft', 'goal', 0), ('away_goal_ft', 'goal', 0),
        ('home_goal_h1', 'goal', 1), ('away_goal_h1', 'goal', 1),
        ('home_corner_ft', 'corner', 0), ('away_corner_ft', 'corner', 0),
        ('home_corner_h1', 'corner', 1), ('away_corner_h1', 'corner', 1),
        ('home_card_ft', 'card', 0), ('away_card_ft', 'card', 0),
        ('corner_asian_half', 'corner', 1),
    ]
    forecasts, quotes, decisions = [], [], []
    for market_key, mcat, is_half in specs:
        match_id = f'm-{market_key}'
        pair_id = f'{match_id}_{market_key}'
        fid, qid = f'f-{market_key}', f'q-{market_key}'
        side_tag = 'home' if market_key.endswith('asian_half') else 'over'
        kind = 'hcap' if market_key == 'corner_asian_half' else 'team_total'
        forecasts.append({'forecast_id': fid, 'match_id': match_id, 'pair_id': pair_id,
            'mcat': mcat, 'kind': kind, 'is_half': is_half, 'side_tag': side_tag, 'line': 2.5})
        quotes.append({'quote_id': qid, 'forecast_id': fid, 'match_id': match_id, 'pair_id': pair_id,
            'market_key': market_key, 'side_tag': side_tag, 'line': 2.5, 'hk_odds': 0.9})
        decisions.append({'decision_id': f'd-{market_key}', 'forecast_id': fid, 'quote_id': qid,
            'match_id': match_id, 'pair_id': pair_id, 'exec_line': 2.5, 'exec_hk': 0.9})
    return forecasts, quotes, decisions


def test_v2_daily_bundle_accepts_derived_star_and_half_corner_markets(tmp_path):
    forecasts, quotes, decisions = _derived_market_bundle()
    assert record_v2_daily_bundle(tmp_path / 'derived.sqlite', forecasts, quotes, decisions) == {
        'v2_forecasts': 11, 'v2_quotes': 11, 'v2_decisions': 11}


def test_v2_daily_bundle_rejects_derived_star_cross_market_quote(tmp_path):
    forecasts, quotes, decisions = _derived_market_bundle()
    quotes[0]['market_key'] = 'asian_handicap'
    with pytest.raises(ValueError, match='不同市场'):
        record_v2_daily_bundle(tmp_path / 'derived-cross-market.sqlite', forecasts, quotes, decisions)


def test_v2_team_total_quote_reference_accepts_5dollar_prefixed_match_id(tmp_path):
    match_id = '5Dollar-3655596721'
    pair_id = '3655596721_home_card_ft'
    forecasts = [{'forecast_id': 'star-f', 'match_id': match_id, 'pair_id': pair_id,
                  'mcat': 'card', 'kind': 'team_total', 'is_half': 0, 'side_tag': 'over'}]
    quotes = [{'quote_id': 'star-q', 'forecast_id': 'star-f', 'match_id': match_id, 'pair_id': pair_id,
               'market_key': 'home_card_ft', 'side_tag': 'over', 'line': 2.5, 'hk_odds': 0.9}]
    decisions = [{'decision_id': 'star-d', 'forecast_id': 'star-f', 'quote_id': 'star-q',
                  'match_id': match_id, 'pair_id': pair_id, 'exec_line': 2.5, 'exec_hk': 0.9}]
    assert record_v2_daily_bundle(tmp_path / '5dollar-team-total.sqlite', forecasts, quotes, decisions) == {
        'v2_forecasts': 1, 'v2_quotes': 1, 'v2_decisions': 1}


def test_quote_origin_is_consistent_in_daily_exports_and_explanation_cards(tmp_path):
    real = {'match_id': 'real-1', 'matchup': '主队 vs 客队', 'market': '全场进球', 'option': '大',
            'cur_line': 2.5, 'hk_odds': 0.9, 'score': 2.2, 'signal_tier': '常规精选',
            'bookmaker': 'bet365', 'pool_tag': 'Real_Asian', 'is_star': 0, 'odds_source': '赛前快照#1'}
    derived = {'match_id': 'derived-1', 'matchup': '主队 vs 客队', 'market': '全场主队进球*', 'option': '大',
               'cur_line': 1.5, 'hk_odds': 0.9, 'score': 2.3, 'signal_tier': '常规精选',
               'quote_bookmaker': 'crown', 'pool_tag': 'Derived_Star', 'is_star': 1, 'odds_source': '赛前快照#2'}
    expected_real = 'Bet365（真实盘）'
    expected_derived = 'Crown（推算盘）'
    assert format_quote_origin(real) == expected_real
    assert format_quote_origin(derived) == expected_derived
    for row in (real, derived):
        card = build_match_explanation_card(row)
        assert card['quote_origin'] == format_quote_origin(row)
        source_line = next(line for line in card['main_reasons'] if line.startswith('主推盘口来源：'))
        if row is derived:
            assert source_line == '主推盘口来源：Crown（推算盘，由真实大小盘+让盘联立推算）'
        else:
            assert source_line == '主推盘口来源：Bet365（真实盘）'

    shown = pd.DataFrame([{**row, 'quote_origin': format_quote_origin(row)} for row in (real, derived)])
    markdown = shown[['market', 'hk_odds', 'quote_origin']].to_markdown(index=False)
    assert expected_real in markdown and expected_derived in markdown
    csv_path = export_picks_bom_csv(shown, tmp_path / 'quote-origin.csv')
    csv_text = csv_path.read_text(encoding='utf-8-sig')
    assert expected_real in csv_text and expected_derived in csv_text
    html_text = render_daily_report_html('来源测试', shown.iloc[[0]], shown.iloc[[1]])
    assert expected_real in html_text
    assert 'Crown（推算盘，由真实大小盘+让盘联立推算）' in html_text


def test_reset_unsettled_v2_ledger_counts_and_clears_only_unsettled_rows(tmp_path):
    db = tmp_path / 'reset.sqlite'
    record_v2_daily_bundle(db, *_bundle(prefix='reset')[:3])
    with sqlite3.connect(db) as conn:
        assert reset_unsettled_v2_ledger(conn) == {
            'v2_settlements': 0, 'v2_decisions': 1, 'v2_quotes': 1, 'v2_forecasts': 1}
        assert [conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
                for table in ('v2_settlements', 'v2_decisions', 'v2_quotes', 'v2_forecasts')] == [0, 0, 0, 0]


def test_format_shift_hint_uses_positive_quarter_for_away_handicap():
    hint = format_shift_072_hint({'kind': 'handicap', 'side_tag': 'away', 'cur_line': 1.0,
                                  'market_key': 'asian_handicap', 'hk_odds': 2.0})
    assert '盘口 1.25' in hint


def test_load_prematch_snapshots_applies_as_of_utc(tmp_path):
    db = tmp_path / 'snapshots.sqlite'
    with sqlite3.connect(db) as conn:
        conn.execute('''CREATE TABLE odds_snapshots (id INTEGER, source TEXT, league TEXT, fixture_id TEXT,
            kickoff_utc TEXT, home_team TEXT, away_team TEXT, collected_at TEXT, odds_json TEXT)''')
        rows = [
            (1, '5Dollar', '英超', 'm1', '2026-12-02T12:00:00+00:00', 'A', 'B',
             '2026-12-01T10:00:00+00:00', '{"goal_line": {"over": 2.5}}'),
            (2, '5Dollar', '英超', 'm1', '2026-12-02T12:00:00+00:00', 'A', 'B',
             '2026-12-01T11:00:00+00:00', '{"goal_line": {"over": 2.5}}'),
        ]
        conn.executemany('INSERT INTO odds_snapshots VALUES (?,?,?,?,?,?,?,?,?)', rows)
        assert list(load_prematch_snapshots(conn, as_of_utc='2026-12-01T10:30:00+00:00').values())[0]['id'] == 1
        assert list(load_prematch_snapshots(conn).values())[0]['id'] == 2


def test_settlement_uses_real_hk_for_wins_and_five_asian_units(tmp_path):
    db = tmp_path / 'ledger.sqlite'
    units = [1, 0.5, 0, -0.5, -1]
    forecasts, quotes, decisions, _ = _bundle(count=5, prefix='settle')
    for index, decision in enumerate(decisions):
        decision['exec_hk'] = 1.8
        quotes[index]['hk_odds'] = 1.8
    record_v2_daily_bundle(db, forecasts, quotes, decisions)
    results = pd.DataFrame([{'decision_id': item['decision_id'], 'unit': unit}
                            for item, unit in zip(decisions, units)])
    assert settle_v2_decisions(db, results) == {'v2_settlements': 5}
    assert settle_v2_decisions(db, results) == {'v2_settlements': 0}
    with sqlite3.connect(db) as conn:
        settled = conn.execute('SELECT unit,real_pnl_u,outcome_label,is_unbeaten,is_profit '
                               'FROM v2_settlements ORDER BY decision_id').fetchall()
    by_unit = {row[0]: row[1:] for row in settled}
    assert by_unit[1] == (1.8, 'full_win', 1, 1)
    assert by_unit[0.5] == (0.9, 'half_win', 1, 1)
    assert by_unit[0] == (0.0, 'push', 1, 0)
    assert by_unit[-0.5] == (-0.5, 'half_loss', 0, 0)
    assert by_unit[-1] == (-1.0, 'full_loss', 0, 0)
    revised = pd.DataFrame([{'decision_id': decisions[0]['decision_id'], 'unit': -1}])
    assert settle_v2_decisions(db, revised) == {'v2_settlements': 0}
    assert settle_v2_decisions(db, revised, overwrite=True) == {'v2_settlements': 1}
    with sqlite3.connect(db) as conn:
        assert conn.execute('SELECT real_pnl_u FROM v2_settlements WHERE decision_id=?',
                             (decisions[0]['decision_id'],)).fetchone()[0] == -1.0


def test_export_csv_has_bom_and_chinese_text(tmp_path):
    db = tmp_path / 'ledger.sqlite'
    bundle = _bundle()
    record_v2_daily_bundle(db, *bundle[:3])
    files = export_v2_tables_csv(db, tmp_path / 'csv')
    assert set(files) == {'v2_forecasts', 'v2_quotes', 'v2_decisions', 'v2_settlements'}
    for path in files.values():
        assert path.read_bytes().startswith(b'\xef\xbb\xbf')
    assert '主队' in files['v2_forecasts'].read_text(encoding='utf-8-sig')
    assert '理由卡' in files['v2_decisions'].read_text(encoding='utf-8-sig')


def test_settlement_derives_asian_outcome_from_scores(tmp_path):
    db = tmp_path / 'ledger.sqlite'
    forecasts, quotes, decisions, _ = _bundle(prefix='score')
    decisions[0]['exec_line'] = 2.75
    quotes[0]['line'] = 2.75
    record_v2_daily_bundle(db, forecasts, quotes, decisions)
    results = pd.DataFrame([{'match_id': decisions[0]['match_id'], 'pair_id': decisions[0]['pair_id'],
                             'actual_home_score': 2, 'actual_away_score': 1}])
    assert settle_v2_decisions(db, results) == {'v2_settlements': 1}
    with sqlite3.connect(db) as conn:
        row = conn.execute('SELECT actual_metric_value,unit,real_pnl_u,outcome_label FROM v2_settlements').fetchone()
    assert row == (3.0, 0.5, 0.45, 'half_win')


def test_team_total_settlement_uses_target_team_and_quarter_lines(tmp_path):
    db = tmp_path / 'team-total.sqlite'
    markets = [
        ('home_card_ft', 5.5, 'full_win'), ('away_card_ft', 3.5, 'full_win'),
        ('home_card_ft', 5.75, 'half_win'), ('home_card_ft', 6.25, 'half_loss'),
        ('home_card_ft', 6.0, 'push'), ('home_card_ft', 6.5, 'full_loss'),
    ]
    forecasts, quotes, decisions = [], [], []
    for index, (market, line, _) in enumerate(markets):
        mid, fid, qid, did = f'm{index}', f'f{index}', f'q{index}', f'd{index}'
        pair = f'{mid}_{market}'
        forecasts.append({'forecast_id': fid, 'match_id': mid, 'pair_id': pair,
            'mcat': 'card', 'kind': 'team_total', 'side_tag': 'over'})
        quotes.append({'quote_id': qid, 'forecast_id': fid, 'match_id': mid, 'pair_id': pair,
            'market_key': market, 'side_tag': 'over', 'line': line, 'hk_odds': 0.9})
        decisions.append({'decision_id': did, 'forecast_id': fid, 'quote_id': qid,
            'match_id': mid, 'pair_id': pair, 'exec_line': line, 'exec_hk': 0.9})
    record_v2_daily_bundle(db, forecasts, quotes, decisions)
    results = pd.DataFrame([{'match_id': f'm{i}', '主队黄牌': 6, '主队红牌': 0,
        '客队黄牌': 4, '客队红牌': 0} for i in range(len(markets))])
    assert settle_v2_decisions(db, results) == {'v2_settlements': len(markets)}
    with sqlite3.connect(db) as conn:
        settled = dict(conn.execute('SELECT decision_id,outcome_label FROM v2_settlements'))
    assert [settled[f'd{i}'] for i in range(len(markets))] == [item[2] for item in markets]


def test_team_total_without_target_side_fails_closed(tmp_path):
    db = tmp_path / 'team-total-unknown.sqlite'
    forecasts, quotes, decisions = _bundle(prefix='unknown-team')[:3]
    forecasts[0].update(kind='team_total', mcat='card', pair_id='unknown')
    quotes[0].update(market_key='card_asian', pair_id='unknown')
    decisions[0].update(pair_id='unknown')
    record_v2_daily_bundle(db, forecasts, quotes, decisions)
    with pytest.raises(ValueError, match='目标队|主客队'):
        settle_v2_decisions(db, pd.DataFrame([{'match_id': decisions[0]['match_id'],
            '主队黄牌': 6, '主队红牌': 0, '客队黄牌': 4, '客队红牌': 0}]))


def test_decision_contract_is_immutable_idempotent_and_track_scoped(tmp_path):
    db = tmp_path / 'contract.sqlite'
    forecasts, quotes, decisions, _ = _bundle(prefix='contract')
    decision = decisions[0]
    record_v2_daily_bundle(db, forecasts, quotes, decisions)
    settle_v2_decisions(db, pd.DataFrame([{'decision_id': decision['decision_id'],
        'unit': 1, 'actual_metric_value': 3}]))
    record_v2_daily_bundle(db, forecasts, quotes, decisions)
    changed = [dict(row) for row in decisions]
    changed[0].update(exec_hk=0.95, exec_line=3.5)
    changed_quotes = [dict(row) for row in quotes]
    changed_quotes[0].update(hk_odds=0.95, line=3.5)
    with pytest.raises(ValueError, match='已结算|不同合同'):
        record_v2_daily_bundle(db, forecasts, changed_quotes, changed)
    with sqlite3.connect(db) as conn:
        assert conn.execute('SELECT exec_hk,exec_line FROM v2_decisions').fetchone() == (0.9, 2.5)
        assert conn.execute('SELECT outcome_label FROM v2_settlements').fetchone() == ('full_win',)

    live_forecasts = [dict(row, forecast_id=row['forecast_id'] + ':live', track='live') for row in forecasts]
    live_quotes = [dict(row, quote_id=row['quote_id'] + ':live', forecast_id=live_forecasts[0]['forecast_id']) for row in quotes]
    live_decisions = [dict(row, decision_id=row['decision_id'] + ':live', forecast_id=live_forecasts[0]['forecast_id'],
                           quote_id=live_quotes[0]['quote_id'], track='live') for row in decisions]
    record_v2_daily_bundle(db, live_forecasts, live_quotes, live_decisions)
    with sqlite3.connect(db) as conn:
        assert conn.execute('SELECT COUNT(*) FROM v2_decisions').fetchone()[0] == 2
        assert conn.execute('SELECT track FROM v2_decisions ORDER BY track').fetchall() == [('early',), ('live',)]


def test_v2_legacy_tables_migrate_track_and_derived_quote_tag(tmp_path):
    db = tmp_path / 'legacy.sqlite'
    with sqlite3.connect(db) as conn:
        conn.executescript('''
        CREATE TABLE v2_forecasts (forecast_id TEXT PRIMARY KEY, run_date TEXT, as_of_utc TEXT,
            model_id TEXT, role TEXT, track TEXT, match_id TEXT, pair_id TEXT, league TEXT,
            kickoff_utc TEXT, home_team TEXT, away_team TEXT, mcat TEXT, kind TEXT, is_half INTEGER,
            side_tag TEXT, line REAL, score REAL, signal_tier TEXT, explanation_json TEXT, created_at_utc TEXT);
        CREATE TABLE v2_quotes (quote_id TEXT PRIMARY KEY, forecast_id TEXT, match_id TEXT,
            pair_id TEXT, quote_source TEXT, bookmaker TEXT, quote_time_utc TEXT, hk_odds REAL,
            line REAL, alt_hk REAL, alt_line REAL, pool_tag TEXT CHECK(pool_tag IN ('real_main','real_alt_quote')),
            created_at_utc TEXT);
        INSERT INTO v2_quotes VALUES ('old-q',NULL,'m','p',NULL,NULL,NULL,0.9,2.5,NULL,NULL,'real_main',NULL);
        CREATE TABLE v2_decisions (decision_id TEXT PRIMARY KEY, forecast_id TEXT, quote_id TEXT,
            run_date TEXT, model_id TEXT, role TEXT, match_id TEXT, pair_id TEXT, decision_type TEXT,
            signal_tier TEXT, stake_units REAL, exec_hk REAL, exec_line REAL, reason TEXT, created_at_utc TEXT);
        ''')
        init_v2_tables(conn)
        columns = {row[1] for row in conn.execute('PRAGMA table_info(v2_decisions)')}
        assert 'track' in columns
        conn.execute("INSERT INTO v2_quotes (quote_id,pool_tag) VALUES ('derived-q','derived_star')")
        assert conn.execute('SELECT COUNT(*) FROM v2_quotes').fetchone()[0] == 2


def test_daily_quote_metadata_does_not_fabricate_source_or_time(tmp_path):
    assert predict_daily._v2_quote_fields({'is_star': 1, 'pool_tag': 'Derived_Star'}, 'now') == {
        'bookmaker': None, 'quote_time_utc': None, 'pool_tag': 'derived_star'}
    assert predict_daily._v2_quote_fields({'is_star': 0, 'odds_source': 'snapshot'}, 'now') == {
        'bookmaker': None, 'quote_time_utc': None, 'pool_tag': 'real_main'}
    db = tmp_path / 'derived-quotes.sqlite'
    forecasts, quotes, decisions, _ = _bundle(prefix='quote-tags')
    quotes[0]['pool_tag'] = predict_daily._v2_quote_fields(
        {'is_star': 1, 'pool_tag': 'Derived_Star'})['pool_tag']
    record_v2_daily_bundle(db, forecasts, quotes, decisions)
    with sqlite3.connect(db) as conn:
        assert conn.execute('SELECT pool_tag FROM v2_quotes').fetchone() == ('derived_star',)


def test_prematch_quote_metadata_uses_only_real_source_fields():
    from model.features.v2_prematch import _quote_metadata

    assert _quote_metadata({'as_of_utc': 'fake'}) == {'bookmaker': None, 'quote_time': None}
    assert _quote_metadata({'odds_collected_at': 'real-time', 'odds_source': 'Bet365 snapshot'}) == {
        'bookmaker': 'Bet365', 'quote_time': 'real-time'}


def test_settlement_covers_nine_markets_home_away_cards_and_skips_unfinished(tmp_path):
    """用临时主库 fixtures 覆盖九类实盘市场、主客方向和未完赛保护。"""
    db = tmp_path / 'settlement.sqlite'
    conn = sqlite3.connect(db)
    conn.execute('''CREATE TABLE fixtures (
        fixture_id INTEGER PRIMARY KEY, status TEXT, home_goals INTEGER, away_goals INTEGER,
        home_corners INTEGER, away_corners INTEGER, home_yellows INTEGER, away_yellows INTEGER,
        home_reds INTEGER, away_reds INTEGER, raw_json TEXT)''')
    specs = [
        ('30101', 'goal', 'hcap', 0, 'home', -0.5, 2, 1, 1, 0, 0, 0, 0, 0),
        ('30102', 'goal', 'hcap', 1, 'away', 0.5, 2, 1, 1, 0, 0, 0, 0, 0),
        ('30103', 'goal', 'total', 0, 'over', 2.5, 2, 1, 1, 0, 0, 0, 0, 0),
        ('30104', 'goal', 'total', 1, 'under', 1.5, 2, 1, 1, 0, 0, 0, 0, 0),
        ('30105', 'corner', 'hcap', 0, 'home', -1.5, 2, 1, 1, 0, 0, 0, 0, 0),
        ('30106', 'corner', 'hcap', 0, 'away', 1.5, 2, 1, 1, 0, 0, 0, 0, 0),
        ('30107', 'corner', 'total', 0, 'over', 9.5, 2, 1, 1, 0, 0, 0, 0, 0),
        ('30108', 'corner', 'total', 1, 'under', 5.5, 2, 1, 1, 0, 0, 0, 0, 0),
        ('30109', 'card', 'hcap', 0, 'home', -0.5, 2, 1, 1, 0, 0, 0, 0, 0),
        ('30110', 'card', 'hcap', 0, 'away', 0.5, 2, 1, 1, 0, 0, 0, 0, 0),
        ('30111', 'card', 'total', 0, 'under', 7.5, 2, 1, 1, 0, 0, 0, 0, 0),
    ]
    forecasts, quotes, decisions = [], [], []
    for index, (match_id, mcat, kind, is_half, side, line, hg, ag, h1, a1, hc, ac, hy, ay) in enumerate(specs):
        fid, qid, did = f'f-{match_id}', f'q-{match_id}', f'd-{match_id}'
        market_key = ('asian_handicap' if mcat == 'goal' else f'{mcat}_asian') if kind == 'hcap' else f'{mcat}_line'
        if is_half:
            market_key += '_half'
        forecasts.append({'forecast_id': fid, 'match_id': match_id, 'pair_id': f'p-{match_id}',
            'kind': kind, 'mcat': mcat, 'is_half': is_half, 'side_tag': side})
        quotes.append({'quote_id': qid, 'forecast_id': fid, 'match_id': match_id, 'pair_id': f'p-{match_id}',
            'market_key': market_key, 'side_tag': side, 'hk_odds': 0.9, 'line': line})
        decisions.append({'decision_id': did, 'forecast_id': fid, 'quote_id': qid, 'match_id': match_id,
            'pair_id': f'p-{match_id}', 'exec_hk': 0.9, 'exec_line': line})
        raw = {'goals': {'half_home': h1, 'half_away': a1},
               'corners': {'home': 8, 'away': 5, 'half_home': 3, 'half_away': 1},
               'events': ([{'team': 'home', 'type': 'yellow_card', 'minute': '10', 'player_id': 'home-p1'},
                           {'team': 'home', 'type': 'red_card', 'minute': '10', 'player_id': 'home-p1'}]
                          if mcat == 'card' else [])}
        status = 'finished'
        conn.execute('INSERT INTO fixtures VALUES (?,?,?,?,?,?,?,?,?,?,?)',
            (int(match_id), status, hg, ag, 8, 5, 3 if mcat == 'card' else 0,
             2 if mcat == 'card' else 0, 1 if mcat == 'card' else 0, 0, json.dumps(raw)))

    # 客让半球、主队 2:1 时，客队方向必须全输。
    for match_id, status in (('30112', 'postponed'), ('30113', 'finished')):
        fid, qid, did = f'f-{match_id}', f'q-{match_id}', f'd-{match_id}'
        forecasts.append({'forecast_id': fid, 'match_id': match_id, 'pair_id': f'p-{match_id}',
            'kind': 'hcap', 'mcat': 'goal', 'is_half': 0, 'side_tag': 'away'})
        quotes.append({'quote_id': qid, 'forecast_id': fid, 'match_id': match_id, 'pair_id': f'p-{match_id}',
            'market_key': 'asian_handicap', 'side_tag': 'away', 'hk_odds': 0.9, 'line': 0.5})
        decisions.append({'decision_id': did, 'forecast_id': fid, 'quote_id': qid, 'match_id': match_id,
            'pair_id': f'p-{match_id}', 'exec_hk': 0.9, 'exec_line': 0.5})
        conn.execute('INSERT INTO fixtures VALUES (?,?,?,?,?,?,?,?,?,?,?)',
            (int(match_id), status, 2 if status == 'postponed' else None,
             1 if status == 'postponed' else None, None, None, None, None, None, None, '{}'))
    conn.commit()
    conn.close()

    record_v2_daily_bundle(db, forecasts, quotes, decisions)
    input_results = pd.DataFrame([{'match_id': item[0]} for item in specs] +
                                 [{'match_id': '30112'}, {'match_id': '30113'}])
    expected = [1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0]
    assert settle_v2_decisions(db, input_results) == {'v2_settlements': len(specs)}
    assert settle_v2_decisions(db, input_results) == {'v2_settlements': 0}
    with sqlite3.connect(db) as conn:
        rows = conn.execute('SELECT decision_id,unit,actual_metric_value FROM v2_settlements').fetchall()
        saved = {row[0]: row[1:] for row in rows}
    assert [saved[f"d-{item[0]}"][0] for item in specs] == expected
    assert saved['d-30109'][1] == 2  # 主队有效牌 4 张减客队 2 张。
    assert saved['d-30111'][1] == 6  # 总牌数同样扣除主队两黄变红的 1 张。
    assert 'd-30112' not in saved and 'd-30113' not in saved
    assert saved['d-30102'][0] == -1.0


def test_weekly_monitor_uses_main_db_default_and_fails_clearly(tmp_path, monkeypatch, capsys):
    """周报 CLI 默认指向项目主库，缺数据库或表时给出中文错误且不创建数据库。"""
    import sys

    captured = {}
    build_report = monitor_v2.build_weekly_monitor_report
    monkeypatch.setattr(monitor_v2, 'build_weekly_monitor_report',
                        lambda db, deployment, **kwargs: captured.update(db=db) or {'health': 'GREEN'})
    monkeypatch.setattr(monitor_v2, 'render_weekly_monitor_md', lambda report: '周报')
    out_dir = tmp_path / 'report'
    monkeypatch.setattr(sys, 'argv', ['monitor_v2.py', '--out-dir', str(out_dir)])
    assert monitor_v2.main() == 0
    assert captured['db'] == Path(__file__).resolve().parents[1] / 'data' / 'europe_football.sqlite3'
    monkeypatch.setattr(monitor_v2, 'build_weekly_monitor_report', build_report)

    missing = tmp_path / 'missing.sqlite'
    monkeypatch.setattr(sys, 'argv', ['monitor_v2.py', '--db', str(missing)])
    assert monitor_v2.main() == 1
    assert '数据库文件不存在' in capsys.readouterr().out
    assert not missing.exists()

    empty = tmp_path / 'empty.sqlite'
    sqlite3.connect(empty).close()
    monkeypatch.setattr(sys, 'argv', ['monitor_v2.py', '--db', str(empty)])
    assert monitor_v2.main() == 1
    assert '缺少 v2_decisions 表' in capsys.readouterr().out


def test_weekly_report_excludes_watchlist_and_reports_metrics_and_alerts(tmp_path):
    db = tmp_path / 'ledger.sqlite'
    date = datetime.now(timezone.utc).date().isoformat()
    # 交替胜负：不败率 50%，最大连黑 1；每组净亏 0.1u，累计最大回撤 1.7u。
    units = [1, -1] * 8
    for bundle in (_bundle('prod', 'report', 16, units=units, day=date),
                   _bundle('prod', 'watch', 1, decision_type='watchlist_only', units=[-1], day=date),
                   _bundle('shadow', 'shadow', 1, units=[1], day=date)):
        record_v2_daily_bundle(db, *bundle[:3])
        settle_v2_decisions(db, pd.DataFrame(bundle[3]))
    deployment = tmp_path / 'active.json'
    deployment.write_text(json.dumps({'prod': PROD, 'shadow': SHADOW, 'rollback_target': SHADOW}), encoding='utf-8')
    report = build_weekly_monitor_report(db, deployment, baseline_unb_pct=63.12)
    assert report['prod']['settled_bets'] == 16
    assert report['prod']['unbeaten_pct'] == 50.0
    assert report['prod']['max_losing_streak'] == 1
    assert report['prod']['max_drawdown_u'] == 1.7
    assert report['prod']['worst_day_u'] == -0.8
    assert report['prod']['flat_roi_pct'] == -5.0
    assert report['watchlist']['prod'] == 1
    assert report['health'] == 'YELLOW'
    assert any(alert['code'] == 'low_unbeaten_rate' for alert in report['alerts'])
    markdown = render_weekly_monitor_md(report)
    assert '观察单（不计入正式战绩）' in markdown
    assert '回滚指引' in markdown

    # 六连黑同时超过最大回撤和连黑阈值，健康状态应升级到 RED。
    db_red = tmp_path / 'red.sqlite'
    bundle = _bundle('prod', 'losses', 6, units=[-1] * 6, day=date)
    record_v2_daily_bundle(db_red, *bundle[:3])
    settle_v2_decisions(db_red, pd.DataFrame(bundle[3]))
    red = build_weekly_monitor_report(db_red, deployment, max_dd_alert_u=5, max_streak_alert=5)
    assert red['health'] == 'RED'
    assert {alert['code'] for alert in red['alerts']} >= {'max_drawdown', 'losing_streak'}


def test_weekly_report_scales_pnl_by_stake_without_changing_outcome_rates(tmp_path):
    db = tmp_path / 'half-stake.sqlite'
    date = datetime.now(timezone.utc).date().isoformat()
    bundle = _bundle('prod', 'mixed-stake', 2, units=[1, -1], day=date)
    bundle[2][0]['stake_units'] = 0.5
    bundle[2][1]['stake_units'] = 1.0
    record_v2_daily_bundle(db, *bundle[:3])
    settle_v2_decisions(db, pd.DataFrame(bundle[3]))
    deployment = tmp_path / 'active.json'
    deployment.write_text(json.dumps({'prod': PROD, 'shadow': SHADOW}), encoding='utf-8')

    metrics = build_weekly_monitor_report(db, deployment)['prod']
    assert metrics['unbeaten_pct'] == 50.0
    assert metrics['decisive_win_pct'] == 50.0
    assert metrics['max_losing_streak'] == 1
    assert metrics['net_u'] == -0.55
    assert metrics['flat_roi_pct'] == -36.67
    assert metrics['max_drawdown_u'] == 1.0
    assert metrics['worst_day_u'] == -0.55


def test_weekly_monitor_reports_zero_settlements_and_overdue_formal_decisions(tmp_path):
    db = tmp_path / 'unsettled.sqlite'
    date = datetime.now(timezone.utc).date().isoformat()
    forecasts, quotes, decisions, _ = _bundle('prod', 'late', day=date)
    kickoff = (datetime.now(timezone.utc) - pd.Timedelta(hours=4)).isoformat()
    forecasts[0]['kickoff_utc'] = kickoff
    record_v2_daily_bundle(db, forecasts, quotes, decisions)
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE fixtures (fixture_id TEXT, status TEXT, kickoff_utc TEXT)')
        conn.execute('INSERT INTO fixtures VALUES (?,?,?)', ('late-m0', 'finished', kickoff))
    deployment = tmp_path / 'active.json'
    deployment.write_text(json.dumps({'prod': PROD, 'shadow': SHADOW}), encoding='utf-8')

    report = build_weekly_monitor_report(db, deployment)
    assert report['settled_count'] == 0
    assert report['health'] == 'INSUFFICIENT_DATA'
    assert report['unsettled_decisions'] == 1
    assert report['oldest_unsettled_kickoff'] == kickoff
    assert report['latest_finished_fixture_utc'] == kickoff
    alert = next(item for item in report['alerts'] if item['code'] == 'unsettled_decisions')
    assert '1 注' in alert['message'] and kickoff in alert['message']


def test_rollback_switches_prod_and_rejects_prototype_targets(tmp_path):
    deployment = tmp_path / 'active.json'
    deployment.write_text(json.dumps({
        'prod': PROD,
        'rollback_target': SHADOW,
        'packages': {
            'prod': {'canonical_id': PROD, 'package_path': 'prod.joblib'},
            'rollback_target': {'canonical_id': SHADOW, 'package_path': 'rollback.joblib'},
        },
    }), encoding='utf-8')
    rolled = rollback_deployment(deployment, reason='test_reason')
    assert rolled['prod'] == SHADOW
    assert rolled['packages']['prod']['canonical_id'] == SHADOW
    assert rolled['previous_prod'] == PROD
    assert rolled['rollback_reason'] == 'test_reason'
    assert rolled['updated_at_utc']
    assert json.loads(deployment.read_text(encoding='utf-8')) == rolled

    prototype = tmp_path / 'prototype.json'
    prototype.write_text(json.dumps({'prod': PROD,
        'rollback_target': 'big5.closing_proxy.multi.dist_challenger-v1.0.0'}), encoding='utf-8')
    with pytest.raises(ValueError, match='非 prototype'):
        rollback_deployment(prototype)
    invalid = tmp_path / 'invalid.json'
    invalid.write_text(json.dumps({'prod': PROD, 'rollback_target': 'not-a-model'}), encoding='utf-8')
    with pytest.raises(ValueError, match='未注册|非法|prototype|模型'):
        rollback_deployment(invalid)


def test_two_tier_empty_day_watchlist_and_html_card(tmp_path):
    """空仓日仍产出焦点观察与无外链离线 HTML 报告，且部署声明可正常读取。"""
    from core.picks_common import export_picks_bom_csv, render_daily_report_html, split_daily_tiers
    from model.registry.deployment import load_active_deployment

    active = load_active_deployment()
    assert active['prod'] == 'big5.closing_proxy_early.multi.v34_clean-v3.4.0' and active['shadow'] is None
    assert active['rollback_target'] == 'big5.closing_proxy_early.multi.v30_clean-v3.0.0'
    cands = pd.DataFrame([
        {'match_id': 'm1', 'matchup': '国米 vs 尤文', 'market': '全场角球', 'option': '小', 'cur_line': 9.5, 'hk_odds': 0.90, 'score': 1.35, 'score_shadow': 1.20},
        {'match_id': 'm2', 'matchup': '阿森纳 vs 切尔西', 'market': '全场牌数', 'option': '小', 'cur_line': 4.5, 'hk_odds': 0.88, 'score': 1.45, 'score_shadow': 1.20},
        {'match_id': 'm3', 'matchup': '拜仁 vs 多特', 'market': '全场进球', 'option': '大', 'cur_line': 3.0, 'hk_odds': 0.92, 'score': 1.10, 'score_shadow': 1.05},
    ])
    actionable, _, watchlist = split_daily_tiers(cands, thresholds=active['thresholds'], watchlist_top_n=2)
    assert actionable.empty
    assert len(watchlist) == 2 and set(watchlist['decision_type']) == {'watchlist_only'}
    html_text = render_daily_report_html('测试日报', actionable, watchlist, meta={'主推': PROD})
    assert '今日空仓' in html_text and '不计入正式战绩' in html_text and '国米 vs 尤文' in html_text
    csv_path = export_picks_bom_csv(watchlist, tmp_path / 'watch.csv')
    assert csv_path.read_bytes().startswith(b'\xef\xbb\xbf')


def test_all20_derived_star_enters_formal_daily_tiers_with_origin_marked():
    from core.picks_common import split_daily_tiers

    active = {"pool": "all_20", "watchlist_only_markets": ["全场让角", "半场主让角*"]}
    eligible = pd.DataFrame([
        {"match_id": "derived-official", "market": "全场主队角球*", "score": 1.85,
         "pool_tag": "Derived_Star", "is_star": 1, "price_origin": "model_derived"},
        {"match_id": "derived-reference", "market": "全场客队角球*", "score": 1.70,
         "pool_tag": "Derived_Star", "is_star": 1, "price_origin": "model_derived"},
        {"match_id": "watch", "market": "全场让角", "score": 2.10,
         "pool_tag": "Real_Asian", "is_star": 0, "price_origin": "bookmaker"},
    ])
    watch_markets = set(active["watchlist_only_markets"])
    observed = eligible[eligible["market"].isin(watch_markets)].copy()
    observed["decision_type"] = "watchlist_only"
    observed["stake_units"] = 0.0
    formal = predict_daily._formal_daily_candidates(eligible, observed, active, watch_markets)
    official, reference, watchlist = split_daily_tiers(
        formal, thresholds={"reference": 1.6, "regular": 1.8, "high_confidence": 2.0, "super_signal": 2.2},
    )
    assert official.iloc[0]["match_id"] == "derived-official"
    assert official.iloc[0]["decision_type"] == "official_pick"
    assert official.iloc[0]["price_origin"] == "model_derived"
    assert official.iloc[0]["quote_basis"] == "derived_research"
    assert reference.iloc[0]["match_id"] == "derived-reference"
    assert reference.iloc[0]["decision_type"] == "reference_pick"
    assert watchlist.empty
    assert observed.iloc[0]["market"] == "全场让角"
    assert observed.iloc[0]["decision_type"] == "watchlist_only"


def test_corner_solo_is_limited_independently_and_deduplicates_exact_main_contract():
    eligible = pd.DataFrame([
        {"match_id": "m1", "market_key": "corner_line", "side_tag": "over", "line": 9.5,
         "score": 1.8, "pair_id": "c1"},
        {"match_id": "m1", "market_key": "away_corner_ft", "side_tag": "over", "line": 4.5,
         "score": 1.7, "pair_id": "c2"},
        {"match_id": "m2", "market_key": "corner_line", "side_tag": "over", "line": 9.5,
         "score": 1.9, "pair_id": "c3"},
        {"match_id": "m2", "market_key": "corner_line", "side_tag": "under", "line": 9.5,
         "score": 1.6, "pair_id": "c4"},
        {"match_id": "m3", "market_key": "away_corner_h1", "side_tag": "under", "line": 2.5,
         "score": 1.49, "pair_id": "c5"},
    ])
    main = pd.DataFrame([{
        "match_id": "m2", "market_key": "corner_line", "side_tag": "over", "line": 9.5,
    }])
    corners = predict_daily._corner_candidates(eligible, main)
    assert corners[["match_id", "market_key", "side_tag"]].to_dict("records") == [
        {"match_id": "m1", "market_key": "corner_line", "side_tag": "over"},
        {"match_id": "m2", "market_key": "corner_line", "side_tag": "under"},
    ]
    assert set(corners["signal_track"]) == {"corner_solo"}
    assert set(corners["stake_units"]) == {1.0}


def test_board_score_vip_equivalence_and_piecewise_boundaries(tmp_path):
    import numpy as np
    from model.core.settlement_probability_head import (
        SettlementProbabilityHead, compute_board_score, is_vip_signal,
    )

    for p, ev, cold in [(0.66, 0.0, False), (0.70, 0.1, False), (0.73, 0.0, False),
                        (0.99, -0.01, False), (0.99, 10.0, True), (0.659999, 1.0, False)]:
        assert (compute_board_score(p, ev, cold) >= 90.0) == is_vip_signal(p, ev, cold)
    probs = np.linspace(0.0, 1.0, 1001)
    for ev in (-1.0, 0.0, 1.0):
        for cold in (False, True):
            scores = np.array([compute_board_score(float(p), ev, cold) for p in probs], dtype=float)
            assert np.all(np.diff(scores) >= -1e-12)
            for p, sc in zip(probs, scores):
                assert (sc >= 90.0) == is_vip_signal(float(p), ev, cold)
    assert compute_board_score(0.66, 0.0) == 90.0
    assert compute_board_score(0.70, 0.0) == 95.0
    assert compute_board_score(0.73, 0.0) == 99.0
    assert compute_board_score(0.99, -0.01) == 89.0
    assert compute_board_score(0.99, 1.0, cold_start=True) == 89.0

    head = SettlementProbabilityHead()
    path = head.save(tmp_path / "h0_f2.joblib", {"training_matches": 400})
    loaded, metadata = SettlementProbabilityHead.load(path)
    assert loaded.cold_start is True
    assert metadata["training_matches"] == 400

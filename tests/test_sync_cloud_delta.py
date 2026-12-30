import contextlib
import gzip
import io
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app import sync_cloud_delta


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'code' / 'app' / 'sync_cloud_delta.py'

SCHEMAS = {
    'odds_snapshots': '''CREATE TABLE odds_snapshots (
        id INTEGER PRIMARY KEY, source TEXT NOT NULL, league TEXT NOT NULL,
        season TEXT NOT NULL, fixture_id TEXT NOT NULL, kickoff_utc TEXT NOT NULL,
        home_team TEXT NOT NULL, away_team TEXT NOT NULL, collected_at TEXT NOT NULL,
        bookmaker TEXT NOT NULL, odds_json TEXT NOT NULL)''',
    'lineup_snapshots': '''CREATE TABLE lineup_snapshots (
        id INTEGER PRIMARY KEY, source TEXT NOT NULL, league TEXT NOT NULL, season TEXT NOT NULL,
        fixture_id TEXT NOT NULL, kickoff_utc TEXT NOT NULL, collected_at TEXT NOT NULL,
        payload TEXT NOT NULL)''',
    'v2_forecasts': '''CREATE TABLE v2_forecasts (
      forecast_id TEXT PRIMARY KEY, run_date TEXT, as_of_utc TEXT, model_id TEXT,
      role TEXT CHECK(role IN ('prod','shadow')), track TEXT CHECK(track IN ('early','live')),
      match_id TEXT, pair_id TEXT, league TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT,
      target_team TEXT, mcat TEXT, kind TEXT, is_half INTEGER, side_tag TEXT, line REAL, score REAL,
      signal_tier TEXT, explanation_json TEXT, created_at_utc TEXT)''',
    'v2_quotes': '''CREATE TABLE v2_quotes (
      quote_id TEXT PRIMARY KEY, forecast_id TEXT, snapshot_id TEXT, match_id TEXT, pair_id TEXT,
      market_key TEXT, side_tag TEXT, quote_source TEXT, bookmaker TEXT, quote_time_utc TEXT,
      hk_odds REAL, line REAL, alt_hk REAL, alt_line REAL,
      pool_tag TEXT CHECK(pool_tag IN ('real_main','real_alt_quote','derived_star')),
      created_at_utc TEXT, FOREIGN KEY(forecast_id) REFERENCES v2_forecasts(forecast_id))''',
    'v2_decisions': '''CREATE TABLE v2_decisions (
      decision_id TEXT PRIMARY KEY, forecast_id TEXT, quote_id TEXT, run_date TEXT, model_id TEXT,
      role TEXT CHECK(role IN ('prod','shadow')), track TEXT CHECK(track IN ('early','live')),
      match_id TEXT, pair_id TEXT, decision_type TEXT CHECK(decision_type IN ('official_pick','watchlist_only')),
      signal_tier TEXT, stake_units REAL, exec_hk REAL, exec_line REAL, reason TEXT, created_at_utc TEXT,
      FOREIGN KEY(forecast_id) REFERENCES v2_forecasts(forecast_id),
      FOREIGN KEY(quote_id) REFERENCES v2_quotes(quote_id))''',
    'v2_settlements': '''CREATE TABLE v2_settlements (
      decision_id TEXT PRIMARY KEY, settled_at_utc TEXT, match_id TEXT, actual_home_score REAL,
      actual_away_score REAL, actual_metric_value REAL, unit REAL CHECK(unit IN (1,0.5,0,-0.5,-1)),
      real_pnl_u REAL, outcome_label TEXT CHECK(outcome_label IN ('full_win','half_win','push','half_loss','full_loss')),
      is_unbeaten INTEGER CHECK(is_unbeaten IN (0,1)), is_profit INTEGER CHECK(is_profit IN (0,1)),
      FOREIGN KEY(decision_id) REFERENCES v2_decisions(decision_id))''',
}


def create_db(path, tables=SCHEMAS):
    conn = sqlite3.connect(path)
    for name, sql in tables.items():
        conn.execute(sql)
    conn.commit()
    return conn


def add_bundle(conn, prefix='cloud', day=None, odds_id=1, lineup_id=1):
    day = day or datetime.now(timezone.utc).date().isoformat()
    stamp = day + 'T10:00:00+00:00'
    conn.execute('INSERT INTO odds_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                 (odds_id, '5Dollar', 'EPL', '2026', prefix + '-match', stamp, 'A', 'B', stamp, 'Bet365', '{}'))
    conn.execute('INSERT INTO lineup_snapshots VALUES (?,?,?,?,?,?,?,?)',
                 (lineup_id, 'PitchAPI', 'EPL', '2026', prefix + '-match', stamp, stamp, '{}'))
    conn.execute('''INSERT INTO v2_forecasts
        (forecast_id,run_date,match_id,role,track) VALUES (?,?,?,'prod','early')''',
        (prefix + '-f', day, prefix + '-match'))
    conn.execute('''INSERT INTO v2_quotes (quote_id,forecast_id,quote_time_utc)
        VALUES (?,?,?)''', (prefix + '-q', prefix + '-f', stamp))
    conn.execute('''INSERT INTO v2_decisions
        (decision_id,forecast_id,quote_id,run_date,match_id,role,track,decision_type)
        VALUES (?,?,?, ?,?,'prod','early','official_pick')''',
        (prefix + '-d', prefix + '-f', prefix + '-q', day, prefix + '-match'))
    conn.execute('''INSERT INTO v2_settlements
        (decision_id,settled_at_utc,match_id,unit,outcome_label,is_unbeaten,is_profit)
        VALUES (?,?,?,1,'full_win',1,1)''', (prefix + '-d', stamp, prefix + '-match'))
    conn.commit()


def run_subprocess(*args, env=None, check=True):
    """通过真实子进程调用 CLI 入口，验证脚本可执行性、退出码、环境变量与标准输出/错误契约。"""
    return subprocess.run(
        [sys.executable, '-B', str(SCRIPT), *map(str, args)],
        cwd=ROOT, env=env, text=True, capture_output=True, check=check,
    )


def run(*args):
    """进程内直调 main(argv) 加速重复用例，并保持与 subprocess.run(..., check=True) 等价的返回/异常契约。"""
    argv = [str(item) for item in args]
    cmd = [sys.executable, '-B', str(SCRIPT), *argv]
    stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        try:
            code = sync_cloud_delta.main(argv)
        except SystemExit as exc:
            raw = exc.code
            code = 0 if raw is None else (raw if isinstance(raw, int) else 1)
            if isinstance(raw, str):
                stderr_buf.write(raw + '\n')
            if code != 0:
                raise subprocess.CalledProcessError(
                    code, cmd, output=stdout_buf.getvalue(), stderr=stderr_buf.getvalue(),
                ) from exc
        except Exception as exc:
            stderr_buf.write(f'{type(exc).__name__}: {exc}\n')
            raise subprocess.CalledProcessError(
                1, cmd, output=stdout_buf.getvalue(), stderr=stderr_buf.getvalue(),
            ) from exc
    return subprocess.CompletedProcess(cmd, int(code or 0), stdout_buf.getvalue(), stderr_buf.getvalue())


def counts(path):
    conn = sqlite3.connect(path)
    result = {table: conn.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0]
              for table in SCHEMAS if conn.execute(
                  "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()}
    conn.close()
    return result


def test_export_read_only_filters_and_gzip_contains_all_tables(tmp_path):
    source_path = tmp_path / 'cloud.sqlite3'
    conn = create_db(source_path)
    cutoff = datetime.now(timezone.utc).date()
    add_bundle(conn, 'old', (cutoff - timedelta(days=10)).isoformat())
    add_bundle(conn, 'new', cutoff.isoformat(), odds_id=2, lineup_id=2)
    conn.close()
    before = source_path.read_bytes()
    output = tmp_path / 'delta.sqlite3.gz'
    result = run('export', '--db', source_path, '--since', cutoff.isoformat(), '--days', '1', '--out', output)
    assert 'old' not in result.stdout
    assert source_path.read_bytes() == before
    unpacked = tmp_path / 'unpacked.sqlite3'
    with gzip.open(output, 'rb') as compressed, unpacked.open('wb') as raw:
        raw.write(compressed.read())
    assert counts(unpacked) == {name: 1 for name in SCHEMAS}
    conn = sqlite3.connect(unpacked)
    assert conn.execute('SELECT fixture_id FROM odds_snapshots').fetchone()[0] == 'new-match'
    assert conn.execute('SELECT forecast_id FROM v2_forecasts').fetchone()[0] == 'new-f'
    conn.close()


def test_merge_is_idempotent_and_does_not_replace_settlement(tmp_path):
    cloud = tmp_path / 'cloud.sqlite3'
    conn = create_db(cloud)
    add_bundle(conn)
    conn.close()
    local_path = tmp_path / 'local.sqlite3'
    local = create_db(local_path)
    local.execute('''INSERT INTO v2_settlements
        (decision_id,settled_at_utc,match_id,unit,outcome_label,is_unbeaten,is_profit)
        VALUES ('cloud-d','local-value','cloud-match',-1,'full_loss',0,0)''')
    local.commit()
    local.close()
    package = tmp_path / 'delta.sqlite3'
    run('export', '--db', cloud, '--since', '2000-01-01', '--out', package)
    first = run('merge', '--in', package, '--db', local_path)
    second = run('merge', '--in', package, '--db', local_path)
    assert 'v2_forecasts：1 / 0' in first.stdout
    assert 'v2_forecasts：0 / 1' in second.stdout
    assert counts(local_path)['v2_forecasts'] == 1
    local = sqlite3.connect(local_path)
    assert local.execute("SELECT settled_at_utc,unit FROM v2_settlements WHERE decision_id='cloud-d'").fetchone() == ('local-value', -1.0)
    local.close()


def test_snapshot_id_collisions_use_business_keys(tmp_path):
    cloud = tmp_path / 'cloud.sqlite3'
    conn = create_db(cloud)
    add_bundle(conn, 'cloud', odds_id=7, lineup_id=9)
    conn.close()
    local_path = tmp_path / 'local.sqlite3'
    local = create_db(local_path)
    local.execute("INSERT INTO odds_snapshots VALUES (7,'local','EPL','2025','old','k','A','B','t','Book','{}')")
    local.execute("INSERT INTO lineup_snapshots VALUES (9,'local','EPL','2025','old','k','t','{}')")
    local.commit()
    local.close()
    package = tmp_path / 'delta.sqlite3'
    run('export', '--db', cloud, '--since', '2000-01-01', '--out', package)
    run('merge', '--in', package, '--db', local_path)
    local = sqlite3.connect(local_path)
    odds = local.execute('SELECT id,fixture_id FROM odds_snapshots ORDER BY id').fetchall()
    lineups = local.execute('SELECT id,fixture_id FROM lineup_snapshots ORDER BY id').fetchall()
    assert len(odds) == len(lineups) == 2
    assert {row[1] for row in odds} == {'old', 'cloud-match'}
    assert {row[1] for row in lineups} == {'old', 'cloud-match'}
    local.close()


def test_dry_run_counts_without_changing_database(tmp_path):
    cloud = tmp_path / 'cloud.sqlite3'
    conn = create_db(cloud)
    add_bundle(conn)
    conn.close()
    package = tmp_path / 'delta.sqlite3'
    run('export', '--db', cloud, '--since', '2000-01-01', '--out', package)
    local_path = tmp_path / 'local.sqlite3'
    create_db(local_path).close()
    before = local_path.read_bytes()
    result = run('merge', '--in', package, '--db', local_path, '--dry-run')
    assert 'v2_settlements：1 / 0' in result.stdout
    assert local_path.read_bytes() == before


def test_missing_tables_are_skipped_on_export_and_merge(tmp_path):
    partial = tmp_path / 'partial.sqlite3'
    conn = create_db(partial, {'odds_snapshots': SCHEMAS['odds_snapshots']})
    stamp = datetime.now(timezone.utc).isoformat()
    conn.execute("INSERT INTO odds_snapshots VALUES (1,'src','EPL','2026','m','k','A','B',?,'Book','{}')", (stamp,))
    conn.commit()
    conn.close()
    package = tmp_path / 'partial-delta.sqlite3'
    run('export', '--db', partial, '--since', '2000-01-01', '--out', package)
    assert counts(package) == {'odds_snapshots': 1}
    local = tmp_path / 'local.sqlite3'
    run('merge', '--in', package, '--db', local)
    assert counts(local) == {'odds_snapshots': 1}


def test_days_window_excludes_older_rows(tmp_path):
    source = tmp_path / 'cloud.sqlite3'
    conn = create_db(source)
    today = datetime.now(timezone.utc).date()
    add_bundle(conn, 'old', (today - timedelta(days=4)).isoformat())
    add_bundle(conn, 'recent', (today - timedelta(days=1)).isoformat(), 2, 2)
    conn.close()
    package = tmp_path / 'days.sqlite3'
    run('export', '--db', source, '--days', '2', '--out', package)
    result = counts(package)
    assert result['v2_forecasts'] == 1
    conn = sqlite3.connect(package)
    assert conn.execute('SELECT forecast_id FROM v2_forecasts').fetchone()[0] == 'recent-f'
    conn.close()


def test_cli_subprocess_contract_exit_codes_env_and_streams(tmp_path):
    """保留真实子进程契约测试：验证 CLI 入口、环境变量、退出码与中文 stdout/stderr。"""
    cloud = tmp_path / 'cloud.sqlite3'
    conn = create_db(cloud)
    add_bundle(conn)
    conn.close()
    package = tmp_path / 'subproc-delta.sqlite3.gz'
    local = tmp_path / 'local.sqlite3'
    env = dict(os.environ)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PYTHONUTF8'] = '1'

    exported = run_subprocess('export', '--db', cloud, '--since', '2000-01-01', '--out', package, env=env)
    assert exported.returncode == 0
    assert 'v2_forecasts：1 行' in exported.stdout
    assert exported.stderr == ''

    merged = run_subprocess('merge', '--in', package, '--db', local, env=env)
    assert merged.returncode == 0
    assert 'v2_forecasts：1 / 0' in merged.stdout
    assert counts(local)['v2_forecasts'] == 1

    bad_days = run_subprocess('export', '--db', cloud, '--days', '-1', '--out', package, env=env, check=False)
    assert bad_days.returncode == 2
    assert '--days' in bad_days.stderr

    bad_pair = run_subprocess('merge', '--in', package, '--db', local, '--trusted-authority', 'a', env=env, check=False)
    assert bad_pair.returncode == 2
    assert 'trusted-authority' in bad_pair.stderr


def test_fixtures_export_and_merge_fills_null_without_status_overwrite(tmp_path):
    """验证 --include-fixtures 只读导出近期赛程、仅补空，未完赛状态非空冲突不覆写，且重复合并严格幂等。"""
    fixture_sql = '''CREATE TABLE fixtures (
        fixture_id TEXT PRIMARY KEY, kickoff_utc TEXT, status TEXT,
        home_goals INTEGER, away_goals INTEGER, home_cards INTEGER)'''
    cloud = tmp_path / 'cloud_fix.sqlite3'
    conn = create_db(cloud, tables={**SCHEMAS, 'fixtures': fixture_sql})
    conn.execute("INSERT INTO fixtures VALUES ('old-1','2020-01-01T12:00:00+00:00','FT',1,0,2)")
    conn.execute("INSERT INTO fixtures VALUES ('new-1','2026-12-20T15:00:00+00:00','FT',2,1,4)")
    conn.execute("INSERT INTO fixtures VALUES ('new-2','2026-12-21T15:00:00+00:00','FT',0,0,3)")
    conn.commit()
    conn.close()

    local_path = tmp_path / 'local_fix.sqlite3'
    local = create_db(local_path, tables={**SCHEMAS, 'fixtures': fixture_sql})
    local.execute("INSERT INTO fixtures VALUES ('new-1','2026-12-20T15:00:00+00:00','NS',NULL,NULL,NULL)")
    local.commit()
    local.close()

    package = tmp_path / 'delta_fix.sqlite3.gz'
    exp = run('export', '--db', cloud, '--since', '2026-12-01', '--include-fixtures', '--out', package)
    assert 'fixtures：2 行' in exp.stdout

    first = run('merge', '--in', package, '--db', local_path)
    assert 'fixtures：1 / 0（已修订 1' in first.stdout
    second = run('merge', '--in', package, '--db', local_path)
    assert 'fixtures：0 / 2' in second.stdout

    check = sqlite3.connect(local_path)
    rows = dict(check.execute('SELECT fixture_id, status || ":" || home_goals || "-" || away_goals || ":" || home_cards FROM fixtures').fetchall())
    check.close()
    assert '同键冲突未覆盖 1' in first.stdout
    assert '同键冲突未覆盖 1' in second.stdout
    assert rows == {'new-1': 'NS:2-1:4', 'new-2': 'FT:0-0:3'}

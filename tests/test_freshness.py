import json
import os
import hashlib
import sys
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from app import check_freshness as freshness


def test_split_fixture_reads_espn_away_at_home():
    assert freshness.split_fixture('Blackburn Rovers at Burnley') == ('Burnley', 'Blackburn Rovers')
    assert freshness.split_fixture('A vs B') == ('A', 'B')
    assert freshness.split_fixture('') == ('', '')


def test_load_schedule_reads_pitchapi_match_id(tmp_path, monkeypatch):
    # 欧战赛程导出列名为 PitchAPI比赛ID，必须被正确读取才能匹配阵容快照。
    schedule_dir = tmp_path / '赛程与阵容'
    schedule_dir.mkdir(parents=True)
    (schedule_dir / '欧战赛程.csv').write_text(
        '赛事,赛季,PitchAPI比赛ID,开赛UTC,比赛状态,主队,客队,裁判\n'
        '欧冠,2026-27,m_ucl_1,2026-11-22T20:00:00Z,scheduled,主队A,客队B,Ref\n',
        encoding='utf-8-sig',
    )
    monkeypatch.setattr(freshness, 'OUT', tmp_path)
    conn = sqlite3.connect(':memory:')
    rows = freshness.load_schedule(conn)
    assert len(rows) == 1 and rows[0]['source'] == 'PitchAPI' and rows[0]['id'] == 'm_ucl_1'


def test_kickoff_key_normalises_formats():
    first = freshness.kickoff_key('西甲', '2026-11-22T16:30:00+00:00')
    second = freshness.kickoff_key('西甲', '2026-11-22T16:30:00Z')
    assert first == second
    assert freshness.kickoff_key('西甲', 'not-a-date') is None


def test_report_uses_beijing_window_and_fixture_id(monkeypatch, capsys):
    # 边界采用北京时间 12:00（UTC 04:00）左闭右开；同联赛同时开球的另一场不能借用快照。
    rows = [dict(league='西甲', source='5Dollar', id=mid, kickoff=kickoff,
                 home=mid, away='客队', referee='') for mid, kickoff in [
        ('early', '2026-11-22T03:59:00Z'), ('first', '2026-11-22T04:00:00Z'),
        ('other', '2026-11-22T04:00:00Z'), ('late', '2026-11-23T04:00:00Z')]]
    monkeypatch.setattr(freshness, 'load_schedule', lambda conn: rows)
    conn = sqlite3.connect(':memory:')
    for table in ('odds_snapshots', 'lineup_snapshots'):
        conn.execute(f'CREATE TABLE {table} (source, league, fixture_id, kickoff_utc)')
    conn.execute("INSERT INTO odds_snapshots VALUES ('5Dollar', '西甲', 'first', '2026-11-22T04:00:00+00:00')")
    freshness.report_day(conn, date(2026, 11, 22), '西甲')
    output = capsys.readouterr().out
    assert '11-22 12:00 西甲 first vs 客队：盘口快照有' in output
    assert '11-22 12:00 西甲 other vs 客队：盘口快照缺' in output
    assert 'early vs' not in output and 'late vs' not in output
    assert '阵容快照待核实' in output


def _build_strict_db(db_path: Path, fetched_at: str, with_odds: bool = True):
    conn = sqlite3.connect(db_path)
    with conn:
        conn.execute('CREATE TABLE source_raw (fetched_at TEXT)')
        conn.execute('CREATE TABLE context_raw (fetched_at TEXT)')
        conn.execute('CREATE TABLE fd_matches (fetched_at TEXT)')
        conn.execute('CREATE TABLE odds_snapshots (source TEXT, league TEXT, fixture_id TEXT, kickoff_utc TEXT, captured_at TEXT)')
        conn.execute('CREATE TABLE lineup_snapshots (source TEXT, league TEXT, fixture_id TEXT, kickoff_utc TEXT, captured_at TEXT)')
        conn.execute('CREATE TABLE upcoming_fixtures (source TEXT, league TEXT, fixture_id TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT, fetched_at TEXT)')
        conn.execute('INSERT INTO source_raw VALUES (?)', (fetched_at,))
        conn.execute('INSERT INTO context_raw VALUES (?)', (fetched_at,))
        conn.execute('INSERT INTO fd_matches VALUES (?)', (fetched_at,))
        conn.execute(
            'INSERT INTO upcoming_fixtures VALUES (?,?,?,?,?,?,?)',
            ('5Dollar', '西甲', 'm1', '2026-11-24T19:00:00Z', '主队', '客队', fetched_at),
        )
        if with_odds:
            conn.execute(
                'INSERT INTO odds_snapshots VALUES (?,?,?,?,?)',
                ('5Dollar', '西甲', 'm1', '2026-11-24T19:00:00+00:00', fetched_at),
            )
    return conn


def _v2_layout(root: Path, now: datetime, prod: str | None = None):
    """建立隔离的 V2 部署门禁文件，避免单测读取真实项目产物。"""
    active_dir = root / 'model' / 'registry' / 'deployments'
    dataset = root / 'model' / 'artifacts' / 'datasets' / 'big5_v2_dataset.parquet'
    active_dir.mkdir(parents=True)
    dataset.parent.mkdir(parents=True)
    model_ids = {
        'prod': prod or 'big5.closing_proxy_early.multi.v24_clean-v2.4.0',
        'shadow': 'big5.closing_proxy_early.multi.v23_clean-v2.3.0',
        'rollback_target': 'big5.closing_proxy_early.multi.v23_clean-v2.3.0',
    }
    from model.core.serving import save_v2_model_package
    packages = {}
    for role in ('prod', 'shadow'):
        run_id = f'{role}-run'
        package_path = root / 'model' / 'artifacts' / 'runs' / run_id / 'model_package.joblib'
        save_v2_model_package({'engine': 'v2'}, {'canonical_id': model_ids[role], 'run_id': run_id,
                                                 'trained_at_utc': now.isoformat()}, package_path)
        packages[role] = {
            'canonical_id': model_ids[role], 'run_id': run_id,
            'package_path': package_path.relative_to(root).as_posix(),
            'package_sha256': hashlib.sha256(package_path.read_bytes()).hexdigest(),
        }
    packages['rollback_target'] = dict(packages['shadow'])
    (active_dir / 'active.json').write_text(json.dumps({
        **model_ids, 'default_track': 'prod', 'packages': packages,
    }), encoding='utf-8')
    dataset.write_bytes(b'test')
    os.utime(dataset, (now.timestamp(), now.timestamp()))
    return dataset


def test_v2_freshness_passes_with_active_pointer_and_fresh_dataset(tmp_path):
    now = datetime(2026, 11, 29, tzinfo=timezone.utc)
    _v2_layout(tmp_path, now)
    result = freshness.check_v2_deployment_freshness(tmp_path, now_utc=now)
    assert result['ok'] is True
    assert result['errors'] == []
    assert result['active']['default_track'] == 'prod'
    assert result['dataset_age_days'] == 0


def test_v3_single_track_freshness_checks_only_prod_and_v3_dataset(tmp_path, monkeypatch, capsys):
    from contextlib import nullcontext
    from model.core.serving import save_v2_model_package

    # 使用当前 UTC 时间，避免随日历推移超过 7 天新鲜度阈值导致假失败。
    now = datetime.now(timezone.utc)
    active_dir = tmp_path / 'model' / 'registry' / 'deployments'
    active_dir.mkdir(parents=True)
    model_id = 'big5.closing_proxy_early.multi.v24_clean-v2.4.0'
    package_path = tmp_path / 'model' / 'artifacts' / 'runs' / 'prod-run' / 'model_package.joblib'
    save_v2_model_package({'engine': 'v2'}, {'canonical_id': model_id, 'run_id': 'prod-run'}, package_path)
    dataset = tmp_path / 'model' / 'artifacts' / 'datasets' / 'big5_v3_dataset.parquet'
    dataset.parent.mkdir(parents=True)
    dataset.write_bytes(b'v3')
    os.utime(dataset, (now.timestamp(), now.timestamp()))
    (active_dir / 'active.json').write_text(json.dumps({
        'prod': model_id, 'shadow': None, 'rollback_target': None, 'default_track': 'early',
        'feature_version': 'v3',
        'packages': {'prod': {
            'canonical_id': model_id, 'run_id': 'prod-run',
            'package_path': package_path.relative_to(tmp_path).as_posix(),
            'package_sha256': hashlib.sha256(package_path.read_bytes()).hexdigest(),
        }},
    }), encoding='utf-8')

    # 同一次主检查结果同时核对命令输出，避免 CLI 测试重复扫描锁定文件。
    reports = {}
    original_check = freshness.check_v2_deployment_freshness

    def capture_check(*args, **kwargs):
        reports['result'] = original_check(*args, **kwargs)
        return reports['result']

    monkeypatch.setattr(freshness, 'check_v2_deployment_freshness', capture_check)
    monkeypatch.setattr(freshness, 'ROOT', tmp_path)
    # CLI 主函数的 V2 检查只需验证数据集与锁包；旁边的大底表汇总使用空桩，避免读本机主库。
    monkeypatch.setattr(freshness, 'connect', lambda **_kwargs: nullcontext(sqlite3.connect(':memory:')))
    monkeypatch.setattr(freshness, 'dataset_times', lambda _conn: [])
    monkeypatch.setattr(freshness, 'report_day', lambda *_args, **_kwargs: None)
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz) if tz is not None else now.replace(tzinfo=None)

    monkeypatch.setattr(freshness, 'datetime', FixedDatetime)
    assert freshness.main(['--check-v2']) == 0
    result = reports['result']
    assert result['ok'] is True
    assert result['dataset_age_days'] == 0
    assert not any('shadow' in error or 'rollback_target' in error for error in result['errors'])
    assert 'V2 部署新鲜度检查：通过' in capsys.readouterr().out


def test_monitor_check_accepts_single_track_active_file(tmp_path, monkeypatch, capsys):
    import sys
    from model.pipelines import monitor_v2

    deployment = tmp_path / 'active.json'
    deployment.write_text(json.dumps({
        'prod': 'big5.closing_proxy_early.multi.v24_clean-v2.4.0',
        'shadow': None, 'rollback_target': None, 'default_track': 'early',
    }), encoding='utf-8')
    monkeypatch.setattr(sys, 'argv', [
        'monitor_v2', '--check', '--deployment-file', str(deployment),
    ])

    assert monitor_v2.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result == {'ok': True, 'prod': 'big5.closing_proxy_early.multi.v24_clean-v2.4.0',
                      'shadow': None, 'default_track': 'early'}


def test_sync_docs_renders_down_tracks_as_single_track(tmp_path):
    from app.sync_docs import _render_deployment

    active = tmp_path / 'model' / 'registry' / 'deployments' / 'active.json'
    active.parent.mkdir(parents=True)
    active.write_text(json.dumps({'prod': 'prod-model', 'shadow': None, 'rollback_target': None}), encoding='utf-8')

    rendered = _render_deployment(tmp_path, {}, {})

    # 现役 sync_docs.py 已统一渲染下线轨道为「已下线」。
    assert 'shadow=`已下线`' in rendered and 'rollback_target=`已下线`' in rendered
    active.write_text(json.dumps({'prod': 'prod-model', 'shadow': 'shadow-model',
                                  'rollback_target': 'rollback-model'}), encoding='utf-8')
    rendered = _render_deployment(tmp_path, {}, {})
    assert 'shadow=`shadow-model`' in rendered and 'rollback_target=`rollback-model`' in rendered
    assert '已下线' not in rendered


def test_v2_freshness_rejects_missing_active_pointer(tmp_path):
    now = datetime(2026, 11, 29, tzinfo=timezone.utc)
    result = freshness.check_v2_deployment_freshness(tmp_path, now_utc=now)
    assert result['ok'] is False
    assert any('缺少 V2 部署指针' in error for error in result['errors'])


def test_v2_freshness_rejects_prototype_and_unknown_model_ids(tmp_path):
    now = datetime(2026, 11, 29, tzinfo=timezone.utc)
    _v2_layout(tmp_path, now, prod='big5.closing_proxy.multi.dist_challenger-v1.0.0')
    prototype = freshness.check_v2_deployment_freshness(tmp_path, now_utc=now)
    assert any('prototype 原型模型' in error for error in prototype['errors'])
    _v2_layout(tmp_path / 'unknown', now, prod='big5.closing_proxy_early.multi.unknown-v1.0.0')
    unknown = freshness.check_v2_deployment_freshness(tmp_path / 'unknown', now_utc=now)
    assert any('未在 model/registry 登记' in error for error in unknown['errors'])


def test_v2_freshness_rejects_expired_dataset(tmp_path):
    now = datetime(2026, 11, 29, tzinfo=timezone.utc)
    dataset = _v2_layout(tmp_path, now)
    old_time = (now - timedelta(days=8)).timestamp()
    os.utime(dataset, (old_time, old_time))
    result = freshness.check_v2_deployment_freshness(tmp_path, now_utc=now, max_dataset_age_days=7)
    assert result['ok'] is False
    assert any('V2 数据集已过期' in error for error in result['errors'])


def test_v2_freshness_fails_when_locked_package_is_missing_or_changed(tmp_path):
    now = datetime(2026, 11, 29, tzinfo=timezone.utc)
    _v2_layout(tmp_path, now)
    active = json.loads((tmp_path / 'model/registry/deployments/active.json').read_text(encoding='utf-8'))
    package = tmp_path / active['packages']['prod']['package_path']
    package.unlink()
    missing = freshness.check_v2_deployment_freshness(tmp_path, now_utc=now)
    assert any('prod 锁定模型包校验失败' in error for error in missing['errors'])

    _v2_layout(tmp_path / 'tampered', now)
    active = json.loads((tmp_path / 'tampered/model/registry/deployments/active.json').read_text(encoding='utf-8'))
    package = tmp_path / 'tampered' / active['packages']['prod']['package_path']
    package.write_bytes(package.read_bytes() + b'changed')
    tampered = freshness.check_v2_deployment_freshness(tmp_path / 'tampered', now_utc=now)
    assert any('SHA-256 不匹配' in error for error in tampered['errors'])


def test_strict_and_check_v2_run_together_without_v1_weights(tmp_path, monkeypatch, capsys):
    db_path = tmp_path / 'fresh.sqlite3'
    conn = _build_strict_db(db_path, fetched_at=datetime.now(timezone.utc).isoformat(), with_odds=True)
    conn.close()
    monkeypatch.setattr(freshness, 'DB', db_path)
    monkeypatch.setattr(freshness, 'OUT', tmp_path / 'output')
    monkeypatch.setattr(freshness, 'dataset_times', lambda _conn: [])
    monkeypatch.setattr(freshness, 'report_day', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(freshness, 'run_strict_checks', lambda *_args, **_kwargs: [])
    monkeypatch.setattr(freshness, 'check_v2_deployment_freshness', lambda _root: {
        'ok': True, 'errors': [], 'warnings': [], 'active': {}, 'dataset_age_days': 0,
    })
    assert freshness.main(['--date', '2026-11-24', '--strict', '--check-v2']) == 0
    output = capsys.readouterr().out
    assert 'V2 部署新鲜度检查：通过' in output
    assert '[STRICT PASS]' in output


@pytest.fixture
def isolated_strict_prod(tmp_path, monkeypatch):
    """只替换部署指针的来源；沿用真包读取、身份、SHA 和训练时点校验。"""
    from functools import partial
    from model.registry.deployment import load_active_deployment
    _v2_layout(tmp_path, datetime(2026, 11, 24, tzinfo=timezone.utc))
    active = {**load_active_deployment(tmp_path), '_project_root': str(tmp_path)}
    monkeypatch.setattr(freshness, 'resolve_deployed_package', partial(freshness.resolve_deployed_package, active=active))


def test_strict_passes_when_all_gates_healthy(tmp_path, monkeypatch, capsys, isolated_strict_prod):
    db_path = tmp_path / 'test.sqlite3'
    out_dir = tmp_path / 'output'
    now_iso = '2026-11-24T10:00:00+00:00'
    conn = _build_strict_db(db_path, fetched_at=now_iso, with_odds=True)
    conn.close()

    monkeypatch.setattr(freshness, 'DB', db_path)
    monkeypatch.setattr(freshness, 'OUT', out_dir)

    with sqlite3.connect(db_path) as check_conn:
        issues = freshness.run_strict_checks(
            check_conn,
            date(2026, 11, 24),
            league='西甲',
            now=datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc),
        )
    assert issues == []

    code = freshness.main(['--date', '2026-11-24', '--league', '西甲', '--strict', '--max-data-age-days', '3650', '--max-model-age-days', '3650'])
    output = capsys.readouterr().out
    assert code == 0
    assert '[STRICT PASS]' in output


def test_strict_fails_on_stale_core_tables_and_missing_odds(tmp_path, monkeypatch):
    db_path = tmp_path / 'test.sqlite3'
    out_dir = tmp_path / 'output'
    stale_iso = '2026-11-10T10:00:00+00:00'
    conn = _build_strict_db(db_path, fetched_at=stale_iso, with_odds=False)

    monkeypatch.setattr(freshness, 'OUT', out_dir)

    issues = freshness.run_strict_checks(
        conn,
        date(2026, 11, 24),
        league='西甲',
        now=datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc),
        max_data_age_days=5.0,
        max_model_age_days=14.0,
    )
    conn.close()
    items = [item for item, _, _ in issues]
    assert '核心表:5Dollar/ESPN 原始响应' in items
    assert '核心表:PitchAPI 欧战与裁判' in items
    assert '核心表:FootballData 历史赛果基座' in items
    assert '赛前盘口快照' in items
    assert any('sync_presnap.py' in fix for _, _, fix in issues)


def test_strict_does_not_require_v1_weights_and_checks_name_conflicts(tmp_path, monkeypatch, capsys):
    db_path = tmp_path / 'test.sqlite3'
    out_dir = tmp_path / 'output'
    now_iso = datetime.now(timezone.utc).isoformat()
    conn = _build_strict_db(db_path, fetched_at=now_iso, with_odds=True)
    conn.close()
    # 不创建 V1 权重文件，仍应只由核心数据和队名检查决定门禁结果。
    conflict_dir = out_dir / '分析基础'
    conflict_dir.mkdir(parents=True)
    (conflict_dir / '球队中文名冲突.csv').write_text(
        '上下文,名称,候选中文名\n意乙,Vicenza,维琴察|维琴察B\n',
        encoding='utf-8-sig',
    )

    monkeypatch.setattr(freshness, 'DB', db_path)
    monkeypatch.setattr(freshness, 'OUT', out_dir)

    code = freshness.main(['--date', '2026-11-24', '--league', '西甲', '--strict'])
    output = capsys.readouterr().out
    assert code == 1
    assert '[STRICT FAIL]' in output
    assert '模型权重:' not in output
    assert '队名中文名冲突' in output
    assert 'sync_teams.py --names-only' in output


def test_default_mode_without_strict_keeps_zero_exit(tmp_path, monkeypatch):
    db_path = tmp_path / 'empty.sqlite3'
    sqlite3.connect(db_path).close()
    monkeypatch.setattr(freshness, 'DB', db_path)
    monkeypatch.setattr(freshness, 'OUT', tmp_path / 'output')
    assert freshness.main(['--date', '2026-11-24']) == 0


@pytest.mark.slow
def test_strict_rejects_empty_schedule_invalid_and_stale_odds_and_lineup_status(tmp_path, monkeypatch, capsys, isolated_strict_prod):
    import json
    monkeypatch.setattr(freshness, 'OUT', tmp_path / 'output')

    conn = sqlite3.connect(':memory:')
    now_iso = '2026-11-24T10:00:00+00:00'
    conn.execute('CREATE TABLE source_raw (fetched_at TEXT)')
    conn.execute('CREATE TABLE context_raw (fetched_at TEXT)')
    conn.execute('CREATE TABLE fd_matches (fetched_at TEXT)')
    conn.execute('CREATE TABLE upcoming_fixtures (league TEXT, fixture_id TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT, fetched_at TEXT)')
    conn.execute('CREATE TABLE odds_snapshots (source TEXT, league TEXT, fixture_id TEXT, kickoff_utc TEXT, collected_at TEXT, odds_json TEXT)')
    conn.execute('CREATE TABLE lineup_snapshots (source TEXT, league TEXT, fixture_id TEXT, kickoff_utc TEXT, collected_at TEXT, payload TEXT)')
    conn.execute('INSERT INTO source_raw VALUES (?)', (now_iso,))
    conn.execute('INSERT INTO context_raw VALUES (?)', (now_iso,))
    conn.execute('INSERT INTO fd_matches VALUES (?)', (now_iso,))

    # 1) 目标日赛程全缺时，默认严格门禁拦截；传 allow_empty_schedule=True 才放行
    issues_empty = freshness.run_strict_checks(
        conn, date(2026, 11, 24), league='西甲', now=datetime(2026, 11, 24, 11, 0, tzinfo=timezone.utc)
    )
    assert any(item == '赛前赛程' for item, _, _ in issues_empty)
    assert freshness.run_strict_checks(
        conn, date(2026, 11, 24), league='西甲',
        now=datetime(2026, 11, 24, 11, 0, tzinfo=timezone.utc), allow_empty_schedule=True
    ) == []

    # 2) 赛程存在但盘口为空 {} 时，严格拦截
    conn.execute('INSERT INTO upcoming_fixtures VALUES (?,?,?,?,?,?)',
                 ('西甲', 'm1', '2026-11-24T19:00:00Z', '主队', '客队', now_iso))
    conn.execute('INSERT INTO odds_snapshots VALUES (?,?,?,?,?,?)',
                 ('5Dollar', '西甲', 'm1', '2026-11-24T19:00:00+00:00', now_iso, '{}'))
    issues_bad = freshness.run_strict_checks(
        conn, date(2026, 11, 24), league='西甲', now=datetime(2026, 11, 24, 11, 0, tzinfo=timezone.utc)
    )
    assert any(item == '赛前盘口有效性' for item, _, _ in issues_bad)

    # 3) 写入有效盘口但采集时间超过 24 小时上限，拦截时效
    valid_odds = json.dumps({'goal_line': {'closing': {'line': 2.5, 'over': 1.9, 'under': 1.9}}})
    conn.execute('DELETE FROM odds_snapshots')
    conn.execute('INSERT INTO odds_snapshots VALUES (?,?,?,?,?,?)',
                 ('5Dollar', '西甲', 'm1', '2026-11-24T19:00:00+00:00', '2026-11-23T08:00:00+00:00', valid_odds))
    issues_stale = freshness.run_strict_checks(
        conn, date(2026, 11, 24), league='西甲', now=datetime(2026, 11, 24, 11, 0, tzinfo=timezone.utc),
        max_odds_age_hours=24.0,
    )
    assert any(item == '赛前盘口时效' for item, _, _ in issues_stale)

    # 4) 阵容状态区分：确认首发 vs 单边确认
    sched_dir = tmp_path / 'output' / '赛程与阵容'
    sched_dir.mkdir(parents=True)
    (sched_dir / '欧战赛程.csv').write_text(
        '赛事,赛季,PitchAPI比赛ID,开赛UTC,比赛状态,主队,客队,裁判\n'
        '欧冠,2026-27,p1,2026-11-24T19:00:00Z,scheduled,A,B,Ref\n',
        encoding='utf-8-sig',
    )
    conn.execute('INSERT INTO lineup_snapshots VALUES (?,?,?,?,?,?)',
                 ('PitchAPI', '欧冠', 'p1', '2026-11-24T19:00:00+00:00', now_iso,
                  json.dumps({'home': {'confirmed': True}, 'away': {'confirmed': False}})))
    freshness.report_day(conn, date(2026, 11, 24))
    out = capsys.readouterr().out
    assert '阵容快照单边确认' in out
    conn.close()


def test_fifa_shadow_health_requires_current_window_and_checks_timestamps(tmp_path):
    import csv
    cal = tmp_path / freshness.FIFA_CALENDAR
    cal.parent.mkdir(parents=True)
    cal.write_text('赛季,开始日期,结束日期\n2024-25,2025-03-01,2025-03-10\n2024-25,2025-06-01,2025-06-10\n2025-26,2025-10-01,2025-10-10\n',
                   encoding='utf-8-sig')
    path = tmp_path / freshness.FIFA_TABLE
    path.parent.mkdir(parents=True)
    now = datetime(2025, 6, 15, tzinfo=timezone.utc)

    def check():
        return freshness.check_fifa_freshness(tmp_path, now_utc=now)

    def write(rows, fields=freshness.FIFA_REQUIRED):
        with path.open('w', encoding='utf-8-sig', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)

    old = {**dict.fromkeys(freshness.FIFA_REQUIRED, '0'), '赛季': '2024-25', '球队': '甲队', '窗口开始日期': '2025-03-01',
           '窗口结束日期': '2025-03-10', '最晚国脚出场UTC': ''}
    row = {**old, '窗口开始日期': '2025-06-01', '窗口结束日期': '2025-06-10',
           'FIFA窗口国脚累计分钟': '90', '最晚国脚出场UTC': '2025-06-09T12:00:00Z'}
    assert check()['status'] == 'UNKNOWN'  # 缺文件并非零负荷。
    write([old])
    stale = check()
    assert (stale['status'], stale['latest_window_end'], stale['expected_window_end']) == (
        'STALE', '2025-03-10', '2025-06-10')
    write([old, row])
    ok = check()
    assert (ok['status'], ok['rows'], ok['missing_utc_rate']) == ('OK', 2, 0.5)
    expired_calendar = freshness.check_fifa_freshness(tmp_path, now_utc=datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert expired_calendar['status'] == 'UNKNOWN' and '日历覆盖范围' in expired_calendar['reason']
    write([row], fields=freshness.FIFA_REQUIRED[:-1])
    assert check()['status'] == 'UNKNOWN' and '最晚国脚出场UTC' in check()['reason']
    for stamp in ['bad', '2025-06-11T00:00:00', '2025-06-20T00:00:00Z']:
        write([{**row, '最晚国脚出场UTC': stamp}])
        bad = check()
        assert bad['status'] == 'UNKNOWN' and bad['invalid_utc'] == 1
    write([{**row, '最晚国脚出场UTC': ''}])
    assert check()['missing_with_load'] == 1 and check()['status'] == 'UNKNOWN'
    write([{**row, 'FIFA窗口国脚累计分钟': 'NaN'}])
    assert check()['status'] == 'UNKNOWN'

"""SYNC01 的独立临时 SQLite 端到端回归，不接触现役库。"""
import json
import sqlite3
import subprocess
from contextlib import closing

import pytest

from app.sync_cloud_delta import REVISION_LOG_SQL
from test_sync_cloud_delta import add_bundle, create_db, run, run_subprocess


AUTHORITY = 'fixture-cloud'
SCOPE = 'big5-settlement'


def _settlement(conn, key='cloud-d'):
    conn.row_factory = sqlite3.Row
    row = conn.execute('SELECT * FROM v2_settlements WHERE decision_id=?', (key,)).fetchone()
    return dict(row) if row is not None else None


def _add_revision(conn, revision, before, *, scope=SCOPE, authority=AUTHORITY, **delta):
    after = {**before, **delta}
    conn.execute('INSERT INTO sync_delta_revisions VALUES (?,?,?,?,?,?)',
                 (authority, scope, revision, after['decision_id'], json.dumps(before), json.dumps(after)))
    conn.commit()
    return after


def _bundle(path):
    conn = create_db(path)
    add_bundle(conn)
    conn.execute(REVISION_LOG_SQL)
    conn.commit()
    return conn


def _export(source, pack, after, through, *, scope=SCOPE):
    return run('export', '--db', source, '--out', pack, '--since', '2000-01-01',
               '--authority', AUTHORITY, '--revision-scope', scope,
               '--after-cursor', after, '--through-cursor', through)


def _merge(pack, local, *args, scope=SCOPE, authority=AUTHORITY):
    return run('merge', '--in', pack, '--db', local, '--trusted-authority', authority,
               '--revision-scope', scope, *args)


def _state(path):
    with closing(sqlite3.connect(path)) as conn:
        cursor = conn.execute('SELECT cursor FROM sync_delta_watermarks WHERE authority=? AND scope=?',
                              (AUTHORITY, SCOPE)).fetchone()[0]
        history = conn.execute('SELECT revision, previous_revision, previous_payload '
                               'FROM sync_delta_history ORDER BY revision').fetchall()
        return _settlement(conn), cursor, [(a, b, json.loads(payload)) for a, b, payload in history]


def _legacy(source, pack, local):
    run('export', '--db', source, '--out', pack, '--since', '2000-01-01')
    run('merge', '--in', pack, '--db', local)


def test_trusted_revision_changes_same_key_and_retries_are_idempotent(tmp_path):
    cloud, local = (tmp_path / name for name in ('cloud.db', 'local.db'))
    legacy, first, second = (tmp_path / name for name in ('legacy.db', 'first.db.gz', 'second.db.gz'))
    with closing(_bundle(cloud)) as source:
        old = _settlement(source)
        _legacy(cloud, legacy, local)
        newer = _add_revision(source, 1, old, unit=-1., outcome_label='full_loss', is_unbeaten=0, is_profit=0)
        latest = _add_revision(source, 2, newer, unit=0., outcome_label='push', is_unbeaten=1)
    _export(cloud, first, 0, 1)
    _export(cloud, second, 1, 2)
    assert '已修订 1' in _merge(first, local).stdout
    assert '已过期或已应用' in _merge(first, local).stdout
    assert _state(local) == (newer, 1, [(1, None, old)])
    _merge(second, local)
    assert '已过期或已应用' in _merge(first, local).stdout
    assert '同键冲突未覆盖 1' in run('merge', '--in', legacy, '--db', local).stdout
    assert _state(local) == (latest, 2, [(1, None, old), (2, 1, newer)])


def test_commit_boundary_rolls_back_data_history_and_watermark_then_retries(tmp_path):
    cloud, local = (tmp_path / name for name in ('cloud.db', 'local.db'))
    first, pending = (tmp_path / name for name in ('first.db', 'pending.db'))
    with closing(_bundle(cloud)) as source:
        old = _settlement(source)
        source.execute('INSERT INTO sync_delta_revisions VALUES (?,?,?,?,?,?)',
                       (AUTHORITY, SCOPE, 1, old['decision_id'], None, json.dumps(old)))
        baseline = _add_revision(source, 2, old, unit=-1., outcome_label='full_loss')
        latest = _add_revision(source, 3, baseline, unit=0., outcome_label='push')
    _export(cloud, first, 0, 1)
    _export(cloud, pending, 1, 3)
    _merge(first, local)
    with closing(sqlite3.connect(local)) as conn:
        conn.execute("""CREATE TRIGGER fail_watermark BEFORE UPDATE ON sync_delta_watermarks
                     BEGIN SELECT RAISE(ABORT, 'injected before commit'); END""")
        conn.commit()
    with pytest.raises(subprocess.CalledProcessError, match='non-zero') as exc:
        _merge(pending, local)
    assert 'injected before commit' in exc.value.stderr
    assert _state(local) == (old, 1, [])
    with closing(sqlite3.connect(local)) as conn:
        conn.execute('DROP TRIGGER fail_watermark')
        conn.commit()
    _merge(pending, local)
    assert _state(local) == (latest, 3, [(2, 1, old), (3, 2, baseline)])


def test_dry_run_same_history_path_without_watermark_or_database_writes(tmp_path):
    cloud, local = (tmp_path / name for name in ('cloud.db', 'local.db'))
    legacy, pending = (tmp_path / name for name in ('legacy.db', 'pending.db'))
    with closing(_bundle(cloud)) as source:
        old = _settlement(source)
        newer = _add_revision(source, 1, old, unit=-1., outcome_label='full_loss')
        _add_revision(source, 2, newer, unit=0., outcome_label='push')
    _legacy(cloud, legacy, local)
    _export(cloud, pending, 0, 2)
    frozen = local.read_bytes()
    result = _merge(pending, local, '--dry-run')
    assert '已修订 2' in result.stdout and '预检未推进' in result.stdout
    assert local.read_bytes() == frozen
    _merge(pending, local)
    assert _state(local)[1] == 2


@pytest.mark.parametrize('case', ['scope', 'authority', 'gap', 'before', 'no_opt_in'])
def test_rejects_untrusted_wrong_scope_gap_or_wrong_prior_image(tmp_path, case):
    cloud, local = (tmp_path / name for name in ('cloud.db', 'local.db'))
    legacy, pending = (tmp_path / name for name in ('legacy.db', 'pending.db'))
    with closing(_bundle(cloud)) as source:
        old = _settlement(source)
        if case == 'before':
            old = {**old, 'unit': 0.}
        n = 2 if case == 'gap' else 1
        _add_revision(source, n, old, unit=-1., outcome_label='full_loss')
    _legacy(cloud, legacy, local)
    _export(cloud, pending, n - 1, n)
    frozen = local.read_bytes()
    with pytest.raises(subprocess.CalledProcessError) as exc:
        if case == 'no_opt_in':
            run('merge', '--in', pending, '--db', local)
        else:
            _merge(pending, local, scope='wrong' if case == 'scope' else SCOPE,
                   authority='wrong' if case == 'authority' else AUTHORITY)
    expected = {'scope': '不匹配', 'authority': '不匹配', 'gap': '水位间断',
                'before': '前镜像', 'no_opt_in': '不匹配'}
    assert expected[case] in exc.value.stderr
    assert local.read_bytes() == frozen


def test_edit_outside_import_does_not_accept_later_yet_trusted_revision(tmp_path):
    cloud, local = (tmp_path / name for name in ('cloud.db', 'local.db'))
    legacy, first, next_pack = (tmp_path / name for name in ('legacy.db', 'first.db', 'next.db'))
    with closing(_bundle(cloud)) as source:
        old = _settlement(source)
        newer = _add_revision(source, 1, old, unit=-1., outcome_label='full_loss')
        _add_revision(source, 2, newer, unit=0., outcome_label='push')
    _legacy(cloud, legacy, local)
    _export(cloud, first, 0, 1)
    _export(cloud, next_pack, 1, 2)
    _merge(first, local)
    with closing(sqlite3.connect(local)) as conn:
        conn.execute("UPDATE v2_settlements SET unit=1 WHERE decision_id='cloud-d'")
        conn.commit()
    with pytest.raises(subprocess.CalledProcessError) as exc:
        _merge(next_pack, local)
    assert '同步外变更' in exc.value.stderr
    assert _state(local) == ({**newer, 'unit': 1.}, 1, [(1, None, old)])


def test_export_does_not_publish_incomplete_authority_range(tmp_path):
    cloud, pending = (tmp_path / name for name in ('cloud.db', 'pending.db'))
    with closing(_bundle(cloud)) as source:
        _add_revision(source, 2, _settlement(source), unit=-1.)
    before = cloud.read_bytes()
    with pytest.raises(subprocess.CalledProcessError) as exc:
        _export(cloud, pending, 0, 2)
    assert '不连续' in exc.value.stderr
    assert not pending.exists()
    assert cloud.read_bytes() == before


def test_same_checkpoint_different_package_is_not_a_retry(tmp_path):
    cloud, local = (tmp_path / name for name in ('cloud.db', 'local.db'))
    legacy, first, different = (tmp_path / name for name in ('legacy.db', 'first.db', 'different.db'))
    with closing(_bundle(cloud)) as source:
        old = _settlement(source)
        newer = _add_revision(source, 1, old, unit=-1., outcome_label='full_loss')
    _legacy(cloud, legacy, local)
    _export(cloud, first, 0, 1)
    _merge(first, local)
    # 合法的后续快照不意味着发往同一结算终点的不同包也能冒充同包重试。
    with closing(sqlite3.connect(cloud)) as source:
        add_bundle(source, 'unrelated', odds_id=2, lineup_id=2)
    _export(cloud, different, 0, 1)
    with pytest.raises(subprocess.CalledProcessError) as exc:
        _merge(different, local)
    assert '同一终点的包内容不同' in exc.value.stderr
    assert _state(local) == (newer, 1, [(1, None, old)])
    with closing(sqlite3.connect(local)) as conn:
        assert conn.execute("SELECT count(*) FROM v2_forecasts WHERE forecast_id='unrelated-f'").fetchone() == (0,)


def test_cli_subprocess_revision_contract_and_error_exit(tmp_path):
    """保留 SYNC01 真实子进程契约测试：验证权威修订导出/合并成功码与失败退出码/stderr。"""
    cloud, local = (tmp_path / name for name in ('cloud.db', 'local.db'))
    legacy, first = (tmp_path / name for name in ('legacy.db', 'first.db.gz'))
    with closing(_bundle(cloud)) as source:
        old = _settlement(source)
        _legacy(cloud, legacy, local)
        newer = _add_revision(source, 1, old, unit=-1., outcome_label='full_loss', is_unbeaten=0, is_profit=0)
    exp = run_subprocess(
        'export', '--db', cloud, '--out', first, '--since', '2000-01-01',
        '--authority', AUTHORITY, '--revision-scope', SCOPE,
        '--after-cursor', 0, '--through-cursor', 1,
    )
    assert exp.returncode == 0
    assert 'v2_settlements：1 行' in exp.stdout
    bad = run_subprocess(
        'merge', '--in', first, '--db', local,
        '--trusted-authority', AUTHORITY, '--revision-scope', 'wrong-scope',
        check=False,
    )
    assert bad.returncode != 0
    assert '不匹配' in bad.stderr
    ok = run_subprocess(
        'merge', '--in', first, '--db', local,
        '--trusted-authority', AUTHORITY, '--revision-scope', SCOPE,
    )
    assert ok.returncode == 0
    assert '已修订 1' in ok.stdout and '权威结算水位：0 → 1' in ok.stdout
    assert _state(local) == (newer, 1, [(1, None, old)])

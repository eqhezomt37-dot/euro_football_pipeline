"""导出云端快照与实盘台账增量，并安全合并到本地 SQLite。

旧包只追加，不能用 settled_at_utc 判定修订。显式版本包要求已配置的权威
发布端在结算事务内同时维护 sync_delta_revisions（每个 authority/scope
从 1 连续编号，before_json / after_json 是同结算键的全字段对象；首次插入
before_json 为 SQL NULL）。只读打包；接收端仅对可信传输来源显式 opt-in。
滚动快照不是结算水位的一部分。本模块不启用或改动生产调度。
"""
import argparse
import gzip
import json
import shutil
import sqlite3
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

def open_readonly_db(db_path: Path | str, timeout: int = 15) -> sqlite3.Connection:
    """仅用标准库以只读 URI 模式打开 SQLite 并启用 query_only，避免启动时连带导入 requests。"""
    raw = str(db_path)
    if raw == ':memory:':
        return sqlite3.connect(raw, timeout=timeout)
    if raw.startswith('file:'):
        if 'mode=ro' not in raw:
            raise ValueError(f'只读数据库连接 URI 必须包含 mode=ro：{raw}')
        conn = sqlite3.connect(raw, uri=True, timeout=timeout)
    else:
        resolved = Path(db_path).resolve().as_posix()
        conn = sqlite3.connect(f'file:{resolved}?mode=ro', uri=True, timeout=timeout)
    conn.execute('PRAGMA query_only=ON')
    return conn


TABLES = (
    'odds_snapshots', 'lineup_snapshots', 'v2_forecasts', 'v2_quotes',
    'v2_decisions', 'v2_settlements',
)
SNAPSHOT_KEYS = {
    'odds_snapshots': ('source', 'league', 'season', 'fixture_id', 'collected_at', 'bookmaker'),
    'lineup_snapshots': ('source', 'league', 'season', 'fixture_id', 'collected_at'),
}
PRIMARY_KEYS = {
    'v2_forecasts': ('forecast_id',), 'v2_quotes': ('quote_id',),
    'v2_decisions': ('decision_id',), 'v2_settlements': ('decision_id',),
}
FIXTURES_TABLE = 'fixtures'
FIXTURE_TABLES = (FIXTURES_TABLE, 'fixture_events', 'fixture_odds')


# 权威侧的追加台账由发布者在更新结算时同事务维护；不将 settled_at 猜成修订序号。
# 游标只覆盖该 authority/scope 的结算台账，不覆盖同时携带的滚动快照。
REVISION_LOG_SQL = '''CREATE TABLE sync_delta_revisions (
    authority TEXT NOT NULL, scope TEXT NOT NULL, revision INTEGER NOT NULL,
    decision_id TEXT NOT NULL, before_json TEXT, after_json TEXT NOT NULL,
    PRIMARY KEY (authority, scope, revision))'''
BATCH_SQL = '''CREATE TABLE sync_delta_batch (
    authority TEXT NOT NULL, scope TEXT NOT NULL, after_cursor INTEGER NOT NULL,
    through_cursor INTEGER NOT NULL)'''
LOCAL_SQL = (
    '''CREATE TABLE IF NOT EXISTS sync_delta_watermarks (
        authority TEXT NOT NULL, scope TEXT NOT NULL, cursor INTEGER NOT NULL,
        package_sha256 TEXT NOT NULL, PRIMARY KEY (authority, scope))''',
    '''CREATE TABLE IF NOT EXISTS sync_delta_current (
        decision_id TEXT PRIMARY KEY, authority TEXT NOT NULL, scope TEXT NOT NULL,
        revision INTEGER NOT NULL, payload TEXT NOT NULL)''',
    '''CREATE TABLE IF NOT EXISTS sync_delta_history (
        authority TEXT NOT NULL, scope TEXT NOT NULL, revision INTEGER NOT NULL,
        decision_id TEXT NOT NULL, previous_revision INTEGER, previous_payload TEXT NOT NULL,
        PRIMARY KEY (authority, scope, revision))''',
)


def _has_table(conn, table):
    return bool(conn is not None and conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone())


def _revision_range(conn, batch, *, exact=False):
    authority, scope, after, through = batch
    if (not authority or not scope or type(after) is not int or type(through) is not int
            or not 0 <= after < through):
        raise ValueError('无效的权威结算游标区间')
    query = '''SELECT authority, scope, revision, decision_id, before_json, after_json
               FROM sync_delta_revisions'''
    rows = list(conn.execute(
        query + (' ORDER BY revision' if exact else
                 ' WHERE authority=? AND scope=? AND revision>? AND revision<=? ORDER BY revision'),
        () if exact else batch))
    if (len(rows) != through - after or
            any(tuple(row[:3]) != (authority, scope, after + offset)
                for offset, row in enumerate(rows, 1))):
        raise ValueError('结算修订包不连续或范围不一致')
    return rows


def _revision_export(source, target, args, schemas):
    batch = (args.authority, args.revision_scope, args.after_cursor, args.through_cursor)
    if 'v2_settlements' not in schemas or not _has_table(source, 'sync_delta_revisions'):
        raise ValueError('缺少结算表或权威修订台账')
    rows = _revision_range(source, batch)
    columns = table_info(target, 'v2_settlements')
    for _, _, _, decision_id, before, after in rows:
        _settlement_payload(after, columns, decision_id)
        if before is not None:
            _settlement_payload(before, columns, decision_id)
    target.execute(BATCH_SQL)
    target.execute('INSERT INTO sync_delta_batch VALUES (?,?,?,?)', batch)
    target.execute(REVISION_LOG_SQL)
    target.executemany('INSERT INTO sync_delta_revisions VALUES (?,?,?,?,?,?)', rows)
    return len(rows)


def _read_batch(delta, trusted_authority, trusted_scope):
    has_batch = _has_table(delta, 'sync_delta_batch')
    has_revisions = _has_table(delta, 'sync_delta_revisions')
    if not (has_batch or has_revisions):
        if trusted_authority is not None or trusted_scope is not None:
            raise ValueError('要求验证权威修订包，但提供的是旧包')
        return None, []
    if not (has_batch and has_revisions and _has_table(delta, 'v2_settlements')):
        raise ValueError('权威修订包不完整')
    batches = delta.execute('SELECT authority, scope, after_cursor, through_cursor FROM sync_delta_batch').fetchall()
    if (len(batches) != 1 or not trusted_authority or not trusted_scope
            or tuple(batches[0][:2]) != (trusted_authority, trusted_scope)):
        raise ValueError('结算包与调用方明确指定的权威或范围不匹配')
    if delta.execute('SELECT 1 FROM v2_settlements LIMIT 1').fetchone():
        raise ValueError('权威修订包不得混入无版本结算行')
    batch = tuple(batches[0])
    return batch, _revision_range(delta, batch, exact=True)


def _pack_digest(path):
    digest = sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _track_batch(conn, batch, pack_sha):
    authority, scope, after, through = batch
    row = conn.execute(
        'SELECT cursor, package_sha256 FROM sync_delta_watermarks WHERE authority=? AND scope=?',
        (authority, scope)).fetchone() if _has_table(conn, 'sync_delta_watermarks') else None
    cursor, saved_sha = row or (0, None)
    if through < cursor or (through == cursor and saved_sha == pack_sha):
        return '已过期或已应用'
    if after != cursor:
        raise ValueError('权威结算水位间断、重叠或同一终点的包内容不同')
    return None


def _settlement_payload(raw, columns, key):
    row = json.loads(raw)
    if (not isinstance(row, dict) or set(row) != set(columns) or
            not isinstance(key, str) or not key or row['decision_id'] != key
            or any(type(value) not in (str, int, float, type(None)) for value in row.values())):
        raise ValueError('修订结算必须携带同决策的完整字段')
    return row


def _payload_json(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _merge_revisions(local, columns, rows, counts, *, dry_run):
    # dry-run 用内存接续同键多次修订，走相同的前镜像、代次和权威校验。
    latest = {}
    cols_sql = ','.join(f'"{col}"' for col in columns)
    for authority, scope, revision, key, before_raw, after_raw in rows:
        after = _settlement_payload(after_raw, columns, key)
        before = _settlement_payload(before_raw, columns, key) if before_raw is not None else None
        _payload_json(after)
        if key not in latest:
            existing = local.execute(
                f'SELECT {cols_sql} FROM v2_settlements WHERE decision_id=?',
                (key,)).fetchone() if _has_table(local, 'v2_settlements') else None
            current = local.execute(
                'SELECT authority, scope, revision, payload FROM sync_delta_current WHERE decision_id=?',
                (key,)).fetchone() if _has_table(local, 'sync_delta_current') else None
            latest[key] = (dict(zip(columns, existing)) if existing is not None else None, current)
        existing, current = latest[key]
        if current is not None:
            if tuple(current[:2]) != (authority, scope) or current[2] >= revision:
                raise ValueError(f'{key}: 结算权威、范围或代次冲突')
            if existing is None or existing != _settlement_payload(current[3], columns, key):
                raise ValueError(f'{key}: 本地结算在同步外变更，拒绝覆盖')
        if existing != before and not (current is None and existing == after):
            raise ValueError(f'{key}: 结算前镜像与本地不一致，拒绝覆盖')
        if existing is not None and 'match_id' in existing and existing['match_id'] != after['match_id']:
            raise ValueError(f'{key}: 修订不得改变比赛身份')

        if existing is None:
            counts[0] += 1
            if not dry_run:
                marks = ','.join('?' for _ in columns)
                local.execute(f'INSERT INTO v2_settlements ({cols_sql}) VALUES ({marks})',
                              tuple(after[col] for col in columns))
        elif existing == after:
            counts[1] += 1
        else:
            counts[2] += 1
            if not dry_run:
                # 关键修订在覆盖活跃值之前保存旧全量快照；与新值和水位一起提交。
                local.execute('INSERT INTO sync_delta_history VALUES (?,?,?,?,?,?)',
                              (authority, scope, revision, key, current[2] if current else None,
                               _payload_json(existing)))
                mutable = [col for col in columns if col != 'decision_id']
                assignments = ','.join(f'"{col}"=?' for col in mutable)
                local.execute(f'UPDATE v2_settlements SET {assignments} WHERE decision_id=?',
                              (*[after[col] for col in mutable], key))
        current = (authority, scope, revision, _payload_json(after))
        latest[key] = (after, current)
        if not dry_run:
            saved = local.execute(f'SELECT {cols_sql} FROM v2_settlements WHERE decision_id=?', (key,)).fetchone()
            if saved is None or dict(zip(columns, saved)) != after:
                raise ValueError(f'{key}: 结算落库核对失败')
            local.execute('''INSERT INTO sync_delta_current VALUES (?,?,?,?,?)
                             ON CONFLICT(decision_id) DO UPDATE SET revision=excluded.revision,
                             payload=excluded.payload''', (key, *current))


def table_info(conn, table):
    return [row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')]


def _fixture_pk(columns):
    """兼容 fixture_id / match_id 两种赛程表主键列名。"""
    for col in ('fixture_id', 'match_id'):
        if col in columns:
            return col
    return None


FIXTURE_META_COLS = {'fetched_at', 'updated_at', 'created_at', 'synced_at', 'collected_at', 'raw_json'}


def _merge_fixture_rows(delta, local, table, counts, dry_run):
    """只追加或补 NULL；同键业务字段不同非空值保留原值并记录冲突（忽略抓取时间戳差异）。"""
    columns = table_info(delta, table)
    has_local = _has_table(local, table)
    local_columns = table_info(local, table) if has_local else columns
    pk = _fixture_pk(columns)
    if not pk or pk not in local_columns:
        raise ValueError(f'{table}: 增量或目标缺少比赛主键')
    usable = [col for col in columns if col in local_columns]
    names = ','.join(f'"{col}"' for col in usable)
    marks = ','.join('?' for _ in usable)
    pk_idx = usable.index(pk)
    for row in delta.execute(f'SELECT {names} FROM "{table}"'):
        key = row[pk_idx]
        if key is None:
            raise ValueError(f'{table}: 增量行缺少比赛主键')
        existing_row = local.execute(
            f'SELECT {names} FROM "{table}" WHERE "{pk}" = ? LIMIT 1', (key,)
        ).fetchone() if has_local else None
        if existing_row is None:
            if not dry_run:
                local.execute(f'INSERT INTO "{table}" ({names}) VALUES ({marks})', row)
            counts[0] += 1
            continue
        fills = {col: new for col, old, new in zip(usable, existing_row, row)
                 if old is None and new is not None}
        counts[3] += any(col not in FIXTURE_META_COLS and old is not None and new is not None and old != new
                         for col, old, new in zip(usable, existing_row, row))
        if fills:
            if not dry_run:
                assignments = ','.join(f'"{col}"=?' for col in fills)
                local.execute(f'UPDATE "{table}" SET {assignments} WHERE "{pk}"=?',
                              (*fills.values(), key))
            counts[2] += 1
        else:
            counts[1] += 1


def export_delta(args):
    cutoff = (datetime.now(timezone.utc) - timedelta(days=args.days)) if not args.since else None
    since_date = args.since or cutoff.date().isoformat()
    since_iso = args.since + 'T00:00:00' if args.since else cutoff.isoformat()
    source_path = Path(args.db).resolve()
    source = open_readonly_db(source_path)
    source.row_factory = sqlite3.Row
    source.execute("BEGIN")  # 导出过程固定单一 SQLite 读取快照。
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    export_tables = list(TABLES) + (list(FIXTURE_TABLES) if getattr(args, 'include_fixtures', False) else [])
    counts = {table: 0 for table in export_tables}
    try:
        schemas = {row['name']: row['sql'] for row in source.execute(
            "SELECT name,sql FROM sqlite_master WHERE type='table' AND name IN (%s)" %
            ','.join('?' for _ in export_tables), export_tables) if row['sql']}
        with tempfile.TemporaryDirectory() as temp_dir:
            small_path = Path(temp_dir) / 'delta.sqlite3'
            target = sqlite3.connect(small_path)
            try:
                for table in export_tables:
                    if table in schemas:
                        target.execute(schemas[table])

                def copy_rows(table, where='', params=()):
                    if table not in schemas:
                        return []
                    columns = table_info(source, table)
                    rows = source.execute(f'SELECT * FROM "{table}" {where}', params).fetchall()
                    if rows:
                        names = ','.join(f'"{name}"' for name in columns)
                        marks = ','.join('?' for _ in columns)
                        target.executemany(f'INSERT INTO "{table}" ({names}) VALUES ({marks})',
                                           [tuple(row) for row in rows])
                    counts[table] += len(rows)
                    return rows

                for table in ('odds_snapshots', 'lineup_snapshots'):
                    if table in schemas and 'collected_at' in table_info(source, table):
                        copy_rows(table, 'WHERE collected_at >= ?', (since_iso,))
                exported_forecasts = copy_rows('v2_forecasts', 'WHERE run_date >= ?', (since_date,)) \
                    if 'v2_forecasts' in schemas else []
                forecast_ids = [row['forecast_id'] for row in exported_forecasts]
                exported_decisions = copy_rows('v2_decisions', 'WHERE run_date >= ?', (since_date,)) \
                    if 'v2_decisions' in schemas else []
                decision_ids = [row['decision_id'] for row in exported_decisions]

                def copy_related(table, key, ids, time_columns):
                    if table not in schemas:
                        return
                    columns = table_info(source, table)
                    time_column = next((name for name in time_columns if name in columns), None)
                    selects = []
                    if time_column:
                        selects.append((f'"{time_column}" >= ?', (since_iso,)))
                    if ids and key in columns:
                        # 分批查询，避免超过 SQLite 单条语句的参数上限。
                        for start in range(0, len(ids), 500):
                            batch = ids[start:start + 500]
                            selects.append((f'"{key}" IN ({",".join("?" for _ in batch)})', batch))
                    seen = set()
                    for condition, params in selects:
                        rows = source.execute(f'SELECT * FROM "{table}" WHERE {condition}', params).fetchall()
                        fresh = [row for row in rows if tuple(row) not in seen]
                        if fresh:
                            names = ','.join(f'"{name}"' for name in columns)
                            marks = ','.join('?' for _ in columns)
                            target.executemany(f'INSERT INTO "{table}" ({names}) VALUES ({marks})',
                                               [tuple(row) for row in fresh])
                            seen.update(tuple(row) for row in fresh)
                        counts[table] += len(fresh)

                copy_related('v2_quotes', 'forecast_id', forecast_ids,
                             ('collected_at_utc', 'quote_time_utc', 'created_at_utc'))
                if getattr(args, 'authority', None) is None:
                    copy_related('v2_settlements', 'decision_id', decision_ids, ('settled_at_utc',))
                else:
                    counts['v2_settlements'] = _revision_export(source, target, args, schemas)
                if getattr(args, 'include_fixtures', False) and FIXTURES_TABLE in schemas:
                    fix_cols = table_info(source, FIXTURES_TABLE)
                    if 'kickoff_utc' in fix_cols:
                        fixtures = copy_rows(FIXTURES_TABLE, 'WHERE kickoff_utc >= ?', (since_iso,))
                    elif 'updated_at' in fix_cols:
                        fixtures = copy_rows(FIXTURES_TABLE, 'WHERE updated_at >= ?', (since_iso,))
                    else:
                        raise ValueError('fixtures 缺少时间字段')
                    pk = _fixture_pk(fix_cols)
                    if not pk:
                        raise ValueError('fixtures 缺少比赛主键')
                    ids = [row[pk] for row in fixtures]
                    for table in FIXTURE_TABLES[1:]:
                        if table in schemas:
                            key = _fixture_pk(table_info(source, table))
                            if not key:
                                raise ValueError(f'{table} 缺少比赛主键')
                            copy_related(table, key, ids, ())
                target.commit()
            finally:
                target.close()

            temp_out = out.with_name(out.name + '.tmp')
            try:
                if out.name.endswith('.gz'):
                    with small_path.open('rb') as source_file, temp_out.open('wb') as raw_out:
                        with gzip.GzipFile(fileobj=raw_out, mode='wb', mtime=0) as compressed:
                            shutil.copyfileobj(source_file, compressed)
                else:
                    shutil.copyfile(small_path, temp_out)
                temp_out.replace(out)
            finally:
                temp_out.unlink(missing_ok=True)
    finally:
        source.close()
    print(f'增量截止日期：{since_date}')
    for table in export_tables:
        print(f'{table}：{counts[table]} 行')
    print(f'输出文件：{out}（{out.stat().st_size / 1024 / 1024:.2f} MB）')


def open_delta(path, temp_dir):
    if path.name.endswith('.gz'):
        unpacked = Path(temp_dir) / 'delta.sqlite3'
        with gzip.open(path, 'rb') as compressed, unpacked.open('wb') as raw:
            shutil.copyfileobj(compressed, raw)
        return unpacked
    return path


def _merge_append(delta, local, table, counts, dry_run):
    columns = table_info(delta, table)
    has_local = _has_table(local, table)
    local_columns = table_info(local, table) if has_local else columns
    keys = SNAPSHOT_KEYS.get(table) or PRIMARY_KEYS[table]
    usable = [col for col in columns if col in local_columns and (table not in SNAPSHOT_KEYS or col != 'id')]
    if not set(keys).issubset(usable):
        raise ValueError(f'{table}: 增量或目标缺少业务键')
    names = ','.join(f'"{col}"' for col in usable)
    marks = ','.join('?' for _ in usable)
    where = ' AND '.join(f'"{name}" IS ?' for name in keys)
    seen = {}
    for row in delta.execute(f'SELECT {names} FROM "{table}"'):
        row_key = tuple(row[usable.index(name)] for name in keys)
        if any(part is None for part in row_key):
            raise ValueError(f'{table}: 增量行缺少业务键')
        existing = seen.get(row_key)
        if existing is None and has_local:
            existing = local.execute(
                f'SELECT {names} FROM "{table}" WHERE {where} LIMIT 1', row_key).fetchone()
        if existing is not None:
            # 冻结记录/旧版结算只有同内容才是重复包，异内容另报；不覆盖任何同键。
            counts[1] += 1
            counts[3] += existing != row
            seen[row_key] = existing
            continue
        if not dry_run:
            local.execute(f'INSERT INTO "{table}" ({names}) VALUES ({marks})', row)
        seen[row_key] = row
        counts[0] += 1


def merge_delta(args):
    incoming = Path(args.input).resolve()
    db_path = Path(args.db).resolve()
    if incoming == db_path:
        raise ValueError('增量包和目标库必须独立')
    # 新增 / 未改动行（含有冲突） / 修订 / 冲突。
    counts = {table: [0, 0, 0, 0] for table in TABLES}
    batch_status = None
    with tempfile.TemporaryDirectory() as temp_dir:
        delta_path = open_delta(incoming, temp_dir)
        delta = open_readonly_db(delta_path)
        try:
            delta.execute('BEGIN')
            batch, revisions = _read_batch(
                delta, getattr(args, 'trusted_authority', None), getattr(args, 'revision_scope', None))
            # 版本包必须是 export 生成的单文件快照，不接受哈希未覆盖的 WAL。
            if batch and delta.execute('PRAGMA journal_mode').fetchone()[0] != 'delete':
                raise ValueError('权威结算包必须是无 WAL 的单文件 SQLite 快照')
            package_sha = _pack_digest(delta_path) if batch else None
            all_known = (*TABLES, *FIXTURE_TABLES)
            schemas = {row[0]: row[1] for row in delta.execute(
                "SELECT name,sql FROM sqlite_master WHERE type='table' AND name IN (%s)" %
                ','.join('?' for _ in all_known), all_known) if row[1]}
            for table in FIXTURE_TABLES:
                if table in schemas:
                    counts[table] = [0, 0, 0, 0]
            if args.dry_run:
                local = open_readonly_db(db_path) if db_path.exists() else None
            else:
                db_path.parent.mkdir(parents=True, exist_ok=True)
                local = sqlite3.connect(db_path)
            try:
                if not args.dry_run:
                    local.execute('BEGIN IMMEDIATE')
                batch_status = _track_batch(local, batch, package_sha) if batch else None
                if batch_status is None:
                    for table in TABLES:
                        if table not in schemas:
                            continue
                        if not args.dry_run and not _has_table(local, table):
                            local.execute(schemas[table])
                        if not (batch and table == 'v2_settlements'):
                            _merge_append(delta, local, table, counts[table], args.dry_run)
                    for table in FIXTURE_TABLES:
                        if table not in schemas:
                            continue
                        if not args.dry_run and not _has_table(local, table):
                            local.execute(schemas[table])
                        _merge_fixture_rows(delta, local, table, counts[table], args.dry_run)
                    if batch:
                        columns = table_info(delta, 'v2_settlements')
                        if (_has_table(local, 'v2_settlements') and
                                set(columns) != set(table_info(local, 'v2_settlements'))):
                            raise ValueError('权威结算合并要求结算字段集合一致')
                        if not args.dry_run:
                            for sql in LOCAL_SQL:
                                local.execute(sql)
                        _merge_revisions(local, columns, revisions, counts['v2_settlements'], dry_run=args.dry_run)
                        if not args.dry_run:
                            if _pack_digest(delta_path) != package_sha:
                                raise ValueError('结算修订包在合并时变更')
                            # 写在同一事务末尾，只有 COMMIT 成功，外部才看到新水位。
                            local.execute(
                                'INSERT INTO sync_delta_watermarks VALUES (?,?,?,?) '
                                'ON CONFLICT(authority, scope) DO UPDATE SET cursor=excluded.cursor, '
                                'package_sha256=excluded.package_sha256',
                                (batch[0], batch[1], batch[3], package_sha))
                if not args.dry_run:
                    local.commit()
            except BaseException:
                if not args.dry_run:
                    local.rollback()
                raise
            finally:
                if local is not None:
                    local.close()
        finally:
            delta.close()
    print('合并统计（新增 / 已存在跳过）：')
    for table, (inserted, unchanged, revised, conflict) in counts.items():
        detail = f'（已修订 {revised}，同键冲突未覆盖 {conflict}）' if revised or conflict else ''
        print(f'{table}：{inserted} / {unchanged}{detail}')
    if batch_status:
        print('权威结算包：' + batch_status)
    elif batch:
        print(f'权威结算水位：{batch[2]} → {batch[3]}（{"预检未推进" if args.dry_run else "已提交"}）')
    if args.dry_run:
        print('dry-run：目标库未写入。')
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description='云端快照与实盘台账增量同步')
    sub = parser.add_subparsers(dest='command', required=True)
    export = sub.add_parser('export', help='只读导出云端增量小包')
    export.add_argument('--db', default='data/europe_football.sqlite3')
    export.add_argument('--days', type=int, default=35)
    export.add_argument('--since', help='起始日期 YYYY-MM-DD，包含当天')
    export.add_argument('--out', required=True)
    export.add_argument('--include-fixtures', action='store_true', help='同时导出近 N 天赛程、关联事件与完场赔率')
    export.add_argument('--authority', help='权威发布端名：可选导出连续、显式版本的结算台账')
    export.add_argument('--revision-scope', help='结算修订的独立范围，仅与 --authority 同用')
    export.add_argument('--after-cursor', type=int, help='结算修订范围下界（不含）')
    export.add_argument('--through-cursor', type=int, help='结算修订范围上界（含）')
    merge = sub.add_parser('merge', help='幂等合并增量小包')
    merge.add_argument('--in', dest='input', required=True)
    merge.add_argument('--db', default='data/europe_football.sqlite3')
    merge.add_argument('--dry-run', action='store_true')
    merge.add_argument('--trusted-authority', help='调用方通过可信传输确认的权威端，非包自报')
    merge.add_argument('--revision-scope', help='调用方批准的结算修订范围')
    args = parser.parse_args(argv)
    if args.command == 'export':
        revision_args = (args.authority, args.revision_scope, args.after_cursor, args.through_cursor)
        if any(item is not None for item in revision_args) and not all(item is not None for item in revision_args):
            parser.error('权威修订导出须同时指定 authority、revision-scope、after-cursor、through-cursor。')
        if args.days < 0:
            parser.error('--days 不能小于 0。')
        if args.since:
            try:
                datetime.strptime(args.since, '%Y-%m-%d')
            except ValueError:
                parser.error('--since 必须为 YYYY-MM-DD。')
        export_delta(args)
    else:
        if (args.trusted_authority is None) != (args.revision_scope is None):
            parser.error('权威修订合并须同时指定 trusted-authority 和 revision-scope。')
        merge_delta(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

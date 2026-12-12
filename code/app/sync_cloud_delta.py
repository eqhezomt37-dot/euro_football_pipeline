"""导出云端快照与实盘台账增量，并安全合并到本地 SQLite。"""
import argparse
import gzip
import shutil
import sqlite3
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.common import open_readonly_db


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


def table_info(conn, table):
    return [row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')]


def export_delta(args):
    cutoff = (datetime.now(timezone.utc) - timedelta(days=args.days)) if not args.since else None
    since_date = args.since or cutoff.date().isoformat()
    since_iso = args.since + 'T00:00:00' if args.since else cutoff.isoformat()
    source_path = Path(args.db).resolve()
    source = open_readonly_db(source_path)
    source.row_factory = sqlite3.Row
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = {table: 0 for table in TABLES}
    try:
        schemas = {row['name']: row['sql'] for row in source.execute(
            "SELECT name,sql FROM sqlite_master WHERE type='table' AND name IN (%s)" %
            ','.join('?' for _ in TABLES), TABLES) if row['sql']}
        with tempfile.TemporaryDirectory() as temp_dir:
            small_path = Path(temp_dir) / 'delta.sqlite3'
            target = sqlite3.connect(small_path)
            try:
                for table in TABLES:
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
                copy_related('v2_settlements', 'decision_id', decision_ids, ('settled_at_utc',))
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
    for table in TABLES:
        print(f'{table}：{counts[table]} 行')
    print(f'输出文件：{out}（{out.stat().st_size / 1024 / 1024:.2f} MB）')


def open_delta(path, temp_dir):
    if path.name.endswith('.gz'):
        unpacked = Path(temp_dir) / 'delta.sqlite3'
        with gzip.open(path, 'rb') as compressed, unpacked.open('wb') as raw:
            shutil.copyfileobj(compressed, raw)
        return unpacked
    return path


def merge_delta(args):
    incoming = Path(args.input).resolve()
    db_path = Path(args.db).resolve()
    counts = {table: [0, 0] for table in TABLES}
    with tempfile.TemporaryDirectory() as temp_dir:
        delta_path = open_delta(incoming, temp_dir)
        delta = open_readonly_db(delta_path)
        try:
            schemas = {row[0]: row[1] for row in delta.execute(
                "SELECT name,sql FROM sqlite_master WHERE type='table' AND name IN (%s)" %
                ','.join('?' for _ in TABLES), TABLES) if row[1]}
            if args.dry_run:
                if db_path.exists():
                    local = open_readonly_db(db_path)
                else:
                    local = None
            else:
                db_path.parent.mkdir(parents=True, exist_ok=True)
                local = sqlite3.connect(db_path)
                local.execute('BEGIN IMMEDIATE')
            try:
                if not args.dry_run:
                    for table in TABLES:
                        exists = local.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                                               (table,)).fetchone()
                        if table in schemas and not exists:
                            local.execute(schemas[table])
                seen = {table: set() for table in TABLES}
                for table in TABLES:
                    if table not in schemas:
                        continue
                    columns = table_info(delta, table)
                    local_has_table = bool(local and local.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone())
                    local_columns = table_info(local, table) if local_has_table else columns
                    usable = [name for name in columns if name in local_columns]
                    key = SNAPSHOT_KEYS.get(table) or PRIMARY_KEYS.get(table)
                    if not usable or not all(name in usable for name in key):
                        continue
                    insert_columns = [name for name in usable if name != 'id'] if table in SNAPSHOT_KEYS else usable
                    quoted = ','.join(f'"{name}"' for name in insert_columns)
                    marks = ','.join('?' for _ in insert_columns)
                    for row in delta.execute(f'SELECT * FROM "{table}"'):
                        row_key = tuple(row[columns.index(name)] for name in key)
                        if row_key in seen[table]:
                            counts[table][1] += 1
                            continue
                        seen[table].add(row_key)
                        exists = False
                        if local and local_has_table:
                            where = ' AND '.join(f'"{name}" IS ?' for name in key)
                            exists = local.execute(f'SELECT 1 FROM "{table}" WHERE {where} LIMIT 1', row_key).fetchone() is not None
                        if exists:
                            counts[table][1] += 1
                            continue
                        if args.dry_run:
                            counts[table][0] += 1
                            continue
                        conflict = 'INSERT OR IGNORE' if table in PRIMARY_KEYS else 'INSERT'
                        cursor = local.execute(f'{conflict} INTO "{table}" ({quoted}) VALUES ({marks})',
                                               tuple(row[columns.index(name)] for name in insert_columns))
                        if cursor.rowcount:
                            counts[table][0] += 1
                        else:
                            counts[table][1] += 1
                if local and not args.dry_run:
                    local.commit()
            except Exception:
                if local and not args.dry_run:
                    local.rollback()
                raise
            finally:
                if local:
                    local.close()
        finally:
            delta.close()
    print('合并统计（新增 / 已存在跳过）：')
    for table in TABLES:
        print(f'{table}：{counts[table][0]} / {counts[table][1]}')
    if args.dry_run:
        print('dry-run：目标库未写入。')


def main():
    parser = argparse.ArgumentParser(description='云端快照与实盘台账增量同步')
    sub = parser.add_subparsers(dest='command', required=True)
    export = sub.add_parser('export', help='只读导出云端增量小包')
    export.add_argument('--db', default='data/europe_football.sqlite3')
    export.add_argument('--days', type=int, default=35)
    export.add_argument('--since', help='起始日期 YYYY-MM-DD，包含当天')
    export.add_argument('--out', required=True)
    merge = sub.add_parser('merge', help='幂等合并增量小包')
    merge.add_argument('--in', dest='input', required=True)
    merge.add_argument('--db', default='data/europe_football.sqlite3')
    merge.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.command == 'export':
        if args.days < 0:
            parser.error('--days 不能小于 0。')
        if args.since:
            try:
                datetime.strptime(args.since, '%Y-%m-%d')
            except ValueError:
                parser.error('--since 必须为 YYYY-MM-DD。')
        export_delta(args)
    else:
        merge_delta(args)


if __name__ == '__main__':
    main()

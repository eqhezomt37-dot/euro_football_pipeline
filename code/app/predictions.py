"""记录真实赛前预测并按已导出的比赛结果结算。"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import argparse
import csv
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

from core.common import OUT, connect, normalize_fixture_id, open_readonly_db, read_csv
from core.settlement import (
    is_dirty_half_stat as _dirty_half_stat,
    load_finished_fixtures,
    settle_contract_unit as _result_unit,
    valid_half_stat,
)

V2_TABLE_COLUMNS = {
    'v2_forecasts': ('forecast_id', 'run_date', 'as_of_utc', 'model_id', 'role', 'track', 'match_id', 'pair_id',
        'league', 'kickoff_utc', 'home_team', 'away_team', 'target_team', 'mcat', 'kind', 'is_half', 'side_tag', 'line', 'score',
        'signal_tier', 'explanation_json', 'created_at_utc'),
    'v2_quotes': ('quote_id', 'forecast_id', 'snapshot_id', 'match_id', 'pair_id', 'market_key', 'side_tag',
        'quote_source', 'bookmaker', 'quote_time_utc', 'hk_odds', 'line', 'alt_hk', 'alt_line', 'pool_tag',
        'created_at_utc'),
    'v2_decisions': ('decision_id', 'forecast_id', 'quote_id', 'run_date', 'model_id', 'role', 'track', 'match_id', 'pair_id',
        'decision_type', 'signal_tier', 'stake_units', 'exec_hk', 'exec_line', 'reason', 'created_at_utc'),
    'v2_settlements': ('decision_id', 'settled_at_utc', 'match_id', 'actual_home_score', 'actual_away_score',
        'actual_metric_value', 'unit', 'real_pnl_u', 'outcome_label', 'is_unbeaten', 'is_profit'),
}


def build_v2_forecast_id(run_id, role, match_id, pair_id, side_tag, track='early') -> str:
    """预测主键纳入运行、轨道和方向，防止重跑或反向选择互相覆盖。"""
    return ':'.join(str(value) for value in (run_id, track, role, match_id, pair_id, side_tag))


def build_v2_quote_id(snapshot_id, bookmaker, match_id, market_key, line, side_tag, track='early') -> str:
    """报价主键绑定报价快照与具体方向，不绑定 prod/shadow 单条预测。"""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, 'v2_quote:' + json.dumps(
        [snapshot_id, bookmaker, match_id, market_key, line, side_tag, track], ensure_ascii=False, default=str)))


def init_v2_tables(conn: sqlite3.Connection) -> None:
    """幂等创建 V2 四实体台账；与 V1 predictions 表完全隔离。"""
    conn.executescript('''
    CREATE TABLE IF NOT EXISTS v2_forecasts (
      forecast_id TEXT PRIMARY KEY, run_date TEXT, as_of_utc TEXT, model_id TEXT, role TEXT CHECK(role IN ('prod','shadow')),
      track TEXT CHECK(track IN ('early','live')), match_id TEXT, pair_id TEXT, league TEXT, kickoff_utc TEXT,
      home_team TEXT, away_team TEXT, target_team TEXT, mcat TEXT, kind TEXT, is_half INTEGER, side_tag TEXT, line REAL, score REAL,
      signal_tier TEXT, explanation_json TEXT, created_at_utc TEXT);
    CREATE TABLE IF NOT EXISTS v2_quotes (
      quote_id TEXT PRIMARY KEY, forecast_id TEXT, snapshot_id TEXT, match_id TEXT, pair_id TEXT,
      market_key TEXT, side_tag TEXT, quote_source TEXT, bookmaker TEXT,
      quote_time_utc TEXT, hk_odds REAL, line REAL, alt_hk REAL, alt_line REAL,
      pool_tag TEXT CHECK(pool_tag IN ('real_main','real_alt_quote','derived_star')), created_at_utc TEXT,
      FOREIGN KEY(forecast_id) REFERENCES v2_forecasts(forecast_id));
    CREATE TABLE IF NOT EXISTS v2_decisions (
      decision_id TEXT PRIMARY KEY, forecast_id TEXT, quote_id TEXT, run_date TEXT, model_id TEXT,
      role TEXT CHECK(role IN ('prod','shadow')), track TEXT CHECK(track IN ('early','live')), match_id TEXT, pair_id TEXT,
      decision_type TEXT CHECK(decision_type IN ('official_pick','watchlist_only')), signal_tier TEXT,
      stake_units REAL, exec_hk REAL, exec_line REAL, reason TEXT, created_at_utc TEXT,
      FOREIGN KEY(forecast_id) REFERENCES v2_forecasts(forecast_id), FOREIGN KEY(quote_id) REFERENCES v2_quotes(quote_id));
    CREATE TABLE IF NOT EXISTS v2_settlements (
      decision_id TEXT PRIMARY KEY, settled_at_utc TEXT, match_id TEXT, actual_home_score REAL, actual_away_score REAL,
      actual_metric_value REAL, unit REAL CHECK(unit IN (1,0.5,0,-0.5,-1)), real_pnl_u REAL,
      outcome_label TEXT CHECK(outcome_label IN ('full_win','half_win','push','half_loss','full_loss')),
      is_unbeaten INTEGER CHECK(is_unbeaten IN (0,1)), is_profit INTEGER CHECK(is_profit IN (0,1)),
      FOREIGN KEY(decision_id) REFERENCES v2_decisions(decision_id));
    CREATE INDEX IF NOT EXISTS idx_v2_decisions_match ON v2_decisions(match_id,pair_id);
    ''')
    # 老台账按需增加报价描述列；forecast_id 保留为可空兼容引用，不再承载报价身份。
    quote_columns = {row[1] for row in conn.execute('PRAGMA table_info(v2_quotes)')}
    for name in ('snapshot_id', 'market_key', 'side_tag'):
        if name not in quote_columns:
            conn.execute(f'ALTER TABLE v2_quotes ADD COLUMN {name} TEXT')
    decision_columns = {row[1] for row in conn.execute('PRAGMA table_info(v2_decisions)')}
    if 'track' not in decision_columns:
        conn.execute('ALTER TABLE v2_decisions ADD COLUMN track TEXT')
    forecast_columns = {row[1] for row in conn.execute('PRAGMA table_info(v2_forecasts)')}
    if 'target_team' not in forecast_columns:
        conn.execute('ALTER TABLE v2_forecasts ADD COLUMN target_team TEXT')
    quote_sql = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='v2_quotes'").fetchone()[0]
    if "'derived_star'" not in quote_sql:
        with conn:
            conn.execute('DROP TABLE IF EXISTS v2_quotes_new')
            conn.execute('''CREATE TABLE v2_quotes_new (
                quote_id TEXT PRIMARY KEY, forecast_id TEXT, snapshot_id TEXT, match_id TEXT, pair_id TEXT,
                market_key TEXT, side_tag TEXT, quote_source TEXT, bookmaker TEXT, quote_time_utc TEXT,
                hk_odds REAL, line REAL, alt_hk REAL, alt_line REAL,
                pool_tag TEXT CHECK(pool_tag IN ('real_main','real_alt_quote','derived_star')), created_at_utc TEXT,
                FOREIGN KEY(forecast_id) REFERENCES v2_forecasts(forecast_id))''')
            columns = [row[1] for row in conn.execute('PRAGMA table_info(v2_quotes)')]
            names = ','.join(columns)
            conn.execute(f'INSERT INTO v2_quotes_new ({names}) SELECT {names} FROM v2_quotes')
            conn.execute('DROP TABLE v2_quotes')
            conn.execute('ALTER TABLE v2_quotes_new RENAME TO v2_quotes')


def _market_key(row: Mapping) -> str | None:
    """统一取显式市场键；旧行则由市场类别、玩法和半全场补齐。"""
    explicit = row.get('market_key') or row.get('market')
    if explicit:
        return str(explicit)
    mcat, kind = row.get('mcat'), row.get('kind')
    if not mcat or not kind:
        return None
    # team_total 的 mcat/kind 不含主客队与市场项，pair_id 后缀保留构表器的精确 market_key（兼容 5Dollar- 前缀）。
    match_id, pair_id = str(row.get('match_id') or ''), str(row.get('pair_id') or '')
    if kind == 'team_total' and match_id and pair_id:
        for prefix in (f'{match_id}_', f"{match_id.split('-', 1)[-1]}_"):
            if pair_id.startswith(prefix) and len(pair_id) > len(prefix):
                return pair_id[len(prefix):]
    market = str(mcat)
    market_half = market.endswith('_half')
    market_base = market[:-5] if market_half else market
    if market_base.endswith(('_line', '_asian')):
        key = market_base
    else:
        category = market_base
        if category == 'goal' and kind not in ('total', '大小'):
            key = 'asian_handicap'
        else:
            key = f"{category}_{'line' if kind in ('total', '大小') else 'asian'}"
    is_half = bool(row.get('is_half')) or market_half
    return key + ('_half' if is_half and not key.endswith('_half') else '')


def _validate_v2_references(conn: sqlite3.Connection, forecasts: Sequence[Mapping],
                            quotes: Sequence[Mapping], decisions: Sequence[Mapping]) -> None:
    """落库前校验方向与执行盘口都指向同一场、同一市场的报价。"""
    forecast_map = {str(row.get('forecast_id')): row for row in forecasts if row.get('forecast_id')}
    quote_map = {str(row.get('quote_id')): row for row in quotes if row.get('quote_id')}
    for decision in decisions:
        fid, qid = decision.get('forecast_id'), decision.get('quote_id')
        forecast = forecast_map.get(str(fid)) if fid else None
        if forecast is None and fid:
            saved = conn.execute('SELECT * FROM v2_forecasts WHERE forecast_id=?', (fid,)).fetchone()
            forecast = dict(saved) if saved else None
        quote = quote_map.get(str(qid)) if qid else None
        if quote is None and qid:
            saved = conn.execute('SELECT * FROM v2_quotes WHERE quote_id=?', (qid,)).fetchone()
            quote = dict(saved) if saved else None
        if forecast is None or quote is None:
            raise ValueError(f"决策 {decision.get('decision_id')} 引用了不存在的 forecast 或 quote")
        if not decision.get('match_id') or str(forecast.get('match_id')) != str(decision.get('match_id')) or \
                str(quote.get('match_id')) != str(decision.get('match_id')):
            raise ValueError(f"决策 {decision.get('decision_id')} 的比赛与 forecast/quote 不一致")
        forecast_market, quote_market = _market_key(forecast), _market_key(quote)
        linked_quote_forecast = None
        if quote.get('forecast_id'):
            linked_quote_forecast = forecast_map.get(str(quote['forecast_id']))
            if linked_quote_forecast is None:
                saved = conn.execute('SELECT * FROM v2_forecasts WHERE forecast_id=?',
                                     (quote['forecast_id'],)).fetchone()
                linked_quote_forecast = dict(saved) if saved else None
        quote_market = quote_market or (_market_key(linked_quote_forecast) if linked_quote_forecast else None)
        if forecast_market and quote_market and forecast_market != quote_market:
            raise ValueError(f"决策 {decision.get('decision_id')} 引用了不同市场的报价")
        forecast_side = str(forecast.get('side_tag') or '')
        quote_side = str(quote.get('side_tag') or '')
        if not quote_side and linked_quote_forecast:
            quote_side = str(linked_quote_forecast.get('side_tag') or '')
        if forecast_side and quote_side and forecast_side != quote_side:
            raise ValueError(f"决策 {decision.get('decision_id')} 引用了另一方向的报价")
        for decision_field, quote_field in (('exec_line', 'line'), ('exec_hk', 'hk_odds')):
            requested, quoted = decision.get(decision_field), quote.get(quote_field)
            if requested is not None and quoted is not None and float(requested) != float(quoted):
                raise ValueError(f"决策 {decision.get('decision_id')} 的 {decision_field} 与报价不一致")


def reset_unsettled_v2_ledger(conn: sqlite3.Connection) -> dict[str, int]:
    """仅在尚无结算记录时清除四表旧记录，并返回每表清理条数。"""
    init_v2_tables(conn)
    settled = conn.execute('SELECT COUNT(*) FROM v2_settlements').fetchone()[0]
    if settled:
        raise ValueError('V2 台账已有结算记录，拒绝清理')
    counts = {}
    with conn:
        for table in ('v2_settlements', 'v2_decisions', 'v2_quotes', 'v2_forecasts'):
            counts[table] = conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
            conn.execute(f'DELETE FROM {table}')
    return counts


def _v2_rows(rows: Sequence[Mapping], table: str) -> list[tuple]:
    fields = V2_TABLE_COLUMNS[table]
    now_utc = datetime.now(timezone.utc).isoformat()
    id_field = fields[0]
    cooked = []
    for row in rows:
        identity = row.get(id_field)
        if not identity:
            stable = json.dumps(dict(row), ensure_ascii=False, sort_keys=True, default=str)
            identity = str(uuid.uuid5(uuid.NAMESPACE_URL, f'{table}:{stable}'))
        cooked.append(tuple(identity if field == id_field else row.get(field, now_utc if field == 'created_at_utc' else None)
                            for field in fields))
    return cooked


def _reuse_early_decisions(conn, forecasts, quotes, decisions):
    """早盘重试只跳过同一业务身份的旧合同及其重复输入。"""
    kept = []
    reused_forecasts, reused_quotes = set(), set()
    forecasts_by_id = {row.get('forecast_id'): row for row in forecasts}
    for decision in decisions:
        saved = conn.execute('''SELECT d.*, f.side_tag, f.mcat, f.kind, f.is_half, f.target_team
            FROM v2_decisions d LEFT JOIN v2_forecasts f ON f.forecast_id=d.forecast_id
            WHERE d.decision_id=?''', (decision.get('decision_id'),)).fetchone()
        if saved is None or decision.get('track') != 'early':
            kept.append(decision)
            continue
        identity = ('run_date', 'role', 'track', 'match_id', 'pair_id')
        forecast = forecasts_by_id.get(decision.get('forecast_id'))
        if forecast is None:
            forecast = conn.execute('SELECT * FROM v2_forecasts WHERE forecast_id=?',
                                    (decision.get('forecast_id'),)).fetchone()
        forecast = dict(forecast)
        semantic = ('side_tag', 'mcat', 'kind', 'is_half')
        if saved['kind'] == 'team_total':
            semantic += ('target_team',)
        if (any(saved[key] != decision.get(key) for key in identity) or
                any(saved[key] != forecast.get(key) for key in semantic)):
            raise ValueError(f"决策 {decision.get('decision_id')} 的早盘合同身份不一致")
        reused_forecasts.add(decision.get('forecast_id'))
        reused_quotes.add(decision.get('quote_id'))
    needed_quotes = {row.get('quote_id') for row in kept}
    quotes = [row for row in quotes if row.get('quote_id') not in reused_quotes or row.get('quote_id') in needed_quotes]
    needed_forecasts = {row.get('forecast_id') for row in (*kept, *quotes)}
    forecasts = [row for row in forecasts
                 if row.get('forecast_id') not in reused_forecasts or row.get('forecast_id') in needed_forecasts]
    return forecasts, quotes, kept


def record_v2_daily_bundle(db_path: Path, forecasts: Sequence[Mapping], quotes: Sequence[Mapping],
                           decisions: Sequence[Mapping], *, keep_existing: bool = False) -> dict[str, int]:
    """默认严格校验不可变合同；早盘重试可显式复用首次合同。"""
    counts = {}
    conn = sqlite3.connect(Path(db_path))
    conn.row_factory = sqlite3.Row
    try:
        init_v2_tables(conn)
        with conn:
            if keep_existing:
                # 先取得写锁，防止两次重跑同时把同一个合同判作首次写入。
                conn.execute('BEGIN IMMEDIATE')
            _validate_v2_references(conn, forecasts, quotes, decisions)
            if keep_existing:
                forecasts, quotes, decisions = _reuse_early_decisions(conn, forecasts, quotes, decisions)
            needed_quotes = {row.get('quote_id') for row in decisions}
            # 旧主键对应的价格合同不可被重跑改写；v2_quotes 允许被同快照下多次 forecast 引用（排除 forecast_id）。
            for table, rows in (('v2_forecasts', forecasts), ('v2_quotes', quotes)):
                fields = V2_TABLE_COLUMNS[table]
                immutable_indices = [
                    idx for idx in range(1, len(fields) - 1)
                    if not (table == 'v2_quotes' and fields[idx] == 'forecast_id')
                ]
                for values in _v2_rows(rows, table):
                    saved = conn.execute(f'SELECT {",".join(fields)} FROM {table} WHERE {fields[0]}=?',
                                         (values[0],)).fetchone()
                    if saved and tuple(saved[idx] for idx in immutable_indices) != tuple(values[idx] for idx in immutable_indices):
                        # 同快照的未执行对侧报价也可能重算；已有报价继续保留，新决策仍要求报价完全一致。
                        quote_identity = ('snapshot_id', 'match_id', 'pair_id', 'market_key', 'side_tag', 'bookmaker', 'line')
                        if (keep_existing and table == 'v2_quotes' and values[0] not in needed_quotes and
                                all(saved[key] == values[fields.index(key)] for key in quote_identity)):
                            continue
                        raise ValueError(f'{table} 已存在不同合同记录，拒绝覆盖 {values[0]}')
            for table, rows in (('v2_forecasts', forecasts), ('v2_quotes', quotes), ('v2_decisions', decisions)):
                fields = V2_TABLE_COLUMNS[table]
                placeholders = ','.join('?' for _ in fields)
                cooked = _v2_rows(rows, table)
                if table == 'v2_decisions':
                    for values in cooked:
                        saved = conn.execute(f'SELECT {",".join(fields)} FROM v2_decisions WHERE decision_id=?',
                                             (values[0],)).fetchone()
                        if saved:
                            contract = ('match_id', 'pair_id', 'decision_type', 'stake_units', 'exec_hk', 'exec_line', 'track')
                            old = dict(zip(fields, saved))
                            new = dict(zip(fields, values))
                            if any(old.get(name) != new.get(name) for name in contract):
                                settled = conn.execute('SELECT 1 FROM v2_settlements WHERE decision_id=?',
                                                       (values[0],)).fetchone()
                                status = '已结算' if settled else '已存在不同合同'
                                raise ValueError(f'决策 {values[0]} {status}记录，拒绝覆盖原合同')
                    conn.executemany(f"INSERT OR IGNORE INTO {table} ({','.join(fields)}) VALUES ({placeholders})", cooked)
                else:
                    conn.executemany(f"INSERT OR IGNORE INTO {table} ({','.join(fields)}) VALUES ({placeholders})", cooked)
                counts[table] = len(rows)
    finally:
        conn.close()
    return counts


def settle_v2_decisions(db_path: Path, results_df: pd.DataFrame | None = None, *, overwrite: bool = False) -> dict[str, int]:
    """按导出赛果或 fixtures 结算未完结决策；修订赛果需显式指定 overwrite=True。"""
    conn = sqlite3.connect(Path(db_path))
    conn.row_factory = sqlite3.Row
    count = 0
    try:
        init_v2_tables(conn)
        with conn:
            pending = conn.execute('''SELECT d.*, f.kind, f.mcat, f.is_half, f.side_tag, f.league,
                f.pair_id AS forecast_pair_id, f.home_team, f.away_team, f.target_team FROM v2_decisions d
                LEFT JOIN v2_forecasts f ON f.forecast_id=d.forecast_id
                LEFT JOIN v2_settlements s ON s.decision_id=d.decision_id
                WHERE (?=1 OR s.decision_id IS NULL)''', (int(overwrite),)).fetchall()
            if not pending:
                return {'v2_settlements': 0}
            fixture_ids = {normalize_fixture_id(row['match_id']) for row in pending}
            fixture_results = load_finished_fixtures(conn, fixture_ids, finished_only=False)
            # 优先使用主库精确点查结果；仅在存在主库未覆盖的待结算场次时才按需读取导出 CSV。
            if results_df is None:
                missing_ids = {mid for mid in fixture_ids if mid and mid not in fixture_results}
                if missing_ids:
                    source = []
                    for path in (OUT / '五大联赛' / '02_五大联赛比赛数据.csv', OUT / '次级联赛' / '02_比赛数据.csv'):
                        source.extend(read_csv(path))
                    results_df = pd.DataFrame(source)
                    if 'match_id' not in results_df.columns and not results_df.empty:
                        results_df['match_id'] = results_df.get('5Dollar比赛ID', results_df.get('比赛ID', '')).map(normalize_fixture_id)
                else:
                    results_df = pd.DataFrame()
            results = []
            seen_mids: set[str] = set()
            for source_row in results_df.to_dict('records'):
                result = dict(source_row)
                match_id = normalize_fixture_id(result.get('match_id') or result.get('5Dollar比赛ID'))
                if match_id in fixture_results:
                    fixture_result = fixture_results[match_id]
                    # 主库 fixtures 权威字段（含 0:0 修订与缺失 None）永远优先于陈旧导出 CSV；
                    # 同步剥离旧导出里的统计别名与预计算 unit，强制按主库最新比分重算。
                    result = {**result, **fixture_result}
                    for stale_key in ('主队进球', '客队进球', 'unit', 'actual_metric_value'):
                        result.pop(stale_key, None)
                    result['status'] = fixture_result['status']
                    # 保留主库已知的半场异常证据，防止陈旧导出半场统计越权结算。
                    dirty_fields = fixture_result.get('_dirty_half_fields') or ()
                    if dirty_fields:
                        result['_dirty_half_fields'] = dirty_fields
                        for field in dirty_fields:
                            result[field] = None
                if match_id and not result.get('match_id'):
                    result['match_id'] = match_id
                if match_id:
                    seen_mids.add(match_id)
                results.append(result)
            results.extend(row for key, row in fixture_results.items() if key not in seen_mids)
            by_decision: dict[str, dict] = {}
            by_key: dict[tuple[str, str], dict] = {}
            by_match: dict[str, dict] = {}
            for row in results:
                did = str(row.get('decision_id', '') or '')
                if did and did not in by_decision:
                    by_decision[did] = row
                raw_mid = str(row.get('match_id', ''))
                norm_mid = normalize_fixture_id(raw_mid)
                by_key[(raw_mid, str(row.get('pair_id', '')))] = row
                if norm_mid and norm_mid not in by_match:
                    by_match[norm_mid] = row
            for decision in pending:
                decision_data = dict(decision)
                match = by_decision.get(str(decision['decision_id']))
                exact_contract = match is not None
                if match is None:
                    match_id = normalize_fixture_id(decision['match_id'])
                    match = by_key.get((str(decision['match_id'] or ''), str(decision['pair_id'] or '')))
                    match = match or by_key.get((match_id, str(decision['pair_id'] or '')))
                if match is None and decision['match_id'] is not None:
                    match = by_match.get(normalize_fixture_id(decision['match_id']))
                if match is not None and not exact_contract:
                    # 只有显式 hash 或完整合同字段相同，才允许复用外部预计算 unit。
                    decision_hash, result_hash = decision_data.get('contract_hash'), match.get('contract_hash')
                    exact_contract = bool(decision_hash and result_hash and decision_hash == result_hash)
                    if not exact_contract:
                        result_market = _market_key(match)
                        result_side = match.get('side_tag', match.get('direction'))
                        result_line = match.get('exec_line', match.get('line'))
                        result_period = match.get('is_half')
                        exact_contract = (
                            result_market == _market_key(decision_data)
                            and result_side is not None and str(result_side) == str(decision_data.get('side_tag'))
                            and result_line is not None and decision_data.get('exec_line') is not None
                            and float(result_line) == float(decision_data.get('exec_line'))
                            and result_period is not None and bool(result_period) == bool(decision_data.get('is_half'))
                            and (decision_data.get('kind') != 'team_total' or
                                 str(match.get('target_team') or '') == str(decision_data.get('target_team') or ''))
                        )
                if match is None:
                    continue
                status = str(match.get('status') or '').strip().lower()
                if status and status not in ('finished', 'complete', 'completed', 'ft', '完赛'):
                    continue
                unit, metric, home, away = _result_unit(match, decision_data, decision_data,
                                                         trust_precomputed_unit=exact_contract)
                if unit is None:
                    continue
                hk = float(decision['exec_hk'] or 0)
                # 既有台账契约：v2_settlements.real_pnl_u 恒记每 1u 基准实水盈亏，
                # 实盘仓位缩放由下游 monitor_v2 / publish_to_modelscope 按 real_pnl_u * stake_units 统一计算，避免二次缩放。
                pnl = unit * hk if unit > 0 else unit
                label = {1.0: 'full_win', 0.5: 'half_win', 0.0: 'push', -0.5: 'half_loss', -1.0: 'full_loss'}[unit]
                conn.execute('''INSERT OR REPLACE INTO v2_settlements VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                    (decision['decision_id'], datetime.now(timezone.utc).isoformat(), decision['match_id'],
                     home, away, metric, unit, pnl, label, int(unit >= 0), int(pnl > 0)))
                count += 1
    finally:
        conn.close()
    return {'v2_settlements': count}


def export_v2_tables_csv(db_path: Path, out_dir: Path) -> dict[str, Path]:
    """将 V2 四表只读导出为 Excel/WPS 可直接打开的 UTF-8 BOM CSV。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = open_readonly_db(db_path)
    conn.row_factory = sqlite3.Row
    try:
        paths = {}
        for table in V2_TABLE_COLUMNS:
            path = out_dir / f'{table}.csv'
            with path.open('w', encoding='utf-8-sig', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(V2_TABLE_COLUMNS[table])
                writer.writerows(conn.execute(f'SELECT {",".join(V2_TABLE_COLUMNS[table])} FROM {table}'))
            paths[table] = path
        return paths
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description='维护 V2 四表预测台账、完赛结算与 CSV 导出')
    parser.add_argument('--init-v2', action='store_true', help='幂等初始化 V2 四表')
    parser.add_argument('--export-v2-csv', type=Path, help='导出 V2 四表 CSV 到指定目录')
    parser.add_argument('--settle-v2', action='store_true', help='结算 V2 未结算决策')
    parser.add_argument('--db', type=Path, help='V2 SQLite 路径')
    args = parser.parse_args()
    if not (args.init_v2 or args.export_v2_csv or args.settle_v2):
        parser.error('请至少指定 --init-v2、--settle-v2 或 --export-v2-csv 之一。')
    db_path = args.db
    default_db = db_path or (OUT.parent / 'data' / 'europe_football.sqlite3')
    if args.init_v2 or args.settle_v2:
        conn = connect(db_path)
        try:
            init_v2_tables(conn)
        finally:
            conn.close()
    if args.settle_v2:
        print(f'V2 结算：{settle_v2_decisions(default_db)}')
    if args.export_v2_csv:
        print(f'V2 CSV：{export_v2_tables_csv(default_db, args.export_v2_csv)}')
    if args.init_v2:
        print('V2 四表已初始化。')


if __name__ == '__main__':
    main()

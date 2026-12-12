"""检查数据是否更新到位，供“预测今日比赛”之前先确认资料齐不齐。

用法：
    python -B code/app/check_freshness.py                      # 今天（北京时间销售日推测）
    python -B code/app/check_freshness.py --date 2026-11-24
    python -B code/app/check_freshness.py --league 西甲
    python -B code/app/check_freshness.py --strict             # 出单前硬门禁（任一项不达标返回退出码 1）

只读数据库、模型权重和 output/ 下的表，不发请求、不写文件。
"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import argparse
import json
import sqlite3
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from core.common import DB, OUT, ROOT, connect, read_csv
from core.picks_common import parse_utc
if str(ROOT) not in _sys.path:
    _sys.path.insert(0, str(ROOT))
from model.registry import MODEL_RECIPES, STANDARD_MODEL_IDS, validate_model_id
from model.registry.deployment import resolve_deployed_package

BEIJING = ZoneInfo('Asia/Shanghai')
# --strict 核心数据表 SLA 校验清单：(表名, 展示名, 时间列, 推荐修复命令)
CORE_TABLES_STRICT = (
    ('source_raw', '5Dollar/ESPN 原始响应', 'fetched_at', 'python -B code/app/run_pipeline.py'),
    ('context_raw', 'PitchAPI 欧战与裁判', 'fetched_at', 'python -B code/ingest/sync_pitch_fixtures_and_officials.py'),
    ('fd_matches', 'FootballData 历史赛果基座', 'fetched_at', 'python -B code/ingest/sync_football_data_history.py --current-only'),
)
DEFAULT_MAX_DATA_AGE_DAYS = 5.0
DEFAULT_MAX_MODEL_AGE_DAYS = 14.0
DEFAULT_MAX_ODDS_AGE_HOURS = 24.0

# 库里按来源记录最新时间的表：(说明, 表名, 时间列)
FRESHNESS = (
    ('5Dollar/ESPN 原始响应', 'source_raw', 'fetched_at'),
    ('PitchAPI 欧战与裁判', 'context_raw', 'fetched_at'),
    ('PitchAPI 进阶数据', 'pitch_raw', 'fetched_at'),
    ('FootballData 历史赛果基座', 'fd_matches', 'fetched_at'),
    ('Transfermarkt 主帅履历', 'tm_coach_tenures', 'fetched_at'),
    ('赛前盘口快照', 'odds_snapshots', 'collected_at'),
    ('赛前阵容快照', 'lineup_snapshots', 'collected_at'),
    ('BetArchives 历史盘口', 'betarchives_match', 'scraped_at'),
)


def split_fixture(text):
    """ESPN 的“对阵”写成“客队 at 主队”，这里拆回 (主队, 客队)。"""
    text = text or ''
    if ' at ' in text:
        away, home = text.split(' at ', 1)
        return home.strip(), away.strip()
    teams = text.split(' vs ')
    return (teams[0].strip(), teams[1].strip()) if len(teams) > 1 else (text.strip(), '')


def load_schedule(conn):
    """合并赛程表，统一成 (联赛, 开赛UTC, 主队, 客队, 裁判) 五列。"""
    matches = []
    for row in read_csv(OUT / '赛程与阵容' / '01_ESPN赛程.csv'):
        home, away = split_fixture(row.get('对阵'))
        matches.append({'league': row['赛事'], 'kickoff': row['开赛UTC'],
                        'home': home, 'away': away, 'referee': row.get('裁判') or '',
                        'source': 'ESPN', 'id': row['比赛ID']})
    for row in read_csv(OUT / '赛程与阵容' / '欧战赛程.csv'):
        # 欧战赛程导出列名为 PitchAPI比赛ID，需优先读取，避免快照匹配永远落空。
        matches.append({'league': row['赛事'], 'kickoff': row['开赛UTC'],
                        'home': row.get('主队') or '', 'away': row.get('客队') or '',
                        'referee': row.get('裁判') or '', 'source': 'PitchAPI',
                        'id': row.get('PitchAPI比赛ID') or row.get('比赛ID', '')})
    try:
        fixtures = conn.execute('SELECT league, fixture_id, kickoff_utc, home_team, away_team, fetched_at FROM upcoming_fixtures')
        for league, fixture_id, kickoff, home, away, fetched in fixtures:
            matches.append({'league': league, 'id': fixture_id, 'kickoff': kickoff, 'home': home,
                            'away': away, 'referee': '', 'source': '5Dollar', 'fetched': fetched})
    except sqlite3.OperationalError:
        pass  # 旧数据库尚未运行过新版赛前采集。
    return matches


def dataset_times(conn):
    """逐表取最新写入时间，表不存在时跳过。"""
    lines = []
    for label, table, column in FRESHNESS:
        try:
            latest, count = conn.execute(
                f'SELECT MAX({column}), COUNT(*) FROM {table}').fetchone()
        except sqlite3.OperationalError:
            continue
        lines.append((label, latest, count))
    return lines


def kickoff_key(league, value):
    """快照和赛程的开赛时间写法不完全一致，统一成 (联赛, 开赛时刻) 再比较。"""
    try:
        moment = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    except ValueError:
        return None
    return league, moment


def snapshot_index(conn):
    """用来源比赛 ID 和开球时刻识别快照，避免同联赛同时开球串场。"""
    def pairs(table):
        try:
            return {(source, league, str(fixture_id), kickoff_key(league, kickoff))
                    for source, league, fixture_id, kickoff in conn.execute(
                        f'SELECT DISTINCT source, league, fixture_id, kickoff_utc FROM {table}')}
        except sqlite3.OperationalError:
            return set()
    return pairs('odds_snapshots'), pairs('lineup_snapshots')


def lineup_status_index(conn):
    """读取阵容快照确认状态，区分确认首发、单边确认与预计阵容。"""
    result = {}
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info('lineup_snapshots')")}
        if 'payload' not in cols:
            return result
        order_col = 'collected_at' if 'collected_at' in cols else 'rowid'
        rows = conn.execute(
            f'SELECT source, league, fixture_id, kickoff_utc, payload FROM lineup_snapshots ORDER BY {order_col} ASC'
        ).fetchall()
    except sqlite3.OperationalError:
        return result
    for source, league, fixture_id, kickoff, raw in rows:
        key = (source, league, str(fixture_id), kickoff_key(league, kickoff))
        try:
            data = json.loads(raw or '{}')
            h_conf = bool((data.get('home') or {}).get('confirmed'))
            a_conf = bool((data.get('away') or {}).get('confirmed'))
            label = '确认首发' if (h_conf and a_conf) else ('单边确认' if (h_conf or a_conf) else '预计阵容')
        except (TypeError, ValueError):
            label = '有'
        result[key] = label
    return result


def report_day(conn, target, league=None):
    """打印指定日期每场比赛的资料齐全情况。"""
    odds, lineups = snapshot_index(conn)
    lineup_labels = lineup_status_index(conn)
    start = datetime.combine(target, time(12, 0), tzinfo=BEIJING)
    end = start + timedelta(days=1)
    rows = [row for row in load_schedule(conn)
            if row['kickoff'] and start <= datetime.fromisoformat(row['kickoff'].replace('Z', '+00:00')) < end
            and (not league or row['league'] == league)]
    print(f'\n{target} 销售日推测赛程 {len(rows)} 场' + (f'（{league}）' if league else '') + '：')
    print('  北京时间 12:00（含）至次日 12:00（不含）；竞彩场次未核实，边界待核实。')
    for row in sorted(rows, key=lambda item: item['kickoff']):
        key = (row['source'], row['league'], str(row['id']), kickoff_key(row['league'], row['kickoff']))
        # 不同来源的比赛 ID 不能直接比较；未建立关联时只报告待核实。
        odds_state = ('有' if key in odds else '缺') if row['source'] == '5Dollar' else '待核实'
        if row['source'] == 'PitchAPI' and row['id']:
            lineup_state = lineup_labels.get(key, '有' if key in lineups else '缺')
        else:
            lineup_state = '待核实'
        referee = '有裁判' if row['referee'] else '无裁判'
        kickoff = datetime.fromisoformat(row['kickoff'].replace('Z', '+00:00')).astimezone(BEIJING)
        fetched = f"，赛程采集 {row['fetched']}" if row.get('fetched') else ''
        print(f"  {kickoff:%m-%d %H:%M} {row['league']} {row['home']} vs {row['away']}："
              f'盘口快照{odds_state}，阵容快照{lineup_state}，{referee}{fetched}')
    if not rows:
        print('  本地没有匹配记录，赛程可能未采集、过期或不完整，不能据此判断没有比赛。')
    print('  本地赛程可能过期、改期或不完整；五大联赛赛程运行 sync_presnap.py 更新。')


def _has_valid_core_market(odds_json_raw):
    """校验盘口快照至少包含一个核心市场（goal_line / asian_handicap）的有效双边报价(>1.0)。"""
    try:
        data = json.loads(odds_json_raw or '{}')
    except (TypeError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    for mkt in ('goal_line', 'asian_handicap'):
        entry = data.get(mkt)
        if not isinstance(entry, dict):
            continue
        for period in ('closing', 'opening'):
            slot = entry.get(period)
            if not isinstance(slot, dict) or slot.get('line') in (None, ''):
                continue
            p1 = slot.get('over') if 'over' in slot else slot.get('home')
            p2 = slot.get('under') if 'under' in slot else slot.get('away')
            try:
                if float(p1) > 1.0 and float(p2) > 1.0:
                    return True
            except (TypeError, ValueError):
                continue
    return False


def _load_valid_odds_details(conn):
    """按 (source, league, fixture_id, kickoff_key) 汇总最新采集时间与核心盘口有效性。"""
    details = {}
    try:
        cols = {row[1] for row in conn.execute("PRAGMA table_info('odds_snapshots')")}
    except sqlite3.OperationalError:
        return details, False, False
    has_collected = 'collected_at' in cols
    has_odds_json = 'odds_json' in cols
    sel_cols = [
        'source', 'league', 'fixture_id', 'kickoff_utc',
        'collected_at' if has_collected else 'NULL AS collected_at',
        'odds_json' if has_odds_json else 'NULL AS odds_json',
    ]
    for source, league, fixture_id, kickoff, collected, odds_raw in conn.execute(
        f"SELECT {', '.join(sel_cols)} FROM odds_snapshots"
    ):
        key = (source, league, str(fixture_id), kickoff_key(league, kickoff))
        ko_dt = parse_utc(kickoff)
        col_dt = parse_utc(collected) if has_collected else None
        # 严格早于开球（若表含 collected_at）
        if has_collected and (col_dt is None or ko_dt is None or col_dt >= ko_dt):
            continue
        valid_mkt = _has_valid_core_market(odds_raw) if has_odds_json else True
        prev = details.get(key)
        # 优先保留“盘口有效且采集时间最晚”的记录
        rank = (int(valid_mkt), col_dt.timestamp() if col_dt else 0.0)
        if prev is None or rank > prev['rank']:
            details[key] = {'valid_market': valid_mkt, 'collected_dt': col_dt, 'rank': rank}
    return details, has_collected, has_odds_json


def run_strict_checks(conn, target, league=None, now=None,
                      max_data_age_days=DEFAULT_MAX_DATA_AGE_DAYS,
                      max_model_age_days=DEFAULT_MAX_MODEL_AGE_DAYS,
                      max_odds_age_hours=DEFAULT_MAX_ODDS_AGE_HOURS,
                      allow_empty_schedule=False):
    """执行出单前硬门禁检查，返回 (检查项, 问题描述, 修复命令) 列表。"""
    now_utc = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    issues = []

    # 1. 核心数据表时效 SLA
    for table, label, column, fix_cmd in CORE_TABLES_STRICT:
        try:
            latest, count = conn.execute(f'SELECT MAX({column}), COUNT(*) FROM {table}').fetchone()
        except sqlite3.OperationalError:
            issues.append((f'核心表:{label}', f'表 {table} 不存在', fix_cmd))
            continue
        if not count or not latest:
            issues.append((f'核心表:{label}', f'表 {table} 为空，尚无同步记录', fix_cmd))
            continue
        ts = parse_utc(latest)
        if ts is None:
            issues.append((f'核心表:{label}', f'最新时间格式无法解析：{latest}', fix_cmd))
            continue
        age_days = (now_utc - ts).total_seconds() / 86400.0
        if age_days > max_data_age_days:
            issues.append((
                f'核心表:{label}',
                f'最新写入 {latest}，已过期 {age_days:.1f} 天（阈值 <= {max_data_age_days:g} 天）',
                fix_cmd,
            ))

    # 生产出单依赖现役 prod 包；缺包或缺训练时间同样属于硬门禁失败。
    try:
        package = resolve_deployed_package('prod')
    except (OSError, ValueError, KeyError) as exc:
        issues.append(('生产模型', f'现役生产模型包无法读取：{exc}',
                       'python -B -m model.pipelines.train --config <生产配方>'))
    else:
        meta = package.get('meta', {}) if isinstance(package, dict) else {}
        trained_at = next((meta.get(key) for key in ('trained_at_utc', 'created_at_utc',
                         'train_max_kickoff_utc') if meta.get(key)), None)
        trained_at = trained_at or (package.get('saved_at_utc') if isinstance(package, dict) else None)
        trained_dt = parse_utc(trained_at)
        if trained_dt is None:
            issues.append(('生产模型', '现役生产模型包缺少有效训练或创建时间字段',
                           '重新训练并发布带有训练时间元数据的生产模型包'))
        else:
            age_days = (now_utc - trained_dt).total_seconds() / 86400.0
            if age_days > max_model_age_days:
                issues.append(('生产模型',
                               f'模型时间 {trained_at}，已超龄 {age_days:.1f} 天（阈值 <= {max_model_age_days:g} 天）',
                               '重新训练并发布生产模型包'))

    # 2. 目标销售日五大联赛赛程与赛前盘口快照有效性与新鲜度
    odds_details, has_collected, has_odds_json = _load_valid_odds_details(conn)
    start = datetime.combine(target, time(12, 0), tzinfo=BEIJING)
    end = start + timedelta(days=1)
    target_matches = []
    missing_odds = []
    invalid_odds = []
    stale_odds = []
    for row in load_schedule(conn):
        if row['source'] != '5Dollar' or not row['kickoff']:
            continue
        if league and row['league'] != league:
            continue
        ko = parse_utc(row['kickoff'])
        if ko is None or not (start <= ko < end):
            continue
        target_matches.append(row)
        label = f"{row['league']} {row['home']} vs {row['away']}"
        key = (row['source'], row['league'], str(row['id']), kickoff_key(row['league'], row['kickoff']))
        info = odds_details.get(key)
        if info is None:
            missing_odds.append(label)
            continue
        if has_odds_json and not info['valid_market']:
            invalid_odds.append(label)
            continue
        if has_collected and info['collected_dt'] is not None and now_utc < ko:
            age_hours = (now_utc - info['collected_dt']).total_seconds() / 3600.0
            if age_hours > max_odds_age_hours:
                stale_odds.append(f'{label}({age_hours:.1f}h)')

    if not target_matches and not allow_empty_schedule:
        scope = f'（{league}）' if league else ''
        issues.append((
            '赛前赛程',
            f'{target} 销售日{scope}无 5Dollar 赛程记录（确认休赛请加 --allow-empty-schedule）',
            'python -B code/ingest/sync_presnap.py',
        ))
    if missing_odds:
        preview = '、'.join(missing_odds[:3]) + (f' 等共 {len(missing_odds)} 场' if len(missing_odds) > 3 else '')
        issues.append((
            '赛前盘口快照',
            f'{target} 销售日缺少 5Dollar 赛前盘口快照：{preview}',
            'python -B code/ingest/sync_presnap.py',
        ))
    if invalid_odds:
        preview = '、'.join(invalid_odds[:3]) + (f' 等共 {len(invalid_odds)} 场' if len(invalid_odds) > 3 else '')
        issues.append((
            '赛前盘口有效性',
            f'{target} 销售日盘口快照缺少有效核心盘口或赔率：{preview}',
            'python -B code/ingest/sync_presnap.py',
        ))
    if stale_odds:
        preview = '、'.join(stale_odds[:3]) + (f' 等共 {len(stale_odds)} 场' if len(stale_odds) > 3 else '')
        issues.append((
            '赛前盘口时效',
            f'{target} 销售日盘口快照已超过 {max_odds_age_hours:g}h 上限：{preview}',
            'python -B code/ingest/sync_presnap.py',
        ))

    # 3. 队名中文化冲突检查
    conflict_file = OUT / '分析基础' / '球队中文名冲突.csv'
    if conflict_file.is_file():
        conflicts = read_csv(conflict_file)
        if conflicts:
            issues.append((
                '队名中文名冲突',
                f'存在 {len(conflicts)} 条未处理冲突（{conflict_file.name}）',
                '核对 data/reference/球队对照.csv 后运行 python -B code/ingest/sync_teams.py --names-only',
            ))

    return issues


def check_v2_deployment_freshness(project_root: _Path, *, now_utc: datetime | None = None,
                                 max_dataset_age_days: int = 7,
                                 max_model_age_days: int = 45) -> dict:
    """检查 V2 双轨部署指针、数据集与模型证据包的新鲜度。"""
    root = _Path(project_root)
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    now = now.astimezone(timezone.utc)
    errors, warnings = [], []
    active = None
    active_path = root / 'model' / 'registry' / 'deployments' / 'active.json'
    required = ('prod', 'default_track')

    if not active_path.is_file():
        errors.append(f'缺少 V2 部署指针：{active_path.relative_to(root)}')
    else:
        try:
            active = json.loads(active_path.read_text(encoding='utf-8'))
            if not isinstance(active, dict):
                raise ValueError('顶层必须是 JSON 对象')
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f'V2 部署指针 JSON 无法读取或格式错误：{exc}')
            active = None
        if active is not None:
            for field in required:
                if field not in active:
                    errors.append(f'V2 部署指针缺少必需字段：{field}')
            for field in ('prod', 'shadow', 'rollback_target'):
                model_id = active.get(field)
                if not model_id:
                    continue
                try:
                    validate_model_id(model_id)
                except (TypeError, ValueError):
                    errors.append(f'V2 部署指针 {field} 不是合法标准模型 ID：{model_id!r}')
                    continue
                if model_id not in STANDARD_MODEL_IDS:
                    errors.append(f'V2 部署指针 {field} 未在 model/registry 登记：{model_id}')
                elif MODEL_RECIPES[model_id].status == 'prototype':
                    errors.append(f'V2 部署指针 {field} 指向 prototype 原型模型，禁止部署：{model_id}')

    feature_version = str(active.get('feature_version', 'v2')) if active else 'v2'
    dataset_name = 'big5_v3_dataset.parquet' if feature_version == 'v3' else 'big5_v2_dataset.parquet'
    dataset = root / 'model' / 'artifacts' / 'datasets' / dataset_name
    dataset_age_days = None
    if not dataset.is_file():
        errors.append(f'缺少 {feature_version.upper()} 数据集：model/artifacts/datasets/{dataset_name}；请运行对应特征构建脚本')
    else:
        dataset_age_days = (now - datetime.fromtimestamp(dataset.stat().st_mtime, timezone.utc)).total_seconds() / 86400
        if dataset_age_days > max_dataset_age_days:
            errors.append(f'{feature_version.upper()} 数据集已过期 {dataset_age_days:.1f} 天（阈值 <= {max_dataset_age_days} 天）')

    # 部署包必须和日推使用同一锁定路径、摘要及包内模型身份。
    if active:
        for role in ('prod', 'prod_live', 'shadow', 'rollback_target'):
            if not active.get(role):
                continue
            try:
                resolve_deployed_package(role, active={**active, '_project_root': str(root)})
            except (OSError, ValueError, KeyError) as exc:
                errors.append(f'V2 {role} 锁定模型包校验失败：{exc}')

    return {'ok': not errors, 'errors': errors, 'warnings': warnings,
            'active': active, 'dataset_age_days': dataset_age_days}


def main(argv=None):
    parser = argparse.ArgumentParser(description='检查数据新鲜度与当日比赛资料')
    parser.add_argument('--date', help='北京时间推测销售日 YYYY-MM-DD，默认今天')
    parser.add_argument('--league', help='只看某个联赛，例如 西甲')
    parser.add_argument('--strict', action='store_true',
                        help='启用出单前硬门禁：任一核心 SLA、盘口快照、模型权重或队名冲突不达标时返回退出码 1')
    parser.add_argument('--check-v2', action='store_true', help='检查 V2 双轨部署指针、数据集和模型包新鲜度')
    parser.add_argument('--max-data-age-days', type=float, default=DEFAULT_MAX_DATA_AGE_DAYS,
                        help=f'--strict 核心数据表最大允许滞后天数（默认 {DEFAULT_MAX_DATA_AGE_DAYS:g}）')
    parser.add_argument('--max-model-age-days', type=float, default=DEFAULT_MAX_MODEL_AGE_DAYS,
                        help=f'--strict 冻结模型权重最大允许滞后天数（默认 {DEFAULT_MAX_MODEL_AGE_DAYS:g}）')
    parser.add_argument('--max-odds-age-hours', type=float, default=DEFAULT_MAX_ODDS_AGE_HOURS,
                        help=f'--strict 赛前盘口快照最大允许滞后小时数（默认 {DEFAULT_MAX_ODDS_AGE_HOURS:g}）')
    parser.add_argument('--allow-empty-schedule', action='store_true',
                        help='确认目标销售日为休赛日无 5Dollar 赛程时允许通过 --strict')
    args = parser.parse_args(argv)
    v2_result = None
    if args.check_v2:
        result = check_v2_deployment_freshness(ROOT)
        v2_result = result
        print('V2 部署新鲜度检查：' + ('通过' if result['ok'] else '未通过'))
        for error in result['errors']:
            print(f'  错误：{error}')
        for warning in result['warnings']:
            print(f'  提示：{warning}')
        if result['dataset_age_days'] is not None:
            print(f"  V2 数据集年龄：{result['dataset_age_days']:.1f} 天")
    target = date.fromisoformat(args.date) if args.date else datetime.now(BEIJING).date()

    strict_issues = []
    with connect(db_path=DB) as conn:
        print('数据源最新写入时间：')
        for label, latest, count in dataset_times(conn):
            print(f'  {label:<12} {latest or "（空）"}　共 {count} 条')
        report_day(conn, target, args.league)
        if args.strict:
            strict_issues = run_strict_checks(
                conn,
                target,
                league=args.league,
                max_data_age_days=args.max_data_age_days,
                max_model_age_days=args.max_model_age_days,
                max_odds_age_hours=args.max_odds_age_hours,
                allow_empty_schedule=args.allow_empty_schedule,
            )

    print('\n导出表更新时间：')
    for folder in ('五大联赛', '次级联赛', '历史基座', '赛程与阵容', '分析基础'):
        files = sorted((OUT / folder).glob('*.csv')) if (OUT / folder).exists() else []
        if files:
            latest = max(files, key=lambda item: item.stat().st_mtime)
            print(f'  {folder:<6} {datetime.fromtimestamp(latest.stat().st_mtime):%Y-%m-%d %H:%M}'
                  f'　最新文件 {latest.name}')

    if args.strict:
        if strict_issues:
            print(f'\n[STRICT FAIL] 硬门禁未通过（共 {len(strict_issues)} 项）：')
            for item, detail, fix_cmd in strict_issues:
                print(f'  - [{item}] {detail}')
                print(f'    修复命令：{fix_cmd}')
            return 1
        print('\n[STRICT PASS] 全部硬门禁检查通过。')
    return 1 if (strict_issues or (v2_result and not v2_result['ok'])) else 0


if __name__ == '__main__':
    raise SystemExit(main())

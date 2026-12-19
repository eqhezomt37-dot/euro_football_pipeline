"""采集 5Dollar Bet365 赛前逐笔赔率，并提供 19:00 BJT 历史切片。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import ssl
import sys
import time

CODE_DIR = str(Path(__file__).resolve().parents[1])
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from core.common import (  # noqa: E402
    APIError,
    BIG5_LEAGUES,
    DB,
    FIVEDOLLAR_CUPS,
    FIVEDOLLAR_INTL,
    FIVEDOLLAR_LEAGUES,
    NON_BIG5_LEAGUES,
    ensure_fixture_odds_history,
    load_keys,
    now,
    write_with_retry,
)
from ingest.sync_ultra_5dollar import UltraClient  # noqa: E402

CORE_MARKETS = (
    '1x2', 'asian', 'asian_half', 'goalline', 'goalline_half',
    'corner', 'corner_half', 'corner_asian', 'cards', 'cards_asian',
)
FAST_MARKETS = ('1x2', 'asian', 'goalline')
DEFAULT_PER_PAGE = 500  # 实测请求 1000/501 均由服务端限制为 500。
MARKET_KEYS = {
    '1x2': '1x2',
    'asian': 'asian_handicap',
    'asian_half': 'asian_handicap_half',
    'goalline': 'goal_line',
    'goalline_half': 'goal_line_half',
    'corner': 'corner_line',
    'corner_half': 'corner_line_half',
    'corner_asian': 'corner_asian',
    'cards': 'card_line',
    'cards_asian': 'card_asian',
}
UTC = timezone.utc
BJT = timezone(timedelta(hours=8))


def _resolve_league_ids(scope='big5', leagues=None):
    pools = {
        'big5': {name: FIVEDOLLAR_LEAGUES[name] for name in BIG5_LEAGUES},
        'non_big5': {name: FIVEDOLLAR_LEAGUES[name] for name in NON_BIG5_LEAGUES},
        'leagues': FIVEDOLLAR_LEAGUES,
        'cups': FIVEDOLLAR_CUPS,
        'intl': FIVEDOLLAR_INTL,
        'all': {**FIVEDOLLAR_LEAGUES, **FIVEDOLLAR_CUPS, **FIVEDOLLAR_INTL},
    }
    pool = pools[scope]
    names = tuple(part.strip() for part in leagues.split(',') if part.strip()) if leagues else tuple(pool)
    unknown = sorted(set(names) - set(pool))
    if unknown:
        raise ValueError(f'赛事不属于 --scope {scope}: {unknown}；可选赛事: {tuple(pool)}')
    return tuple(pool[name] for name in names)


def _parse_markets(value):
    return FAST_MARKETS if value.strip().lower() == 'fast' else tuple(part.strip() for part in value.split(',') if part.strip())


def _validate_fixture_ids(values) -> tuple[int, ...]:
    """校验精确 fixture_id 白名单，保留 SQLite Int64 范围并拒绝重复键。"""
    ids = []
    for value in values:
        token = str(value).strip()
        if not token.isascii() or not token.isdecimal():
            raise ValueError(f'fixture_id 必须是十进制正整数: {value!r}')
        fixture_id = int(token)
        if fixture_id < 1 or fixture_id > (1 << 63) - 1:
            raise ValueError(f'fixture_id 超出 SQLite Int64 正数范围: {token}')
        ids.append(fixture_id)
    if not ids:
        raise ValueError('fixture_id 白名单为空，拒绝启动同步。')
    if len(ids) != len(set(ids)):
        raise ValueError('fixture_id 白名单含重复 ID，拒绝启动同步。')
    return tuple(ids)


def _read_fixture_ids(path: Path) -> tuple[int, ...]:
    """读取 UTF-8 文本白名单，每行一个 fixture_id，空行和注释行忽略。"""
    lines = path.read_text(encoding='utf-8-sig').splitlines()
    values = [line.strip() for line in lines
              if line.strip() and not line.strip().startswith('#')]
    return _validate_fixture_ids(values)


class HistoryClient(UltraClient):
    """复用 Ultra 令牌桶；额外处理未被 requests 包装的 SSLEOFError。"""

    def get(self, path: str, **params) -> dict:
        for retry in range(3):
            try:
                return super().get(path, **params)
            except ssl.SSLEOFError:
                self._reset_session()
                if retry == 2:
                    raise APIError('TLS 连接连续失败（SSLEOFError），重试耗尽。')
                time.sleep(2 ** (retry + 1))


def _parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
    return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)


def resolve_early_cutoff_utc(kickoff_utc: str, cutoff_bjt: str = '19:00') -> tuple[str | None, str]:
    """按 12:00 至次日 12:00 销售日口径，解析 19:00 BJT 对应 UTC。"""
    kickoff_local = _parse_time(kickoff_utc).astimezone(BJT)
    cutoff_hour, cutoff_minute = (int(part) for part in cutoff_bjt.split(':'))
    sale_date = kickoff_local.date() if kickoff_local.hour >= 12 else kickoff_local.date() - timedelta(days=1)
    if kickoff_local.hour >= 12 and (kickoff_local.hour, kickoff_local.minute) < (cutoff_hour, cutoff_minute):
        return None, 'pre_1900_kickoff'
    cutoff_local = datetime.combine(sale_date, datetime.min.time(), tzinfo=BJT).replace(
        hour=cutoff_hour, minute=cutoff_minute
    )
    return cutoff_local.astimezone(UTC).isoformat().replace('+00:00', 'Z'), 'covered'


def extract_snapshot_at_cutoff(ticks: list[dict], cutoff_utc: str) -> dict | None:
    """仅从赛前且不晚于 cutoff 的记录中取最新一笔。"""
    cutoff = _parse_time(cutoff_utc)
    eligible = [
        tick for tick in ticks
        if isinstance(tick, dict) and tick.get('minute') is None and tick.get('recorded_at')
        and _parse_time(tick['recorded_at']) <= cutoff
    ]
    return max(eligible, key=lambda tick: _parse_time(tick['recorded_at'])) if eligible else None


def _normalize_ticks(ticks: list[dict], bookmaker: str) -> list[dict]:
    """过滤滚球/非目标公司，按完整 tick 去重并按 UTC 时间排序。"""
    unique = {}
    for tick in ticks:
        if not isinstance(tick, dict) or tick.get('minute') is not None or not tick.get('recorded_at'):
            continue
        tick_bookmaker = tick.get('bookmaker')
        if tick_bookmaker and str(tick_bookmaker).casefold() != bookmaker.casefold():
            continue
        key = json.dumps(tick, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        unique[key] = tick
    return sorted(unique.values(), key=lambda tick: _parse_time(tick['recorded_at']))


def _page_direction(ticks: list[dict]) -> str | None:
    stamps = [_parse_time(t['recorded_at']) for t in ticks if isinstance(t, dict) and t.get('recorded_at')]
    if len(stamps) < 2:
        return None
    if all(left <= right for left, right in zip(stamps, stamps[1:])):
        return 'asc'
    if all(left >= right for left, right in zip(stamps, stamps[1:])):
        return 'desc'
    return None


def _fetch_market(client, fixture_id: int, market: str, bookmaker: str, cutoff_utc: str | None,
                  stop_after_cutoff: bool) -> tuple[list[dict], bool, int]:
    ticks = []
    page = 1
    prior_direction = None
    prior_edge = None
    stopped_early = False
    while True:
        response = client.get(
            f'/fixtures/{fixture_id}/odds/history',
            market=market,
            bookmaker=bookmaker,
            page=page,
            per_page=DEFAULT_PER_PAGE,
        )
        data = response.get('data') or {}
        page_ticks = data.get('ticks') or [] if isinstance(data, dict) else []
        if isinstance(data, dict):
            returned_bm = data.get('bookmaker') or {}
            returned_slug = returned_bm.get('slug') if isinstance(returned_bm, dict) else None
            if returned_slug and returned_slug.casefold() != bookmaker.casefold():
                raise APIError(f'fixture_id={fixture_id} market={market} 返回公司不符。')

        direction = _page_direction(page_ticks)
        stamps = [_parse_time(t['recorded_at']) for t in page_ticks if isinstance(t, dict) and t.get('recorded_at')]
        boundary_ok = direction is not None and (prior_direction is None or prior_direction == direction)
        if stamps and prior_edge is not None:
            boundary_ok = boundary_ok and (prior_edge <= min(stamps) if direction == 'asc' else prior_edge >= max(stamps))
        elif stamps and prior_direction is not None:
            boundary_ok = False
        ticks.extend(page_ticks)

        pagination = response.get('pagination') or {}
        if stop_after_cutoff and cutoff_utc and direction and boundary_ok and stamps:
            cutoff = _parse_time(cutoff_utc)
            if direction == 'asc' and min(stamps) > cutoff:
                stopped_early = True
            elif direction == 'desc' and max(stamps) < cutoff:
                stopped_early = True
        if stopped_early or not pagination.get('has_more'):
            break

        if stamps:
            prior_edge = max(stamps) if direction == 'asc' else min(stamps) if direction == 'desc' else None
        prior_direction = direction
        page += 1
    return _normalize_ticks(ticks, bookmaker), not stopped_early, page


def load_cutoff_market_quotes(conn, fixture_ids, cutoff_bjt: str = '19:00', bookmaker: str = 'bet365', markets=CORE_MARKETS) -> dict:
    """批量读取历史 tick，返回每场市场盘口及覆盖统计。"""
    fixture_ids = list(dict.fromkeys(int(fid) for fid in fixture_ids))
    if not fixture_ids:
        return {'fixtures': {}, 'coverage': {}, 'stats': {'fixture_count': 0, 'pre_1900_kickoff': []}}
    marks = ','.join('?' for _ in fixture_ids)
    fixtures = {row['fixture_id']: row['kickoff_utc'] for row in conn.execute(
        f'SELECT fixture_id, kickoff_utc FROM fixtures WHERE fixture_id IN ({marks})', fixture_ids
    )}
    history = conn.execute(
        f'''SELECT fixture_id, market, ticks_json FROM fixture_odds_history
            WHERE fixture_id IN ({marks}) AND bookmaker = ? AND is_complete = 1''', (*fixture_ids, bookmaker)
    ).fetchall()
    by_fixture = {}
    for row in history:
        by_fixture.setdefault(row['fixture_id'], {})[row['market']] = json.loads(row['ticks_json'])

    quotes = {fid: {key: None for key in MARKET_KEYS.values()} for fid in fixture_ids}
    coverage = {market: {'covered': 0, 'eligible': 0, 'rate': 0.0} for market in markets}
    pre_1900 = []
    for fid in fixture_ids:
        kickoff = fixtures.get(fid)
        if not kickoff:
            continue
        cutoff, status = resolve_early_cutoff_utc(kickoff, cutoff_bjt)
        if status == 'pre_1900_kickoff':
            pre_1900.append(fid)
            continue
        for market in markets:
            coverage[market]['eligible'] += 1
            snapshot = extract_snapshot_at_cutoff(by_fixture.get(fid, {}).get(market, []), cutoff)
            quotes[fid][MARKET_KEYS[market]] = snapshot
            if snapshot is not None:
                coverage[market]['covered'] += 1
    for item in coverage.values():
        item['rate'] = item['covered'] / item['eligible'] if item['eligible'] else 0.0
    return {
        'fixtures': quotes,
        'coverage': coverage,
        'stats': {
            'fixture_count': len(fixtures),
            'eligible_fixture_count': len(fixtures) - len(pre_1900),
            'pre_1900_kickoff': pre_1900,
        },
    }


def _open_db(path=DB):
    """绕过通用初始化器，只设置 WAL 并连接本次唯一目标表。"""
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA journal_mode=WAL')
    conn.execute('PRAGMA busy_timeout=30000')
    ensure_fixture_odds_history(conn)
    conn.commit()
    return conn


def _safe_error_label(exc: Exception) -> str:
    """提取脱敏错误分类，既便于排查网络/限流/5xx，也不回显上游原始正文。"""
    msg = str(exc)
    if 'SSLEOFError' in msg:
        return 'APIError(SSLEOFError)'
    if '网络连接失败' in msg:
        return 'APIError(network_retry_exhausted)'
    if '429' in msg:
        return 'APIError(HTTP_429)'
    match = re.search(r'(?:服务端|HTTP)\s+(\d{3})', msg)
    if match:
        return f'APIError(HTTP_{match.group(1)})'
    if '返回公司不符' in msg:
        return 'APIError(bookmaker_mismatch)'
    return type(exc).__name__


def _has_closing_market(bet365_payload: dict | None, market: str) -> bool:
    """判断终盘 bet365_json 中目标市场是否存在有效开盘/终盘报价，用于避免空扫未开盘市场。"""
    if not isinstance(bet365_payload, dict):
        return False
    obj = bet365_payload.get(MARKET_KEYS[market])
    if not isinstance(obj, dict):
        return False
    for side in ('closing', 'opening'):
        sub = obj.get(side)
        if isinstance(sub, dict) and (sub.get('line') is not None or sub.get('home') is not None):
            return True
    return obj.get('line') is not None or obj.get('home') is not None


def _load_closing_bet365(conn, fixture_ids: list[int]) -> dict[int, dict]:
    """按批加载终盘 bet365_json；缺 fixture_odds 表时返回空字典。"""
    if not fixture_ids:
        return {}
    has_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='fixture_odds'"
    ).fetchone()
    if not has_table:
        return {}
    result = {}
    for start in range(0, len(fixture_ids), 800):
        chunk = fixture_ids[start:start + 800]
        marks = ','.join('?' for _ in chunk)
        for row in conn.execute(
            f'SELECT fixture_id, bet365_json FROM fixture_odds WHERE fixture_id IN ({marks})', chunk
        ):
            raw = row['bet365_json']
            if not raw:
                continue
            try:
                parsed = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if isinstance(parsed, dict):
                result[int(row['fixture_id'])] = parsed
    return result


def sync_history(conn, client, season='26/27', markets=CORE_MARKETS, limit=0, workers=4,
                 bookmaker='bet365', force=False, stop_after_cutoff=False, retry_rounds=2,
                 league_ids=None, only_with_closing=False, fixture_ids=None):
    """按比赛与市场并发抓取，主线程使用短事务写入新表。"""
    selected_ids = _validate_fixture_ids(fixture_ids) if fixture_ids is not None else None
    if selected_ids is not None and limit and 0 < limit < len(selected_ids):
        raise ValueError('limit 会截断 fixture_id 白名单，拒绝部分同步。')
    league_ids = list(league_ids if league_ids is not None else (FIVEDOLLAR_LEAGUES[name] for name in BIG5_LEAGUES))
    marks = ','.join('?' for _ in league_ids)
    matches = conn.execute(
        f'''SELECT fixture_id, kickoff_utc FROM fixtures
            WHERE season=? AND status='finished' AND league_id IN ({marks})
            ORDER BY kickoff_utc DESC, fixture_id''', (season, *league_ids)
    ).fetchall()
    if selected_ids is not None:
        matches_by_id = {int(row['fixture_id']): row for row in matches}
        missing_ids = [fixture_id for fixture_id in selected_ids if fixture_id not in matches_by_id]
        if missing_ids:
            raise ValueError(
                f'白名单 ID 不属于指定赛季/联赛的 finished fixtures: {missing_ids[:20]}'
            )
        matches = [matches_by_id[fixture_id] for fixture_id in selected_ids]
    elif limit and limit > 0:
        matches = matches[:limit]

    existing = set()
    if not force:
        existing = {
            (row['fixture_id'], row['market']) for row in conn.execute(
                'SELECT fixture_id, market FROM fixture_odds_history WHERE bookmaker=? AND is_complete=1',
                (bookmaker,),
            )
        }
    closing_map = _load_closing_bet365(conn, [int(row['fixture_id']) for row in matches]) if only_with_closing else {}
    skipped_no_closing = 0
    tasks = []
    for row in matches:
        fid = int(row['fixture_id'])
        for market in markets:
            if (fid, market) in existing:
                continue
            if only_with_closing and not _has_closing_market(closing_map.get(fid), market):
                skipped_no_closing += 1
                continue
            tasks.append((fid, row['kickoff_utc'], market))
    skip_note = f'，终盘无盘口跳过 {skipped_no_closing}' if only_with_closing else ''
    print(f'[历史赔率] 比赛 {len(matches)} 场，待拉取 {len(tasks)} 个比赛/市场{skip_note}，workers={max(1, workers)}，per_page={DEFAULT_PER_PAGE}', flush=True)
    before_calls = client.calls
    started = time.monotonic()
    saved = 0

    def fetch(task):
        fid, kickoff, market = task
        cutoff, _ = resolve_early_cutoff_utc(kickoff) if kickoff else (None, 'unknown')
        return fid, market, *_fetch_market(client, fid, market, bookmaker, cutoff, stop_after_cutoff)

    def save(result):
        nonlocal saved
        fid, market, ticks, complete, pages = result
        stamp = now()
        tick_json = json.dumps(ticks, ensure_ascii=False, separators=(',', ':'))
        times = [tick['recorded_at'] for tick in ticks]
        write_with_retry(conn, lambda: conn.execute(
            '''INSERT OR REPLACE INTO fixture_odds_history
               (fixture_id,market,bookmaker,ticks_json,tick_count,min_recorded_at,max_recorded_at,is_complete,fetched_at)
               VALUES (?,?,?,?,?,?,?,?,?)''',
            (fid, market, bookmaker, tick_json, len(ticks), min(times) if times else None,
             max(times) if times else None, int(complete), stamp),
        ))
        saved += 1
        return pages

    pending_tasks = list(tasks)
    failed_tasks = []
    if pending_tasks:
        for round_idx in range(max(0, int(retry_rounds)) + 1):
            if round_idx > 0:
                wait_sec = min(30, 10 * round_idx)
                print(f'[尾部复试] 第 {round_idx}/{retry_rounds} 轮补拉 {len(pending_tasks)} 个失败市场（等待 {wait_sec}s）', flush=True)
                time.sleep(wait_sec)
            failed_tasks = []
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futures = {pool.submit(fetch, task): task for task in pending_tasks}
                for future in as_completed(futures):
                    task = futures[future]
                    try:
                        pages = save(future.result())
                    except Exception as exc:
                        failed_tasks.append(task)
                        # 上游错误正文由服务端控制，只输出脱敏错误分类，绝不回显原始响应体。
                        print(f'[失败] fixture_id={task[0]} market={task[2]}: {_safe_error_label(exc)}', flush=True)
                        continue
                    if saved % 20 == 0 or saved == len(tasks):
                        print(f'[进度] 已写 {saved}/{len(tasks)} 个市场（最新 fixture_id={task[0]} market={task[2]} pages={pages}）', flush=True)
            if not failed_tasks:
                break
            pending_tasks = failed_tasks

    elapsed = time.monotonic() - started
    calls = client.calls - before_calls
    per_fixture = calls / len(matches) if matches else 0.0
    estimate_calls = per_fixture * len(matches)
    estimate_seconds = estimate_calls * max(client.min_interval, elapsed / calls if calls else 0)
    print(f'[本次统计] HTTP响应数={calls}，已写市场={saved}/{len(tasks)}，剩余失败={len(failed_tasks)}，平均请求/场={per_fixture:.2f}，耗时={elapsed:.1f}s', flush=True)
    print(f'[{len(matches)}场估算] 请求约 {estimate_calls:.0f} 次，按本次速率约 {estimate_seconds/60:.1f} 分钟', flush=True)
    return {'matches': len(matches), 'tasks': len(tasks), 'saved': saved, 'failed': len(failed_tasks),
            'skipped_no_closing': skipped_no_closing, 'calls': calls,
            'per_fixture': per_fixture, 'elapsed': elapsed, 'estimated_calls': estimate_calls,
            'estimated_seconds': estimate_seconds}


def sync_seasons(conn, client, seasons, markets=CORE_MARKETS, limit=0, workers=4,
                 bookmaker='bet365', force=False, stop_after_cutoff=False, league_ids=None,
                 only_with_closing=False):
    """按传入顺序逐季同步；每季独立落库，重复执行时由 sync_history 跳过完整记录。"""
    league_ids = list(league_ids if league_ids is not None else (FIVEDOLLAR_LEAGUES[name] for name in BIG5_LEAGUES))
    marks = ','.join('?' for _ in league_ids)
    results = []
    cumulative_matches = 0
    for index, season in enumerate(seasons, 1):
        result = sync_history(conn, client, season, markets, limit, workers,
                              bookmaker, force, stop_after_cutoff, league_ids=league_ids,
                              only_with_closing=only_with_closing)
        matches = conn.execute(
            f'''SELECT fixture_id, kickoff_utc FROM fixtures
                WHERE season=? AND status='finished' AND league_id IN ({marks})
                ORDER BY kickoff_utc DESC, fixture_id''', (season, *league_ids)
        ).fetchall()
        if limit and limit > 0:
            matches = matches[:limit]
        fixture_ids = [row['fixture_id'] for row in matches]
        report = load_cutoff_market_quotes(conn, fixture_ids, bookmaker=bookmaker, markets=markets)
        cumulative_matches += len(matches)
        print(
            f"[赛季完成] {season}：比赛 {len(matches)} 场，19:00 可纳入 "
            f"{report['stats']['eligible_fixture_count']} 场，"
            f"12:00~19:00 午场未覆盖 {len(report['stats']['pre_1900_kickoff'])} 场，"
            f"累计赛季进度 {index}/{len(seasons)}（累计比赛 {cumulative_matches} 场）",
            flush=True,
        )
        for market, coverage in report['coverage'].items():
            print(f"  {market}: {coverage['covered']}/{coverage['eligible']} ({coverage['rate']:.1%})", flush=True)
        results.append({'season': season, **result, 'cutoff_report': report})
    return results


def main():
    parser = argparse.ArgumentParser(description='采集 5Dollar Bet365 赛前逐笔赔率历史')
    parser.add_argument('--season', default='26/27')
    parser.add_argument('--seasons', help='逗号分隔赛季，按给定顺序串行同步；设置后覆盖 --season')
    parser.add_argument('--markets', default=','.join(CORE_MARKETS), help='逗号分隔市场，或 fast')
    parser.add_argument('--scope', choices=('big5', 'non_big5', 'leagues', 'cups', 'intl', 'all'), default='big5')
    parser.add_argument('--leagues', help='逗号分隔中文赛事名，在所选 --scope 范围内过滤')
    parser.add_argument('--limit', type=int, default=0, help='最多比赛数，0 表示全量')
    parser.add_argument('--fixture-ids-file', type=Path,
                        help='精确 fixture_id 白名单文件，UTF-8/UTF-8-BOM，每行一个 ID；空文件和重复 ID 会拒绝')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--min-interval', type=float, default=1.58)
    parser.add_argument('--bookmaker', default='bet365')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--only-with-closing', action='store_true',
                        help='仅拉取 fixture_odds 终盘中该市场有有效报价的场次，跳过未开盘空扫')
    parser.add_argument('--stop-after-cutoff', action='store_true', help='仅在观察到连续单调分页时尝试早停；早停数据标记不完整')
    args = parser.parse_args()
    markets = _parse_markets(args.markets)
    invalid = sorted(set(markets) - set(CORE_MARKETS))
    if invalid:
        parser.error(f'未知市场: {invalid}；可选市场: {CORE_MARKETS}')
    try:
        league_ids = _resolve_league_ids(args.scope, args.leagues)
    except (KeyError, ValueError) as exc:
        parser.error(str(exc))
    if args.min_interval < 1.5:
        parser.error('--min-interval 不得低于实测 40 次/分速率上限对应的 1.5 秒。')
    if args.fixture_ids_file and args.seasons:
        parser.error('--fixture-ids-file 仅能与单赛季 --season 一起使用，不能与 --seasons 混用。')
    try:
        fixture_ids = _read_fixture_ids(args.fixture_ids_file) if args.fixture_ids_file else None
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    load_keys()
    key = os.getenv('FIVEDOLLAR_API_KEY')
    if not key:
        raise SystemExit('缺少 FIVEDOLLAR_API_KEY，请在 .env 或环境变量配置。')
    client = HistoryClient(key, min_interval=args.min_interval)
    conn = _open_db()
    try:
        if args.seasons:
            seasons = tuple(part.strip() for part in args.seasons.split(',') if part.strip())
            if not seasons:
                parser.error('--seasons 至少需要一个赛季')
            sync_seasons(conn, client, seasons, markets, args.limit, args.workers,
                         args.bookmaker.lower(), args.force, args.stop_after_cutoff,
                         league_ids=league_ids, only_with_closing=args.only_with_closing)
        else:
            sync_history(conn, client, args.season, markets, args.limit, args.workers,
                         args.bookmaker.lower(), args.force, args.stop_after_cutoff,
                         league_ids=league_ids, only_with_closing=args.only_with_closing,
                         fixture_ids=fixture_ids)
        if not args.seasons and (args.limit or fixture_ids):
            if fixture_ids:
                marks = ','.join('?' for _ in fixture_ids)
                rows = conn.execute(
                    f'''SELECT fixture_id, kickoff_utc FROM fixtures
                       WHERE fixture_id IN ({marks}) ORDER BY fixture_id''', fixture_ids
                ).fetchall()
            else:
                marks = ','.join('?' for _ in league_ids)
                rows = conn.execute(
                    f'''SELECT fixture_id, kickoff_utc FROM fixtures
                       WHERE season=? AND status='finished' AND league_id IN ({marks})
                       ORDER BY kickoff_utc DESC, fixture_id LIMIT ?''',
                    (args.season, *league_ids, args.limit),
                ).fetchall()
            report = load_cutoff_market_quotes(conn, [row['fixture_id'] for row in rows], bookmaker=args.bookmaker.lower(), markets=markets)
            print(f"[19:00切片] 可覆盖比赛={report['stats']['eligible_fixture_count']}，pre_1900_kickoff={len(report['stats']['pre_1900_kickoff'])}", flush=True)
    finally:
        conn.close()


if __name__ == '__main__':
    main()

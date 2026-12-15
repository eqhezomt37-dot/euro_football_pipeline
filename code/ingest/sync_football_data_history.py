"""拉取并入库 11 联赛 × 2022-23 至 2026-27 共 5 赛季的 Football-Data 基础赛果与盘口基座。

覆盖五大联赛、五国次级联赛及荷甲，共 55 个赛季 CSV：
- 原始文件缓存于 data/raw/football_data_{code}_{season_code}.csv（与 sync_secondary.py 复用）
- 规范化字段写入 SQLite 表 fd_matches
 - 导出中文表头 CSV 至 output/历史基座/01_FootballData历史赛果与盘口.csv
"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import argparse
import csv
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from core.common import DB, SEASON_LABEL, connect, thread_session_get, write_csv, write_with_retry
from core.settlement import to_hk_odds

# 12 个目标联赛对应的 football-data.co.uk 代码（永久排除荷乙）
LEAGUES = {
    '英超': 'E0', '西甲': 'SP1', '意甲': 'I1', '德甲': 'D1', '法甲': 'F1',
    '英冠': 'E1', '西乙': 'SP2', '意乙': 'I2', '德乙': 'D2', '法乙': 'F2',
    '荷甲': 'N1', '葡超': 'P1',
}
# 跨赛季基座范围：(赛季标准名, Football-Data 目录代码)
SEASONS = (
    ('2019-20', '1920'),
    ('2020-21', '2021'),
    ('2021-22', '2122'),
    ('2022-23', '2223'),
    ('2023-24', '2324'),
    ('2024-25', '2425'),
    ('2025-26', '2526'),
    ('2026-27', '2627'),
)
LONDON = ZoneInfo('Europe/London')


def to_int(value):
    text = str(value or '').strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def to_float(value):
    text = str(value or '').strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_kickoff(date_str, time_str):
    """把 Football-Data 的英国日期与时间转为 (ISO日期, UTC时间戳)。"""
    raw_date = str(date_str or '').strip()
    if not raw_date:
        return None, None
    day = None
    for fmt in ('%d/%m/%Y', '%d/%m/%y'):
        try:
            day = datetime.strptime(raw_date, fmt).date()
            break
        except ValueError:
            continue
    if day is None:
        return None, None
    raw_time = str(time_str or '').strip()
    if not raw_time:
        return day.isoformat(), None
    try:
        hh, mm = raw_time.split(':')[:2]
        local_dt = datetime(day.year, day.month, day.day, int(hh), int(mm), tzinfo=LONDON)
        return day.isoformat(), local_dt.astimezone(timezone.utc).isoformat()
    except ValueError:
        return day.isoformat(), None


def fetch_csv(code, season_code, cache_max_age=600):
    """下载单个赛季 CSV，带重试并原子写入本地缓存；新鲜缓存直接复用，失败时回退已有缓存。"""
    cache = DB.parent / 'raw' / f'football_data_{code}_{season_code}.csv'
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache_max_age > 0 and cache.exists():
        age = time.time() - cache.stat().st_mtime
        if 0 <= age <= cache_max_age:
            try:
                with cache.open(encoding='utf-8-sig', newline='') as stream:
                    rows = list(csv.DictReader(stream))
                if rows and rows[0].get('Div') == code and 'FTHG' in rows[0]:
                    return rows, '复用近期缓存'
            except OSError:
                pass
    url = f'https://www.football-data.co.uk/mmz4281/{season_code}/{code}.csv'
    last_err = None
    for attempt in range(3):
        try:
            resp = thread_session_get(url, requests_mod=requests,
                                      headers={'User-Agent': 'Mozilla/5.0'}, timeout=(6, 25))
            resp.raise_for_status()
            rows = list(csv.DictReader(io.StringIO(resp.content.decode('utf-8-sig', errors='replace'))))
            if not rows or rows[0].get('Div') != code or 'FTHG' not in rows[0]:
                raise ValueError('CSV 缺少核心字段或 Div 不匹配')
            temp = cache.with_suffix('.tmp')
            temp.write_bytes(resp.content)
            temp.replace(cache)
            return rows, '网络刷新'
        except (requests.RequestException, ValueError) as exc:
            last_err = f'{type(exc).__name__}'
            if attempt < 2:
                time.sleep(1.5 * (attempt + 1))
    if cache.exists():
        with cache.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream)), f'本地缓存({last_err})'
    return [], f'失败({last_err})'


def ensure_table(conn):
    conn.execute('''CREATE TABLE IF NOT EXISTS fd_matches (
        match_id TEXT PRIMARY KEY,
        season TEXT NOT NULL,
        league TEXT NOT NULL,
        div_code TEXT NOT NULL,
        match_date TEXT NOT NULL,
        kickoff_utc TEXT,
        home_team TEXT NOT NULL,
        away_team TEXT NOT NULL,
        referee TEXT,
        fthg INTEGER, ftag INTEGER, hthg INTEGER, htag INTEGER,
        hs INTEGER, as_ INTEGER, hst INTEGER, ast INTEGER,
        hf INTEGER, af INTEGER, hc INTEGER, ac INTEGER,
        hy INTEGER, ay INTEGER, hr INTEGER, ar INTEGER,
        b365h REAL, b365d REAL, b365a REAL,
        b365ch REAL, b365cd REAL, b365ca REAL,
        psh REAL, psd REAL, psa REAL,
        psch REAL, pscd REAL, psca REAL,
        ahh REAL, b365ahh REAL, b365aha REAL,
        ahch REAL, b365cahh REAL, b365caha REAL,
        pcahh REAL, pcaha REAL,
        b365_o25 REAL, b365_u25 REAL, b365c_o25 REAL, b365c_u25 REAL,
        p_o25 REAL, p_u25 REAL, pc_o25 REAL, pc_u25 REAL,
        raw_json TEXT NOT NULL,
        fetched_at TEXT NOT NULL
    )''')


def main(current_only=False, cache_max_age=600, export_only=False, full=False):
    now = datetime.now(timezone.utc).isoformat()
    failures = []

    with connect(db_path=DB) as conn:
        ensure_table(conn)
        existing_by_season = {}
        if not export_only:
            for season_label, league in conn.execute('SELECT DISTINCT season, league FROM fd_matches'):
                existing_by_season.setdefault(season_label, set()).add(league)

    if not export_only:
        tasks = []
        skipped_past = 0
        for season_label, season_code in SEASONS:
            for league, code in LEAGUES.items():
                if (not full and season_label != SEASON_LABEL
                        and league in existing_by_season.get(season_label, ())):
                    skipped_past += 1
                    continue
                tasks.append((season_label, season_code, league, code))
        if skipped_past:
            print(f'历史赛季已入库，跳过 {skipped_past} 个历史联赛 CSV（如需强制重拉请加 --full）。', flush=True)

        def fetch_task(task):
            season_label, season_code, league, code = task
            rows, status = fetch_csv(code, season_code, cache_max_age=cache_max_age)
            return season_label, season_code, league, code, rows, status

        with ThreadPoolExecutor(max_workers=4) as pool:
            fetched = list(pool.map(fetch_task, tasks))

        for season_label, season_code, league, code, rows, status in fetched:
            if not rows:
                failures.append(f'{season_label} {league}({code}): {status}')
                print(f'[{season_label}] {league}({code}): {status}', flush=True)
                continue
            records = []
            for row in rows:
                if row.get('Div') != code or not row.get('FTHG') or not row.get('FTAG'):
                    continue
                match_date, kickoff_utc = parse_kickoff(row.get('Date'), row.get('Time'))
                home, away = (row.get('HomeTeam') or '').strip(), (row.get('AwayTeam') or '').strip()
                if not match_date or not home or not away:
                    continue
                match_id = f'FD-{season_code}-{code}:{match_date}:{home}:{away}'
                # 仅保留非空原始键值，避免 raw_json 混入 None 键（多余逗号列）
                clean_raw = {k: v for k, v in row.items() if k and v not in (None, '')}
                records.append((
                    match_id, season_label, league, code, match_date, kickoff_utc,
                    home, away, (row.get('Referee') or '').strip() or None,
                    to_int(row.get('FTHG')), to_int(row.get('FTAG')),
                    to_int(row.get('HTHG')), to_int(row.get('HTAG')),
                    to_int(row.get('HS')), to_int(row.get('AS')),
                    to_int(row.get('HST')), to_int(row.get('AST')),
                    to_int(row.get('HF')), to_int(row.get('AF')),
                    to_int(row.get('HC')), to_int(row.get('AC')),
                    to_int(row.get('HY')), to_int(row.get('AY')),
                    to_int(row.get('HR')), to_int(row.get('AR')),
                    to_float(row.get('B365H')), to_float(row.get('B365D')), to_float(row.get('B365A')),
                    to_float(row.get('B365CH')), to_float(row.get('B365CD')), to_float(row.get('B365CA')),
                    to_float(row.get('PSH')), to_float(row.get('PSD')), to_float(row.get('PSA')),
                    to_float(row.get('PSCH')), to_float(row.get('PSCD')), to_float(row.get('PSCA')),
                    to_float(row.get('AHh')), to_float(row.get('B365AHH')), to_float(row.get('B365AHA')),
                    to_float(row.get('AHCh')), to_float(row.get('B365CAHH')), to_float(row.get('B365CAHA')),
                    to_float(row.get('PCAHH')), to_float(row.get('PCAHA')),
                    to_float(row.get('B365>2.5')), to_float(row.get('B365<2.5')),
                    to_float(row.get('B365C>2.5')), to_float(row.get('B365C<2.5')),
                    to_float(row.get('P>2.5')), to_float(row.get('P<2.5')),
                    to_float(row.get('PC>2.5')), to_float(row.get('PC<2.5')),
                    json.dumps(clean_raw, ensure_ascii=False), now,
                ))
            # 逐联赛短事务 + 写锁重试，避免与后台 5Dollar 补库并发冲突
            with connect(db_path=DB) as conn:
                write_with_retry(
                    conn,
                    lambda recs=records: conn.executemany(
                        f'INSERT OR REPLACE INTO fd_matches VALUES ({",".join("?" * 55)})',
                        recs,
                    ),
                )
            print(f'[{season_label}] {league}({code}): 写入 {len(records)} 场 ({status})', flush=True)

    # 导出统一的历史全量基座 CSV
    with connect(db_path=DB) as conn:
        export_rows = []
        for r in conn.execute('SELECT * FROM fd_matches ORDER BY season, league, match_date, kickoff_utc, home_team'):
            export_rows.append({
                '比赛ID': r['match_id'], '赛季': r['season'], '联赛': r['league'], '代码': r['div_code'],
                '英国日期': r['match_date'], '开赛UTC': r['kickoff_utc'],
                '主队': r['home_team'], '客队': r['away_team'], '裁判': r['referee'],
                '主队全场进球': r['fthg'], '客队全场进球': r['ftag'],
                '主队半场进球': r['hthg'], '客队半场进球': r['htag'],
                '主队射门': r['hs'], '客队射门': r['as_'],
                '主队射正': r['hst'], '客队射正': r['ast'],
                '主队犯规': r['hf'], '客队犯规': r['af'],
                '主队全场角球': r['hc'], '客队全场角球': r['ac'],
                '主队黄牌': r['hy'], '客队黄牌': r['ay'],
                '主队红牌': r['hr'], '客队红牌': r['ar'],
                'B365开盘主胜': r['b365h'], 'B365开盘平': r['b365d'], 'B365开盘客胜': r['b365a'],
                'B365收盘主胜': r['b365ch'], 'B365收盘平': r['b365cd'], 'B365收盘客胜': r['b365ca'],
                'Pin收盘主胜': r['psch'], 'Pin收盘平': r['pscd'], 'Pin收盘客胜': r['psca'],
                # 亚盘与大小球双边赔率转为港式水位，胜平负保留欧赔
                '开盘主让球': r['ahh'], 'B365开盘主让赔': to_hk_odds(r['b365ahh']), 'B365开盘客受赔': to_hk_odds(r['b365aha']),
                '收盘主让球': r['ahch'], 'B365收盘主让赔': to_hk_odds(r['b365cahh']), 'B365收盘客受赔': to_hk_odds(r['b365caha']),
                'Pin收盘主让赔': to_hk_odds(r['pcahh']), 'Pin收盘客受赔': to_hk_odds(r['pcaha']),
                'B365开盘大2.5': to_hk_odds(r['b365_o25']), 'B365开盘小2.5': to_hk_odds(r['b365_u25']),
                'B365收盘大2.5': to_hk_odds(r['b365c_o25']), 'B365收盘小2.5': to_hk_odds(r['b365c_u25']),
                'Pin收盘大2.5': to_hk_odds(r['pc_o25']), 'Pin收盘小2.5': to_hk_odds(r['pc_u25']),
            })
        if export_rows:
            write_csv(Path('历史基座') / '01_FootballData历史赛果与盘口.csv', list(export_rows[0]), export_rows)
            print(f'已导出 output/历史基座/01_FootballData历史赛果与盘口.csv 共 {len(export_rows)} 场。')

    if failures:
        print('失败清单：', '; '.join(failures))
        return 1
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--current-only', action='store_true',
                        help='仅刷新当前赛季（已入库的历史赛季自动跳过，缺失联赛自动补拉）')
    parser.add_argument('--full', action='store_true',
                        help='强制全量重拉全部 5 个赛季（不跳过已入库的历史赛季）')
    parser.add_argument('--no-cache-reuse', action='store_true',
                        help='忽略 10 分钟内本地缓存强制重新下载')
    parser.add_argument('--export-only', action='store_true',
                        help='仅从本地 fd_matches 重导 CSV，不拉取网络')
    args = parser.parse_args()
    raise SystemExit(main(current_only=args.current_only,
                          cache_max_age=0 if args.no_cache_reuse else 600,
                          export_only=args.export_only,
                          full=args.full))

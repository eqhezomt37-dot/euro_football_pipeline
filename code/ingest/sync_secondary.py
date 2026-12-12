"""同步 2026–27 五国次级联赛与荷甲赛果和可用的 Bet365 收盘线。"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import csv
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

from core.common import (APIError, Client, DB, FIVEDOLLAR_LEAGUES, OUT, SEASON_5D,
                    SEASON_CODE, SEASON_LABEL, SEASON_START_YEAR, connect, get_nested,
                    fivedollar_min_interval, load_keys, normalize_list_odds_payload,
                    save_fixture, save_odds,
                    thread_session_get, write_csv)
from core.settlement import market_row, theoretical_team_lines
from core.team_lookup import load_team_names, resolve_team

# Football-Data 覆盖英冠/西乙/意乙/法乙及荷甲（N1）；目录沿用 output/次级联赛/ 保持下游路径兼容
PUBLIC = {'英冠': 'E1', '西乙': 'SP2', '意乙': 'I2', '法乙': 'F2', '荷甲': 'N1'}
GERMAN = FIVEDOLLAR_LEAGUES['德乙']
SEASON = SEASON_5D


def public_rows(league, code):
    cache = DB.parent / 'raw' / f'football_data_{code}_{SEASON_CODE}.csv'
    london = ZoneInfo('Europe/London')
    try:
        response = thread_session_get(f'https://www.football-data.co.uk/mmz4281/{SEASON_CODE}/{code}.csv',
                                      requests_mod=requests, timeout=(5, 25))
        response.raise_for_status()
        rows = list(csv.DictReader(io.StringIO(response.content.decode('utf-8-sig'))))
        if not rows or not {'Div', 'Time', 'FTHG', 'HC', 'HY', 'AHCh'} <= rows[0].keys() or rows[0]['Div'] != code:
            raise ValueError('赛季 CSV 缺少必要字段')
        temp = cache.with_suffix('.tmp')
        temp.write_bytes(response.content)
        temp.replace(cache)
    except (requests.RequestException, ValueError) as exc:
        print(f'{league} Football-Data 刷新失败（{type(exc).__name__}），使用已有赛季缓存。')
        if not cache.exists():
            return
        with cache.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
    for row in rows:
        if not row.get('FTHG') or not row.get('FTAG') or row.get('Div') != code:
            continue
        start = datetime.strptime(row['Date'] + ' ' + row['Time'], '%d/%m/%Y %H:%M').replace(tzinfo=london)
        if not date(SEASON_START_YEAR, 7, 1) <= start.date() < date(SEASON_START_YEAR + 1, 7, 1):
            continue
        base = {'比赛ID': f"FD-{code}:{row['HomeTeam']}:{row['AwayTeam']}",
                '联赛': league, '赛季': SEASON_LABEL, '开赛UTC': start.astimezone(timezone.utc).isoformat(),
                '主队': row['HomeTeam'], '客队': row['AwayTeam'], '数据来源': 'Football-Data'}
        # 固定 2.5 总进球盘口必须有双边收盘赔率，不能用进球结果倒推出盘口。
        odds = {}
        if row.get('B365CAHH') and row.get('B365CAHA') and row.get('AHCh'):
            odds['asian_handicap'] = {'closing': row['AHCh']}
        if row.get('B365C>2.5') and row.get('B365C<2.5'):
            odds['goal_line'] = {'closing': '2.5'}
        result = {**base, '裁判': row.get('Referee')}
        for label, short in (('主队', 'H'), ('客队', 'A')):
            for field, column in (('全场进球', 'FT'+short+'G'), ('半场进球', 'HT'+short+'G'),
                                  ('全场角球', short+'C'), ('黄牌', short+'Y'), ('红牌', short+'R')):
                result[label + field] = row.get(column)
            result[label + '半场角球'] = None
        yield market_row(base, odds), result


def german_rows(conn):
    # 免费套餐限制请求频率。按倒序分页拉取已完赛赛果，遇整页均已入库且完赛即早停，再补盘口。
    key = os.getenv('FIVEDOLLAR_API_KEY')
    if key:
        client = Client(key, min_interval=fivedollar_min_interval(), retry_429=True)
        list_include = 'stats,odds'
        odds_batch_hits = 0
        try:
            cached_ids = {
                row[0] for row in conn.execute(
                    "SELECT fixture_id FROM fixtures WHERE league_id=? AND season=? AND status='finished'",
                    (GERMAN, SEASON),
                )
            }
            for page in range(1, 16):
                params = dict(season=SEASON, status='finished', order='desc', per_page=50, page=page)
                try:
                    response = client.get(f'/leagues/{GERMAN}/fixtures', **params, include=list_include)
                except APIError as exc:
                    if list_include == 'stats,odds' and any(code in str(exc) for code in ('HTTP 400:', 'HTTP 403:', 'HTTP 422:')):
                        list_include = 'stats'
                        print('德乙列表不支持 stats,odds，降级为 include=stats。')
                        response = client.get(f'/leagues/{GERMAN}/fixtures', **params, include=list_include)
                    else:
                        raise
                rows = response.get('data') or []
                page_ids = set()
                with conn:
                    for match in rows:
                        mid = match.get('id')
                        if mid is not None:
                            save_fixture(conn, match, SEASON)
                            list_odds = normalize_list_odds_payload(match)
                            has_odds = conn.execute('SELECT 1 FROM fixture_odds WHERE fixture_id=?', (mid,)).fetchone()
                            if list_odds and str(get_nested(list_odds, 'data', 'fixture_id')) == str(mid):
                                if not has_odds:
                                    save_odds(conn, mid, list_odds)
                                    odds_batch_hits += 1
                            page_ids.add(mid)
                has_more = bool((response.get('pagination') or {}).get('has_more'))
                # 整页场次均已存在于本地已完赛 fixtures 时，说明更早场次已全部入库，早停翻页
                if not rows or (page_ids and page_ids <= cached_ids) or not has_more:
                    break
                cached_ids.update(page_ids)
            pending = conn.execute('''SELECT f.fixture_id FROM fixtures f LEFT JOIN fixture_odds o
                ON f.fixture_id=o.fixture_id WHERE f.league_id=? AND f.season=? AND o.fixture_id IS NULL
                ORDER BY f.kickoff_utc DESC LIMIT 50''', (GERMAN, SEASON)).fetchall()
            print(f'德乙赔率列表批量命中 {odds_batch_hits} 场、待逐场回退 {len(pending)} 场。')
            for (mid,) in pending:
                payload = client.get(f'/fixtures/{mid}/odds')
                if str(get_nested(payload, 'data', 'fixture_id')) != str(mid):
                    print(f'德乙比赛 {mid} 赔率响应未通过比赛 ID 核对。')
                    continue
                with conn:
                    save_odds(conn, mid, payload)
        except APIError as exc:
            print(f'德乙 5Dollar 同步中断，继续使用已保存数据（{type(exc).__name__}）。')
    for raw, odds_json in conn.execute('''SELECT f.raw_json,o.bet365_json FROM fixtures f
            LEFT JOIN fixture_odds o ON f.fixture_id=o.fixture_id
            WHERE f.league_id=? AND f.season=? AND f.status='finished' ORDER BY f.kickoff_utc''',
                                       (GERMAN, SEASON)):
        match = json.loads(raw)
        # 单场接口的 closing 为含赔率的对象，复用历史分析需要的盘口数值。
        odds = {market: {'closing': get_nested(entry, 'closing', 'line')}
                for market, entry in json.loads(odds_json or '{}').items()}
        base = {'比赛ID': f"5Dollar-{match['id']}", '联赛': '德乙', '赛季': SEASON_LABEL,
                '开赛UTC': match['kickoff_utc'], '主队': match['teams']['home']['name'],
                '客队': match['teams']['away']['name'], '数据来源': '5Dollar'}
        result = {**base, '裁判': None}
        for side, label in (('home', '主队'), ('away', '客队')):
            for field, group, part in (('全场进球', 'goals', side), ('半场进球', 'goals', 'half_'+side),
                                       ('全场角球', 'corners', side), ('半场角球', 'corners', 'half_'+side)):
                result[label + field] = get_nested(match, group, part)
            result[label + '黄牌'] = get_nested(match, 'cards', side, 'yellow')
            result[label + '红牌'] = get_nested(match, 'cards', side, 'red')
        yield market_row(base, odds), result


def main():
    load_keys()
    with ThreadPoolExecutor(max_workers=len(PUBLIC)) as pool:
        public_batches = list(pool.map(lambda item: list(public_rows(*item)), PUBLIC.items()))
    paired = [row for batch in public_batches for row in batch]
    with connect() as conn:
        paired.extend(german_rows(conn))
    if not paired:
        raise SystemExit('未取得次级联赛赛果。')
    markets, results = zip(*paired)
    # 保留此前人工补齐的角球、牌数盘，避免刷新赛果时抹掉历史数据。
    market_file = OUT / '次级联赛' / '01_盘口.csv'
    if market_file.exists():
        with market_file.open(encoding='utf-8-sig', newline='') as stream:
            old = {row['比赛ID']: row for row in csv.DictReader(stream)}
        for row in markets:
            previous = old.get(row['比赛ID'], {})
            for column in ('主让角', '全场角大小', '半场角大小', '主让牌', '全场牌大小'):
                if row.get(column) in (None, '') and previous.get(column) not in (None, ''):
                    row[column] = previous[column]
            for kind, total, handicap in (('角', '全场角大小', '主让角'), ('牌', '全场牌大小', '主让牌')):
                total_line = row.get(total)
                handicap_line = row.get(handicap)
                home, away = theoretical_team_lines(
                    None if total_line == '' else total_line,
                    None if handicap_line == '' else handicap_line, quarter=True)
                row[f'主队{kind}大小*'], row[f'客队{kind}大小*'] = home, away
            if row.get('主让角') not in (None, ''):
                row['半场主让角*'] = Decimal(str(row['主让角'])) / 2
                half_total = row.get('半场角大小')
                home, away = theoretical_team_lines(
                    None if half_total == '' else half_total, row['半场主让角*'], quarter=True)
                row['半场主队角大小*'], row['半场客队角大小*'] = home, away
    team_names = load_team_names()
    for rows in (markets, results):
        for row in rows:
            # 名称未唯一确认时留空，不依据相似拼写猜测球队。
            row['主队球队ID'] = resolve_team(team_names, row['联赛'], row['主队'])
            row['客队球队ID'] = resolve_team(team_names, row['联赛'], row['客队'])
    for filename, rows in (('01_盘口.csv', markets), ('02_比赛数据.csv', results)):
        write_csv(Path('次级联赛') / filename, list(rows[0]), rows)
    for league in (*PUBLIC, '德乙'):
        rows = [row for row in markets if row['联赛'] == league]
        print(f'{league} 比赛 {len(rows)} 场，进球总盘 {sum(r["全场球大小"] is not None for r in rows)}，'
              f'角球总盘 {sum(r["全场角大小"] is not None for r in rows)}，牌数总盘 {sum(r["全场牌大小"] is not None for r in rows)}。')
    return int({row['联赛'] for row in results} != {*PUBLIC, '德乙'})


if __name__ == '__main__':
    raise SystemExit(main())

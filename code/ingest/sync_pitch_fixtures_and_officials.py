"""缓存欧战、五大联赛与次级/荷甲的 PitchAPI 赛程、裁判及完赛临场主帅。"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

from core.common import (DB, SEASON_LABEL, SEASON_PITCH, connect, ensure_context_raw, load_keys,
                         should_seal_missing, thread_session_get, write_csv, write_with_retry)
from core.pitch_data import LEAGUES as BIG5_LEAGUES, pitch_get
from core.team_lookup import display_team, load_display_names

SEASON = SEASON_PITCH
COMPETITIONS = {'欧冠': 'l_0bfbkO', '欧联': 'l_38d9HA', '欧协联': 'l_2WZ2tt'}
SECONDARY = {'英冠': 'l_4DWyTT', '西乙': 'l_3kyHLd', '意乙': 'l_0jy5yE',
             '德乙': 'l_3hvsne', '法乙': 'l_0275VP', '荷甲': 'l_4H43wr', '葡超': 'l_4QexZg'}


def all_leagues():
    """运行时合并五大联赛与次级/荷甲字典，便于单测和按需覆盖。"""
    return {**BIG5_LEAGUES, **SECONDARY}


def load_big5_cached_refs(conn):
    """复用 pitch_raw 已缓存的五大联赛完赛裁判，避免重复请求。"""
    result = {}
    has_table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pitch_raw'"
    ).fetchone()
    if not has_table:
        return result
    for pitch_id, raw, stamp in conn.execute(
            "SELECT pitch_id,payload,fetched_at FROM pitch_raw WHERE kind='fixture'"):
        referee = ((json.loads(raw).get('raw') or {}).get('data') or {}).get('referee')
        if referee:
            result[pitch_id] = (referee, stamp)
    return result


def export_fixtures(conn):
    names = load_display_names()
    refs = {(name, mid): (json.loads(raw), stamp) for name, mid, raw, stamp in conn.execute(
        "SELECT competition,match_id,payload,fetched_at FROM context_raw "
        "WHERE source='PitchAPI' AND season=? AND kind='referee'", (SEASON,))}
    big5_refs = load_big5_cached_refs(conn)
    leagues = all_leagues()
    groups = {'欧战赛程.csv': [], '次级联赛裁判.csv': [], '五大联赛裁判.csv': []}
    for name, mid, raw in conn.execute(
            "SELECT competition,match_id,payload FROM context_raw "
            "WHERE source='PitchAPI' AND season=? AND kind='fixture' ORDER BY competition,match_id", (SEASON,)):
        if name not in COMPETITIONS and name not in leagues:
            continue
        match = json.loads(raw)
        ref, stamp = refs.get((name, mid), ({}, None))
        referee = ref.get('referee')
        if not referee and name in BIG5_LEAGUES and mid in big5_refs:
            referee, stamp = big5_refs[mid]
        if name in COMPETITIONS:
            group = '欧战赛程.csv'
        elif name in BIG5_LEAGUES:
            group = '五大联赛裁判.csv'
        else:
            group = '次级联赛裁判.csv'
        groups[group].append({'赛事': name, '赛季': SEASON_LABEL, 'PitchAPI比赛ID': mid,
                              '开赛UTC': match.get('time_utc'), '比赛状态': match.get('status'),
                              '主队': display_team(names, 'PitchAPI', (match.get('home_team') or {}).get('id'), name, (match.get('home_team') or {}).get('name')),
                              '客队': display_team(names, 'PitchAPI', (match.get('away_team') or {}).get('id'), name, (match.get('away_team') or {}).get('name')),
                              '主队进球': match.get('score_home'), '客队进球': match.get('score_away'),
                              '裁判': referee, '裁判来源': 'PitchAPI' if referee else None,
                              '裁判采集UTC': stamp if referee else None})
    for filename, rows in groups.items():
        if rows:
            write_csv(Path('赛程与阵容') / filename, list(rows[0]), rows)
        for name in dict.fromkeys(row['赛事'] for row in rows):
            matches = [row for row in rows if row['赛事'] == name]
            finished = [row for row in matches if row['比赛状态'] == 'finished']
            upcoming_refs = sum(bool(r['裁判']) for r in matches if r['比赛状态'] != 'finished')
            print(f'{name} 已导出 {len(matches)} 场赛程，完赛裁判 {sum(bool(r["裁判"]) for r in finished)}/{len(finished)}，未来裁判 {upcoming_refs}。')


def main(full=False):
    load_keys()
    key = os.environ.get('PITCHAPI_KEY')
    if not key:
        raise SystemExit('缺少 PITCHAPI_KEY。')

    def session_get(url, **kwargs):
        return thread_session_get(url, requests_mod=requests, **kwargs)

    def get(path, params=None):
        payload, _ = pitch_get(path, key, params=params, timeout=(5, 15), getter=session_get)
        return payload['data'] if payload else None

    with connect(db_path=DB) as conn:
        write_with_retry(conn, lambda: ensure_context_raw(conn))
        cached = {(r[0], r[1], r[2]) for r in conn.execute(
            "SELECT competition,match_id,kind FROM context_raw WHERE source='PitchAPI' AND season=?", (SEASON,))}
        refs = {(name, mid): (json.loads(raw), datetime.fromisoformat(stamp).timestamp())
                for name, mid, raw, stamp in conn.execute(
                    "SELECT competition,match_id,payload,fetched_at FROM context_raw "
                    "WHERE source='PitchAPI' AND season=? AND kind='referee'", (SEASON,))}
        leagues = all_leagues()
        big5_refs = load_big5_cached_refs(conn)
        has_pr = bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pitch_raw'").fetchone())
        pr_cached = (
            {(r[0], r[1]) for r in conn.execute("SELECT pitch_id, kind FROM pitch_raw WHERE kind IN ('stats','advanced')")}
            if has_pr else set()
        )
        jobs, failures = [], []
        sealed = 0
        now = datetime.now(timezone.utc)
        now_ts = now.timestamp()
        targets = list({**COMPETITIONS, **leagues}.items())

        def fetch_schedule(item):
            name, league_id = item
            return name, get(f'/leagues/{league_id}/matches', {'season': SEASON, 'status': 'all'})

        with ThreadPoolExecutor(max_workers=6) as pool:
            schedule_results = list(pool.map(fetch_schedule, targets))

        for name, data in schedule_results:
            if data is None or not isinstance(data.get('matches'), list):
                failures.append((name, '赛程查询失败'))
                continue
            matches = [match for match in data['matches'] if match.get('id') and match.get('time_utc')]
            # 原始比赛数据随重跑更新，阵容、事件与临场主帅已成功缓存的无需重复下载。
            rows_to_save = [
                ('PitchAPI', name, SEASON, match['id'], 'fixture', json.dumps(match, ensure_ascii=False), now.isoformat())
                for match in matches
            ]
            write_with_retry(
                conn,
                lambda rows=rows_to_save: conn.executemany(
                    'INSERT OR REPLACE INTO context_raw VALUES (?,?,?,?,?,?,?)', rows
                ),
            )
            for match in matches:
                mid = match['id']
                finished = match.get('status') == 'finished'
                if finished and name in COMPETITIONS:
                    for kind in ('lineups', 'events'):
                        if (name, mid, kind) not in cached:
                            jobs.append((name, match, kind))
                # 11 个联赛完赛比赛增量提取精简的临场主帅与阵型，存为 kind='coach' 避免干扰欧战球员分钟导出。
                if finished and name in leagues and (name, mid, 'coach') not in cached:
                    jobs.append((name, match, 'coach'))
                # 五大联赛完赛同步补齐 stats/advanced（xG/PPDA 等），防止线上 luck_overperf / xg_edge_all 静默滞后。
                if finished and name in BIG5_LEAGUES:
                    for kind in ('stats', 'advanced'):
                        if (name, mid, kind) not in cached and (mid, kind) not in pr_cached:
                            jobs.append((name, match, kind))
                previous, stamp = refs.get((name, mid), ({}, 0))
                starts_dt = datetime.fromisoformat(match['time_utc'].replace('Z', '+00:00'))
                starts_ts = starts_dt.timestamp()
                since_now = starts_ts - now_ts
                # 已确认的完赛裁判复用缓存（五大联赛优先复用 pitch_raw），未来一周的指派仍可能变更。
                already_has_ref = bool(previous.get('referee') and previous.get('finished')) or (
                    name in BIG5_LEAGUES and mid in big5_refs
                )
                need_final = finished and not already_has_ref
                if need_final:
                    if not full and should_seal_missing(
                        starts_ts, stamp, now_ts, checked_after_finish=bool(previous.get('finished'))
                    ):
                        sealed += 1
                    elif full or not previous.get('finished') or stamp < now_ts - 7 * 86400:
                        jobs.append((name, match, 'referee'))
                elif not finished and 0 <= since_now <= 7 * 86400:
                    jobs.append((name, match, 'referee'))
            print(f'{name}同步赛程 {len(matches)} 场。', flush=True)
        print(f'PitchAPI 待拉取详情 {len(jobs)} 项（已封存跳过无裁判旧场 {sealed} 场，模式={"全量" if full else "增量"}）。', flush=True)

        def fetch(job):
            name, match, kind = job
            match_id = match['id']
            if kind == 'referee':
                data = get(f'/matches/{match_id}')
                if (data is None or data.get('id') != match_id
                        or any((data.get(side) or {}).get('id') != (match.get(side) or {}).get('id')
                               for side in ('home_team', 'away_team'))):
                    return name, match_id, kind, None
                return name, match_id, kind, {'referee': data.get('referee'),
                                               'finished': match.get('status') == 'finished'}
            if kind == 'coach':
                data = get(f'/matches/{match_id}/lineups')
                if data is None or data.get('match_id') != match_id:
                    return name, match_id, kind, None
                if any((data.get(side + '_team') or {}).get('id') != (match.get(side + '_team') or {}).get('id')
                       for side in ('home', 'away')):
                    return name, match_id, kind, None
                compact = {
                    'match_id': match_id,
                    'home_team': data.get('home_team'),
                    'away_team': data.get('away_team'),
                    'home': {
                        'coach': (data.get('home') or {}).get('coach'),
                        'formation': (data.get('home') or {}).get('formation'),
                        'confirmed': (data.get('home') or {}).get('confirmed'),
                    },
                    'away': {
                        'coach': (data.get('away') or {}).get('coach'),
                        'formation': (data.get('away') or {}).get('formation'),
                        'confirmed': (data.get('away') or {}).get('confirmed'),
                    },
                }
                return name, match_id, kind, compact
            if kind in ('stats', 'advanced'):
                payload, _ = pitch_get(f'/matches/{match_id}/{kind}', key, timeout=(5, 15), getter=session_get)
                if not payload or not isinstance(payload.get('data'), dict) or payload['data'].get('match_id') != match_id:
                    return name, match_id, kind, None
                return name, match_id, kind, {'home_id': (match.get('home_team') or {}).get('id'), 'raw': payload}
            data = get(f'/matches/{match_id}/{kind}')
            if data is None or data.get('match_id') != match_id:
                return name, match_id, kind, None
            if kind == 'lineups':
                if not all(isinstance((data.get(side) or {}).get('starters'), list)
                           and (data.get(side) or {}).get('starters') for side in ('home', 'away')):
                    return name, match_id, kind, None
            elif not isinstance(data.get('events'), list):
                return name, match_id, kind, None
            return name, match_id, kind, data

        saved = 0
        with ThreadPoolExecutor(max_workers=6) as pool:
            for idx, (name, match_id, kind, data) in enumerate(pool.map(fetch, jobs), 1):
                if data is None:
                    failures.append((name, match_id, kind))
                    continue
                if kind == 'referee' and not data['referee'] and refs.get((name, match_id), ({}, 0))[0].get('referee'):
                    continue
                payload_str = json.dumps(data, ensure_ascii=False)
                fetched_at = datetime.now(timezone.utc).isoformat()
                # 每条响应独立短事务提交，避免长事务占用写锁阻塞同波次其他进程
                write_with_retry(
                    conn,
                    lambda n=name, mid=match_id, k=kind, p=payload_str, ts=fetched_at: conn.execute(
                        'INSERT OR REPLACE INTO context_raw VALUES (?,?,?,?,?,?,?)',
                        ('PitchAPI', n, SEASON, mid, k, p, ts),
                    ),
                )
                saved += 1
                if idx % 50 == 0:
                    print(f'  PitchAPI 详情进度 {idx}/{len(jobs)}（已存 {saved}，失败 {len(failures)}）', flush=True)
        print(f'新增原始响应 {saved}/{len(jobs)}，失败 {len(failures)}。', flush=True)
        for failure in failures[:30]:
            print('未取得', *failure, flush=True)
        if len(failures) > 30:
            print(f'（其余 {len(failures) - 30} 条失败已省略）', flush=True)
        export_fixtures(conn)
    return int(bool(failures))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='忽略 14 天封存并全量复查完赛缺失裁判')
    raise SystemExit(main(full=parser.parse_args().full))

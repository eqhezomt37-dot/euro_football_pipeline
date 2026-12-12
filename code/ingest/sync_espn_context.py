"""增量缓存 ESPN 国内杯赛、五国次级联赛和国家队赛程及赛后详情。"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import argparse
import csv
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests
from core.common import (SEASON_LABEL, connect, ensure_context_raw, season_months,
                         should_seal_missing, thread_session_get, write_with_retry)
from core.team_lookup import display_team, load_display_names

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / 'data' / 'europe_football.sqlite3'
SEASON = SEASON_LABEL
FIFA_WINDOWS_PATH = ROOT / 'data' / 'reference' / 'FIFA国际比赛日窗口.csv'
# 12 联赛俱乐部 ESPN slug，供 --history-fifa 回填历史赛季窗口前俱乐部名单使用（永久排除荷乙）
HISTORY_CLUB_LEAGUES = {
    '英超': 'eng.1', '西甲': 'esp.1', '意甲': 'ita.1', '德甲': 'ger.1', '法甲': 'fra.1',
    '英冠': 'eng.2', '西乙': 'esp.2', '意乙': 'ita.2', '德乙': 'ger.2', '法乙': 'fra.2',
    '荷甲': 'ned.1', '葡超': 'por.1',
}
COMPETITIONS = {
    '欧冠': 'uefa.champions', '欧联': 'uefa.europa', '欧协联': 'uefa.europa.conf',
    '英格兰足总杯': 'eng.fa', '英格兰联赛杯': 'eng.league_cup',
    '国王杯': 'esp.copa_del_rey', '意大利杯': 'ita.coppa_italia',
    '德国杯': 'ger.dfb_pokal', '法国杯': 'fra.coupe_de_france',
    '英冠': 'eng.2', '西乙': 'esp.2', '意乙': 'ita.2',
    '德乙': 'ger.2', '法乙': 'fra.2', '荷甲': 'ned.1', '葡超': 'por.1',
    '欧国联': 'uefa.nations',
    '欧洲区世预赛': 'fifa.worldq.uefa',
    '国际友谊赛': 'fifa.friendly',
    '非洲杯预选赛': 'caf.nations_qual',
    '中北美欧国联': 'concacaf.nations.league',
}
# 历史/全大洲国际赛事字典（含洲际杯赛，配合 --no-window-filter 可全季回填不截断夏季大赛）
INTL_COMPETITIONS = {
    '欧国联': 'uefa.nations',
    '欧洲杯': 'uefa.euro',
    '欧洲杯预选赛': 'uefa.euroq',
    '美洲杯': 'conmebol.america',
    '非洲杯': 'caf.nations',
    '亚洲杯': 'afc.cup',
    '欧洲区世预赛': 'fifa.worldq.uefa',
    '南美世预赛': 'fifa.worldq.conmebol',
    '非洲世预赛': 'fifa.worldq.caf',
    '亚洲世预赛': 'fifa.worldq.afc',
    '中北美世预赛': 'fifa.worldq.concacaf',
    '国际友谊赛': 'fifa.friendly',
    '非洲杯预选赛': 'caf.nations_qual',
    '中北美欧国联': 'concacaf.nations.league',
    '世界杯': 'fifa.world',
}
BASE = 'https://site.api.espn.com/apis/site/v2/sports/soccer/'


def take_fields(data, fields):
    return {field: data[field] for field in fields if field in data}


def referee_name(data):
    officials = (data.get('gameInfo') or {}).get('officials') or []
    return next((official.get('displayName') or official.get('fullName')
                 for official in officials if str((official.get('position') or {}).get('name')).lower() == 'referee'
                 and (official.get('displayName') or official.get('fullName'))), None)


def compact_event(event):
    # 赛程导出保留基本状态、两队 ID/比分（含加时/点球）以及 ESPN 赔率，供杯赛负荷与后续预测使用。
    competitions = []
    for item in event.get('competitions') or []:
        comp = {**take_fields(item, ('name', 'odds'))}
        competitors = []
        for c in item.get('competitors') or []:
            c_out = take_fields(c, ('id', 'homeAway', 'winner', 'score', 'shootoutScore'))
            team = c.get('team')
            if isinstance(team, dict):
                c_out['team'] = take_fields(team, ('id', 'displayName', 'abbreviation'))
            competitors.append(c_out)
        if competitors:
            comp['competitors'] = competitors
        if comp:
            competitions.append(comp)
    status = (event.get('status') or {}).get('type') or {}
    result = {**take_fields(event, ('id', 'date', 'name', 'odds', 'pickcenter')),
              'status': {'type': take_fields(status, ('name', 'completed', 'detail', 'shortDetail'))}}
    if competitions:
        result['competitions'] = competitions
    return result


def compact_summary(summary):
    # 名单导出只用球员身份、首发/替补和换人分钟；赔率保留原字段。
    rosters = []
    for group in summary.get('rosters') or []:
        roster = []
        for player in group.get('roster') or []:
            roster.append({**take_fields(player, ('starter', 'subbedIn', 'subbedOut')),
                           'athlete': take_fields(player.get('athlete') or {}, ('id', 'displayName'))})
        rosters.append({'team': take_fields(group.get('team') or {}, ('id', 'displayName')),
                        'roster': roster})
    changes = []
    for change in summary.get('keyEvents') or []:
        if (change.get('type') or {}).get('type') != 'substitution':
            continue
        changes.append({'type': take_fields(change.get('type') or {}, ('type',)),
                        'team': take_fields(change.get('team') or {}, ('id',)),
                        'clock': take_fields(change.get('clock') or {}, ('displayValue',)),
                        'participants': [{'athlete': take_fields((item.get('athlete') or {}), ('id',))}
                                         for item in (change.get('participants') or [])[:2]]})
    return {**take_fields(summary, ('odds', 'pickcenter')),
            'rosters': rosters, 'keyEvents': changes}


def export_context(conn):
    names = load_display_names()
    # 已缓存赛程全部导出；没有名单的比赛仍保留，避免被误认为没有比赛。
    summaries = {(competition, mid): json.loads(raw) for competition, mid, raw in conn.execute(
        "SELECT competition,match_id,payload FROM context_raw WHERE source='ESPN' AND season=? AND kind='summary'", (SEASON,))}
    refs = {(competition, mid): (json.loads(raw), fetched) for competition, mid, raw, fetched in conn.execute(
        "SELECT competition,match_id,payload,fetched_at FROM context_raw WHERE source='ESPN' AND season=? AND kind='referee'",
        (SEASON,))}
    matches, players = [], []
    for name, mid, raw in conn.execute(
            "SELECT competition,match_id,payload FROM context_raw WHERE source='ESPN' AND season=? AND kind='fixture' ORDER BY competition,match_id", (SEASON,)):
        event = json.loads(raw)
        summary = summaries.get((name, mid))
        completed = (event.get('status') or {}).get('type', {}).get('completed', False)
        ref, fetched = refs.get((name, mid), ({}, None))
        referee = ref.get('referee')
        fixture = event.get('name') or ''
        # ESPN 赛程文本按客队 at 主队排列，无法拆分时保留来源原文。
        if ' at ' in fixture:
            away, home = fixture.split(' at ', 1)
            fixture = f"{display_team(names, 'ESPN', '', name, away)} at {display_team(names, 'ESPN', '', name, home)}"
        elif ' vs ' in fixture:
            home, away = fixture.split(' vs ', 1)
            fixture = f"{display_team(names, 'ESPN', '', name, home)} vs {display_team(names, 'ESPN', '', name, away)}"
        matches.append({'赛事': name, '赛季': SEASON, '比赛ID': mid, '开赛UTC': event.get('date'),
                        '对阵': fixture, '比赛状态': (event.get('status') or {}).get('type', {}).get('name'),
                        '裁判': referee, '裁判来源': 'ESPN' if referee else None,
                        '裁判采集UTC': fetched if referee else None,
                        '名单状态': '已取得' if summary else '赛后待取' if completed else '未开赛'})
        if not summary:
            continue
        changes = {}
        for change in summary.get('keyEvents') or []:
            if (change.get('type') or {}).get('type') != 'substitution':
                continue
            participants = change.get('participants') or []
            if len(participants) < 2:
                continue
            minute = (change.get('clock') or {}).get('displayValue')
            team_id = str((change.get('team') or {}).get('id') or '')
            for item, direction in zip(participants[:2], ('换入时间', '换下时间')):
                player_id = str((item.get('athlete') or {}).get('id') or '')
                if team_id and player_id:
                    changes.setdefault((team_id, player_id), {})[direction] = minute
        for group in summary.get('rosters') or []:
            team = group.get('team') or {}
            team_id = str(team.get('id') or '')
            for player in group.get('roster') or []:
                athlete = player.get('athlete') or {}
                player_id = str(athlete.get('id') or '')
                row = {'赛事': name, '赛季': SEASON, '比赛ID': mid, '开赛UTC': event.get('date'),
                       '球队ID': team_id, '球队': display_team(names, 'ESPN', team_id, name, team.get('displayName')), '球员ID': player_id,
                       '球员原名': athlete.get('displayName'), '是否首发': player.get('starter'),
                       '是否换入': player.get('subbedIn'), '是否换下': player.get('subbedOut'),
                       '换入时间': None, '换下时间': None}
                row.update(changes.get((team_id, player_id), {}))
                players.append(row)
    output = ROOT / 'output' / '赛程与阵容'
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows, fields in (
        ('01_ESPN赛程.csv', matches,
         ['赛事', '赛季', '比赛ID', '开赛UTC', '对阵', '比赛状态', '裁判', '裁判来源', '裁判采集UTC', '名单状态']),
        ('02_ESPN球员名单.csv', players, ['赛事', '赛季', '比赛ID', '开赛UTC', '球队ID', '球队',
                                             '球员ID', '球员原名', '是否首发', '是否换入', '是否换下',
                                             '换入时间', '换下时间'])):
        if rows:
            fields = list(rows[0])
        # 使用临时文件替换，避免中断时留下半张表。
        path = output / filename
        temp = path.with_suffix('.csv.tmp')
        with temp.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)
    print(f'导出赛程 {len(matches)} 场、球员名单 {len(players)} 条。', flush=True)
    for league in COMPETITIONS:
        rows = [row for row in matches if row['赛事'] == league]
        if rows:
            print(f'{league} ESPN 裁判 {sum(bool(row["裁判"]) for row in rows)}/{len(rows)} 场。')


def main(full=False, seasons=None, comps=None, no_window_filter=False):
    # 日常只刷上月、本月及未来 2 个月赛程，冷启动赛事、历史赛季或 --full 才扫全季 12 个月。
    target_seasons = (
        [s.strip() for s in seasons.split(',') if s.strip()] if isinstance(seasons, str)
        else (list(seasons) if seasons else [SEASON])
    )
    available_comps = {**COMPETITIONS, **HISTORY_CLUB_LEAGUES, **INTL_COMPETITIONS}
    if comps:
        wanted = [c.strip() for c in comps.split(',') if c.strip()] if isinstance(comps, str) else list(comps)
        unknown = [c for c in wanted if c not in available_comps]
        if unknown:
            print(f'未知赛事过滤项: {", ".join(unknown)}', flush=True)
            return 1
        active_comps = {c: available_comps[c] for c in wanted}
    else:
        active_comps = COMPETITIONS

    now_dt = datetime.now(timezone.utc)
    failures, missing = [], []
    with connect(db_path=DB) as conn:
        write_with_retry(conn, lambda: ensure_context_raw(conn))
        retry_after = now_dt.timestamp() - 7 * 86400

        def get(url, params):
            # 线程本地 Session 复用长连接，临时网络故障重试，避免一次失败漏掉整个月的赛程。
            for attempt in range(3):
                try:
                    response = thread_session_get(url, requests_mod=requests, params=params, timeout=(5, 25))
                    response.raise_for_status()
                    return response.json()
                except (requests.RequestException, ValueError):
                    if attempt < 2:
                        time.sleep(attempt + 1)
            return None

        for season_label in target_seasons:
            start_year = int(season_label.split('-')[0])
            is_current_season = (season_label == SEASON)
            all_months = season_months(start_year, now_dt=now_dt, full=True)
            recent_months = season_months(start_year, now_dt=now_dt, back_months=1, forward_months=2, full=False)

            existing_comps = {
                r[0] for r in conn.execute(
                    "SELECT DISTINCT competition FROM context_raw WHERE source='ESPN' AND season=? AND kind='fixture'",
                    (season_label,),
                )
            }
            has_summary = set()
            summary_missing = {}
            for competition, match_id, kind, fetched_at in conn.execute(
                    "SELECT competition,match_id,kind,fetched_at FROM context_raw "
                    "WHERE source='ESPN' AND season=? AND kind IN ('summary','summary_missing')", (season_label,)):
                if kind == 'summary':
                    has_summary.add((competition, match_id))
                else:
                    summary_missing[(competition, match_id)] = datetime.fromisoformat(fetched_at).timestamp()
            refs = {(name, mid): (json.loads(raw), datetime.fromisoformat(stamp).timestamp())
                    for name, mid, raw, stamp in conn.execute(
                        "SELECT competition,match_id,payload,fetched_at FROM context_raw "
                        "WHERE source='ESPN' AND season=? AND kind='referee'", (season_label,))}

            season_windows = [] if no_window_filter else (load_season_windows(season_label) if not is_current_season else [])
            intl_window_months = sorted({
                (start + timedelta(days=offset)).strftime('%Y%m')
                for start, end, _ in season_windows
                for offset in range(-1, (end - start).days + 2)
            }) if season_windows else []

            schedule_tasks = []
            for name, slug in active_comps.items():
                if not is_current_season and name in INTL_COMPETITIONS and intl_window_months:
                    comp_months = intl_window_months
                else:
                    comp_months = all_months if (full or not is_current_season or name not in existing_comps) else recent_months
                for month in comp_months:
                    schedule_tasks.append((name, slug, month))
            if not schedule_tasks:
                continue

            # 首个赛程请求连续失败时保留本地导出，避免接口断网时逐场反复等超时。
            first_name, first_slug, first_month = schedule_tasks[0]
            first = get(BASE + first_slug + '/scoreboard', {'dates': first_month, 'limit': 1000})
            if first is None:
                print(f'[{season_label}] ESPN 赛程接口连接失败，本次跳过。', flush=True)
                if SEASON in target_seasons:
                    export_context(conn)
                return 1

            events_by_comp = defaultdict(dict)
            def record_board(name, month, payload):
                if not isinstance(payload, dict) or not isinstance(payload.get('events'), list):
                    failures.append(f'{season_label} {name} {month} 赛程获取失败')
                    return
                filter_by_window = bool(not is_current_season and name in INTL_COMPETITIONS and season_windows)
                for event in payload['events']:
                    if not event.get('id'):
                        continue
                    if filter_by_window:
                        kickoff = event.get('date') or ''
                        if len(kickoff) < 10:
                            continue
                        mdate = date.fromisoformat(kickoff[:10])
                        if not any(s - timedelta(days=1) <= mdate <= e + timedelta(days=1) for s, e, _ in season_windows):
                            continue
                    events_by_comp[name][str(event['id'])] = event

            record_board(first_name, first_month, first)
            rest_tasks = schedule_tasks[1:]
            if rest_tasks:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    for (name, _, month), payload in zip(
                            rest_tasks,
                            pool.map(lambda t: get(BASE + t[1] + '/scoreboard', {'dates': t[2], 'limit': 1000}), rest_tasks)):
                        record_board(name, month, payload)

            stamp = datetime.now(timezone.utc).isoformat()
            for name in active_comps:
                events = events_by_comp.get(name, {})
                if events:
                    rows = [
                        ('ESPN', name, season_label, mid, 'fixture',
                         json.dumps(compact_event(event), ensure_ascii=False, separators=(',', ':')), stamp)
                        for mid, event in events.items()
                    ]
                    write_with_retry(
                        conn,
                        lambda r=rows: conn.executemany('INSERT OR REPLACE INTO context_raw VALUES (?,?,?,?,?,?,?)', r),
                    )
                completed = [mid for mid, event in events.items()
                             if (event.get('status') or {}).get('type', {}).get('completed')]
                need_cnt = sum((name, mid) not in has_summary and (name, mid) not in summary_missing for mid in completed)
                print(f'[{season_label}] {name}赛程 {len(events)} 场，已完赛 {len(completed)} 场，待补新详情 {need_cnt} 场。', flush=True)

            # 从本地赛程排历史补抓，赛程接口短暂失败时仍可尝试已知比赛；完赛满 14 天且赛后复查过仍无裁判/名单者封存跳过。
            now = datetime.now(timezone.utc).timestamp()
            jobs = []
            sealed = 0
            for name, mid, raw in conn.execute(
                    "SELECT competition,match_id,payload FROM context_raw WHERE source='ESPN' AND season=? AND kind='fixture'",
                    (season_label,)):
                if name not in active_comps:
                    continue
                event = json.loads(raw)
                finished = (event.get('status') or {}).get('type', {}).get('completed', False)
                starts = datetime.fromisoformat(event['date'].replace('Z', '+00:00')).timestamp() if event.get('date') else 0
                previous, checked = refs.get((name, mid), ({}, 0))

                if not finished or (name, mid) in has_summary:
                    need_roster = False
                elif (name, mid) in summary_missing:
                    miss_ts = summary_missing[(name, mid)]
                    if full:
                        need_roster = True
                    elif should_seal_missing(starts, miss_ts, now, checked_after_finish=True):
                        need_roster = False
                    else:
                        need_roster = miss_ts < retry_after
                else:
                    need_roster = True

                if not finished or (previous.get('referee') and previous.get('finished')):
                    need_ref = False
                elif full:
                    need_ref = True
                elif should_seal_missing(starts, checked, now, checked_after_finish=bool(previous.get('finished'))):
                    need_ref = False
                    sealed += 1
                else:
                    need_ref = checked < retry_after or not previous.get('finished')

                upcoming = now <= starts <= now + 7 * 86400 and not finished
                if need_roster or need_ref or upcoming:
                    jobs.append((name, active_comps[name], mid, finished, need_roster))

            print(f'[{season_label}] ESPN 待拉取详情 {len(jobs)} 场（已封存跳过无裁判旧场 {sealed} 场，模式={"全量" if full else "增量"}）。', flush=True)

            def fetch(job):
                name, slug, mid, _, _ = job
                data = get(BASE + slug + '/summary', {'event': mid})
                return job, data

            saved = 0
            batch_rows = []
            with ThreadPoolExecutor(max_workers=8) as pool:
                for idx, ((name, _, mid, finished, need_roster), data) in enumerate(pool.map(fetch, jobs), 1):
                    if not isinstance(data, dict):
                        failures.append(f'{season_label} {name} {mid}')
                        continue
                    stamp = datetime.now(timezone.utc).isoformat()
                    previous, _ = refs.get((name, mid), ({}, 0))
                    referee = referee_name(data)
                    if referee or not previous.get('referee'):
                        batch_rows.append((
                            'ESPN', name, season_label, mid, 'referee',
                            json.dumps({'referee': referee, 'finished': finished}, ensure_ascii=False), stamp,
                        ))
                    if need_roster:
                        groups = data.get('rosters') or []
                        has_roster = len(groups) >= 2 and all(group.get('roster') for group in groups[:2])
                        if not has_roster:
                            missing.append(f'{season_label} {name} {mid}')
                        kind = 'summary' if has_roster else 'summary_missing'
                        compact = compact_summary(data) if has_roster else {}
                        batch_rows.append((
                            'ESPN', name, season_label, mid, kind,
                            json.dumps(compact, ensure_ascii=False, separators=(',', ':')), stamp,
                        ))
                        saved += int(has_roster)
                    if len(batch_rows) >= 50:
                        rows_to_write = batch_rows
                        batch_rows = []
                        write_with_retry(
                            conn,
                            lambda r=rows_to_write: conn.executemany('INSERT OR REPLACE INTO context_raw VALUES (?,?,?,?,?,?,?)', r),
                        )
                    if idx % 50 == 0:
                        print(f'  [{season_label}] ESPN 详情进度 {idx}/{len(jobs)}（有效名单 {saved}，失败 {len(failures)}）', flush=True)
            if batch_rows:
                write_with_retry(
                    conn,
                    lambda r=batch_rows: conn.executemany('INSERT OR REPLACE INTO context_raw VALUES (?,?,?,?,?,?,?)', r),
                )
            print(f'[{season_label}] 新增有效详情 {saved}/{len(jobs)}，名单缺失 {len(missing)}，请求失败 {len(failures)}。', flush=True)
        for failure in failures:
            print('请求失败', failure, flush=True)
        for item in missing:
            print('名单缺失', item, flush=True)
        if SEASON in target_seasons:
            export_context(conn)
    return 1 if failures else 0


def load_season_windows(season_label, path=FIFA_WINDOWS_PATH):
    """读取指定赛季的 FIFA 国际比赛日窗口 (开始日, 结束日, 名称) 列表。"""
    if not path or not Path(path).exists():
        return []
    windows = []
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if (row.get('赛季') or '').strip() != season_label:
                continue
            start_text = (row.get('开始日期') or '').strip()
            end_text = (row.get('结束日期') or '').strip()
            if start_text and end_text:
                windows.append((date.fromisoformat(start_text), date.fromisoformat(end_text),
                                (row.get('窗口名称') or '').strip()))
    windows.sort(key=lambda item: item[0])
    return windows


def select_pre_window_matches(events_by_comp, windows, limit_per_team=5):
    """为每个 FIFA 窗口筛选每支俱乐部在窗口开始前最近 N 场完赛联赛，用于零泄露归属与主力判定。"""
    team_matches = defaultdict(list)
    for league, events in events_by_comp.items():
        for mid, event in events.items():
            if not (event.get('status') or {}).get('type', {}).get('completed'):
                continue
            kickoff = event.get('date') or ''
            if len(kickoff) < 10:
                continue
            mdate = date.fromisoformat(kickoff[:10])
            comps = (event.get('competitions') or [{}])[0].get('competitors') or []
            tids = [str(c.get('id') or (c.get('team') or {}).get('id') or '') for c in comps]
            tids = [tid for tid in tids if tid]
            if not tids and event.get('name'):
                tids = [part.strip() for part in str(event['name']).replace(' at ', ' vs ').split(' vs ') if part.strip()]
            for tid in tids:
                team_matches[(league, tid)].append((mdate, kickoff, str(mid)))

    selected = set()
    for (league, _), seq in team_matches.items():
        seq.sort(key=lambda item: (item[0], item[1], item[2]))
        for start, _, _ in windows:
            prior = [item for item in seq if item[0] < start]
            for _, _, mid in prior[-limit_per_team:]:
                selected.add((league, mid))
    return selected


def sync_history_fifa(season_label='2025-26', workers=10):
    """按 FIFA 窗口回填历史赛季全大洲国际赛事及各窗口前俱乐部名单（支持断点续传）。"""
    windows = load_season_windows(season_label)
    if not windows:
        print(f'未在 {FIFA_WINDOWS_PATH} 找到 {season_label} 的 FIFA 窗口配置。', flush=True)
        return 1
    start_year = int(season_label.split('-')[0])
    club_months = [f'{start_year}{m:02d}' for m in range(8, 13)] + [f'{start_year + 1}{m:02d}' for m in range(1, 6)]
    intl_months_set = set()
    for start, end, _ in windows:
        cur = start - timedelta(days=1)
        stop = end + timedelta(days=1)
        while cur <= stop:
            intl_months_set.add(cur.strftime('%Y%m'))
            cur += timedelta(days=1)
    intl_months = sorted(intl_months_set)

    def get(url, params):
        for attempt in range(3):
            try:
                response = thread_session_get(url, requests_mod=requests, params=params, timeout=(6, 25))
                response.raise_for_status()
                return response.json()
            except (requests.RequestException, ValueError):
                if attempt < 2:
                    time.sleep(attempt + 1)
        return None

    failures = []
    with connect(db_path=DB) as conn:
        ensure_context_raw(conn)
        done_summary = {
            (comp, mid) for comp, mid in conn.execute(
                "SELECT competition, match_id FROM context_raw "
                "WHERE source='ESPN' AND season=? AND kind IN ('summary','summary_missing')", (season_label,)
            )
        }

        # 1. 拉取国际赛事（仅窗口前后 ±1 天内完赛）与 11 联赛俱乐部赛程
        board_tasks = (
            [('intl', name, slug, month) for name, slug in INTL_COMPETITIONS.items() for month in intl_months]
            + [('club', name, slug, month) for name, slug in HISTORY_CLUB_LEAGUES.items() for month in club_months]
        )
        print(f'[{season_label}] 开始探测赛程：国际赛事 {len(INTL_COMPETITIONS)} 项({len(intl_months)}月) + '
              f'俱乐部 {len(HISTORY_CLUB_LEAGUES)} 联赛({len(club_months)}月)，共 {len(board_tasks)} 次轻请求...', flush=True)
        intl_events, club_events = defaultdict(dict), defaultdict(dict)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            payloads = list(pool.map(
                lambda t: get(BASE + t[2] + '/scoreboard', {'dates': t[3], 'limit': 1000}), board_tasks
            ))
        for (group, name, _, month), payload in zip(board_tasks, payloads):
            if not isinstance(payload, dict) or not isinstance(payload.get('events'), list):
                failures.append(f'{name} {month} 赛程获取失败')
                continue
            target = intl_events if group == 'intl' else club_events
            for event in payload['events']:
                if not event.get('id'):
                    continue
                if group == 'intl':
                    kickoff = event.get('date') or ''
                    if len(kickoff) < 10:
                        continue
                    mdate = date.fromisoformat(kickoff[:10])
                    if not any(s - timedelta(days=1) <= mdate <= e + timedelta(days=1) for s, e, _ in windows):
                        continue
                target[name][str(event['id'])] = event

        stamp = datetime.now(timezone.utc).isoformat()
        for source_map in (intl_events, club_events):
            for name, events in source_map.items():
                if events:
                    with conn:
                        conn.executemany('INSERT OR REPLACE INTO context_raw VALUES (?,?,?,?,?,?,?)', [
                            ('ESPN', name, season_label, mid, 'fixture',
                             json.dumps(compact_event(ev), ensure_ascii=False, separators=(',', ':')), stamp)
                            for mid, ev in events.items()
                        ])

        # 2. 确定待抓 summary 列表：窗口内全部完赛国际赛 + 每个窗口前每队最近 5 场俱乐部赛
        selected_clubs = select_pre_window_matches(club_events, windows, limit_per_team=5)
        jobs = []
        for name, events in intl_events.items():
            slug = INTL_COMPETITIONS[name]
            for mid, ev in events.items():
                if (ev.get('status') or {}).get('type', {}).get('completed') and (name, mid) not in done_summary:
                    jobs.append((name, slug, mid))
        intl_todo = len(jobs)
        for league, mid in sorted(selected_clubs):
            if (league, mid) not in done_summary:
                jobs.append((league, HISTORY_CLUB_LEAGUES[league], mid))
        club_todo = len(jobs) - intl_todo
        print(f'[{season_label}] 赛程缓存完成：窗口国际赛 {sum(len(v) for v in intl_events.values())} 场（待抓 {intl_todo}），'
              f'窗口前俱乐部赛 {len(selected_clubs)} 场（待抓 {club_todo}），已缓存跳过 {len(done_summary)} 场。', flush=True)

        def fetch(job):
            name, slug, mid = job
            return job, get(BASE + slug + '/summary', {'event': mid})

        saved = 0
        missing_cnt = 0
        pending_writes = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for idx, ((name, _, mid), data) in enumerate(pool.map(fetch, jobs), 1):
                if not isinstance(data, dict):
                    failures.append(f'{name} {mid}')
                    continue
                stamp = datetime.now(timezone.utc).isoformat()
                groups = data.get('rosters') or []
                has_roster = len(groups) >= 2 and all(g.get('roster') for g in groups[:2])
                kind = 'summary' if has_roster else 'summary_missing'
                compact = compact_summary(data) if has_roster else {}
                conn.execute('INSERT OR REPLACE INTO context_raw VALUES (?,?,?,?,?,?,?)',
                             ('ESPN', name, season_label, mid, kind,
                              json.dumps(compact, ensure_ascii=False, separators=(',', ':')), stamp))
                saved += int(has_roster)
                missing_cnt += int(not has_roster)
                pending_writes += 1
                if idx % 100 == 0 or idx == len(jobs):
                    conn.commit()
                    pending_writes = 0
                    print(f'  [{season_label}] 详情进度 {idx}/{len(jobs)}（有效名单 {saved}，缺名单 {missing_cnt}，失败 {len(failures)}）',
                          flush=True)
        if pending_writes:
            conn.commit()
        print(f'[{season_label}] 历史 FIFA 回填完成：有效名单 {saved}/{len(jobs)}，缺名单 {missing_cnt}，失败 {len(failures)}。', flush=True)
    return 1 if failures else 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='全季 12 个月赛程并重查已封存的历史缺失场次')
    parser.add_argument('--history-fifa', action='store_true',
                        help='回填历史赛季（默认 2025-26）全大洲国际赛事及各 FIFA 窗口前俱乐部名单')
    parser.add_argument('--history-season', default='2025-26', help='历史 FIFA 回填赛季（默认 2025-26）')
    parser.add_argument('--seasons', default=None, help='逗号分隔的赛季列表，如 2025-26,2026-27（默认当前赛季）')
    parser.add_argument('--comps', default=None, help='逗号分隔的赛事名称过滤，如 欧冠,欧联,欧协联（默认全部配置赛事）')
    parser.add_argument('--no-window-filter', action='store_true',
                        help='历史国际赛事不按 FIFA 窗口裁剪月份，便于完整回填欧洲杯/美洲杯/非洲杯/亚洲杯等大赛')
    args = parser.parse_args()
    if args.history_fifa:
        raise SystemExit(sync_history_fifa(season_label=args.history_season))
    raise SystemExit(main(full=args.full, seasons=args.seasons, comps=args.comps,
                          no_window_filter=args.no_window_filter))

"""从 Transfermarkt 采集 12 联赛（2022-23 ~ 2026-27）全部俱乐部的历任主教练时间轴。

特点：
- 低频礼貌抓取（默认每次请求间隔 1.6s，429/5xx 自动退避，遇 Cloudflare 立即安全停止）
- 逐队写入 SQLite（tm_clubs / tm_coach_tenures），支持增量补抓与断点续传
- 导出中文表头 CSV：output/分析基础/球队主帅履历_TM.csv
"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import argparse
import csv
from difflib import SequenceMatcher
import json
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup

from core.common import DB, ROOT, SEASON_PITCH, connect, write_csv, write_with_retry
from core.team_lookup import load_display_names, load_team_names, loose_key, normalize_person_name, resolve_team

LEAGUES = {
    '英超': ('premier-league', 'GB1'),
    '西甲': ('laliga', 'ES1'),
    '意甲': ('serie-a', 'IT1'),
    '德甲': ('bundesliga', 'L1'),
    '法甲': ('ligue-1', 'FR1'),
    '英冠': ('championship', 'GB2'),
    '西乙': ('laliga2', 'ES2'),
    '意乙': ('serie-b', 'IT2'),
    '德乙': ('2-bundesliga', 'L2'),
    '法乙': ('ligue-2', 'FR2'),
    '荷甲': ('eredivisie', 'NL1'),
    '葡超': ('liga-portugal', 'PO1'),
}
# Transfermarkt 的 saison_id 以赛季起始年份表示：2022 -> 2022-23，...，2026 -> 2026-27
SEASONS = (
    ('2022-23', 2022),
    ('2023-24', 2023),
    ('2024-25', 2024),
    ('2025-26', 2025),
    ('2026-27', 2026),
)
BASE = 'https://www.transfermarkt.com'
REQUEST_SLEEP = 1.6
# 保留 2018-01-01 之后离任或仍在任的主帅（足以覆盖全部现役长任期与近多季换帅历史）
KEEP_AFTER = '2018-01-01'
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                  '(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
    'Accept-Language': 'en-US,en;q=0.9',
}
# 2026-27 赛季 12 支英文写法差异较大俱乐部的人工确认 TM俱乐部ID -> 标准球队ID 映射
TM_CLUB_OVERRIDES = {
    '4': 'PITCH-t_4PXr2w',      # 1.FC Nuremberg -> 纽伦堡
    '750': 'PITCH-t_4VDrtD',    # FC Sochaux-Montbéliard -> 索肖
    '1080': 'PITCH-t_4Qvzoj',   # Stade Lavallois -> 拉瓦勒
    '667': 'PITCH-t_1p1AQf',    # RC Strasbourg Alsace -> 斯特拉斯堡
    '3911': 'PITCH-t_0EMLtg',   # Stade Brestois 29 -> 布雷斯特
    '273': 'PITCH-t_3Ng6PH',    # Stade Rennais FC -> 雷恩
    '798': 'PITCH-t_0YKcf0',    # Excelsior Rotterdam -> 鹿特丹精英
    '317': 'PITCH-t_0Q0ym3',    # FC Twente Enschede -> 特温特
    '133': 'PITCH-t_0xzKwf',    # SC Cambuur Leeuwarden -> 坎布尔
    '403': 'PITCH-t_0Y6Ely',    # Willem II Tilburg -> 威廉二世
    '11422': 'PITCH-t_0zUYIo',  # CE Sabadell FC -> 萨瓦德尔
    '714': 'PITCH-t_3WlXqr',    # RCD Espanyol Barcelona -> 西班牙人
    # 葡超 11 支俱乐部人工确认 TM俱乐部ID -> PitchAPI 标准球队ID 映射
    '110302': 'PITCH-t_3dYtb5', # Avs Futebol -> AVS Futebol SAD
    '2503': 'PITCH-t_1H87M1',   # Boavista FC -> Boavista
    '7179': 'PITCH-t_1gBcAQ',   # CD Tondela -> Tondela
    '2431': 'PITCH-t_4JHbKY',   # CF Estrela Amadora -> Estrela da Amadora
    '2995': 'PITCH-t_0YMdpN',   # FC Paços de Ferreira -> Pacos de Ferreira
    '6912': 'PITCH-t_3GF6e9',   # FC Vizela -> Vizela
    '3325': 'PITCH-t_0SdtjY',   # GD Chaves -> Chaves
    '1465': 'PITCH-t_0V3djZ',   # GD Estoril Praia -> Estoril
    '7378': 'PITCH-t_3emXzd',   # Portimonense SAD -> Portimonense
    '4294': 'PITCH-t_0xVBbr',   # SC Farense -> Farense
    '294': 'PITCH-t_0Mzm1V',    # SL Benfica -> Benfica
}
DEFAULT_COOLDOWN_HOURS = 72


class FetchBlockedError(RuntimeError):
    """遇到持续限流或访问校验时，立即安全停止后续请求。"""


class FetchFailedError(RuntimeError):
    """伤停采集需要汇总的 HTTP、网络或页面结构异常。"""


def _is_cloudflare_challenge(resp):
    """判断响应是否命中 Cloudflare / WAF 人机校验拦截。"""
    if resp.status_code in (403, 405):
        return True
    body = (resp.text or '')[:4096].lower()
    return any(tok in body for tok in (
        'just a moment',
        'cf-chl-',
        'cf-browser-verification',
        'attention required! | cloudflare',
        'human verification',
        'enable javascript and cookies to continue',
    ))


def get_html(session, url, *, raise_on_failure=False):
    """请求网页，遇访问校验立即停止，遇持续限流或网络故障保留真实原因。"""
    for attempt in range(4):
        try:
            resp = session.get(url, timeout=(8, 25))
            # CloudFront 的 AWS WAF 校验可能返回 HTTP 202 和空正文，不能按普通缺页继续抓取。
            waf_action = resp.headers.get('x-amzn-waf-action', '').lower()
            if waf_action in ('challenge', 'captcha'):
                raise FetchBlockedError(f'AWS WAF（HTTP {resp.status_code}，x-amzn-waf-action: {waf_action}）：{url}')
            if _is_cloudflare_challenge(resp):
                raise FetchBlockedError(f'访问拒绝或人机校验（HTTP {resp.status_code}）：{url}')
            if resp.status_code == 200:
                return resp.text
            if resp.status_code == 429:
                if attempt == 3:
                    raise FetchBlockedError(f'连续 HTTP 429 限流：{url}')
                time.sleep(15.0 * (attempt + 1))
                continue
            reason = f'HTTP {resp.status_code}'
            if resp.status_code in (500, 502, 503, 504) and attempt < 3:
                time.sleep(4.0 * (attempt + 1))
                continue
        except requests.RequestException as exc:
            reason = f'网络请求失败（{type(exc).__name__}）'
            if attempt < 3:
                time.sleep(2.5 * (attempt + 1))
                continue
        break
    if raise_on_failure:
        raise FetchFailedError(reason)
    return None


def parse_tm_date(text):
    """把 Transfermarkt 的 DD/MM/YYYY 或 Mon D, YYYY 转为 YYYY-MM-DD。"""
    cleaned = str(text or '').strip()
    if not cleaned or cleaned in ('-', '?', 'unknown'):
        return None
    for fmt in ('%d/%m/%Y', '%b %d, %Y', '%Y-%m-%d'):
        try:
            return datetime.strptime(cleaned, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def parse_int(text):
    m = re.search(r'-?\d+', str(text or '').replace(',', ''))
    return int(m.group(0)) if m else None


def parse_float(text):
    m = re.search(r'\d+(?:\.\d+)?', str(text or '').replace(',', '.'))
    return float(m.group(0)) if m else None


def ensure_tables(conn):
    conn.execute('''CREATE TABLE IF NOT EXISTS tm_clubs (
        tm_club_id TEXT PRIMARY KEY,
        club_name TEXT NOT NULL,
        leagues TEXT NOT NULL,
        seasons TEXT NOT NULL,
        club_slug TEXT NOT NULL,
        fetched_at TEXT NOT NULL,
        team_id TEXT
    )''')
    cols = {row[1] for row in conn.execute('PRAGMA table_info(tm_clubs)')}
    if 'team_id' not in cols:
        conn.execute('ALTER TABLE tm_clubs ADD COLUMN team_id TEXT')
    conn.execute('''CREATE TABLE IF NOT EXISTS tm_coach_tenures (
        tm_club_id TEXT NOT NULL,
        coach_id TEXT NOT NULL,
        coach_name TEXT NOT NULL,
        dob TEXT,
        start_date TEXT NOT NULL,
        end_date TEXT,
        days INTEGER,
        matches INTEGER,
        ppg REAL,
        is_current INTEGER NOT NULL,
        fetched_at TEXT NOT NULL,
        PRIMARY KEY (tm_club_id, coach_id, start_date)
    )''')
    # 记录每次单队定点刷新时间，用于执行 72 小时单队冷却期
    conn.execute('''CREATE TABLE IF NOT EXISTS tm_coach_sync_log (
        tm_club_id TEXT PRIMARY KEY,
        last_synced_at TEXT NOT NULL,
        trigger_reason TEXT NOT NULL,
        status TEXT NOT NULL
    )''')


def tm_club_loose_key(text):
    """复用公共宽松键生成逻辑对齐 TM 俱乐部名与本地对照表。"""
    return loose_key(text)


def coach_tokens(name):
    """复用公共人名清洗，统一去头衔、重音与连字符后拆词。"""
    return [tok for tok in normalize_person_name(name).split() if tok]


def same_coach(name_a, name_b):
    """判断两处主帅姓名是否指向同一人（兼容重音、缩写、常见昵称、单称外号与单字拼写差异）。"""
    toks_a, toks_b = coach_tokens(name_a), coach_tokens(name_b)
    if not toks_a or not toks_b:
        return False
    if ''.join(toks_a) == ''.join(toks_b):
        return True
    # 单称外号（如 Pacheta vs José Pacheta，要求外号长度 >= 5 防短词误碰）
    if len(toks_a) == 1 and len(toks_a[0]) >= 5 and toks_a[0] == toks_b[-1]:
        return True
    if len(toks_b) == 1 and len(toks_b[0]) >= 5 and toks_b[0] == toks_a[-1]:
        return True
    # 同姓 + 同名/首字母缩写/昵称前缀（如 M. Arteta、Hansi/Hans-Dieter Flick、Adi/Adolf Hütter、Mitch/Michél Kniat）
    if toks_a[-1] == toks_b[-1] and (
        toks_a[0] == toks_b[0]
        or (len(toks_a[0]) == 1 and toks_b[0].startswith(toks_a[0]))
        or (len(toks_b[0]) == 1 and toks_a[0].startswith(toks_b[0]))
        or (len(toks_a[0]) >= 2 and len(toks_b[0]) >= 2 and toks_a[0][:2] == toks_b[0][:2])
    ):
        return True
    # 同名 + 姓氏单字符拼写差异（如巴斯克语 Ansotegui/Ansotegi、Arambarri/Aranbarri）
    if toks_a[0] == toks_b[0] and len(toks_a[-1]) >= 6 and len(toks_b[-1]) >= 6:
        if SequenceMatcher(None, toks_a[-1], toks_b[-1]).ratio() >= 0.88:
            return True
    # 双姓或中间名省略（至少 2 个词完全包含，例如 Luis Enrique vs Luis Enrique Martinez）
    set_a, set_b = set(toks_a), set(toks_b)
    if len(set_a) >= 2 and set_a.issubset(set_b):
        return True
    if len(set_b) >= 2 and set_b.issubset(set_a):
        return True
    return False


def sync_club_mapping(conn):
    """将 tm_clubs 映射到本地 data/reference/球队对照.csv 的标准球队ID并写回 tm_clubs.team_id。"""
    master_path = ROOT / 'data' / 'reference' / '球队对照.csv'
    alias_path = ROOT / 'data' / 'reference' / '球队别名.csv'
    if not master_path.exists():
        return {}
    with master_path.open(encoding='utf-8-sig', newline='') as stream:
        master = {row['球队ID']: row for row in csv.DictReader(stream)}
    idx = load_team_names()
    loose_by_league = defaultdict(set)
    for tid, row in master.items():
        for field in ('标准英文名', '标准中文名'):
            key = tm_club_loose_key(row.get(field))
            for league in (row.get('本赛季赛事') or '').split('|'):
                if league and key:
                    loose_by_league[(league, key)].add(tid)
    if alias_path.exists():
        with alias_path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                tid = row['球队ID']
                if tid not in master or '待核对' in (row.get('依据') or ''):
                    continue
                key = tm_club_loose_key(row.get('名称'))
                for league in (master[tid].get('本赛季赛事') or '').split('|'):
                    if league and key:
                        loose_by_league[(league, key)].add(tid)

    mapping = {}
    updates = []
    for cid, cname, leagues in conn.execute('SELECT tm_club_id, club_name, leagues FROM tm_clubs'):
        team_id = TM_CLUB_OVERRIDES.get(cid)
        if team_id and team_id not in master:
            team_id = None
        if not team_id:
            league_list = [lg for lg in (leagues or '').split('|') if lg]
            hits = set()
            for lg in league_list:
                hit = resolve_team(idx, lg, cname)
                if hit:
                    hits.add(hit)
            if not hits:
                lk = tm_club_loose_key(cname)
                for lg in league_list:
                    cand = loose_by_league.get((lg, lk), set())
                    if len(cand) == 1:
                        hits.add(next(iter(cand)))
            team_id = next(iter(hits)) if len(hits) == 1 else None
        mapping[cid] = team_id
        updates.append((team_id, cid))
    with conn:
        conn.executemany('UPDATE tm_clubs SET team_id=? WHERE tm_club_id=?', updates)
    return mapping


def fetch_league_clubs(session, league, slug, code, season_label, season_id):
    """提取某联赛某赛季全部俱乐部 (club_id, club_name, club_slug)。"""
    url = f'{BASE}/{slug}/startseite/wettbewerb/{code}/plus/?saison_id={season_id}'
    html = get_html(session, url)
    if not html:
        return []
    soup = BeautifulSoup(html, 'html.parser')
    table = soup.select_one('table.items')
    if not table:
        return []
    clubs = {}
    for a in table.select('td.hauptlink a[href*="/verein/"]'):
        href = a.get('href', '')
        m = re.search(r'^/([^/]+)/[^/]+/verein/(\d+)', href)
        name = a.get_text(strip=True)
        if m and name:
            club_slug, club_id = m.group(1), m.group(2)
            clubs[club_id] = (name, club_slug)
    return [(cid, name, cslug) for cid, (name, cslug) in clubs.items()]


def parse_coach_history(html):
    """解析俱乐部 mitarbeiterhistorie 页面，返回主教练任期列表。"""
    soup = BeautifulSoup(html, 'html.parser')
    table = soup.select_one('table.items')
    if not table:
        return []
    tenures = []
    for tr in table.select('tbody > tr'):
        tds = tr.find_all('td', recursive=False)
        if len(tds) < 6:
            continue
        # 优先找带名字文本的 trainer 链接
        links = tr.select('a[href*="/trainer/"]')
        coach_id, coach_name = '', ''
        for a in links:
            m = re.search(r'/trainer/(\d+)', a.get('href', ''))
            if m and not coach_id:
                coach_id = m.group(1)
            txt = a.get_text(strip=True)
            if txt and not coach_name:
                coach_name = txt
        raw_first = tds[0].get_text(' ', strip=True)
        dob_match = re.search(r'(\d{2}/\d{2}/\d{4})$', raw_first)
        dob = parse_tm_date(dob_match.group(1)) if dob_match else None
        if not coach_name:
            coach_name = re.sub(r'\s*\d{2}/\d{2}/\d{4}$', '', raw_first).strip()
        if not coach_name:
            continue
        start_date = parse_tm_date(tds[2].get_text(' ', strip=True))
        if not start_date:
            continue
        end_date = parse_tm_date(tds[3].get_text(' ', strip=True))
        # 过滤太久远的古代任期，保留现任或 KEEP_AFTER 之后仍在任/离任的任期
        if end_date and end_date < KEEP_AFTER:
            continue
        days = parse_int(tds[4].get_text(' ', strip=True))
        matches = parse_int(tds[5].get_text(' ', strip=True))
        ppg = parse_float(tds[6].get_text(' ', strip=True)) if len(tds) > 6 else None
        is_current = 0 if end_date else 1
        tenures.append((
            coach_id or f'name:{coach_name}',
            coach_name, dob, start_date, end_date,
            days, matches, ppg, is_current,
        ))
    return tenures


def parse_league_coach_changes(html):
    """按俱乐部返回本季最近一条换帅记录，列顺序沿用 TM 换帅表。"""
    soup = BeautifulSoup(html, 'html.parser')
    latest = {}
    for tr in soup.select('table.items > tbody > tr'):
        cells = tr.find_all('td', recursive=False)
        if len(cells) < 6:
            continue
        club = cells[0].select_one('a[href*="/verein/"]')
        if not club:
            continue
        match = re.search(r'^/([^/]+)/[^/]+/verein/(\d+)', club['href'])
        if not match:
            continue
        slug, cid = match.groups()
        # 第 4 列是离任日期，第 6 列才是继任人。跨赛季内/季前分组按实际日期比较，同日沿用页面顺序。
        leaving_date = parse_tm_date(cells[3].get_text(' ', strip=True)) or ''
        if cid in latest and leaving_date <= latest[cid][0]:
            continue
        successor = cells[5].select_one('a[href*="/trainer/"]')
        cname = club.get_text(' ', strip=True) or club.get('title', '').strip()
        coach_name = (successor.get_text(' ', strip=True) or successor.get('title', '').strip()) if successor else ''
        latest[cid] = (leaving_date, (cid, slug, cname, coach_name))
    # 最新一行若尚无继任人，不拿较旧的继任人当成现任。
    return [record for _, record in latest.values() if record[3]]


def export_csv(conn):
    """导出 Transfermarkt 俱乐部主帅履历表，供换帅特征工程使用。"""
    teams_map, _, _ = load_display_names()
    rows = []
    sql = '''
        SELECT c.leagues, c.seasons, c.team_id, c.tm_club_id, c.club_name,
               t.coach_id, t.coach_name, t.dob, t.start_date, t.end_date,
               t.days, t.matches, t.ppg, t.is_current
        FROM tm_coach_tenures t
        JOIN tm_clubs c ON c.tm_club_id = t.tm_club_id
        ORDER BY c.leagues, c.club_name, t.start_date DESC
    '''
    for r in conn.execute(sql):
        team_id = r[2] or ''
        rows.append({
            '联赛': r[0], '涉及赛季': r[1], '标准球队ID': team_id,
            '俱乐部中文名': teams_map.get(team_id) or r[4],
            'TM俱乐部ID': r[3], '俱乐部名称': r[4],
            'TM主帅ID': r[5], '主帅姓名': r[6], '出生日期': r[7],
            '上任日期': r[8], '离任日期': r[9], '执教天数': r[10],
            '带队场次': r[11], '场均积分': r[12], '是否现任': r[13],
        })
    if rows:
        write_csv(Path('分析基础') / '球队主帅履历_TM.csv', list(rows[0]), rows)
    print(f'已导出 output/分析基础/球队主帅履历_TM.csv 共 {len(rows)} 条主帅任期记录。')


def _coach_text(value):
    if isinstance(value, dict):
        return (value.get('name') or value.get('full_name') or '').strip() or None
    text = str(value or '').strip()
    return text or None


def load_pitch_coaches(conn, names):
    """读取本季 11 联赛完赛 PitchAPI 临场主帅时间轴，按标准球队ID分组升序排列。"""
    has_ctx = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='context_raw'"
    ).fetchone()
    if not has_ctx:
        return {}
    _, id_map, aliases = names
    fixtures = {(comp, mid): json.loads(raw) for comp, mid, raw in conn.execute(
        "SELECT competition, match_id, payload FROM context_raw "
        "WHERE source='PitchAPI' AND season=? AND kind='fixture'", (SEASON_PITCH,)
    )}
    by_team = defaultdict(list)
    for league, mid, raw in conn.execute(
        "SELECT competition, match_id, payload FROM context_raw "
        "WHERE source='PitchAPI' AND season=? AND kind='coach'", (SEASON_PITCH,)
    ):
        data = json.loads(raw)
        match = fixtures.get((league, mid), {})
        kickoff = match.get('time_utc') or ''
        for side in ('home', 'away'):
            coach = _coach_text((data.get(side) or {}).get('coach'))
            if not coach:
                continue
            team = data.get(side + '_team') or match.get(side + '_team') or {}
            pid = str(team.get('id') or '')
            hits = id_map.get(('PitchAPI', pid), set()) if pid else set()
            std_id = next(iter(hits)) if len(hits) == 1 else resolve_team(aliases, league, team.get('name'))
            if std_id:
                by_team[std_id].append((kickoff, league, mid, coach))
    for seq in by_team.values():
        seq.sort(key=lambda item: (item[0], item[2]))
    return by_team


def classify_coach_status(seq, tm_currents, refreshed_changed):
    """根据 PitchAPI 临场主帅序列与最新 TM 现任主帅执行三态分流判定。"""
    latest_coach = seq[-1][3]
    # 统计最近连续多少场临场主帅为同一人
    tail_streak = 0
    for _, _, _, cname in reversed(seq):
        if same_coach(cname, latest_coach):
            tail_streak += 1
        else:
            break
    # 统计本季已出现的不同临场主帅人数（归一化去重）
    distinct = []
    for _, _, _, cname in seq:
        if not any(same_coach(cname, prev) for prev in distinct):
            distinct.append(cname)
    matches_tm = any(same_coach(latest_coach, cur['coach_name']) for cur in tm_currents)
    if matches_tm:
        if refreshed_changed or len(distinct) >= 2:
            return '正式换帅或官方代理', tail_streak
        return '正常', tail_streak
    # TM 现任未变时：偶发 1 场视为停赛/生病临场代班，连续 >= 2 场标记待核实代理主帅/TM延迟
    if tail_streak == 1:
        return '临场代班', tail_streak
    return '待核实代理主帅/TM延迟', tail_streak


def _load_tm_tenures(conn):
    """按 tm_club_id 整理全部任期、现任列表与最近抓取时间。"""
    all_ids = defaultdict(set)
    currents = defaultdict(list)
    latest_fetch = {}
    for cid, coach_id, coach_name, start_date, is_current, fetched_at in conn.execute(
        'SELECT tm_club_id, coach_id, coach_name, start_date, is_current, fetched_at '
        'FROM tm_coach_tenures ORDER BY start_date DESC'
    ):
        all_ids[cid].add(coach_id)
        if is_current:
            currents[cid].append({'coach_id': coach_id, 'coach_name': coach_name, 'start_date': start_date})
        if cid not in latest_fetch or (fetched_at or '') > latest_fetch[cid]:
            latest_fetch[cid] = fetched_at or ''
    return all_ids, currents, latest_fetch


def fetch_club_tenures(session, conn, cid, slug, club_name):
    """单队抓取并覆盖写入 Transfermarkt 俱乐部主帅任期，返回是否成功。"""
    url = f'{BASE}/{slug}/mitarbeiterhistorie/verein/{cid}'
    html = get_html(session, url)
    if not html:
        return False
    tenures = parse_coach_history(html)
    if not tenures:
        return False
    stamp = datetime.now(timezone.utc).isoformat()
    with conn:
        conn.execute('DELETE FROM tm_coach_tenures WHERE tm_club_id=?', (cid,))
        conn.executemany(
            'INSERT OR REPLACE INTO tm_coach_tenures VALUES (?,?,?,?,?,?,?,?,?,?,?)',
            [(cid, *t, stamp) for t in tenures],
        )
    return True


def sync_league_changes(conn, session=None, leagues=None, now_dt=None, changed_out=None, dry_run=False):
    """先扫联赛换帅表，再仅刷新现任不一致的俱乐部。"""
    if session is None:
        with requests.Session() as session:
            session.headers.update(HEADERS)
            return sync_league_changes(conn, session, leagues, now_dt, changed_out, dry_run)

    now_dt = now_dt or datetime.now(timezone.utc)
    leagues = tuple(leagues) if leagues is not None else ('英超', '西甲', '德甲', '意甲', '法甲')
    _, currents, _ = _load_tm_tenures(conn)
    candidates = {}
    changed = {}
    failures = []
    target = ''
    try:
        for index, league in enumerate(leagues):
            target = league
            if index:
                time.sleep(REQUEST_SLEEP)
            slug, code = LEAGUES[league]
            url = f'{BASE}/{slug}/trainerwechsel/wettbewerb/{code}'
            try:
                html = get_html(session, url, raise_on_failure=True)
            except FetchFailedError as exc:
                failures.append((league, str(exc)))
                continue
            for cid, club_slug, cname, coach_name in parse_league_coach_changes(html):
                current = currents.get(cid)
                if not current or not same_coach(coach_name, current[0]['coach_name']):
                    candidates[cid] = (club_slug, cname)

        if not dry_run:
            for cid, (club_slug, cname) in candidates.items():
                target = f'{cname} ({cid})'
                time.sleep(REQUEST_SLEEP)
                if fetch_club_tenures(session, conn, cid, club_slug, cname):
                    # 每队传完整任期，确保 ECS 能同步离任日期及被源站修订的旧记录。
                    changed[cid] = [tuple(row) for row in conn.execute(
                        'SELECT * FROM tm_coach_tenures WHERE tm_club_id=? ORDER BY start_date, coach_id', (cid,)
                    )]
                else:
                    failures.append((target, '未取得主帅任期'))
    except FetchBlockedError as exc:
        failures.append((target, f'风控安全停止：{exc}'))

    if changed_out is not None:
        path = Path(changed_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(f'{path.name}.tmp')
        temp_path.write_text(json.dumps({'updated_at': now_dt.isoformat(), 'clubs': changed},
                                        ensure_ascii=False), encoding='utf-8-sig')
        temp_path.replace(path)
    if changed:
        export_csv(conn)
    print(f'TM 联赛换帅扫描：待核对 {len(candidates)} 队，已更新 {len(changed)} 队，失败 {len(failures)} 项。', flush=True)
    for item, reason in failures:
        print(f'[TM换帅] {item}：{reason}', flush=True)
    return {'candidates': len(candidates), 'updated': len(changed), 'failures': failures}


def import_coach_delta_json(conn, json_path):
    """按俱乐部原子替换增量包内的任期，保留增量包之外的数据。"""
    clubs = json.loads(Path(json_path).read_text(encoding='utf-8-sig'))['clubs']
    if not isinstance(clubs, dict):
        raise ValueError('TM 教练增量 clubs 必须以俱乐部 ID 为键')
    for cid, rows in clubs.items():
        # 导入前校验行与分组键一致，避免格式错误的增量包触及其他俱乐部。
        if not isinstance(rows, list) or any(
            not isinstance(row, list) or len(row) != 11 or row[0] != cid for row in rows
        ):
            raise ValueError(f'TM 教练增量行格式或俱乐部 ID 不符：{cid}')

    def replace_rows():
        for cid, rows in clubs.items():
            conn.execute('DELETE FROM tm_coach_tenures WHERE tm_club_id=?', (cid,))
            conn.executemany('INSERT OR REPLACE INTO tm_coach_tenures VALUES (?,?,?,?,?,?,?,?,?,?,?)', rows)

    if clubs:
        write_with_retry(conn, replace_rows)
    return {'clubs': len(clubs), 'rows': sum(len(rows) for rows in clubs.values())}


def sync_coach_changes(conn, session=None, now_dt=None, cooldown_hours=DEFAULT_COOLDOWN_HOURS, dry_run=False):
    """按 PitchAPI 临场主帅变动触发单队定点刷新 TM，并导出三态核对表。"""
    now_dt = now_dt or datetime.now(timezone.utc)
    names = load_display_names()
    teams_map = names[0]
    sync_club_mapping(conn)
    pitch_by_team = load_pitch_coaches(conn, names)
    old_ids_map, currents_map, fetch_map = _load_tm_tenures(conn)
    sync_logs = {
        row[0]: row[1] for row in conn.execute('SELECT tm_club_id, last_synced_at FROM tm_coach_sync_log')
    }

    clubs = conn.execute(
        'SELECT tm_club_id, club_name, leagues, club_slug, team_id '
        'FROM tm_clubs WHERE team_id IS NOT NULL ORDER BY leagues, club_name'
    ).fetchall()

    # 1. 识别触发刷新的单队列表并检查 72 小时冷却期
    candidates = []
    for cid, cname, leagues, slug, team_id in clubs:
        seq = pitch_by_team.get(team_id)
        if not seq:
            continue
        latest_kickoff, league, _, latest_coach = seq[-1]
        prev_coach = seq[-2][3] if len(seq) >= 2 else ''
        step_changed = bool(prev_coach and not same_coach(latest_coach, prev_coach))
        tm_cur_list = currents_map.get(cid, [])
        has_base = cid in old_ids_map
        matches_tm = any(same_coach(latest_coach, cur['coach_name']) for cur in tm_cur_list)
        last_tm_fetch = fetch_map.get(cid, '')

        reason = ''
        if not has_base:
            reason = '基座缺失'
        elif not matches_tm:
            reason = '同源环比变动且跨源不一致' if step_changed else '跨源不一致'
        elif step_changed and latest_kickoff > last_tm_fetch:
            reason = '同源环比变动'

        in_cooldown = False
        if reason and cid in sync_logs:
            try:
                last_dt = datetime.fromisoformat(sync_logs[cid].replace('Z', '+00:00'))
                in_cooldown = (now_dt - last_dt).total_seconds() < cooldown_hours * 3600
            except ValueError:
                in_cooldown = False
        candidates.append({
            'cid': cid, 'cname': cname, 'leagues': leagues, 'league': league,
            'slug': slug, 'team_id': team_id, 'seq': seq,
            'latest_kickoff': latest_kickoff, 'latest_coach': latest_coach,
            'prev_coach': prev_coach, 'reason': reason, 'in_cooldown': in_cooldown,
        })

    to_fetch = [c for c in candidates if c['reason'] and not c['in_cooldown']]
    cooled = sum(1 for c in candidates if c['reason'] and c['in_cooldown'])
    print(f'TM 变动扫描完成：核对 {len(candidates)} 支俱乐部，触发刷新 {len(to_fetch)} 支，冷却跳过 {cooled} 支。', flush=True)

    # 2. 对触发单队礼貌抓取 TM 任期并记入冷却日志
    refreshed_set = set()
    failures = []
    if to_fetch and not dry_run:
        if session is None:
            session = requests.Session()
            session.headers.update(HEADERS)
        for idx, item in enumerate(to_fetch, 1):
            try:
                ok = fetch_club_tenures(session, conn, item['cid'], item['slug'], item['cname'])
            except FetchBlockedError as exc:
                print(f'[风控安全停止] 变动刷新中止：{exc}', flush=True)
                failures.append((item['cid'], item['cname'], str(exc)))
                break
            stamp = now_dt.isoformat()
            if ok:
                refreshed_set.add(item['cid'])
                with conn:
                    conn.execute(
                        'INSERT OR REPLACE INTO tm_coach_sync_log VALUES (?,?,?,?)',
                        (item['cid'], stamp, item['reason'], 'ok'),
                    )
            else:
                failures.append((item['cid'], item['cname'], item['reason']))
                with conn:
                    conn.execute(
                        'INSERT OR REPLACE INTO tm_coach_sync_log VALUES (?,?,?,?)',
                        (item['cid'], stamp, item['reason'], 'failed'),
                    )
            if idx < len(to_fetch):
                time.sleep(REQUEST_SLEEP)

    # 3. 刷新后重新读取 TM 现任主帅，完成三态分流并导出核对表
    _, new_currents_map, _ = _load_tm_tenures(conn)
    audit_rows = []
    for item in candidates:
        cid = item['cid']
        old_cur_ids = {c['coach_id'] for c in currents_map.get(cid, [])}
        new_cur_list = new_currents_map.get(cid, [])
        new_cur = new_cur_list[0] if new_cur_list else {}
        refreshed = cid in refreshed_set
        refreshed_changed = bool(refreshed and new_cur and new_cur['coach_id'] not in old_cur_ids)
        need_profile = bool(refreshed and new_cur and new_cur['coach_id'] not in old_ids_map.get(cid, set()))
        status, tail_streak = classify_coach_status(item['seq'], new_cur_list, refreshed_changed)
        audit_rows.append({
            '联赛': item['league'],
            '标准球队ID': item['team_id'],
            '球队': teams_map.get(item['team_id']) or item['cname'],
            'TM俱乐部ID': cid,
            'TM俱乐部原名': item['cname'],
            '最近比赛UTC': item['latest_kickoff'],
            '最近临场主帅': item['latest_coach'],
            '上一场临场主帅': item['prev_coach'],
            '末尾连续场次': tail_streak,
            'TM现任主帅': new_cur.get('coach_name') or '',
            'TM现任主帅ID': new_cur.get('coach_id') or '',
            'TM上任日期': new_cur.get('start_date') or '',
            '触发原因': item['reason'] + ('（冷却跳过）' if item['in_cooldown'] else '') if item['reason'] else '',
            '本次是否刷新TM': refreshed,
            '状态': status,
            '需补拉新主帅履历': need_profile,
        })
    if audit_rows:
        write_csv(Path('分析基础') / '球队主帅变动核对.csv', list(audit_rows[0]), audit_rows)
    export_csv(conn)
    summary = defaultdict(int)
    for row in audit_rows:
        summary[row['状态']] += 1
    print('主帅状态统计：', dict(summary), f'失败={len(failures)}', flush=True)
    return audit_rows, failures


def sync_backfill_clubs(conn, session, refresh=False, seasons=SEASONS, leagues=None):
    """拉取指定赛季与联赛目录，合并老俱乐部 seasons/leagues 并仅抓取新增俱乐部主帅履历。"""
    now = datetime.now(timezone.utc).isoformat()
    target_leagues = {
        lg: LEAGUES[lg] for lg in leagues
    } if leagues else LEAGUES
    existing_clubs = {
        row[0]: (
            {x for x in (row[1] or '').split('|') if x},
            {x for x in (row[2] or '').split('|') if x},
        )
        for row in conn.execute('SELECT tm_club_id, leagues, seasons FROM tm_clubs')
    }

    # 1. 拉取目标联赛 × 5 赛季俱乐部目录，与已有 tm_clubs 合并 leagues / seasons
    club_meta = {}
    blocked_err = None
    try:
        for season_label, season_id in seasons:
            for league, (slug, code) in target_leagues.items():
                clubs = fetch_league_clubs(session, league, slug, code, season_label, season_id)
                print(f'[{season_label}] {league}({code}): 俱乐部 {len(clubs)} 支', flush=True)
                for cid, cname, cslug in clubs:
                    entry = club_meta.setdefault(cid, {
                        'name': cname, 'slug': cslug, 'leagues': set(), 'seasons': set(),
                    })
                    entry['name'] = cname
                    entry['slug'] = cslug
                    entry['leagues'].add(league)
                    entry['seasons'].add(season_label)
                time.sleep(REQUEST_SLEEP)
    except FetchBlockedError as exc:
        blocked_err = exc
        print(f'[风控安全停止] 目录拉取中止：{exc}', flush=True)

    if club_meta:
        rows_to_upsert = []
        for cid, meta in club_meta.items():
            old_leagues, old_seasons = existing_clubs.get(cid, (set(), set()))
            rows_to_upsert.append((
                cid,
                meta['name'],
                '|'.join(sorted(old_leagues | meta['leagues'])),
                '|'.join(sorted(old_seasons | meta['seasons'])),
                meta['slug'],
                now,
            ))
        with conn:
            conn.executemany(
                'INSERT INTO tm_clubs (tm_club_id, club_name, leagues, seasons, club_slug, fetched_at) '
                'VALUES (?,?,?,?,?,?) '
                'ON CONFLICT(tm_club_id) DO UPDATE SET '
                'club_name=excluded.club_name, leagues=excluded.leagues, seasons=excluded.seasons, '
                'club_slug=excluded.club_slug, fetched_at=excluded.fetched_at',
                rows_to_upsert,
            )
    mapping = sync_club_mapping(conn)
    if blocked_err:
        export_csv(conn)
        return {'new_clubs': 0, 'mapped_new': 0, 'failures': [('blocked', '', str(blocked_err))]}

    # 2. 逐队抓取主帅履历（默认仅抓 tm_clubs 中尚不存在的新增俱乐部）
    done_clubs = set() if refresh else set(existing_clubs)
    todo = [(cid, meta) for cid, meta in sorted(club_meta.items()) if cid not in done_clubs]
    print(f'共发现不重复俱乐部 {len(club_meta)} 支，已有缓存 {len(existing_clubs)} 支，待抓新增 {len(todo)} 支。', flush=True)

    failures = []
    for idx, (cid, meta) in enumerate(todo, 1):
        try:
            ok = fetch_club_tenures(session, conn, cid, meta['slug'], meta['name'])
        except FetchBlockedError as exc:
            print(f'[风控安全停止] 履历抓取中止：{exc}', flush=True)
            failures.append((cid, meta['name'], str(exc)))
            break
        if not ok:
            failures.append((cid, meta['name'], '抓取或解析失败'))
            continue
        if idx % 25 == 0 or idx == len(todo):
            print(f'  进度 {idx}/{len(todo)}（最近：{meta["name"]}）', flush=True)
        if idx < len(todo):
            time.sleep(REQUEST_SLEEP)

    export_csv(conn)
    new_ids = [cid for cid, _ in todo]
    mapped_new = sum(1 for cid in new_ids if mapping.get(cid))
    return {'new_clubs': len(new_ids), 'mapped_new': mapped_new, 'failures': failures}


def main():
    parser = argparse.ArgumentParser(description='采集 Transfermarkt 12 联赛主教练履历时间轴')
    parser.add_argument('--refresh', action='store_true', help='强制重抓已缓存的全部俱乐部履历')
    parser.add_argument('--leagues', default='', help='逗号分隔的联赛中文名（回填默认 12 联赛，联赛换帅扫描默认五大）')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--sync-changes', action='store_true',
                       help='仅根据 PitchAPI 临场主帅变动定点增量刷新单队 TM，并导出三态核对表')
    modes.add_argument('--sync-league-changes', action='store_true', help='扫描联赛换帅页并定点刷新单队 TM 任期')
    modes.add_argument('--import-json', type=Path, help='按俱乐部导入 TM 主帅任期增量 JSON')
    parser.add_argument('--changed-out', type=Path, help='联赛换帅扫描的增量 JSON 输出路径')
    parser.add_argument('--cooldown-hours', type=float, default=DEFAULT_COOLDOWN_HOURS,
                        help='变动模式下单队刷新冷却小时数（默认 72）')
    parser.add_argument('--dry-run', action='store_true', help='变动模式下仅核对，跳过单队 TM 任期请求')
    args = parser.parse_args()
    if args.changed_out and not args.sync_league_changes:
        parser.error('--changed-out 需要与 --sync-league-changes 一起使用')
    if args.import_json and args.dry_run:
        parser.error('--dry-run 不适用于 --import-json')

    target_leagues = None
    if args.leagues.strip():
        target_leagues = [lg.strip() for lg in args.leagues.split(',') if lg.strip()]
        invalid = [lg for lg in target_leagues if lg not in LEAGUES]
        if invalid:
            raise ValueError(f'未知联赛: {invalid}')

    if args.import_json:
        from app.cloud_scheduler import DEFAULT_STATE, file_lock, load_env

        load_env()
        db_path = Path(os.getenv('CLOUD_DB_PATH', str(DB))).expanduser()
        state_path = Path(os.getenv('CLOUD_STATE_PATH', str(DEFAULT_STATE))).expanduser()
        # 复用生产调度器的独占文件锁，锁忙时由本机保留增量以便重试。
        with file_lock(state_path.with_name('cloud_scheduler.lock')) as acquired:
            if not acquired:
                print('云端调度锁忙，TM 教练增量待重试。', flush=True)
                return 1
            with connect(db_path=db_path) as conn:
                ensure_tables(conn)
                stats = import_coach_delta_json(conn, args.import_json)
        print(f'TM 教练增量导入：{stats["clubs"]} 队，{stats["rows"]} 行。', flush=True)
        return 0

    if args.sync_league_changes:
        with connect(db_path=DB, readonly=args.dry_run) as conn:
            if not args.dry_run:
                ensure_tables(conn)
            result = sync_league_changes(conn, leagues=target_leagues, changed_out=args.changed_out, dry_run=args.dry_run)
        return 1 if result['failures'] else 0

    with requests.Session() as session, connect(db_path=DB) as conn:
        session.headers.update(HEADERS)
        ensure_tables(conn)
        if args.sync_changes:
            _, failures = sync_coach_changes(
                conn, session=session, cooldown_hours=args.cooldown_hours, dry_run=args.dry_run
            )
            return 1 if failures else 0

        res = sync_backfill_clubs(conn, session, refresh=args.refresh, seasons=SEASONS, leagues=target_leagues)
        failures = res['failures']
        if failures:
            print(f'失败 {len(failures)} 支俱乐部：', failures[:10])
            return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

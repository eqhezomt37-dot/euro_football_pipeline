"""汇总 2026–27 球队中英文名、来源 ID 和已确认别名。"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import argparse
import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from core.common import (APIError, Client, DB, FIVEDOLLAR_LEAGUES, SEASON_5D, SEASON_LABEL,
                         SEASON_PITCH, connect, load_keys, read_csv)
from core import team_lookup
from core.team_lookup import (TEAMS, load_team_names, loose_key, name_key as norm, resolve_team,
                              translate_fixture, translate_name)
from core.pitch_data import pitch_links

ROOT = Path(__file__).resolve().parents[2]
MASTER = ROOT / 'data' / 'reference' / '球队对照.csv'
ALIASES = ROOT / 'data' / 'reference' / '球队别名.csv'

# 导出表里需要换成中文名的列；对阵列按“客队 at 主队”或“主队 vs 客队”逐个替换
NAME_COLUMNS = {
    '五大联赛/01_五大联赛盘口.csv': ('主队', '客队', '对阵'),
    '五大联赛/02_五大联赛比赛数据.csv': ('主队', '客队', '对阵'),
    '五大联赛/03_五大联赛球员数据.csv': ('球队',),
    '次级联赛/01_盘口.csv': ('主队', '客队'),
    '次级联赛/02_比赛数据.csv': ('主队', '客队'),
    '次级联赛/03_赛前角球牌数盘口.csv': ('主队', '客队'),
    '赛程与阵容/01_ESPN赛程.csv': ('对阵',),
    '赛程与阵容/02_ESPN球员名单.csv': ('球队',),
    '赛程与阵容/欧战赛程.csv': ('主队', '客队'),
    '赛程与阵容/次级联赛裁判.csv': ('主队', '客队'),
    '赛程与阵容/五大联赛裁判.csv': ('主队', '客队'),
    '分析基础/赛前盘口赔率快照.csv': ('主队', '客队'),
    '分析基础/赛前阵容快照.csv': ('球队',),
    '分析基础/裁判执法记录.csv': ('主队', '客队'),
    '分析基础/比赛临场主帅与阵型.csv': ('主队', '客队'),
}
LEAGUES = {'英超': '英格兰', '英冠': '英格兰', '西甲': '西班牙', '西乙': '西班牙',
           '意甲': '意大利', '意乙': '意大利', '德甲': '德国', '德乙': '德国',
           '法甲': '法国', '法乙': '法国', '荷甲': '荷兰'}
API_LEAGUES = FIVEDOLLAR_LEAGUES
# 用户已核对这三组名称指向同一球队。
CONFIRMED = {'Wolves': 'Wolverhampton', 'Sheff Utd': 'Sheffield United',
             'Lincoln': 'Lincoln City'}

# 上游重复球队 ID 归并表（别名 ID -> 主 ID），用于合并 PitchAPI / ESPN 同队双 ID
TEAM_ID_ALIASES = {
    'PITCH-t_0oRsTk': 'PITCH-t_3ve04n',  # Vicenza -> LR Vicenza（维琴察）
    'ESPN-510': 'PITCH-t_0jjyWh',        # Viking FK -> 维京
    'ESPN-2980': 'PITCH-t_0SGPHB',       # Bodo/Glimt -> 博德闪耀
    'ESPN-4411': 'PITCH-t_1ta56l',       # LASK Linz -> 林茨
    'ESPN-20703': 'PITCH-t_3ztlCJ',      # Inter D'Escaldes -> 埃斯卡尔德斯国际
    'ESPN-20028': 'PITCH-t_4Unxj2',      # Kauno Zalgiris -> 考纳斯萨尔基里斯
    'ESPN-20301': 'PITCH-t_4WZCfY',      # Mjällby AIF -> 米亚尔比
    'ESPN-17856': 'PITCH-t_0xrE2R',      # Lincoln Red Imps -> 林肯红魔
    'ESPN-8169': 'PITCH-t_0dvYbV',       # KuPS Kuopio -> 库奥皮奥
    'ESPN-22281': 'PITCH-t_3zsN4F',      # Pafos -> 帕福斯
    'ESPN-7672': 'PITCH-t_1akMDV',       # FC Lugano -> 卢加诺
    'ESPN-3611': 'PITCH-t_3CeUfH',       # KAA Gent -> 根特
    'ESPN-3101': 'PITCH-t_4L4qT5',       # FC Nordsjælland -> 北西兰
    'ESPN-620': 'PITCH-t_1XFW8M',        # SK Brann -> 布兰
    'ESPN-3024': 'PITCH-t_3yN3O4',       # FC Thun -> 图恩
    'ESPN-13083': 'PITCH-t_3A3W9Z',      # Hapoel Be'er -> 贝尔谢巴夏普尔
    'ESPN-11505': 'PITCH-t_4E67Fm',      # Jagiellonia Bialystok -> 雅盖隆尼亚
    'ESPN-3746': 'PITCH-t_0qB4tc',       # SK Sturm Graz -> 格拉茨风暴
    'ESPN-2790': 'PITCH-t_2Mf10x',       # RB Salzburg -> 萨尔茨堡
    'ESPN-936': 'PITCH-t_11R95l',        # Sint-Truidense -> St.Truiden（圣特赖登）
}

# 2 支独立欧战 ESPN 球队（无对应 PITCH-* 主档案），固化标准中文名与国家
CONFIRMED_EURO_ESPN_TEAMS = {
    'ESPN-2290': ('塞尔维亚', '贝尔格莱德红星', 'Red Star Belgrade'),
    'ESPN-987': ('挪威', '利勒斯特罗姆', 'Lillestrom'),
}

# 5 支历史降级德乙队的 5Dollar ID 绑定（消除 team_name_cache 审计缺失告警）
LEGACY_DE2_HISTORY_FIVEDOLLAR_LINKS = {
    'ESPN-128': ('1327225938', 'Hansa Rostock'),
    'ESPN-3769': ('4029503728', 'Wehen SV'),
}
LEGACY_DE2_5D_TEAMS = (
    ('5D-756159155', '2022-23', '桑德豪森', 'Sandhausen', '756159155'),
    ('5D-2691099720', '2024-25', '乌尔姆', 'SSV Ulm 1846', '2691099720'),
    ('5D-3607554427', '2024-25', '雷根斯堡', 'Jahn Regensburg', '3607554427'),
)

# 23 支 BetArchives 英文队名简称（固化写入，避免重跑 sync_teams.py 被覆盖）
BETARCHIVES_ALIASES = (
    # 荷甲
    ('PITCH-t_1cDwJb', '荷甲', 'AZ'),
    ('PITCH-t_0xzKwf', '荷甲', 'Cambuur Leeuwarden'),
    ('PITCH-t_20mGQ4', '荷甲', 'NEC'),
    ('PITCH-t_1jOgDP', '荷甲', 'PSV'),
    # 英冠
    ('PITCH-t_3RXU7k', '英冠', 'Birmingham'),
    ('PITCH-t_1xlP0n', '英冠', 'Blackburn'),
    ('PITCH-t_3x7xvo', '英冠', 'Bolton'),
    ('PITCH-t_1RYJBe', '英冠', 'Cardiff'),
    ('PITCH-t_2JTPLO', '英冠', 'Charlton'),
    ('PITCH-t_0S9tP7', '英冠', 'Derby'),
    ('PITCH-t_45x9GW', '英冠', 'Norwich'),
    ('PITCH-t_3KJoux', '英冠', 'Preston'),
    ('PITCH-t_19qFjE', '英冠', 'QPR'),
    ('PITCH-t_1EHNP6', '英冠', 'Stoke'),
    ('PITCH-t_2SNuEh', '英冠', 'Swansea'),
    ('PITCH-t_2GnleH', '英冠', 'West Brom'),
    ('PITCH-t_4LT5Yy', '英冠', 'West Ham'),
    # 西乙
    ('PITCH-t_3B001j', '西乙', 'AD Ceuta'),
    ('PITCH-t_4FyD35', '西乙', 'Albacete Balompie'),
    ('PITCH-t_3WOEdk', '西乙', 'CD Castellon'),
    ('PITCH-t_09S6wR', '西乙', 'Valladolid'),
    ('PITCH-t_4HU7yw', '西乙', 'Andorra'),
    # 意乙
    ('PITCH-t_0YcbNh', '意乙', 'Verona'),
    # 法乙
    ('PITCH-t_4EnJ8g', '法乙', 'St Etienne'),
)

# 已在主表建档（26/27 国内杯赛 ESPN-*）的 9 支 25/26 降级队：补挂 2025/2026 PitchAPI 来源 ID 与常用别名
LEGACY_2526_PITCH_LINKS = {
    'ESPN-9707': ('德乙', '德国', 't_1p1e9t', 'Fortuna Düsseldorf', ('Fortuna Dusseldorf',)),
    'ESPN-9867': ('德乙', '德国', 't_2CefQe', 'Preussen Münster', ('Preussen Munster',)),
    'ESPN-375': ('英冠', '英格兰', 't_4CU3Gy', 'Leicester City', ('Leicester',)),
    'ESPN-311': ('英冠', '英格兰', 't_2Z7uep', 'Oxford United', ('Oxford',)),
    'ESPN-399': ('英冠', '英格兰', 't_4NQYa9', 'Sheffield Wednesday', ('Sheffield Weds',)),
    'ESPN-4515': ('西乙', '西班牙', 't_3Z00dS', 'CD Mirandes', ('CD Mirandés', 'Mirandes')),
    'ESPN-10629': ('西乙', '西班牙', 't_0cLux8', 'Cultural Leonesa', ()),
    'ESPN-91': ('西乙', '西班牙', 't_4FAdEp', 'Real Zaragoza', ('Zaragoza',)),
    'ESPN-5413': ('西乙', '西班牙', 't_1e0oGi', 'SD Huesca', ('Huesca',)),
}

# 25/26 德乙 fixtures 中的 5Dollar 球队 ID（team_name_cache 尚无这两个 ID）。
LEGACY_2526_FIVEDOLLAR_LINKS = {
    'ESPN-9707': ('3873441986', 'Fortuna Dusseldorf'),
    'ESPN-9867': ('4084579503', 'SC Preussen Munster'),
}

# 纯 2025-26 降级队（9 支）：纳入主表并标注赛季 2025-26、已确认，同时补全 PitchAPI 与 ESPN 来源 ID
LEGACY_2526_TEAMS = (
    ('PITCH-t_2QVYlo', '意乙', '意大利', '斯佩齐亚', 'Spezia', 't_2QVYlo', '4056', 'Spezia', ('Spezia Calcio',)),
    ('PITCH-t_3Sm1py', '意乙', '意大利', '巴里', 'Bari', 't_3Sm1py', '106', 'Bari', ('SSC Bari',)),
    ('PITCH-t_0ovxwu', '意乙', '意大利', '雷吉亚纳', 'Reggiana', 't_0ovxwu', '3942', 'Reggiana', ('AC Reggiana 1919',)),
    ('PITCH-t_0jNGVM', '意乙', '意大利', '佩斯卡拉', 'Pescara', 't_0jNGVM', '3290', 'Pescara', ('Delfino Pescara 1936',)),
    ('PITCH-t_1yTLn3', '法乙', '法国', '亚眠', 'Amiens', 't_1yTLn3', '3335', 'SC Amiens', ('Amiens SC',)),
    ('PITCH-t_3nYPkh', '法乙', '法国', '巴斯蒂亚', 'SC Bastia', 't_3nYPkh', '173', 'Bastia', ()),
    ('PITCH-t_2iAXol', '荷甲', '荷兰', '福伦丹', 'FC Volendam', 't_2iAXol', '2727', 'FC Volendam', ('Volendam',)),
    ('PITCH-t_1L1Qfc', '荷甲', '荷兰', '赫拉克勒斯', 'Heracles', 't_1L1Qfc', '3708', 'Heracles Almelo', ()),
    ('PITCH-t_0BHTxv', '荷甲', '荷兰', '布雷达', 'NAC Breda', 't_0BHTxv', '141', 'NAC Breda', ()),
)


def canonical_team_id(team_id):
    """将已确认的重复球队 ID 归并至标准主 ID。"""
    return TEAM_ID_ALIASES.get(team_id, team_id)


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def refresh_names(conn):
    load_keys()
    if os.getenv('FIVEDOLLAR_API_KEY'):
        client = Client(os.environ['FIVEDOLLAR_API_KEY'])
        for league, league_id in API_LEAGUES.items():
            try:
                data = client.get('/standings', league=league_id, season=SEASON_5D, lang='zh-cn')
                rows = (data.get('data') or {}).get('table') or []
                with conn:
                    for row in rows:
                        team = row.get('team') or {}
                        if team.get('id') and team.get('name'):
                            conn.execute('INSERT OR REPLACE INTO team_name_cache VALUES (?,?,?,?)',
                                         ('5Dollar', str(team['id']), team['name'], league))
                print(f'{league} 5Dollar 中文名 {len(rows)} 条。')
            except APIError as exc:
                print(f'{league} 中文名获取失败：{type(exc).__name__}。')


def apply_chinese_names():
    """把导出表的队名列换成对照表里的标准中文名，查不到的保留原名。"""
    for relative, columns in NAME_COLUMNS.items():
        path = ROOT / 'output' / relative
        if not path.exists():
            continue
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            fields, rows = list(reader.fieldnames), list(reader)
        replaced = 0
        for row in rows:
            league = row.get('联赛') or row.get('赛事') or ''
            for column in columns:
                original = row.get(column) or ''
                new = (translate_fixture(original, league=league) if column == '对阵'
                       else translate_name(original, league=league))
                if new != original:
                    replaced += 1
                row[column] = new
        if columns and replaced:
            write_csv(path, fields, rows)
        print(f'{relative}: 替换 {replaced} 处队名。')
    team_lookup.load_name_map()
    conflicts = getattr(team_lookup, 'NAME_CONFLICTS', [])
    pending = ROOT / 'output' / '分析基础' / '球队中文名冲突.csv'
    # 无论是否有冲突都重写冲突表（为空时仅留表头），避免历史冲突文件残留
    write_csv(pending, ['归一化名称', '候选球队ID', '候选中文名'],
              [{'归一化名称': key, '候选球队ID': '|'.join(ids), '候选中文名': '|'.join(names)}
               for key, ids, names in conflicts])
    if conflicts:
        print(f'有 {len(conflicts)} 个名称对应多个中文名，已写入 {pending.name}。')
    else:
        print(f'球队中文名无冲突，已清空 {pending.name}。')


def refresh_team_ids():
    """按刚生成对照表回填导出表的球队 ID，不改盘口和其他字段。"""
    index = load_team_names()
    if not index:
        return
    for folder in ('五大联赛', '次级联赛'):
        for pattern in ('01_*.csv', '02_*.csv'):
            paths = list((ROOT / 'output' / folder).glob(pattern))
            if len(paths) != 1:
                raise SystemExit(f'{folder} {pattern} 文件数量异常。')
            path = paths[0]
            with path.open(encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                fields, rows = list(reader.fieldnames), list(reader)
            for field in ('主队球队ID', '客队球队ID'):
                if field not in fields:
                    fields.append(field)
            for row in rows:
                row['主队球队ID'] = resolve_team(index, row['联赛'], row['主队']) or row.get('主队球队ID') or ''
                row['客队球队ID'] = resolve_team(index, row['联赛'], row['客队']) or row.get('客队球队ID') or ''
            write_csv(path, fields, rows)
            matched = sum(bool(row['主队球队ID'] and row['客队球队ID']) for row in rows)
            print(f'{folder} {path.name} 主客球队 ID 齐备 {matched}/{len(rows)}。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-names', action='store_true', help='刷新 5Dollar API 球队中文名')
    parser.add_argument('--names-only', action='store_true', help='只把导出表队名换成中文')
    args = parser.parse_args()
    if args.names_only:
        apply_chinese_names()
        return
    existing = {row['球队ID']: row for row in read_csv(MASTER) if row.get('球队ID') not in TEAM_ID_ALIASES}
    old_aliases = read_csv(ALIASES)
    teams, aliases, pending = {}, {}, []
    alias_owner = defaultdict(set)
    for row in old_aliases:
        owner_id = canonical_team_id(row.get('球队ID'))
        if owner_id:
            alias_owner[(row.get('来源'), row.get('来源球队ID'))].add(owner_id)

    def ensure(team_id, league, english='', season=SEASON_LABEL):
        team_id = canonical_team_id(team_id)
        if team_id not in teams:
            old = existing.get(team_id, {})
            teams[team_id] = {'球队ID': team_id, '球队类型': old.get('球队类型') or '俱乐部',
                              '国家': old.get('国家') or LEAGUES.get(league, ''),
                              '赛季': season, '本赛季赛事': old.get('本赛季赛事', ''),
                              '标准中文名': old.get('标准中文名', ''), '标准英文名': old.get('标准英文名', ''),
                              '中文名来源': old.get('中文名来源', ''), '核对状态': old.get('核对状态', '')}
        item = teams[team_id]
        if league:
            leagues = set(filter(None, item['本赛季赛事'].split('|')))
            leagues.add(league)
            item['本赛季赛事'] = '|'.join(sorted(leagues))
        if english and not item['标准英文名']:
            item['标准英文名'] = english
        return item

    def add(team_id, league, source, source_id='', name='', evidence=''):
        team_id = canonical_team_id(team_id)
        if not team_id:
            return
        item = ensure(team_id, league)
        source_id, name = str(source_id or ''), str(name or '').strip()
        if not source_id and not name:
            return
        if source_id:
            owners = alias_owner[(source, source_id)] - {team_id, ''}
            if owners:
                pending.append({'赛事': league, '来源': source, '来源球队ID': source_id, '名称': name,
                                '原因': '来源 ID 对应多个球队', '候选球队ID': '|'.join(sorted(owners | {team_id}))})
                return
            alias_owner[(source, source_id)].add(team_id)
        key = (team_id, source, source_id, name)
        aliases[key] = {'球队ID': team_id, '来源': source, '来源球队ID': source_id,
                        '名称': name, '依据': evidence}
        if re.search(r'[\u4e00-\u9fff]', name) and source == '5Dollar' and not item['标准中文名']:
            item['标准中文名'], item['中文名来源'] = name, '5Dollar API'

    with connect(db_path=DB) as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS team_name_cache (
            source TEXT, source_team_id TEXT, name TEXT, league TEXT,
            PRIMARY KEY(source,source_team_id,name))''')
        if args.refresh_names:
            refresh_names(conn)
        # 来源球队 ID 和比赛关联比单独比较中文译名更可靠。
        pitch_fixtures = defaultdict(list)
        for league, raw in conn.execute("SELECT competition,payload FROM context_raw WHERE source='PitchAPI' "
                                        "AND season=? AND kind='fixture'", (SEASON_PITCH,)):
            if league in LEAGUES:
                pitch_fixtures[league].append(json.loads(raw))
        for league, matches in pitch_fixtures.items():
            for match in matches:
                for side in ('home_team', 'away_team'):
                    team = match.get(side) or {}
                    if team.get('id'):
                        team_id = 'PITCH-' + str(team['id'])
                        ensure(team_id, league, team.get('name') or '')
                        add(team_id, league, 'PitchAPI', team['id'], team.get('name'), '赛季赛程球队 ID')
        # 五大联赛已验证的比赛关联提供跨来源球队 ID。
        sql = """SELECT l.league,e.payload,a.payload,p.payload
                 FROM match_links l
                 JOIN source_raw e ON e.source='ESPN' AND e.source_id=l.espn_id
                 JOIN source_raw a ON a.source='5Dollar' AND a.source_id=l.api_id
                 JOIN pitch_raw p ON p.match_id=l.match_id AND p.kind='fixture'
                 WHERE l.season=?"""
        for league, espn_raw, api_raw, pitch_raw in conn.execute(sql, (SEASON_LABEL,)):
            espn = json.loads(espn_raw)['event']['competitions'][0]['competitors']
            api = json.loads(api_raw)['data']['teams']
            pitch = json.loads(pitch_raw)['raw']['data']
            for side in ('home', 'away'):
                player = next((x for x in espn if x.get('homeAway') == side), {})
                source_team = api.get(side) or {}
                target = pitch.get(side + '_team') or {}
                if not target.get('id'):
                    continue
                team_id = 'PITCH-' + str(target['id'])
                ensure(team_id, league, target.get('name') or '')
                add(team_id, league, 'PitchAPI', target['id'], target.get('name'), '已关联比赛')
                add(team_id, league, 'ESPN', player.get('id'), '', '已关联比赛')
                add(team_id, league, '5Dollar', source_team.get('id'), source_team.get('name'), '已关联比赛')
        # 次级联赛与荷甲沿用已实现的比分、开球时间和球队映射双向核验。
        secondary = read_csv(ROOT / 'output' / '次级联赛' / '02_比赛数据.csv')
        for league in ('英冠', '西乙', '意乙', '德乙', '法乙', '荷甲'):
            rows = [r for r in secondary if r['联赛'] == league and r.get('主队全场进球') != ''
                    and r.get('客队全场进球') != '']
            links = pitch_links(rows, league, pitch_fixtures[league])
            for row in rows:
                match = links.get(row['比赛ID'])
                if not match:
                    continue
                for side, cn in (('home_team', '主队'), ('away_team', '客队')):
                    target = match.get(side) or {}
                    if not target.get('id'):
                        continue
                    team_id = 'PITCH-' + str(target['id'])
                    source = '5Dollar' if league == '德乙' else 'Football-Data'
                    add(team_id, league, source, '', row[cn], '比赛时间、比分及球队双向匹配')
                    if league == '德乙':
                        raw = conn.execute("SELECT raw_json FROM fixtures WHERE fixture_id=?",
                                           (row['比赛ID'].removeprefix('5Dollar-'),)).fetchone()
                        if raw:
                            source_team = json.loads(raw[0]).get('teams', {}).get('home' if cn == '主队' else 'away', {})
                            add(team_id, league, source, source_team.get('id'), source_team.get('name'), '已关联比赛')
        for source, source_id, name, league in conn.execute('SELECT source,source_team_id,name,league FROM team_name_cache'):
            owners = alias_owner.get((source, source_id), set()) - {''}
            if len(owners) == 1:
                add(next(iter(owners)), league, source, source_id, name, 'API 同一球队 ID')

        # 欧战与联赛复用 PitchAPI 球队 ID；不以相近名称合并不同球队。
        for league, raw in conn.execute("SELECT competition,payload FROM context_raw WHERE source='PitchAPI' "
                                        "AND season=? AND kind='fixture' "
                                        "AND competition IN ('欧冠','欧联','欧协联')", (SEASON_PITCH,)):
            match = json.loads(raw)
            for side in ('home_team', 'away_team'):
                team = match.get(side) or {}
                if team.get('id'):
                    team_id = 'PITCH-' + str(team['id'])
                    ensure(team_id, league, team.get('name') or '')
                    add(team_id, league, 'PitchAPI', team['id'], team.get('name'), '欧战赛程球队 ID')
        # 先加载此前手工确认的别名及被归并 ID 的来源 ID，让 ESPN 阵容匹配也能识别跨来源名称写法。
        for row in old_aliases:
            raw_tid = row.get('球队ID')
            tid = canonical_team_id(raw_tid)
            if tid not in teams:
                continue
            if row.get('来源') == '人工确认':
                add(tid, '', '人工确认', row.get('来源球队ID'), row.get('名称'), row.get('依据') or '人工确认')
            elif raw_tid in TEAM_ID_ALIASES and row.get('来源') in ('PitchAPI', 'ESPN'):
                add(tid, '', row['来源'], row.get('来源球队ID'), row.get('名称'), row.get('依据') or '重复球队 ID 归并')
        # ESPN 阵容保存了球队 ID 和英文名；名称只在赛事内唯一时关联。
        names = defaultdict(set)
        loose_names = defaultdict(set)
        global_names = defaultdict(set)
        for row in aliases.values():
            if row['名称']:
                global_names[norm(row['名称'])].add(row['球队ID'])
                for league in teams[row['球队ID']]['本赛季赛事'].split('|'):
                    names[(league, norm(row['名称']))].add(row['球队ID'])
                    lk = loose_key(row['名称'])
                    if lk:
                        loose_names[(league, lk)].add(row['球队ID'])
        # 仅用于 FIFA L2 国脚损耗统计的跨洲国家队赛事不进入球队对照表，避免写入非目标国家队。
        l2_intl_skip = {
            '国际友谊赛', '非洲杯预选赛', '中北美欧国联',
            '南美世预赛', '非洲世预赛', '亚洲世预赛', '中北美世预赛', '世界杯',
        }
        espn_summaries = list(conn.execute("SELECT competition,match_id,payload FROM context_raw "
                                           "WHERE source='ESPN' AND season=? AND kind='summary'", (SEASON_LABEL,)))
        # 先处理联赛阵容，让跨来源球队 ID 先绑定到联赛主 ID，再处理杯赛避免先扫到杯赛误建 ESPN-* 重复档案。
        espn_summaries.sort(key=lambda item: (item[0] not in LEAGUES, item[0], item[1]))
        for name, mid, raw in espn_summaries:
            if name in l2_intl_skip:
                continue
            is_national = name in ('欧国联', '欧洲区世预赛')
            for group in json.loads(raw).get('rosters') or []:
                team = group.get('team') or {}
                text, source_id = team.get('displayName', ''), str(team.get('id') or '')
                mapped_id = canonical_team_id('ESPN-' + source_id) if source_id else ''
                if mapped_id and mapped_id != ('ESPN-' + source_id) and mapped_id in teams:
                    add(mapped_id, name, 'ESPN', source_id, text, '重复球队 ID 归并')
                    continue
                owners = alias_owner.get(('ESPN', source_id), set()) - {''}
                candidates = names.get((name, norm(text)), set())
                if not candidates and text:
                    candidates = loose_names.get((name, loose_key(text)), set())
                if len(owners) == 1:
                    add(next(iter(owners)), name, 'ESPN', source_id, text, '来源球队 ID')
                elif len(candidates) == 1:
                    add(next(iter(candidates)), name, 'ESPN', source_id, text, '同联赛名称唯一')
                elif name not in LEAGUES and source_id:
                    global_matches = set() if is_national else global_names.get(norm(text), set())
                    if len(global_matches) == 1:
                        pending.append({'赛事': name, '来源': 'ESPN', '来源球队ID': source_id,
                                        '名称': text, '原因': '跨赛事名称匹配待核对',
                                        '候选球队ID': next(iter(global_matches))})
                    team_id = 'ESPN-' + source_id
                    item = ensure(team_id, name, text)
                    if is_national:
                        item['球队类型'] = '国家队'
                    add(team_id, name, 'ESPN', source_id, text, 'ESPN 球队 ID')
                elif text:
                    pending.append({'赛事': name, '来源': 'ESPN', '来源球队ID': source_id, '名称': text,
                                    '原因': '名称未唯一匹配', '候选球队ID': '|'.join(sorted(candidates))})

    # 沿用项目原有西甲中文名和英文别名，先确认对应球队唯一。
    for chinese, variants in TEAMS.items():
        possible = {row['球队ID'] for row in aliases.values()
                    if row['名称'] and norm(row['名称']) in {norm(value) for value in variants}
                    and '西甲' in teams[row['球队ID']]['本赛季赛事'].split('|')}
        if len(possible) == 1:
            team_id = next(iter(possible))
            for name in (chinese, *variants):
                add(team_id, '西甲', '项目原有', '', name, '西甲原有名称映射')
        else:
            pending.append({'赛事': '西甲', '来源': '项目原有', '来源球队ID': '', '名称': chinese,
                            '原因': '原有别名未唯一匹配', '候选球队ID': '|'.join(sorted(possible))})
    # 将用户确认的英文简称映射到唯一球队，避免跨球队共用模糊缩写。
    for short, long_name in CONFIRMED.items():
        candidates = {row['球队ID'] for row in aliases.values()
                      if row['名称'] and norm(row['名称']) in (norm(short), norm(long_name))
                      and '英冠' in teams[row['球队ID']]['本赛季赛事'].split('|')}
        if len(candidates) == 1:
            team_id = next(iter(candidates))
            add(team_id, '英冠', '人工确认', '', short, '用户确认')
            add(team_id, '英冠', '人工确认', '', long_name, '用户确认')
        else:
            pending.append({'赛事': '英冠', '来源': '人工确认', '来源球队ID': '', '名称': short + ' / ' + long_name,
                            '原因': '球队未唯一识别', '候选球队ID': '|'.join(sorted(candidates))})
    with connect(db_path=DB) as conn:
        candidates = defaultdict(list)
        for team_id, name, entity in conn.execute(
                "SELECT source_team_id,name,league FROM team_name_cache WHERE source='Wikidata'"):
            team_id = canonical_team_id(team_id)
            if team_id in teams:
                candidates[team_id].append((name, entity))
        entity_owners = defaultdict(set)
        for team_id, values in candidates.items():
            for _, entity in values:
                entity_owners[entity].add(team_id)
        for team_id, values in candidates.items():
            entities = {entity for _, entity in values}
            if len(entities) != 1 or len(entity_owners[next(iter(entities))]) != 1:
                if teams[team_id]['中文名来源'] == 'Wikidata 候选' and teams[team_id]['核对状态'] == '待核对':
                    teams[team_id]['标准中文名'] = ''
                    teams[team_id]['中文名来源'] = ''
                pending.append({'赛事': teams[team_id]['本赛季赛事'], '来源': 'Wikidata',
                                '来源球队ID': '|'.join(sorted(entities)), '名称': teams[team_id]['标准英文名'],
                                '原因': 'Wikidata 实体存在冲突', '候选球队ID': team_id})
                continue
            for name, entity in values:
                add(team_id, '', 'Wikidata', entity.rsplit('/', 1)[-1], name, '英文精确名称和国家唯一匹配，待核对')
            if not teams[team_id]['标准中文名']:
                teams[team_id]['标准中文名'] = sorted(name for name, _ in values)[0]
                teams[team_id]['中文名来源'] = 'Wikidata 候选'
                teams[team_id]['核对状态'] = '待核对'
    # 模型提供的翻译只用于展示和人工复核，不参与自动球队匹配。
    suggestions = {row['英文名']: row['中文候选名']
                   for row in read_csv(ROOT / 'data' / 'reference' / '球队中文名候选.csv')}
    for team_id, team in teams.items():
        name = suggestions.get(team['标准英文名'])
        if not name:
            continue
        add(team_id, '', '模型候选', '', name, '模型翻译，待核对')
        if not team['标准中文名']:
            team['标准中文名'] = name
            team['中文名来源'] = '模型候选'
            team['核对状态'] = '待核对'
    # 保存过的本赛季及历史已确认球队不因上游临时缺记录而消失（已被归并的重复 ID 不再保留）。
    for team_id, row in existing.items():
        if team_id not in teams and team_id not in TEAM_ID_ALIASES and (
            row.get('赛季') in (SEASON_LABEL, '2025-26', '2024-25', '2023-24', '2022-23')
        ):
            teams[team_id] = dict(row)
    # 固化 23 支 BetArchives 英文简称，确保重跑不会丢失。
    for team_id, league, short_name in BETARCHIVES_ALIASES:
        if team_id in teams:
            add(team_id, league, 'BetArchives', '', short_name, 'BetArchives常用简称')
    # 为已在主表的 9 支 25/26 降级队（26/27 国内杯赛 ESPN-*）补挂 2025/2026 PitchAPI ID 与常用别名。
    for team_id, (league, country, pitch_id, pitch_name, extra_names) in LEGACY_2526_PITCH_LINKS.items():
        if team_id in teams:
            if not teams[team_id]['国家']:
                teams[team_id]['国家'] = country
            add(team_id, '', 'PitchAPI', pitch_id, pitch_name, '2025-26 历史降级队 PitchAPI ID')
            for extra in extra_names:
                add(team_id, '', '人工确认', '', extra, '2025-26 历史降级队常用别名')
    for team_id, (source_id, name) in {**LEGACY_2526_FIVEDOLLAR_LINKS, **LEGACY_DE2_HISTORY_FIVEDOLLAR_LINKS}.items():
        if team_id in teams:
            add(team_id, '德乙', '5Dollar', source_id, name, '历史德乙 fixtures 球队 ID')
    for team_id, season, zh_name, en_name, fd_id in LEGACY_DE2_5D_TEAMS:
        item = ensure(team_id, '德乙', en_name, season=season)
        item['国家'] = item['国家'] or '德国'
        item['标准中文名'] = item['标准中文名'] or zh_name
        item['中文名来源'] = item['中文名来源'] or '人工整理'
        item['核对状态'] = item['核对状态'] or '已确认'
        add(team_id, '德乙', '5Dollar', fd_id, en_name, '历史德乙 fixtures 球队 ID')
        add(team_id, '德乙', '人工确认', '', zh_name, '历史德乙降级队中文名')
    for team_id, (country, zh_name, en_name) in CONFIRMED_EURO_ESPN_TEAMS.items():
        if team_id in teams:
            item = teams[team_id]
            item['国家'] = item['国家'] or country
            item['标准英文名'] = item['标准英文名'] or en_name
            item['标准中文名'] = item['标准中文名'] or zh_name
            item['中文名来源'] = item['中文名来源'] or '人工整理'
            item['核对状态'] = '已确认'
            add(team_id, '', '人工确认', '', zh_name, '欧战球队中文名确认')
    # 纳入 9 支纯 2025-26 降级队（标注赛季 2025-26、已确认，并挂全 PitchAPI/ESPN ID）。
    for team_id, league, country, zh_name, en_name, pitch_id, espn_id, espn_name, extra_names in LEGACY_2526_TEAMS:
        item = ensure(team_id, league, en_name, season='2025-26')
        item['国家'] = item['国家'] or country
        if team_id not in existing:
            item['赛季'] = '2025-26'
        item['标准中文名'] = item['标准中文名'] or zh_name
        item['标准英文名'] = item['标准英文名'] or en_name
        item['中文名来源'] = item['中文名来源'] or '人工整理'
        item['核对状态'] = item['核对状态'] or '已确认'
        add(team_id, league, 'PitchAPI', pitch_id, en_name, '2025-26 历史降级队 PitchAPI ID')
        add(team_id, league, 'ESPN', espn_id, espn_name, '2025-26 历史降级队 ESPN ID')
        add(team_id, league, '人工确认', '', zh_name, '2025-26 历史降级队中文名')
        for extra in extra_names:
            add(team_id, league, '人工确认', '', extra, '2025-26 历史降级队常用别名')
    # 保留用户此前手工确认的别名及已有 Football-Data 英文别名（避免导出表被中文化后重跑丢失英文别名）。
    for row in old_aliases:
        tid = canonical_team_id(row.get('球队ID'))
        if tid in teams and row.get('来源') in ('人工确认', 'Football-Data'):
            add(tid, '', row['来源'], row.get('来源球队ID'), row.get('名称'), row.get('依据') or row['来源'])
    for row in teams.values():
        if not row['标准中文名'] or row['核对状态'] == '待核对':
            pending.append({'赛事': row['本赛季赛事'], '来源': '球队主表', '来源球队ID': '',
                            '名称': row['标准英文名'], '原因': '缺少已确认中文名', '候选球队ID': row['球队ID']})
    differences = []
    for team_id, team in teams.items():
        for alias in aliases.values():
            name = alias['名称']
            if (alias['球队ID'] == team_id and re.search(r'[\u4e00-\u9fff]', name)
                    and team['标准中文名'] and name != team['标准中文名']):
                differences.append({'球队ID': team_id, '赛事': team['本赛季赛事'],
                                    '标准英文名': team['标准英文名'], '当前中文名': team['标准中文名'],
                                    '其他中文名': name, '名称来源': alias['来源'],
                                    '来源球队ID': alias['来源球队ID'], '依据': alias['依据']})
    master_fields = ['球队ID', '球队类型', '国家', '赛季', '本赛季赛事', '标准中文名', '标准英文名', '中文名来源', '核对状态']
    alias_fields = ['球队ID', '来源', '来源球队ID', '名称', '依据']
    pending_fields = ['赛事', '来源', '来源球队ID', '名称', '原因', '候选球队ID']
    unique_pending = {tuple(row[field] for field in pending_fields): row for row in pending}
    write_csv(MASTER, master_fields, sorted(teams.values(), key=lambda r: (r['国家'], r['标准英文名'], r['球队ID'])))
    write_csv(ALIASES, alias_fields, sorted(aliases.values(), key=lambda r: (r['球队ID'], r['来源'], r['名称'], r['来源球队ID'])))
    write_csv(ROOT / 'output' / '分析基础' / '球队待核对.csv', pending_fields, list(unique_pending.values()))
    write_csv(ROOT / 'output' / '分析基础' / '球队中文名差异.csv',
              ['球队ID', '赛事', '标准英文名', '当前中文名', '其他中文名', '名称来源', '来源球队ID', '依据'],
              differences)
    print(f'球队 {len(teams)} 支，中文名 {sum(bool(r["标准中文名"]) for r in teams.values())} 支，'
          f'别名/来源 ID {len(aliases)} 条，待核对 {len(unique_pending)} 条。')
    refresh_team_ids()


if __name__ == '__main__':
    main()

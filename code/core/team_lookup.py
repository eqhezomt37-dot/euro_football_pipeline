"""读取球队对照表，仅返回唯一匹配的球队 ID。"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import csv
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


# 非 NFKD 分解的欧洲特殊拉丁字母统一折叠为 ASCII 等价形式
_LATIN_FOLD = str.maketrans({
    'ß': 'ss', 'ø': 'o', 'æ': 'ae', 'ł': 'l',
    'đ': 'd', 'œ': 'oe', 'ı': 'i', 'ð': 'd', 'þ': 'th',
})


def fold_latin(value):
    """统一转小写、折叠特殊拉丁字母并去除组合重音。"""
    text = str(value or '').casefold().translate(_LATIN_FOLD)
    text = unicodedata.normalize('NFKD', text)
    return ''.join(ch for ch in text if not unicodedata.combining(ch))


def name_key(value):
    return ''.join(char for char in fold_latin(value) if char.isalnum())


def normalize_person_name(name):
    """去掉常见头衔前后缀，折叠重音与特殊字符，并把连字符/标点视作空格。"""
    text = fold_latin(name).strip()
    text = re.sub(r'^(?:dr|mr|mrs|ms|miss|prof)\.?\s+', '', text)
    text = re.sub(r'\s+(?:jr|sr)\.?$', '', text)
    text = re.sub(r'[^0-9a-z\u4e00-\u9fff]+', ' ', text)
    return ' '.join(text.split())


# 各来源对同一支球队会加 FC/CD/SV/USL/SBV 这类前后缀，比对时先去掉
GENERIC_TOKENS = {
    'fc', 'cf', 'cd', 'ad', 'sc', 'ac', 'afc', 'us', 'as', 'rc', 'club', 'the',
    'de', 'real', 'sp', 'sporting', 'balompie', 'foot', 'football',
    'usl', 'sbv', 'acd', 'rcd', 'sv', 'tsv', 'vfb', 'vfl', 'fsv', 'ssv',
    'spvgg', 'sg', 'tsg', 'mfc', 'stade', 'olympique', 'calcio', 'losc',
    'kaa', 'sk', 'fk', 'aif', 'ud', 'sd', 'ca', 'cp', 'vv', 'nv',
    'sm', 'es', 'cs', 'ksv', 'ssc', 'ss', 'acf', 'bc', 'cfc', 'uc', 'usd',
    'bsc', 'ea', 'sco', 'ogc', 'hsc', 'af', 'estac', 'aj', 'racing', 'deportivo', 'rb',
}
TEAM_ABBREV_MAP = {
    'utd': 'united',
    'sheff': 'sheffield',
    'wed': 'wednesday',
    'weds': 'wednesday',
    'ath': 'athletic',
    'st': 'saint',
}


def loose_key(value):
    """去掉括号缩写、通用前后缀与纯数字并展开常见缩写，用于跨来源宽松比对。"""
    plain = fold_latin(value)
    plain = re.sub(r'\([^)]*\)', ' ', plain)
    plain = ''.join(char if char.isascii() and char.isalnum() else ' ' for char in plain)
    tokens = [TEAM_ABBREV_MAP.get(token, token) for token in plain.split()]
    filtered = [token for token in tokens if token not in GENERIC_TOKENS and not token.isdigit()]
    return ''.join(filtered) or ''.join(tokens)


def source_team_key(source, source_id):
    """给来源球队 ID 加显式命名空间，避免相同裸数字跨源撞车。"""
    if isinstance(source_id, bool) or source_id in (None, ''):
        raise ValueError('source team ID is required')
    identifier = str(source_id).strip()
    if not identifier:
        raise ValueError('source team ID is required')
    if ':' in identifier:
        namespace, raw_id = identifier.split(':', 1)
        if not namespace or not raw_id or (source and namespace.casefold() != str(source).strip().casefold()):
            raise ValueError('source team ID namespace does not match source')
    else:
        if not isinstance(source, str) or not source.strip():
            raise ValueError('bare source team ID requires an explicit source')
        namespace, raw_id = source.strip(), identifier
    return f'{namespace.casefold()}:{raw_id}'


def load_team_names():
    master = ROOT / 'data' / 'reference' / '球队对照.csv'
    aliases_path = ROOT / 'data' / 'reference' / '球队别名.csv'
    index = defaultdict(set)
    if not master.exists() or not aliases_path.exists():
        return index
    with master.open(encoding='utf-8-sig', newline='') as stream:
        teams = {row['球队ID']: row for row in csv.DictReader(stream)}
    for team_id, row in teams.items():
        if row.get('核对状态') == '已确认':
            chinese = name_key(row.get('标准中文名'))
            if chinese:
                for league in row['本赛季赛事'].split('|'):
                    if league:
                        index[(league, chinese)].add(team_id)
    with aliases_path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            name, team_id = name_key(row['名称']), row['球队ID']
            # 候选译名须人工确认后才参与自动匹配。
            if name and team_id in teams and '待核对' not in row.get('依据', ''):
                for league in teams[team_id]['本赛季赛事'].split('|'):
                    if league:
                        index[(league, name)].add(team_id)
    return index


def resolve_team(index, league, name):
    matches = index.get((league, name_key(name)), set())
    return next(iter(matches)) if len(matches) == 1 else None


# 名称 → 标准中文名的缓存与冲突记录，只在首次调用时读表
_NAME_MAP = None
_TYPE_MAP = None
_COUNTRY_MAP = None
_DISPLAY_NAMES = None
NAME_CONFLICTS = []

# 国际/国家队赛事集合：用于跨类型同名消歧（如 Andorra 国家队 vs 西乙 FC Andorra）
INTL_LEAGUES = {
    '欧国联', '欧国联A', '欧国联B', '欧国联C', '欧国联D', '中北美欧国联',
    '欧洲杯', '欧洲杯2024', '欧洲杯2024预选赛', '欧预赛',
    '世界杯', '世界杯2022', '世界杯2026',
    '世预赛', '世欧预', '世预赛附加赛', '欧洲区世预赛', '南美世预赛',
    '亚洲世预赛', '非洲世预赛', '中北美世预赛',
    '美洲杯', '非洲杯', '非洲杯预选赛', '亚洲杯', '国际友谊赛', '国际赛', '友谊赛',
}

# 国内联赛/杯赛 → 所属国家：避免升降机球队因“本赛季赛事”跨级别变动而匹配失败
LEAGUE_TO_COUNTRY = {
    '英超': '英格兰', '英冠': '英格兰', '英甲': '英格兰', '英乙': '英格兰',
    '英足总杯': '英格兰', '英格兰足总杯': '英格兰', '足总杯': '英格兰',
    '英联赛杯': '英格兰', '英格兰联赛杯': '英格兰', '英联杯': '英格兰', '联赛杯': '英格兰',
    '西甲': '西班牙', '西乙': '西班牙', '国王杯': '西班牙', '西国王杯': '西班牙',
    '德甲': '德国', '德乙': '德国', '德国杯': '德国',
    '意甲': '意大利', '意乙': '意大利', '意大利杯': '意大利', '意杯': '意大利',
    '法甲': '法国', '法乙': '法国', '法国杯': '法国',
    '荷甲': '荷兰', '荷乙': '荷兰',
    '葡超': '葡萄牙',
}


def _infer_team_country(row):
    """优先取对照表国家列，缺失时从本赛季赛事反推所属国家。"""
    country = (row.get('国家') or '').strip()
    if country:
        return country
    for lg in (row.get('本赛季赛事') or '').split('|'):
        mapped = LEAGUE_TO_COUNTRY.get(lg.strip())
        if mapped:
            return mapped
    return ''


def load_name_map():
    """构建 归一化名称 → 标准中文名 的映射（含按国家/按类型消歧索引）。

    同一名称对应多个来源球队时，只要这些球队的中文名一致就直接采用，中文名不一致的记为冲突。
    再用去掉 FC/CD/Real 这类通用词的宽松名称补一层，解决 CD Castellon 与 Castellón 的写法差异。
    """
    global _NAME_MAP, _TYPE_MAP, _COUNTRY_MAP, NAME_CONFLICTS
    if _NAME_MAP is not None:
        return _NAME_MAP
    master = ROOT / 'data' / 'reference' / '球队对照.csv'
    aliases_path = ROOT / 'data' / 'reference' / '球队别名.csv'
    teams = {}
    if master.exists():
        with master.open(encoding='utf-8-sig', newline='') as stream:
            teams = {row['球队ID']: row for row in csv.DictReader(stream)}
    owners, names, alias_rows = defaultdict(set), defaultdict(set), []
    by_type_exact, by_country_exact = defaultdict(set), defaultdict(set)
    by_type_loose, by_country_loose = defaultdict(set), defaultdict(set)
    if aliases_path.exists():
        with aliases_path.open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                key = name_key(row['名称'])
                if not key:
                    continue
                tid = row['球队ID']
                alias_rows.append((row['名称'], tid))
                owners[key].add(tid)
                trow = teams.get(tid) or {}
                chinese = trow.get('标准中文名', '').strip()
                if chinese:
                    names[key].add(chinese)
                    ttype = (trow.get('球队类型') or '').strip()
                    if ttype:
                        by_type_exact[(ttype, key)].add(chinese)
                        lk = loose_key(row['名称'])
                        if lk:
                            by_type_loose[(ttype, lk)].add(chinese)
                    country = _infer_team_country(trow)
                    if country and ttype == '俱乐部':
                        by_country_exact[(country, key)].add(chinese)
                        lk = loose_key(row['名称'])
                        if lk:
                            by_country_loose[(country, lk)].add(chinese)
    mapping, conflicts = {}, []
    for key, team_ids in owners.items():
        candidates = names.get(key, set())
        if len(candidates) == 1:
            mapping[key] = next(iter(candidates))
        elif len(candidates) > 1:
            # 国家队与俱乐部跨类型同名且各自类型内中文名唯一时，属于合法重名，
            # 不写入无赛事上下文的全局映射，也不记为冲突，交由 league 上下文消歧。
            by_type = defaultdict(set)
            for tid in team_ids:
                row = teams.get(tid) or {}
                cn = row.get('标准中文名', '').strip()
                if cn:
                    by_type[row.get('球队类型') or ''].add(cn)
            if len(by_type) > 1 and all(len(v) == 1 for v in by_type.values()):
                continue
            conflicts.append((key, sorted(team_ids), sorted(candidates)))
    # 宽松名称只作兜底，中文名不一致时不写入，避免把不同球队混在一起
    loose = defaultdict(set)
    for alias, team_id in alias_rows:
        chinese = (teams.get(team_id) or {}).get('标准中文名', '').strip()
        key = loose_key(alias)
        if key and chinese:
            loose[key].add(chinese)
    for key, candidates in loose.items():
        if len(candidates) == 1 and key not in mapping:
            mapping[key] = next(iter(candidates))

    type_map = {k: next(iter(v)) for k, v in by_type_exact.items() if len(v) == 1}
    for k, v in by_type_loose.items():
        if len(v) == 1 and k not in type_map:
            type_map[k] = next(iter(v))

    country_map = {k: next(iter(v)) for k, v in by_country_exact.items() if len(v) == 1}
    for k, v in by_country_loose.items():
        if len(v) == 1 and k not in country_map:
            country_map[k] = next(iter(v))

    _NAME_MAP, _TYPE_MAP, _COUNTRY_MAP, NAME_CONFLICTS = mapping, type_map, country_map, conflicts
    return mapping


def translate_name(name, league=None):
    """把队名换成标准中文名；传了赛事上下文时按 赛事→国家(防升降机)→类型(国家队/俱乐部) 依次消歧。"""
    if not name:
        return name
    # 确保全局冲突统计与映射已初始化
    mapping = load_name_map()
    nk = name_key(name)
    lk = loose_key(name)
    if league:
        global _DISPLAY_NAMES
        if _DISPLAY_NAMES is None:
            _DISPLAY_NAMES = load_display_names()
        teams, _, aliases = _DISPLAY_NAMES
        team_id = resolve_team(aliases, league, name)
        if team_id and teams.get(team_id):
            return teams[team_id]
        # 2) 按国内赛事所属国家消歧（避免升降机跨级别后失配）
        country = LEAGUE_TO_COUNTRY.get(league)
        if country and _COUNTRY_MAP:
            hit = _COUNTRY_MAP.get((country, nk)) or (lk and _COUNTRY_MAP.get((country, lk)))
            if hit:
                return hit
        # 3) 按国家队/俱乐部跨类型消歧（解决 Andorra 等跨类型同名）
        expected_type = '国家队' if league in INTL_LEAGUES else '俱乐部'
        if _TYPE_MAP:
            hit = _TYPE_MAP.get((expected_type, nk)) or (lk and _TYPE_MAP.get((expected_type, lk)))
            if hit:
                return hit
    return mapping.get(nk) or (lk and mapping.get(lk)) or name


def translate_fixture(text, league=None):
    """把“客队 at 主队”或“主队 vs 客队”里的两队名都换成中文，分隔符保持不变。"""
    for separator in (' at ', ' vs '):
        if separator in (text or ''):
            left, right = text.split(separator, 1)
            return f'{translate_name(left, league=league)}{separator}{translate_name(right, league=league)}'
    return translate_name(text, league=league)


def load_display_names():
    """按来源球队 ID 和唯一别名查中文显示名，歧义时保留原名。"""
    master = ROOT / 'data' / 'reference' / '球队对照.csv'
    aliases = ROOT / 'data' / 'reference' / '球队别名.csv'
    if not master.exists() or not aliases.exists():
        return {}, {}, {}
    with master.open(encoding='utf-8-sig', newline='') as stream:
        teams = {row['球队ID']: row['标准中文名'] for row in csv.DictReader(stream)}
    ids = defaultdict(set)
    with aliases.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row['来源球队ID'] and row['球队ID'] in teams:
                ids[source_team_key(row['来源'], row['来源球队ID'])].add(row['球队ID'])
    return teams, ids, load_team_names()


def display_team(names, source, source_id, league, name):
    teams, ids, aliases = names
    key = source_team_key(source, source_id) if source_id not in (None, '') else None
    matches = ids.get(key, set()) if key else set()
    team_id = next(iter(matches)) if len(matches) == 1 else None
    if not matches:
        team_id = resolve_team(aliases, league, name)
    return teams.get(team_id) or name


# 手写的西甲中文名与来源别名，sync_teams 生成球队对照表时作为种子。
TEAMS = {
    '阿拉维斯': ('Alaves', 'CD Alaves'),
    '毕尔巴鄂竞技': ('Ath Bilbao', 'Athletic Club', 'Athletic Bilbao'),
    '马德里竞技': ('Ath Madrid', 'Atletico Madrid'),
    '巴塞罗那': ('Barcelona', 'FC Barcelona'),
    '皇家贝蒂斯': ('Betis', 'Real Betis'),
    '塞尔塔': ('Celta', 'Celta Vigo'),
    '埃尔切': ('Elche',),
    '西班牙人': ('Espanol', 'Espanyol'),
    '赫塔费': ('Getafe',),
    '拉科鲁尼亚': ('La Coruna', 'Deportivo A Coruna', 'Deportivo La Coruna'),
    '莱万特': ('Levante',),
    '马拉加': ('Malaga',),
    '奥萨苏纳': ('Osasuna',),
    '桑坦德竞技': ('Santander', 'Racing Santander'),
    '皇家马德里': ('Real Madrid',),
    '塞维利亚': ('Sevilla',),
    '皇家社会': ('Sociedad', 'Real Sociedad'),
    '瓦伦西亚': ('Valencia',),
    '巴列卡诺': ('Vallecano', 'Rayo Vallecano'),
    '比利亚雷亚尔': ('Villarreal',),
}

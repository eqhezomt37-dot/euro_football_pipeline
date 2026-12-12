"""球探网（zq.titan007.com）公开赛程 match_id 映射与角球盘口解析框架。

严格合规边界：
1. 仅访问公开免登录的 zq.titan007.com 赛程页/JS 数据与本地 SQLite 数据库；
2. 绝不绕过登录、绝不读取浏览器 Cookie、绝不请求需登录的 vip.titan007.com；
3. 绝不修改 source_raw、fixture_odds、web_odds_5d；仅只读查询 source_raw，
   并向独立表 titan_corner_odds 建表/写入。
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = ROOT / 'code'
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.common import (
    FIVEDOLLAR_CUPS,
    FIVEDOLLAR_LEAGUES,
    SEASON_LABEL,
    connect,
    normalize_season,
    write_with_retry,
)
from core.team_lookup import loose_key, name_key, translate_name

DB_PATH = ROOT / 'data' / 'europe_football.sqlite3'
MAP_OUT_PATH = ROOT / 'data' / 'runtime' / 'titan_886_map.json'
PROFILE_DIR = ROOT / 'data' / 'runtime' / 'titan_browser_profile'
SCHEDULE_CACHE_DIR = ROOT / 'data' / 'raw' / 'titan_schedules'
SCHEDULE_CACHE_TTL_SEC = 12 * 3600  # 当前赛季公开赛程缓存有效期（12 小时）

# 球探公开联赛 ID 与项目标准联赛名映射（2025-2026 赛季五大联赛，保持向后兼容）
TITAN_LEAGUE_IDS: dict[int, str] = {
    36: '英超',
    34: '意甲',
    8: '德甲',
    31: '西甲',
    11: '法甲',
}
# 球探公开欧战杯赛 ID（对应 /cn/CupMatch/{season}/{id}.html 与 c{id}.js）
TITAN_CUP_IDS: dict[int, str] = {
    103: '欧冠',
    113: '欧联',
    2187: '欧协联',
}
# 实测确认的扩展赛事映射（五大联赛 + 7 个非五大欧洲联赛含葡超 + 3 项欧战，共 15 项）
ALL_TITAN_LEAGUE_IDS: dict[int, str] = {
    **TITAN_LEAGUE_IDS,
    37: '英冠',
    33: '西乙',
    40: '意乙',
    9: '德乙',
    12: '法乙',
    16: '荷甲',
    23: '葡超',
    **TITAN_CUP_IDS,
}


def _fivedollar_id_to_league() -> dict[int, str]:
    """合并联赛与杯赛 5Dollar ID 映射，将旧名欧协联22/23 统一归入欧协联以便与球探 2187 对齐。"""
    mapping = {lid: lg for lg, lid in FIVEDOLLAR_LEAGUES.items()}
    for lg, lid in FIVEDOLLAR_CUPS.items():
        mapping[lid] = '欧协联' if lg == '欧协联22/23' else lg
    return mapping
SEASON_TITAN = '2025-2026'
SEASON_5D = '25/26'
REQUEST_INTERVAL_SEC = 1.6  # 礼貌请求间隔 >= 1.5s

# 跨来源队名兜底别名（归一化为标准中文名，覆盖常见缩写与译名差异）
EXTRA_TEAM_ALIASES: dict[str, str] = {
    'manunited': '曼联', 'manutd': '曼联', 'manchesterunited': '曼联',
    'mancity': '曼城', 'manchestercity': '曼城',
    'nottmforest': '诺丁汉森林', 'nottinghamforest': '诺丁汉森林',
    'wolves': '狼队', 'wolverhampton': '狼队', 'wolverhamptonwanderers': '狼队',
    'westham': '西汉姆联', 'westhamunited': '西汉姆联',
    'newcastle': '纽卡斯尔联', 'newcastleunited': '纽卡斯尔联',
    'leeds': '利兹联', 'leedsunited': '利兹联',
    'tottenham': '托特纳姆热刺', 'tottenhamhotspur': '托特纳姆热刺', 'spurs': '托特纳姆热刺',
    'brighton': '布莱顿', 'brightonhovealbion': '布莱顿',
    'crystalpalace': '水晶宫', 'astonvilla': '阿斯顿维拉',
    'parissg': '巴黎圣日耳曼', 'psg': '巴黎圣日耳曼', 'parissaintgermain': '巴黎圣日耳曼',
    'parisfc': '巴黎FC',
    'marseille': '马赛', 'olympiquedemarseille': '马赛',
    'lyon': '里昂', 'olympiquelyonnais': '里昂',
    'monaco': '摩纳哥', 'asmonaco': '摩纳哥',
    'brest': '布雷斯特', 'stadebrestois': '布雷斯特',
    'rennes': '雷恩', 'staderennais': '雷恩',
    'strasbourg': '斯特拉斯堡', 'rcstrasbourg': '斯特拉斯堡',
    'lens': '朗斯', 'rclens': '朗斯',
    'lille': '里尔', 'losclille': '里尔',
    'mgladbach': '门兴格拉德巴赫', 'borussiamgladbach': '门兴格拉德巴赫',
    'monchengladbach': '门兴格拉德巴赫',
    'dortmund': '多特蒙德', 'borussiadortmund': '多特蒙德',
    'stuttgart': '斯图加特', 'vfbstuttgart': '斯图加特',
    'leverkusen': '勒沃库森', 'bayerleverkusen': '勒沃库森',
    'einfrankfurt': '法兰克福', 'eintrachtfrankfurt': '法兰克福',
    'fckoln': '科隆', 'koln': '科隆', 'cologne': '科隆',
    'rbleipzig': '莱比锡RB', 'leipzig': '莱比锡RB',
    'bayernmunich': '拜仁慕尼黑', 'bayernmunchen': '拜仁慕尼黑', 'bayern': '拜仁慕尼黑',
    'stpauli': '圣保利', 'heidenheim': '海登海姆', 'mainz': '美因茨', 'mainz05': '美因茨',
    'augsburg': '奥格斯堡', 'freiburg': '弗赖堡', 'hoffenheim': '霍芬海姆',
    'werderbremen': '云达不莱梅', 'bremen': '云达不莱梅',
    'unionberlin': '柏林联合', 'wolfsburg': '沃尔夫斯堡', 'hamburg': '汉堡', 'hamburgersv': '汉堡',
    'athbilbao': '毕尔巴鄂竞技', 'athleticclub': '毕尔巴鄂竞技', 'athleticbilbao': '毕尔巴鄂竞技',
    'athmadrid': '马德里竞技', 'atleticomadrid': '马德里竞技',
    'espanol': '西班牙人', 'espanyol': '西班牙人',
    'sociedad': '皇家社会', 'realsociedad': '皇家社会',
    'vallecano': '巴列卡诺', 'rayovallecano': '巴列卡诺',
    'oviedo': '奥维耶多', 'realoviedo': '奥维耶多',
    'celta': '塞尔塔', 'celtavigo': '塞尔塔',
    'betis': '皇家贝蒂斯', 'realbetis': '皇家贝蒂斯',
    'inter': '国际米兰', 'intermilan': '国际米兰', 'internazionale': '国际米兰',
    'milan': 'AC米兰', 'acmilan': 'AC米兰',
    'verona': '维罗纳', 'hellasverona': '维罗纳',
    'roma': '罗马', 'asroma': '罗马', 'lazio': '拉齐奥',
    'southampton': '南安普顿', '南安普敦': '南安普顿',
    'oxfordunited': '牛津联', 'oxford': '牛津联',
    'sheffieldwednesday': '谢周三',
    'qpr': '女王公园巡游者', 'queensparkrangers': '女王公园巡游者',
    'westbrom': '西布罗姆维奇', 'westbromwich': '西布罗姆维奇', 'westbromwichalbion': '西布罗姆维奇',
    'ipswich': '伊普斯维奇', 'ipswichtown': '伊普斯维奇',
    'leicester': '莱斯特城', 'leicestercity': '莱斯特城',
    'dunkerque': '敦刻尔克',
    'laval': '拉瓦勒', 'stadelavallois': '拉瓦勒',
    'virtusentella': '恩特拉',
    'frosinone': '弗洛西诺尼', '弗洛西诺尼': '弗洛西诺尼',
    'preubenmunster': '普鲁士明斯特', 'preussenmunster': '普鲁士明斯特',
    'nac': '布雷达', 'nacbreda': '布雷达',
    'excelsior': '鹿特丹精英', 'excelsiorsbv': '鹿特丹精英',
    'twente': '特温特', 'twenteenschede': '特温特',
    'nec': '奈梅亨', 'necnijmegen': '奈梅亨',
    'az': '阿尔克马尔', 'azalkmaar': '阿尔克马尔',
    'psv': '埃因霍温', 'psveindhoven': '埃因霍温',
    'heracles': '赫拉克勒斯', 'heraclesalmelo': '赫拉克勒斯',
    'heerenveen': '海伦芬', 'scheerenveen': '海伦芬', 'volendam': '福伦丹', 'groningen': '格罗宁根',
    'utrecht': '乌德勒支', 'fcutrecht': '乌德勒支', 'ajax': '阿贾克斯', 'afcajax': '阿贾克斯',
    'peczwolle': '兹沃勒', 'fctwente': '特温特',
    'rkcwaalwijk': '瓦尔韦克', 'rkc': '瓦尔韦克', 'waalwijk': '瓦尔韦克',
    'vitessearnhem': '维特斯', 'vitesse': '维特斯',
    # 葡超跨源队名别名
    'sportingcp': '葡萄牙体育', 'sporting': '葡萄牙体育', '葡萄牙体育': '葡萄牙体育',
    'vitoriaguimaraes': '吉马良斯', 'guimaraes': '吉马良斯', '吉马良斯': '吉马良斯',
    'nacionaldamadeira': '葡萄牙国民', 'nacional': '葡萄牙国民', '葡萄牙国民': '葡萄牙国民',
    'estreladaamadora': '阿马多拉', 'estrelaamadora': '阿马多拉', '阿马多拉': '阿马多拉',
    'avsfutebolsad': 'AVS俱乐部', 'avs': 'AVS俱乐部', 'avs俱乐部': 'AVS俱乐部',
    'casapiaac': '卡萨比亚', 'casapia': '卡萨比亚', '卡萨比亚': '卡萨比亚',
    'sportingbraga': '布拉加', 'braga': '布拉加',
    'boavistafc': '博阿维斯塔', 'boavista': '博阿维斯塔',
    # 英冠 / 法乙 / 西乙 / 德甲德乙 / 意甲补充别名
    'plymouthargyle': '普利茅斯', 'plymouth': '普利茅斯',
    'huddersfieldtown': '哈德斯菲尔德', 'huddersfield': '哈德斯菲尔德',
    'rotherhamunited': '罗瑟汉姆', 'rotherham': '罗瑟汉姆',
    'wiganathletic': '维冈竞技', 'wigan': '维冈竞技',
    'sunderlandafc': '桑德兰', 'sunderland': '桑德兰',
    'sheffieldunited': '谢菲尔德联', 'sheffutd': '谢菲尔德联', '谢菲尔德联队': '谢菲尔德联',
    'sheffwed': '谢周三', 'oxfordutd': '牛津联',
    'chamoisniortais': '尼奥特', 'niort': '尼奥特',
    'stadelavalloismfc': '拉瓦勒',
    'ibizaeivissa': '伊维萨', 'udibiza': '伊维萨', 'ibiza': '伊维萨',
    'andorrafc': '安道尔FC', 'fcandorra': '安道尔FC', 'andorra': '安道尔FC',
    'heidenheimer': '海登海姆',
    'ac米兰': 'AC米兰',
    # 欧冠 / 欧联 / 欧协联跨源队名别名
    'aeppaphos': '帕福斯', 'pafosfc': '帕福斯', 'pafos': '帕福斯', 'aep帕福斯': '帕福斯',
    'rapidwien': '维也纳快速', 'rapidvienna': '维也纳快速',
    'legiawarszawa': '华沙莱吉亚', 'legiawarsaw': '华沙莱吉亚',
    'djurgardens': '尤尔加登', 'djurgarden': '尤尔加登',
    'rijeka': '里耶卡', 'hnkrijeka': '里耶卡',
    'nkolimpijaljubljana': '卢布尔雅那奥林匹亚', 'olimpijaljubljana': '卢布尔雅那奥林匹亚',
    'kfdritagjilan': '德利塔', 'kfdrita': '德利塔', 'drita': '德利塔',
    'hskzrinjskimostar': '日林斯基', 'zrinjskimostar': '日林斯基',
    'fkshkendija79': '斯肯迪亚', 'shkendijatetovo': '斯肯迪亚', 'shkendija': '斯肯迪亚',
    'heartofmidlothian': '哈茨', 'hearts': '哈茨',
    'hacken': '赫根', 'bkhacken': '赫根',
    'glasgowrangers': '格拉斯哥流浪者', 'rangers': '格拉斯哥流浪者',
    'paoksaloniki': '塞萨洛尼基', 'paoksalonika': '塞萨洛尼基', 'paok': '塞萨洛尼基',
    'olympiakospiraeus': '奥林匹亚科斯', 'olympiakos': '奥林匹亚科斯', 'olympiacos': '奥林匹亚科斯',
    'fkrigasfutbolaskola': '里加足球学院', 'rigasfs': '里加足球学院', 'rfs': '里加足球学院',
    'backatopola': '巴奇卡托波拉', 'tsc': '巴奇卡托波拉', 'tscbackatopola': '巴奇卡托波拉',
    'nkpublikumcelje': '采列', 'nkcelje': '采列', 'celje': '采列',
    'slaviapraha': '布拉格斯拉维亚', 'slaviaprague': '布拉格斯拉维亚',
    'redbullsalzburg': '萨尔茨堡', 'fcsalzburg': '萨尔茨堡', 'salzburg': '萨尔茨堡',
    'besiktasjk': '贝西克塔斯', 'besiktas': '贝西克塔斯',
    'racinggenk': '亨克', 'genk': '亨克',
}


def ensure_titan_corner_odds(conn: sqlite3.Connection) -> None:
    """确保独立表 titan_corner_odds 存在（全部存港式水位）。"""
    conn.execute(
        '''
        CREATE TABLE IF NOT EXISTS titan_corner_odds (
            titan_match_id INTEGER PRIMARY KEY,
            league TEXT,
            season TEXT,
            kickoff_utc TEXT,
            home_team TEXT,
            away_team TEXT,
            fivedollar_id TEXT,
            bookmaker TEXT,
            corner_ah_open_line REAL,
            corner_ah_open_h REAL,
            corner_ah_open_a REAL,
            corner_ah_close_line REAL,
            corner_ah_close_h REAL,
            corner_ah_close_a REAL,
            corner_ou_open_line REAL,
            corner_ou_open_o REAL,
            corner_ou_open_u REAL,
            corner_ou_close_line REAL,
            corner_ou_close_o REAL,
            corner_ou_close_u REAL,
            corner_ou_half_close_line REAL,
            corner_ou_half_close_o REAL,
            corner_ou_half_close_u REAL,
            raw_json TEXT,
            fetched_at TEXT
        )
        '''
    )


def _bookmaker_priority(name: str) -> int:
    """公司优先级：36* (0) > Crow* (1) > 其余 (2)。"""
    norm = (name or '').strip().casefold()
    if norm.startswith('36') or norm == 'bet365':
        return 0
    if norm.startswith('crow') or norm == '皇冠':
        return 1
    return 2


def _row_bookmaker(row: dict[str, Any]) -> str:
    """从单条盘口行提取公司名。"""
    return str(row.get('bookmaker') or row.get('company') or '').strip()


def pick_bookmaker(
    ah_rows: list[dict[str, Any]],
    ou_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """按 `36* > Crow* > 其余` 优先级挑选角球盘口公司。

    规则：
    1. 优先挑选**同时覆盖让角（ah_rows）与大小角（ou_rows）**的同一家公司；
       若存在多家同时覆盖，按 `36* > Crow* > 其余` 及首次出现顺序选取最优。
    2. 若没有同时覆盖的同一家公司，则让角与大小角各自按 `36* > Crow* > 其余` 独立回退。
    """
    ah_by_name: dict[str, dict[str, Any]] = {}
    for row in ah_rows or []:
        name = _row_bookmaker(row)
        if name and name not in ah_by_name:
            ah_by_name[name] = row

    ou_by_name: dict[str, dict[str, Any]] = {}
    for row in ou_rows or []:
        name = _row_bookmaker(row)
        if name and name not in ou_by_name:
            ou_by_name[name] = row

    # 1. 查找同时覆盖让角与大小角的公司（按规范名匹配，如 '36*' 与 '36*'）
    common_names = [name for name in ah_by_name if name in ou_by_name]
    if common_names:
        best_name = min(common_names, key=lambda n: _bookmaker_priority(n))
        return {
            'bookmaker': best_name,
            'same_bookmaker': True,
            'ah': ah_by_name[best_name],
            'ou': ou_by_name[best_name],
        }

    # 2. 各自按优先级回退
    best_ah_name = min(ah_by_name, key=lambda n: _bookmaker_priority(n)) if ah_by_name else None
    best_ou_name = min(ou_by_name, key=lambda n: _bookmaker_priority(n)) if ou_by_name else None
    if best_ah_name and best_ou_name:
        label = f'{best_ah_name}|{best_ou_name}'
    else:
        label = best_ah_name or best_ou_name

    return {
        'bookmaker': label,
        'same_bookmaker': False,
        'ah': ah_by_name[best_ah_name] if best_ah_name else None,
        'ou': ou_by_name[best_ou_name] if best_ou_name else None,
    }


def parse_hk_odds(value: Any) -> float | None:
    """解析港式水位字符串/数值，无效值返回 None。"""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text in ('-', '--', 'null', 'None'):
        return None
    try:
        return float(text)
    except ValueError:
        return None


def parse_corner_line(value: Any) -> float | None:
    """解析球探角球盘口线（支持复合盘如 '9.5/10'、'-0.5/1'、'0/0.5'）。

    说明：港式/亚盘复合盘 '-0.5/1' 表示 -0.75（负号作用于整个复合盘）。
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(' ', '')
    if not text or text in ('-', '--', 'null', 'None'):
        return None
    if '/' in text:
        sign = -1.0 if text.startswith('-') else 1.0
        parts = text.lstrip('+-').split('/')
        if len(parts) != 2:
            return None
        try:
            a, b = float(parts[0]), float(parts[1])
        except ValueError:
            return None
        return sign * (a + b) / 2.0
    try:
        return float(text)
    except ValueError:
        return None


def normalize_team(name: str, league: str | None = None) -> str:
    """将英文或中文队名归一化为可用于精确匹配的规范中文名或紧凑键。"""
    raw = (name or '').strip()
    if not raw:
        return ''
    # 1. 先查兜底别名表（支持全名及去通用词键）
    for key in (name_key(raw), loose_key(raw)):
        if key in EXTRA_TEAM_ALIASES:
            return EXTRA_TEAM_ALIASES[key]
    # 2. 查项目主队名映射表
    translated = translate_name(raw, league=league)
    if translated != raw:
        return translated
    # 3. 退回小写去符号键，确保同源英文/中文写法仍可比较
    return loose_key(raw) or name_key(raw) or raw


def _parse_js_array(raw_str: str) -> list[Any]:
    """解析球探 JS 数组字面量（兼容单引号与空槽位如 `,,`）。"""
    try:
        return json.loads(raw_str.replace("'", '"'))
    except Exception:
        fixed = re.sub(r'(?<=[,\[])\s*(?=[,\]])', 'None', raw_str)
        return ast.literal_eval(fixed)


def _iter_titan_match_rows(container: Any) -> list[list[Any]]:
    """递归提取球探 JS 中的单场比赛行，兼容联赛平铺行与杯赛两回合淘汰赛嵌套结构。"""
    rows: list[list[Any]] = []
    if not isinstance(container, list):
        return rows
    # 单场行特征：至少 6 列，第 4 列为 'YYYY-MM-DD HH:MM' 北京时间字符串
    if (
        len(container) >= 6
        and isinstance(container[0], int)
        and isinstance(container[3], str)
        and re.match(r'^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}$', container[3].strip())
    ):
        rows.append(container)
        return rows
    for item in container:
        if isinstance(item, list):
            rows.extend(_iter_titan_match_rows(item))
    return rows


def _parse_titan_schedule_js(
    js_text: str,
    league_name: str,
    season: str = SEASON_TITAN,
    finished_only: bool = False,
) -> list[dict[str, Any]]:
    """解析球探赛程 JS（联赛 s{id}.js 与杯赛 c{id}.js），返回标准化比赛列表。"""
    team_map: dict[int, tuple[str, str]] = {}
    m_team = re.search(r'var\s+arrTeam\s*=\s*(\[.*?\]);', js_text, re.S)
    if m_team:
        arr_team = _parse_js_array(m_team.group(1))
        for item in arr_team:
            if isinstance(item, list) and len(item) >= 4:
                tid = int(item[0])
                cn_name = str(item[1] or '').strip()
                en_name = str(item[3] or '').strip()
                team_map[tid] = (cn_name, en_name)

    norm_season = normalize_season(season)
    matches: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    # 联赛使用 jh["R_<轮次>"]，欧战杯赛使用 jh["G<阶段>"]（跳过积分表 S*）
    for blk_match in re.finditer(r'jh\["((?:R_\d+|G[^"]+))"\]\s*=\s*(\[.*?\]);', js_text, re.S):
        blk_key = blk_match.group(1)
        round_no = int(blk_key[2:]) if blk_key.startswith('R_') and blk_key[2:].isdigit() else 0
        rows = _iter_titan_match_rows(_parse_js_array(blk_match.group(2)))
        for row in rows:
            status = str(row[2] if row[2] is not None else '').strip()
            # 球探赛程 JS 中状态 '-1' 代表已完赛
            if finished_only and status != '-1':
                continue
            try:
                titan_id = int(row[0])
                home_id = int(row[4])
                away_id = int(row[5])
                dt_bj_str = str(row[3] or '').strip()
                if not dt_bj_str or titan_id in seen_ids:
                    continue
                # 球探赛程 JS 时间为北京时间 (UTC+8)，换算为 UTC
                dt_bj = datetime.strptime(dt_bj_str, '%Y-%m-%d %H:%M').replace(
                    tzinfo=timezone(timedelta(hours=8))
                )
            except (TypeError, ValueError):
                continue
            seen_ids.add(titan_id)
            dt_utc = dt_bj.astimezone(timezone.utc)
            home_cn, home_en = team_map.get(home_id, ('', ''))
            away_cn, away_en = team_map.get(away_id, ('', ''))
            matches.append(
                {
                    'titan_match_id': titan_id,
                    'league': league_name,
                    'season': norm_season,
                    'round': round_no,
                    'status': status,
                    'kickoff_utc': dt_utc.isoformat(),
                    'kickoff_ts': dt_utc.timestamp(),
                    'home_cn': home_cn,
                    'home_en': home_en,
                    'away_cn': away_cn,
                    'away_en': away_en,
                }
            )
    return matches


def _to_titan_season(season: str) -> str:
    """将 '2024-25' / '2024-2025' 等写法转为球探 URL 使用的 'YYYY-YYYY'。"""
    norm = normalize_season(season)
    m = re.match(r'^(\d{4})-(\d{2})$', norm)
    if m:
        start = int(m.group(1))
        return f'{start:04d}-{start + 1:04d}'
    return season.strip()


def resolve_leagues(league_arg: str | None) -> dict[int, str]:
    """解析 --leagues 参数（支持 'all'、中文联赛名或球探 ID，逗号分隔；为空时返回五大联赛）。"""
    if not league_arg or not league_arg.strip():
        return dict(TITAN_LEAGUE_IDS)
    if league_arg.strip().lower() == 'all':
        return dict(ALL_TITAN_LEAGUE_IDS)
    name_to_id = {name: lid for lid, name in ALL_TITAN_LEAGUE_IDS.items()}
    resolved: dict[int, str] = {}
    for token in [t.strip() for t in league_arg.split(',') if t.strip()]:
        if token.isdigit():
            lid = int(token)
            if lid not in ALL_TITAN_LEAGUE_IDS:
                raise ValueError(f'未确认的球探联赛 ID: {lid}')
            resolved[lid] = ALL_TITAN_LEAGUE_IDS[lid]
        elif token in name_to_id:
            lid = name_to_id[token]
            resolved[lid] = token
        else:
            raise ValueError(f'未知或未确认的联赛名称: {token}')
    return resolved


def _load_schedule_cache(season_str: str, lid: int, refresh_schedule: bool = False) -> list[dict[str, Any]] | None:
    """读取本地公开赛程缓存；历史已完赛赛季永久有效，当前赛季设 12h TTL。"""
    if refresh_schedule:
        return None
    cache_file = SCHEDULE_CACHE_DIR / f'{season_str}_{lid}.json'
    if not cache_file.is_file():
        return None
    # 当前赛季设置 12 小时过期，历史已完赛赛季命中缓存直接复用
    if normalize_season(season_str) == SEASON_LABEL:
        age_sec = time.time() - cache_file.stat().st_mtime
        if age_sec >= SCHEDULE_CACHE_TTL_SEC:
            return None
    try:
        payload = json.loads(cache_file.read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return None
    if isinstance(payload, dict) and isinstance(payload.get('matches'), list):
        return payload['matches']
    if isinstance(payload, list):
        return payload
    return None


def _save_schedule_cache(season_str: str, lid: int, league_name: str, matches: list[dict[str, Any]]) -> None:
    """原子写入单赛季单联赛公开赛程缓存（UTF-8-SIG JSON）。"""
    SCHEDULE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = SCHEDULE_CACHE_DIR / f'{season_str}_{lid}.json'
    tmp_file = cache_file.with_suffix('.json.tmp')
    payload = {
        'season': season_str,
        'league_id': lid,
        'league': league_name,
        'fetched_at': datetime.now(timezone.utc).isoformat(),
        'matches': matches,
    }
    tmp_file.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8-sig')
    tmp_file.replace(cache_file)


def fetch_titan_schedules_public(
    seasons: list[str] | None = None,
    leagues: dict[int, str] | None = None,
    finished_only: bool = False,
    refresh_schedule: bool = False,
) -> list[dict[str, Any]]:
    """使用无痕无 Cookie 浏览器礼貌访问公开免登录的 zq.titan007.com 赛程页与 JS 接口（支持本地缓存）。"""
    target_seasons = [_to_titan_season(s) for s in (seasons or [SEASON_TITAN])]
    target_leagues = leagues or TITAN_LEAGUE_IDS

    all_matches: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    missing_targets: list[tuple[str, int, str]] = []

    def _collect(parsed_list: list[dict[str, Any]]) -> int:
        added = 0
        for m in parsed_list:
            if finished_only and str(m.get('status') or '') != '-1':
                continue
            tid = int(m['titan_match_id'])
            if tid not in seen_ids:
                seen_ids.add(tid)
                all_matches.append(m)
                added += 1
        return added

    for season_str in target_seasons:
        for lid, league_name in target_leagues.items():
            cached = _load_schedule_cache(season_str, lid, refresh_schedule=refresh_schedule)
            if cached is not None:
                added = _collect(cached)
                print(f'[Titan007] {season_str} {league_name} (id={lid}): 命中本地赛程缓存 {added} 场', flush=True)
            else:
                missing_targets.append((season_str, lid, league_name))

    # 所有目标赛程均命中本地缓存时，完全不启动浏览器，直接返回结果
    if not missing_targets:
        return all_matches

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        # 优先使用系统 Edge 无痕模式（不加载任何用户目录或 Cookie）
        browser = p.chromium.launch(headless=True, channel='msedge')
        context = browser.new_context()
        page = context.new_page()
        try:
            for req_idx, (season_str, lid, league_name) in enumerate(missing_targets):
                if req_idx > 0:
                    time.sleep(REQUEST_INTERVAL_SEC)
                if lid in TITAN_CUP_IDS:
                    cup_url = f'https://zq.titan007.com/cn/CupMatch/{season_str}/{lid}.html'
                    resp_html = page.goto(cup_url, wait_until='domcontentloaded', timeout=25000)
                    if not resp_html or resp_html.status != 200:
                        raise RuntimeError(f'请求公开杯赛页失败: {cup_url} status={resp_html.status if resp_html else None}')
                    html_text = page.content()
                    m_js = re.search(rf'(/jsData/matchResult/{season_str}/c{lid}(?:_\d+)?\.js[^"\']*)', html_text)
                    js_paths = [m_js.group(1) if m_js else f'/jsData/matchResult/{season_str}/c{lid}.js']
                else:
                    league_url = f'https://zq.titan007.com/cn/League/{season_str}/{lid}.html'
                    resp_html = page.goto(league_url, wait_until='domcontentloaded', timeout=25000)
                    if not resp_html or resp_html.status != 200:
                        raise RuntimeError(f'请求公开联赛页失败: {league_url} status={resp_html.status if resp_html else None}')
                    # 部分联赛（如意甲/次级联赛/葡超）访问 /cn/League/{season}/{lid}.html 会被重定向到当前赛季 /cn/SubLeague/{lid}.html，
                    # 需按原赛季补请求 /cn/SubLeague/{season}/{lid}.html 获取历史赛季赛程 JS
                    if season_str not in page.url and '/SubLeague/' in page.url:
                        time.sleep(REQUEST_INTERVAL_SEC)
                        sub_url = f'https://zq.titan007.com/cn/SubLeague/{season_str}/{lid}.html'
                        resp_sub = page.goto(sub_url, wait_until='domcontentloaded', timeout=25000)
                        if not resp_sub or resp_sub.status != 200:
                            raise RuntimeError(f'请求公开子联赛页失败: {sub_url} status={resp_sub.status if resp_sub else None}')

                    arr_sub = page.evaluate('() => Array.isArray(window.arrSubLeague) ? window.arrSubLeague : []')
                    if arr_sub:
                        # SubLeague 类型联赛（如英冠/西乙/意乙/法乙/荷甲/葡超）存在多个子表（常规赛+附加赛），逐一拉取并去重
                        js_paths = [f'/jsData/matchResult/{season_str}/s{lid}_{item[0]}.js' for item in arr_sub if item]
                    else:
                        html_text = page.content()
                        m_js = re.search(rf'(/jsData/matchResult/{season_str}/s{lid}(?:_\d+)?\.js[^"\']*)', html_text)
                        js_paths = [m_js.group(1) if m_js else f'/jsData/matchResult/{season_str}/s{lid}.js']

                # 缓存始终保存全量状态赛程（finished_only=False），返回时再按调用方要求过滤
                league_raw_matches: list[dict[str, Any]] = []
                league_seen_ids: set[int] = set()
                for js_path in js_paths:
                    time.sleep(REQUEST_INTERVAL_SEC)
                    js_url = f'https://zq.titan007.com{js_path}'
                    # 通过页面上下文 fetch 公开静态 JS（自动携带同源公开 Referer）
                    js_text = page.evaluate(
                        """async (url) => {
                            const r = await fetch(url);
                            if (!r.ok) throw new Error('HTTP ' + r.status);
                            return await r.text();
                        }""",
                        js_url,
                    )
                    parsed = _parse_titan_schedule_js(
                        js_text, league_name, season=season_str, finished_only=False
                    )
                    for m in parsed:
                        tid = int(m['titan_match_id'])
                        if tid not in league_seen_ids:
                            league_seen_ids.add(tid)
                            league_raw_matches.append(m)
                _save_schedule_cache(season_str, lid, league_name, league_raw_matches)
                league_count = _collect(league_raw_matches)
                print(f'[Titan007] {season_str} {league_name} (id={lid}): 解析赛程 {league_count} 场', flush=True)
        finally:
            context.close()
            browser.close()
    return all_matches


def load_missing_corner_asian_matches(db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """只读读取 source_raw 中 25/26 赛季缺失 corner_asian 的目标场次（应为 886 场）。"""
    conn = connect(db_path=db_path, readonly=True)
    try:
        rows = conn.execute(
            "SELECT league, source_id, payload FROM source_raw WHERE source='5Dollar' AND season=?",
            (SEASON_5D,),
        ).fetchall()
    finally:
        conn.close()

    missing: list[dict[str, Any]] = []
    for league, source_id, payload_str in rows:
        data = json.loads(payload_str).get('data') or {}
        ca = (data.get('odds') or {}).get('corner_asian')
        has_ca = isinstance(ca, dict) and any(v is not None for v in ca.values())
        if has_ca:
            continue
        teams = data.get('teams') or {}
        home_name = ((teams.get('home') or {}).get('name') or '').strip()
        away_name = ((teams.get('away') or {}).get('name') or '').strip()
        kickoff_utc = (data.get('kickoff_utc') or '').strip()
        dt = datetime.fromisoformat(kickoff_utc)
        missing.append(
            {
                'fivedollar_id': str(source_id),
                'league': league,
                'kickoff_utc': kickoff_utc,
                'kickoff_ts': dt.timestamp(),
                'home_team': home_name,
                'away_team': away_name,
            }
        )
    return missing


def match_titan_ids(
    targets: list[dict[str, Any]],
    titan_matches: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """按联赛 + 队名归一化 + 开赛日期时间差（<= 24h，优先最近时间）精确匹配球探 match_id。"""
    # 按 (league, home_norm, away_norm) 建索引
    index: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for tm in titan_matches:
        league = tm['league']
        home_keys = {normalize_team(tm['home_en'], league), normalize_team(tm['home_cn'], league)} - {''}
        away_keys = {normalize_team(tm['away_en'], league), normalize_team(tm['away_cn'], league)} - {''}
        for hk in home_keys:
            for ak in away_keys:
                index.setdefault((league, hk, ak), []).append(tm)

    matched: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    for item in targets:
        league = item['league']
        hk = normalize_team(item['home_team'], league)
        ak = normalize_team(item['away_team'], league)
        candidates = index.get((league, hk, ak), [])
        best = None
        best_diff = float('inf')
        for cand in candidates:
            diff_hours = abs(cand['kickoff_ts'] - item['kickoff_ts']) / 3600.0
            if diff_hours <= 24.0 and diff_hours < best_diff:
                best = cand
                best_diff = diff_hours

        if best is not None:
            matched.append(
                {
                    'fivedollar_id': item['fivedollar_id'],
                    'titan_match_id': best['titan_match_id'],
                    'league': league,
                    'season': SEASON_5D,
                    'kickoff_utc': item['kickoff_utc'],
                    'titan_kickoff_utc': best['kickoff_utc'],
                    'time_diff_hours': round(best_diff, 2),
                    'home_team': item['home_team'],
                    'away_team': item['away_team'],
                    'titan_home_cn': best['home_cn'],
                    'titan_away_cn': best['away_cn'],
                }
            )
        else:
            unmatched.append(
                {
                    'fivedollar_id': item['fivedollar_id'],
                    'league': league,
                    'kickoff_utc': item['kickoff_utc'],
                    'home_team': item['home_team'],
                    'away_team': item['away_team'],
                    'home_norm': hk,
                    'away_norm': ak,
                    'reason': 'team_or_date_not_found' if not candidates else 'date_diff_gt_24h',
                }
            )
    return matched, unmatched


def run_map_only() -> dict[str, Any]:
    """执行 --map-only：建独立表、拉取球探公开赛程、匹配 886 场并保存队列至 JSON。"""
    # 确保独立表 titan_corner_odds 存在（不触碰其他任何表）
    conn = connect(db_path=DB_PATH)
    try:
        ensure_titan_corner_odds(conn)
        conn.commit()
    finally:
        conn.close()

    targets = load_missing_corner_asian_matches(DB_PATH)
    titan_matches = fetch_titan_schedules_public()
    matched, unmatched = match_titan_ids(targets, titan_matches)

    MAP_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'total_targets': len(targets),
        'matched_count': len(matched),
        'unmatched_count': len(unmatched),
        'match_rate': round(len(matched) / len(targets), 4) if targets else 0.0,
        'matched': matched,
        'unmatched': unmatched,
    }
    MAP_OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8-sig')
    print(
        f'映射完成: {len(matched)}/{len(targets)} ({payload["match_rate"] * 100:.2f}%), '
        f'未匹配 {len(unmatched)} 场 -> {MAP_OUT_PATH}'
    )
    return payload


def parse_corner_table_html(html: str) -> list[dict[str, Any]]:
    """解析 vip.titan007.com/Corner.aspx 页面中的角球赔率表格（港式水位）。"""
    if not html:
        return []
    soup = BeautifulSoup(html, 'lxml')
    rows_out: list[dict[str, Any]] = []
    skip_words = ('博彩公司', '公司', '初盘', '终盘', '主队', '即时', '让球')
    for tr in soup.find_all('tr'):
        cells = [re.sub(r'\s+', ' ', td.get_text(' ', strip=True)).strip() for td in tr.find_all(['td', 'th'])]
        if len(cells) < 7:
            continue
        company = re.sub(r'\s+详$', '', cells[0]).strip()
        if not company or any(w in company for w in skip_words):
            continue
        open_h = parse_hk_odds(cells[1])
        open_line = parse_corner_line(cells[2])
        open_a = parse_hk_odds(cells[3])
        # 球探 Corner.aspx 实际为 11 列：[公司, 初主, 初盘, 初客, 滚主, 滚盘, 滚客, 终主, 终盘, 终客, 详]
        # >=10 列时跳过滚球列 cells[4..6]，取赛前终盘 cells[7..9]；7..9 列旧格式才回退取 cells[4..6]
        if len(cells) >= 10:
            close_h = parse_hk_odds(cells[7])
            close_line = parse_corner_line(cells[8])
            close_a = parse_hk_odds(cells[9])
        else:
            close_h = parse_hk_odds(cells[4])
            close_line = parse_corner_line(cells[5])
            close_a = parse_hk_odds(cells[6])
        if open_line is None and close_line is None:
            continue
        if all(x is None for x in (open_h, open_a, close_h, close_a)):
            continue
        rows_out.append({
            'bookmaker': company,
            'open_h': open_h,
            'open_line': open_line,
            'open_a': open_a,
            'close_h': close_h,
            'close_line': close_line,
            'close_a': close_a,
        })
    return rows_out


def _has_block_or_login(html: str) -> str | None:
    """检查是否遇到登录墙或人机验证，返回原因字符串或 None。"""
    if not html:
        return 'empty_html'
    if '注册登录账号' in html or '立即登录领取权益' in html:
        return 'login_required'
    if any(k in html for k in ('Turnstile', '滑动验证', '人机验证')):
        return 'captcha_blocked'
    return None


def _pick_half_ou_row(half_rows: list[dict[str, Any]], preferred_bookmaker: str | None) -> dict[str, Any] | None:
    """半场总角球优先匹配同公司，缺失时按 36* > Crow* > 其余 回退。"""
    if not half_rows:
        return None
    if preferred_bookmaker and '|' not in preferred_bookmaker:
        for row in half_rows:
            if _row_bookmaker(row) == preferred_bookmaker:
                return row
    return min(half_rows, key=lambda r: _bookmaker_priority(_row_bookmaker(r)))


def _launch_persistent_page(playwright_obj, headless: bool = True):
    """启动保留登录态的持久化浏览器上下文（默认无头静默，优先 Chrome/Chromium，回退 Edge）。"""
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    mode_label = '无头浏览器' if headless else '可见浏览器'
    for channel in ('chrome', None, 'msedge'):
        try:
            kwargs: dict[str, Any] = {
                'user_data_dir': str(PROFILE_DIR),
                'headless': headless,
                'timeout': 20000,
            }
            if not headless:
                kwargs['args'] = ['--start-maximized']
                kwargs['no_viewport'] = True
            if channel:
                kwargs['channel'] = channel
            ctx = playwright_obj.chromium.launch_persistent_context(**kwargs)
            page = ctx.pages[0] if ctx.pages else ctx.new_page()
            if not headless:
                try:
                    page.bring_to_front()
                except Exception:
                    pass
            print(f'[Titan007] {mode_label}已启动 (channel={channel or "chromium"})。', flush=True)
            return ctx, page
        except Exception:
            continue
    raise RuntimeError(f'无法启动{mode_label} Chrome/Edge 浏览器上下文。')


def _goto_checked(page: Any, url: str) -> tuple[str, str | None]:
    """通过完整页面加载球探网页面并返回 (html, 拦截状态)；遇网络断连重试 1 次。"""
    for attempt in range(2):
        try:
            page.goto(url, wait_until='domcontentloaded', timeout=25000)
            html = page.content()
            return html, _has_block_or_login(html)
        except Exception:
            if attempt == 0:
                time.sleep(3.0)
                continue
    return '', 'network_error'


def _fetch_html_checked(ctx: Any, page: Any, url: str) -> tuple[str, str | None]:
    """优先复用持久化上下文 Cookie 免渲染直拉 HTML（抖动重试 1 次），失败时安全回退 page.goto。"""
    for attempt in range(2):
        try:
            resp = ctx.request.get(url, timeout=25000)
            if resp.status == 200:
                html = resp.text()
                return html, _has_block_or_login(html)
        except Exception:
            if attempt == 0:
                time.sleep(0.8)
                continue
    return _goto_checked(page, url)


def _retry_on_login_cooldown(
    ctx: Any,
    page: Any,
    url: str,
    blk: str | None,
    cooldown_sec: int,
    label: str,
) -> tuple[str, str | None]:
    """仅对临时频控导致的 login_required 礼貌冷却后复查 1 次，仍拦截则中止。"""
    if blk != 'login_required' or cooldown_sec <= 0:
        return '', blk
    print(f'[Titan007] {label} 遇到临时 login_required，礼貌冷却 {cooldown_sec}s 后复查 1 次...', flush=True)
    time.sleep(cooldown_sec)
    return _fetch_html_checked(ctx, page, url)


def _run_corner_fetch_loop(
    conn: sqlite3.Connection,
    pending: list[dict[str, Any]],
    total_targets: int,
    done_count: int,
    interval: float = 0.8,
    headless: bool = True,
    batch_pause_every: int = 0,
    cooldown_sec: int = 45,
) -> int:
    """使用单个持久化浏览器上下文稳妥串行抓取 pending 队列（默认无头免渲染）。"""
    from playwright.sync_api import sync_playwright

    mode_label = '无头免渲染' if headless else '可见浏览器'
    print(f'[Titan007] 待抓 {len(pending)} 场（已入库 {done_count}/{total_targets}），启动{mode_label}...', flush=True)
    saved = 0
    net_errs = 0
    with sync_playwright() as p:
        ctx, page = _launch_persistent_page(p, headless=headless)
        try:
            # 先打开第一场检测登录或人机拦截状态
            first_id = pending[0]['titan_match_id']
            first_url = f'https://vip.titan007.com/Corner.aspx?id={first_id}&t=0&l=0'
            first_ah_html, first_blk = _fetch_html_checked(ctx, page, first_url)
            if first_blk is not None:
                # 静默模式遇到登录墙或人机验证时立即停机，不弹窗死等
                if headless or first_blk != 'login_required':
                    print(f'[Titan007] 首场 ({first_id}) 遇到拦截 {first_blk}，立即停机并保留断点。', flush=True)
                    return 0
                # 可见模式下遇登录墙，自动点击登录按钮等待扫码最多 180 秒
                first_ah_html, first_blk = _goto_checked(page, first_url)
                for btn_text in ('立即登录领取权益', '注册登录账号', '登录/注册', '登录'):
                    try:
                        loc = page.get_by_text(btn_text).first
                        if loc.is_visible(timeout=1000):
                            loc.click(timeout=2000)
                            break
                    except Exception:
                        continue
                print('[WAIT_LOGIN] 已打开球探网登录窗口，请扫码登录（最长等待 180 秒，登录后会自动记住登录态并开始采集）...', flush=True)
                logged_in = False
                for _ in range(60):
                    time.sleep(3)
                    cur_html = page.content()
                    if _has_block_or_login(cur_html) is None and parse_corner_table_html(cur_html):
                        first_ah_html = cur_html
                        logged_in = True
                        break
                if not logged_in:
                    first_ah_html, first_blk = _goto_checked(page, first_url)
                    if first_blk is not None:
                        print('[Titan007] 等待扫码登录超时，已退出，请重新运行。', flush=True)
                        return 0
                print('[Titan007] 登录成功，登录态已保存到持久化目录，开始采集...', flush=True)

            for idx, item in enumerate(pending):
                if saved > 0 and batch_pause_every > 0 and saved % batch_pause_every == 0:
                    print(f'[Titan007] 已连续入库 {saved} 场，礼貌休息 {cooldown_sec}s 后继续...', flush=True)
                    time.sleep(cooldown_sec)

                tid = int(item['titan_match_id'])
                ah_url = f'https://vip.titan007.com/Corner.aspx?id={tid}&t=0&l=0'
                if idx == 0:
                    ah_html, blk = first_ah_html, None
                else:
                    time.sleep(interval + random.uniform(0, 0.25))
                    ah_html, blk = _fetch_html_checked(ctx, page, ah_url)
                if blk == 'network_error':
                    net_errs += 1
                    print(f'[Titan007] 第 {idx + 1} 场 ({tid}) 让角遇瞬时断连，跳过（连续 {net_errs} 次）。', flush=True)
                    if net_errs >= 5:
                        print('[Titan007] 连续网络异常达 5 次，中止并保留断点。', flush=True)
                        break
                    continue
                if blk is not None:
                    ah_html, blk = _retry_on_login_cooldown(ctx, page, ah_url, blk, cooldown_sec, f'第 {idx + 1} 场 ({tid}) 让角')
                if blk is not None:
                    print(f'[Titan007] 第 {idx + 1} 场 ({tid}) 遇到拦截 {blk}，中止并保留断点。', flush=True)
                    break

                time.sleep(interval + random.uniform(0, 0.25))
                ou_url = f'https://vip.titan007.com/Corner.aspx?id={tid}&t=1&l=0'
                ou_html, blk_ou = _fetch_html_checked(ctx, page, ou_url)
                if blk_ou == 'network_error':
                    net_errs += 1
                    print(f'[Titan007] 第 {idx + 1} 场 ({tid}) 总角球遇瞬时断连，跳过（连续 {net_errs} 次）。', flush=True)
                    if net_errs >= 5:
                        print('[Titan007] 连续网络异常达 5 次，中止并保留断点。', flush=True)
                        break
                    continue
                if blk_ou is not None:
                    ou_html, blk_ou = _retry_on_login_cooldown(ctx, page, ou_url, blk_ou, cooldown_sec, f'第 {idx + 1} 场 ({tid}) 总角球')
                if blk_ou is not None:
                    print(f'[Titan007] 第 {idx + 1} 场 ({tid}) 总角球遇到拦截 {blk_ou}，中止并保留断点。', flush=True)
                    break

                time.sleep(interval + random.uniform(0, 0.25))
                half_url = f'https://vip.titan007.com/Corner.aspx?id={tid}&t=1&l=0&isHalf=1'
                half_html, blk_h = _fetch_html_checked(ctx, page, half_url)
                if blk_h == 'network_error':
                    net_errs += 1
                    print(f'[Titan007] 第 {idx + 1} 场 ({tid}) 半场总角球遇瞬时断连，跳过（连续 {net_errs} 次）。', flush=True)
                    if net_errs >= 5:
                        print('[Titan007] 连续网络异常达 5 次，中止并保留断点。', flush=True)
                        break
                    continue
                if blk_h is not None:
                    half_html, blk_h = _retry_on_login_cooldown(ctx, page, half_url, blk_h, cooldown_sec, f'第 {idx + 1} 场 ({tid}) 半场总角球')
                if blk_h is not None:
                    print(f'[Titan007] 第 {idx + 1} 场 ({tid}) 半场总角球遇到拦截 {blk_h}，中止并保留断点。', flush=True)
                    break
                net_errs = 0

                ah_rows = parse_corner_table_html(ah_html)
                ou_rows = parse_corner_table_html(ou_html)
                half_rows = parse_corner_table_html(half_html)
                picked = pick_bookmaker(ah_rows, ou_rows)
                ah = picked['ah'] or {}
                ou = picked['ou'] or {}
                half_ou = _pick_half_ou_row(half_rows, picked['bookmaker']) or {}
                fid = str(item['fivedollar_id']) if item.get('fivedollar_id') else None
                season_val = normalize_season(str(item.get('season') or ''))

                write_with_retry(
                    conn,
                    lambda: conn.execute(
                        '''
                        INSERT OR REPLACE INTO titan_corner_odds VALUES (
                            ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
                        )
                        ''',
                        (
                            tid, item['league'], season_val, item['kickoff_utc'],
                            item['home_team'], item['away_team'], fid,
                            picked['bookmaker'],
                            ah.get('open_line'), ah.get('open_h'), ah.get('open_a'),
                            ah.get('close_line'), ah.get('close_h'), ah.get('close_a'),
                            ou.get('open_line'), ou.get('open_h'), ou.get('open_a'),
                            ou.get('close_line'), ou.get('close_h'), ou.get('close_a'),
                            half_ou.get('close_line'), half_ou.get('close_h'), half_ou.get('close_a'),
                            json.dumps({'ah': ah_rows, 'ou': ou_rows, 'half_ou': half_rows}, ensure_ascii=False),
                            datetime.now(timezone.utc).isoformat(),
                        ),
                    ),
                )
                saved += 1
                if saved % 20 == 0 or saved == len(pending):
                    print(f'[Titan007] 进度: {saved}/{len(pending)} (tid={tid}, bm={picked["bookmaker"]})', flush=True)
        finally:
            ctx.close()
    print(f'[Titan007] 本轮完成新增 {saved}/{len(pending)} 场（库内总计 {done_count + saved}/{total_targets}）。', flush=True)
    return saved


def _has_table(conn: sqlite3.Connection, table_name: str) -> bool:
    return bool(conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table_name,)).fetchone())


def _add_covered_key(
    keys: set[tuple[str, str, str, str]],
    league: str,
    date_str: str,
    home: str,
    away: str,
) -> None:
    """加入 (league, YYYY-MM-DD, norm/loose_home, norm/loose_away) 键以供差集去重。"""
    dt = str(date_str or '')[:10]
    if not (league and len(dt) == 10):
        return
    nh, na = normalize_team(home, league), normalize_team(away, league)
    if nh and na:
        keys.add((league, dt, nh, na))
    lh, la = loose_key(home), loose_key(away)
    if lh and la:
        keys.add((league, dt, lh, la))


def _has_valid_corner_asian(odds_dict: Any) -> bool:
    """校验 5Dollar 盘口字典中 corner_asian 的 closing/opening 是否含有效线与双边价格(>1.0)。"""
    if not isinstance(odds_dict, dict):
        return False
    ca = odds_dict.get('corner_asian')
    if not isinstance(ca, dict):
        return False
    for period in ('closing', 'opening'):
        slot = ca.get(period)
        if not isinstance(slot, dict) or slot.get('line') in (None, ''):
            continue
        p1 = slot.get('home') if 'home' in slot else slot.get('over')
        p2 = slot.get('away') if 'away' in slot else slot.get('under')
        try:
            if float(p1) > 1.0 and float(p2) > 1.0:
                return True
        except (TypeError, ValueError):
            continue
    return False


def load_covered_corner_keys(conn: sqlite3.Connection) -> set[tuple[str, str, str, str]]:
    """收集 5Dollar API/网页与 BetArchives 已有有效让角盘口的比赛键集合。"""
    keys: set[tuple[str, str, str, str]] = set()
    id_to_league = _fivedollar_id_to_league()
    if _has_table(conn, 'fixtures') and _has_table(conn, 'fixture_odds'):
        lids = list(id_to_league)
        placeholders = ','.join('?' for _ in lids)
        for lid, dt, h, a, b365_raw in conn.execute(
            f"""
            SELECT f.league_id, f.kickoff_utc, f.home_team, f.away_team, o.bet365_json
            FROM fixtures f
            JOIN fixture_odds o ON f.fixture_id = o.fixture_id
            WHERE f.status = 'finished' AND f.league_id IN ({placeholders})
            """,
            lids,
        ):
            try:
                b365 = json.loads(b365_raw or '{}')
            except Exception:
                continue
            if _has_valid_corner_asian(b365):
                _add_covered_key(keys, id_to_league.get(lid, ''), dt, h, a)

    if _has_table(conn, 'web_odds_5d'):
        for lg, dt, h, a, b365_raw in conn.execute(
            'SELECT league, kickoff_utc, home_team, away_team, bet365_json FROM web_odds_5d'
        ):
            try:
                b365 = json.loads(b365_raw or '{}')
            except Exception:
                continue
            if _has_valid_corner_asian(b365):
                _add_covered_key(keys, lg, dt, h, a)

    if _has_table(conn, 'betarchives_match') and _has_table(conn, 'betarchives_odds'):
        for lg, dt, h, a in conn.execute(
            """
            SELECT DISTINCT m.league, m.match_date, m.home_name, m.away_name
            FROM betarchives_match m
            JOIN betarchives_odds o ON m.match_slug = o.match_slug
            WHERE LOWER(COALESCE(o.market, '')) = 'corner_asian' AND o.closing > 1
            """
        ):
            _add_covered_key(keys, lg, dt, h, a)
    return keys


def _load_schedule_en_map(schedule_dir: Path | None = None) -> dict[int, tuple[str, str]]:
    """从球探公开赛程本地缓存提取 titan_match_id -> (home_en, away_en)。"""
    cache_dir = schedule_dir or SCHEDULE_CACHE_DIR
    en_map: dict[int, tuple[str, str]] = {}
    if not cache_dir.is_dir():
        return en_map
    for path in sorted(cache_dir.glob('*.json')):
        try:
            payload = json.loads(path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError):
            continue
        for item in payload.get('matches') or []:
            tid = item.get('titan_match_id')
            if tid is not None:
                en_map[int(tid)] = (str(item.get('home_en') or ''), str(item.get('away_en') or ''))
    return en_map


def link_fivedollar_ids(
    conn: sqlite3.Connection,
    schedule_dir: Path | None = None,
) -> dict[str, int]:
    """统一 titan_corner_odds 赛季格式，并结合公开赛程英文名与归一化队名回填 fivedollar_id。"""
    ensure_titan_corner_odds(conn)
    if not _has_table(conn, 'fixtures'):
        return {'season_normalized': 0, 'linked': 0, 'unmatched': 0}

    sched_en = _load_schedule_en_map(schedule_dir)
    id_to_league = _fivedollar_id_to_league()
    lids = list(id_to_league)
    placeholders = ','.join('?' for _ in lids)
    fx_norm_index: dict[tuple[str, str, str, str, str], list[str]] = {}
    fx_loose_index: dict[tuple[str, str, str, str, str], list[str]] = {}
    for fid, lid, ssn, ko, home, away in conn.execute(
        f"""
        SELECT fixture_id, league_id, season, kickoff_utc, home_team, away_team
        FROM fixtures
        WHERE status = 'finished' AND league_id IN ({placeholders})
        """,
        lids,
    ):
        lg = id_to_league.get(lid, '')
        ns = normalize_season(str(ssn or ''))
        dt = str(ko or '')[:10]
        if not (lg and ns and len(dt) == 10):
            continue
        nh, na = normalize_team(str(home or ''), lg), normalize_team(str(away or ''), lg)
        if nh and na:
            fx_norm_index.setdefault((lg, ns, dt, nh, na), []).append(str(fid))
        lh, la = loose_key(str(home or '')), loose_key(str(away or ''))
        if lh and la:
            fx_loose_index.setdefault((lg, ns, dt, lh, la), []).append(str(fid))

    updates: list[tuple[str | None, str, int]] = []
    season_normalized = 0
    linked = 0
    unmatched = 0

    rows = conn.execute(
        'SELECT titan_match_id, league, season, kickoff_utc, home_team, away_team, fivedollar_id FROM titan_corner_odds'
    ).fetchall()
    for tid, lg, ssn, ko, home, away, cur_fid in rows:
        ns = normalize_season(str(ssn or ''))
        season_changed = ns != (ssn or '')
        if season_changed:
            season_normalized += 1
        cur_fid_str = str(cur_fid).strip() if cur_fid is not None else ''
        new_fid = cur_fid_str or None

        if not new_fid:
            dt_str = str(ko or '')[:10]
            league_str = str(lg or '')
            he, ae = sched_en.get(int(tid), ('', ''))
            name_pairs = [(he, ae), (str(home or ''), str(away or ''))]
            candidates: list[str] = []
            if league_str and ns and len(dt_str) == 10:
                try:
                    base_d = datetime.strptime(dt_str, '%Y-%m-%d').date()
                    for delta in (0, -1, 1):
                        cand_d = (base_d + timedelta(days=delta)).isoformat()
                        for cand_h, cand_a in name_pairs:
                            if not (cand_h and cand_a):
                                continue
                            nh, na = normalize_team(cand_h, league_str), normalize_team(cand_a, league_str)
                            hits = fx_norm_index.get((league_str, ns, cand_d, nh, na)) if nh and na else None
                            if not hits:
                                lh, la = loose_key(cand_h), loose_key(cand_a)
                                hits = fx_loose_index.get((league_str, ns, cand_d, lh, la)) if lh and la else None
                            if hits:
                                candidates.extend(hits)
                        if candidates:
                            break
                except ValueError:
                    pass
            unique_cands = list(dict.fromkeys(candidates))
            if len(unique_cands) == 1:
                new_fid = unique_cands[0]
                linked += 1
            else:
                unmatched += 1

        if season_changed or (new_fid and new_fid != cur_fid_str):
            updates.append((new_fid, ns, tid))

    for i in range(0, len(updates), 200):
        batch = updates[i:i + 200]
        write_with_retry(
            conn,
            lambda b=batch: conn.executemany(
                'UPDATE titan_corner_odds SET fivedollar_id=?, season=? WHERE titan_match_id=?',
                b,
            ),
        )
    print(
        f'[Titan007] 本地回填完成：赛季归一化 {season_normalized} 条，新关联 fivedollar_id {linked} 场，未匹配 {unmatched} 场。',
        flush=True,
    )
    return {'season_normalized': season_normalized, 'linked': linked, 'unmatched': unmatched}


def _is_corner_covered(item: dict[str, Any], covered_keys: set[tuple[str, str, str, str]]) -> bool:
    """支持开赛日期 ±1 天容差及英文/中文/宽松键判断该场角球是否已被其他主源覆盖。"""
    dt = str(item.get('kickoff_utc') or '')[:10]
    if len(dt) != 10:
        return False
    lg = str(item.get('league') or '')
    pairs = [
        (str(item.get('home_en') or ''), str(item.get('away_en') or '')),
        (str(item.get('home_team') or ''), str(item.get('away_team') or '')),
        (str(item.get('home_cn') or ''), str(item.get('away_cn') or '')),
    ]
    cand_keys: list[tuple[str, str]] = []
    for h_val, a_val in pairs:
        if not (h_val and a_val):
            continue
        nh, na = normalize_team(h_val, lg), normalize_team(a_val, lg)
        if nh and na:
            cand_keys.append((nh, na))
        lh, la = loose_key(h_val), loose_key(a_val)
        if lh and la:
            cand_keys.append((lh, la))
    if not cand_keys:
        return False
    try:
        base_d = datetime.strptime(dt, '%Y-%m-%d').date()
    except ValueError:
        return False
    for delta in (0, -1, 1):
        d_str = (base_d + timedelta(days=delta)).isoformat()
        for hk, ak in cand_keys:
            if (lg, d_str, hk, ak) in covered_keys:
                return True
    return False


def filter_pending_matches(
    conn: sqlite3.Connection,
    targets: list[dict[str, Any]],
    limit: int = 0,
    missing_only: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """过滤已入库 titan_match_id（及可选跳过已有角球覆盖场次），返回 (pending, done_count)。"""
    done_ids = {r[0] for r in conn.execute('SELECT titan_match_id FROM titan_corner_odds').fetchall()}
    pending = [item for item in targets if int(item['titan_match_id']) not in done_ids]
    if missing_only:
        covered_keys = load_covered_corner_keys(conn)
        before = len(pending)
        pending = [item for item in pending if not _is_corner_covered(item, covered_keys)]
        skipped = before - len(pending)
        print(f'[Titan007] --missing-only 已跳过 {skipped} 场其他主源已覆盖角球，剩余精准差集 {len(pending)} 场。', flush=True)
    if limit and limit > 0:
        pending = pending[:limit]
    return pending, len(done_ids)


def build_direct_schedule_targets(matches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """将公开赛程解析结果转换为可直接采集入库的目标队列（保留英文名供精确去重）。"""
    targets: list[dict[str, Any]] = []
    for m in matches:
        targets.append(
            {
                'titan_match_id': int(m['titan_match_id']),
                'league': m['league'],
                'season': normalize_season(str(m.get('season') or '')),
                'kickoff_utc': m['kickoff_utc'],
                'home_team': m.get('home_cn') or m.get('home_en') or '',
                'away_team': m.get('away_cn') or m.get('away_en') or '',
                'home_en': m.get('home_en') or '',
                'away_en': m.get('away_en') or '',
                'fivedollar_id': None,
            }
        )
    return targets


def _resolve_interval(interval: float | None, headless: bool) -> float:
    """未显式指定间隔时，无头串行免渲染默认 0.8s，可见浏览器默认 2.2s。"""
    if interval is not None:
        return interval
    return 0.8 if headless else 2.2


def fetch_corner_odds(limit: int = 250, interval: float | None = None, headless: bool = True) -> int:
    """使用持久登录态浏览器断点补抓 886 场球探网让角与大小角赔率（默认静默无头）。"""
    if not MAP_OUT_PATH.exists():
        raise FileNotFoundError(f'缺少映射队列文件，请先运行 --map-only: {MAP_OUT_PATH}')
    queue_data = json.loads(MAP_OUT_PATH.read_text(encoding='utf-8-sig'))
    matched = queue_data.get('matched') or []
    resolved_interval = _resolve_interval(interval, headless)

    conn = connect(db_path=DB_PATH)
    try:
        ensure_titan_corner_odds(conn)
        conn.commit()
        pending, done_count = filter_pending_matches(conn, matched, limit=limit)
        if not pending:
            print('[Titan007] 所有映射场次已全部入库 titan_corner_odds。', flush=True)
            return 0
        return _run_corner_fetch_loop(
            conn=conn,
            pending=pending,
            total_targets=len(matched),
            done_count=done_count,
            interval=resolved_interval,
            headless=headless,
        )
    finally:
        conn.close()


def fetch_direct_schedule_corners(
    seasons: list[str],
    leagues: dict[int, str],
    limit: int = 0,
    interval: float | None = None,
    headless: bool = True,
    missing_only: bool = False,
    refresh_schedule: bool = False,
) -> int:
    """直接从球探公开赛程提取已完赛场次，并断点串行采集历史/次级联赛角球盘口。"""
    matches = fetch_titan_schedules_public(
        seasons=seasons, leagues=leagues, finished_only=True, refresh_schedule=refresh_schedule
    )
    targets = build_direct_schedule_targets(matches)
    resolved_interval = _resolve_interval(interval, headless)

    conn = connect(db_path=DB_PATH)
    try:
        ensure_titan_corner_odds(conn)
        conn.commit()
        pending, done_count = filter_pending_matches(conn, targets, limit=limit, missing_only=missing_only)
        if not pending:
            print(f'[Titan007] 目标赛程 {len(targets)} 场已全部覆盖，无需额外抓取。', flush=True)
            link_fivedollar_ids(conn)
            return 0
        saved = _run_corner_fetch_loop(
            conn=conn,
            pending=pending,
            total_targets=len(targets),
            done_count=done_count,
            interval=resolved_interval,
            headless=headless,
        )
        link_fivedollar_ids(conn)
        return saved
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description='球探网公开赛程 match_id 映射与角球盘口框架')
    parser.add_argument('--map-only', action='store_true', help='仅运行公开赛程 match_id 映射并保存队列')
    parser.add_argument('--link-fivedollar', action='store_true', help='仅运行本地赛季归一化与 fivedollar_id 回填')
    parser.add_argument('--fetch', action='store_true', help='启动持久浏览器断点抓取角球赔率（默认无头静默）')
    parser.add_argument('--direct-schedule', action='store_true', help='直接从球探公开赛程提取已完赛场次（历史/次级联赛通用模式）')
    parser.add_argument('--missing-only', action='store_true', help='跳过 5Dollar API/网页与 BetArchives 已有角球场次，只补精准差集')
    parser.add_argument('--refresh-schedule', action='store_true', help='忽略本地公开赛程缓存，强制重新拉取')
    parser.add_argument('--seasons', type=str, default='', help='目标赛季（逗号分隔，如 2024-2025,2023-2024,2022-2023）')
    parser.add_argument('--leagues', type=str, default='', help='目标联赛（逗号分隔中文名或ID，或 all 表示全部 11 联赛）')
    parser.add_argument('--headed', action='store_true', help='使用可见浏览器运行（仅需手动弹窗扫码时使用）')
    parser.add_argument('--limit', type=int, default=250, help='单次抓取场次上限（0 表示不限）')
    parser.add_argument('--interval', type=float, default=None, help='单页请求间隔秒数（默认无头 0.5s，可见浏览器 2.2s）')
    args = parser.parse_args()
    if args.link_fivedollar:
        conn = connect(db_path=DB_PATH)
        try:
            link_fivedollar_ids(conn)
        finally:
            conn.close()
    elif args.map_only:
        run_map_only()
    elif args.direct_schedule and args.fetch:
        seasons = [s.strip() for s in args.seasons.split(',') if s.strip()] or [SEASON_TITAN]
        leagues = resolve_leagues(args.leagues)
        fetch_direct_schedule_corners(
            seasons=seasons,
            leagues=leagues,
            limit=args.limit,
            interval=args.interval,
            headless=not args.headed,
            missing_only=args.missing_only,
            refresh_schedule=args.refresh_schedule,
        )
    elif args.direct_schedule:
        seasons = [s.strip() for s in args.seasons.split(',') if s.strip()] or [SEASON_TITAN]
        leagues = resolve_leagues(args.leagues)
        matches = fetch_titan_schedules_public(
            seasons=seasons, leagues=leagues, finished_only=True, refresh_schedule=args.refresh_schedule
        )
        print(f'[Titan007] 直接赛程提取完成: 共 {len(matches)} 场已完赛比赛。', flush=True)
    elif args.fetch:
        fetch_corner_odds(limit=args.limit, interval=args.interval, headless=not args.headed)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()

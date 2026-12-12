"""将本地 SQLite 已存档的 BetArchives 角球与牌数盘口回填到次级联赛盘口表。

注：浏览器新抓已停用，不再依赖 Playwright / BeautifulSoup；
仅保留纯本地读取 betarchives_match / betarchives_odds 并回填 output/次级联赛/01_盘口.csv 空列。
保留 --fill-only 兼容参数以对齐编排脚本契约。
"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from core.common import connect, write_csv
from core.settlement import theoretical_team_lines
from core.team_lookup import loose_key, translate_name

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / 'data' / 'europe_football.sqlite3'

MARKET_FILE = Path('次级联赛') / '01_盘口.csv'   # 相对 output/
RESULT_FILE = ROOT / 'output' / '次级联赛' / '02_比赛数据.csv'


def ensure_tables(conn):
    conn.executescript('''
        CREATE TABLE IF NOT EXISTS betarchives_match (
            match_slug TEXT PRIMARY KEY,
            match_date TEXT NOT NULL,
            league TEXT NOT NULL,
            home_name TEXT,
            away_name TEXT,
            home_goals INTEGER,
            away_goals INTEGER,
            scraped_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS betarchives_odds (
            match_slug TEXT NOT NULL,
            market TEXT NOT NULL,
            line REAL,
            is_main INTEGER NOT NULL DEFAULT 0,
            selection TEXT NOT NULL,
            opening REAL,
            closing REAL,
            won INTEGER,
            PRIMARY KEY (match_slug, market, line, selection)
        );
    ''')


# 回填的市场 → CSV 列名
MARKETS = {
    'corner_asian': '主让角',
    'corners': '全场角大小',
    'ht_corners': '半场角大小',
    'card_asian': '主让牌',
    'cards': '全场牌大小',
}

# 推测列：由 (全场大小线, 全场让球线) 推导
DERIVED = (('角', '全场角大小', '主让角'), ('牌', '全场牌大小', '主让牌'))


def team_key(name):
    """队名归一化：复用 team_lookup.loose_key 去重音、转小写并移除通用词。"""
    return loose_key(name) if name else ''


def format_line(value):
    """盘口线按项目现有写法输出：整数不带小数点，其余保留原始小数位。"""
    return str(int(value)) if float(value).is_integer() else str(value)


def to_number(value):
    """把 CSV 单元格转成数字，空白返回 None。"""
    text = str(value or '').strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def pick_line(rows):
    """同一场比赛同一市场有多行时取主盘：优先页面标记的主盘，否则取两边赔率最接近的一行。"""
    over_under = {}
    for line, is_main, selection, closing in rows:
        group = over_under.setdefault(line, {'is_main': 0, 'prices': {}})
        group['is_main'] = max(group['is_main'], is_main or 0)
        group['prices'][selection] = closing
    if not over_under:
        return None

    def sort_key(line):
        prices = [value for value in over_under[line]['prices'].values() if value is not None]
        gap = abs(prices[0] - prices[1]) if len(prices) == 2 else 9.9
        return (-over_under[line]['is_main'], gap, line)

    return min(over_under, key=sort_key)


def load_matches(conn):
    """按比赛汇总各市场的主盘线，返回 {slug: {...}}。"""
    grouped = defaultdict(list)
    for slug, market, line, is_main, selection, opening, closing, won in conn.execute(
            'SELECT match_slug,market,line,is_main,selection,opening,closing,won FROM betarchives_odds'):
        grouped[(slug, market)].append((line, is_main, selection, closing))

    matches = {}
    for slug, date, league, home, away, home_goals, away_goals in conn.execute(
            'SELECT match_slug,match_date,league,home_name,away_name,home_goals,away_goals '
            'FROM betarchives_match'):
        matches[slug] = {
            'date': date, 'league': league, 'home': home, 'away': away,
            'home_goals': home_goals, 'away_goals': away_goals,
            'lines': {market: pick_line(grouped.get((slug, market), [])) for market in MARKETS},
        }
    return matches


def build_index(rows, results):
    """按 (联赛, 英国日期) 建索引；英国日期用于对齐页面上的比赛日期。"""
    index = defaultdict(list)
    for row in rows:
        kickoff = datetime.fromisoformat(str(row['开赛UTC']).replace('Z', '+00:00'))
        day = kickoff.astimezone(ZoneInfo('Europe/London')).date().isoformat()
        index[(row['联赛'], day)].append(row)
    scores = {row['比赛ID']: (row['主队全场进球'].strip(), row['客队全场进球'].strip())
              for row in results}
    return index, scores


def same_team(left, right, league=None):
    """判断两个队名是否同一支球队：先比队名归一化，再按赛事上下文比标准中文名。

    表里可能是英文原名，也可能已被换成中文；传入 league 可消解 Andorra 等国家队/俱乐部跨类型重名。
    """
    left_key, right_key = team_key(left), team_key(right)
    if left_key and left_key == right_key:
        return True
    left_cn, right_cn = translate_name(left, league=league), translate_name(right, league=league)
    return bool(left_cn and right_cn and left_cn == right_cn)


def find_match(entry, candidates):
    """在候选里找主客队都能对上的一行，返回 (行, 结果说明)。"""
    if not candidates:
        return None, 'no-candidate'
    league = entry.get('league')
    exact = [row for row in candidates
             if same_team(row['主队'], entry['home'], league=league)
             and same_team(row['客队'], entry['away'], league=league)]
    if len(exact) == 1:
        return exact[0], 'ok'
    return None, 'ambiguous' if exact else 'no-name-match'


def score_differs(row, entry, scores):
    """项目比赛表是赛果依据；站点比分仅用于记录来源差异。"""
    expected = scores.get(row['比赛ID'])
    if not expected or entry['home_goals'] is None or entry['away_goals'] is None:
        return None
    actual = (str(entry['home_goals']), str(entry['away_goals']))
    if actual == expected:
        return None
    return f'比分不同：站点 {actual[0]}-{actual[1]}，项目 {expected[0]}-{expected[1]}'


def fill_row(row, entry):
    """把一场比赛的盘口写进空列，返回是否有改动。"""
    changed = False
    for market, column in MARKETS.items():
        line = entry['lines'].get(market)
        if line is None or row[column].strip():
            continue
        row[column] = format_line(line)
        changed = True
    for label, total_column, handicap_column in DERIVED:
        if row[f'主队{label}大小*'].strip() and row[f'客队{label}大小*'].strip():
            continue
        home_line, away_line = theoretical_team_lines(
            to_number(row[total_column]), to_number(row[handicap_column]), quarter=True)
        if home_line is None:
            continue
        if not row[f'主队{label}大小*'].strip():
            row[f'主队{label}大小*'] = str(home_line)
            changed = True
        if not row[f'客队{label}大小*'].strip():
            row[f'客队{label}大小*'] = str(away_line)
            changed = True

    # 上半场让角沿用项目现有假设：全场主队让角除以 2，再推算两队单队线。
    handicap = to_number(row['主让角'])
    if handicap is not None and not row['半场主让角*'].strip():
        row['半场主让角*'] = format_line(handicap / 2)
        changed = True
    half_home, half_away = theoretical_team_lines(
        to_number(row['半场角大小']), to_number(row['半场主让角*']), quarter=True)
    if half_home is not None:
        if not row['半场主队角大小*'].strip():
            row['半场主队角大小*'] = str(half_home)
            changed = True
        if not row['半场客队角大小*'].strip():
            row['半场客队角大小*'] = str(half_away)
            changed = True
    return changed


def read_rows(path):
    """读 UTF-8 BOM 的中文 CSV，返回 (列顺序, 行字典)。"""
    with path.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        return list(reader.fieldnames), list(reader)


def fill():
    columns, rows = read_rows(ROOT / 'output' / MARKET_FILE)
    _, results = read_rows(RESULT_FILE)
    with connect(db_path=DB) as conn:
        matches = load_matches(conn)
    print(f'betarchives 已抓 {len(matches)} 场。')

    index, scores = build_index(rows, results)
    filled, unmatched, warnings = 0, [], []
    for slug, entry in matches.items():
        row, reason = find_match(entry, index.get((entry['league'], entry['date']), []))
        if row is None:
            unmatched.append((slug, entry, reason))
            continue
        note = score_differs(row, entry, scores)
        if note:
            warnings.append((slug, note))
        if fill_row(row, entry):
            filled += 1

    write_csv(MARKET_FILE, columns, rows)
    print(f'回填 {filled} 场，未回填 {len(unmatched)} 场。')
    for slug, entry, reason in unmatched[:20]:
        print(f'  {reason}: {slug}（{entry["league"]} {entry["home"]} vs {entry["away"]}）')
    if warnings:
        print(f'比分不一致 {len(warnings)} 场，赛果以项目比赛表为准；盘口按球队和日期匹配：')
        for slug, note in warnings[:10]:
            print(f'  {slug}：{note}')

def main():
    parser = argparse.ArgumentParser(description='将本地 SQLite 的 BetArchives 历史盘口回填至次级联赛与荷甲盘口表')
    parser.add_argument('--fill-only', action='store_true', help='兼容保留参数：始终仅执行本地回填')
    parser.parse_args()
    fill()


if __name__ == '__main__':
    main()

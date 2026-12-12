"""采集 eloratings.net 国家队逐场历史 Elo（2018-2026）与队伍字典。

关键零泄露口径（已通过连续同队对阵算术核验）：
- eloratings.net `{year}_results.tsv` 第 10/11 列（0-based index 10, 11）是赛后 Elo，
  第 9 列（index 9）是 team1 的本场 Elo 变化量（整数，team2 变化量为其相反数）。
- 因此严格零泄露的赛前 Elo 为：
  `team1_elo_pre = team1_elo_post - elo_change`
  `team2_elo_pre = team2_elo_post + elo_change`
- 第 8 列（index 8）为第三方举办地国家代码：为空表示 team1 主场，非空表示中立场。
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import urllib.request

CODE_DIR = str(Path(__file__).resolve().parents[1])
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from core.common import DB, connect, write_with_retry

BASE_URL = 'https://eloratings.net'
RAW_DIR = DB.parent / 'raw' / 'eloratings'
DEFAULT_YEARS = tuple(range(2018, 2027))


def _build_opener():
    """自动复用本机系统代理（含 Windows 代理设置），便于直连 eloratings.net。"""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(urllib.request.getproxies()))
    opener.addheaders = [('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)')]
    return opener


def _parse_int(value: str):
    """兼容 Unicode 负号 U+2212 与普通连字符，解析为 int；空值返回 None。"""
    text = str(value or '').strip().replace('\u2212', '-').replace('+', '')
    if not text or text == '-':
        return None
    try:
        return int(text)
    except ValueError:
        return None


def ensure_tables(conn) -> None:
    conn.execute('''
        CREATE TABLE IF NOT EXISTS elo_national_teams (
            team_code TEXT PRIMARY KEY,
            team_name TEXT NOT NULL,
            aliases TEXT,
            current_elo INTEGER,
            current_rank INTEGER,
            fetched_at TEXT NOT NULL
        )
    ''')
    conn.execute('''
        CREATE TABLE IF NOT EXISTS elo_national_matches (
            match_key TEXT PRIMARY KEY,
            match_date TEXT NOT NULL,
            year INTEGER NOT NULL,
            team1_code TEXT NOT NULL,
            team2_code TEXT NOT NULL,
            score1 INTEGER,
            score2 INTEGER,
            comp_code TEXT,
            venue_code TEXT,
            is_neutral INTEGER NOT NULL,
            elo_change INTEGER,
            team1_elo_pre INTEGER,
            team2_elo_pre INTEGER,
            team1_elo_post INTEGER,
            team2_elo_post INTEGER,
            team1_rank_post INTEGER,
            team2_rank_post INTEGER,
            fetched_at TEXT NOT NULL
        )
    ''')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_elo_nat_date ON elo_national_matches(match_date)')


def fetch_text(opener, filename: str) -> str:
    """下载单个 TSV 文件并原子缓存至 data/raw/eloratings/。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    url = f'{BASE_URL}/{filename}'
    with opener.open(url, timeout=20) as resp:
        raw = resp.read()
    text = raw.decode('utf-8', errors='replace')
    target = RAW_DIR / filename
    tmp = target.with_suffix(target.suffix + '.tmp')
    tmp.write_bytes(raw)
    tmp.replace(target)
    return text


def parse_teams(teams_tsv: str, world_tsv: str, fetched_at: str) -> list[tuple]:
    """合并 en.teams.tsv 与 World.tsv，生成国家队代码、英文名、别名与最新 Elo/排名。"""
    latest = {}
    for line in world_tsv.splitlines():
        parts = line.split('\t')
        if len(parts) < 4:
            continue
        code = parts[2].strip()
        if code:
            latest[code] = (_parse_int(parts[3]), _parse_int(parts[0]))
    rows = []
    for line in teams_tsv.splitlines():
        parts = [p.strip() for p in line.split('\t') if p.strip()]
        if len(parts) < 2:
            continue
        code, name = parts[0], parts[1]
        aliases = '|'.join(parts[2:]) if len(parts) > 2 else ''
        cur_elo, cur_rank = latest.get(code, (None, None))
        rows.append((code, name, aliases, cur_elo, cur_rank, fetched_at))
    return rows


def parse_year_matches(year: int, tsv_text: str, fetched_at: str) -> list[tuple]:
    """解析单年逐场赛果 TSV，并严格按赛后 Elo 反推赛前零泄露 Elo。"""
    rows = []
    seen_counts = {}
    for line in tsv_text.splitlines():
        if not line.strip():
            continue
        parts = line.split('\t')
        if len(parts) < 12:
            continue
        yr = _parse_int(parts[0])
        mo = _parse_int(parts[1])
        dy = _parse_int(parts[2])
        t1, t2 = parts[3].strip(), parts[4].strip()
        if not (yr and mo and dy and t1 and t2):
            continue
        match_date = f'{yr:04d}-{mo:02d}-{dy:02d}'
        s1, s2 = _parse_int(parts[5]), _parse_int(parts[6])
        comp = parts[7].strip()
        venue = parts[8].strip()
        is_neutral = 1 if venue else 0
        delta = _parse_int(parts[9])
        e1_post = _parse_int(parts[10])
        e2_post = _parse_int(parts[11])
        e1_pre = (e1_post - delta) if (e1_post is not None and delta is not None) else None
        e2_pre = (e2_post + delta) if (e2_post is not None and delta is not None) else None
        r1_post = _parse_int(parts[14]) if len(parts) > 14 else None
        r2_post = _parse_int(parts[15]) if len(parts) > 15 else None
        base_key = f'{match_date}_{t1}_{t2}_{comp}'
        idx = seen_counts.get(base_key, 0)
        seen_counts[base_key] = idx + 1
        match_key = base_key if idx == 0 else f'{base_key}_{idx}'
        rows.append((
            match_key, match_date, yr, t1, t2, s1, s2, comp, venue, is_neutral,
            delta, e1_pre, e2_pre, e1_post, e2_post, r1_post, r2_post, fetched_at,
        ))
    return rows


def main(years=DEFAULT_YEARS) -> int:
    opener = _build_opener()
    fetched_at = datetime.now(timezone.utc).isoformat()
    teams_tsv = fetch_text(opener, 'en.teams.tsv')
    world_tsv = fetch_text(opener, 'World.tsv')
    team_rows = parse_teams(teams_tsv, world_tsv, fetched_at)

    all_matches = []
    for yr in years:
        try:
            tsv = fetch_text(opener, f'{yr}_results.tsv')
        except Exception as exc:
            print(f'[跳过] {yr}_results.tsv 下载失败: {type(exc).__name__}: {exc}', flush=True)
            continue
        parsed = parse_year_matches(yr, tsv, fetched_at)
        all_matches.extend(parsed)
        print(f'[eloratings] {yr}: 解析 {len(parsed)} 场国家队比赛', flush=True)

    with connect(db_path=DB) as conn:
        write_with_retry(conn, lambda: ensure_tables(conn))
        write_with_retry(
            conn,
            lambda: conn.executemany(
                'INSERT OR REPLACE INTO elo_national_teams VALUES (?,?,?,?,?,?)',
                team_rows,
            ),
        )
        write_with_retry(
            conn,
            lambda: conn.executemany(
                'INSERT OR REPLACE INTO elo_national_matches VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                all_matches,
            ),
        )
    print(f'[eloratings] 完成入库：国家队字典 {len(team_rows)} 支，历史逐场 Elo {len(all_matches)} 场。', flush=True)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='同步 eloratings.net 国家队历史逐场 Elo')
    parser.add_argument('--years', default='2018-2026', help='年份范围如 2018-2026 或逗号列表')
    args = parser.parse_args()
    if '-' in args.years:
        lo, hi = (int(x) for x in args.years.split('-', 1))
        yrs = tuple(range(lo, hi + 1))
    else:
        yrs = tuple(int(x.strip()) for x in args.years.split(',') if x.strip())
    raise SystemExit(main(years=yrs))

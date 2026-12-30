"""采集正宗官方 ClubElo 全欧俱乐部历史与当日实时评分并入库 `elo_club_ratings`。

双通道无缝衔接（自动复用本机系统代理）：
1. 历史归档通道（默认 2020-07-01 起，每月 1 日与 15 日半月快照）：
   取自 xgabora/Club-Football-Match-Data-2000-2025 官方 ClubElo 历史 CSV（覆盖至 2026-09-01）。
2. 官网实时与近月补档通道：
   直连 http://clubelo.com/{YYYY-MM-DD}（任意历史日期）与 http://clubelo.com/Ranking（今日实时），
   自动补齐档案末日之后的半月节点与当日快照，支持每日定时增量刷新与每月滚动重训。
"""
import argparse
import csv
from datetime import date, datetime, timezone
import io
from pathlib import Path
import re
import sys
import time
import urllib.request

CODE_DIR = str(Path(__file__).resolve().parents[1])
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from core.common import DB, connect, write_with_retry

ARCHIVE_URL = 'https://raw.githubusercontent.com/xgabora/Club-Football-Match-Data-2000-2025/main/data/EloRatings.csv'
CLUBELO_BASE = 'http://clubelo.com'
RAW_DIR = DB.parent / 'raw' / 'clubelo'
DEFAULT_MIN_DATE = '2020-07-01'


def _build_opener():
    """自动复用本机系统代理（含 Windows 代理设置）。"""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(urllib.request.getproxies()))
    opener.addheaders = [('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)')]
    return opener


def ensure_table(conn) -> None:
    conn.execute('''
        CREATE TABLE IF NOT EXISTS elo_club_ratings (
            snapshot_date TEXT NOT NULL,
            club TEXT NOT NULL,
            country TEXT NOT NULL DEFAULT '',
            elo REAL NOT NULL,
            rank INTEGER,
            source TEXT NOT NULL,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (snapshot_date, club)
        )
    ''')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_elo_club_date ON elo_club_ratings(snapshot_date)')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_elo_club_name ON elo_club_ratings(club, snapshot_date)')


def fetch_archive_rows(opener, min_date: str, fetched_at: str) -> tuple[list[tuple], str]:
    """下载 xgabora 官方 ClubElo 历史 CSV 并筛选 >= min_date 的半月快照。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache = RAW_DIR / 'EloRatings.csv'
    raw = None
    try:
        with opener.open(ARCHIVE_URL, timeout=45) as resp:
            raw = resp.read()
        tmp = cache.with_suffix('.csv.tmp')
        tmp.write_bytes(raw)
        tmp.replace(cache)
    except Exception as exc:
        if cache.exists():
            print(f'[ClubElo] 历史 CSV 远端拉取失败({type(exc).__name__})，回退本地缓存。', flush=True)
            raw = cache.read_bytes()
        else:
            raise
    text = raw.decode('utf-8-sig', errors='replace')
    rows = []
    max_date = ''
    for rec in csv.DictReader(io.StringIO(text)):
        snap = (rec.get('date') or '').strip()
        club = (rec.get('club') or '').strip()
        elo_s = (rec.get('elo') or '').strip()
        if not (snap and club and elo_s) or snap < min_date:
            continue
        try:
            elo = float(elo_s)
        except ValueError:
            continue
        country = (rec.get('country') or '').strip()
        rows.append((snap, club, country, elo, None, 'clubelo_archive', fetched_at))
        if snap > max_date:
            max_date = snap
    return rows, max_date


def parse_clubelo_web_html(html: str, snap_date: str, source: str, fetched_at: str) -> list[tuple]:
    """解析 http://clubelo.com/{YYYY-MM-DD} 或 /Ranking 页面中的俱乐部排名与 Elo。"""
    # 同一支球队在页面可能出现于多个子表，按 club 去重并保留首个带有效排名的记录
    dedup: dict[str, tuple] = {}
    for tr in re.findall(r'<tr[^>]*>.*?</tr>', html, re.S):
        tds = [
            re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', c)).strip()
            for c in re.findall(r'<td[^>]*>.*?</td>', tr, re.S)
        ]
        if len(tds) < 2 or not re.match(r'^\d{3,4}(?:\.\d+)?$', tds[1]):
            continue
        elo = float(tds[1])
        # 页面首列常见格式："1 BAR Barcelona" 或 "5 RMA Real Madrid" 或 "Arsenal"
        cell0 = tds[0]
        rank = None
        m = re.match(r'^(\d+)\s+([A-Z0-9]{2,4})\s+(.+)$', cell0)
        if m:
            rank = int(m.group(1))
            club = m.group(3).strip()
        else:
            m2 = re.match(r'^(\d+)\s+(.+)$', cell0)
            if m2:
                rank = int(m2.group(1))
                club = m2.group(2).strip()
            else:
                club = cell0.strip()
        if not club or club.lower() in ('club', 'team', 'elo') or len(club) > 60:
            continue
        if club not in dedup or (dedup[club][4] is None and rank is not None):
            dedup[club] = (snap_date, club, '', elo, rank, source, fetched_at)
    return list(dedup.values())


def half_month_dates_between(start_exclusive: str, end_inclusive: date) -> list[str]:
    """生成 (start_exclusive, end_inclusive] 之间所有每月 1 日和 15 日，以及 end_inclusive 当日。"""
    start_d = date.fromisoformat(start_exclusive)
    result = []
    yr, mo = start_d.year, start_d.month
    while True:
        for dy in (1, 15):
            cand = date(yr, mo, dy)
            if start_d < cand <= end_inclusive:
                result.append(cand.isoformat())
        if (yr, mo) >= (end_inclusive.year, end_inclusive.month):
            break
        mo += 1
        if mo > 12:
            yr += 1
            mo = 1
    end_iso = end_inclusive.isoformat()
    if not result or result[-1] != end_iso:
        result.append(end_iso)
    return result


def fetch_web_snapshot(opener, snap_date: str, is_today: bool, fetched_at: str) -> list[tuple]:
    """抓取指定日期（或今日 /Ranking）的 clubelo.com 网页并解析俱乐部 Elo。"""
    url = f'{CLUBELO_BASE}/Ranking' if is_today else f'{CLUBELO_BASE}/{snap_date}'
    for attempt in range(3):
        try:
            with opener.open(url, timeout=20) as resp:
                html = resp.read().decode('utf-8', errors='replace')
            rows = parse_clubelo_web_html(html, snap_date, 'clubelo_web', fetched_at)
            if rows:
                return rows
        except Exception as exc:
            if attempt == 2:
                print(f'[ClubElo] 抓取 {snap_date} 失败: {type(exc).__name__}: {exc}', flush=True)
                return []
            time.sleep(1.5 * (attempt + 1))
    return []


def main(min_date: str = DEFAULT_MIN_DATE, today_only: bool = False) -> int:
    opener = _build_opener()
    fetched_at = datetime.now(timezone.utc).isoformat()
    today = date.today()
    today_iso = today.isoformat()

    with connect(db_path=DB) as conn:
        write_with_retry(conn, lambda: ensure_table(conn))

        if today_only:
            rows = fetch_web_snapshot(opener, today_iso, True, fetched_at)
            if rows:
                write_with_retry(
                    conn,
                    lambda: conn.executemany(
                        'INSERT OR REPLACE INTO elo_club_ratings VALUES (?,?,?,?,?,?,?)',
                        rows,
                    ),
                )
            print(f'[ClubElo] 今日实时快照({today_iso})入库 {len(rows)} 支俱乐部。', flush=True)
            return 0 if rows else 1

        existing_dates = {
            r[0] for r in conn.execute('SELECT DISTINCT snapshot_date FROM elo_club_ratings').fetchall()
        }

        archive_rows, max_archive_date = fetch_archive_rows(opener, min_date, fetched_at)
        if archive_rows:
            write_with_retry(
                conn,
                lambda: conn.executemany(
                    'INSERT OR REPLACE INTO elo_club_ratings VALUES (?,?,?,?,?,?,?)',
                    archive_rows,
                ),
            )
        print(f'[ClubElo] 官方历史档案({min_date} ~ {max_archive_date})入库 {len(archive_rows)} 条。', flush=True)

        # 用历史档案中的 (club -> country) 映射回填网页快照的国家代码
        club_country = {r[1]: r[2] for r in archive_rows if r[2]}

        gap_dates = half_month_dates_between(max_archive_date or min_date, today)
        web_total = 0
        for snap in gap_dates:
            is_today = (snap == today_iso)
            if not is_today and snap in existing_dates:
                continue
            rows = fetch_web_snapshot(opener, snap, is_today, fetched_at)
            if rows:
                enriched = [
                    (r[0], r[1], club_country.get(r[1], r[2]), r[3], r[4], r[5], r[6])
                    for r in rows
                ]
                write_with_retry(
                    conn,
                    lambda batch=enriched: conn.executemany(
                        'INSERT OR REPLACE INTO elo_club_ratings VALUES (?,?,?,?,?,?,?)',
                        batch,
                    ),
                )
                web_total += len(enriched)
                print(f'[ClubElo] 官网快照 {snap}: 入库 {len(enriched)} 支俱乐部', flush=True)
            time.sleep(0.8)

        total_rows, n_dates, min_d, max_d = conn.execute(
            'SELECT COUNT(*), COUNT(DISTINCT snapshot_date), MIN(snapshot_date), MAX(snapshot_date) FROM elo_club_ratings'
        ).fetchone()
    print(f'[ClubElo] 全部完成：表 elo_club_ratings 共 {total_rows} 条，{n_dates} 个日期快照（{min_d} ~ {max_d}）。', flush=True)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='同步正宗 ClubElo 俱乐部历史与实时评分')
    parser.add_argument('--min-date', default=DEFAULT_MIN_DATE, help='历史档案起始日期（默认 2020-07-01）')
    parser.add_argument('--today', action='store_true', help='仅抓取今日实时 ClubElo 快照（供每日实盘定时运行）')
    args = parser.parse_args()
    raise SystemExit(main(min_date=args.min_date, today_only=args.today))

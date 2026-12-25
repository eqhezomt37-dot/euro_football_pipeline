"""5DollarFootballAPI 客户端、SQLite 连接与 CSV 输出等公共工具。"""
import sys as _sys
from pathlib import Path as _Path
_CODE_DIR = str(_Path(__file__).resolve().parents[1])
if _CODE_DIR not in _sys.path:
    _sys.path.insert(0, _CODE_DIR)

import csv
import datetime as dt
from email.utils import parsedate_to_datetime
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

import requests

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

_ORIG_REQUESTS_GET = requests.get
_TLS = threading.local()

BASE = 'https://api.5dollarfootballapi.com/v1'
FIVEDOLLAR_MIN_INTERVAL = 1.6


def fivedollar_min_interval():
    """返回 5Dollar 请求节拍；环境变量可覆盖 Ultra 默认的 1.6 秒。"""
    return float(os.getenv('FIVEDOLLAR_MIN_INTERVAL', str(FIVEDOLLAR_MIN_INTERVAL)))

# 代码位于 code，数据和导出目录仍在项目根目录。
ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / 'data' / 'europe_football.sqlite3'
OUT = ROOT / 'output'

ENV_KEYS = ('FIVEDOLLAR_API_KEY', 'PITCHAPI_KEY', 'ODDSPAPI_API_KEY')
# 当前赛季各外部来源的统一写法，跨赛季切换时只改这一处
SEASON_LABEL = '2026-27'
SEASON_START_YEAR = int(SEASON_LABEL.split('-')[0])
SEASON_5D = '26/27'
SEASON_PITCH = '2026/2027'
SEASON_CODE = '2627'

# 按 UTC 赛季起止日划分（避开跨年错季），兼容 5Dollar /leagues/{id}/fixtures 的 start_time/end_time 过滤
SEASON_WINDOWS = {
    '17/18': ('2017-07-01T00:00:00Z', '2018-06-30T23:59:59Z'),
    '18/19': ('2018-07-01T00:00:00Z', '2019-06-30T23:59:59Z'),
    '19/20': ('2019-07-01T00:00:00Z', '2020-08-19T23:59:59Z'),  # 疫情复赛延至 2020-08 中旬，避开 20/21 法甲 08-21 揭幕战
    '20/21': ('2020-08-20T00:00:00Z', '2021-06-30T23:59:59Z'),
    '21/22': ('2021-07-01T00:00:00Z', '2022-06-30T23:59:59Z'),
    '22/23': ('2022-07-01T00:00:00Z', '2023-06-30T23:59:59Z'),
    '23/24': ('2023-07-01T00:00:00Z', '2024-06-30T23:59:59Z'),
    '24/25': ('2024-07-01T00:00:00Z', '2025-06-30T23:59:59Z'),
    '25/26': ('2025-07-01T00:00:00Z', '2026-06-30T23:59:59Z'),
    '26/27': ('2026-07-01T00:00:00Z', '2027-06-30T23:59:59Z'),
}

BIG5_LEAGUES = ('英超', '西甲', '意甲', '德甲', '法甲')
# 5Dollar 联赛 ID（与 PitchAPI 的 l_ 开头 ID 不同），统一收拢避免各脚本重复硬编码
FIVEDOLLAR_LEAGUES = {
    '英超': 4160026622, '西甲': 4212821298, '意甲': 3405541143,
    '德甲': 686337048, '法甲': 3614399544, '德乙': 2408766419,
    '英冠': 1161691669, '西乙': 3685896960, '意乙': 2098117182,
    '法乙': 3019278554, '荷甲': 137325260, '葡超': 650171110,
}
NON_BIG5_LEAGUES = ('英冠', '西乙', '意乙', '德乙', '法乙', '荷甲', '葡超')
FIVEDOLLAR_CUPS = {
    '欧冠': 2187079931, '欧联': 2629778952, '欧协联': 51996766, '欧协联22/23': 1796163392,
    '英足总杯': 4270478511, '英联赛杯': 1992465581, '国王杯': 1533388495,
    '德国杯': 367052296, '意大利杯': 3059168045, '法国杯': 2003453852,
}
FIVEDOLLAR_INTL = {
    '欧国联': 2020098592, '欧国联A': 80636319, '欧国联B': 2272692175,
    '欧国联C': 997232971, '欧国联D': 2095840468, '中北美欧国联': 426261457,
    '欧洲杯2024': 2812866878, '欧洲杯2024预选赛': 1777644924,
    '世界杯2026': 2127451752, '世界杯2022': 62484285, '世预赛附加赛': 1640978983,
    '欧洲区世预赛': 2354864595, '南美世预赛': 1857290146, '亚洲世预赛': 3453063339,
    '非洲世预赛': 3990594575, '中北美世预赛': 38370197, '美洲杯': 568775569,
    '非洲杯': 881488710, '非洲杯预选赛': 2810922035, '亚洲杯': 104905891,
    '国际友谊赛': 1614730220,
}


def load_env_vars(allowed_keys=None, *, prefixes: tuple[str, ...] = (), env_file: Path | None = None, skip_empty: bool = False) -> None:
    """按白名单或前缀从项目 .env 补齐环境变量；已有系统环境变量优先。"""
    target = Path(env_file) if env_file is not None else (ROOT / '.env')
    if not target.is_file():
        return
    allowed = set(allowed_keys) if allowed_keys is not None else None
    for entry in target.read_text(encoding='utf-8-sig').splitlines():
        key, separator, value = entry.partition('=')
        clean_key = key.strip()
        if not separator or not clean_key:
            continue
        if (allowed is not None and clean_key in allowed) or (prefixes and clean_key.startswith(prefixes)):
            clean_val = value.strip().strip('"\'')
            if skip_empty and not clean_val:
                continue
            os.environ.setdefault(clean_key, clean_val)


def load_keys():
    """用项目根目录的 .env 补齐密钥；已设置的同名环境变量优先。"""
    load_env_vars(ENV_KEYS, skip_empty=True)


def normalize_fixture_id(value) -> str:
    """统一去除空白与 5Dollar- 前缀，输出标准化比赛 ID 文本。"""
    return str(value or '').strip().removeprefix('5Dollar-')


def build_subprocess_env(base_env=None) -> dict[str, str]:
    """构造无缓存且单线程的子进程环境变量，避免缓存残留与线程爆炸。"""
    env = dict(os.environ if base_env is None else base_env)
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[name] = '1'
    return env


def open_readonly_db(db_path: Path | str = DB, timeout: int = 15) -> sqlite3.Connection:
    """以只读 URI 模式打开 SQLite 并强制启用 query_only，杜绝意外写入。"""
    raw = str(db_path)
    if raw == ':memory:':
        return sqlite3.connect(raw, timeout=timeout)
    if raw.startswith('file:'):
        if 'mode=ro' not in raw:
            raise ValueError(f'只读数据库连接 URI 必须包含 mode=ro：{raw}')
        conn = sqlite3.connect(raw, uri=True, timeout=timeout)
    else:
        resolved = Path(db_path).resolve().as_posix()
        conn = sqlite3.connect(f'file:{resolved}?mode=ro', uri=True, timeout=timeout)
    conn.execute('PRAGMA query_only=ON')
    return conn


class APIError(RuntimeError):
    pass


class Client:
    def __init__(self, key, min_interval=None, retry_429=False):
        if not key:
            raise APIError('缺少 FIVEDOLLAR_API_KEY 环境变量；请勿把密钥写入代码。')
        self.session = requests.Session()
        self.session.headers.update({'Authorization': f'Bearer {key}', 'Accept': 'application/json'})
        self.calls = 0
        self.min_interval = fivedollar_min_interval() if min_interval is None else min_interval
        self.retry_429 = retry_429
        self._last_call = 0.0

    def get(self, path, **params):
        # 按配置节拍限制请求频率，并在启用时对 429 自动退避重试。
        for attempt in range(3):
            if self.min_interval > 0 and self._last_call > 0:
                wait = self.min_interval - (time.monotonic() - self._last_call)
                if wait > 0:
                    time.sleep(wait)
            try:
                r = self.session.get(BASE + path, params=params or None, timeout=30)
            except requests.RequestException as exc:
                self._last_call = time.monotonic()
                if attempt == 2:
                    raise APIError(f'网络连接失败: {type(exc).__name__}: {exc}') from exc
                time.sleep(2 ** attempt)
                continue
            self._last_call = time.monotonic()
            self.calls += 1
            if r.status_code == 429:
                retry_after = r.headers.get('Retry-After', '未知')
                if self.retry_429 and attempt < 2:
                    try:
                        delay = float(retry_after)
                    except (TypeError, ValueError):
                        try:
                            retry_at = parsedate_to_datetime(retry_after)
                            delay = max(0.0, (retry_at - dt.datetime.now(retry_at.tzinfo)).total_seconds())
                        except (TypeError, ValueError, OverflowError):
                            delay = 11.0
                    time.sleep(max(self.min_interval, delay))
                    continue
                raise APIError('请求达到额度(429)。已采集内容已经保存在 SQLite。请等额度恢复后重跑；'
                               f'Retry-After={retry_after}')
            if r.status_code in (401, 403):
                raise APIError(f'HTTP {r.status_code}: 认证、套餐或历史权限不足；请检查方案。错误详情: {r.text[:350]}')
            if r.status_code >= 500 and attempt < 2:
                time.sleep(2 ** attempt)
                continue
            if not r.ok:
                raise APIError(f'HTTP {r.status_code} 查询 {path}: {r.text[:350]}')
            payload = r.json()
            if payload.get('success') not in (1, True):
                raise APIError(f'服务端报告失败 {path}: {str(payload.get("error"))[:350]}')
            remaining = r.headers.get('X-RateLimit-Remaining')
            print(f'GET {path} 成功; remaining={remaining if remaining is not None else "?"}')
            return payload
        raise APIError('网络重试已耗尽')


def connect(db_path=None, timeout=30, readonly=False):
    """统一打开 SQLite 连接（默认读写开启 WAL 与 30s 锁等待；支持只读模式）。"""
    target = Path(db_path) if db_path is not None else DB
    if readonly:
        conn = open_readonly_db(target, timeout=timeout)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA busy_timeout=30000')
        return conn
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, timeout=timeout)
    conn.row_factory = sqlite3.Row
    # 启用 WAL 模式与较长 busy_timeout 提升并发读写容错；遇短暂锁或只读场景防御性忽略
    try:
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('PRAGMA busy_timeout=30000')
    except sqlite3.OperationalError:
        pass
    conn.executescript('''
    CREATE TABLE IF NOT EXISTS fixtures (
      fixture_id INTEGER PRIMARY KEY, league_id INTEGER, kickoff_utc TEXT,
      season TEXT, status TEXT, home_id INTEGER, home_team TEXT,
      away_id INTEGER, away_team TEXT, home_corners INTEGER, away_corners INTEGER,
      home_yellows INTEGER, away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER,
      home_goals INTEGER, away_goals INTEGER, raw_json TEXT, fetched_at TEXT
    );
    -- 只记录已完赛后的身份修订，与原始记录同事务提交，赛前正常改期不告警。
    CREATE TABLE IF NOT EXISTS fixture_revisions (
      fixture_id INTEGER NOT NULL, changed_at TEXT NOT NULL,
      old_kickoff TEXT, new_kickoff TEXT,
      old_home_id INTEGER, new_home_id INTEGER, old_away_id INTEGER, new_away_id INTEGER
    );
    CREATE TRIGGER IF NOT EXISTS audit_finished_fixture
    AFTER UPDATE OF kickoff_utc, home_id, away_id ON fixtures
    WHEN OLD.status='finished' AND (
      julianday(OLD.kickoff_utc) IS NOT julianday(NEW.kickoff_utc)
      OR OLD.home_id IS NOT NEW.home_id OR OLD.away_id IS NOT NEW.away_id
    )
    BEGIN
      INSERT INTO fixture_revisions VALUES (
        NEW.fixture_id, CURRENT_TIMESTAMP, OLD.kickoff_utc, NEW.kickoff_utc,
        OLD.home_id, NEW.home_id, OLD.away_id, NEW.away_id
      );
    END;
    CREATE TABLE IF NOT EXISTS fixture_odds (
      fixture_id INTEGER PRIMARY KEY, bet365_json TEXT NOT NULL,
      raw_json TEXT NOT NULL, fetched_at TEXT,
      FOREIGN KEY(fixture_id) REFERENCES fixtures(fixture_id)
    );
    ''')
    return conn


def write_with_retry(conn, fn, retries=5):
    """短事务写入，遇短暂 SQLite locked 自动退避重试。"""
    for attempt in range(retries):
        try:
            with conn:
                return fn()
        except sqlite3.OperationalError as exc:
            if 'locked' not in str(exc).lower() or attempt == retries - 1:
                raise
            time.sleep(min(2 ** attempt, 8))


def ensure_source_raw(conn):
    """确保五大联赛原始响应表 source_raw 存在（单一 DDL 真源）。"""
    conn.execute('''CREATE TABLE IF NOT EXISTS source_raw (
        source TEXT, league TEXT, season TEXT, source_id TEXT,
        payload TEXT NOT NULL, fetched_at TEXT NOT NULL,
        PRIMARY KEY(source, source_id))''')


def ensure_context_raw(conn):
    """确保赛程/名单/裁判/临场主帅原始表 context_raw 存在（单一 DDL 真源）。"""
    conn.execute('''CREATE TABLE IF NOT EXISTS context_raw (
        source TEXT NOT NULL, competition TEXT NOT NULL, season TEXT NOT NULL,
        match_id TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL, fetched_at TEXT NOT NULL,
        PRIMARY KEY (source, competition, season, match_id, kind))''')


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def get_nested(obj, *keys):
    for key in keys:
        if not isinstance(obj, dict):
            return None
        obj = obj.get(key)
    return obj


# 5Dollar 上游错标赛事或作废/误录场次保护表：防止后续同步重放覆盖已核实的库内修正
FIXTURE_OVERRIDES = {
    613283891: {'league_id': 367052296},    # 25/26 德国杯 勒沃库森 vs 拜仁（上游错标德甲）
    1380401103: {'league_id': 367052296},   # 25/26 德国杯 斯图加特 vs 弗赖堡（上游错标德甲）
    3942457414: {'league_id': 1533388495},  # 25/26 国王杯 马竞 vs 皇家社会（上游错标西甲）
    1465339856: {'status': 'canceled'},     # 23/24 法甲 蒙彼利埃 vs 克莱蒙（鞭炮腰斩作废局，重赛为 3272757488）
    1310320266: {'status': 'canceled'},     # 23/24 意甲 国米 0-0 米兰（上游误录假场）
}


def save_fixture(conn, fixture, season):
    teams = fixture.get('teams') or {}
    home, away = teams.get('home') or {}, teams.get('away') or {}
    corners, cards = fixture.get('corners') or {}, fixture.get('cards') or {}
    goals = fixture.get('goals') or {}
    fid = fixture['id']
    try:
        override = FIXTURE_OVERRIDES.get(int(fid), {})
    except (TypeError, ValueError):
        override = {}
    league_id = override.get('league_id', get_nested(fixture, 'league', 'id'))
    status = override.get('status', fixture.get('status'))
    row = (
        fid, league_id, fixture.get('kickoff_utc'), season,
        status, home.get('id'), home.get('name'), away.get('id'), away.get('name'),
        corners.get('home'), corners.get('away'), get_nested(cards,'home','yellow'),
        get_nested(cards,'away','yellow'), get_nested(cards,'home','red'), get_nested(cards,'away','red'),
        goals.get('home'), goals.get('away'), json.dumps(fixture, ensure_ascii=False), now())
    conn.execute('''INSERT INTO fixtures VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
      ON CONFLICT(fixture_id) DO UPDATE SET
        league_id=excluded.league_id,kickoff_utc=excluded.kickoff_utc,
        season=excluded.season,status=excluded.status,
        home_id=excluded.home_id,home_team=excluded.home_team,
        away_id=excluded.away_id,away_team=excluded.away_team,
        home_corners=excluded.home_corners,away_corners=excluded.away_corners,
        home_yellows=excluded.home_yellows,away_yellows=excluded.away_yellows,
        home_reds=excluded.home_reds,away_reds=excluded.away_reds,
        home_goals=excluded.home_goals,away_goals=excluded.away_goals,
        raw_json=excluded.raw_json,fetched_at=excluded.fetched_at''', row)


def odds_block(payload):
    data = payload.get('data') or {}
    for book in data.get('bookmakers') or []:
        if book.get('slug') == 'bet365':
            return book.get('odds') or {}
    return {}


_ODDS_LINE_MARKETS = {
    'asian_handicap': ('home', 'away'), 'goal_line': ('over', 'under'),
    'corner_asian': ('home', 'away'), 'corner_line': ('over', 'under'),
    'card_asian': ('home', 'away'), 'card_line': ('over', 'under'),
    'asian_handicap_half': ('home', 'away'), 'goal_line_half': ('over', 'under'),
    'corner_line_half': ('over', 'under'),
}


def normalize_list_odds_payload(fixture):
    """只接受可无损写入 fixture_odds 的 Bet365 列表赔率结构。"""
    fixture_id = fixture.get('id') if isinstance(fixture, dict) else None
    raw = fixture.get('odds') if isinstance(fixture, dict) else None
    if fixture_id is None:
        return None
    # 列表接口可能直接返回标准 bookmaker 列表，也可能仅给精简的盘口摘要。
    bookmakers = raw if isinstance(raw, list) else (raw.get('bookmakers') if isinstance(raw, dict) else None)
    if not isinstance(bookmakers, list):
        return None
    bet365 = next((book for book in bookmakers if isinstance(book, dict) and book.get('slug') == 'bet365'), None)
    odds = bet365.get('odds') if bet365 else None
    if not isinstance(odds, dict):
        return None
    for market, sides in _ODDS_LINE_MARKETS.items():
        values = odds.get(market)
        if not isinstance(values, dict):
            return None
        for period in ('opening', 'closing'):
            quote = values.get(period)
            if not isinstance(quote, dict) or quote.get('line') in (None, ''):
                return None
            if any(quote.get(side) in (None, '') for side in sides):
                return None
    return {'success': 1, 'data': {'fixture_id': fixture_id, 'bookmakers': bookmakers}}


def has_complete_fixture_detail(fixture):
    """核对 big5_report 消费的 5Dollar 统计、比分、角球、牌数和事件字段。"""
    if not isinstance(fixture, dict):
        return False
    for group, sides in (
        ('goals', ('home', 'away', 'half_home', 'half_away')),
        ('corners', ('home', 'away', 'half_home', 'half_away')),
    ):
        values = fixture.get(group)
        if not isinstance(values, dict) or any(values.get(side) in (None, '') for side in sides):
            return False
    cards = fixture.get('cards')
    if not isinstance(cards, dict) or any(
        get_nested(cards, side, color) in (None, '')
        for side in ('home', 'away') for color in ('yellow', 'red')
    ):
        return False
    stats = fixture.get('statistics')
    full_fields = ('attacks', 'dangerous_attacks', 'shots_off_target')
    half_fields = ('attacks', 'dangerous_attacks', 'shots_on_target', 'shots_off_target', 'possession')
    if not isinstance(stats, dict) or any(
        get_nested(stats, field, side) in (None, '') for field in full_fields for side in ('home', 'away')
    ) or any(get_nested(stats, 'first_half', field, side) in (None, '')
             for field in half_fields for side in ('home', 'away')):
        return False
    events = fixture.get('events')
    if not isinstance(events, list):
        return False
    for event in events:
        if not isinstance(event, dict):
            return False
        if event.get('type') in ('corner', 'yellow_card', 'red_card') and (
            event.get('team') not in ('home', 'away') or event.get('minute') is None
            or event.get('count') is None
        ):
            return False
    return True


def save_odds(conn, fixture_id, payload):
    odds = odds_block(payload)
    conn.execute('''INSERT INTO fixture_odds VALUES (?,?,?,?)
      ON CONFLICT(fixture_id) DO UPDATE SET
        bet365_json=excluded.bet365_json,raw_json=excluded.raw_json,fetched_at=excluded.fetched_at''',
       (fixture_id,json.dumps(odds,ensure_ascii=False),json.dumps(payload,ensure_ascii=False),now()))
    return odds


def decode_json(value):
    """优先解码热路径的 JSON，保留标准库对异常输入的处理。"""
    if _orjson is not None:
        try:
            return _orjson.loads(value)
        except Exception:
            pass
    return json.loads(value)


def text_id_batches(values, size: int = 800):
    """将 SQLite 绑定用的文本 ID 去空、排序并按参数数量分批。"""
    ids = sorted({str(v) for v in values if v is not None and str(v)})
    for start in range(0, len(ids), size):
        yield ids[start:start + size]


def read_csv(path):
    """读 UTF-8 BOM 的中文 CSV，文件不存在时返回空列表。"""
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(filename,fieldnames,rows):
    path = OUT / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.csv.tmp')
    with temp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fieldnames,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    print('生成', path)


def thread_session_get(url, requests_mod=None, **kwargs):
    """线程本地 requests.Session 长连接 GET；若单测 monkeypatch 了 requests.get 则自动走之。"""
    mod = requests_mod or requests
    if mod.get is not _ORIG_REQUESTS_GET:
        return mod.get(url, **kwargs)
    session = getattr(_TLS, 'session', None)
    if session is None:
        session = requests.Session()
        _TLS.session = session
    return session.get(url, **kwargs)


def should_seal_missing(starts_ts, checked_ts, now_ts, checked_after_finish=True,
                        seal_days=14, min_recheck_days=3):
    """判断已完赛但缺失裁判/名单的历史场次是否应封存跳过日常重扫。

    仅当开赛时间有效、开赛已满 seal_days 天、且赛后满 min_recheck_days 天后已复查过仍缺失时封存，
    避免完赛当天刚查过一次就被提前封存而漏掉上游次日补录的数据。
    """
    return bool(
        checked_after_finish
        and starts_ts and starts_ts > 0
        and checked_ts and checked_ts > 0
        and starts_ts < now_ts - seal_days * 86400
        and checked_ts >= starts_ts + min_recheck_days * 86400
    )


def season_months(start_year=None, now_dt=None, back_months=1, forward_months=2,
                  full=False, cap_to_now=False):
    """返回赛季 YYYYMM 月份列表；日常模式仅取当前月份前后窗口，--full 或冷启动取全季。"""
    if start_year is None:
        start_year = SEASON_START_YEAR
    now_dt = now_dt or dt.datetime.now(dt.timezone.utc)
    all_pairs = [(start_year, m) for m in range(8, 13)] + [(start_year + 1, m) for m in range(1, 8)]
    if cap_to_now:
        all_pairs = [p for p in all_pairs if p <= (now_dt.year, now_dt.month)]
    if full or not all_pairs:
        return [f'{y}{m:02}' for y, m in all_pairs]
    cur = now_dt.year * 12 + (now_dt.month - 1)
    lo, hi = cur - back_months, cur + forward_months
    window = [f'{y}{m:02}' for y, m in all_pairs if lo <= y * 12 + (m - 1) <= hi]
    return window or [f'{y}{m:02}' for y, m in all_pairs[-1:]]


_SEASON_SEP_RE = re.compile(r'^(\d{2}|\d{4})\s*[/\-]\s*(\d{2}|\d{4})$')
_SEASON_COMPACT_RE = re.compile(r'^(\d{2})(\d{2})$')


def normalize_season(season: str) -> str:
    """将任意跨年赛季写法（如 '21/22'、'2021-2022'、'2223'）统一为 'YYYY-YY'。"""
    if season is None:
        return ''
    text = str(season).strip()
    if not text:
        return ''
    m = _SEASON_SEP_RE.match(text)
    if m:
        y1, y2 = m.group(1), m.group(2)
    else:
        m = _SEASON_COMPACT_RE.match(text)
        # 排除 '2021' 这类 19xx/20xx 单年数字被误拆为 YYZZ
        if not m or text.startswith(('19', '20')):
            return text
        y1, y2 = m.group(1), m.group(2)
    start = int(y1) + (2000 if len(y1) == 2 else 0)
    end_short = int(y2[-2:])
    if len(y2) == 4 and int(y2) != start + 1:
        return text
    if end_short != (start + 1) % 100:
        return text
    return f'{start:04d}-{end_short:02d}'


def ensure_fixture_odds_history(conn):
    """仅创建赛前逐笔赔率历史表，不触碰现有赔率表。"""
    conn.execute('''
        CREATE TABLE IF NOT EXISTS fixture_odds_history (
            fixture_id INTEGER NOT NULL,
            market TEXT NOT NULL,
            bookmaker TEXT NOT NULL DEFAULT 'bet365',
            ticks_json TEXT NOT NULL,
            tick_count INTEGER NOT NULL,
            min_recorded_at TEXT,
            max_recorded_at TEXT,
            is_complete INTEGER NOT NULL DEFAULT 1,
            fetched_at TEXT NOT NULL,
            PRIMARY KEY (fixture_id, market, bookmaker)
        )
    ''')

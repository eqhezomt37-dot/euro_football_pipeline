"""历史外盘首末有效报价与传足训练时点。调用方提供只读连接。"""
import json

import pandas as pd

from core.zc_elo import pull_elo


EXTERNAL_MARKETS = {
    "1x2": ("ww", ("h", "d", "a")),
    "asian": ("ww_ah", ("h", "a", "line")),
    "goalline": ("ww_total", ("o", "u", "line")),
}


def pull_external(main, requests):
    """一次 SQL 拉首末有效历史快照，JSON 展开留在 SQLite，避开逐场 Python 循环。"""
    keys = requests[["main_fixture_id", "cutoff_utc"]].drop_duplicates().dropna().copy()
    keys["limit_ts"] = keys.cutoff_utc.dt.as_unit("ns").astype("int64") // 10 ** 9
    req = json.dumps(list(keys[["main_fixture_id", "limit_ts"]].itertuples(index=False, name=None)), default=int)
    sql = """
    WITH req AS (
      SELECT value->>0 AS fixture_id, value->>1 AS cutoff FROM json_each(?)
    ), prices AS (
      SELECT o.fixture_id AS main_fixture_id, r.cutoff, o.market, lower(o.bookmaker) AS bookmaker,
        t.key AS seq, unixepoch(t.value->>'$.recorded_at') AS ts,
        t.value->>'$.home' AS h, t.value->>'$.draw' AS d, t.value->>'$.away' AS a,
        t.value->>'$.over' AS o, t.value->>'$.under' AS u, t.value->>'$.line' AS line
      FROM req r
      CROSS JOIN fixture_odds_history o
      JOIN json_each(o.ticks_json) t
      WHERE o.fixture_id = r.fixture_id AND o.is_complete=1
        AND (o.bookmaker='bet365' AND o.market IN ('1x2','asian','goalline')
             OR o.bookmaker IN ('crown','pinnacle') AND o.market='1x2')
        AND t.value->>'$.minute' IS NULL AND ts <= r.cutoff
    ), valid AS (
      SELECT *, row_number() over (
              PARTITION BY main_fixture_id, cutoff, market, bookmaker ORDER BY ts, seq
             ) AS earliest,
             row_number() over (
              PARTITION BY main_fixture_id, cutoff, market, bookmaker ORDER BY ts DESC, seq
             ) AS latest
      FROM prices
      WHERE market='1x2' AND CAST(h AS REAL)>1 AND CAST(d AS REAL)>1 AND CAST(a AS REAL)>1
         OR market='asian' AND line IS NOT NULL AND CAST(h AS REAL)>1 AND CAST(a AS REAL)>1
         OR market='goalline' AND line IS NOT NULL AND CAST(o AS REAL)>1 AND CAST(u AS REAL)>1
    )
    SELECT main_fixture_id, cutoff, market, bookmaker, ts, h, d, a, o, u, line,
      earliest=1 AS is_first, latest=1 AS is_last
    FROM valid WHERE earliest=1 OR latest=1
    """
    quotes = pd.read_sql_query(sql, main, params=(req,))
    quotes["cutoff_utc"] = pd.to_datetime(quotes.cutoff, unit="s", utc=True)
    quotes["ts"] = pd.to_datetime(quotes.ts, unit="s", utc=True)
    for market, (prefix, cols) in EXTERNAL_MARKETS.items():
        group = quotes.loc[quotes.market.eq(market) & quotes.bookmaker.eq("bet365")]
        for point, label in (("is_last", prefix), ("is_first", f"{prefix.split('_')[0]}_open{prefix[2:]}")):
            suffixes = [*cols, "ts"]
            renamed = {col: f"{label}_{col}" for col in cols}
            renamed["ts"] = f"{label}_quote_ts"
            latest = group.loc[group[point].eq(1), ["main_fixture_id", "cutoff_utc", *suffixes]]
            keys = keys.merge(latest.rename(columns=renamed), on=["main_fixture_id", "cutoff_utc"],
                              how="left", validate="one_to_one")
    for prefix in ("crown", "pinnacle"):
        # 当前历史库无覆盖。只允许未来补齐的、有明确时戳的真实历史报价。
        group = quotes.loc[quotes.bookmaker.eq(prefix) & quotes.market.eq("1x2") & quotes.is_last.eq(1)]
        fields = {"h": f"{prefix}_h", "d": f"{prefix}_d", "a": f"{prefix}_a", "ts": f"{prefix}_quote_ts"}
        keys = keys.merge(group[["main_fixture_id", "cutoff_utc", *fields]].rename(columns=fields),
                          on=["main_fixture_id", "cutoff_utc"], how="left", validate="one_to_one")
    values = keys.columns.difference(["main_fixture_id", "cutoff_utc", "limit_ts"])
    numeric = [col for col in values if not col.endswith("_ts")]
    keys[numeric] = keys[numeric].apply(pd.to_numeric, errors="coerce").astype("float64")
    return keys.drop(columns="limit_ts")


def zc_history(conn, df):
    """传足只复用场次关系，训练和回放按该期模型启动时间重取报价。"""
    df = df.copy()
    sale = pd.to_datetime(df.sale_end_time).dt.tz_localize("Asia/Shanghai")
    df["cutoff_utc"] = sale.dt.tz_convert("UTC") - pd.Timedelta(minutes=185)
    df.loc[df.kickoff_utc.isna() | (df.kickoff_utc <= df.cutoff_utc), "main_fixture_id"] = pd.NA
    keys = ["main_fixture_id", "cutoff_utc"]
    # 复用原研究取数，按实际启动时间重取初盘与最后一笔，原缓存 19 点可能越界。
    odds = pull_external(conn, df)
    elo = pull_elo(conn, df)
    for col in odds.filter(regex="_quote_ts$"):
        assert not (odds[col] > odds.cutoff_utc).any()
    return df.merge(odds, on=keys, how="left", validate="many_to_one").merge(elo, on=keys, how="left", validate="many_to_one")

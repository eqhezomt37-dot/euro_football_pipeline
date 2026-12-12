"""六大次级联赛 × V3.3 C1 全 20 池一次性真 T-20 摸底。"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent
for _path in (ROOT, ROOT / "code", ROOT / "research/experiments/EXP-V33-C0-C1"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from core.common import DB, FIVEDOLLAR_LEAGUES, open_readonly_db
from model.configs import get_spec
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.pools import filter_pool
from model.core.resource_scheduler import set_process_priority_windows
from model.core.v2_engine import fit_v2_spec_bundle, predict_v2_spec_bundle
from model.features import build_big5_v2 as base_builder
from model.features import v32_new_features
from model.features.water_lines import derive_market_eff_lines
from model.pipelines.paths import DATASETS_DIR
import run_c0_c1_experiment as c1exp

LEAGUES = ("英冠", "西乙", "意乙", "法乙", "荷甲", "葡超")
DEV = ("2023-24", "2024-25", "2025-26")
REF = "2026-27"
SEASONS = ("22/23", "23/24", "24/25", "25/26", "26/27")
DATASET = EXP / "full20_dataset.parquet"
SPINE = EXP / "fixtures_spine.parquet"
OOF = EXP / "full20_oof.parquet"
WINDOWS = EXP / "windows"
REPORT = EXP / "M2_6leagues_20markets_V33_C1_report.md"
META = EXP / "timings.json"
MARKET_MAP = {
    "asian": "asian_handicap", "goalline": "goal_line",
    "asian_half": "asian_handicap_half", "goalline_half": "goal_line_half",
    "corner_asian": "corner_asian", "corner": "corner_line",
    "corner_half": "corner_line_half", "cards_asian": "card_asian",
    "cards": "card_line", "1x2": "1x2",
}
REAL_KEYS = ("asian_handicap", "goal_line", "asian_handicap_half", "goal_line_half",
             "corner_asian", "corner_line", "corner_line_half", "card_asian", "card_line")
DERIVED_KEYS = tuple(f"{side}_{cat}_{half}" for cat, half in
                     (("goal", "ft"), ("goal", "h1"), ("corner", "ft"),
                      ("corner", "h1"), ("card", "ft")) for side in ("home", "away"))
ALL_KEYS = (*REAL_KEYS, "corner_asian_half", *DERIVED_KEYS)
_WORK: dict = {}


def quote_rows(db_path: Path = DB) -> tuple[dict[int, dict], pd.DataFrame]:
    """一次只读查询展开 JSON 历史，SQL 窗函数取每个市场赛前 T-20 最后有效报价。"""
    ids = tuple(FIVEDOLLAR_LEAGUES[name] for name in LEAGUES)
    marks = ",".join("?" for _ in ids)
    # 同一条 SQL 返回赛果脊柱和逐市场盘口；盘口为空的场次也保留在覆盖分母。
    sql = f"""
    WITH raw AS (
      SELECT f.fixture_id, f.league_id, f.season, f.kickoff_utc, f.home_id, f.away_id,
             f.home_team, f.away_team, h.market, j.key AS tick_no,
             json_extract(j.value,'$.recorded_at') AS recorded_at,
             json_extract(j.value,'$.line') AS line,
             json_extract(j.value,'$.home') AS home, json_extract(j.value,'$.away') AS away,
             json_extract(j.value,'$.over') AS over, json_extract(j.value,'$.under') AS under,
             json_extract(j.value,'$.draw') AS draw,
             json_extract(j.value,'$.minute') AS minute
      FROM fixtures f
      LEFT JOIN fixture_odds_history h ON h.fixture_id=f.fixture_id AND h.bookmaker='bet365'
           AND h.market IN ('asian','goalline','asian_half','goalline_half','corner_asian',
                            'corner','corner_half','cards_asian','cards','1x2')
      LEFT JOIN json_each(h.ticks_json) j
      WHERE f.league_id IN ({marks}) AND f.season IN ('22/23','23/24','24/25','25/26','26/27')
        AND f.status IN ('finished','complete','completed','FT','完赛')
    ), valid AS (
      SELECT *, ROW_NUMBER() OVER(PARTITION BY fixture_id,market
          ORDER BY unixepoch(recorded_at) DESC, CAST(tick_no AS INTEGER) DESC) AS rn_close,
          ROW_NUMBER() OVER(PARTITION BY fixture_id,market
          ORDER BY unixepoch(recorded_at), CAST(tick_no AS INTEGER)) AS rn_open
      FROM raw
      WHERE minute IS NULL AND recorded_at IS NOT NULL
        AND unixepoch(recorded_at) <= unixepoch(kickoff_utc)-1200
        AND ((market='1x2' AND home>1.01 AND away>1.01 AND draw>1.01)
          OR (market IN ('asian','asian_half','corner_asian','cards_asian')
              AND line IS NOT NULL AND home>1.01 AND away>1.01)
          OR (market IN ('goalline','goalline_half','corner','corner_half','cards')
              AND line IS NOT NULL AND over>1.01 AND under>1.01))
    )
    SELECT * FROM valid WHERE rn_close=1 OR rn_open=1
    """
    with closing(open_readonly_db(db_path)) as conn:
        assert conn.execute("PRAGMA query_only").fetchone()[0] == 1
        rows = pd.read_sql_query(sql, conn, params=ids)
    # SQL 只负责确定历史快照；转换为生产构建器熟悉的 opening/closing 结构。
    spine = rows[["fixture_id", "league_id", "season", "kickoff_utc", "home_id", "away_id",
                  "home_team", "away_team"]].drop_duplicates("fixture_id").copy()
    spine["fixture_id"] = pd.to_numeric(spine["fixture_id"], errors="raise").astype(np.int64)
    quotes: dict[int, dict] = {}
    for r in rows.itertuples(index=False):
        if r.market not in MARKET_MAP:
            continue
        key = MARKET_MAP[r.market]
        tick = {k: v for k, v in (("line", r.line), ("home", r.home), ("away", r.away),
                                  ("over", r.over), ("under", r.under), ("draw", r.draw))
                if pd.notna(v)}
        entry = quotes.setdefault(int(r.fixture_id), {}).setdefault(key, {})
        if r.rn_open == 1:
            entry["opening"] = tick
        if r.rn_close == 1:
            entry["closing"] = tick
            entry["quote_time"] = r.recorded_at
    return quotes, spine


def causal_builder(quotes: dict[int, dict]):
    """只在实验进程内复用生产构建函数，替换联赛和报价输入，不修改生产文件。"""
    source = inspect.getsource(base_builder.build_big5_v2_dataset)
    changes = {
        'b365 = b365_map.get(fid, {})': 'b365 = t20_quotes.get(fid, {})',
        'if mk == "corner_asian" and fid in titan_map:': 'if False:  # 禁止收盘 Titan 盘口兜底',
        'as_of_utc=decision_as_of_utc)':
            'as_of_utc=dict(zip(event_input["match_id"].astype(np.int64), '
            '(pd.to_datetime(event_input["kickoff_utc"], utc=True) - pd.Timedelta(minutes=20)))))',
    }
    for old, new in changes.items():
        if source.count(old) != 1:
            raise RuntimeError(f"生产构建器接口已变，停止实验：{old}")
        source = source.replace(old, new)
    original_spine = base_builder.build_match_spine

    def t20_spine(*args, **kwargs):
        frame = original_spine(*args, **kwargs)
        # 裁判、积分榜与赛果状态均在 T-20 决策时间冲刷。
        frame["decision_as_of_utc"] = pd.to_datetime(frame["kickoff_utc"], utc=True) - pd.Timedelta(minutes=20)
        frame["effective_as_of_utc"] = frame["decision_as_of_utc"]
        spine_out = frame[["fixture_id", "league", "season", "kickoff_utc", "home_id", "away_id",
                           "home_team", "away_team"]].copy()
        spine_out["league_id"] = spine_out["league"].map(FIVEDOLLAR_LEAGUES)
        spine_out.to_parquet(SPINE, index=False)
        return frame

    scope = dict(vars(base_builder))
    # 外部进程只写非目标联赛的 odds_history：固定全库文件指纹，保留行级 SQL 只读与时间门禁。
    frozen_stat = base_builder._db_stat_fingerprint(DB)
    scope.update(BIG5_LEAGUES=LEAGUES, t20_quotes=quotes, build_match_spine=t20_spine,
                 _db_stat_fingerprint=lambda _: frozen_stat)
    exec(compile(source, str(base_builder.__file__), "exec"), scope)
    return scope["build_big5_v2_dataset"]


def build() -> None:
    if DATASET.is_file():
        print(f"[构表] 复用 {DATASET}", flush=True)
        return
    t0 = time.perf_counter()
    EXP.mkdir(parents=True, exist_ok=True)
    quotes, spine = quote_rows()
    print(f"[构表] 只读 SQL 完成：{len(spine):,} 场，{len(quotes):,} 场有赛前盘口，{time.perf_counter()-t0:.1f}s", flush=True)
    builder = causal_builder(quotes)
    df = builder(db_path=DB, out_path=DATASET, checkpoint_dir=EXP / "checkpoint",
                 feature_version="v3", water_kappas="poisson")
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
    df = filter_pool(df, "all_20")
    df = df.loc[df["league"].isin(LEAGUES) & df["market_key"].isin(ALL_KEYS)].copy()
    # 真盘必须能在历史 T-20 快照中追溯，派生盘只能由同场真实父盘生成。
    valid_pair = {(fid, key) for fid, entry in quotes.items() for key, value in entry.items() if "closing" in value}
    real = df["market_key"].isin(REAL_KEYS)
    trace = pd.MultiIndex.from_frame(df[["match_id", "market_key"]]).isin(valid_pair)
    df = df.loc[~real | trace].copy()
    df["quote_time"] = [quotes.get(int(fid), {}).get(str(key), {}).get("quote_time")
                        for fid, key in zip(df["match_id"], df["market_key"])]
    df["decision_as_of_utc"] = pd.to_datetime(df["kickoff_utc"], utc=True) - pd.Timedelta(minutes=20)
    df["luck_overperf"] = np.where(df["mcat"].eq("goal"), df["luck_overperf"], 0.0)
    df.to_parquet(DATASET, index=False)
    assert set(df["league"]) <= set(LEAGUES)
    assert not set(df["league"]) & {"德乙", "荷乙"}
    check(df)
    META.write_text(json.dumps({"build_sec": round(time.perf_counter()-t0, 1),
                                "fixtures": len(spine), "quotes": len(quotes)}, ensure_ascii=False), encoding="utf-8")
    print(f"[构表完成] {len(df):,} 合同行，{df.match_id.nunique():,} 场，{time.perf_counter()-t0:.1f}s", flush=True)


def check(df: pd.DataFrame) -> None:
    assert df["match_id"].dtype == np.int64
    assert set(df["league"]) <= set(LEAGUES)
    assert set(df["market_key"]) <= set(ALL_KEYS)
    ko = pd.to_datetime(df["kickoff_utc"], utc=True)
    dec = pd.to_datetime(df["decision_as_of_utc"], utc=True)
    assert (dec == ko - pd.Timedelta(minutes=20)).all()
    real = df["market_key"].isin(REAL_KEYS)
    qt = pd.to_datetime(df.loc[real, "quote_time"], utc=True)
    assert qt.notna().all() and (qt <= dec.loc[real]).all()
    for col in ("unit", "hk_odds", "line", "eff_line"):
        assert np.isfinite(pd.to_numeric(df[col], errors="coerce")).all(), col
    assert (pd.to_numeric(df["hk_odds"]) > 0).all()
    assert (df.loc[df["mcat"].ne("goal"), "luck_overperf"] == 0).all()


def _init(ds_path: str) -> None:
    set_process_priority_windows(True)
    _WORK.clear()
    _WORK["path"] = ds_path


def _run_window(wid: str) -> tuple[str, int, int, float]:
    t0 = time.perf_counter()
    if "df" not in _WORK:
        df = pd.read_parquet(_WORK["path"], use_threads=False)
        df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
        _WORK["df"] = df
        _WORK["ko"] = pd.to_datetime(df["kickoff_utc"], utc=True)
        _WORK["ready"] = _WORK["ko"] + pd.Timedelta(minutes=150)
        _WORK["spec"] = replace(get_spec("big5.closing_proxy_live.multi.v33_clean-v3.3.0"),
                                seeds=(42,), decay=0.991)
    df, ko, ready = _WORK["df"], _WORK["ko"], _WORK["ready"]
    start = pd.Timestamp(f"{wid}-01", tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    valid = df.loc[(ko >= start) & (ko < end) & df["team_played_min"].ge(4)].copy()
    target = WINDOWS / f"{wid}.parquet"
    if valid.empty:
        pd.DataFrame(columns=["match_id", "score"]).to_parquet(target, index=False)
        return wid, 0, 0, time.perf_counter()-t0
    train = df.loc[(ko < start) & (ready <= start) & df["unit"].notna()].copy()
    if len(train) < 1000:
        raise RuntimeError(f"{wid} 训练样本不足：{len(train)}")
    center = CanonicalPrefixCenterer().fit(train)
    tr, va = center.transform(train), center.transform(valid)
    model = fit_v2_spec_bundle(tr, _WORK["spec"], fit_ref_scales=True,
                               n_jobs=1, group_workers=1, tree_backend="native",
                               matrix_cache=True, native_bin_cache=False, disk_cache=None)
    score = predict_v2_spec_bundle(model, va)
    if not np.isfinite(score).all():
        raise RuntimeError(f"{wid} 模型分数存在 NaN/Inf")
    valid["score"] = score
    tmp = target.with_suffix(".tmp.parquet")
    valid.to_parquet(tmp, index=False)
    os.replace(tmp, target)
    return wid, len(train), len(valid), time.perf_counter()-t0


def run_windows(smoke: bool = False, workers: int = 8) -> None:
    WINDOWS.mkdir(exist_ok=True)
    months = pd.period_range("2023-08", "2026-07", freq="M").astype(str).tolist()
    ref_months = pd.period_range("2026-08", "2026-12", freq="M").astype(str).tolist()
    if smoke:
        todo = ["2023-09"]  # 首个完整 R5 月窗，训练前缀最短，便于快速验收。
        _init(str(DATASET))
        t0 = time.perf_counter()
        wid, ntr, nva, dt = _run_window(todo[0])
        print(f"[1/1] 冒烟 {wid} 训练={ntr:,} 验证={nva:,} 本步={dt:.1f}s ETA=0s", flush=True)
    else:
        meta = json.loads(META.read_text(encoding="utf-8"))
        for label, planned in (("dev", months), ("ref", ref_months)):
            todo = [wid for wid in planned if not (WINDOWS / f"{wid}.parquet").is_file()]
            total = len(todo)
            if not todo:
                print(f"[训练] {label} 全部窗口命中断点缓存", flush=True)
                continue
            t0 = time.perf_counter()
            with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(str(DATASET),)) as pool:
                futures = {pool.submit(_run_window, wid): wid for wid in reversed(todo)}
                for done, future in enumerate(as_completed(futures), 1):
                    wid, ntr, nva, dt = future.result()
                    elapsed = time.perf_counter()-t0
                    eta = elapsed/done*(total-done)
                    print(f"[{done}/{total}] {label} {wid} 训练={ntr:,} 验证={nva:,} 本步={dt:.1f}s 累计={elapsed:.1f}s ETA={eta:.0f}s", flush=True)
            meta[f"{label}_train_sec"] = round(time.perf_counter()-t0, 1)
            META.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            print(f"[训练完成] {label} {total} 窗，{meta[f'{label}_train_sec']:.1f}s", flush=True)


def _choose(frame: pd.DataFrame, gate: float, min_hk: float = 0.76) -> pd.DataFrame:
    found = frame.loc[frame["score"].ge(gate) & frame["hk_odds"].ge(min_hk)]
    return found.sort_values(["score", "hk_odds", "match_id"], ascending=[False, False, True],
                             kind="stable").drop_duplicates("match_id")


def _metrics(frame: pd.DataFrame, weeks: int) -> dict:
    return c1exp._metrics_full(frame, weeks)


def _table(rows: list[tuple[str, pd.DataFrame, pd.DataFrame]], weeks: int) -> list[str]:
    header = ["方案 / 版本", "注数", "周均单数", "球 / 角 / 牌占比", "不败率", "去走胜率",
              "纯 unit", "纯 unit 回撤", "实水 PnL", "实水回撤", "实际 ROI", "最长连黑单",
              "最长连亏日", "2026-27 纯 unit"]
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join([":---"] + ["---:"]*13) + " |"]
    formatted = []
    # 只在有成交的方案间比较，空样本的零回撤不算最优。
    rankings = []
    for name, dev, ref in rows:
        m = _metrics(dev, weeks)
        ref_u = pd.to_numeric(ref["unit"], errors="coerce").sum() if not ref.empty else 0.0
        vals = [name, str(m["bets"]), f'{m["wpw"]:.2f}', m["mix"], f'{m["unb"]:.2f}%',
                f'{m["win_dec"]:.2f}%', f'{m["u_sum"]:+.1f}', f'{m["u_dd"]:.1f}',
                f'{m["pnl"]:+.2f}u', f'{m["pnl_dd"]:.2f}u', f'{m["roi"]:+.2f}%',
                str(m["b_streak"]), str(m["d_streak"]), f'{ref_u:+.1f}']
        formatted.append(vals)
        rankings.append([m["bets"], m["wpw"], None, m["unb"], m["win_dec"],
                         m["u_sum"], -m["u_dd"], m["pnl"], -m["pnl_dd"], m["roi"],
                         -m["b_streak"], -m["d_streak"], ref_u if not ref.empty else None])
    maxima = [max((row[i] for row in rankings if row[0] and row[i] is not None), default=None)
              for i in range(13)]
    for vals, rank in zip(formatted, rankings):
        for i, best in enumerate(maxima, 1):
            if rank[0] and best is not None and rank[i-1] == best:
                vals[i] = f"**{vals[i]}**"
        out.append("| " + " | ".join(vals) + " |")
    return out


def _season_detail(rows: list[tuple[str, pd.DataFrame, pd.DataFrame]]) -> list[str]:
    out = ["| 方案 | 2023-24 PnL / ROI | 2024-25 PnL / ROI | 2025-26 PnL / ROI | 2026-27 PnL / ROI |",
           "| :--- | ---: | ---: | ---: | ---: |"]
    for name, dev, ref in rows:
        fields = []
        all_rows = pd.concat([dev, ref], ignore_index=True)
        for season in (*DEV, REF):
            part = all_rows.loc[all_rows["season"].eq(season)]
            m = _metrics(part, 1)
            fields.append(f'{m["pnl"]:+.2f}u / {m["roi"]:+.2f}% ({m["bets"]} 单)')
        out.append("| " + " | ".join([name, *fields]) + " |")
    return out


def _big5_weeks() -> int:
    source = DATASETS_DIR / "big5_v32_live_t20_train_clean.parquet"
    base = pd.read_parquet(source, columns=["season", "kickoff_utc"], use_threads=False)
    base = base.loc[base["season"].isin(DEV)].drop_duplicates(["season", "kickoff_utc"])
    return c1exp._add_sday_week(base)["sales_week"].nunique()


def _eligible_spine() -> pd.DataFrame:
    spine = pd.read_parquet(SPINE)
    spine["fixture_id"] = pd.to_numeric(spine["fixture_id"], errors="raise").astype(np.int64)
    if "league" not in spine:
        spine["league"] = spine["league_id"].map({v: k for k, v in FIVEDOLLAR_LEAGUES.items()})
    spine["season"] = spine["season"].replace(dict(zip(SEASONS, ("2022-23", *DEV, REF))))
    sides = []
    for side in ("home", "away"):
        part = spine[["fixture_id", "league", "season", "kickoff_utc", f"{side}_id", f"{side}_team"]].copy()
        part["team"] = part[f"{side}_id"].fillna(part[f"{side}_team"])
        sides.append(part[["fixture_id", "league", "season", "kickoff_utc", "team"]])
    long = pd.concat(sides).sort_values(["kickoff_utc", "fixture_id"], kind="stable")
    long["games_before"] = long.groupby(["league", "season", "team"], sort=False).cumcount()
    eligible = long.groupby("fixture_id")["games_before"].min().ge(4)
    return spine.loc[spine["fixture_id"].map(eligible).fillna(False)].copy()


def report() -> None:
    expected = pd.period_range("2023-08", "2026-12", freq="M").astype(str).tolist()
    missing = [wid for wid in expected if not (WINDOWS / f"{wid}.parquet").is_file()]
    if missing:
        raise RuntimeError(f"缺少窗口：{missing}")
    parts = [pd.read_parquet(WINDOWS / f"{wid}.parquet") for wid in expected]
    oof = pd.concat(parts, ignore_index=True)
    oof = oof.loc[oof["score"].notna()].copy()
    oof["match_id"] = pd.to_numeric(oof["match_id"], errors="raise").astype(np.int64)
    oof = c1exp._add_sday_week(oof)
    oof.to_parquet(OOF, index=False)
    dev = oof.loc[oof["season"].isin(DEV)].copy()
    ref = oof.loc[oof["season"].eq(REF)].copy()
    weeks = _big5_weeks()
    meta = json.loads(META.read_text(encoding="utf-8"))
    fixture_base = _eligible_spine()
    names = oof.drop_duplicates("market_key").set_index("market_key")["market"].to_dict()
    coverage = ["| 联赛 | 玩法 | 报价 | Dev 有效场次 / 合同行 / 覆盖率 | 2026-27 有效场次 / 合同行 / 覆盖率 |",
                "| :--- | :--- | :--- | ---: | ---: |"]
    for league in LEAGUES:
        for key in ALL_KEYS:
            fields = []
            for seasons, part in ((DEV, dev), ((REF,), ref)):
                base_n = fixture_base.loc[fixture_base["league"].eq(league) & fixture_base["season"].isin(seasons), "fixture_id"].nunique()
                item = part.loc[part["league"].eq(league) & part["market_key"].eq(key)]
                n = item["match_id"].nunique()
                fields.append(f"{n} / {len(item)} / {n/base_n*100:.1f}%" if base_n else "0 / 0 / —")
            origin = "真实 T-20" if key in REAL_KEYS else "双泊松派生"
            coverage.append(f'| {league} | {names.get(key, key)} | {origin} | {fields[0]} | {fields[1]} |')

    total_rows = [(f"M2 全 20 池 score≥{gate:.1f} / 港水≥{hk:.2f}",
                   _choose(dev, gate, hk), _choose(ref, gate, hk))
                  for hk in (0.76, 0.72, 0.70, 0.68)
                  for gate in ((1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0) if hk == 0.76
                               else (1.6, 1.7, 1.8, 1.9, 2.0))]
    # 以低门槛实际入选单计边际，并保持逐场去重顺序。
    marginal_rows = []
    for name, d, r in total_rows:
        gate = float(name.split("≥")[1].split()[0])
        if gate < 2:
            upper = round(gate + 0.1, 1)
            marginal_rows.append((name.replace(f"score≥{gate:.1f}", f"{gate:.1f}≤score<{upper:.1f}"),
                                  d.loc[d["score"].lt(upper)], r.loc[r["score"].lt(upper)]))
    item_rows = []
    for gate in (1.5, 1.6):
        for cat, label in (("goal", "进球"), ("corner", "角球"), ("card", "罚牌")):
            item_rows.append((f"{label} score≥{gate:.1f}", _choose(dev.loc[dev["mcat"].eq(cat)], gate),
                              _choose(ref.loc[ref["mcat"].eq(cat)], gate)))
        for key in ALL_KEYS:
            item_rows.append((f"{names.get(key,key)} score≥{gate:.1f}", _choose(dev.loc[dev["market_key"].eq(key)], gate),
                              _choose(ref.loc[ref["market_key"].eq(key)], gate)))
    league_rows = []
    for gate in (1.5, 1.6):
        for league in LEAGUES:
            d_l, r_l = dev.loc[dev["league"].eq(league)], ref.loc[ref["league"].eq(league)]
            league_rows.append((f"{league} 全池 score≥{gate:.1f}", _choose(d_l, gate), _choose(r_l, gate)))
            for cat, label in (("goal", "球"), ("corner", "角"), ("card", "牌")):
                league_rows.append((f"{league}·{label} score≥{gate:.1f}",
                                    _choose(d_l.loc[d_l["mcat"].eq(cat)], gate),
                                    _choose(r_l.loc[r_l["mcat"].eq(cat)], gate)))

    # 筛选只看三个 Dev 季；参考季从不参与规则形成。
    combo_rows = []
    black_rows = []
    for (league, key), group in dev.groupby(["league", "market_key"], sort=False):
        picks = _choose(group, 1.5)
        if len(picks) < 30:
            continue
        metrics = _metrics(picks, weeks)
        seasonal = [_metrics(picks.loc[picks["season"].eq(s)], 1)["pnl"] for s in DEV]
        if metrics["pnl"] > 0 and sum(v > 0 for v in seasonal) >= 2 and min(seasonal) >= -5:
            combo_rows.append((league, key))
        if len(picks) >= 90 and all(v < 0 for v in seasonal):
            black_rows.append((league, key, len(picks), metrics["roi"]))
    def preferred(part, gate):
        mask = pd.MultiIndex.from_frame(part[["league", "market_key"]]).isin(combo_rows)
        return _choose(part.loc[mask], gate)
    chosen_rows = [(f"Dev 优选真金池 score≥{gate:.1f}", preferred(dev, gate), preferred(ref, gate))
                   for gate in (1.5, 1.6)]
    best = chosen_rows[0]
    best_m = _metrics(best[1], weeks)
    ref_weeks = ref["sales_week"].nunique()
    best_ref = _metrics(best[2], max(1, ref_weeks))
    ref_range = f'{ref["sales_day"].min()} 至 {ref["sales_day"].max()}' if ref_weeks else "无有效样本"
    combo_text = "、".join(f"{lg}·{names.get(key,key)}" for lg, key in sorted(combo_rows)) or "无达标组合"
    black_text = "、".join(f"{lg}·{names.get(key,key)}（{n} 单，ROI {roi:+.1f}%）" for lg,key,n,roi in black_rows) or "无满足三季同负且样本门槛的组合"
    card_new = [(lg,key) for lg,key in combo_rows if key.startswith(("home_card", "away_card")) or key in ("card_line", "card_asian")]
    goal_corner_new = [(lg,key) for lg,key in combo_rows if key.startswith(("home_goal", "away_goal", "home_corner", "away_corner"))]
    lines = [
        "# M2 六大次级联赛 × 20 玩法 · V3.3 C1 单 seed 摸底",
        "",
        "## 一、运行摘要与口径",
        "",
        f'- 六联赛：{" / ".join(LEAGUES)}；明确排除德乙、荷乙。22/23 为冷启动，Dev 为 23/24–25/26，2026-27 为独立参考。',
        f'- 只读主库 `open_readonly_db` + `query_only=ON`；构表 {meta.get("build_sec",0):.1f}s，Dev 36 窗 {meta.get("dev_train_sec",0):.1f}s，参考季 {meta.get("ref_train_sec",0):.1f}s。',
        f'- 底表 {meta.get("fixtures",0):,} 场赛果，20 池缓存 {len(pd.read_parquet(DATASET, columns=["match_id"])):,} 合同行；Dev OOF {len(dev):,} 行，2026-27 OOF {len(ref):,} 行。',
        '- 模型为现役 C1 六族等权、`seed=42`、`decay=0.991`、非进球 `luck_overperf=0.0` 与冻结前缀中心化；单 seed 摸底属于 E2，不能声称与线上双 seed 逐位等价。',
        '- 全场赛果仅按 90 分钟；赛果至少开赛后 150 分钟才可进入训练。所有真盘均验证 `recorded_at ≤ kickoff-20m`，缺盘直接跳过；单队与半场让角仅从同场赛前真盘按零 κ 双泊松推导。',
        '- 历史状态沿用生产构建器的逐场因果缓冲；赛前盘口提取使用 SQL JSON1 窗函数批量完成。该成熟构建器内部仍有逐场状态推进，故本次不能宣称“100% 向量化构表”或数值级 100 倍提速。',
        f'- 周均单数固定分母：五大联赛临盘池 Dev 实际活跃销售周 {weeks} 周。每场至多 1 单，1u 均注，除总池水门扫描外均用港水 ≥0.76。',
        '- 本次只评估 T-20 主线及同场理论派生盘。早盘与退 0.25 档未纳入本次摸底。',
        "",
        "## 二、表一：6 联赛 × 20 玩法覆盖率",
        "",
        "覆盖率分母为对应联赛、赛季已完赛且双方当季至少已踢 4 场的比赛。`真实 T-20` 为真实双边报价；`双泊松派生` 为理论报价，不等同真实可下单副盘。",
        "", *coverage, "",
        "## 三、表二：总池门槛扫描（标准 14 列）", "", *_table(total_rows, weeks), "",
        "### 0.1 分边际单（标准 14 列）", "", *_table(marginal_rows, weeks), "",
        "## 四、表三：三大类与 20 子玩法独立体检（标准 14 列）", "", *_table(item_rows, weeks), "",
        "### 四季逐季 PnL / ROI", "", *_season_detail(item_rows), "",
        "## 五、表四：分联赛及球 / 角 / 牌拆解（标准 14 列）", "", *_table(league_rows, weeks), "",
        "## 六、表五：Dev 优选真金池与 2026-27 外推", "",
        "筛选规则先验固定：`score≥1.5` 下单联赛 × 玩法 Dev ≥30 单、Dev 实水 PnL >0、至少两季正 PnL、最差季 ≥-5u；规则只读取 Dev。参考季按月因果更新训练数据，绝不反向挑组合。",
        "", *_table(chosen_rows, weeks), "",
        "### 四季逐季 PnL / ROI", "", *_season_detail([total_rows[1], *chosen_rows]), "",
        f'- Dev 入选组合：{combo_text}。',
        f'- 对五大联赛的补量参考：Dev 周均 {best_m["wpw"]:.2f} 单，实水 ROI {best_m["roi"]:+.2f}%，推单日最大回撤 {best_m["pnl_dd"]:.2f}u。2026-27 有效销售日为 {ref_range}，{best_ref["bets"]} 单、ROI {best_ref["roi"]:+.2f}%，按六联赛临盘池 {ref_weeks} 个活跃销售周计 {best_ref["wpw"]:.2f} 单/周。',
        f'- 次级罚牌新方向：{"、".join(f"{lg}·{names.get(key,key)}" for lg,key in card_new) or "未达到 Dev 筛选门槛"}。进球 / 单队角球新方向：{"、".join(f"{lg}·{names.get(key,key)}" for lg,key in goal_corner_new) or "未达到 Dev 筛选门槛"}。',
        f'- 三季一致负收益的拉黑证据：{black_text}。其余弱项仅暂不纳入，样本不足时不宣称永久拉黑。',
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[报告完成] {REPORT}，{len(oof):,} OOF 行", flush=True)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("build", "check", "smoke", "full", "report"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "build":
        build()
    elif args.stage == "check":
        check(pd.read_parquet(DATASET))
        print("[校验] 联赛、T-20、完整标签与数值边界通过", flush=True)
    elif args.stage in ("smoke", "full"):
        run_windows(smoke=args.stage == "smoke", workers=args.workers)
    else:
        report()


if __name__ == "__main__":
    main()

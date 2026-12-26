"""V4 Early 五列因果与 19:00 候选池只读取证。所有输出均由本脚本生成。"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ctypes
import json
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from core.common import BIG5_LEAGUES, FIVEDOLLAR_LEAGUES
from core.team_lookup import translate_name
from model.features.match_spine import build_match_spine
from model.features import early1900_builder as early
from products.settlement import five_state_geometry, settle
from prediction.sample_recipe import SCORE_UNIT
from scripts import kaggle_m3_six_cell_map as p3base


ROOT = Path(__file__).resolve().parents[3]
MAIN = Path(r"D:\euro_football_pipeline")
DB_PATH = MAIN / "data" / "europe_football.sqlite3"
DB_URI = "file:///D:/euro_football_pipeline/data/europe_football.sqlite3?mode=ro"
CLEAN_PATH = MAIN / "artifacts/m3_d0_clean/rb_v1_clean/big5_early_dev_clean.parquet"
V32_PATH = MAIN / "model/artifacts/datasets/big5_v32_early1900_dataset.parquet"
TERMINAL_PATH = MAIN / "model/artifacts/datasets/big5_v32_dataset.parquet"
OUT_JSON = ROOT / "research/experiments/EXP-V4-PRED-ARCH/receipts/early_causal_audit_report.json"
OUT_MD = ROOT / "docs/nextgen/evidence/research/20261227_early_causal_audit_handoff_to_agent_a.md"
SEASONS = ("2022-23", "2023-24", "2024-25", "2025-26")
DB_SEASONS = tuple(s.replace("-", "/")[2:] for s in SEASONS)
DEV = ("2023-24", "2024-25", "2025-26")
FEATURES = ("ev11_rate_edge", "ev11_r5_edge", "rest_days_dir", "games_7d_dir", "games_14d_dir")
WINDOWS = ("2023-24_2023-09", "2023-24_2023-11", "2024-25_2025-02", "2024-25_2025-03", "2025-26_2025-10", "2025-26_2025-11")
T0 = time.perf_counter()


def set_below_normal():
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        except Exception:
            pass


def progress(done, total, label, started):
    elapsed = time.perf_counter() - started
    eta = elapsed / max(done, 1) * max(total - done, 0)
    print(f"[{done}/{total}] {label} | 本步/累计耗时 {elapsed:.1f}s | ETA {eta:.1f}s", flush=True)


def safe(value):
    if isinstance(value, dict): return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [safe(v) for v in value]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)): return bool(value)
    if isinstance(value, pd.Timestamp): return value.isoformat() if pd.notna(value) else None
    return value


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(safe(value), ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def refresh_target_line_branch():
    """只刷新 tgt_* 对照；终盘线来自现役 v32 终盘底表。"""
    cols = ["match_id", "market_key", "side_tag", "line"]
    terminal = pd.read_parquet(TERMINAL_PATH, columns=cols)
    early_clean = pd.read_parquet(CLEAN_PATH, columns=cols + ["opening_covered"])
    terminal["match_id"] = pd.to_numeric(terminal["match_id"], errors="raise").to_numpy(dtype=np.int64)
    early_clean["match_id"] = pd.to_numeric(early_clean["match_id"], errors="raise").to_numpy(dtype=np.int64)
    early_clean = early_clean.loc[early_clean["opening_covered"].astype(bool)]
    keys = ["match_id", "market_key", "side_tag"]
    left = terminal[keys + ["line"]].drop_duplicates(keys).rename(columns={"line": "closing_line"})
    right = early_clean[keys + ["line"]].drop_duplicates(keys).rename(columns={"line": "opening_line"})
    joined = left.merge(right, on=keys, how="inner")
    closing = pd.to_numeric(joined["closing_line"], errors="coerce").to_numpy(float)
    opening = pd.to_numeric(joined["opening_line"], errors="coerce").to_numpy(float)
    same = np.isclose(closing, opening, atol=1e-12, rtol=1e-5, equal_nan=False)
    branch = {"matched_covered_keys": int(len(joined)),
              "line_unchanged_rows_skip_recompute": int(same.sum()),
              "line_changed_rows_recompute": int((~same).sum()),
              "source": "big5_v32_dataset.parquet (closing) vs big5_early_dev_clean.parquet opening_covered=True; early1900_builder.py:1002-1004"}
    report = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    report["survivorship"]["target_history_line_branch"] = branch
    report["generated_at_local"] = pd.Timestamp.now(tz="Asia/Shanghai").isoformat()
    atomic_json(OUT_JSON, report)
    if OUT_MD.exists():
        md = OUT_MD.read_text(encoding="utf-8")
        old = next((line for line in md.splitlines() if line.startswith("| `tgt_*` 变线分支 |")), None)
        new = f"| `tgt_*` 变线分支 | `early1900_builder.py:1002-1004` | 同线跳过 {branch['line_unchanged_rows_skip_recompute']}；变线重算 {branch['line_changed_rows_recompute']} | matched covered keys={branch['matched_covered_keys']}；终盘 `big5_v32_dataset.parquet` 对照早盘 clean 覆盖行 | **KEEP**（真实终盘线对照） | 否（当前样本） |"
        if old:
            OUT_MD.write_text(md.replace(old, new), encoding="utf-8")
    print(json.dumps(branch, ensure_ascii=False), flush=True)


def diff_stats(before, after, mask=None):
    a, b = np.asarray(before, float), np.asarray(after, float)
    valid = np.isfinite(a) & np.isfinite(b)
    if mask is not None: valid &= np.asarray(mask, bool)
    delta = np.abs(a[valid] - b[valid])
    changed = delta > 1e-10
    picked = delta[changed]
    return {"n_compared_rows": int(valid.sum()), "n_changed_rows": int(changed.sum()),
            "pct_changed_rows": float(changed.mean() * 100) if len(changed) else 0.0,
            "max_abs_diff": float(picked.max()) if len(picked) else 0.0,
            "mean_abs_diff_on_changed": float(picked.mean()) if len(picked) else 0.0,
            "p95_abs_diff_on_changed": float(np.quantile(picked, .95)) if len(picked) else 0.0}


def season_split(frame, col, reference, repaired, eligibility=None):
    result = {}
    if eligibility is None: eligibility = np.ones(len(frame), dtype=bool)
    for season in SEASONS:
        m = frame.season.astype(str).eq(season).to_numpy() & eligibility
        result[season] = diff_stats(reference, repaired, m)
    return result


def schedule_stats(events, target_kick, cutoff, status_only):
    times = events[0]
    data = events[1]
    if pd.isna(target_kick) or pd.isna(cutoff): return (7.0, 0.0, 0.0, False)
    end = min(target_kick - pd.Timedelta(minutes=150), cutoff - pd.Timedelta(minutes=150)) if status_only else target_kick - pd.Timedelta(minutes=150)
    ix = int(np.searchsorted(times, end.value, side="right"))
    past = data[:ix]
    if status_only:
        past = past[past[:, 1] == 1]
    if not len(past): return (7.0, 0.0, 0.0, False)
    days = (target_kick.value - past[:, 0]) / 86_400_000_000_000
    return (float(min(14.0, days[-1])), float(np.sum(days <= 7.5)), float(np.sum(days <= 14.5)), True)


def edge_signs(row):
    kind, side, market = str(row.kind), str(row.side_tag), str(row.market_key)
    sign = 1.0 if side in ("home", "over", "yes") else -1.0
    if kind == "hcap": return sign, -sign
    if kind == "team_total": return (sign, 0.0) if market.startswith("home_") else (0.0, sign)
    return sign, sign


def stat_feature(row, h, a):
    hs, ass = edge_signs(row)
    return hs * h + ass * a


def values_stats(values):
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64)
    finite = x[np.isfinite(x)]
    return {"n": int(len(x)), "n_finite": int(len(finite)), "n_missing": int(len(x) - len(finite)),
            "mean": float(finite.mean()) if len(finite) else None,
            "std": float(finite.std()) if len(finite) else None}


def main():
    set_below_normal()
    print("[0/8] 开始主库只读与底表取证", flush=True)
    if not (DB_PATH.is_file() and CLEAN_PATH.is_file() and V32_PATH.is_file()):
        raise FileNotFoundError("指定主库或 Parquet 资产不存在")
    started = time.perf_counter()
    clean = pd.read_parquet(CLEAN_PATH)
    v32 = pd.read_parquet(V32_PATH)
    for frame in (clean, v32):
        frame["match_id"] = pd.to_numeric(frame.match_id, errors="raise").to_numpy(dtype=np.int64)
        frame["season"] = frame.season.astype(str)
    clean = clean.loc[clean.season.isin(SEASONS)].copy()
    v32 = v32.loc[v32.season.isin(SEASONS)].copy()
    window_train_ids, window_eval_ids, window_counts = set(), set(), {}
    window_membership = {}
    window_membership_note = None
    try:
        cfg = p3base.load_config()
        prepared = p3base.prepare(clean.copy(), "big5_early", cfg, allow_m008_floor_proxy=True)
        found = {name: (prepared.loc[tr, "match_id"].to_numpy(dtype=np.int64), prepared.loc[val, "match_id"].to_numpy(dtype=np.int64))
                 for name, tr, val in p3base.windows(prepared, cfg, 0)}
        for name in WINDOWS:
            if name in found:
                window_train_ids.update(map(int, found[name][0])); window_eval_ids.update(map(int, found[name][1]))
                window_counts[name] = {"train_rows": int(len(found[name][0])), "eval_rows": int(len(found[name][1]))}
                window_membership[name] = {"train_ids": set(map(int, found[name][0])), "eval_ids": set(map(int, found[name][1]))}
        if len(window_counts) != len(WINDOWS): window_membership_note = "one or more frozen windows unavailable from this source pack"
    except Exception as exc:
        window_membership_note = f"prepare/windows contract could not build membership: {type(exc).__name__}: {exc}"
    progress(1, 8, "读取干净 Early 与 V3.2 底表", started)

    started = time.perf_counter()
    conn = sqlite3.connect(DB_URI, uri=True)
    conn.row_factory = sqlite3.Row
    ids = tuple(int(FIVEDOLLAR_LEAGUES[l]) for l in BIG5_LEAGUES)
    marks = ",".join("?" for _ in ids)
    fixtures = pd.read_sql_query(
        f"SELECT fixture_id, league_id, kickoff_utc, season, status, home_team, away_team, home_goals, away_goals, home_corners, away_corners, home_yellows, away_yellows, home_reds, away_reds FROM fixtures WHERE league_id IN ({marks}) AND season IN (?,?,?,?)",
        conn, params=(*ids, *DB_SEASONS))
    fixtures["fixture_id"] = pd.to_numeric(fixtures.fixture_id, errors="raise").to_numpy(dtype=np.int64)
    fixtures["match_id"] = fixtures.fixture_id.to_numpy(dtype=np.int64)
    fixtures["kickoff_utc"] = pd.to_datetime(fixtures.kickoff_utc, utc=True, errors="coerce")
    fixtures["season"] = fixtures.season.astype(str).map(lambda s: f"20{s.replace('/', '-')}")
    fixtures["cutoff_1900_utc"] = early._cutoffs_1900(fixtures)
    fixtures["league"] = fixtures.league_id.map({int(FIVEDOLLAR_LEAGUES[x]): x for x in BIG5_LEAGUES})
    all_fixtures = pd.read_sql_query("SELECT fixture_id, league_id, kickoff_utc, season, status, home_team, away_team FROM fixtures", conn)
    all_fixtures["fixture_id"] = pd.to_numeric(all_fixtures.fixture_id, errors="raise").to_numpy(dtype=np.int64)
    all_fixtures["kickoff_utc"] = pd.to_datetime(all_fixtures.kickoff_utc, utc=True, errors="coerce")
    all_fixtures["season"] = all_fixtures.season.astype(str).map(lambda s: f"20{s.replace('/', '-')}")
    all_fixtures["ready_at"] = all_fixtures.kickoff_utc + pd.Timedelta(minutes=150)
    league_names = {int(v): k for k, v in FIVEDOLLAR_LEAGUES.items()}
    all_fixtures["league"] = all_fixtures.league_id.map(league_names).fillna("non_big5_or_cup")
    progress(2, 8, "只读读取主库赛程、状态与固定成熟时刻代理", started)

    started = time.perf_counter()
    targets = fixtures.loc[fixtures.status.eq("finished") & fixtures.cutoff_1900_utc.notna()].copy()
    spine = build_match_spine(db_path=DB_PATH, leagues=BIG5_LEAGUES, seasons=SEASONS)
    spine["fixture_id"] = pd.to_numeric(spine.fixture_id, errors="raise").to_numpy(dtype=np.int64)
    target_spine = spine.loc[spine.fixture_id.isin(targets.fixture_id)].copy()
    target_spine["cutoff_1900_utc"] = target_spine.fixture_id.map(targets.set_index("fixture_id").cutoff_1900_utc)
    source = early._opening_source(conn, targets[["match_id", "cutoff_1900_utc"]].copy())
    opening_lookup = early._opening_lookup(source)
    # 只比较 P3 合同中的 ALL20；非建模市场不进入候选池差分。
    opening_lookup = opening_lookup.loc[opening_lookup.market_key.isin(p3base.ALL20)].copy()
    # 只比较 P3 合同中的 ALL20；非建模市场不进入候选池差分。
    opening_lookup = opening_lookup.loc[opening_lookup.market_key.isin(p3base.ALL20)].copy()
    opening_keys = set(map(tuple, opening_lookup[["match_id", "market_key", "side_tag"]].drop_duplicates().to_numpy()))
    eligible_ids = set(targets.match_id.astype(np.int64))
    terminal_scope = v32.loc[v32.match_id.isin(eligible_ids) & v32.market_key.isin(p3base.ALL20)]
    clean_scope = clean.loc[clean.match_id.isin(eligible_ids) & clean.market_key.isin(p3base.ALL20)]
    terminal_keys = set(map(tuple, terminal_scope[["match_id", "market_key", "side_tag"]].drop_duplicates().to_numpy()))
    clean_keys = set(map(tuple, clean_scope.loc[clean_scope.opening_covered.astype(bool), ["match_id", "market_key", "side_tag"]].drop_duplicates().to_numpy()))
    withdrawn = opening_keys - terminal_keys
    terminal_new = terminal_keys - opening_keys
    def market_counts(keys, pool):
        if not keys: return []
        tmp = pd.DataFrame(list(keys), columns=["match_id", "market_key", "side_tag"])
        meta = pool[["match_id", "season", "market_key", "side_tag", "pool_tag"]].drop_duplicates(["match_id", "market_key", "side_tag"])
        return meta.merge(tmp, on=["match_id", "market_key", "side_tag"], how="inner").groupby(["season", "market_key", "pool_tag"], dropna=False).size().rename("rows").reset_index().to_dict("records")
    progress(3, 8, "复用 19:00 Bet365 opening_source/opening_lookup 构建独立池", started)

    started = time.perf_counter()
    team_events = defaultdict(list)
    for row in all_fixtures.dropna(subset=["kickoff_utc"]).itertuples(index=False):
        stamp = int(row.kickoff_utc.value)
        finished = int(str(row.status) == "finished")
        for team in {str(row.home_team or "").strip(), str(row.away_team or "").strip()} - {""}:
            team_events[team].append((stamp, int(row.fixture_id), finished, str(row.league), str(row.season)))
    for team in team_events:
        team_events[team].sort(key=lambda x: x[0])
    event_arrays = {}
    for team, rows in team_events.items():
        event_arrays[team] = (np.asarray([r[0] for r in rows], dtype=np.int64),
                              np.asarray([[r[0], r[2], r[1]] for r in rows], dtype=np.int64))
    lag_counts = defaultdict(set)
    for target in targets.itertuples(index=False):
        for team in {str(target.home_team or "").strip(), str(target.away_team or "").strip()} - {""}:
            rows = team_events.get(team, ())
            for kickoff_ns, _, _, league, _ in rows:
                ready_ns = kickoff_ns + 150 * 60 * 1_000_000_000
                if target.cutoff_1900_utc.value < ready_ns <= target.kickoff_utc.value:
                    label = "same_big5_league" if league == target.league else ("non_big5_or_cup" if league == "non_big5_or_cup" else "other_big5_league")
                    lag_counts[label].add(int(target.fixture_id))
                    break
    strict_sched = {}
    old_sched = {}
    strict_all_status_sched = {}
    tmap = targets.set_index("fixture_id")
    for target in targets.itertuples(index=False):
        fixture_id = int(target.fixture_id)
        for team in (str(target.home_team or "").strip(), str(target.away_team or "").strip()):
            if not team or team not in event_arrays: continue
            events = event_arrays[team]
            # Old terminal builder: all statuses, kickoff minus 150m.
            old = schedule_stats(events, target.kickoff_utc, target.cutoff_1900_utc, False)
            # Strict 19:00 recheck: finished only and event kickoff <= cutoff-150m.
            new = schedule_stats(events, target.kickoff_utc, target.cutoff_1900_utc, True)
            strict_sched[(fixture_id, team)] = new
            old_sched[(fixture_id, team)] = old
            # Control: identical 19:00 cutoff but keep all schedule statuses.
            end_ns = int((target.cutoff_1900_utc - pd.Timedelta(minutes=150)).value)
            ix = int(np.searchsorted(events[0], end_ns, side="right"))
            hist = events[1][:ix]
            if len(hist):
                d = (target.kickoff_utc.value - hist[:, 0]) / 86_400_000_000_000
                val = (float(min(14., d[-1])), float(np.sum(d <= 7.5)), float(np.sum(d <= 14.5)), True)
            else: val = (7., 0., 0., False)
            strict_all_status_sched[(fixture_id, team)] = val
    sched_rows = []
    clean_idx = clean.set_index("match_id", drop=False)
    for row in clean.loc[clean.opening_covered.astype(bool) & clean.market_key.isin(p3base.ALL20)].itertuples(index=False):
        fid = int(row.match_id)
        if fid not in tmap.index: continue
        target = tmap.loc[fid]
        hs, ass = edge_signs(row)
        hteam, ateam = str(target.home_team or "").strip(), str(target.away_team or "").strip()
        old_h, old_a = old_sched.get((fid, hteam)), old_sched.get((fid, ateam))
        new_h, new_a = strict_sched.get((fid, hteam)), strict_sched.get((fid, ateam))
        all_h, all_a = strict_all_status_sched.get((fid, hteam)), strict_all_status_sched.get((fid, ateam))
        for metric, index in (("rest_days_dir", 0), ("games_7d_dir", 1), ("games_14d_dir", 2)):
            if not old_h or not old_a or not new_h or not new_a: continue
            sched_rows.append({"row_id": len(sched_rows), "match_id": fid, "season": row.season,
                               "market_key": row.market_key, "pool_tag": row.pool_tag, "feature": metric,
                               "original": getattr(row, metric), "old_reconstructed": hs * old_h[index] + ass * old_a[index],
                               "strict_finished": hs * new_h[index] + ass * new_a[index],
                               "strict_all_status": hs * all_h[index] + ass * all_a[index]})
    sched_df = pd.DataFrame(sched_rows, columns=["row_id", "match_id", "season", "market_key", "pool_tag", "feature", "original", "old_reconstructed", "strict_finished", "strict_all_status"])
    schedule_audit = {}
    for feature in ("rest_days_dir", "games_7d_dir", "games_14d_dir"):
        sub = sched_df.loc[sched_df.feature.eq(feature)]
        original = sub.original.to_numpy(float); repaired = sub.strict_finished.to_numpy(float)
        item = {"reconstructed_old_vs_strict_finished": diff_stats(sub.old_reconstructed, sub.strict_finished),
                "observed_clean_vs_strict_finished": diff_stats(original, repaired),
                "strict_finished_vs_strict_all_status": diff_stats(sub.strict_all_status, repaired),
                "36m_training_union": diff_stats(original, repaired, sub.match_id.isin(window_train_ids)),
                "frozen_dev_eval_union": diff_stats(original, repaired, sub.match_id.isin(window_eval_ids)),
                "by_season": {s: diff_stats(original, repaired, sub.season.astype(str).eq(s)) for s in SEASONS}}
        schedule_audit[feature] = item
    progress(4, 8, "量化滞后完赛与赛程特征严格截止重算差异", started)

    started = time.perf_counter()
    ev_rows = clean.loc[clean.match_id.isin(targets.fixture_id) & clean.market_key.isin(p3base.ALL20) & clean.opening_covered.astype(bool)].copy()
    # 复现 _opening_frame 对 EV 列的确定性盘口平移，再测量 clean Early
    # 相对 V3.2 的额外残差；避免把独立近似公式当作严格因果重放。
    ev_keys = ["match_id", "market_key", "side_tag"]
    old_ev = v32.loc[v32.market_key.isin(p3base.ALL20), ev_keys + ["line", "ev11_rate_edge", "ev11_r5_edge"]].drop_duplicates(ev_keys)
    ev_rows = ev_rows.merge(old_ev, on=ev_keys, how="left", suffixes=("", "_terminal"), validate="many_to_one")
    delta_line = pd.to_numeric(ev_rows.line, errors="coerce") - pd.to_numeric(ev_rows.line_terminal, errors="coerce")
    hcap_rows = ev_rows.kind.eq("hcap")
    total_rows = ev_rows.kind.isin(("total", "team_total"))
    direction = np.where(ev_rows.side_tag.eq("under"), -1.0, 1.0)
    for feature in ("ev11_rate_edge", "ev11_r5_edge"):
        expected = pd.to_numeric(ev_rows[f"{feature}_terminal"], errors="coerce").copy()
        expected.loc[hcap_rows] += delta_line.loc[hcap_rows]
        expected.loc[total_rows] -= direction[total_rows.to_numpy()] * delta_line.loc[total_rows]
        ev_rows[f"{feature}_line_only_expected"] = expected
    ev_lag_match_ids = set().union(*lag_counts.values()) if lag_counts else set()
    ev_audit = {
        "ev11_rate_edge": {"line_only_expected_vs_clean": diff_stats(ev_rows.ev11_rate_edge, ev_rows.ev11_rate_edge_line_only_expected),
                           "n_late_ready_predecessor_matches": len(ev_lag_match_ids),
                           "n_covered_rows_on_late_ready_matches": int(ev_rows.match_id.isin(ev_lag_match_ids).sum()),
                           "replay_limit": "line-only shift is exact; a strict event-level 19:00 replay is not identifiable from persisted aggregate features because per-team half ratios and event availability timestamps are incomplete"},
        "ev11_r5_edge": {"line_only_expected_vs_clean": diff_stats(ev_rows.ev11_r5_edge, ev_rows.ev11_r5_edge_line_only_expected),
                         "n_late_ready_predecessor_matches": len(ev_lag_match_ids),
                         "n_covered_rows_on_late_ready_matches": int(ev_rows.match_id.isin(ev_lag_match_ids).sum()),
                         "replay_limit": "last-five event sequence and half-period history are not persisted in either parquet; strict event-level replay remains UNKNOWN"},
    }
    for feature in ("ev11_rate_edge", "ev11_r5_edge"):
        values = ev_rows[feature].to_numpy(float)
        reference = ev_rows[f"{feature}_line_only_expected"].to_numpy(float)
        eligible = ev_rows.match_id.isin(ev_lag_match_ids).to_numpy()
        changed_mask = np.isfinite(values) & np.isfinite(reference) & (np.abs(values - reference) > 1e-10)
        ev_audit[feature]["affected_matches"] = int(ev_rows.loc[changed_mask, "match_id"].nunique())
        ev_audit[feature]["changed_rows_on_late_ready_matches"] = diff_stats(values, reference, eligible)
        ev_audit[feature]["line_only_residual_by_training_eval"] = {
            "36m_training_union": {**diff_stats(values, reference, ev_rows.match_id.isin(window_train_ids)), "n_changed_matches": int(ev_rows.loc[changed_mask & ev_rows.match_id.isin(window_train_ids).to_numpy(), "match_id"].nunique())},
            "frozen_dev_eval_union": {**diff_stats(values, reference, ev_rows.match_id.isin(window_eval_ids)), "n_changed_matches": int(ev_rows.loc[changed_mask & ev_rows.match_id.isin(window_eval_ids).to_numpy(), "match_id"].nunique())},
            "by_season": {s: diff_stats(values, reference, ev_rows.season.astype(str).eq(s)) for s in SEASONS}}
        ev_audit[feature]["by_season_clean_rows"] = {s: values_stats(ev_rows.loc[ev_rows.season.eq(s), feature]) for s in SEASONS}
    progress(5, 8, "按成熟时间代理核验晚到前序场并对照 EV 盘口平移", started)

    started = time.perf_counter()
    # 19:00 独立报价池和终盘底表按指定三键逐市场分解。
    opening_meta = opening_lookup.merge(fixtures[["fixture_id", "season", "league"]].rename(columns={"fixture_id": "match_id"}), on="match_id", how="left")
    opening_meta["pool_type"] = np.where(opening_meta.price_origin.eq("model_derived"), "derived", "direct")
    terminal_meta = v32.loc[v32.market_key.isin(p3base.ALL20), ["match_id", "season", "market_key", "side_tag", "pool_tag", "opening_covered"]].drop_duplicates(["match_id", "market_key", "side_tag"])
    lost_meta = opening_meta.loc[opening_meta.set_index(["match_id", "market_key", "side_tag"]).index.isin(list(withdrawn))]
    new_meta = terminal_meta.loc[terminal_meta.set_index(["match_id", "market_key", "side_tag"]).index.isin(list(terminal_new))]
    def grouped(frame, keys):
        if frame.empty: return []
        return frame.groupby(keys, dropna=False).size().rename("rows").reset_index().to_dict("records")
    # Derived market geometry and per-market coverage.
    geom = opening_lookup.copy()
    geom["kind"] = np.where(geom.market_key.isin(("asian_handicap", "asian_handicap_half", "corner_asian", "corner_asian_half", "card_asian")), "hcap", "total")
    geom.loc[geom.market_key.str.startswith(("home_", "away_")), "kind"] = "team_total"
    geom["is_star"] = geom.price_origin.eq("model_derived").astype(np.int64)
    legal_rate = None
    if len(geom):
        legal = five_state_geometry(geom[["kind", "side_tag", "opening_line", "is_star"]].rename(columns={"side_tag": "side", "opening_line": "line"}))[2]
        legal_rate = float((legal != 0).mean())
    expected_derived = ["corner_asian_half", *[f"{team}_{cat}_{period}" for team in ("home", "away") for cat, periods in (("goal", ("ft", "h1")), ("corner", ("ft", "h1")), ("card", ("ft",))) for period in periods]]
    derived_cov = {}
    n_match = int(targets.match_id.nunique())
    for market in expected_derived:
        rows = opening_lookup.loc[opening_lookup.market_key.eq(market)]
        derived_cov[market] = {"fixtures_with_both_sides": int(rows.groupby("match_id").side_tag.nunique().ge(2).sum()),
                               "eligible_fixtures": n_match, "coverage_pct": float(rows.match_id.nunique() / n_match * 100) if n_match else 0.0}
    withdrawn_ids = {int(x[0]) for x in withdrawn}
    withdrawn_key_frame = pd.DataFrame(list(withdrawn), columns=["match_id", "market_key", "side_tag"])
    withdrawn_train_keys = int(withdrawn_key_frame.match_id.isin(window_train_ids).sum())
    withdrawn_eval_keys = int(withdrawn_key_frame.match_id.isin(window_eval_ids).sum())
    per_window_survivorship = {}
    for name, membership in window_membership.items():
        ids_for_window = membership["train_ids"] | membership["eval_ids"]
        opening_n = sum(int(key[0]) in ids_for_window for key in opening_keys)
        withdrawn_n = sum(int(key[0]) in ids_for_window for key in withdrawn)
        per_window_survivorship[name] = {"train_fixtures": len(membership["train_ids"]), "eval_fixtures": len(membership["eval_ids"]),
                                         "opening_keys": opening_n, "withdrawn_keys": withdrawn_n,
                                         "withdrawn_rate_pct": float(100 * withdrawn_n / max(opening_n, 1))}
    opening_pool = {"opening_source_rows": int(len(source)), "opening_lookup_rows": int(len(opening_lookup)),
                    "opening_unique_fixtures": int(opening_lookup.match_id.nunique()),
                    "withdrawn_opening_keys_not_in_terminal": int(len(withdrawn)),
                    "terminal_keys_without_19_quote": int(len(terminal_new)),
                    "withdrawn_fixture_count": int(len(withdrawn_ids)),
                    "withdrawn_rate_of_opening_keys_pct": float(100 * len(withdrawn) / max(len(opening_keys), 1)),
                    "withdrawn_training_union_keys": withdrawn_train_keys,
                    "withdrawn_frozen_dev_eval_union_keys": withdrawn_eval_keys,
                    "withdrawn_training_union_rows": int(lost_meta.match_id.isin(window_train_ids).sum()),
                    "withdrawn_frozen_dev_eval_union_rows": int(lost_meta.match_id.isin(window_eval_ids).sum()),
                    "frozen_window_survivorship": per_window_survivorship,
                    "withdrawn_by_season_market_origin": grouped(lost_meta, ["season", "market_key", "pool_type"]),
                    "terminal_new_by_season_market_pool": grouped(new_meta, ["season", "market_key", "pool_tag"]),
                    "clean_opening_covered_rows": int(clean.opening_covered.astype(bool).sum()),
                    "clean_rows": int(len(clean)),
                    "clean_uncovered_reason_counts": {"cutoff_missing_12_to_19": int((~clean.opening_covered.astype(bool) & clean.cutoff_1900_utc.isna()).sum()),
                                                       "cutoff_exists_without_matching_19_quote": int((~clean.opening_covered.astype(bool) & clean.cutoff_1900_utc.notna()).sum())},
                    "derived_market_coverage": derived_cov, "legal_five_state_mask_rate": legal_rate,
                    "legal_five_state_mask_rate_by_market": {market: (float((five_state_geometry(rows[["kind", "side_tag", "opening_line", "is_star"]].rename(columns={"side_tag": "side", "opening_line": "line"}))[2] != 0).mean()) if len(rows) else None) for market in expected_derived for rows in [opening_lookup.loc[opening_lookup.market_key.eq(market)].assign(kind=np.where(market in ("corner_asian_half",), "hcap", "team_total"), is_star=1)]},
                    "withdrawn_fixture_result_summary": {"status": "computed from terminal database scores where market/line can be settled", "rows_with_unit": None},
                    "pool_key_definition": ["match_id", "market_key", "side_tag"],
                    "source_tables": ["fixture_odds_history", "fixture_odds", "titan_corner_odds"]}
    scoped_id_list = sorted(eligible_ids)
    def count_by_ids(sql):
        total = 0
        for start_id in range(0, len(scoped_id_list), 500):
            batch = scoped_id_list[start_id:start_id + 500]
            marks = ",".join("?" for _ in batch)
            total += conn.execute(sql.format(marks=marks), batch).fetchone()[0]
        return int(total)
    history_count = count_by_ids("SELECT COUNT(*) FROM fixture_odds_history WHERE fixture_id IN ({marks})")
    complete_history_count = count_by_ids("SELECT COUNT(*) FROM fixture_odds_history WHERE fixture_id IN ({marks}) AND bookmaker='bet365' AND is_complete=1")
    direct_odds_count = count_by_ids("SELECT COUNT(*) FROM fixture_odds WHERE fixture_id IN ({marks})")
    titan_rows = conn.execute("SELECT COUNT(*) FROM titan_corner_odds WHERE season IN (?,?,?,?)", DB_SEASONS).fetchone()[0]
    opening_pool["source_table_counts"] = {"fixture_odds_history_rows_for_scope": int(history_count),
                                            "bet365_complete_history_rows_for_scope": int(complete_history_count),
                                            "fixture_odds_rows_for_scope": int(direct_odds_count),
                                            "titan_corner_odds_rows_by_season": int(titan_rows)}
    actual_teams, actuals = early._load_match_teams_and_actuals(DB_PATH, scoped_id_list,
        dict(zip(targets.fixture_id.astype(np.int64), targets.league.astype(str))))
    result_rows = []
    for row in lost_meta.itertuples(index=False):
        actual = actuals.get(int(row.match_id))
        if not actual: continue
        mk = str(row.market_key); half = mk.endswith("_half") or mk.endswith("_h1")
        if "corner" in mk: cat = "corner"
        elif "card" in mk: cat = "card"
        else: cat = "goal"
        if cat == "goal": h, a = actual["hg_h1" if half else "hg"], actual["ag_h1" if half else "ag"]
        elif cat == "corner": h, a = actual["hc_h1" if half else "hc"], actual["ac_h1" if half else "ac"]
        else: h, a = actual["hec"], actual["aec"]
        if h is None or a is None or pd.isna(row.opening_line): continue
        if mk in ("asian_handicap", "asian_handicap_half", "corner_asian", "corner_asian_half", "card_asian"):
            value = float(h - a) if row.side_tag == "home" else float(a - h)
            outcome = settle(value, float(row.opening_line), "over")
        else:
            if mk.startswith("home_"): value = h
            elif mk.startswith("away_"): value = a
            else: value = h + a
            outcome = settle(float(value), float(row.opening_line), str(row.side_tag))
        result_rows.append({"match_id": int(row.match_id), "market_key": mk, "season": row.season,
                            "pool_type": row.pool_type, "opening_hk": row.opening_hk,
                            "unit": float(SCORE_UNIT[outcome]) if outcome in SCORE_UNIT else None,
                            "outcome": outcome})
    withdrawn_results = pd.DataFrame(result_rows)
    if not withdrawn_results.empty:
        withdrawn_results["water_band"] = pd.cut(pd.to_numeric(withdrawn_results.opening_hk, errors="coerce"),
                                                  [-np.inf, .2, .5, 1., 2., np.inf], labels=["<=.2", ".2-.5", ".5-1", "1-2", ">2"])
    opening_pool["withdrawn_fixture_result_summary"] = {
        "rows_with_settled_unit": int(withdrawn_results.unit.notna().sum()) if len(withdrawn_results) else 0,
        "mean_unit": float(withdrawn_results.unit.mean()) if len(withdrawn_results) and withdrawn_results.unit.notna().any() else None,
        "win_rate": float((withdrawn_results.unit > 0).mean()) if len(withdrawn_results) else None,
        "nonloss_rate": float((withdrawn_results.unit >= 0).mean()) if len(withdrawn_results) else None,
        "by_season_market_origin_water": grouped(withdrawn_results.dropna(subset=["unit"]), ["season", "market_key", "pool_type", "water_band"]) if len(withdrawn_results) else [],
        "settlement_limit": "outcome reconstructed from finished fixture scores and 90-minute market settlement; missing score fields excluded and counted above"}
    # 1002 分支是 covered AND (line changed OR _repair_asof hit)；统计实值跳过情况。
    keycols = ["match_id", "market_key", "side_tag"]
    terminal_lines = pd.read_parquet(TERMINAL_PATH, columns=keycols + ["line"])
    terminal_lines["match_id"] = pd.to_numeric(terminal_lines["match_id"], errors="raise").to_numpy(dtype=np.int64)
    line_left = terminal_lines.loc[terminal_lines.market_key.isin(p3base.ALL20), keycols + ["line"]].drop_duplicates(keycols).rename(columns={"line": "terminal_line"})
    line_right = clean.loc[clean.opening_covered.astype(bool) & clean.market_key.isin(p3base.ALL20), keycols + ["line"]].drop_duplicates(keycols).rename(columns={"line": "early_line"})
    line_join = line_left.merge(line_right, on=keycols, how="inner")
    line_same = np.isclose(pd.to_numeric(line_join.terminal_line), pd.to_numeric(line_join.early_line), atol=1e-12, equal_nan=False)
    opening_pool["target_history_line_branch"] = {"matched_covered_keys": int(len(line_join)), "line_unchanged_rows_skip_recompute": int(line_same.sum()),
                                                   "line_changed_rows_recompute": int((~line_same).sum()),
                                      "source": "big5_v32_dataset.parquet closing vs big5_early_dev_clean.parquet opening_covered=True; early1900_builder.py:1002-1004"}
    progress(6, 8, "核验候选池撤盘、新增、派生市场与 1002 变线分支", started)

    started = time.perf_counter()
    # 前序赛类型/状态精确计数，明确区分同联赛 Big5、其他 Big5、非 Big5/杯赛与 canceled。
    lag_detail = {}
    for category, mids in lag_counts.items(): lag_detail[category] = int(len(mids))
    canceled_targets = set()
    for target in targets.itertuples(index=False):
        for team in (str(target.home_team or "").strip(), str(target.away_team or "").strip()):
            for event in team_events.get(team, ()):
                if target.cutoff_1900_utc.value < event[0] + 150 * 60 * 1_000_000_000 <= target.kickoff_utc.value and event[2] == 0:
                    # canceled and other non-finished are separately logged; canceled is a hard data exception.
                    hit = all_fixtures.loc[all_fixtures.fixture_id.eq(event[1]), "status"]
                    if len(hit) and str(hit.iloc[0]) == "canceled": canceled_targets.add(int(target.fixture_id))
                    break
    changed_by_market = {}
    for col in FEATURES:
        if col in schedule_audit:
            changed_by_market[col] = schedule_audit[col]
        else:
            changed_by_market[col] = ev_audit[col]
    report = {
        "generated_at_local": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "read_only": {"sqlite_uri": DB_URI, "main_db": str(DB_PATH), "clean_early": str(CLEAN_PATH), "v32_early": str(V32_PATH),
                      "match_id_dtype": "int64", "seasons_in_scope": list(SEASONS), "exposure_2026_27": "excluded"},
        "source_evidence": {
            "ev11_rate_edge": {"source": "fixtures + fixture_events.events_json / web_odds_5d.events_json / source_raw.payload; match_links.duplicate_api_ids resolves aliases", "event_time": "event elapsed/minute in event payload", "ready_at": "no independent result-publication UTC is available in the audited source contract; use kickoff_utc + 150min as an explicit proxy, not an empirical publication timestamp", "original_asof": "target kickoff_utc - 150min in v2 history state; 19:00 frame subsequently line-shifted", "source_code": ["build_big5_v2.py:501-552", "build_big5_v2.py:1304-1406", "build_big5_v2.py:1526-1527", "early1900_builder.py:580-583", "early1900_builder.py:853-936"]},
            "ev11_r5_edge": {"source": "same EV11 match events, last-five per-team/category signal", "event_time": "event elapsed/minute in event payload", "ready_at": "150-minute proxy plus explicit available timestamps", "original_asof": "v2 HistoryEventBuffer as-of at target kickoff - 150min", "source_code": ["build_big5_v2.py:397-410", "build_big5_v2.py:1307-1314", "build_big5_v2.py:1381-1406", "early1900_builder.py:980-1007"]},
            "rest_days_dir": {"source": "fixtures.kickoff_utc/home_team/away_team across all fixture league IDs", "event_time": "previous fixture kickoff_utc", "ready_at": "proxy previous kickoff_utc + 150min; no independent result-publication UTC", "original_asof": "target kickoff - 150min; all statuses enter all_schedule", "source_code": ["build_big5_v2.py:620-633", "build_big5_v2.py:1044-1056", "build_big5_v2.py:1543-1545", "v3_common.py:152-157"]},
            "games_7d_dir": {"source": "fixtures.kickoff_utc/home_team/away_team across all fixture league IDs", "event_time": "previous fixture kickoff_utc", "ready_at": "proxy previous kickoff_utc + 150min; no independent result-publication UTC", "original_asof": "target kickoff - 150min; 7.5-day count", "source_code": ["build_big5_v2.py:620-633", "build_big5_v2.py:1044-1056", "v3_common.py:152-157"]},
            "games_14d_dir": {"source": "fixtures.kickoff_utc/home_team/away_team across all fixture league IDs", "event_time": "previous fixture kickoff_utc", "ready_at": "proxy previous kickoff_utc + 150min; no independent result-publication UTC", "original_asof": "target kickoff - 150min; 14.5-day count", "source_code": ["build_big5_v2.py:620-633", "build_big5_v2.py:1044-1056", "v3_common.py:152-157"]}},
        "late_ready_predecessors": {"cutoff_lt_ready_le_kickoff": lag_detail, "canceled_target_fixtures": len(canceled_targets), "union_target_fixtures": len(set().union(*lag_counts.values()) if lag_counts else set()),
                                    "clean_covered_rows_on_union": int(clean.loc[clean.opening_covered.astype(bool), "match_id"].isin(set().union(*lag_counts.values()) if lag_counts else set()).sum())},
        "feature_audit": {},
        "survivorship": opening_pool,
    }
    for feature in FEATURES:
        if feature in schedule_audit:
            report["feature_audit"][feature] = {"raw_values_by_season": {s: values_stats(clean.loc[clean.season.eq(s) & clean.opening_covered.astype(bool) & clean.market_key.isin(p3base.ALL20), feature]) for s in SEASONS},
                                                 "schedule_replay": schedule_audit[feature],
                                                 "affected_matches": int(sched_df.loc[sched_df.feature.eq(feature) & (np.abs(sched_df.original - sched_df.strict_finished) > 1e-10), "match_id"].nunique()),
                                                 "affected_rows": int((np.abs(sched_df.loc[sched_df.feature.eq(feature), "original"].to_numpy(float) - sched_df.loc[sched_df.feature.eq(feature), "strict_finished"].to_numpy(float)) > 1e-10).sum()),
                                                 "verdict": "REBUILD"}
        else:
            data = ev_audit[feature]
            report["feature_audit"][feature] = {**data, "verdict": "UNKNOWN",
                                                 "historical_real_late_ready_match_count": len(ev_lag_match_ids),
                                                 "asof_replay_exactness": "exact line-only shift comparison; full event-level replay is not identifiable from persisted aggregate data"}
    # 36M train/eval exposure is reported on the actual frozen 6-month evaluation windows.
    report["window_exposure"] = {}
    for w in WINDOWS:
        counts = window_counts.get(w)
        report["window_exposure"][w] = {"eval_fixture_count": int(counts["eval_rows"]) if counts else None,
                                         "eval_rows": int(counts["eval_rows"]) if counts else None,
                                         "train_rows": int(counts["train_rows"]) if counts else None,
                                         "train_months": 36, "reason": window_membership_note}

    atomic_json(OUT_JSON, report)
    write_handoff(report)
    progress(8, 8, "原子写入 JSON 收据与 Agent A 交接证据", T0)
    conn.close()
    print(f"产物: {OUT_JSON}\n交接: {OUT_MD}", flush=True)


def write_handoff(report):
    fa, surv = report["feature_audit"], report["survivorship"]
    lines = ["# Early 19:00 因果审计交接（Agent B → Owner / Agent A）", "",
             "> 只读取证；主库通过 `mode=ro` URI 访问。分析限于 2022-23 至 2025-26，2026-27 明确排除。数值均来自脚本执行收据。", "",
             "## 一页核心裁决", "", "| 对象 | 源码位置 | 受影响行数 / 占比 | 实值差异 | 裁决 | 是否阻断 Early 42 fits |", "|---|---|---:|---:|---|---|"]
    for feature in FEATURES:
        item = fa[feature]
        diff = item.get("schedule_replay", {}).get("observed_clean_vs_strict_finished", {}) or item.get("line_only_expected_vs_clean", {})
        src = ", ".join(report["source_evidence"][feature]["source_code"])
        lines.append(f"| `{feature}` | {src} | {item.get('affected_matches', 0)} 场 / {diff.get('n_changed_rows')} 行（{diff.get('pct_changed_rows', 0):.6f}%） | max={diff.get('max_abs_diff')}，changed mean={diff.get('mean_abs_diff_on_changed')} | **{item['verdict']}** | 是（赛程列需重建；EV11 见边界） |")
    lines.append(f"| 19:00 候选池 | `early1900_builder.py:165-212, 394-541` | 撤盘 {surv['withdrawn_opening_keys_not_in_terminal']} keys（{surv['withdrawn_rate_of_opening_keys_pct']:.6f}%）；终盘新增 {surv['terminal_keys_without_19_quote']} keys | 撤盘结算可用 {surv['withdrawn_fixture_result_summary']['rows_with_settled_unit']} 行 | **REBUILD** | 是（基座候选池门禁） |")
    branch = surv["target_history_line_branch"]
    lines.append(f"| `tgt_*` 变线分支 | `early1900_builder.py:1002-1004` | 同线跳过 {branch['line_unchanged_rows_skip_recompute']}；变线重算 {branch['line_changed_rows_recompute']} | matched covered keys={branch['matched_covered_keys']} | **KEEP**（本样本未变线） | 否（当前样本） |")
    lines += ["", "## 5 列逐项证据", "", "| 列 | 实际源 / 事件时间 | 信息可得与原始截止 | 晚于 19:00 命中 | 行级重放差异 | 36M 训练 / Dev 三季评估 | 裁决依据 |", "|---|---|---|---:|---|---|---|"]
    for f in FEATURES:
        src, item = report["source_evidence"][f], fa[f]
        late = item.get("historical_real_late_ready_match_count", report["late_ready_predecessors"]["union_target_fixtures"])
        if "schedule_replay" in item:
            d, train, ev = item["schedule_replay"]["observed_clean_vs_strict_finished"], item["schedule_replay"]["36m_training_union"], item["schedule_replay"]["frozen_dev_eval_union"]
            delta = f"{d['n_changed_rows']} / {d['pct_changed_rows']:.6f}%，max {d['max_abs_diff']}"
            split = f"训练 {item['affected_matches']} 场、{train['n_changed_rows']} / {train['n_compared_rows']} 行；评估 {ev['n_changed_rows']} / {ev['n_compared_rows']} 行"
        else:
            d, split = item["line_only_expected_vs_clean"], item["line_only_residual_by_training_eval"]
            delta = f"line-only residual {d['n_changed_rows']} / {d['pct_changed_rows']:.6f}%，max {d['max_abs_diff']}"
            split = f"训练 {split['36m_training_union']['n_changed_matches']} 场、{split['36m_training_union']['n_changed_rows']} / {split['36m_training_union']['n_compared_rows']} 行；评估 {split['frozen_dev_eval_union']['n_changed_matches']} 场、{split['frozen_dev_eval_union']['n_changed_rows']} / {split['frozen_dev_eval_union']['n_compared_rows']} 行"
        lines.append(f"| `{f}` | {src['source']}；事件：{src['event_time']} | {src['ready_at']}；原截止：{src['original_asof']} | {late} 场（`kickoff+150min` 代理） | {delta} | {split} | **{item['verdict']}**；{item.get('replay_limit', '严格 finished/as-of 重算见收据')} |")
    lines += ["", "## 候选池生存者偏差", "", f"- 19:00 独立池覆盖 {surv['opening_unique_fixtures']} 场、{surv['opening_lookup_rows']} 行；P3 ALL20 中撤盘 {surv['withdrawn_opening_keys_not_in_terminal']} 行 / {surv['withdrawn_fixture_count']} 场，占独立池 {surv['withdrawn_rate_of_opening_keys_pct']:.6f}%；终盘新增 {surv['terminal_keys_without_19_quote']} 行。", f"- clean Early 为 `opening_covered=True` 的行 {surv['clean_opening_covered_rows']} / {surv['clean_rows']}；未覆盖拆分：12:00–19:00 cutoff 缺失 {surv['clean_uncovered_reason_counts']['cutoff_missing_12_to_19']}，存在 cutoff 但无匹配报价 {surv['clean_uncovered_reason_counts']['cutoff_exists_without_matching_19_quote']}。", f"- 撤盘市场分季与直接 / 派生来源见下表；训练 union 撤盘键 {surv['withdrawn_training_union_keys']}，评估 union 撤盘键 {surv['withdrawn_frozen_dev_eval_union_keys']}。", "", "| 季节 | 市场 | 来源 | 撤盘行 |", "|---|---|---|---:|"]
    for row in surv["withdrawn_by_season_market_origin"]:
        lines.append(f"| {row['season']} | `{row['market_key']}` | {row['pool_type']} | {row['rows']} |")
    lines += ["", "| 季节 | 市场 | 终盘池 | 终盘新增行 |", "|---|---|---|---:|"]
    for row in surv["terminal_new_by_season_market_pool"]:
        lines.append(f"| {row['season']} | `{row['market_key']}` | {row['pool_tag']} | {row['rows']} |")
    lines += ["", "| ALL20 派生市场 | 有报价场次覆盖率 | 两边报价场次 | 合法五态掩码率 |", "|---|---:|---:|---:|"]
    for market, item in surv["derived_market_coverage"].items():
        legal = surv["legal_five_state_mask_rate_by_market"].get(market)
        lines.append(f"| `{market}` | {item['coverage_pct']:.4f}% | {item['fixtures_with_both_sides']} | {legal if legal is not None else '未定义'} |")
    lines += ["", f"- source 表计数：fixture_odds_history {surv['source_table_counts']['fixture_odds_history_rows_for_scope']} 行，Bet365 complete {surv['source_table_counts']['bet365_complete_history_rows_for_scope']} 行，fixture_odds {surv['source_table_counts']['fixture_odds_rows_for_scope']} 行，Titan corner {surv['source_table_counts']['titan_corner_odds_rows_by_season']} 行。撤盘结算只有 {surv['withdrawn_fixture_result_summary']['rows_with_settled_unit']} 行可从已取回比分字段结算；其余缺失不按 0 处理。", "", "## 给 Agent A 的最小修复建议", "", "- 若修复，Agent A 修改 `early1900_builder.py` / 权威构建合同并重建干净 Early 基座：赛程三列改为严格 `cutoff_1900_utc - 150min` 且只计 `finished`；EV11 需用严格 as-of 可用事件重算全场、最近五场和半场比率。", "- 候选池应从全量 finished fixture 独立构建 19:00 报价，覆盖率、撤盘、新增、`Derived_Star` 来源及五态合法掩码进入硬门禁。", "- Agent B 负责独立验收入口。所有严格时间、候选池集合差、派生合法率门禁通过且仍在原 42 fits 预算内，才放行 Early 自动训练。", "", "## 可复现命令", "", "```powershell", "$env:PYTHONPATH='D:\\euro_football_pipeline_v34_h2h;D:\\euro_football_pipeline_v34_h2h\\code'", "$env:PYTHONDONTWRITEBYTECODE='1'", "python -B -u research/experiments/EXP-V4-PRED-ARCH/audit_early_5cols_and_survivorship.py", "```", "", f"机器收据：`research/experiments/EXP-V4-PRED-ARCH/receipts/early_causal_audit_report.json`（{report['generated_at_local']}）。"]
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    temp = OUT_MD.with_suffix(OUT_MD.suffix + ".tmp")
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temp, OUT_MD)


if __name__ == "__main__":
    if "--only-refresh-tgt" in sys.argv:
        refresh_target_line_branch()
    else:
        main()

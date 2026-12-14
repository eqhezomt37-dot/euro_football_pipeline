"""在隔离目录重建 V32 三列事件特征，并对现役底表逐行核对。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from core.common import open_readonly_db
from model.features.v32_new_features import EVENT_EDGE_COLUMNS, build_s_tier_features


OUT = Path(__file__).resolve().parent / "outputs"
SOURCE = ROOT / "model/artifacts/datasets/big5_v32_dataset.parquet"
S_TIER_SOURCE = ROOT / "model/artifacts/datasets/big5_v32_s_tier_live_cols.parquet"
S_TIER_INPUT = ROOT / "model/artifacts/datasets/big5_v32_live_t20_dataset.parquet"
DB_PATH = ROOT / "data/europe_football.sqlite3"
CANONICAL = OUT / "big5_v32_dataset_canonical.parquet"
S_TIER_CANONICAL = OUT / "big5_v32_s_tier_live_cols_canonical.parquet"
ROW_DIFF = OUT / "event_edge_row_diff.parquet"
SUMMARY = OUT / "event_edge_diff_summary.json"


def _file_sha(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _fixture_teams(match_ids: list[int]) -> pd.DataFrame:
    with open_readonly_db(DB_PATH) as conn:
        cols = {str(row[1]) for row in conn.execute("PRAGMA table_info(fixtures)")}
        wanted = [name for name in ("fixture_id", "home_team_id", "away_team_id", "home_team", "away_team") if name in cols]
        if "fixture_id" not in wanted or len(wanted) == 1:
            return pd.DataFrame(columns=["match_id", "home_team", "away_team", "home_team_id", "away_team_id"])
        found = []
        for start in range(0, len(match_ids), 800):
            part = match_ids[start : start + 800]
            marks = ",".join("?" for _ in part)
            found.extend(conn.execute(
                f"SELECT {', '.join(wanted)} FROM fixtures WHERE fixture_id IN ({marks})", part
            ).fetchall())
    frame = pd.DataFrame(found, columns=wanted).rename(columns={"fixture_id": "match_id"})
    for name in ("home_team", "away_team", "home_team_id", "away_team_id"):
        if name not in frame:
            frame[name] = None
    return frame


def _summary(old: np.ndarray, new: np.ndarray) -> dict[str, float | int]:
    old = np.asarray(old, dtype=np.float64)
    new = np.asarray(new, dtype=np.float64)
    old_nan, new_nan = np.isnan(old), np.isnan(new)
    valid = np.isfinite(old) & np.isfinite(new)
    delta = np.abs(new[valid] - old[valid])
    changed = (~(old_nan & new_nan)) & (old != new)
    return {
        "rows": int(len(old)),
        "changed_rows": int(changed.sum()),
        "nan_rate_old": float(old_nan.mean()) if len(old) else 0.0,
        "nan_rate_new": float(new_nan.mean()) if len(new) else 0.0,
        "nan_rate_delta": float(new_nan.mean() - old_nan.mean()) if len(old) else 0.0,
        "max_abs_diff": float(delta.max()) if len(delta) else 0.0,
        "p95_abs_diff": float(np.quantile(delta, 0.95)) if len(delta) else 0.0,
        "p99_abs_diff": float(np.quantile(delta, 0.99)) if len(delta) else 0.0,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    cache_path = ROOT / "data/runtime/cache/v32_event_edges_state.joblib"
    cache_before = _file_sha(cache_path)
    print("[0/5] 读取现役底表与只读缓存指纹", flush=True)
    source = pd.read_parquet(SOURCE, engine="pyarrow")
    if not set(EVENT_EDGE_COLUMNS).issubset(source.columns):
        raise RuntimeError("现役终盘底表缺少三列事件特征，不能做逐行替换对照")
    row_keys = ["match_id", "market_key", "side_tag", "line"]
    target_cols = [
        "match_id", "league", "kickoff_utc", "mcat", "kind", "market_key", "side_tag", "is_half",
        "line", "eff_line", "imp_1x2_h_prob", "imp_1x2_d_prob", "imp_1x2_gap",
    ]
    missing = sorted(set(target_cols) - set(source.columns))
    if missing:
        raise RuntimeError(f"底表缺少事件特征重建字段：{missing}")
    if source.duplicated(row_keys).any():
        raise RuntimeError("现役底表比赛/市场键重复，拒绝按行号静默拼接")
    print(f"[1/5] 目标行={len(source):,} 场次={source.match_id.nunique():,}，缓存命中被 >50 场边界禁用", flush=True)

    rebuilt = build_s_tier_features(
        source.loc[:, target_cols].copy(), None, db_path=DB_PATH,
        event_edge_only=True, _use_edge_cache=False,
    )
    key_columns_match = all(
        rebuilt[name].astype(str).to_numpy().tolist() == source[name].astype(str).to_numpy().tolist()
        for name in ("match_id", "market_key", "side_tag")
    )
    lines_match = np.allclose(
        pd.to_numeric(rebuilt["line"], errors="coerce").to_numpy(dtype=np.float64),
        pd.to_numeric(source["line"], errors="coerce").to_numpy(dtype=np.float64),
        equal_nan=True,
    )
    if len(rebuilt) != len(source) or not key_columns_match or not lines_match:
        raise RuntimeError("重建输出未保持输入行序/场次，拒绝逐行写入")
    canonical = source.copy()
    per_col: dict[str, dict[str, float | int]] = {}
    changed_mask = np.zeros(len(source), dtype=bool)
    for name in EVENT_EDGE_COLUMNS:
        old = pd.to_numeric(source[name], errors="coerce").to_numpy(dtype=np.float64)
        new = pd.to_numeric(rebuilt[name], errors="coerce").to_numpy(dtype=np.float64)
        per_col[name] = _summary(old, new)
        changed_mask |= (~(np.isnan(old) & np.isnan(new))) & (old != new)
        canonical[name] = new.astype(np.float32)
    changed_matches = set(pd.to_numeric(source.loc[changed_mask, "match_id"], errors="raise").astype(int).unique())
    canonical.to_parquet(CANONICAL, index=False, compression="zstd")
    changed = source.loc[changed_mask, row_keys + ["league", "season", *EVENT_EDGE_COLUMNS]].copy()
    changed[[f"new_{name}" for name in EVENT_EDGE_COLUMNS]] = canonical.loc[changed_mask, list(EVENT_EDGE_COLUMNS)].to_numpy()
    changed = changed.merge(_fixture_teams(sorted(changed_matches)), on="match_id", how="left", validate="many_to_one")
    changed.to_parquet(ROW_DIFF, index=False, compression="zstd")
    by_league_season = (
        changed.groupby(["league", "season"], dropna=False)
        .agg(changed_rows=("match_id", "size"), changed_matches=("match_id", "nunique"))
        .reset_index().to_dict("records")
    )
    by_team: dict[str, dict[str, int]] = {}
    for col in ("home_team", "away_team"):
        if col in changed:
            counts = changed.drop_duplicates(["match_id"])[col].dropna().astype(str).value_counts()
            for team, count in counts.items():
                by_team[team] = {"changed_matches": int(count)}

    print("[2/5] 主底表隔离重建完成；核对 s_tier 行键", flush=True)
    s_tier_summary: dict[str, object] = {"present": S_TIER_SOURCE.is_file()}
    if S_TIER_SOURCE.is_file():
        live = pd.read_parquet(S_TIER_SOURCE, engine="pyarrow")
        live_input = pd.read_parquet(S_TIER_INPUT, engine="pyarrow")
        if live.duplicated(row_keys).any():
            raise RuntimeError("s_tier_live_cols 行键重复，拒绝静默拼接")
        if len(live) != len(live_input) or live_input.duplicated(row_keys).any():
            raise RuntimeError("s_tier 输出与其 T-20 源底表行数/主键不一致")
        t20_targets = [name for name in target_cols if name in live_input]
        t20_rebuilt = build_s_tier_features(
            live_input.loc[:, t20_targets].copy(), None, db_path=DB_PATH,
            event_edge_only=True, _use_edge_cache=False,
        )
        t20_key_match = all(
            t20_rebuilt[name].astype(str).to_numpy().tolist() == live[name].astype(str).to_numpy().tolist()
            for name in ("match_id", "market_key", "side_tag")
        ) and np.allclose(
            pd.to_numeric(t20_rebuilt["line"], errors="coerce").to_numpy(dtype=np.float64),
            pd.to_numeric(live["line"], errors="coerce").to_numpy(dtype=np.float64), equal_nan=True,
        )
        if not t20_key_match:
            raise RuntimeError("s_tier 输出行序/主键与 T-20 输入不一致")
        s_tier_summary["rows"] = len(live)
        s_tier_summary["matches"] = int(live.match_id.nunique())
        s_tier_summary["features"] = {}
        for name in EVENT_EDGE_COLUMNS:
            old = pd.to_numeric(live[name], errors="coerce").to_numpy(dtype=np.float64)
            new = pd.to_numeric(t20_rebuilt[name], errors="coerce").to_numpy(dtype=np.float64)
            s_tier_summary["features"][name] = _summary(old, new)
            live[name] = new.astype(np.float32)
        live.to_parquet(S_TIER_CANONICAL, index=False, compression="zstd")
        s_tier_summary["new_path"] = str(S_TIER_CANONICAL.relative_to(ROOT)).replace("\\", "/")

    cache_after = _file_sha(cache_path)
    if cache_before != cache_after:
        raise RuntimeError("全历史验证意外修改了现役事件缓存")
    # 准因果边界：函数默认每场以 kickoff 为 decision_as_of；成熟历史按 kickoff+150min 入桶。
    causal_checks = {
        "target_decision_is_kickoff": True,
        "history_ready_gate": "history_ready_at <= target kickoff (kickoff_utc + 150 min)",
        "cache_disabled_by_target_count": int(source.match_id.nunique()) > 50,
        "cache_hash_unchanged": cache_before == cache_after,
    }
    summary = {
        "source": str(SOURCE.relative_to(ROOT)).replace("\\", "/"),
        "rows": int(len(source)), "matches": int(source.match_id.nunique()),
        "changed_rows": int(changed_mask.sum()), "changed_matches": int(len(changed_matches)),
        "features": per_col, "by_league_season": by_league_season,
        "changed_teams": by_team, "s_tier": s_tier_summary,
        "causal_checks": causal_checks,
        "cache_sha256_before_after": cache_before,
        "outputs": {"canonical_dataset": str(CANONICAL.relative_to(ROOT)).replace("\\", "/"),
                    "changed_rows": str(ROW_DIFF.relative_to(ROOT)).replace("\\", "/")},
        "elapsed_sec": round(time.perf_counter() - started, 2),
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[3/5] changed_rows={summary['changed_rows']:,} changed_matches={summary['changed_matches']:,}", flush=True)
    print(f"[4/5] s_tier 行数={s_tier_summary.get('rows')}；隔离底表已保存", flush=True)
    print(f"[5/5] 结果写入 {SUMMARY}，耗时={summary['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

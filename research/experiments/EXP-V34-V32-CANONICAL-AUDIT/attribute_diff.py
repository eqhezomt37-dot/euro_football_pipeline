"""区分规范球队键作用与重建数值噪声，并定位受影响的球队/赛季。"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from core.common import open_readonly_db
from core.team_lookup import load_display_names
import model.features.v32_new_features as nf
from model.features.v32_new_features import EVENT_EDGE_COLUMNS, build_s_tier_features


OUT = Path(__file__).resolve().parent / "outputs"
MAIN_SOURCE = ROOT / "model/artifacts/datasets/big5_v32_dataset.parquet"
MAIN_CANONICAL = OUT / "big5_v32_dataset_canonical.parquet"
LIVE_SOURCE = ROOT / "model/artifacts/datasets/big5_v32_live_t20_dataset.parquet"
LIVE_OLD = ROOT / "model/artifacts/datasets/big5_v32_s_tier_live_cols.parquet"
LIVE_CANONICAL = OUT / "big5_v32_s_tier_live_cols_canonical.parquet"
DB = ROOT / "data/europe_football.sqlite3"
SUMMARY = OUT / "event_edge_attribution.json"
DETAIL = OUT / "s_tier_team_season_diff.parquet"
TEAMS_OUT = OUT / "s_tier_affected_teams.csv"


def _stats(old: np.ndarray, new: np.ndarray) -> dict[str, float | int]:
    a, b = np.asarray(old, dtype=np.float64), np.asarray(new, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    delta = np.abs(b[valid] - a[valid])
    exact_changed = (~(np.isnan(a) & np.isnan(b))) & (a != b)
    finite_delta = np.zeros(len(a), dtype=np.float64)
    finite_delta[valid] = np.abs(b[valid] - a[valid])
    return {
        "rows": int(len(a)), "exact_changed_rows": int(exact_changed.sum()),
        "changed_over_1e_6": int((finite_delta > 1e-6).sum()),
        "changed_over_1e_4": int((finite_delta > 1e-4).sum()),
        "max_abs_diff": float(delta.max()) if len(delta) else 0.0,
        "p95_abs_diff": float(np.quantile(delta, 0.95)) if len(delta) else 0.0,
        "p99_abs_diff": float(np.quantile(delta, 0.99)) if len(delta) else 0.0,
        "old_nan_rate": float(np.isnan(a).mean()) if len(a) else 0.0,
        "new_nan_rate": float(np.isnan(b).mean()) if len(b) else 0.0,
    }


def _build_legacy(frame: pd.DataFrame) -> pd.DataFrame:
    current = nf._canonical_team_key
    def legacy(lg: str, raw_id: object, raw_name: object, disp: tuple) -> str:
        raw = str(raw_id or "").strip()
        return raw if raw else current(lg, raw_id, raw_name, disp)
    nf._canonical_team_key = legacy
    try:
        cols = [
            "match_id", "league", "kickoff_utc", "mcat", "kind", "market_key", "side_tag", "is_half",
            "line", "eff_line", "imp_1x2_h_prob", "imp_1x2_d_prob", "imp_1x2_gap",
        ]
        return build_s_tier_features(
            frame.loc[:, cols].copy(), None, db_path=DB,
            event_edge_only=True, _use_edge_cache=False,
        )
    finally:
        nf._canonical_team_key = current


def _fixture_meta(match_ids: list[int]) -> pd.DataFrame:
    rows = []
    with open_readonly_db(DB) as conn:
        for start in range(0, len(match_ids), 800):
            # sqlite3 不一定绑定 numpy.int64；显式转 Python int 防止 JOIN 查询悄悄返回空集。
            part = [int(value) for value in match_ids[start : start + 800]]
            marks = ",".join("?" for _ in part)
            rows.extend(conn.execute(
                f"SELECT fixture_id, league_id, season, home_id, home_team, away_id, away_team "
                f"FROM fixtures WHERE fixture_id IN ({marks})", part
            ).fetchall())
    return pd.DataFrame(rows, columns=["match_id", "league_id", "season", "home_id", "home_team", "away_id", "away_team"])


def _drift_map() -> list[dict[str, object]]:
    disp = load_display_names()
    teams, _, _ = disp
    with open_readonly_db(DB) as conn:
        rows = conn.execute(
            "SELECT league_id, home_id, home_team, away_id, away_team FROM fixtures "
            "WHERE status IN ('finished','complete','completed','FT','完赛')"
        ).fetchall()
    frame = pd.DataFrame(rows, columns=["league_id", "home_id", "home_team", "away_id", "away_team"])
    drift: dict[str, set[str]] = {}
    for raw_id_col, raw_name_col in (("home_id", "home_team"), ("away_id", "away_team")):
        keys = [
            nf._canonical_team_key(str(lg), raw_id, name, disp)
            for lg, raw_id, name in zip(frame.league_id, frame[raw_id_col], frame[raw_name_col])
        ]
        raw_ids = frame[raw_id_col].fillna("").astype(str)
        for canonical, raw_id in zip(keys, raw_ids):
            if raw_id and canonical != raw_id:
                drift.setdefault(canonical, set()).add(raw_id)
    output = []
    for canonical, raw_ids in sorted(drift.items()):
        if len(raw_ids) > 1:
            record = teams.get(canonical) or {}
            team_name = (
                record if isinstance(record, str)
                else record.get("标准中文名") or record.get("标准英文名") or canonical
            )
            output.append({"canonical_team_id": canonical,
                           "team_name": team_name,
                           "legacy_raw_team_ids": sorted(raw_ids), "raw_id_count": len(raw_ids)})
    return output


def main() -> int:
    print("[0/4] 读取既有 diff 并复算 raw-ID 分组 counterfactual", flush=True)
    main = pd.read_parquet(MAIN_SOURCE, engine="pyarrow")
    main_new = pd.read_parquet(MAIN_CANONICAL, columns=list(EVENT_EDGE_COLUMNS), engine="pyarrow")
    main_legacy = _build_legacy(main)
    if len(main_legacy) != len(main) or len(main_new) != len(main):
        raise RuntimeError("closing 反事实行数与主底表不一致")
    main_result = {}
    for name in EVENT_EDGE_COLUMNS:
        old = pd.to_numeric(main[name], errors="coerce").to_numpy(dtype=np.float64)
        legacy = pd.to_numeric(main_legacy[name], errors="coerce").to_numpy(dtype=np.float64)
        canonical = pd.to_numeric(main_new[name], errors="coerce").to_numpy(dtype=np.float64)
        main_result[name] = {
            "source_vs_raw_id_rebuild": _stats(old, legacy),
            "source_vs_canonical_rebuild": _stats(old, canonical),
            "raw_id_vs_canonical_same_db": _stats(legacy, canonical),
        }
    print("[1/4] closing 归因完成；核对 T-20 s_tier 原表", flush=True)

    live_input = pd.read_parquet(LIVE_SOURCE, engine="pyarrow")
    live_old = pd.read_parquet(LIVE_OLD, engine="pyarrow")
    live_new = pd.read_parquet(LIVE_CANONICAL, engine="pyarrow")
    # 历史 Parquet 有 int32 溢出的 5Dollar ID；恢复其无符号 32 位数值以正确关联 SQLite fixtures。
    for frame in (live_input, live_old, live_new):
        match_ids = pd.to_numeric(frame["match_id"], errors="raise").to_numpy(dtype=np.int64)
        frame["match_id"] = np.where(match_ids < 0, match_ids + (1 << 32), match_ids).astype(np.int64)
    live_legacy = _build_legacy(live_input)
    live_result = {}
    changed = np.zeros(len(live_old), dtype=bool)
    for name in EVENT_EDGE_COLUMNS:
        old = pd.to_numeric(live_old[name], errors="coerce").to_numpy(dtype=np.float64)
        legacy = pd.to_numeric(live_legacy[name], errors="coerce").to_numpy(dtype=np.float64)
        canonical = pd.to_numeric(live_new[name], errors="coerce").to_numpy(dtype=np.float64)
        live_result[name] = {
            "source_vs_raw_id_rebuild": _stats(old, legacy),
            "source_vs_canonical_rebuild": _stats(old, canonical),
            "raw_id_vs_canonical_same_db": _stats(legacy, canonical),
        }
        changed |= (~(np.isnan(legacy) & np.isnan(canonical))) & (legacy != canonical)

    changed_mids = sorted(pd.to_numeric(live_input.loc[changed, "match_id"], errors="raise").astype(int).unique())
    fixtures = _fixture_meta(changed_mids)
    disp = load_display_names()
    team_rows = fixtures.copy()
    def show_team(raw_id: object, raw_name: object, league_id: object) -> str:
        key = nf._canonical_team_key(str(league_id), raw_id, raw_name, disp)
        rec = disp[0].get(key) or {}
        if isinstance(rec, str):
            return rec
        return str(rec.get("标准中文名") or rec.get("标准英文名") or raw_name or key)
    team_rows["home_canonical"] = [show_team(i, n, lg) for i, n, lg in zip(team_rows.home_id, team_rows.home_team, team_rows.league_id)]
    team_rows["away_canonical"] = [show_team(i, n, lg) for i, n, lg in zip(team_rows.away_id, team_rows.away_team, team_rows.league_id)]
    row_keys = ["match_id", "market_key", "side_tag", "line"]
    changed_detail = live_input.loc[changed, ["match_id", "league", "season", *row_keys[1:]]].copy()
    old_cols = live_old.loc[:, row_keys + list(EVENT_EDGE_COLUMNS)].rename(
        columns={name: f"old_{name}" for name in EVENT_EDGE_COLUMNS}
    )
    new_cols = live_new.loc[:, row_keys + list(EVENT_EDGE_COLUMNS)].rename(
        columns={name: f"new_{name}" for name in EVENT_EDGE_COLUMNS}
    )
    changed_detail = changed_detail.merge(old_cols, on=row_keys, how="left", validate="one_to_one")
    changed_detail = changed_detail.merge(new_cols, on=row_keys, how="left", validate="one_to_one")
    changed_detail = changed_detail.merge(team_rows, on="match_id", how="left", validate="many_to_one")
    # 输入帧与 fixtures 都提供赛季字段；合并后取输入底表赛季，数据库赛季仅作缺失回退。
    if "season" not in changed_detail:
        changed_detail["season"] = changed_detail.get("season_x", changed_detail.get("season_y"))
    elif "season_y" in changed_detail:
        changed_detail["season"] = changed_detail["season"].fillna(changed_detail["season_y"])
    changed_detail.to_parquet(DETAIL, index=False, compression="zstd")
    teams = pd.concat([
        changed_detail[["league", "season", "match_id", "home_canonical"]].rename(columns={"home_canonical": "team"}),
        changed_detail[["league", "season", "match_id", "away_canonical"]].rename(columns={"away_canonical": "team"}),
    ], ignore_index=True).drop_duplicates(["match_id", "team"])
    team_summary = teams.groupby(["team", "league"], dropna=False).agg(
        changed_matches=("match_id", "nunique"),
        seasons=("season", lambda x: ",".join(sorted(set(map(str, x))))),
    ).reset_index().sort_values(["changed_matches", "team"], ascending=[False, True])
    team_summary.to_csv(TEAMS_OUT, index=False, encoding="utf-8-sig")
    by_league_season = teams.groupby(["league", "season"], dropna=False).agg(
        changed_matches=("match_id", "nunique")
    ).reset_index().to_dict("records")
    summary = {
        "main_closing": main_result,
        "t20_s_tier": {
            "rows": int(len(live_old)), "changed_rows_legacy_vs_canonical": int(changed.sum()),
            "changed_matches_legacy_vs_canonical": int(len(changed_mids)),
            "by_league_season_legacy_vs_canonical": by_league_season,
            "features": live_result,
            "affected_teams_csv": str(TEAMS_OUT.relative_to(ROOT)).replace("\\", "/"),
            "row_detail": str(DETAIL.relative_to(ROOT)).replace("\\", "/"),
        },
        "historical_team_id_drift_groups": _drift_map(),
    }
    SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[2/4] s_tier raw-ID→canonical 影响 {len(changed_mids):,} 场 / {int(changed.sum()):,} 行", flush=True)
    print(f"[3/4] 历史 ID 漂移组数={len(summary['historical_team_id_drift_groups'])}", flush=True)
    print(f"[4/4] 归因结果写入 {SUMMARY}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

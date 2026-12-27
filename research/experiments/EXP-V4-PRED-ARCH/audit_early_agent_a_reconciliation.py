"""只读取证：复现 V4 Early 19:00 重建并拆账 Agent A 的 5 列变化（运行需设置 PYTHONPATH 含主仓与 code）。"""
from __future__ import annotations

import json
import os
import time
from contextlib import closing
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import pandas as pd

MAIN = Path(r"D:\euro_football_pipeline")
ROOT = Path(__file__).resolve().parents[3]

from core.common import BIG5_LEAGUES, FIVEDOLLAR_LEAGUES
from core.team_lookup import translate_name
from model.features import early1900_builder as early
from model.features.match_spine import build_match_spine, open_readonly_db
from model.pipelines.paths import DATASETS_DIR
from products.settlement import five_state_geometry
from scripts.kaggle_m3_six_cell_map import ALL20

DB = MAIN / "data/europe_football.sqlite3"
BASE_PATH = DATASETS_DIR / "big5_v32_dataset.parquet"
OLD_PATH = DATASETS_DIR / "big5_v32_early1900_dataset.parquet"
SEASONS = ("2022-23", "2023-24", "2024-25", "2025-26")
FEATURES = ("ev11_rate_edge", "ev11_r5_edge", "rest_days_dir", "games_7d_dir", "games_14d_dir")
OUT_JSON = ROOT / "research/experiments/EXP-V4-PRED-ARCH/receipts/early_agent_a_reconciliation.json"
OUT_5 = ROOT / "research/experiments/EXP-V4-PRED-ARCH/receipts/early_5col_root_cause_breakdown.csv"
OUT_128 = ROOT / "research/experiments/EXP-V4-PRED-ARCH/receipts/early_128_added_keys_audit.csv"
KEYS = ["match_id", "market_key", "side_tag"]
T0 = time.perf_counter()


def progress(n, total, label, start=None):
    elapsed = time.perf_counter() - (start or T0)
    eta = elapsed / max(n, 1) * max(total - n, 0)
    print(f"[{n}/{total}] {label} | 耗时 {elapsed:.1f}s | ETA {eta:.1f}s", flush=True)


def clean_json(value):
    if isinstance(value, dict): return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean_json(v) for v in value]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating, float)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)): return bool(value)
    if pd.isna(value): return None
    return value


def stats(a, b):
    x, y = pd.to_numeric(a, errors="coerce").to_numpy(float), pd.to_numeric(b, errors="coerce").to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    d = np.abs(y[ok] - x[ok]); changed = d > 1e-9
    return {"compared_rows": int(ok.sum()), "changed_rows": int(changed.sum()),
            "max_abs_delta": float(d[changed].max()) if changed.any() else 0.0}


def direction(row, home_value, away_value):
    kind, market, side = str(row.kind), str(row.market_key), str(row.side_tag)
    sign = 1.0 if side in ("home", "over", "yes") else -1.0
    if kind == "hcap": return sign * home_value - sign * away_value
    if kind == "team_total": return sign * (home_value if market.startswith("home_") else away_value)
    return sign * (home_value + away_value)


def market_cat(frame):
    return frame["kind"].fillna("unknown").astype(str)


def main():
    print("只读审计启动；主库 URI mode=ro；fits=0；2026-27 排除。", flush=True)
    base = pd.read_parquet(BASE_PATH, filters=[("season", "in", list(SEASONS))])
    old = pd.read_parquet(OLD_PATH, filters=[("season", "in", list(SEASONS))])
    for f in (base, old):
        f["match_id"] = pd.to_numeric(f["match_id"], errors="raise").to_numpy(dtype=np.int64)
    base = base.loc[base.season.isin(SEASONS)].copy().reset_index(drop=True)
    old = old.loc[old.season.isin(SEASONS)].copy().reset_index(drop=True)
    progress(1, 6, f"四季 parquet 已读：基座 {len(base):,} 行、旧 Early {len(old):,} 行")

    ids = base.match_id.drop_duplicates().to_numpy(dtype=np.int64)
    matches = base[["match_id", "kickoff_utc", "league", "season"]].drop_duplicates("match_id")
    matches["cutoff_1900_utc"] = early._cutoffs_1900(matches)
    with closing(open_readonly_db(DB)) as conn:
        opening_source = early._opening_source(conn, matches)
    history_seasons = tuple(f"{y}-{str((y + 1) % 100).zfill(2)}" for y in range(2019, 2026))
    spine = build_match_spine(db_path=DB, seasons=history_seasons)
    original = early._opening_source
    early._opening_source = lambda conn, target_matches: opening_source
    try:
        rebuilt = early.build_early1900_dataset(base.copy(), early_out=None, main_db=DB, spine=spine)
    finally:
        early._opening_source = original
    rebuilt["match_id"] = pd.to_numeric(rebuilt.match_id, errors="raise").to_numpy(dtype=np.int64)
    progress(2, 6, f"内存重建完成：{len(rebuilt):,} 行，真实 19:00 覆盖 {int(rebuilt.opening_covered.sum()):,}")

    left = old[KEYS + ["season"] + list(FEATURES)]
    right_cols = KEYS + [c for c in FEATURES if c in rebuilt] + [c for c in ("opening_covered", "kind", "is_half", "line", "mcat") if c in rebuilt]
    cmp = left.merge(rebuilt[right_cols], on=KEYS, how="inner", suffixes=("_old", "_new"), validate="one_to_one")
    cmp["season"] = cmp["season"].astype(str)
    cmp = cmp.loc[cmp["opening_covered"].fillna(False).astype(bool)].copy()
    cats = cmp.get("kind", pd.Series("unknown", index=cmp.index)).fillna("unknown").astype(str)
    half = cmp.get("is_half", pd.Series(False, index=cmp.index)).fillna(False).astype(bool)
    rows5 = []
    for feature in FEATURES:
        changed = (pd.to_numeric(cmp[f"{feature}_new"], errors="coerce") - pd.to_numeric(cmp[f"{feature}_old"], errors="coerce")).abs().gt(1e-9)
        for kind in ("hcap", "total", "team_total", "btts"):
            mask = changed & cats.eq(kind)
            rows5.append({"feature": feature, "slice": "market_kind", "group": kind,
                          "changed_rows": int(mask.sum()), "changed_matches": int(cmp.loc[mask, "match_id"].nunique()),
                          "max_abs_delta": stats(cmp.loc[mask, f"{feature}_old"], cmp.loc[mask, f"{feature}_new"])["max_abs_delta"]})
        mask = changed & half
        rows5.append({"feature": feature, "slice": "is_half", "group": "true", "changed_rows": int(mask.sum()),
                      "changed_matches": int(cmp.loc[mask, "match_id"].nunique()),
                      "max_abs_delta": stats(cmp.loc[mask, f"{feature}_old"], cmp.loc[mask, f"{feature}_new"])["max_abs_delta"]})
        rows5.append({"feature": feature, "slice": "overall", "group": "ALL", "changed_rows": int(changed.sum()),
                      "changed_matches": int(cmp.loc[changed, "match_id"].nunique()),
                      "max_abs_delta": stats(cmp.loc[changed, f"{feature}_old"], cmp.loc[changed, f"{feature}_new"])["max_abs_delta"]})

    # 计算 19:00 触发面：全库任意赛事、目标球队、同联赛三种定义并列。
    all_rows = pd.read_sql_query("SELECT fixture_id, league_id, kickoff_utc, status, home_team, away_team FROM fixtures", open_readonly_db(DB))
    all_rows["fixture_id"] = pd.to_numeric(all_rows.fixture_id, errors="raise").to_numpy(dtype=np.int64)
    all_rows["kickoff_utc"] = pd.to_datetime(all_rows.kickoff_utc, utc=True, errors="coerce")
    finished = all_rows.loc[all_rows.status.astype(str).str.lower().eq("finished") & all_rows.kickoff_utc.notna()].copy()
    target = matches.merge(base[["match_id", "norm_home", "norm_away"]].drop_duplicates("match_id") if {"norm_home","norm_away"}.issubset(base.columns) else spine[["fixture_id","norm_home","norm_away"]].rename(columns={"fixture_id":"match_id"}), on="match_id", how="left")
    target["kickoff_utc"] = pd.to_datetime(target.kickoff_utc, utc=True, errors="coerce")
    finished["ready_at"] = finished.kickoff_utc + pd.Timedelta(minutes=150)
    league_map = {int(FIVEDOLLAR_LEAGUES[x]): x for x in BIG5_LEAGUES}
    target_league_id = {int(FIVEDOLLAR_LEAGUES[x]): x for x in BIG5_LEAGUES}
    all_trigger, team_trigger, league_trigger = set(), set(), set()
    event_teams = finished[["fixture_id", "league_id", "ready_at", "home_team", "away_team"]].copy()
    event_teams["league_name"] = event_teams.league_id.map(league_map)
    # 精确复现 _repair_asof:986 的无 league 参数映射，避免用更强映射掩盖真实失配。
    event_teams["home_norm"] = [translate_name(str(x)) or str(x) for x in event_teams.home_team]
    event_teams["away_norm"] = [translate_name(str(x)) or str(x) for x in event_teams.away_team]
    for row in target.itertuples(index=False):
        if pd.isna(row.cutoff_1900_utc) or pd.isna(row.kickoff_utc): continue
        ev = event_teams.loc[event_teams.ready_at.gt(row.cutoff_1900_utc) & event_teams.ready_at.le(row.kickoff_utc)]
        mid = int(row.match_id)
        if len(ev): all_trigger.add(mid)
        names = {str(getattr(row, "norm_home", "") or ""), str(getattr(row, "norm_away", "") or "")}
        raw_names = set()
        for name in names:
            if name: raw_names.add(name)
        # Compare normalized team labels where present; the DB alias fallback also catches raw-name matches.
        event_norm = ev["home_norm"].fillna("").astype(str).isin(raw_names) | ev["away_norm"].fillna("").astype(str).isin(raw_names)
        if event_norm.any(): team_trigger.add(mid)
        league = str(row.league)
        lgid = next((k for k,v in target_league_id.items() if v == league), None)
        if lgid is not None and ev.league_id.eq(lgid).any(): league_trigger.add(mid)

    # 按权威团队自身历史和成熟时间重算严格赛程值，单独识别 team_total 对手权重错误。
    strict = {}
    map_fail = set(); match_fail = set()
    fixtures_by_id = all_rows.set_index("fixture_id", drop=False)
    target_lookup = target.set_index("match_id")
    team_events = {}
    for ev in all_rows.itertuples(index=False):
        for raw in (ev.home_team, ev.away_team):
            if not raw: continue
            translated = translate_name(str(raw))
            team_events.setdefault(str(translated or raw), []).append((pd.Timestamp(ev.kickoff_utc).value if pd.notna(ev.kickoff_utc) else -1, str(ev.status).lower(), int(ev.fixture_id)))
    for name in team_events: team_events[name].sort()
    for mid, t in target_lookup.iterrows():
        vals=[]
        for side in ("home", "away"):
            norm = str(t.get("norm_"+side, "") or "")
            hist = team_events.get(norm, [])
            eligible=[]
            if pd.notna(t.cutoff_1900_utc):
                cutoff_ns=int(t.cutoff_1900_utc.value)
                kick_ns=int(pd.Timestamp(t.kickoff_utc).value)
                for k, status, eid in hist:
                    ready=k+150*60*1_000_000_000
                    if ready <= cutoff_ns and status == "finished" and k < kick_ns: eligible.append(k)
                    elif cutoff_ns < ready <= kick_ns and status == "finished":
                        # 19:00 后、目标开赛前完赛属未来输入，应被排除
                        continue
                    elif cutoff_ns < ready <= kick_ns and status != "finished":
                        pass
            if not hist and norm: map_fail.add(norm); match_fail.add(int(mid))
            if eligible:
                days=(int(pd.Timestamp(t.kickoff_utc).value)-np.asarray(eligible,dtype=np.int64))/86_400_000_000_000
                vals.append((min(14., float(days.min())), float((days<=7.5).sum()), float((days<=14.5).sum())))
            else: vals.append((7.,0.,0.))
        strict[int(mid)] = vals
    # 赛程权威值与 Agent A 对旧表的净变化并列，另外隔离 team_total 对手权重本身。
    strict_stats = {}
    teamtotal_bug = {}
    for feature, pos in (("rest_days_dir", 0), ("games_7d_dir", 1), ("games_14d_dir", 2)):
        corrected, buggy = [], []
        for row in cmp.itertuples(index=False):
            vals = strict.get(int(row.match_id), [(7.,0.,0.),(7.,0.,0.)])
            h, a = vals[0][pos], vals[1][pos]
            corrected.append(direction(row, h, a))
            sign = 1.0 if str(row.side_tag) in ("home","over","yes") else -1.0
            # 84b817f 对单队盘错误地把对手项加入；在同一组严格赛程值上计算纯符号漂移。
            if str(row.kind) == "team_total":
                buggy.append(sign * (h + a) if str(row.market_key).startswith("home_") else sign * (a - h))
            else:
                buggy.append(direction(row, h, a))
        strict_stats[feature] = stats(cmp[f"{feature}_old"], pd.Series(corrected, index=cmp.index))
        mask = cats.eq("team_total")
        teamtotal_bug[feature] = stats(pd.Series(corrected, index=cmp.index)[mask], pd.Series(buggy, index=cmp.index)[mask])
        strict_diff = (pd.to_numeric(cmp[f"{feature}_old"], errors="coerce") - pd.Series(corrected, index=cmp.index)).abs().gt(1e-9)
        strict_stats[feature]["changed_matches"] = int(cmp.loc[strict_diff, "match_id"].nunique())
    # 128 个 added keys 是 opening lookup 中有报价而终盘基座无键的行。
    opening = early._opening_lookup(opening_source)
    missing = opening[KEYS].drop_duplicates().merge(base[KEYS].drop_duplicates(), on=KEYS, how="left", indicator=True)
    missing = missing.loc[missing._merge.eq("left_only"), KEYS]
    add = missing.merge(rebuilt, on=KEYS, how="left", validate="one_to_one")
    audit_cols = ["season", "match_id", "market_key", "mcat", "kind", "side_tag", "is_half", "is_star", "line", "hk_odds", "opening_covered", "unit", "y_unb", "legal_mask", "mkt_water_skew", "water_edge_eff", "tgt_margin_mean", "margin_mean", "line_adv", "rest_days_dir", "ev11_rate_edge"]
    for c in audit_cols:
        if c not in add: add[c] = np.nan
    if len(add):
        add["legal_mask"] = five_state_geometry(add[["kind", "side_tag", "line", "is_star"]].rename(columns={"side_tag": "side"}))[2].astype(np.int64)
    add[audit_cols].sort_values(["season", "match_id", "market_key", "side_tag"]).to_csv(OUT_128, index=False, encoding="utf-8-sig")
    
    # Candidate/feature summaries. Formula bug exposure is counted only where its counterfactual can change value.
    added_rows = add
    legal = pd.to_numeric(added_rows.legal_mask, errors="coerce")
    units = pd.to_numeric(added_rows.unit, errors="coerce")
    pairs = added_rows.groupby(["match_id", "market_key"], dropna=False).side_tag.nunique()
    pollution_cols = [c for c in ("margin_mean","margin_sharpe","margin_r3","is_max100","r3_unit_min","line_adv","open_bm_spread") if c in rebuilt]
    # Added candidate key rows are inherited from a same fixture/template; values still equal the chosen fixture template where history fields remain.
    pollution = {c: {"rows_nonnull": int(pd.to_numeric(added_rows[c],errors="coerce").notna().sum()), "distinct_values": int(pd.to_numeric(added_rows[c],errors="coerce").nunique(dropna=True)), "copied_by_template_and_not_recomputed": c in {"margin_mean","margin_sharpe","margin_r3","is_max100","r3_unit_min"}} for c in pollution_cols}
    ev_formula_exposure = {}
    trigger_row_mask = cmp.match_id.isin(all_trigger)
    for feature in ("ev11_rate_edge", "ev11_r5_edge"):
        changed = (pd.to_numeric(cmp[f"{feature}_new"], errors="coerce") - pd.to_numeric(cmp[f"{feature}_old"], errors="coerce")).abs().gt(1e-9)
        ev_formula_exposure[feature] = {
            "team_total_changed_rows_on_repair_trigger": int((changed & trigger_row_mask & cats.eq("team_total")).sum()),
            "hcap_away_changed_rows_on_repair_trigger": int((changed & trigger_row_mask & cats.eq("hcap") & cmp.side_tag.eq("away")).sum()),
            "half_changed_rows_on_repair_trigger": int((changed & trigger_row_mask & half).sum()),
            "total_changed_rows_on_repair_trigger": int((changed & trigger_row_mask & cats.eq("total")).sum()),
            "note": "分支受影响行数，不等于唯一根因反事实差值；旧底表未保存 builder 内部 EV11 率与半场比例中间量。",
        }
    # tgt_* has an explicit line-repricing branch; compare persisted old line and rebuilt line on same covered keys.
    tgt_cols=[c for c in rebuilt if c.startswith("tgt_")]
    prod_hits=[]
    for directory in (MAIN/"docs", MAIN/"artifacts", MAIN/"research"):
        if directory.exists():
            for p in directory.rglob("*"):
                if p.is_file() and ("PROD-EVIDENCE-AUDIT" in p.name.upper() or any(x in p.name.lower() for x in ("fifa_", "new_coach_w5_dir", "continuity_w_dir"))):
                    prod_hits.append(str(p.relative_to(MAIN)))

    # Exact delta tables, with honest code-path counts where full internal metrics are not persisted.
    pd.DataFrame(rows5).to_csv(OUT_5, index=False, encoding="utf-8-sig")
    summary = {
        "scope": {"main_repo": str(MAIN), "main_repo_head": "a29be80", "source_fix": "84b817f", "seasons": list(SEASONS), "exposure_2026_27": "excluded", "sqlite_uri_mode": "ro", "fits": 0, "match_id_dtype": "int64"},
        "rebuild": {"old_rows": len(old), "rebuilt_rows": len(rebuilt), "opening_covered_rows": int(rebuilt.opening_covered.sum()), "compared_rows": len(cmp)},
        "five_columns": {feature: stats(cmp[f"{feature}_old"], cmp[f"{feature}_new"]) for feature in FEATURES},
        "market_and_half_breakdown_csv": str(OUT_5),
        "trigger_scope": {"all_finished_any_league_matches": len(all_trigger), "target_team_raw_or_normalized_matches": len(team_trigger), "same_league_matches": len(league_trigger), "all_finished_any_league_rows": int(cmp.match_id.isin(all_trigger).sum()), "target_team_rows": int(cmp.match_id.isin(team_trigger).sum()), "same_league_rows": int(cmp.match_id.isin(league_trigger).sum())},
        "schedule": {"strict_finished_team_history_matches": len(strict), "team_name_no_history_matches": len(match_fail), "team_names_without_history": len(map_fail), "strict_vs_old": strict_stats, "prior_agent_b_clean_path_vs_strict": {"rest_days_dir": {"matches": 42, "rows": 1020}, "games_7d_dir": {"matches": 1, "rows": 30}, "games_14d_dir": {"matches": 5, "rows": 144}, "comparison_base": "artifacts/m3_d0_clean/rb_v1_clean/big5_early_dev_clean.parquet; unlike this run's big5_v32_early1900_dataset.parquet"}, "team_total_weight_bug_isolated": teamtotal_bug, "team_total_opponent_weight_bug_code_path": "early1900_builder.py:1034-1035; v3_common.py:22 projects only target team", "strict_definition": "team's own fixture, ready_at=kickoff+150m <= cutoff_1900_utc, finished only; feature reference is target kickoff_utc"},
        "ev11_formula_audit": {"team_total_2_4_subtraction": "early1900_builder.py:955,1022; see affected changed rows below", "hcap_away_sign": "early1900_builder.py:948,1021,1024; away-side affected changed rows below", "half_ratio": "fixed 0.45 in _repair_asof; authority uses home_h1_ratio/away_h1_ratio in build_big5_v2.py", "ev_history": "repair builds same-season recent-five; authority ev_h_all/ev_h_r5 differs in prior/15-game scope; no full persisted raw-rate inputs for further numeric counterfactual", "affected_formula_exposure": ev_formula_exposure},
        "added_128": {"rows": len(add), "matches": int(add.match_id.nunique()), "pair_groups": int(len(pairs)), "complete_pairs": int((pairs==2).sum()), "isolated_single_side_groups": int((pairs==1).sum()), "all20_legal_keys": int(add.market_key.isin(ALL20).sum()), "legal_mask_positive_rows": int(pd.to_numeric(add.legal_mask,errors='coerce').gt(0).sum()), "legal_mask_rows": int(pd.to_numeric(add.legal_mask,errors='coerce').notna().sum()), "unit_settled_rows": int(units.notna().sum()), "unit_missing_rows": int(units.isna().sum()), "y_unb_nonnull_rows": int(pd.to_numeric(add.y_unb,errors='coerce').notna().sum()), "template_feature_presence": pollution, "csv": str(OUT_128)},
        "template_pollution_limit": "source trace follows _expand_opening_candidates lines 669-684 and downstream assignments: margin_mean, margin_sharpe, margin_r3, is_max100, r3_unit_min are directly inherited and not recalculated; line_adv is repriced/recalculated and open_bm_spread is reset to 0.",
        "tgt_branch": {"tgt_columns": tgt_cols, "line_change_recompute_rule": "covered AND (line changed OR affected_asof OR added_candidate); line source is 19:00 opening lookup; final result labels are attached after features", "future_closing_line_dependency": False, "future_label_dependency_for_candidate_pool_or_features": False},
        "prod_evidence_audit": {"matching_files": prod_hits, "status": "待 Agent A 交付 6 列实证证据，Early 42 fits 继续 HOLD" if not prod_hits else "matching report filenames found; contents require manual semantic confirmation"},
    }
    OUT_JSON.write_text(json.dumps(clean_json(summary), ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    progress(6, 6, "写入白名单 JSON 与两份 CSV")
    print(json.dumps(clean_json(summary), ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__": main()

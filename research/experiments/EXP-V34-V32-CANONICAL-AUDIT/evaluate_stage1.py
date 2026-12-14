"""用 eval_benchmark 同源函数比较规范键 OOF 与既有 J1_s008_seed42。"""
from __future__ import annotations

import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
for item in (ROOT, ROOT / "code", ROOT / "research/experiments/EXP-V34-NORTHSTAR-VERIFY"):
    sys.path.insert(0, str(item))

import run_v34_northstar as northstar
from scripts import eval_benchmark as eb

OLD_DIR = ROOT / "research/experiments/EXP-T3-J1-CLOSING-SIGMA/raw_oof"
OLD_ARM = "J1_s008_seed42"
OLD_DS = ROOT / "model/artifacts/datasets/big5_v32_dataset.parquet"
NEW_DIR = HERE / "raw_oof_canonical"
NEW_ARM = "J1_s008_seed42_canonical"
NEW_DS = HERE / "outputs/big5_v32_dataset_canonical.parquet"
OUT_JSON = HERE / "outputs/stage1_northstar_comparison.json"
OUT_MD = HERE / "outputs/stage1_northstar_comparison.md"
ACTIVE = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8-sig"))
KEY_COLS = ["match_id", "market_key", "side_tag", "line"]


def _key(frame: pd.DataFrame) -> pd.Series:
    values = frame[KEY_COLS].copy()
    values["match_id"] = pd.to_numeric(values.match_id, errors="raise").astype("int64")
    values["line"] = pd.to_numeric(values.line, errors="coerce").round(6)
    return values.astype({"market_key": "string", "side_tag": "string"}).astype(str).agg("\x1f".join, axis=1)


def _metrics_row(label: str, frame: pd.DataFrame, score_col: str, score_gate: float, reference: pd.DataFrame | None):
    base = eb._eligible_pool(frame, ACTIVE)
    r5 = eb._r5_pool(frame, ACTIVE)
    active_weeks, season_weeks, effective = eb._week_context(base)
    watch6 = frozenset(ACTIVE.get("watchlist_only_markets") or [])
    picks = eb._select_variants(base, ACTIVE, [(label, score_col, watch6)], score_min=score_gate, prepared=True)[label]
    metrics = eb._report_metrics(picks, active_weeks, season_weeks, reference)
    return {
        "label": label,
        "metrics": metrics,
        "picks": picks,
        "base": base,
        "r5": r5,
        "active_weeks": active_weeks,
        "season_weeks": season_weeks,
        "effective_matches": effective,
        "watch6": watch6,
    }


def _std15_header() -> str:
    return "| 方案 / 版本 | 注数 | 周均单数 | 各季出单占比 (23/24/25) | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日 | 2026-27 纯 unit |\n| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"


def _std15_row(label: str, m: dict) -> str:
    total = max(int(m["picks"]), 1)
    shares = " / ".join(f"{m['season_metrics'][s]['picks'] / total:.1%}" for s in eb.DEV_SEASONS)
    ref_u = float(m["reference_26_27"]["pure_unit"])
    return (
        f"| {label} | {m['picks']} | {m['weekly_picks']:.2f} | {shares} | {m['mcat_mix']} | "
        f"{m['unbeaten_rate']:.2f}% | {m['win_rate_no_push']:.2f}% | {m['pure_unit']:+.3f} | "
        f"{m['pure_unit_dd']:.3f} | {m['pnl_u']:+.3f} | {m['max_dd_u']:.3f} | {m['roi_pct']:+.2f}% | "
        f"{m['max_losing_streak']} | {m['max_losing_days']} | {ref_u:+.3f} |"
    )


def _analyze(old: pd.DataFrame, new: pd.DataFrame, scope: str) -> dict:
    old_keys, new_keys = _key(old), _key(new)
    old_set, new_set = set(old_keys), set(new_keys)
    common = old_set & new_set
    old_public = old.loc[old_keys.isin(common)].copy()
    new_public = new.loc[new_keys.isin(common)].copy()
    rows = []
    details = {}
    for label, score_col, gate in (
        ("J1_s008_seed42_old F0_eq6 + watchlist_6 + zpen_0.30 @ 1.80", "F0_eq6__z030", 1.80),
        ("canonical F0_eq6 + watchlist_6 + zpen_0.30 @ 1.80", "F0_eq6__z030", 1.80),
        ("J1_s008_seed42_old F0_eq6 + watchlist_6 + zpen_0.15 @ 1.82", "F0_eq6__z015", 1.82),
        ("canonical F0_eq6 + watchlist_6 + zpen_0.15 @ 1.82", "F0_eq6__z015", 1.82),
    ):
        source = "old" if label.startswith("J1_") else "canonical"
        frame = old if source == "old" else new
        reference = None
        scored = _metrics_row(label, frame, score_col, gate, reference)
        rows.append((label, scored["metrics"]))
        details[label] = scored

    cross_diffs = {}
    for z, gate, col in (("030", 1.80, "F0_eq6__z030"), ("015", 1.82, "F0_eq6__z015")):
        for subset_name, old_frame, new_frame in (("full", old, new), ("strict_common_key", old_public, new_public)):
            old_scored = _metrics_row("old", old_frame, col, gate, None)
            old_picks = old_scored["picks"]
            new_scored = _metrics_row("canonical", new_frame, col, gate, old_picks)
            cross_diffs[f"{subset_name}_z{z}"] = {
                "old": old_scored["metrics"], "canonical": new_scored["metrics"],
                "new_pick_slices": eb.slice_report(new_scored["picks"], new_scored["active_weeks"], new_scored["season_weeks"]),
                "new_season_drift": eb.season_drift(new_scored["r5"], new_scored["picks"], new_scored["season_weeks"]),
                "topk_vs_old": eb.topk_report(
                    new_scored["base"], ACTIVE,
                    [("canonical Top-K", col, new_scored["watch6"])], old_picks,
                    new_scored["active_weeks"], new_scored["season_weeks"],
                )[0],
            }

    shared = {
        "old_rows": int(len(old)), "canonical_rows": int(len(new)),
        "old_matches": int(old.match_id.nunique()), "canonical_matches": int(new.match_id.nunique()),
        "old_unique_keys": int(len(old_set)), "canonical_unique_keys": int(len(new_set)),
        "strict_common_keys": int(len(common)),
        "old_only_keys": int(len(old_set - new_set)), "canonical_only_keys": int(len(new_set - old_set)),
        "old_public_rows": int(len(old_public)), "canonical_public_rows": int(len(new_public)),
    }
    return {"scope": scope, "key_coverage": shared, "cross_diffs": cross_diffs}


def main() -> int:
    print("[0/4] 通过 EXP-V34 既有 eval_benchmark 同源重放器读原始与规范键 36 窗", flush=True)
    old, _ = northstar.replay_track_all_bases("live_j1", OLD_DIR, OLD_ARM, OLD_DS)
    new, _ = northstar.replay_track_all_bases("live_j1", NEW_DIR, NEW_ARM, NEW_DS)
    print(f"[1/4] 全样本重放完成：old={len(old):,} canonical={len(new):,}", flush=True)
    full = _analyze(old, new, "full")
    public = _analyze(old, new, "strict_common_key")
    payload = {
        "method": "scripts.eval_benchmark.py同源 36 窗重放；F0_eq6 + watchlist_6；固定阈值 1.80/zpen0.30 与 1.82/zpen0.15",
        "old_arm": str(OLD_DIR / OLD_ARM), "canonical_arm": str(NEW_DIR / NEW_ARM),
        "full": full, "strict_common_key": public,
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    lines = ["# J1 Stage-1 同源北极星对照", "", "口径：完整 36 窗 `J1_s008_seed42` 与 `J1_s008_seed42_canonical`；两边均用 `scripts/eval_benchmark.py` 同源 F0_eq6 重放、6 项观察名单、R5+、all_20、1u 平注。严格公共 key 为 `(match_id, market_key, side_tag, line)`。", ""]
    lines.append("## 全样本 15 列")
    lines.append("")
    lines.extend(_std15_header().splitlines())
    for z in ("030", "015"):
        d = full["cross_diffs"][f"full_z{z}"]
        lines.append(_std15_row(f"old F0 z{z}", d["old"]))
        lines.append(_std15_row(f"canonical F0 z{z}", d["canonical"]))
    lines.extend(["", "## 严格公共 key 15 列", ""])
    lines.extend(_std15_header().splitlines())
    for z in ("030", "015"):
        d = public["cross_diffs"][f"strict_common_key_z{z}"]
        lines.append(_std15_row(f"old F0 z{z}", d["old"]))
        lines.append(_std15_row(f"canonical F0 z{z}", d["canonical"]))
    lines.extend(["", "## 行键覆盖", "", "```json", json.dumps({"full": full["key_coverage"], "strict_common_key": public["key_coverage"]}, ensure_ascii=False, indent=2), "```", "", "## 相对原基准差异、等量 Top-K、分季与 9 切片", ""])
    for scope in (full, public):
        lines.append(f"### {scope['scope']}")
        for z in ("030", "015"):
            d = scope["cross_diffs"][f"{scope['scope']}_z{z}"]
            cm = d["canonical"]
            lines.append(f"- `zpen={int(z)/100:.2f}`：新增/移除红黑走 `{cm['diff_rbp']}`；严格等量 Top-K `{d['topk_vs_old']}`。")
            lines.append(f"- 分季出单率：{json.dumps(d['new_season_drift'], ensure_ascii=False)}")
            lines.append(f"- 9 切片：{json.dumps(d['new_pick_slices'], ensure_ascii=False)}")
        lines.append("")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[2/4] 全样本与公共 key 15 列、Top-K、分季和切片写入 {OUT_MD}", flush=True)
    print(f"[3/4] key 覆盖：{json.dumps(payload['full']['key_coverage'], ensure_ascii=False)}", flush=True)
    print("[4/4] 评估完成；未改排行榜、active.json、模型包或生产数据", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

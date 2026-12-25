"""核查 Batch 2 预热变化特征在冻结 Dev 3 季中的分布与时点风险。"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr

ROOT = Path(__file__).resolve().parents[1]
PACK_DIR = ROOT / "output/v4/kaggle_research_pack"
DIFF_PATH = ROOT / "artifacts/m3_history_memory_v1/warmup_feature_diff.json"
OUT_PATH = ROOT / "artifacts/m3_batch4_b06/b06_warmup_audit.json"
DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
FEATURE_FAMILIES = {
    "referee": ("ref_cards_bayes", "ref_cards_r5", "ref_home_bias_dir"),
    "pitch_ref_fouls": ("xg_edge_all", "ppda_edge", "field_tilt_edge", "box_touches_edge", "ref_fouls_bayes"),
    "coach": ("new_coach_w5_dir",),
    "live_state_adjustment": ("state_adj_event_edge", "ad_event_edge"),
}


def _finite_stats(values: pd.Series) -> dict:
    clean = pd.to_numeric(values, errors="coerce")
    finite = clean[np.isfinite(clean.to_numpy(dtype=np.float64, na_value=np.nan))]
    if finite.empty:
        return {"n": 0, "missing_rate": 1.0}
    q = finite.quantile([0.01, 0.1, 0.5, 0.9, 0.99])
    return {
        "n": int(len(finite)), "missing_rate": float(1.0 - len(finite) / len(values)),
        "mean": float(finite.mean()), "std": float(finite.std(ddof=0)),
        "p01": float(q.loc[0.01]), "p10": float(q.loc[0.1]), "p50": float(q.loc[0.5]),
        "p90": float(q.loc[0.9]), "p99": float(q.loc[0.99]),
    }


def _ic(feature: pd.Series, unit: pd.Series) -> dict:
    x = pd.to_numeric(feature, errors="coerce")
    y = pd.to_numeric(unit, errors="coerce")
    ok = np.isfinite(x.to_numpy(dtype=np.float64, na_value=np.nan)) & np.isfinite(y.to_numpy(dtype=np.float64, na_value=np.nan))
    if int(ok.sum()) < 3 or x[ok].nunique() < 2 or y[ok].nunique() < 2:
        return {"n": int(ok.sum()), "spearman_ic": None}
    return {"n": int(ok.sum()), "spearman_ic": float(spearmanr(x[ok], y[ok]).statistic)}


def main() -> None:
    warmup = json.loads(DIFF_PATH.read_text(encoding="utf-8-sig"))
    report = {
        "scope": {"dev_seasons": list(DEV_SEASONS), "excluded_seasons": ["2026-27"],
                  "source_diff": str(DIFF_PATH.relative_to(ROOT)),
                  "time_limit": "仅用 Dev 包中现存决策/报价/开球时间字段检查可见时点；无特征级来源时间戳时不能证明上游生成时点。"},
        "lanes": {},
    }
    for lane in ("big5_early", "big5_live"):
        frame = pd.read_parquet(PACK_DIR / f"{lane}_dev.parquet")
        frame["match_id"] = frame["match_id"].astype(np.int64)
        frame = frame.loc[frame["season"].isin(DEV_SEASONS)].copy()
        feature_report = {}
        for family, features in FEATURE_FAMILIES.items():
            family_out = {}
            for feature in features:
                if feature not in frame:
                    family_out[feature] = {"status": "missing_column"}
                    continue
                by_season = {}
                for season in DEV_SEASONS:
                    part = frame.loc[frame["season"] == season]
                    by_season[season] = {"distribution": _finite_stats(part[feature]), "unit_ic": _ic(part[feature], part["unit"])}
                shift = {}
                for older, newer in zip(DEV_SEASONS[:-1], DEV_SEASONS[1:]):
                    a = pd.to_numeric(frame.loc[frame.season == older, feature], errors="coerce").dropna().to_numpy(dtype=np.float64)
                    b = pd.to_numeric(frame.loc[frame.season == newer, feature], errors="coerce").dropna().to_numpy(dtype=np.float64)
                    shift[f"{older}_vs_{newer}"] = {"n_older": int(len(a)), "n_newer": int(len(b)),
                        "ks_statistic": float(ks_2samp(a, b).statistic) if len(a) and len(b) else None}
                warmup_feature = warmup["tracks"].get(lane, {}).get("features", {}).get(feature, {}).get("overall", {})
                family_out[feature] = {"by_season": by_season, "distribution_shift": shift,
                    "warmup_diff": {k: warmup_feature.get(k) for k in ("changed_rate", "missing_mask_changes", "mean_abs_diff", "max_abs_diff")}}
            feature_report[family] = family_out

        time_cols = [c for c in ("decision_as_of_utc", "quote_time", "cutoff_1900_utc", "kickoff_utc") if c in frame]
        time_audit = {"available_columns": time_cols, "checks": {}}
        parsed = {c: pd.to_datetime(frame[c], utc=True, errors="coerce") for c in time_cols}
        for a, b, key in (("decision_as_of_utc", "kickoff_utc", "decision_after_kickoff"),
                          ("quote_time", "kickoff_utc", "quote_after_kickoff"),
                          ("quote_time", "cutoff_1900_utc", "quote_after_1900_cutoff"),
                          ("decision_as_of_utc", "cutoff_1900_utc", "decision_after_1900_cutoff")):
            if a in parsed and b in parsed:
                valid = parsed[a].notna() & parsed[b].notna()
                late = valid & (parsed[a] > parsed[b])
                time_audit["checks"][key] = {"comparable_rows": int(valid.sum()), "late_rows": int(late.sum()),
                    "late_rate": float(late.sum() / valid.sum()) if valid.any() else None}
        time_audit["limitation"] = "未发现晚于可见截点的记录只能说明表内时间字段一致；referee/coach/Live 特征仍需上游来源时间戳证明生成时点。"
        report["lanes"][lane] = {"rows": int(len(frame)), "seasons": frame["season"].value_counts().sort_index().astype(int).to_dict(),
                                 "families": feature_report, "time_legality": time_audit}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8-sig")
    print(f"B06 预热审计完成：{OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

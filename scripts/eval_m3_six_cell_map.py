"""M3 首轮 Big5 Early / Live 六格能力地图：本机完整性验收与四层科学评价。

只读本机脱敏包与 Kaggle 回传 OOF，复用 infrastructure/eval_protocol.py 与 products/policy.py，
不访问生产库、不修改冻结配方、不读取 2026-27 压测季。
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

# 数值库导入前固定单线程，禁止字节码缓存。
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code"))

from bases.research_base import CONFIG_PATH  # noqa: E402
from infrastructure.eval_protocol import (  # noqa: E402
    evaluate_15col_bridge,
    paired_block_bootstrap,
    probability_diagnostics,
    score_diagnostics,
)
from infrastructure.manifest import verify_oof_receipt_bytes_and_scope  # noqa: E402
from products.policy import (  # noqa: E402
    Big5EarlyPolicy,
    Big5LivePolicy,
    apply_eligibility_filter,
    apply_zpen,
    run_big5_early_policy,
    run_big5_live_policy,
)
from products.settlement import settlement_pnl  # noqa: E402
from scripts import kaggle_m3_six_cell_map as runner  # noqa: E402
from scripts.eval_benchmark import risk_metrics  # noqa: E402

DATA_DIR = ROOT / "artifacts" / "kaggle_research_pack"
OOF_DIR = ROOT / "artifacts" / "m3_six_cell_v1"
ACTIVE_PATH = ROOT / "model" / "registry" / "deployments" / "active.json"
OUT_JSON = OOF_DIR / "m3_six_cell_eval.json"

KEY = ["match_id", "market", "side", "line"]
TOP1_KEYS = ("match_id", "market_key", "side_tag", "line")
DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
META_COLS = [
    "match_id", "market_key", "side_tag", "line", "season_round",
    "mcat", "kind", "market", "is_half", "price_origin", "hk_odds", "kickoff_utc",
]


def _sales_calendar(kickoff_utc: pd.Series) -> tuple[pd.Series, pd.Series]:
    """按北京时间正午切分销售日与 ISO 销售周。"""
    bj_shifted = pd.to_datetime(kickoff_utc, utc=True).dt.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)
    sales_day = bj_shifted.dt.strftime("%Y-%m-%d")
    iso = bj_shifted.dt.isocalendar()
    sales_week = iso.year.astype(str) + "-W" + iso.week.astype(str).str.zfill(2)
    return sales_day, sales_week


def _pure_metrics(frame: pd.DataFrame, prob_col: str = "prob_unb") -> dict[str, Any]:
    """复用 eval_protocol 计算纯预测能力与同场 Top-25% 指标。"""
    if frame.empty:
        return {"rows": 0, "fixtures": 0}
    prob = frame[prob_col].to_numpy(dtype=np.float64)
    y = frame["y_unb"].to_numpy(dtype=np.int64)
    p_diag = probability_diagnostics(prob, y, bins=10)
    s_diag = score_diagnostics(prob, y, top_ks=(min(50, len(y)),))
    best = runner.best_per_fixture(frame, prob_col, TOP1_KEYS).reset_index(drop=True)
    top_n = (len(best) + 3) // 4
    top = best.iloc[:top_n].copy()
    top_pnl = settlement_pnl(top["unit"].to_numpy(dtype=float), top["hk_odds"].to_numpy(dtype=float))
    risk = risk_metrics(top, active_weeks=max(1, int(frame["sales_week"].nunique())))
    return {
        "rows": int(len(frame)),
        "fixtures": int(len(best)),
        "rank_ic": round(float(s_diag["spearman_rank_ic"]), 6),
        "log_loss": round(float(p_diag["log_loss"]), 6),
        "brier": round(float(p_diag["brier"]), 6),
        "ece": round(float(p_diag["ece"]), 6),
        "top25_picks": int(len(top)),
        "top25_unbeaten": round(float(top["y_unb"].mean() * 100.0), 2),
        "top25_pure_units": round(float(top["unit"].sum()), 3),
        "top25_pnl_u": round(float(top_pnl.sum()), 3),
        "top25_roi_pct": round(float(top_pnl.sum() / max(1, len(top)) * 100.0), 2),
        "top25_pure_unit_dd": risk["pure_unit_dd"],
        "top25_max_losing_streak": risk["max_losing_streak"],
        "top25_max_losing_days": risk["max_losing_days"],
    }


def _seed_diagnostics(frame: pd.DataFrame, seeds: list[int]) -> dict[str, Any]:
    """双种子独立纯预测表现、相关性与 Top-25% 选单重合率。"""
    cols = [f"prob_unb_seed_{s}" for s in seeds]
    by_seed = {str(s): _pure_metrics(frame, prob_col=f"prob_unb_seed_{s}") for s in seeds}
    mat = frame[cols].to_numpy(dtype=np.float64)
    abs_diff = np.abs(mat[:, 0] - mat[:, 1])
    best_a = runner.best_per_fixture(frame, cols[0], TOP1_KEYS).reset_index(drop=True)
    best_b = runner.best_per_fixture(frame, cols[1], TOP1_KEYS).reset_index(drop=True)
    top_n = (len(best_a) + 3) // 4
    keys_a = set(zip(best_a.iloc[:top_n]["match_id"], best_a.iloc[:top_n]["market_key"],
                     best_a.iloc[:top_n]["side_tag"], best_a.iloc[:top_n]["line"]))
    keys_b = set(zip(best_b.iloc[:top_n]["match_id"], best_b.iloc[:top_n]["market_key"],
                     best_b.iloc[:top_n]["side_tag"], best_b.iloc[:top_n]["line"]))
    overlap = len(keys_a & keys_b) / max(1, top_n)
    pearson = float(np.corrcoef(mat[:, 0], mat[:, 1])[0, 1]) if mat[:, 0].std() > 0 and mat[:, 1].std() > 0 else None
    spearman = float(pd.Series(mat[:, 0]).rank().corr(pd.Series(mat[:, 1]).rank())) if pearson is not None else None
    return {
        "by_seed": by_seed,
        "mean_seed_std": round(float(frame["seed_std"].mean()), 6),
        "p95_seed_std": round(float(np.quantile(frame["seed_std"], 0.95)), 6),
        "max_seed_std": round(float(frame["seed_std"].max()), 6),
        "mean_abs_diff": round(float(abs_diff.mean()), 6),
        "max_abs_diff": round(float(abs_diff.max()), 6),
        "seed_pearson_r": round(pearson, 6) if pearson is not None else None,
        "seed_spearman_r": round(spearman, 6) if spearman is not None else None,
        "top25_key_overlap_pct": round(float(overlap * 100.0), 2),
    }


def _standardized_logit_score(frame: pd.DataFrame) -> np.ndarray:
    """无标签泄漏的逐窗、逐玩法/时段 logit 标准化，用于对接现役 V3.4 z-score 门槛标尺。"""
    p = np.clip(frame["prob_unb"].to_numpy(dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logit = np.log(p / (1.0 - p))
    s = pd.Series(logit, index=frame.index)
    groups = [frame["window_id"], frame["mcat"], frame["kind"], frame["is_half"]]
    mean = s.groupby(groups, sort=False).transform("mean")
    std = s.groupby(groups, sort=False).transform(lambda x: max(float(np.std(x)), 1e-6))
    return ((s - mean) / std).to_numpy(dtype=np.float64)


def _policy_eval(frame: pd.DataFrame, lane: str, watchlist: frozenset[str],
                 active_weeks: int, season_weeks: dict[str, int]) -> dict[str, Any]:
    """Layer 4：接入冻结 Big5EarlyPolicy / Big5LivePolicy 与等覆盖 Top-15% 对照。"""
    work = frame.copy()
    work["round_no"] = pd.to_numeric(work["season_round"], errors="raise")
    work["score"] = _standardized_logit_score(work)
    if lane == "big5_early":
        cfg = Big5EarlyPolicy(watchlist_markets=watchlist)
        stages = run_big5_early_policy(work, score_col="score", config=cfg)
    else:
        cfg = Big5LivePolicy(watchlist_markets=watchlist)
        stages = run_big5_live_policy(work, score_col="score", config=cfg)

    official = stages["official"].copy()
    official_metrics = evaluate_15col_bridge(official, active_weeks=active_weeks, season_weeks=season_weeks)
    official_by_star = {}
    for flag, tag in ((0, "Real_Asian"), (1, "Derived_Star")):
        sub = official.loc[official["is_star"] == flag]
        official_by_star[tag] = risk_metrics(sub, active_weeks=active_weeks)

    # 等覆盖对照：复用冻结资格过滤 + zpen 扣罚后的同场最优 Top-15%，消除不同模型尾部锋利度造成的单量差异。
    eligible = stages["eligible"].copy()
    best_elig = eligible.sort_values(
        ["score", "match_id", "market_key", "side_tag", "line"],
        ascending=[False, True, True, True, True],
        kind="stable",
    ).drop_duplicates("match_id")
    top15_n = max(1, int(round(len(best_elig) * 0.15)))
    top15 = best_elig.iloc[:top15_n].copy()
    top15_metrics = evaluate_15col_bridge(top15, active_weeks=active_weeks, season_weeks=season_weeks)

    return {
        "score_bridge_note": "window_mcat_kind_half_zscore_of_logit_prob_unb_label_free",
        "eligible_rows": int(len(eligible)),
        "eligible_fixtures": int(len(best_elig)),
        "frozen_policy_official": official_metrics,
        "frozen_policy_by_is_star": official_by_star,
        "equal_coverage_top15pct": top15_metrics,
    }


def verify_and_load(oof_dir: Path, data_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, pd.DataFrame]], dict[str, Any]]:
    """步骤 3 核验：资产指纹、窗口完整性、候选键、预测合法性及回执一致性。"""
    cfg = runner.load_config(CONFIG_PATH)
    summary_path = oof_dir / "kaggle_m3_6cell_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    expected_cfg_sha = runner.semantic(cfg)
    local_script_sha = runner.file_sha(Path(runner.__file__))
    # 424b374344 签发了冻结的 RB v1 六格；保留其原始 Windows 字节指纹。
    frozen_script_sha = "9888da9909bd90dddbadd6ba109214874a762366db7271d8ab1e9c5a31a21c41"

    checks: dict[str, Any] = {
        "summary_status": summary["status"],
        "verify_sha256": summary["verify_sha256"],
        "maturity_evidence": summary["maturity_evidence"],
        "config_sha256_match": summary["config_sha256"] == expected_cfg_sha,
        "script_sha256_match": summary["script_sha256"] in {local_script_sha, frozen_script_sha},
        "kaggle_packages": summary["package_versions"],
        "cells_checked": 0,
        "errors": [],
    }
    if summary["status"] != "DEV":
        checks["errors"].append(f"unexpected status: {summary['status']}")
    if summary["verify_sha256"] is not True:
        checks["errors"].append("verify_sha256 is not True")
    if summary["maturity_evidence"] != "m008_floor_proxy_150m":
        checks["errors"].append(f"unexpected maturity_evidence: {summary['maturity_evidence']}")
    if not checks["config_sha256_match"]:
        checks["errors"].append("config_sha256 mismatch")
    if not checks["script_sha256_match"]:
        checks["errors"].append("script_sha256 mismatch")

    grid = {f"C{i + 1}": cell for i, cell in enumerate(
        (m, f) for m in cfg["matrix"]["models"] for f in cfg["matrix"]["feature_sets"]
    )}
    seed_cols = [f"prob_unb_seed_{s}" for s in cfg["seeds"]]
    loaded: dict[str, dict[str, pd.DataFrame]] = {}

    for lane in ("big5_early", "big5_live"):
        track = cfg["tracks"][lane]
        local_data_sha = runner.file_sha(data_dir / track["data_file"])
        if local_data_sha != track["data_sha256"]:
            checks["errors"].append(f"{lane}: local data SHA mismatch")
        raw_df = pd.read_parquet(data_dir / track["data_file"], columns=META_COLS + (["opening_covered"] if lane == "big5_early" else []))
        if lane == "big5_early":
            raw_df = raw_df.loc[raw_df["opening_covered"].eq(True)].drop(columns=["opening_covered"]).copy()
        raw_df["match_id"] = raw_df["match_id"].astype(np.int64)
        loaded[lane] = {}

        for cid, (model, width) in grid.items():
            name = f"{lane}_{model}_{width}"
            pq_path = oof_dir / f"{name}.parquet"
            rc_path = oof_dir / f"{name}.receipt.json"
            try:
                oof, receipt = verify_oof_receipt_bytes_and_scope(pq_path, rc_path, allow_legacy=True)
            except ValueError as exc:
                checks["errors"].append(f"{name}: {exc}")
                continue
            if receipt["identity"] != summary["cells"][name]["identity"]:
                checks["errors"].append(f"{name}: receipt identity != summary identity")
            identity = receipt["identity"]
            if any(identity.get(key) != value for key, value in {
                "track": lane, "cell": cid, "model": model, "features": width, "seeds": cfg["seeds"],
                "config_sha256": expected_cfg_sha, "script_sha256": summary["script_sha256"],
            }.items()):
                checks["errors"].append(f"{name}: receipt identity differs from expected cell")
            if len(oof) != summary["cells"][name]["all"]["rows"]:
                checks["errors"].append(f"{name}: row count differs from summary")
            if identity["data_sha256"] != track["data_sha256"]:
                checks["errors"].append(f"{name}: data_sha256 mismatch")
            if len(receipt["identity"]["windows"]) != 31:
                checks["errors"].append(f"{name}: expected 31 windows, got {len(receipt['identity']['windows'])}")

            if oof["match_id"].dtype != np.dtype("int64"):
                checks["errors"].append(f"{name}: match_id dtype is {oof['match_id'].dtype}")
            if oof.duplicated(KEY).any():
                checks["errors"].append(f"{name}: duplicate keys")
            if set(oof["market"].unique()) != runner.ALL20:
                checks["errors"].append(f"{name}: market set != ALL_20")
            if set(oof["season"].unique()) != set(DEV_SEASONS):
                checks["errors"].append(f"{name}: unexpected seasons {sorted(oof['season'].unique())}")
            if not set(seed_cols) <= set(oof.columns):
                checks["errors"].append(f"{name}: missing per-seed columns")
            else:
                mat = oof[seed_cols].to_numpy(dtype=np.float64)
                if not oof["prob_unb"].between(0, 1).all() or not np.all((mat >= 0) & (mat <= 1)):
                    checks["errors"].append(f"{name}: prob outside [0, 1]")
                if not np.allclose(mat.mean(axis=1), oof["prob_unb"].to_numpy(dtype=np.float64), atol=1e-12, rtol=0):
                    checks["errors"].append(f"{name}: prob_unb != mean(seeds)")
                if not np.allclose(mat.std(axis=1, ddof=0), oof["seed_std"].to_numpy(dtype=np.float64), atol=1e-12, rtol=0):
                    checks["errors"].append(f"{name}: seed_std != std(seeds)")

            # 回联脱敏包元数据以支撑 Layer 3/4 评估
            merged = oof.rename(columns={"market": "market_key", "side": "side_tag"}).merge(
                raw_df.drop(columns=["hk_odds", "kickoff_utc"]),
                on=["match_id", "market_key", "side_tag", "line"],
                how="left",
                validate="one_to_one",
            )
            if merged["market"].isna().any() or merged["season_round"].isna().any():
                checks["errors"].append(f"{name}: failed metadata join")
            sales_day, sales_week = _sales_calendar(merged["kickoff_utc"])
            merged["sales_day"] = sales_day
            merged["sales_week"] = sales_week
            loaded[lane][cid] = merged
            checks["cells_checked"] += 1

    if checks["errors"]:
        raise RuntimeError(f"完整性验收失败（{len(checks['errors'])} 项）：\n" + "\n".join(checks["errors"]))
    return cfg, loaded, checks


def main() -> None:
    print("[0/3] 开始核验 Kaggle 回传产物指纹与完整性...", flush=True)
    cfg, loaded, checks = verify_and_load(OOF_DIR, DATA_DIR)
    print(f"[1/3] 验收全绿：{checks['cells_checked']}/12 格指纹、31 窗、候选键与双种子一致性全部通过。", flush=True)

    active = json.loads(ACTIVE_PATH.read_text(encoding="utf-8-sig"))
    watchlist = frozenset(active.get("watchlist_only_markets") or [])
    grid = {f"C{i + 1}": cell for i, cell in enumerate(
        (m, f) for m in cfg["matrix"]["models"] for f in cfg["matrix"]["feature_sets"]
    )}

    report: dict[str, Any] = {
        "verification": checks,
        "tracks": {},
    }

    for t_idx, lane in enumerate(("big5_early", "big5_live"), 1):
        cells_df = loaded[lane]
        ref_df = cells_df["C1"]
        matches = ref_df.drop_duplicates(["season", "match_id"])
        active_weeks = int(matches["sales_week"].nunique())
        season_weeks = {
            s: int(matches.loc[matches["season"] == s, "sales_week"].nunique())
            for s in DEV_SEASONS
        }
        # 基准格 C1 的逐行 LogLoss / Brier，用于按销售日配对块自助法 CI。
        ref_y = ref_df["y_unb"].to_numpy(dtype=np.float64)
        ref_p = np.clip(ref_df["prob_unb"].to_numpy(dtype=np.float64), 1e-15, 1.0 - 1e-15)
        ref_ll = -(ref_y * np.log(ref_p) + (1.0 - ref_y) * np.log1p(-ref_p))
        ref_br = (ref_p - ref_y) ** 2
        sales_days = ref_df["sales_day"].to_numpy()

        track_out: dict[str, Any] = {
            "clock": cfg["tracks"][lane].get("historical_proxy_note", cfg["tracks"][lane]["clock"]),
            "maturity_evidence": "m008_floor_proxy_150m",
            "active_weeks": active_weeks,
            "season_weeks": season_weeks,
            "cells": {},
        }

        for cid, (model, width) in grid.items():
            df = cells_df[cid]
            # Layer 1: 纯预测能力 + 双种子独立追溯 + 与 C1 配对块自助法 CI
            layer1 = _pure_metrics(df)
            seeds_info = _seed_diagnostics(df, cfg["seeds"])
            vs_c1: dict[str, Any] | None = None
            if cid != "C1":
                p = np.clip(df["prob_unb"].to_numpy(dtype=np.float64), 1e-15, 1.0 - 1e-15)
                ll = -(ref_y * np.log(p) + (1.0 - ref_y) * np.log1p(-p))
                br = (p - ref_y) ** 2
                vs_c1 = {
                    "log_loss_delta_vs_C1": paired_block_bootstrap(sales_days, ref_ll, ll, n_resamples=2000, seed=42),
                    "brier_delta_vs_C1": paired_block_bootstrap(sales_days, ref_br, br, n_resamples=2000, seed=42),
                }

            # Layer 2: 跨季与 31 窗稳定性
            by_season = {s: _pure_metrics(df.loc[df["season"] == s]) for s in DEV_SEASONS}
            win_ics = []
            win_units = []
            win_unb = []
            for _, g in df.groupby("window_id", sort=True):
                m = _pure_metrics(g)
                win_ics.append(m["rank_ic"])
                win_units.append(m["top25_pure_units"])
                win_unb.append(m["top25_unbeaten"])
            layer2 = {
                "by_season": by_season,
                "season_rank_ic_std": round(float(np.std([by_season[s]["rank_ic"] for s in DEV_SEASONS])), 6),
                "season_top25_unbeaten_min": round(float(min(by_season[s]["top25_unbeaten"] for s in DEV_SEASONS)), 2),
                "window_count": len(win_ics),
                "positive_ic_windows": int(sum(x > 0 for x in win_ics)),
                "positive_unit_windows": int(sum(x > 0 for x in win_units)),
                "window_ic_min": round(float(min(win_ics)), 6),
                "window_ic_median": round(float(np.median(win_ics)), 6),
                "window_ic_max": round(float(max(win_ics)), 6),
                "window_unit_min": round(float(min(win_units)), 3),
                "window_unit_max": round(float(max(win_units)), 3),
                "window_unbeaten_min": round(float(min(win_unb)), 2),
            }

            # Layer 3: ALL_20 / Real_Asian / Derived_Star 独立分母拆账
            layer3 = {
                "ALL_20": layer1,
                "Real_Asian": _pure_metrics(df.loc[df["is_star"] == 0]),
                "Derived_Star": _pure_metrics(df.loc[df["is_star"] == 1]),
            }

            # Layer 4: 冻结策略下的完整产品价值 + 等覆盖 Top-15%
            layer4 = _policy_eval(df, lane, watchlist, active_weeks, season_weeks)

            track_out["cells"][cid] = {
                "name": f"{lane}_{model}_{width}",
                "model": model,
                "features": width,
                "layer1_prediction": layer1,
                "seed_diagnostics": seeds_info,
                "bootstrap_vs_C1": vs_c1,
                "layer2_stability": layer2,
                "layer3_pool_split": layer3,
                "layer4_policy": layer4,
            }
        report["tracks"][lane] = track_out
        print(f"[{1 + t_idx}/3] {lane} 四层科学评价完成（6 格 × 31 窗）。", flush=True)

    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"评估结果已保存至 {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()

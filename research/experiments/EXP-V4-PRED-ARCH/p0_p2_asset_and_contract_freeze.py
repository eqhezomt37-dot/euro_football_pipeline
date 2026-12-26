r"""V4-PREDICTIVE-ARCHITECTURE P0–P2 只读资产清算、输入公平性核查与 6 代表窗冻结脚本。

严格只读，0 新增预测模型拟合，严禁触碰 2026-27 暴露季。
运行方式（无 sys.path.insert）：
  Set-Location D:\euro_football_pipeline_v34_h2h
  $env:PYTHONPATH='D:\euro_football_pipeline_v34_h2h;D:\euro_football_pipeline_v34_h2h\code'
  python -B -u research/experiments/EXP-V4-PRED-ARCH/p0_p2_asset_and_contract_freeze.py
"""
from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ctypes
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

from products.settlement import five_state_geometry
from scripts import kaggle_m3_six_cell_map as rb_base

ROOT = Path(__file__).resolve().parents[3]
MAIN = Path(r"D:\euro_football_pipeline")
OUT = ROOT / "artifacts" / "m4_pred_arch" / "p0_p2"
RECEIPTS = ROOT / "research" / "experiments" / "EXP-V4-PRED-ARCH" / "receipts"

DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
EARLY_UNKNOWN_6 = (
    "fifa_callups_dir",
    "fifa_starters_dir",
    "fifa_longhaul_dir",
    "fifa_mins_dir",
    "new_coach_w5_dir",
    "continuity_w_dir",
)
KEY_COLS = ["match_id", "market_key", "side_tag", "line"]


def set_below_normal() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        except Exception:
            pass


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_yaml_cfg() -> dict:
    return yaml.safe_load((ROOT / "configs" / "research_base_v1.yaml").read_text(encoding="utf-8"))


def find_source_file_by_sha(target_sha: str, candidates: list[Path]) -> str | None:
    for p in candidates:
        if p.is_file() and file_sha256(p) == target_sha:
            return str(p)
    return None


def audit_p0_3_reusable_assets() -> dict:
    """P0.3 清查本机可复用特征底表、31 窗 OOF、逐窗签名与逐 seed 复用资格。"""
    t20_receipt_path = MAIN / "artifacts/m3_final_val/local_t20_lgbm/big5_live_B04_B_5state_init_score.receipt.json"
    t20_oof_path = MAIN / "artifacts/m3_final_val/local_t20_lgbm/big5_live_B04_B_5state_init_score.parquet"
    t20_win_oof_path = MAIN / "artifacts/m3_final_val/local_t20_lgbm/big5_live_B04_B_5state_init_score.windows/2023-24_2023-08/oof.parquet"
    t20_win_receipt_path = MAIN / "artifacts/m3_final_val/local_t20_lgbm/big5_live_B04_B_5state_init_score.windows/2023-24_2023-08/receipt.json"
    early_oof_path = MAIN / "artifacts/m3_batch4_v1/big5_early_B04_B_5state_init_score.parquet"
    if not early_oof_path.exists():
        # 搜索 m3_batch4_v1 中 B04_B Early OOF
        found = list((MAIN / "artifacts/m3_batch4_v1").rglob("*early*B04_B*.parquet"))
        early_oof_path = found[0] if found else early_oof_path

    # 扫描本地可能存放 big5_live_dev_clean / big5_early_dev_clean / strict t20 的目录
    search_files = [
        MAIN / "artifacts/m3_d0_clean/rb_v1_clean/big5_early_dev_clean.parquet",
        MAIN / "artifacts/m3_d0_clean/rb_v1_clean/big5_live_dev_clean.parquet",
        MAIN / "artifacts/m3_t2_poc/live_t20_strict_rebuilt_4season.parquet",
        MAIN / "output/v4/kaggle_research_pack/big5_early_dev.parquet",
        MAIN / "output/v4/kaggle_research_pack/big5_live_dev.parquet",
        MAIN / "model/artifacts/datasets/big5_v32_early1900_dataset.parquet",
        MAIN / "model/artifacts/datasets/big5_v32_live_t20_dataset.parquet",
        MAIN / "model/artifacts/datasets/big5_v32_live_t20_train_clean.parquet",
        MAIN / "model/artifacts/datasets/big5_v32_dataset.parquet",
    ]
    # 补充搜索 artifacts 下带 clean/t20/dev 的 parquet
    for sub in ("m3_final_val", "m3_t2_poc", "m3_d0_clean", "m3_final_conv"):
        d = MAIN / "artifacts" / sub
        if d.exists():
            for p in d.rglob("*.parquet"):
                if "windows" not in p.parts and p not in search_files:
                    search_files.append(p)

    inventory = []
    sha_map = {}
    for p in search_files:
        if not p.is_file():
            continue
        sh = file_sha256(p)
        sha_map[sh] = str(p)
        cols = pd.read_parquet(p, columns=[]).columns.tolist()
        # 只读一列获取行数避免大内存开销
        first_col = pd.read_parquet(p).shape
        inventory.append({
            "path": str(p),
            "bytes": p.stat().st_size,
            "rows": int(first_col[0]),
            "cols": int(first_col[1]),
            "sha256": sh,
        })

    # 检查 Live T-20 B04_B OOF 是否包含单 seed=42 列
    t20_receipt = json.loads(t20_receipt_path.read_text(encoding="utf-8-sig")) if t20_receipt_path.exists() else {}
    t20_win_cols = list(pd.read_parquet(t20_win_oof_path).columns) if t20_win_oof_path.exists() else []
    t20_win_receipt = json.loads(t20_win_receipt_path.read_text(encoding="utf-8-sig")) if t20_win_receipt_path.exists() else {}
    t20_has_seed42 = any("seed" in c.lower() or "42" in c for c in t20_win_cols)

    target_live_sha = t20_receipt.get("identity", {}).get("data_sha256", "")
    matched_live_source = sha_map.get(target_live_sha)

    # 额外检查其他目录是否有匹配 target_live_sha 的文件
    if matched_live_source is None and target_live_sha:
        for base_dir in (MAIN / "output/v4", MAIN / "artifacts"):
            if not base_dir.exists():
                continue
            for p in base_dir.rglob("*.parquet"):
                if "windows" in p.parts or p.stat().st_size < 10_000_000:
                    continue
                if str(p) in {x["path"] for x in inventory}:
                    continue
                sh = file_sha256(p)
                if sh == target_live_sha:
                    matched_live_source = str(p)
                    inventory.append({
                        "path": str(p),
                        "bytes": p.stat().st_size,
                        "rows": int(len(pd.read_parquet(p, columns=["match_id"]))),
                        "cols": int(len(pd.read_parquet(p).columns)),
                        "sha256": sh,
                    })
                    break

    # 检查 m3_final_conv/track_a_6win_oof.parquet 的列与窗
    track_a_info = {}
    p_ta = MAIN / "artifacts/m3_final_conv/track_a_6win_oof.parquet"
    if p_ta.exists():
        ta = pd.read_parquet(p_ta)
        track_a_info = {
            "path": str(p_ta),
            "rows": int(len(ta)),
            "cols": list(ta.columns),
            "windows": sorted(ta["window_id"].dropna().unique().tolist()) if "window_id" in ta.columns else [],
        }

    return {
        "inventory": inventory,
        "live_t20_b04b_receipt_sha": target_live_sha,
        "live_t20_b04b_matched_source_file": matched_live_source,
        "live_t20_b04b_seeds": t20_receipt.get("identity", {}).get("seeds", []),
        "live_t20_b04b_win_oof_cols": t20_win_cols,
        "live_t20_b04b_has_per_seed_42": t20_has_seed42,
        "live_t20_b04b_single_seed_reusable": bool(t20_has_seed42 and matched_live_source),
        "live_t20_b04b_win_receipt_keys": list(t20_win_receipt.keys()),
        "early_b04b_oof_exists": early_oof_path.is_file(),
        "early_37f_reusable_from_43f": False,
        "track_a_6win_info": track_a_info,
    }


def _normalize_market_key(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["match_id"] = pd.to_numeric(x["match_id"], errors="raise").to_numpy(dtype=np.int64)
    if "market_key" not in x.columns and "market" in x.columns:
        x["market_key"] = x["market"]
    if "side_tag" not in x.columns and "side" in x.columns:
        x["side_tag"] = x["side"]
    x["line_r4"] = np.round(pd.to_numeric(x["line"], errors="coerce").to_numpy(dtype=float), 4)
    return x


def check_dual_pairing(df: pd.DataFrame, label: str) -> dict:
    """检查同场同盘双边配对完整度、孤立单边与五态合法掩码。"""
    x = _normalize_market_key(df)
    x = x.loc[x["season"].isin(DEV_SEASONS)].copy()
    if "kind" in x.columns:
        is_hcap = x["kind"].isin(["hcap", "handicap"])
    else:
        is_hcap = x["market_key"].astype(str).str.contains("asian|handicap", case=False, na=False)
    signed_line = np.where(is_hcap & x["side_tag"].eq("away"), -x["line_r4"], x["line_r4"])
    x["_signed_line"] = np.round(signed_line, 4)
    gcols = ["match_id", "market_key", "_signed_line"]
    cnt = x.groupby(gcols, sort=False)["side_tag"].transform("count")
    nunique_side = x.groupby(gcols, sort=False)["side_tag"].transform("nunique")

    # 合法五态掩码检查
    tmp_geo = pd.DataFrame({
        "kind": x["kind"] if "kind" in x.columns else np.where(is_hcap, "hcap", "total"),
        "side": x["side_tag"],
        "line": pd.to_numeric(x["line"], errors="coerce"),
        "is_star": x["is_star"] if "is_star" in x.columns else 0,
    })
    _, _, legal_mask = five_state_geometry(tmp_geo)
    # 校验 pair_id 是否一一对应
    pair_id_exact_2 = None
    if "pair_id" in x.columns:
        pc = x.groupby(["match_id", "pair_id"], sort=False).size()
        pair_id_exact_2 = {
            "total_pairs": int(len(pc)),
            "count_eq_2": int((pc == 2).sum()),
            "count_eq_1_single_sided": int((pc == 1).sum()),
            "count_gt_2_ambiguous": int((pc > 2).sum()),
        }
    return {
        "label": label,
        "dev_rows": int(len(x)),
        "dev_matches": int(x["match_id"].nunique()),
        "paired_rows_exact_2": int(((cnt == 2) & (nunique_side == 2)).sum()),
        "paired_row_rate": float(((cnt == 2) & (nunique_side == 2)).mean()) if len(x) else 0.0,
        "single_sided_rows": int((cnt == 1).sum()),
        "ambiguous_gt2_rows": int((cnt > 2).sum()),
        "same_side_dup_rows": int(((cnt >= 2) & (nunique_side == 1)).sum()),
        "legal_mask_zero_rows": int((legal_mask == 0).sum()),
        "pair_id_check": pair_id_exact_2,
    }


def audit_p1_4_input_fairness(cfg: dict, live_t20_source: str | None) -> tuple[dict, pd.DataFrame]:
    """P1.4 逐列核对 V4 干净开发包与 V3.2/V3.4 现役底表的列名、dtype、缺失/无穷与实值差异。"""
    early_43 = list(cfg["tracks"]["big5_early"]["full_features"])
    early_37 = [c for c in early_43 if c not in EARLY_UNKNOWN_6]
    live_54 = list(cfg["tracks"]["big5_live"]["full_features"])
    assert len(early_43) == 43 and len(early_37) == 37 and len(live_54) == 54

    v4_early_path = MAIN / "artifacts/m3_d0_clean/rb_v1_clean/big5_early_dev_clean.parquet"
    v34_early_path = MAIN / "model/artifacts/datasets/big5_v32_early1900_dataset.parquet"
    v4_live_t20_path = Path(live_t20_source) if live_t20_source else (MAIN / "artifacts/m3_t2_poc/live_t20_strict_rebuilt_4season.parquet")
    v34_live_j1_path = MAIN / "model/artifacts/datasets/big5_v32_dataset.parquet"
    v34_live_t20_path = MAIN / "model/artifacts/datasets/big5_v32_live_t20_train_clean.parquet"

    comparisons = [
        ("Early_37F_V4clean_vs_V32early1900", v4_early_path, v34_early_path, early_37),
        ("Live_54F_V4T20_vs_V32LiveT20clean", v4_live_t20_path, v34_live_t20_path, live_54),
        ("Live_54F_V4T20_vs_V32LiveJ1", v4_live_t20_path, v34_live_j1_path, live_54),
    ]

    summary = {"tracks": {}, "pairing": {}}
    col_rows = []

    # 先通过官方 prepare() 严格筛出 Early (opening_covered=True) 与 Live T-20 有效机会池（100% 与 B04_B 同池！）
    e_v4_raw = pd.read_parquet(v4_early_path)
    l_v4_raw = pd.read_parquet(v4_live_t20_path)
    e_v4 = rb_base.prepare(e_v4_raw, "big5_early", cfg, allow_m008_floor_proxy=True)
    l_v4 = rb_base.prepare(l_v4_raw, "big5_live", cfg, allow_m008_floor_proxy=True)
    summary["pairing"]["v4_early_clean_eligible"] = check_dual_pairing(e_v4, "v4_early_clean_eligible")
    summary["pairing"]["v4_live_t20_eligible"] = check_dual_pairing(l_v4, "v4_live_t20_eligible")
    summary["raw_vs_eligible"] = {
        "v4_early_raw_rows": int(len(e_v4_raw)),
        "v4_early_eligible_rows": int(len(e_v4)),
        "v4_early_filtered_out_rows": int(len(e_v4_raw) - len(e_v4)),
        "v4_live_raw_rows": int(len(l_v4_raw)),
        "v4_live_eligible_rows": int(len(l_v4)),
    }

    # 检查 Early 37F 与 Live 54F 在 V4 研究基座有效池中的 dtype / NaN / Inf
    for tag, df_v4, feat_cols in (("v4_early_37f", e_v4, early_37), ("v4_live_54f", l_v4, live_54)):
        dev = df_v4.loc[df_v4["season"].isin(DEV_SEASONS)]
        missing_cols = [c for c in feat_cols if c not in dev.columns]
        nan_counts = {c: int(dev[c].isna().sum()) for c in feat_cols if c in dev.columns and dev[c].isna().any()}
        inf_counts = {c: int(np.isinf(pd.to_numeric(dev[c], errors="coerce").to_numpy(dtype=float)).sum()) for c in feat_cols if c in dev.columns}
        inf_nonzero = {k: v for k, v in inf_counts.items() if v > 0}
        seasons_all = sorted(df_v4["season"].dropna().unique().tolist())
        summary["tracks"][tag] = {
            "source_path": str(v4_early_path if tag == "v4_early_37f" else v4_live_t20_path),
            "all_seasons_in_eligible": seasons_all,
            "contains_2026_27": "2026-27" in seasons_all,
            "dev_rows": int(len(dev)),
            "dev_matches": int(dev["match_id"].nunique()),
            "feature_count": len(feat_cols),
            "missing_feature_cols": missing_cols,
            "cols_with_nan_count": len(nan_counts),
            "cols_with_nan_top": dict(sorted(nan_counts.items(), key=lambda kv: -kv[1])[:12]),
            "cols_with_inf": inf_nonzero,
        }

    # 双侧逐列实值比对（左表统一用 prepare 后的 V4 合法有效池，右表过滤同 Dev 赛季与有效 line）
    left_prepared = {
        str(v4_early_path): e_v4,
        str(v4_live_t20_path): l_v4,
    }
    for cname, lp, rp, feats in comparisons:
        if not lp.is_file() or not rp.is_file():
            summary["tracks"][cname] = {"status": "BLOCKED_MISSING_FILE", "left": str(lp), "right": str(rp)}
            continue
        ld = _normalize_market_key(left_prepared[str(lp)])
        rd = _normalize_market_key(pd.read_parquet(rp))
        ld = ld.loc[ld["season"].isin(DEV_SEASONS)].copy()
        rd = rd.loc[rd["season"].isin(DEV_SEASONS) & rd["line_r4"].notna()].copy()
        kcols = ["match_id", "market_key", "side_tag", "line_r4"]
        l_idx = pd.MultiIndex.from_frame(ld[kcols])
        r_idx = pd.MultiIndex.from_frame(rd[kcols])
        common_idx = l_idx.intersection(r_idx)
        # 去重后对齐比较
        l_sub = ld.drop_duplicates(kcols).set_index(kcols).loc[common_idx]
        r_sub = rd.drop_duplicates(kcols).set_index(kcols).loc[common_idx]

        n_exact = 0
        n_diff = 0
        n_missing_in_right = 0
        for col in feats:
            if col not in l_sub.columns or col not in r_sub.columns:
                n_missing_in_right += 1
                col_rows.append({
                    "comparison": cname, "feature": col, "status": "MISSING_COL",
                    "left_dtype": str(l_sub[col].dtype) if col in l_sub.columns else "",
                    "right_dtype": str(r_sub[col].dtype) if col in r_sub.columns else "",
                    "n_common": int(len(common_idx)),
                })
                continue
            a = pd.to_numeric(l_sub[col], errors="coerce").to_numpy(dtype=float)
            b = pd.to_numeric(r_sub[col], errors="coerce").to_numpy(dtype=float)
            nan_a = np.isnan(a); nan_b = np.isnan(b)
            both_fin = (~nan_a) & (~nan_b)
            abs_diff = np.abs(a[both_fin] - b[both_fin]) if both_fin.any() else np.array([0.0])
            nan_mismatch = float((nan_a != nan_b).mean())
            max_diff = float(abs_diff.max()) if len(abs_diff) else 0.0
            mean_diff = float(abs_diff.mean()) if len(abs_diff) else 0.0
            diff_rate = float((abs_diff > 1e-6).mean()) if len(abs_diff) else 0.0
            corr = float(np.corrcoef(a[both_fin], b[both_fin])[0, 1]) if both_fin.sum() > 2 and np.std(a[both_fin]) > 0 and np.std(b[both_fin]) > 0 else np.nan
            is_exact = (nan_mismatch == 0.0) and (max_diff <= 1e-6)
            if is_exact:
                n_exact += 1
            else:
                n_diff += 1
            col_rows.append({
                "comparison": cname,
                "feature": col,
                "status": "EXACT" if is_exact else "DIFF",
                "left_dtype": str(l_sub[col].dtype),
                "right_dtype": str(r_sub[col].dtype),
                "n_common": int(len(common_idx)),
                "left_nan_rate": float(nan_a.mean()),
                "right_nan_rate": float(nan_b.mean()),
                "nan_mismatch_rate": nan_mismatch,
                "value_diff_rate_gt_1e6": diff_rate,
                "mean_abs_diff": mean_diff,
                "max_abs_diff": max_diff,
                "pearson_r": corr,
            })
        summary["tracks"][cname] = {
            "status": "COMPARED",
            "left_rows": int(len(ld)),
            "right_rows": int(len(rd)),
            "common_unique_keys": int(len(common_idx)),
            "left_only_keys": int(len(l_idx.difference(r_idx))),
            "right_only_keys": int(len(r_idx.difference(l_idx))),
            "features_checked": len(feats),
            "features_exact": n_exact,
            "features_diff": n_diff,
            "features_missing": n_missing_in_right,
        }

    return summary, pd.DataFrame(col_rows)


def freeze_p2_representative_windows(cfg: dict, live_t20_source: str | None) -> tuple[dict, pd.DataFrame]:
    """P2：用官方 prepare()+windows() 构造精确 31 Dev 窗，按事前月赛程场数 P25/P75 冻结 6 代表窗。"""
    early_path = MAIN / "artifacts/m3_d0_clean/rb_v1_clean/big5_early_dev_clean.parquet"
    live_path = Path(live_t20_source) if live_t20_source else (MAIN / "artifacts/m3_t2_poc/live_t20_strict_rebuilt_4season.parquet")

    e_df = rb_base.prepare(pd.read_parquet(early_path), "big5_early", cfg, allow_m008_floor_proxy=True)
    l_df = rb_base.prepare(pd.read_parquet(live_path), "big5_live", cfg, allow_m008_floor_proxy=True)

    e_wins = {wid: (tr, va) for wid, tr, va in rb_base.windows(e_df, cfg, smoke=0)}
    l_wins = {wid: (tr, va) for wid, tr, va in rb_base.windows(l_df, cfg, smoke=0)}
    assert list(e_wins.keys()) == list(l_wins.keys()) and len(e_wins) == 31

    all_rows = []
    selected_windows = []
    season_stats = {}

    for season in DEV_SEASONS:
        s_wids = [w for w in e_wins if w.startswith(season + "_")]
        # 按事前可得的赛程总场数（取 Early/Live 各自评估窗 unique match_id 并核验一致性）
        recs = []
        for wid in s_wids:
            etr, eva = e_wins[wid]
            ltr, lva = l_wins[wid]
            ev_e = e_df.loc[eva]
            ev_l = l_df.loc[lva]
            month = wid.split("_")[1]
            e_cut = min(pd.Timestamp(month + "-01", tz="UTC"), ev_e["_decision"].min())
            l_cut = min(pd.Timestamp(month + "-01", tz="UTC"), ev_l["_decision"].min())
            recs.append({
                "season": season,
                "window_id": wid,
                "early_cutoff_utc": e_cut.isoformat(),
                "live_cutoff_utc": l_cut.isoformat(),
                "early_eval_matches": int(ev_e["match_id"].nunique()),
                "early_eval_rows": int(len(ev_e)),
                "early_train_36m_rows": int(len(etr)),
                "live_eval_matches": int(ev_l["match_id"].nunique()),
                "live_eval_rows": int(len(ev_l)),
                "live_train_36m_rows": int(len(ltr)),
            })
        rdf = pd.DataFrame(recs)
        counts = rdf["live_eval_matches"].to_numpy(dtype=float)
        p25 = float(np.percentile(counts, 25))
        p75 = float(np.percentile(counts, 75))
        d25 = sorted((abs(float(r.live_eval_matches) - p25), r.window_id) for r in rdf.itertuples())
        w_p25 = d25[0][1]
        d75 = sorted((abs(float(r.live_eval_matches) - p75), r.window_id) for r in rdf.itertuples() if r.window_id != w_p25)
        w_p75 = d75[0][1]

        # 同时核验按 Early 赛程场数选出的 6 窗是否一致
        e_counts = rdf["early_eval_matches"].to_numpy(dtype=float)
        ep25, ep75 = float(np.percentile(e_counts, 25)), float(np.percentile(e_counts, 75))
        ew25 = sorted((abs(float(r.early_eval_matches) - ep25), r.window_id) for r in rdf.itertuples())[0][1]
        ew75 = sorted((abs(float(r.early_eval_matches) - ep75), r.window_id) for r in rdf.itertuples() if r.window_id != ew25)[0][1]

        season_stats[season] = {
            "total_dev_months": int(len(rdf)),
            "live_p25_target_matches": p25,
            "live_p75_target_matches": p75,
            "selected_p25": w_p25,
            "selected_p25_matches": int(rdf.loc[rdf.window_id.eq(w_p25), "live_eval_matches"].iloc[0]),
            "selected_p75": w_p75,
            "selected_p75_matches": int(rdf.loc[rdf.window_id.eq(w_p75), "live_eval_matches"].iloc[0]),
            "early_matches_rule_identical": (w_p25 == ew25 and w_p75 == ew75),
            "early_rule_selected": [ew25, ew75],
        }
        selected_windows.extend([w_p25, w_p75])

        for r in recs:
            wid = r["window_id"]
            r["selected_role"] = "P25" if wid == w_p25 else ("P75" if wid == w_p75 else "")
            r["dist_to_p25"] = round(abs(float(r["live_eval_matches"]) - p25), 3)
            r["dist_to_p75"] = round(abs(float(r["live_eval_matches"]) - p75), 3)
            all_rows.append(r)

    selected_windows = sorted(selected_windows)
    return {
        "selection_rule": "Per Dev season (2023-24/2024-25/2025-26), pick 2 Dev months closest to season P25 and P75 of pre-match scheduled fixture count (tie -> earlier month). Strictly blind to returns/win-rate/OOF.",
        "seed": 42,
        "history_months": 36,
        "maturity_floor_minutes": 150,
        "selected_windows": selected_windows,
        "season_stats": season_stats,
    }, pd.DataFrame(all_rows)


def main() -> None:
    set_below_normal()
    OUT.mkdir(parents=True, exist_ok=True)
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    cfg = load_yaml_cfg()
    print("[1/3] P0.3 清查本机可复用资产与单 seed 签名...", flush=True)
    p03 = audit_p0_3_reusable_assets()
    (OUT / "p0_3_reusable_assets.json").write_text(json.dumps(p03, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[2/3] P1.4 双侧原始特征逐列实值、缺失与双边配对核查...", flush=True)
    p14, col_df = audit_p1_4_input_fairness(cfg, p03.get("live_t20_b04b_matched_source_file"))
    (OUT / "p1_4_input_fairness.json").write_text(json.dumps(p14, ensure_ascii=False, indent=2), encoding="utf-8")
    col_df.to_csv(OUT / "p1_4_feature_col_parity.csv", index=False, encoding="utf-8-sig")

    print("[3/3] P2 按事前月赛程场数 P25/P75 冻结 6 个代表 Dev 窗...", flush=True)
    p2, win_df = freeze_p2_representative_windows(cfg, p03.get("live_t20_b04b_matched_source_file"))
    (OUT / "p2_representative_windows.json").write_text(json.dumps(p2, ensure_ascii=False, indent=2), encoding="utf-8")
    win_df.to_csv(OUT / "p2_all_31_windows_schedule.csv", index=False, encoding="utf-8-sig")

    # 同时输出轻量化可入库回执到 receipts/
    (RECEIPTS / "p0_3_reusable_assets.json").write_text(json.dumps(p03, ensure_ascii=False, indent=2), encoding="utf-8")
    (RECEIPTS / "p1_4_input_fairness.json").write_text(json.dumps(p14, ensure_ascii=False, indent=2), encoding="utf-8")
    col_df.to_csv(RECEIPTS / "p1_4_feature_col_parity.csv", index=False, encoding="utf-8-sig")
    (RECEIPTS / "p2_representative_windows.json").write_text(json.dumps(p2, ensure_ascii=False, indent=2), encoding="utf-8")
    win_df.to_csv(RECEIPTS / "p2_all_31_windows_schedule.csv", index=False, encoding="utf-8-sig")

    print(f"DONE in {time.perf_counter()-t0:.1f}s | 0 prediction fits", flush=True)
    print("LIVE_B04B_REUSABLE_SEED42:", p03["live_t20_b04b_single_seed_reusable"], "| MATCHED_SRC:", p03["live_t20_b04b_matched_source_file"], flush=True)
    print("SELECTED_6_WINDOWS:", p2["selected_windows"], flush=True)
    for k, v in p14["tracks"].items():
        if isinstance(v, dict) and v.get("status") == "COMPARED":
            print(f"PARITY {k}: common={v['common_unique_keys']}, exact={v['features_exact']}/{v['features_checked']}, diff={v['features_diff']}, missing={v['features_missing']}", flush=True)


if __name__ == "__main__":
    main()

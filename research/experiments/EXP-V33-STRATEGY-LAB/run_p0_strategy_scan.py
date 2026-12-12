"""P0 零重训 36 窗策略深挖脚本（基于已落盘早/临 RawOOFStore，全向量化 ~30 秒完赛）。

核心目标：
在现役 V3.2 双轨 + S2（18 池、R5+、hk>=0.76、score>=1.8、剔除临场纯新晋）底座上，
系统扫描 4 大零重训维度能否稳定提升不败率、去走胜率与实水 ROI，且检验 Dev 三季全正与 2026-27 稳健性：
  A. 6 族模型共识度 / 分歧度门控（family_std / min_fam / 回归分类共识）
  B. 早→临动态演进（分数跳水过滤 / 早临均分 / 顺逆水变 / 同盘确认）
  C. 同场多盘口互相印证（同场多盘口共振 n_support）
  D. 盘型（整数/四分/半球）、水段、方向、结构、联赛诊断切片与极简组合
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.core.raw_oof_store import (
    RawOOFStore,
    combine_spec_component_scores,
    combine_view_family_duals,
    compute_ref_scales_from_duals,
)
from model.experiments import run_v31_b0_eval as b0_eval
from model.experiments import run_v31_wave4_pk as wave4
from model.features.v31_ablation_features import KEY

from model.pipelines.paths import DATASETS_DIR

# 常量路径（复用现役 V3.2 36 窗落盘产物）
EARLY_OOF = PROJECT_ROOT / "research/experiments/EXP-V32-W1-BASELINE/pipeline/B0/oof.parquet"
EARLY_RAW = PROJECT_ROOT / "research/experiments/EXP-V32-W1-BASELINE/raw_oof"
EARLY_DS = DATASETS_DIR / "big5_v32_early1900_dataset.parquet"
EARLY_MODEL = "B0_early"

LIVE_OOF = PROJECT_ROOT / "research/experiments/EXP-V32-L3-PK/live/T4_F09_F14_d991/oof.parquet"
LIVE_RAW = PROJECT_ROOT / "research/experiments/EXP-V32-L3-PK/live/raw_oof"
LIVE_DS = DATASETS_DIR / "big5_v32_live_t20_dataset.parquet"
LIVE_MODEL = "T4_F09_F14_d991_live"

OUT_DIR = PROJECT_ROOT / "research/experiments/EXP-V33-STRATEGY-LAB"
OUT_MD = OUT_DIR / "p0_strategy_report.md"

EQUAL_6FAM = {"lin_reg": 1.0, "cls_bt": 1.0, "krr_nys": 1.0, "lgb_reg": 1.0, "xgb_reg": 1.0, "lgb_cls": 1.0}
REG_FAMS = ("lin_reg", "krr_nys", "lgb_reg", "xgb_reg")
CLS_FAMS = ("cls_bt", "lgb_cls")
DEV_SEASONS = b0_eval.DEV_SEASONS
REF_SEASON = b0_eval.REF_SEASON


def _replay_with_family_stats(
    raw_dir: Path, model_name: str, base_oof_path: Path, dataset_path: Path, track: str,
) -> pd.DataFrame:
    """零泄露重放 36 窗 eq6_z30 分数，并提取每行 6 族缩放分统计量（严格使用各窗 cal_tail 冻结标尺）。"""
    oof = pd.read_parquet(base_oof_path, use_threads=False)
    if "track" in oof.columns:
        oof = oof.loc[oof["track"].astype(str).eq(track)].copy()
    oof["match_id"] = pd.to_numeric(oof["match_id"], errors="raise").astype(np.int64)
    oof["season"] = oof["season"].astype(str)

    store = RawOOFStore(raw_dir)
    windows = store.list_windows(model_name)
    parts: list[pd.DataFrame] = []

    for wid in windows:
        loaded = store.load_window_raw(model_name, wid)
        valid = loaded["valid_raw"]
        cal = loaded["cal_tail_raw"]
        meta = loaded["metadata"]
        comps = meta["components"]
        fw = dict(EQUAL_6FAM)
        score_parts: list[tuple[float, np.ndarray]] = []
        raw_parts: list[tuple[float, np.ndarray]] = []
        zpen_parts: list[tuple[float, np.ndarray]] = []
        fam_comp_parts: dict[str, list[tuple[float, np.ndarray]]] = {f: [] for f in fw}

        for idx, comp in enumerate(comps):
            views = list(comp["views"])
            w = float(comp["weight"])
            cal_duals = {
                (v, f): cal[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=np.float64)
                for v in views for f in fw
            }
            scales = compute_ref_scales_from_duals(cal, cal_duals, views, fw, cal_rounds=meta.get("cal_rounds", []))

            va_duals = {
                (v, f): valid[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=np.float64)
                for v in views for f in fw
            }
            bundle = combine_view_family_duals(
                valid, va_duals, views, fw, scales, zpen_gamma=0.30, mkt_zcal=False, return_bundle=True,
            )
            score_parts.append((w, bundle["score_policy"]))
            raw_parts.append((w, bundle["score_raw_odd"]))
            zpen_parts.append((w, bundle["peer_conflict_penalty"]))

            for fam in fw:
                per_v = []
                for v in views:
                    sd = max(float(scales["view_family_sd"][f"{v}|{fam}"]), 1e-6)
                    per_v.append(np.clip(va_duals[(v, fam)] / sd, -3.0, 3.0))
                fam_comp_parts[fam].append((w, np.mean(per_v, axis=0)))

        score_final = combine_spec_component_scores(score_parts)
        raw_final = combine_spec_component_scores(raw_parts)
        zpen_final = combine_spec_component_scores(zpen_parts)
        fam_arrs = {f: combine_spec_component_scores(fam_comp_parts[f]) for f in fw}

        mat = np.column_stack([fam_arrs[f] for f in fw])  # (N, 6)
        reg_mean = np.mean(np.column_stack([fam_arrs[f] for f in REG_FAMS]), axis=1)
        cls_mean = np.mean(np.column_stack([fam_arrs[f] for f in CLS_FAMS]), axis=1)

        out = valid[list(KEY)].copy()
        out["match_id"] = pd.to_numeric(out["match_id"], errors="raise").astype(np.int64)
        out["score"] = score_final
        out["score_raw"] = raw_final
        out["zpen_pen"] = zpen_final
        out["fam_std"] = np.std(mat, axis=1)
        out["fam_min"] = np.min(mat, axis=1)
        out["fam_max"] = np.max(mat, axis=1)
        out["fam_pos_cnt"] = np.sum(mat > 0.0, axis=1).astype(np.int16)
        out["fam_ge10_cnt"] = np.sum(mat >= 1.0, axis=1).astype(np.int16)
        out["fam_ge12_cnt"] = np.sum(mat >= 1.2, axis=1).astype(np.int16)
        out["reg_mean"] = reg_mean
        out["cls_mean"] = cls_mean
        out["cls_reg_min"] = np.minimum(reg_mean, cls_mean)
        out["cls_reg_gap"] = np.abs(reg_mean - cls_mean)
        parts.append(out)

    rep = pd.concat(parts, ignore_index=True).drop_duplicates(list(KEY))
    merged = oof.drop(columns=["score"]).merge(rep, on=list(KEY), how="inner", validate="one_to_one")
    need_ds = [c for c in ("team_played_min", "league", "is_half") if c not in merged.columns]
    if need_ds:
        ds = pd.read_parquet(dataset_path, columns=[*KEY, *need_ds], use_threads=False)
        ds["match_id"] = pd.to_numeric(ds["match_id"], errors="raise").astype(np.int64)
        ds = ds.drop_duplicates(list(KEY))
        merged = merged.merge(ds, on=list(KEY), how="left", validate="one_to_one")
    merged["round_no"] = pd.to_numeric(merged["team_played_min"], errors="coerce") + 1
    return merged.reset_index(drop=True)


def _active_weeks(df: pd.DataFrame) -> int:
    sday = pd.to_datetime(wave4._sale_day(df))
    iso = sday.dt.isocalendar()
    return max(1, int(iso[["year", "week"]].drop_duplicates().shape[0]))


def _mcat_mix(picks: pd.DataFrame) -> str:
    n = len(picks)
    if n == 0:
        return "0.0% / 0.0% / 0.0%"
    vc = picks["mcat"].astype(str).value_counts()
    return f"{vc.get('goal', 0)/n*100:.1f}% / {vc.get('corner', 0)/n*100:.1f}% / {vc.get('card', 0)/n*100:.1f}%"


def _eval_picks_14col(picks: pd.DataFrame, dev_weeks: int, name: str) -> dict[str, Any]:
    """按 14 列单行固定模板统计 Dev 三季主体 + 2026-27 单列 + 三季单季实水。"""
    dev_pk = picks.loc[picks["season"].isin(DEV_SEASONS)]
    ref_pk = picks.loc[picks["season"].eq(REF_SEASON)]
    md = wave4._pk_metrics(dev_pk)
    mr = wave4._pk_metrics(ref_pk)

    s_pnls = {}
    s_unb = {}
    for s in DEV_SEASONS:
        sub = dev_pk.loc[dev_pk["season"].eq(s)]
        ms = wave4._pk_metrics(sub)
        s_pnls[s] = round(float(ms["pnl_sum"]), 2)
        s_unb[s] = round(float(ms["unbeaten_pct"]), 1)

    return {
        "name": name,
        "bets": int(md["bets"]),
        "wpw": round(float(md["bets"]) / dev_weeks, 2),
        "mix": _mcat_mix(dev_pk),
        "unbeaten_pct": round(float(md["unbeaten_pct"]), 2),
        "win_dec_pct": round(float(md["win_dec_pct"]), 2),
        "unit_sum": round(float(md["unit_sum"]), 1),
        "unit_dd": round(float(md["sale_day_unit_dd"]), 1),
        "pnl_sum": round(float(md["pnl_sum"]), 2),
        "pnl_dd": round(float(md["sale_day_pnl_dd"]), 2),
        "roi_pct": round(float(md["roi_pct"]), 2),
        "bet_streak": int(md["longest_losing_bet_streak"]),
        "day_streak": int(md["longest_losing_sale_days"]),
        "ref_unit": round(float(mr["unit_sum"]), 1),
        "ref_pnl": round(float(mr["pnl_sum"]), 2),
        "ref_bets": int(mr["bets"]),
        "s_pnls": s_pnls,
        "s_unb": s_unb,
        "all_3_pos": all(v > 0 for v in s_pnls.values()),
    }


def _line_type(val: float) -> str:
    if not np.isfinite(val):
        return "other"
    frac = round(abs(val) - int(abs(val)), 2)
    if frac == 0.0:
        return "整数盘(.0)"
    if frac == 0.5:
        return "半球盘(.5)"
    return "四分盘(.25/.75)"


def _format_table(rows: list[dict[str, Any]], base_unb: float | None = None) -> list[str]:
    hdr = "| 方案 / 版本 | 注数 | 周均单数 | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日 | 2026-27 纯 unit |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    out = [hdr, sep]
    if not rows:
        return out
    # 找出亮点（仅针对注数 >= 300 的有效候选避免极小样本抢高亮）
    valid = [r for r in rows if r["bets"] >= 300] or rows
    best_unb = max(r["unbeaten_pct"] for r in valid)
    best_wd = max(r["win_dec_pct"] for r in valid)
    best_u = max(r["unit_sum"] for r in valid)
    best_udd = min(r["unit_dd"] for r in valid)
    best_pnl = max(r["pnl_sum"] for r in valid)
    best_pdd = min(r["pnl_dd"] for r in valid)
    best_roi = max(r["roi_pct"] for r in valid)
    best_bs = min(r["bet_streak"] for r in valid)
    best_ds = min(r["day_streak"] for r in valid)
    best_ref = max(r["ref_unit"] for r in valid)

    def _b(txt: str, cond: bool) -> str:
        return f"**{txt}**" if cond else txt

    for r in rows:
        ok = r["bets"] >= 300 or len(valid) == len(rows)
        s_unb = f"{r['unbeaten_pct']:.2f}%"
        s_wd = f"{r['win_dec_pct']:.2f}%"
        s_u = f"{r['unit_sum']:+.1f}"
        s_udd = f"{r['unit_dd']:.1f}"
        s_pnl = f"{r['pnl_sum']:+.2f}u"
        s_pdd = f"{r['pnl_dd']:.2f}u"
        s_roi = f"{r['roi_pct']:.2f}%"
        s_ref = f"{r['ref_unit']:+.1f}"
        out.append(
            f"| {r['name']} | {r['bets']} | {r['wpw']:.2f} | {r['mix']} "
            f"| {_b(s_unb, ok and r['unbeaten_pct'] == best_unb)} "
            f"| {_b(s_wd, ok and r['win_dec_pct'] == best_wd)} "
            f"| {_b(s_u, ok and r['unit_sum'] == best_u)} "
            f"| {_b(s_udd, ok and r['unit_dd'] == best_udd)} "
            f"| {_b(s_pnl, ok and r['pnl_sum'] == best_pnl)} "
            f"| {_b(s_pdd, ok and r['pnl_dd'] == best_pdd)} "
            f"| {_b(s_roi, ok and r['roi_pct'] == best_roi)} "
            f"| {_b(str(r['bet_streak']), ok and r['bet_streak'] == best_bs)} "
            f"| {_b(str(r['day_streak']), ok and r['day_streak'] == best_ds)} "
            f"| {_b(s_ref, ok and r['ref_unit'] == best_ref)} |"
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("[1/5] 加载并零泄露重放 36 窗早盘 + 临场 RawOOFStore（含 6 族明细）...", flush=True)
    early_df = _replay_with_family_stats(EARLY_RAW, EARLY_MODEL, EARLY_OOF, EARLY_DS, "early")
    live_df = _replay_with_family_stats(LIVE_RAW, LIVE_MODEL, LIVE_OOF, LIVE_DS, "live")
    print(f"[2/5] 重放完成 ({time.perf_counter() - t0:.1f}s)：early={len(early_df):,} 行，live={len(live_df):,} 行", flush=True)

    p18_e = b0_eval._pool_rows(early_df, "excl_corner_hcap")
    p18_l = b0_eval._pool_rows(live_df, "excl_corner_hcap")
    dev_weeks = _active_weeks(p18_l.loc[p18_l["season"].isin(DEV_SEASONS)])

    # 现役 S2 选单底座：早盘/临场各按 (hk>=0.76, score>=1.8, 同场限1单, R5+) 选单
    pk_e = b0_eval._choose(p18_e, 1.8, min_hk=0.76)
    pk_e = pk_e.loc[pk_e["round_no"].ge(5)].copy()
    pk_l = b0_eval._choose(p18_l, 1.8, min_hk=0.76)
    pk_l = pk_l.loc[pk_l["round_no"].ge(5)].copy()

    # 计算同场多盘口共振数（仅用 18 池 hk>=0.76 赛前可得信息）
    l_cand15 = p18_l.loc[p18_l["hk_odds"].ge(0.76) & p18_l["score"].ge(1.5)]
    l_cand18 = p18_l.loc[p18_l["hk_odds"].ge(0.76) & p18_l["score"].ge(1.8)]
    l_sup15 = l_cand15.groupby("match_id").size().rename("l_sup15")
    l_sup18 = l_cand18.groupby("match_id").size().rename("l_sup18")
    # 同大类共振（例如同场出现 2+ 个罚牌高分盘口）
    l_mc_sup15 = l_cand15.groupby(["match_id", "mcat"]).size().rename("l_mc_sup15")
    l_mc_sup18 = l_cand18.groupby(["match_id", "mcat"]).size().rename("l_mc_sup18")
    # 同大类同方向共振（例如同场出现 2+ 个罚牌大或 2+ 个罚牌小）
    l_dir_sup15 = l_cand15.groupby(["match_id", "mcat", "side_tag"]).size().rename("l_dir_sup15")
    # 同大类存在反向高分冲突（例如同场既有罚牌大>=1.5又有罚牌小>=1.5）
    l_side_nunique = l_cand15.groupby(["match_id", "mcat"])["side_tag"].nunique().rename("l_side_cnt")

    e_cand15 = p18_e.loc[p18_e["hk_odds"].ge(0.76) & p18_e["score"].ge(1.5)]
    e_sup15 = e_cand15.groupby("match_id").size().rename("e_sup15")

    # 给临场同盘口拼接早盘同合同（match_id, market_key, side_tag, line）的早盘分与早盘水
    e_same_contract = (
        p18_e[["match_id", "market_key", "side_tag", "line", "score", "hk_odds"]]
        .drop_duplicates(["match_id", "market_key", "side_tag", "line"])
        .rename(columns={"score": "early_same_score", "hk_odds": "early_same_hk"})
    )
    # 给临场按 match_id 拼接早盘入选单信息（区分双轮确认 vs 同场换盘）
    e_pick_info = pk_e[[
        "match_id", "market_key", "side_tag", "line", "mcat", "score", "hk_odds", "fam_std", "fam_min",
    ]].rename(columns={
        "market_key": "e_pick_mk", "side_tag": "e_pick_side", "line": "e_pick_line",
        "mcat": "e_pick_mcat", "score": "e_pick_score", "hk_odds": "e_pick_hk",
        "fam_std": "e_fam_std", "fam_min": "e_fam_min",
    })

    # 构建 S2 基础宽表
    s2 = pk_l.merge(e_pick_info, on="match_id", how="inner")
    s2 = s2.merge(e_same_contract, on=["match_id", "market_key", "side_tag", "line"], how="left")
    s2 = s2.merge(l_sup15, on="match_id", how="left")
    s2 = s2.merge(l_sup18, on="match_id", how="left")
    s2 = s2.merge(l_mc_sup15, on=["match_id", "mcat"], how="left")
    s2 = s2.merge(l_mc_sup18, on=["match_id", "mcat"], how="left")
    s2 = s2.merge(l_dir_sup15, on=["match_id", "mcat", "side_tag"], how="left")
    s2 = s2.merge(l_side_nunique, on=["match_id", "mcat"], how="left")
    s2 = s2.merge(e_sup15, on="match_id", how="left")

    s2["is_exact_confirm"] = (
        (s2["market_key"].astype(str) == s2["e_pick_mk"].astype(str))
        & (s2["side_tag"].astype(str) == s2["e_pick_side"].astype(str))
    )
    s2["is_same_mcat_confirm"] = s2["mcat"].astype(str) == s2["e_pick_mcat"].astype(str)
    s2["delta_score"] = s2["score"] - s2["e_pick_score"]
    s2["mean_el_score"] = 0.5 * (s2["score"] + s2["e_pick_score"])
    s2["delta_hk_same"] = s2["hk_odds"] - s2["early_same_hk"]
    s2["line_type"] = s2["line"].map(_line_type)
    s2["is_team_mkt"] = s2["market_key"].astype(str).str.startswith(("home_", "away_"))
    s2["is_half_mkt"] = s2["is_half"].astype(int).eq(1)

    print(f"[3/5] S2 宽表构建完毕 ({time.perf_counter() - t0:.1f}s)：全量 {len(s2)} 单（Dev={s2['season'].isin(DEV_SEASONS).sum()}）", flush=True)

    # 逐组评估
    base_res = _eval_picks_14col(s2, dev_weeks, "**现役 V3.2 + S2（基线）**")

    # === 组 A：6 族共识度 / 分歧度门控 ===
    grp_a = [base_res]
    a_specs = [
        ("A1: 6族标准差 ≤ 0.70", s2["fam_std"] <= 0.70),
        ("A2: 6族标准差 ≤ 0.60", s2["fam_std"] <= 0.60),
        ("A3: 6族标准差 ≤ 0.50", s2["fam_std"] <= 0.50),
        ("A4: 6族标准差 ≤ 0.45", s2["fam_std"] <= 0.45),
        ("A5: 最差族分 ≥ 0.80", s2["fam_min"] >= 0.80),
        ("A6: 最差族分 ≥ 1.00", s2["fam_min"] >= 1.00),
        ("A7: 最差族分 ≥ 1.20", s2["fam_min"] >= 1.20),
        ("A8: 全6族均 ≥ 1.00", s2["fam_ge10_cnt"] == 6),
        ("A9: 至少5族 ≥ 1.20", s2["fam_ge12_cnt"] >= 5),
        ("A10: 分类&回归均 ≥ 1.50", s2["cls_reg_min"] >= 1.50),
        ("A11: 分类回归差 ≤ 0.60", s2["cls_reg_gap"] <= 0.60),
        ("A12: 夏普分 score-0.5*std ≥ 1.60", (s2["score"] - 0.5 * s2["fam_std"]) >= 1.60),
        ("A13: 早+临最差族均 ≥ 0.80", (s2["fam_min"] >= 0.80) & (s2["e_fam_min"] >= 0.80)),
    ]
    for lbl, mask in a_specs:
        grp_a.append(_eval_picks_14col(s2.loc[mask], dev_weeks, lbl))

    # === 组 B：早→临动态演进升级 S2 ===
    grp_b = [base_res]
    b_specs = [
        ("B1: 仅同盘双轮确认（去换盘）", s2["is_exact_confirm"]),
        ("B2: 同大类确认（去跨类换盘）", s2["is_same_mcat_confirm"]),
        ("B3: 防临场跳水 delta_score ≥ -0.30", s2["delta_score"] >= -0.30),
        ("B4: 防临场跳水 delta_score ≥ -0.15", s2["delta_score"] >= -0.15),
        ("B5: 临场强化 delta_score ≥ 0.00", s2["delta_score"] >= 0.00),
        ("B6: 早临均分 ≥ 1.90", s2["mean_el_score"] >= 1.90),
        ("B7: 早临均分 ≥ 2.00", s2["mean_el_score"] >= 2.00),
        ("B8: 同盘顺水/稳水 Δhk ≤ +0.02", s2["delta_hk_same"].isna() | (s2["delta_hk_same"] <= 0.02)),
        ("B9: 同盘严格降水 Δhk ≤ 0.00", s2["delta_hk_same"].isna() | (s2["delta_hk_same"] <= 0.00)),
        ("B10: 同盘拒大幅升水 Δhk ≤ +0.05", s2["delta_hk_same"].isna() | (s2["delta_hk_same"] <= 0.05)),
        ("B11: S2 + 进球提至 ≥ 2.0（叠S1）", (~s2["mcat"].eq("goal")) | (s2["score"] >= 2.0)),
        ("B12: S2 剔除换盘逆水/跳水", s2["is_exact_confirm"] & (s2["delta_score"] >= -0.20)),
    ]
    for lbl, mask in b_specs:
        grp_b.append(_eval_picks_14col(s2.loc[mask], dev_weeks, lbl))

    # === 组 C：同场多盘口互相印证 ===
    grp_c = [base_res]
    c_specs = [
        ("C1: 临场同场≥2盘 ≥1.5 共振", s2["l_sup15"] >= 2),
        ("C2: 临场同场仅1盘 ≥1.5（孤单）", s2["l_sup15"] == 1),
        ("C3: 临场同场≥2盘 ≥1.8 共振", s2["l_sup18"] >= 2),
        ("C4: 临场同大类≥2盘 ≥1.5 共振", s2["l_mc_sup15"] >= 2),
        ("C5: 临场同大类同方向≥2盘 ≥1.5", s2["l_dir_sup15"] >= 2),
        ("C6: 剔除同大类反向冲突盘", s2["l_side_cnt"].fillna(1) <= 1),
        ("C7: 早+临均同场≥2盘 ≥1.5 共振", (s2["l_sup15"] >= 2) & (s2["e_sup15"] >= 2)),
        ("C8: 临场无同场冲突且≥3盘 ≥1.5", (s2["l_sup15"] >= 3) & (s2["l_side_cnt"].fillna(1) <= 1)),
    ]
    for lbl, mask in c_specs:
        grp_c.append(_eval_picks_14col(s2.loc[mask], dev_weeks, lbl))

    # === 组 D：诊断切片（盘型 / 水段 / 方向 / 结构 / 联赛）===
    print("[4/5] 计算盘型、水段、方向、结构、联赛诊断切片与低自由度组合...", flush=True)
    grp_d_line = [
        _eval_picks_14col(s2.loc[s2["line_type"].eq(lt)], dev_weeks, f"盘型: {lt}")
        for lt in ("整数盘(.0)", "四分盘(.25/.75)", "半球盘(.5)")
    ]
    hk_bins = [
        ("水段: [0.76, 0.85)", (s2["hk_odds"] >= 0.76) & (s2["hk_odds"] < 0.85)),
        ("水段: [0.85, 0.93)", (s2["hk_odds"] >= 0.85) & (s2["hk_odds"] < 0.93)),
        ("水段: [0.93, 1.02)", (s2["hk_odds"] >= 0.93) & (s2["hk_odds"] < 1.02)),
        ("水段: ≥ 1.02（高水）", s2["hk_odds"] >= 1.02),
    ]
    grp_d_hk = [_eval_picks_14col(s2.loc[m], dev_weeks, lbl) for lbl, m in hk_bins]

    dir_bins = [
        ("方向: 大球/大角/大牌 (over)", s2["side_tag"].astype(str).eq("over")),
        ("方向: 小球/小角/小牌 (under)", s2["side_tag"].astype(str).eq("under")),
        ("方向: 让球主/客 (home/away)", s2["side_tag"].astype(str).isin(("home", "away"))),
        ("结构: 全场主盘（非半场非单队）", (~s2["is_half_mkt"]) & (~s2["is_team_mkt"])),
        ("结构: 半场盘", s2["is_half_mkt"]),
        ("结构: 单队盘 (home_/away_)", s2["is_team_mkt"]),
    ]
    grp_d_dir = [_eval_picks_14col(s2.loc[m], dev_weeks, lbl) for lbl, m in dir_bins]

    grp_d_lg = []
    for lg, sub in s2.groupby("league", sort=True):
        grp_d_lg.append(_eval_picks_14col(sub, dev_weeks, f"联赛: {lg}"))

    # === 组 E：基于物理直觉的低自由度极简组合（严控自由度，防止过拟合）===
    grp_e = [base_res]
    e_specs = [
        ("E1: S2 + 剔除高水 ≥ 1.02", s2["hk_odds"] < 1.02),
        ("E2: S2 + 剔除高水 ≥ 1.05", s2["hk_odds"] < 1.05),
        ("E3: S2 + 剔除进球 + 6族std≤0.60", (~s2["mcat"].eq("goal")) & (s2["fam_std"] <= 0.60)),
        ("E4: S2 + 剔除进球 + 最差族≥1.00", (~s2["mcat"].eq("goal")) & (s2["fam_min"] >= 1.00)),
        ("E5: S2 + 剔除进球 + 同场≥2盘共振", (~s2["mcat"].eq("goal")) & (s2["l_sup15"] >= 2)),
        ("E6: S2 + 剔除高水≥1.02 + 防跳水≥-0.25", (s2["hk_odds"] < 1.02) & (s2["delta_score"] >= -0.25)),
        ("E7: S2 + 剔除高水≥1.02 + 最差族≥0.80", (s2["hk_odds"] < 1.02) & (s2["fam_min"] >= 0.80)),
        ("E8: S2 + 剔除进球 + 剔除高水≥1.02 + 拒同类冲突", (~s2["mcat"].eq("goal")) & (s2["hk_odds"] < 1.02) & (s2["l_side_cnt"].fillna(1) <= 1)),
        ("E9: S2 剔除半球盘（仅整数+四分盘）", ~s2["line_type"].eq("半球盘(.5)")),
        ("E10: S2 全6族≥1.0 + 剔除高水≥1.02", (s2["fam_ge10_cnt"] == 6) & (s2["hk_odds"] < 1.02)),
    ]
    for lbl, mask in e_specs:
        grp_e.append(_eval_picks_14col(s2.loc[mask], dev_weeks, lbl))

    # 生成 Markdown 报告
    lines = [
        "# P0 零重训 36 窗策略深挖报告（EXP-V33-STRATEGY-LAB）",
        "",
        f"- 完工时间：{time.strftime('%Y-%m-%d %H:%M:%S')}，耗时 `{time.perf_counter() - t0:.1f}s`。",
        "- 底座：现役 `V3.2 双轨（早盘 B0_eq6 + 临场 T4_F09_F14_d991_eq6）+ S2`（18 池、每季前 4 轮停推 `R5+`、`hk ≥ 0.76`、`score ≥ 1.8`、剔除临场纯新晋）。",
        "- 评估规范：严格 14 列单行固定模板，Dev 三季（113 活跃周）为主体，`2026-27` 单列校验防过拟合。",
        "",
        "## 一、维度 A：6 族模型共识度 / 分歧度门控",
        "",
        *_format_table(grp_a),
        "",
        "## 二、维度 B：早→临动态演进升级 `S2`",
        "",
        *_format_table(grp_b),
        "",
        "## 三、维度 C：同场多盘口互相印证",
        "",
        *_format_table(grp_c),
        "",
        "## 四、维度 D：现役 `S2` 内部结构诊断切片（找不败率红利与坑点）",
        "",
        "### 4.1 盘型切片（整数盘 vs 四分盘 vs 半球盘）",
        "",
        *_format_table(grp_d_line),
        "",
        "### 4.2 港水水段切片",
        "",
        *_format_table(grp_d_hk),
        "",
        "### 4.3 方向与盘口结构切片",
        "",
        *_format_table(grp_d_dir),
        "",
        "### 4.4 五大联赛切片",
        "",
        *_format_table(grp_d_lg),
        "",
        "## 五、低自由度极简组合对照（含三季全正检验）",
        "",
        *_format_table(grp_e),
        "",
        "### 精选候选三季分季实水 & 不败率稳定性核验",
        "",
    ]

    # 自动筛选出不败率高于基线且周均 >= 5.0 且三季全正的候选打印分季明细
    all_cands = [base_res] + [
        r for r in (grp_a[1:] + grp_b[1:] + grp_c[1:] + grp_e[1:])
        if r["wpw"] >= 5.0 and (r["unbeaten_pct"] >= base_res["unbeaten_pct"] + 0.30 or r["roi_pct"] >= base_res["roi_pct"] + 0.50)
    ]
    all_cands.sort(key=lambda x: (-x["unbeaten_pct"], -x["roi_pct"]))
    for r in all_cands[:15]:
        sp = " / ".join(f"{k}:{v:+.1f}u({r['s_unb'][k]:.1f}%)" for k, v in r["s_pnls"].items())
        lines.append(
            f"- {r['name']}：注数 `{r['bets']}`（周均 `{r['wpw']}`），不败 `{r['unbeaten_pct']:.2f}%`，ROI `{r['roi_pct']:.2f}%`，"
            f"实水 `{r['pnl_sum']:+.2f}u`（DD `{r['pnl_dd']:.2f}u`），`26-27` `{r['ref_unit']:+.1f}`（`{r['ref_bets']}`单 `{r['ref_pnl']:+.2f}u`），"
            f"三季全正=`{r['all_3_pos']}` | {sp}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[5/5] 报告已写入：{OUT_MD}，总耗时 {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

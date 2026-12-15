"""EXP-V34-M2-EXPLORE L3 完整 6 族评估与报告生成脚本（只读）。

零算力复用硬盘现役双基准：
- J1_2seed_prod：现役 live_j1（原生 J1 σ=0.008，双 seed 42+2024）
- J1_s008_seed42：同 seed=42 纯五大 J1 基准（EXP-T3-J1-CLOSING-SIGMA）
与 A2_L3_seed42（五大 + M2 6 联赛纯真报价 observed 联训，同 seed=42）同台对比，
严格遵守两阶段铁律与标准 15 列北极星规范。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "code", ROOT / "scripts", EXP):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_benchmark as eb  # noqa: E402
import run_m2_explore as m2mod  # noqa: E402

DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REF_SEASON = "2026-27"
S42_OOF_DIR = ROOT / "research/experiments/EXP-T3-J1-CLOSING-SIGMA/raw_oof"
S42_NAME = "J1_s008_seed42"
A2_OOF_PATH = EXP / "oof_A2_big5_l3_s42.parquet"


def _normalize_frame(df: pd.DataFrame, *, raw_col: str, zpen_col: str) -> pd.DataFrame:
    out = df.copy()
    out["match_id"] = pd.to_numeric(out["match_id"], errors="raise").astype(np.int64)
    out["score_raw"] = pd.to_numeric(out[raw_col], errors="raise").astype(np.float64)
    out["score_zpen_015"] = pd.to_numeric(out[zpen_col], errors="raise").astype(np.float64)
    out["round_no"] = pd.to_numeric(out["team_played_min"], errors="coerce") + 1
    return out.loc[out["round_no"].ge(5)].reset_index(drop=True)


def _season_shares(df_dev: pd.DataFrame) -> str:
    n = max(1, len(df_dev))
    return "/".join(f"{df_dev['season'].eq(s).sum() / n * 100:.1f}%" for s in DEV_SEASONS)


def _fmt_15_row(name: str, dev_m: dict[str, Any], ref_m: dict[str, Any], shares: str) -> str:
    return (
        f"| {name} | {dev_m['picks']} | {dev_m['weekly_picks']:.2f} | {shares} | {dev_m['mcat_mix']} | "
        f"{dev_m['unbeaten_rate']:.2f}% | {dev_m['win_rate_no_push']:.2f}% | {dev_m['pure_unit']:+.1f} | "
        f"{dev_m['pure_unit_dd']:.1f} | {dev_m['pnl_u']:+.2f}u | {dev_m['max_dd_u']:.2f}u | "
        f"{dev_m['roi_pct']:+.2f}% | {dev_m['max_losing_streak']} | "
        f"{dev_m['max_losing_days']} (实水 {dev_m['water_max_losing_days']}) | "
        f"{ref_m['pure_unit']:+.1f} ({ref_m['picks']}单 {ref_m['unbeaten_rate']:.1f}%) |"
    )


def main() -> None:
    t0 = time.perf_counter()
    if not A2_OOF_PATH.is_file():
        raise FileNotFoundError(f"未找到 A2 L3 合并 OOF：{A2_OOF_PATH}")

    active = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8"))
    watch = set(active.get("watchlist_only_markets") or [])
    mkt_floors = eb._track_market_regular_thresholds("live", active)

    print("[1/3] 加载 A2_L3_seed42 与现役双基准（J1_s008_seed42 / J1_2seed_prod）...", flush=True)
    df_a2 = _normalize_frame(pd.read_parquet(A2_OOF_PATH, use_threads=False), raw_col="score_raw", zpen_col="score_zpen_015")
    df_s42 = _normalize_frame(eb.replay_oof(S42_OOF_DIR, S42_NAME, eb.J1_DS, "live_j1"), raw_col="score_raw_odd", zpen_col="score_zpen_015")
    df_2s = _normalize_frame(eb.replay_oof(eb.J1_OOF_DIR, eb.J1_NAME, eb.J1_DS, "live_j1"), raw_col="score_raw_odd", zpen_col="score_zpen_015")

    # 校验三者公共五大行覆盖对齐（按 (match_id, pair_id) 严格求交，保证 100% 同样本公平可比）
    for nm, fr in (("J1_2seed_prod", df_2s), ("J1_s008_seed42", df_s42), ("A2_L3_seed42", df_a2)):
        print(f"  [原始] {nm}: rows={len(fr):,}, matches={fr['match_id'].nunique():,}, seasons={sorted(fr['season'].unique())}", flush=True)

    k_2s = pd.MultiIndex.from_arrays([df_2s["match_id"].to_numpy(), df_2s["pair_id"].astype(str).to_numpy()])
    k_s42 = pd.MultiIndex.from_arrays([df_s42["match_id"].to_numpy(), df_s42["pair_id"].astype(str).to_numpy()])
    k_a2 = pd.MultiIndex.from_arrays([df_a2["match_id"].to_numpy(), df_a2["pair_id"].astype(str).to_numpy()])
    common_keys = k_2s.intersection(k_s42).intersection(k_a2)
    extra_a2 = df_a2.loc[~k_a2.isin(common_keys)]
    if len(extra_a2):
        extra_by_s = extra_a2.groupby("season").size().to_dict()
        print(f"  [对齐说明] A2 相对 J1 基准多出 {len(extra_a2):,} 行（{extra_a2['match_id'].nunique()} 场），分季分布：{extra_by_s}；以下全部评估严格对齐公共交集 {len(common_keys):,} 行", flush=True)
    df_2s = df_2s.loc[k_2s.isin(common_keys)].reset_index(drop=True)
    df_s42 = df_s42.loc[k_s42.isin(common_keys)].reset_index(drop=True)
    df_a2 = df_a2.loc[k_a2.isin(common_keys)].reset_index(drop=True)
    for nm, fr in (("J1_2seed_prod", df_2s), ("J1_s008_seed42", df_s42), ("A2_L3_seed42", df_a2)):
        print(f"  [对齐后] {nm}: rows={len(fr):,}, matches={fr['match_id'].nunique():,}", flush=True)

    arms = [
        ("J1_2seed_prod", df_2s),
        ("J1_s008_seed42", df_s42),
        ("A2_L3_seed42", df_a2),
    ]
    arm_map = dict(arms)

    dev_weeks = int(df_s42.loc[df_s42["season"].isin(DEV_SEASONS), "sales_week"].nunique())
    ref_weeks = max(1, int(df_s42.loc[df_s42["season"].eq(REF_SEASON), "sales_week"].nunique()))
    season_weeks = {s: max(1, int(df_s42.loc[df_s42["season"].eq(s), "sales_week"].nunique())) for s in (*DEV_SEASONS, REF_SEASON)}

    lines: list[str] = [
        "# EXP-V34-M2-EXPLORE L3：完整 6 族单 seed 终审报告（五大 + M2 纯真报价联训）",
        "",
        "- **实验口径**：完整 6 族 6 视角（`V34_LIVE_CLEAN`：`F0_eq6 + decay=0.991 + J1 σ=0.008 + CanonicalPrefixCenterer + zero_nongoal_luck + fit_ref_scales=True`），严格因果 36 窗 Dev（`2023-24`~`2025-26`）+ `2026-27` 开放参考。",
        f"- **严格同样本对齐**：三臂全部按 `(match_id, pair_id)` 对齐至完全一致的公共五大测试交集 `{len(common_keys):,}` 行（`{df_s42['match_id'].nunique():,}` 场；`A2` 原始多出 `{len(extra_a2):,}` 行仅记于运行日志，不混入对比）。",
        "- **M2 辅训边界**：`A2_L3_seed42` 仅并入 M2 6 联赛 `pool_tag == 'Real_Asian' & price_origin == 'observed'` 纯真报价（已彻底剔除 `Derived_Star` 与 `半场主让角*`），分域独立 `CanonicalPrefixCenterer`，且校准尾段 `ref_scales` 仅由纯五大子集重算。",
        "- **零算力同源双基准**：`J1_s008_seed42`（完全同 `seed=42` 纯五大基准）与 `J1_2seed_prod`（现役线上双 seed 锚点）。",
        "- **汇报顺序**：① 准（不败率 / 去走胜率 / 红黑走）→ ② 稳（最长连黑单 / 纯 `unit` 连亏日 / 日级回撤）→ ③ 纯 `unit` 与实盘港水护栏。",
        "",
        "## 一、第一阶段：纯模型本体（剥离业务门槛 / 观察名单 / zpen / 补漏）",
        "",
        "### 1.1 适当评分规则与排序能力（`score_raw`，严格因果 Platt 校准）",
        "",
        "| 方案 | 评估池 | Dev Rank IC | 因果不败 LogLoss | 因果不败 Brier | 23-24 IC / LL | 24-25 IC / LL | 25-26 IC / LL | 26/27 IC |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- | ---: |",
    ]

    ll_by_arm_season: dict[tuple[str, str], dict[str, float]] = {}
    for name, df in arms:
        for pool_name, pmask in (
            ("全池 all_20", pd.Series(True, index=df.index)),
            ("纯真报价 observed", df["price_origin"].astype(str).eq("observed")),
        ):
            d_dev = df.loc[pmask & df["season"].isin(DEV_SEASONS)]
            d_ref = df.loc[pmask & df["season"].eq(REF_SEASON)]
            m_all = m2mod._causal_platt_metrics(d_dev, "score_raw")
            s_parts = []
            for s in DEV_SEASONS:
                ms = m2mod._causal_platt_metrics(d_dev.loc[d_dev["season"].eq(s)], "score_raw")
                s_parts.append(f"{ms['ic']:+.4f} / {ms['ll_unb']:.4f}")
                if pool_name == "全池 all_20":
                    ll_by_arm_season[(name, s)] = {"ic": ms["ic"], "ll_unb": ms["ll_unb"], "brier_unb": ms["brier_unb"]}
            ref_sub = d_ref.loc[d_ref["hk_odds"].ge(0.76) & d_ref["unit"].notna()]
            ref_ic = float(spearmanr(ref_sub["score_raw"], ref_sub["unit"]).statistic) if len(ref_sub) > 10 else np.nan
            lines.append(
                f"| {name} | {pool_name} | {m_all['ic']:+.5f} | {m_all['ll_unb']:.5f} | {m_all['brier_unb']:.5f} | "
                f"{s_parts[0]} | {s_parts[1]} | {s_parts[2]} | {ref_ic:+.4f} |"
            )

    # 第二阶段先选出策略单以锁定严格等量 Top-K
    picks_prod: dict[str, pd.DataFrame] = {}
    picks_b0: dict[str, pd.DataFrame] = {}
    for name, df in arms:
        picks_prod[name] = eb.select_picks(df, active, score_col="score_zpen_015", watchlist=watch, market_regular_thresholds=mkt_floors)
        picks_b0[name] = eb.select_picks(df, active, score_col="score_zpen_015", watchlist=watch, market_regular_thresholds=None)

    k_dev = int(picks_prod["J1_s008_seed42"]["season"].isin(DEV_SEASONS).sum())
    k_ref = int(picks_prod["J1_s008_seed42"]["season"].eq(REF_SEASON).sum())
    k_by_season = {s: int(picks_prod["J1_s008_seed42"]["season"].eq(s).sum()) for s in (*DEV_SEASONS, REF_SEASON)}

    lines += [
        "",
        f"### 1.2 纯模型严格等量 Top-K 裸选（`score_raw`，无观察名单/无 zpen/无补漏，锁定同 seed 基准 Dev K={k_dev} / 26-27 K={k_ref}）",
        "",
        "| 方案 | Dev 注数 | 不败率 | 去走胜率 | 纯 unit | 纯回撤 | 实水 PnL | 实水 ROI | 连黑单 | 纯连亏日 | 23/24/25 纯 unit | 26/27 Top-K 不败 / 纯u |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    topk_season_metrics: dict[tuple[str, str], dict[str, Any]] = {}
    for name, df in arms:
        d_dev = df.loc[df["season"].isin(DEV_SEASONS)]
        d_ref = df.loc[df["season"].eq(REF_SEASON)]
        sub_d = d_dev.loc[d_dev["hk_odds"].ge(0.76) & d_dev["unit"].notna()].sort_values(["score_raw", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").head(k_dev)
        sub_r = d_ref.loc[d_ref["hk_odds"].ge(0.76) & d_ref["unit"].notna()].sort_values(["score_raw", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").head(k_ref)
        md = eb.risk_metrics(sub_d, active_weeks=dev_weeks)
        mr = eb.risk_metrics(sub_r, active_weeks=ref_weeks)
        s_us = " / ".join(f"{eb.risk_metrics(sub_d.loc[sub_d['season'].eq(s)], 1)['pure_unit']:+.1f}" for s in DEV_SEASONS)
        lines.append(
            f"| {name} | {md['picks']} | {md['unbeaten_rate']:.2f}% | {md['win_rate_no_push']:.2f}% | "
            f"{md['pure_unit']:+.1f} | {md['pure_unit_dd']:.1f} | {md['pnl_u']:+.2f}u | {md['roi_pct']:+.2f}% | "
            f"{md['max_losing_streak']} | {md['max_losing_days']} | {s_us} | {mr['unbeaten_rate']:.1f}% / {mr['pure_unit']:+.1f} |"
        )
        # 按各季严格等量 Top-K_s（与同 seed 基准各季注数一致）用于早停判据
        for s in (*DEV_SEASONS, REF_SEASON):
            ds_s = df.loc[df["season"].eq(s) & df["hk_odds"].ge(0.76) & df["unit"].notna()]
            top_s = ds_s.sort_values(["score_raw", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").head(k_by_season[s])
            topk_season_metrics[(name, s)] = eb.risk_metrics(top_s, active_weeks=season_weeks[s])

    lines += [
        "",
        "### 1.3 纯模型分季严格等量 Top-K_s 与早停判据核对（`A2_L3_seed42` vs 同 seed 基准 `J1_s008_seed42`）",
        "",
        "- **早停判据**：Dev 3 季里至少 2 季 `LogLoss`（越低越好）与分季等量 `Top-K_s` 不败率（越高越好）同向改善，且任一 Dev 季不得明显恶化。",
        "",
        "| 赛季 | K_s | J1_s42 LL | A2_s42 LL | ΔLL | J1_s42 Top-K 不败 / 去走胜率 | A2_s42 Top-K 不败 / 去走胜率 | Δ不败率 | 同向改善 |",
        "| :--- | ---: | ---: | ---: | ---: | :--- | :--- | ---: | :---: |",
    ]
    pass_cnt = 0
    for s in DEV_SEASONS:
        ll_j = ll_by_arm_season[("J1_s008_seed42", s)]["ll_unb"]
        ll_a = ll_by_arm_season[("A2_L3_seed42", s)]["ll_unb"]
        m_j = topk_season_metrics[("J1_s008_seed42", s)]
        m_a = topk_season_metrics[("A2_L3_seed42", s)]
        dll = ll_a - ll_j
        dunb = m_a["unbeaten_rate"] - m_j["unbeaten_rate"]
        both_ok = (dll < 0) and (dunb > 0)
        if both_ok:
            pass_cnt += 1
        lines.append(
            f"| {s} | {k_by_season[s]} | {ll_j:.5f} | {ll_a:.5f} | {dll:+.5f} | "
            f"{m_j['unbeaten_rate']:.2f}% / {m_j['win_rate_no_push']:.2f}% | "
            f"{m_a['unbeaten_rate']:.2f}% / {m_a['win_rate_no_push']:.2f}% | {dunb:+.2f}pp | {'PASS' if both_ok else 'FAIL'} |"
        )
    m_jr = topk_season_metrics[("J1_s008_seed42", REF_SEASON)]
    m_ar = topk_season_metrics[("A2_L3_seed42", REF_SEASON)]
    lines.append(
        f"| {REF_SEASON}（开放参考） | {k_by_season[REF_SEASON]} | — | — | — | "
        f"{m_jr['unbeaten_rate']:.2f}% / {m_jr['win_rate_no_push']:.2f}% | "
        f"{m_ar['unbeaten_rate']:.2f}% / {m_ar['win_rate_no_push']:.2f}% | {m_ar['unbeaten_rate'] - m_jr['unbeaten_rate']:+.2f}pp | 参考 |"
    )
    lines.append(f"")
    lines.append(f"- **早停判据计数**：Dev 3 季中双指标同向改善季数 = `{pass_cnt}/3`。")

    # ---------- 第二阶段：现役 V3.4 完整策略标准 15 列 ----------
    lines += [
        "",
        "## 二、第二阶段：现役 V3.4 完整策略重放（标准 15 列，1u 平注）",
        "",
        "### 2.1 现役线上全策略（`zpen=0.15 @ 1.82 + 观察名单 6 项 + 客角* 1.55 补漏`）",
        "",
        "| 方案 / 版本 | 注数 | 周均单数 | 各季出单占比 (23/24/25) | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日（纯 unit） | 2026-27 纯 unit |",
        "| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for name, _ in arms:
        pk = picks_prod[name]
        pk_d = pk.loc[pk["season"].isin(DEV_SEASONS)]
        pk_r = pk.loc[pk["season"].eq(REF_SEASON)]
        lines.append(_fmt_15_row(name, eb.risk_metrics(pk_d, active_weeks=dev_weeks), eb.risk_metrics(pk_r, active_weeks=ref_weeks), _season_shares(pk_d)))

    lines += [
        "",
        "### 2.2 剥离客角补漏对照（纯 `zpen=0.15 @ 1.82 + 观察名单 6 项`）",
        "",
        "| 方案 / 版本 | 注数 | 周均单数 | 各季出单占比 (23/24/25) | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日（纯 unit） | 2026-27 纯 unit |",
        "| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for name, _ in arms:
        pk = picks_b0[name]
        pk_d = pk.loc[pk["season"].isin(DEV_SEASONS)]
        pk_r = pk.loc[pk["season"].eq(REF_SEASON)]
        lines.append(_fmt_15_row(name, eb.risk_metrics(pk_d, active_weeks=dev_weeks), eb.risk_metrics(pk_r, active_weeks=ref_weeks), _season_shares(pk_d)))

    # 策略层严格等量 Top-K（锁定同 seed 基准现役注数 k_dev / k_ref）
    lines += [
        "",
        f"### 2.3 策略层严格等量 Top-K 对照（`score_zpen_015` 不含观察名单 6 项，锁定 Dev K={k_dev} / 26-27 K={k_ref}）",
        "",
        "| 方案 / 版本 | 注数 | 周均单数 | 各季出单占比 (23/24/25) | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日（纯 unit） | 2026-27 纯 unit |",
        "| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for name, df in arms:
        elig = df.loc[df["hk_odds"].ge(0.76) & df["unit"].notna() & ~df["market"].isin(watch)].copy()
        sub_d = elig.loc[elig["season"].isin(DEV_SEASONS)].sort_values(["score_zpen_015", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").head(k_dev)
        sub_r = elig.loc[elig["season"].eq(REF_SEASON)].sort_values(["score_zpen_015", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").head(k_ref)
        lines.append(_fmt_15_row(f"{name} Top-{k_dev}", eb.risk_metrics(sub_d, active_weeks=dev_weeks), eb.risk_metrics(sub_r, active_weeks=ref_weeks), _season_shares(sub_d)))

    # 相对基准新增/移除红黑走 + 跨季出单率漂移
    lines += ["", "### 2.4 相对基准新增 / 移除红黑走（Dev）与跨季出单率漂移（现役全策略）", ""]
    for ref_nm in ("J1_s008_seed42", "J1_2seed_prod"):
        diff_str = eb.diff_rbp(
            picks_prod[ref_nm].loc[picks_prod[ref_nm]["season"].isin(DEV_SEASONS)],
            picks_prod["A2_L3_seed42"].loc[picks_prod["A2_L3_seed42"]["season"].isin(DEV_SEASONS)],
        )
        lines.append(f"- `A2_L3_seed42` 相对 `{ref_nm}` → `{diff_str}`")
    for name, df in arms:
        drift = eb.season_drift(df, picks_prod[name], season_weeks)
        lines.append(
            f"- **{name}**：Dev 季均出单率 `{drift['dev_avg_pick_rate_pct']:.2f}%`，"
            f"26/27 降幅 `{drift['reference_drop_pct']:.1f}%`（alert=`{drift['alert']}`）"
        )

    # 分季明细
    lines += [
        "",
        "### 2.5 分季逐年明细（现役全策略）",
        "",
        "| 方案 | 赛季 | 注数 | 红/黑/走 | 不败率 | 去走胜率 | 纯 unit | 纯回撤 | 实水 PnL | 实水 ROI | 连黑 | 纯连亏日 |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, _ in arms:
        pk = picks_prod[name]
        for s in (*DEV_SEASONS, REF_SEASON):
            ms = eb.risk_metrics(pk.loc[pk["season"].eq(s)], active_weeks=season_weeks[s])
            lines.append(
                f"| {name} | {s} | {ms['picks']} | {ms['wins']}/{ms['losses']}/{ms['pushes']} | "
                f"{ms['unbeaten_rate']:.2f}% | {ms['win_rate_no_push']:.2f}% | {ms['pure_unit']:+.1f} | "
                f"{ms['pure_unit_dd']:.1f} | {ms['pnl_u']:+.2f}u | {ms['roi_pct']:+.2f}% | "
                f"{ms['max_losing_streak']} | {ms['max_losing_days']} |"
            )

    # 球/角/牌独立明细 + 真/推 9 切片
    lines += [
        "",
        "### 2.6 球 / 角 / 牌独立明细与真盘 / 推算盘 9 切片（Dev，现役全策略）",
        "",
        "| 方案 | 来源 | 品类 | 注数 | 不败率 | 去走胜率 | 纯 unit | 实水 PnL | 实水 ROI |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, _ in arms:
        pk_d = picks_prod[name].loc[picks_prod[name]["season"].isin(DEV_SEASONS)]
        for sl in eb.slice_report(pk_d, dev_weeks, season_weeks):
            if sl["picks"] == 0:
                continue
            lines.append(
                f"| {name} | {sl['origin']} | {sl['mcat']} | {sl['picks']} | {sl['unbeaten_rate']:.2f}% | "
                f"{sl['win_rate_no_push']:.2f}% | {sl['pure_unit']:+.1f} | {sl['pnl_u']:+.2f}u | {sl['roi_pct']:+.2f}% |"
            )

    lines += ["", f"- 评估脚本耗时：`{time.perf_counter() - t0:.2f}s`。"]
    out_path = EXP / "report_l3.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[L3 报告已生成] {out_path} ({time.perf_counter() - t0:.2f}s)", flush=True)


if __name__ == "__main__":
    main()

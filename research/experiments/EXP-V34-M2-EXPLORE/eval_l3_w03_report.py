"""EXP-V34-M2-EXPLORE L3 月度 36 窗终审评估脚本（支持单 seed s42 与双 seed 42+2024 自动合评）。

同台对比：
- J1_2seed_prod（现役线上双 seed 42+2024）
- J1_s008_seed42（同 seed=42 纯五大基准）
- A2_w10_s42（M2 权重 1.0 对照，存在即纳入）
- A2_w03_s42（M2 纯真报价权重 0.30，seed=42）
- A2_w03_2seed（若 seed=2024 亦完成，自动等权融合 0.5*(s42+s2024) 对比现役双 seed）
严格遵守两阶段铁律（纯模型 → 现役全策略 15 列 + 6 项必附明细 + Dev 自适配门槛扫描）。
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

import eval_benchmark as eb
import run_m2_explore as m2mod

DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REF_SEASON = "2026-27"
S42_OOF_DIR = ROOT / "research/experiments/EXP-T3-J1-CLOSING-SIGMA/raw_oof"
S42_NAME = "J1_s008_seed42"


def _norm(df: pd.DataFrame, *, raw_col: str, zpen_col: str) -> pd.DataFrame:
    out = df.copy()
    out["match_id"] = pd.to_numeric(out["match_id"], errors="raise").astype(np.int64)
    out["score_raw"] = pd.to_numeric(out[raw_col], errors="raise").astype(np.float64)
    out["score_zpen_015"] = pd.to_numeric(out[zpen_col], errors="raise").astype(np.float64)
    out["round_no"] = pd.to_numeric(out["team_played_min"], errors="coerce") + 1
    return out.loc[out["round_no"].ge(5)].reset_index(drop=True)


def _blend_two_seeds(df1: pd.DataFrame, df2: pd.DataFrame) -> pd.DataFrame:
    m = df1.merge(
        df2[["match_id", "pair_id", "side_tag", "score_raw", "score_zpen_015"]],
        on=["match_id", "pair_id", "side_tag"],
        suffixes=("", "_s2"),
        how="inner",
    )
    m["score_raw"] = 0.5 * (m["score_raw"] + m["score_raw_s2"])
    m["score_zpen_015"] = 0.5 * (m["score_zpen_015"] + m["score_zpen_015_s2"])
    return m.drop(columns=["score_raw_s2", "score_zpen_015_s2"])


def _season_shares(df_dev: pd.DataFrame) -> str:
    n = max(1, len(df_dev))
    return "/".join(f"{df_dev['season'].eq(s).sum() / n * 100:.1f}%" for s in DEV_SEASONS)


def _fmt_15(name: str, dev_m: dict[str, Any], ref_m: dict[str, Any], shares: str) -> str:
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
    p_s42 = EXP / "oof_A2_w03_big5_l3_s42.parquet"
    p_s2024 = EXP / "oof_A2_w03_big5_l3_s2024.parquet"
    p_w10 = EXP / "oof_A2_big5_l3_s42.parquet"
    if not p_s42.is_file():
        raise FileNotFoundError(f"未找到 {p_s42}")

    active = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8"))
    watch = set(active.get("watchlist_only_markets") or [])
    mkt_floors = eb._track_market_regular_thresholds("live", active)

    print("[1/3] 加载基准与 A2_w03 L3 月度 36 窗 OOF...", flush=True)
    frames: dict[str, pd.DataFrame] = {
        "J1_2seed_prod": _norm(eb.replay_oof(eb.J1_OOF_DIR, eb.J1_NAME, eb.J1_DS, "live_j1"), raw_col="score_raw_odd", zpen_col="score_zpen_015"),
        "J1_s008_seed42": _norm(eb.replay_oof(S42_OOF_DIR, S42_NAME, eb.J1_DS, "live_j1"), raw_col="score_raw_odd", zpen_col="score_zpen_015"),
    }
    if p_w10.is_file():
        frames["A2_w10_s42"] = _norm(pd.read_parquet(p_w10, use_threads=False), raw_col="score_raw", zpen_col="score_zpen_015")
    df_w03_s42 = _norm(pd.read_parquet(p_s42, use_threads=False), raw_col="score_raw", zpen_col="score_zpen_015")
    frames["A2_w03_s42"] = df_w03_s42
    has_2seed = p_s2024.is_file()
    if has_2seed:
        df_w03_s2024 = _norm(pd.read_parquet(p_s2024, use_threads=False), raw_col="score_raw", zpen_col="score_zpen_015")
        frames["A2_w03_2seed"] = _blend_two_seeds(df_w03_s42, df_w03_s2024)

    # 严格对齐公共 (match_id, pair_id, side_tag) 交集
    common = None
    keys_map: dict[str, pd.MultiIndex] = {}
    for nm, fr in frames.items():
        k = pd.MultiIndex.from_arrays([fr["match_id"].to_numpy(), fr["pair_id"].astype(str).to_numpy(), fr["side_tag"].astype(str).to_numpy()])
        keys_map[nm] = k
        common = k if common is None else common.intersection(k)
    assert common is not None
    for nm in list(frames):
        frames[nm] = frames[nm].loc[keys_map[nm].isin(common)].reset_index(drop=True)
    print(f"  [严格对齐] 全部臂统一公共交集={len(common):,} 行 / {frames['J1_s008_seed42']['match_id'].nunique():,} 场", flush=True)

    order = list(frames.keys())
    dev_weeks = int(frames["J1_s008_seed42"].loc[frames["J1_s008_seed42"]["season"].isin(DEV_SEASONS), "sales_week"].nunique())
    ref_weeks = max(1, int(frames["J1_s008_seed42"].loc[frames["J1_s008_seed42"]["season"].eq(REF_SEASON), "sales_week"].nunique()))
    season_weeks = {s: max(1, int(frames["J1_s008_seed42"].loc[frames["J1_s008_seed42"]["season"].eq(s), "sales_week"].nunique())) for s in (*DEV_SEASONS, REF_SEASON)}

    picks_prod = {nm: eb.select_picks(frames[nm], active, score_col="score_zpen_015", watchlist=watch, market_regular_thresholds=mkt_floors) for nm in order}
    picks_b0 = {nm: eb.select_picks(frames[nm], active, score_col="score_zpen_015", watchlist=watch, market_regular_thresholds=None) for nm in order}

    k_dev = int(picks_prod["J1_s008_seed42"]["season"].isin(DEV_SEASONS).sum())
    k_ref = int(picks_prod["J1_s008_seed42"]["season"].eq(REF_SEASON).sum())
    k_by_s = {s: int(picks_prod["J1_s008_seed42"]["season"].eq(s).sum()) for s in (*DEV_SEASONS, REF_SEASON)}

    lines: list[str] = [
        "# EXP-V34-M2-EXPLORE L3 终审报告：`A2_w03`（M2 纯真报价 `observed` 精确权重 `0.30`，标准月度 36 窗完整 6 族）",
        "",
        f"- **严格同样本对齐**：全部方案按 `(match_id, pair_id, side_tag)` 对齐至公共五大测试交集 `{len(common):,}` 行（`{frames['J1_s008_seed42']['match_id'].nunique():,}` 场）。",
        "- **精确降权与防污染自校准**：M2 6 联赛仅取 `pool_tag == 'Real_Asian' & price_origin == 'observed'`，分域独立 `CanonicalPrefixCenterer`，通过 `rel_round` 左移 `133.1719` 轮实现精确样本权重 `0.300000`；每窗自校准 `ref_scales` 严格按纯五大独立 20% 尾段计算，零泄漏、零尾段拉宽。",
        "- **汇报顺序**：① 准（不败率 / 去走胜率 / 红黑走）→ ② 稳（最长连黑单 / 纯 `unit` 连亏日 / 日级回撤）→ ③ 纯 `unit` 与实盘港水护栏。",
        "",
        "## 一、第一阶段：纯模型本体（`score_raw`，无观察名单 / 无 zpen / 无补漏）",
        "",
        "### 1.1 适当评分规则与排序能力（因果 Platt 校准）",
        "",
        "| 方案 | 评估池 | Dev Rank IC | 因果不败 LogLoss | 因果 Brier | 23-24 IC / LL | 24-25 IC / LL | 25-26 IC / LL | 26/27 IC |",
        "| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- | ---: |",
    ]
    ll_s: dict[tuple[str, str], float] = {}
    for nm in order:
        df = frames[nm]
        for pname, pm in (("全池 all_20", pd.Series(True, index=df.index)), ("纯真报价 observed", df["price_origin"].astype(str).eq("observed"))):
            dd = df.loc[pm & df["season"].isin(DEV_SEASONS)]
            dr = df.loc[pm & df["season"].eq(REF_SEASON)]
            ma = m2mod._causal_platt_metrics(dd, "score_raw")
            sp = []
            for s in DEV_SEASONS:
                ms = m2mod._causal_platt_metrics(dd.loc[dd["season"].eq(s)], "score_raw")
                sp.append(f"{ms['ic']:+.4f} / {ms['ll_unb']:.4f}")
                if pname == "全池 all_20":
                    ll_s[(nm, s)] = ms["ll_unb"]
            rsub = dr.loc[dr["hk_odds"].ge(0.76) & dr["unit"].notna()]
            ric = float(spearmanr(rsub["score_raw"], rsub["unit"]).statistic) if len(rsub) > 10 else np.nan
            lines.append(f"| {nm} | {pname} | {ma['ic']:+.5f} | {ma['ll_unb']:.5f} | {ma['brier_unb']:.5f} | {sp[0]} | {sp[1]} | {sp[2]} | {ric:+.4f} |")

    lines += [
        "",
        f"### 1.2 纯模型严格等量 Top-K 裸选（Dev K={k_dev} / 26-27 K={k_ref}）与硬早停判据核对",
        "",
        "| 方案 | Dev 注数 | 不败率 | 去走胜率 | 纯 unit | 纯回撤 | 实水 PnL | 实水 ROI | 连黑 | 纯连亏日 | 23/24/25 纯 unit | 26/27 Top-K 不败 / 纯u |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    topk_s: dict[tuple[str, str], dict[str, Any]] = {}
    for nm in order:
        df = frames[nm]
        dd = df.loc[df["season"].isin(DEV_SEASONS) & df["hk_odds"].ge(0.76) & df["unit"].notna()].sort_values(["score_raw", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").head(k_dev)
        dr = df.loc[df["season"].eq(REF_SEASON) & df["hk_odds"].ge(0.76) & df["unit"].notna()].sort_values(["score_raw", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").head(k_ref)
        md, mr = eb.risk_metrics(dd, dev_weeks), eb.risk_metrics(dr, ref_weeks)
        s_us = " / ".join(f"{eb.risk_metrics(dd.loc[dd['season'].eq(s)], 1)['pure_unit']:+.1f}" for s in DEV_SEASONS)
        lines.append(
            f"| {nm} | {md['picks']} | {md['unbeaten_rate']:.2f}% | {md['win_rate_no_push']:.2f}% | "
            f"{md['pure_unit']:+.1f} | {md['pure_unit_dd']:.1f} | {md['pnl_u']:+.2f}u | {md['roi_pct']:+.2f}% | "
            f"{md['max_losing_streak']} | {md['max_losing_days']} | {s_us} | {mr['unbeaten_rate']:.1f}% / {mr['pure_unit']:+.1f} |"
        )
        for s in (*DEV_SEASONS, REF_SEASON):
            ds_s = df.loc[df["season"].eq(s) & df["hk_odds"].ge(0.76) & df["unit"].notna()]
            ts = ds_s.sort_values(["score_raw", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").head(k_by_s[s])
            topk_s[(nm, s)] = eb.risk_metrics(ts, active_weeks=season_weeks[s])

    lines += ["", "### 1.3 分季早停判据核对（同 seed `A2_w03_s42` vs `J1_s008_seed42`" + ("；双 seed `A2_w03_2seed` vs `J1_2seed_prod`" if has_2seed else "") + "）", "", "| 对比组合 | 赛季 | K_s | ΔLL | 基准 Top-K 不败 | 候选 Top-K 不败 | Δ不败率 | 判定 |", "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |"]
    pairs = [("A2_w03_s42", "J1_s008_seed42")]
    if has_2seed:
        pairs.append(("A2_w03_2seed", "J1_2seed_prod"))
    summary_json: dict[str, Any] = {}
    for cand, base in pairs:
        pass_cnt = 0
        for s in DEV_SEASONS:
            dll = ll_s[(cand, s)] - ll_s[(base, s)]
            u0, u1 = topk_s[(base, s)]["unbeaten_rate"], topk_s[(cand, s)]["unbeaten_rate"]
            ok = (dll < 0) and (u1 > u0)
            if ok:
                pass_cnt += 1
            lines.append(f"| {cand} vs {base} | {s} | {k_by_s[s]} | {dll:+.5f} | {u0:.2f}% | {u1:.2f}% | {u1-u0:+.2f}pp | {'PASS' if ok else 'FAIL'} |")
        u0r, u1r = topk_s[(base, REF_SEASON)]["unbeaten_rate"], topk_s[(cand, REF_SEASON)]["unbeaten_rate"]
        lines.append(f"| {cand} vs {base} | {REF_SEASON}(参考) | {k_by_s[REF_SEASON]} | — | {u0r:.2f}% | {u1r:.2f}% | {u1r-u0r:+.2f}pp | 参考 |")
        summary_json[f"{cand}_vs_{base}_early_stop_pass"] = pass_cnt

    hdr15 = [
        "| 方案 / 版本 | 注数 | 周均单数 | 各季出单占比 (23/24/25) | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日（纯 unit） | 2026-27 纯 unit |",
        "| :--- | ---: | ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    lines += ["", "## 二、第二阶段：现役 V3.4 完整策略重放（标准 15 列，1u 平注）", "", "### 2.1 现役线上全策略（`zpen=0.15 @ 1.82 + 观察名单 6 项 + 客角* 1.55 补漏`）", "", *hdr15]
    for nm in order:
        pk = picks_prod[nm]
        md = eb.risk_metrics(pk.loc[pk["season"].isin(DEV_SEASONS)], dev_weeks)
        mr = eb.risk_metrics(pk.loc[pk["season"].eq(REF_SEASON)], ref_weeks)
        summary_json[f"{nm}_prod_dev"] = md
        summary_json[f"{nm}_prod_ref"] = mr
        lines.append(_fmt_15(nm, md, mr, _season_shares(pk.loc[pk["season"].isin(DEV_SEASONS)])))

    lines += ["", "### 2.2 剥离客角补漏（纯 `zpen=0.15 @ 1.82 + 观察名单 6 项`）", "", *hdr15]
    for nm in order:
        pk = picks_b0[nm]
        md = eb.risk_metrics(pk.loc[pk["season"].isin(DEV_SEASONS)], dev_weeks)
        mr = eb.risk_metrics(pk.loc[pk["season"].eq(REF_SEASON)], ref_weeks)
        lines.append(_fmt_15(nm, md, mr, _season_shares(pk.loc[pk["season"].isin(DEV_SEASONS)])))

    lines += ["", f"### 2.3 策略层严格等量 Top-K 对照（`score_zpen_015` 不含观察名单，Dev K={k_dev} / 26-27 K={k_ref}）", "", *hdr15]
    for nm in order:
        elig = frames[nm].loc[frames[nm]["hk_odds"].ge(0.76) & frames[nm]["unit"].notna() & ~frames[nm]["market"].isin(watch)]
        sd = elig.loc[elig["season"].isin(DEV_SEASONS)].sort_values(["score_zpen_015", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").head(k_dev)
        sr = elig.loc[elig["season"].eq(REF_SEASON)].sort_values(["score_zpen_015", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").head(k_ref)
        lines.append(_fmt_15(f"{nm} Top-{k_dev}", eb.risk_metrics(sd, dev_weeks), eb.risk_metrics(sr, ref_weeks), _season_shares(sd)))

    lines += ["", "### 2.4 相对基准新增 / 移除红黑走（Dev）与跨季出单率漂移（现役全策略）", ""]
    for cand, base in pairs:
        dstr = eb.diff_rbp(
            picks_prod[base].loc[picks_prod[base]["season"].isin(DEV_SEASONS)],
            picks_prod[cand].loc[picks_prod[cand]["season"].isin(DEV_SEASONS)],
        )
        lines.append(f"- `{cand}` 相对 `{base}` → `{dstr}`")
    for nm in order:
        dr = eb.season_drift(frames[nm], picks_prod[nm], season_weeks)
        lines.append(f"- **{nm}**：Dev 季均出单率 `{dr['dev_avg_pick_rate_pct']:.2f}%`，26/27 降幅 `{dr['reference_drop_pct']:.1f}%`（alert=`{dr['alert']}`）")

    lines += ["", "### 2.5 分季逐年明细（现役全策略）", "", "| 方案 | 赛季 | 注数 | 红/黑/走 | 不败率 | 去走胜率 | 纯 unit | 纯回撤 | 实水 PnL | 实水 ROI | 连黑 | 纯连亏日 |", "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for nm in order:
        pk = picks_prod[nm]
        for s in (*DEV_SEASONS, REF_SEASON):
            ms = eb.risk_metrics(pk.loc[pk["season"].eq(s)], season_weeks[s])
            lines.append(f"| {nm} | {s} | {ms['picks']} | {ms['wins']}/{ms['losses']}/{ms['pushes']} | {ms['unbeaten_rate']:.2f}% | {ms['win_rate_no_push']:.2f}% | {ms['pure_unit']:+.1f} | {ms['pure_unit_dd']:.1f} | {ms['pnl_u']:+.2f}u | {ms['roi_pct']:+.2f}% | {ms['max_losing_streak']} | {ms['max_losing_days']} |")

    lines += ["", "### 2.6 球 / 角 / 牌独立明细与真盘 / 推算盘 9 切片（Dev，现役全策略）", "", "| 方案 | 来源 | 品类 | 注数 | 不败率 | 去走胜率 | 纯 unit | 实水 PnL | 实水 ROI |", "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for nm in order:
        pk_d = picks_prod[nm].loc[picks_prod[nm]["season"].isin(DEV_SEASONS)]
        for sl in eb.slice_report(pk_d, dev_weeks, season_weeks):
            if sl["picks"] == 0:
                continue
            lines.append(f"| {nm} | {sl['origin']} | {sl['mcat']} | {sl['picks']} | {sl['unbeaten_rate']:.2f}% | {sl['win_rate_no_push']:.2f}% | {sl['pure_unit']:+.1f} | {sl['pnl_u']:+.2f}u | {sl['roi_pct']:+.2f}% |")

    lines += ["", "### 2.7 两臂等预算专武适配扫档（仅 Dev 标定，`26/27` 零调参，严格同网格公平对决）", "", *hdr15]
    scan_arms = ["J1_2seed_prod", "A2_w03_2seed"] if has_2seed else ["J1_s008_seed42", "A2_w03_s42"]
    for nm in scan_arms:
        for thr in (1.85, 1.82, 1.78, 1.75):
            for fl_name, fl in (("无补漏", None), ("+客角1.55", mkt_floors)):
                cfg = json.loads(json.dumps(active))
                cfg["thresholds"]["regular"] = thr
                pk = eb.select_picks(frames[nm], cfg, score_col="score_zpen_015", watchlist=watch, market_regular_thresholds=fl)
                md = eb.risk_metrics(pk.loc[pk["season"].isin(DEV_SEASONS)], dev_weeks)
                mr = eb.risk_metrics(pk.loc[pk["season"].eq(REF_SEASON)], ref_weeks)
                lines.append(_fmt_15(f"{nm} @{thr:.2f} {fl_name}", md, mr, _season_shares(pk.loc[pk["season"].isin(DEV_SEASONS)])))

    lines += ["", f"- 评估耗时：`{time.perf_counter() - t0:.2f}s`。"]
    out_md = EXP / "report_l3_w03.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (EXP / "summary_l3_w03.json").write_text(json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[L3 A2_w03 终审报告已生成] {out_md} ({time.perf_counter() - t0:.2f}s)", flush=True)


if __name__ == "__main__":
    main()

"""菜 A：基于现役干净版 V3.2 36 窗 RawOOFStore 产出会员看板产品化数值标定报告。

覆盖：
1. 主推 S2（score >= 1.80）与独立精选角球 3 池（纯临场 score >= 1.50）统一映射百分制（80 分起跳）；
2. 80-84 / 85-89 / 90+ 分段实测注数、不败率、去走胜率、实水 PnL、ROI、最大回撤（Dev 与 2026-27 双口径）；
3. 周一至周日每日出单量分布与空窗率（对比单轨 S2 vs S2+独立角球合并）；
4. VIP 包含式星标（严格因果逐窗 H0+F2，星标 1.5u / 普通 1.0u）叠加效果与各分段星标分布。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.experiments import run_v31_b0_eval as b0_eval
from model.experiments import run_v31_wave4_pk as wave4
from model.features.v31_ablation_features import KEY

_PROB_PATH = ROOT / "research/experiments/EXP-V33-PROB-HEAD/run_v33_prob_lab.py"
_SPEC = importlib.util.spec_from_file_location("v33_prob_lab", _PROB_PATH)
assert _SPEC is not None and _SPEC.loader is not None
prob_lab = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prob_lab)

# 固定输入：现役干净版 V3.2 双轨 36 窗 RawOOFStore + F2 sidecar
EARLY_RAW = ROOT / "research/experiments/EXP-V32-W1-BASELINE/raw_oof"
EARLY_OOF = ROOT / "research/experiments/EXP-V32-W1-BASELINE/pipeline/B0/oof.parquet"
EARLY_DS = ROOT / "model/artifacts/datasets/big5_v32_early1900_dataset.parquet"
EARLY_MODEL = "B0_early"

LIVE_RAW = ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V32_clean_base/raw_oof"
LIVE_OOF = ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V32_clean_base/oof.parquet"
LIVE_DS = ROOT / "model/artifacts/datasets/big5_v32_live_t20_train_clean.parquet"
LIVE_MODEL = "V32_clean_base_live"

SIDECAR = ROOT / "research/experiments/EXP-V33-FAST-LAB/v33_micro_sidecar_live.parquet"
F2_COL = "foul_supply_demand_edge"
CORNER_MARKETS = {"corner_line", "away_corner_ft", "away_corner_h1"}

OUT_DIR = ROOT / "research/experiments/EXP-V33-MEMBER-BOARD"
WEEKDAY_CN = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


def _contract(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["match_id"].astype(str) + "|" + frame["market_key"].astype(str) + "|"
        + frame["side_tag"].astype(str) + "|" + frame["line"].astype(float).round(3).astype(str)
    )


def _filtered_picks(frame: pd.DataFrame, score_gate: float) -> pd.DataFrame:
    picks = b0_eval._choose(frame, score_gate, min_hk=0.76)
    return picks.loc[picks["round_no"].ge(5)].copy()


def _map_board_score(score: np.ndarray, *, gate: float, p90_anchor: float, cap: float = 99.0) -> np.ndarray:
    """单调线性映射：gate -> 80.0，p90_anchor -> 90.0，上限封顶 cap，不引入黑盒过拟合。"""
    slope = 10.0 / max(1e-6, p90_anchor - gate)
    raw = 80.0 + (score - gate) * slope
    return np.clip(np.round(raw, 1), 80.0, cap)


def _bucket_label(board_score: np.ndarray) -> np.ndarray:
    return np.select(
        [board_score >= 90.0, board_score >= 85.0, board_score >= 80.0],
        ["90+", "85-89", "80-84"],
        default="<80",
    )


def _eval_bucket_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    """单分片核心表现（注数、不败率、去走胜率、净单位、实水PnL、ROI、最大实水回撤）。"""
    n = int(len(frame))
    if n == 0:
        return {
            "bets": 0, "unbeaten_pct": 0.0, "win_dec_pct": 0.0,
            "unit_sum": 0.0, "pnl_sum": 0.0, "roi_pct": 0.0, "pnl_dd": 0.0, "stake_sum": 0.0,
        }
    work = frame.sort_values(["kickoff_utc", "match_id", "market_key"], kind="stable")
    u = pd.to_numeric(work["unit"], errors="coerce").to_numpy(float)
    hk = pd.to_numeric(work["hk_odds"], errors="coerce").to_numpy(float)
    stake = pd.to_numeric(work["stake"], errors="coerce").to_numpy(float) if "stake" in work.columns else np.ones(n)
    pnl = np.where(u > 0, u * hk, u) * stake
    unit_w = u * stake
    stake_sum = float(stake.sum())
    unb = float((u > -0.25).mean() * 100.0)
    dec_mask = np.abs(u) >= 0.25
    win_dec = float((u[dec_mask] > 0).mean() * 100.0) if dec_mask.any() else 0.0
    cum = np.cumsum(pnl)
    peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    dd = float(np.max(peak - cum)) if len(cum) else 0.0
    pnl_sum = float(pnl.sum())
    return {
        "bets": n,
        "stake_sum": round(stake_sum, 2),
        "unbeaten_pct": round(unb, 2),
        "win_dec_pct": round(win_dec, 2),
        "unit_sum": round(float(unit_w.sum()), 2),
        "pnl_sum": round(pnl_sum, 2),
        "roi_pct": round(pnl_sum / stake_sum * 100.0, 2) if stake_sum > 0 else 0.0,
        "pnl_dd": round(dd, 2),
    }


def _weekday_distribution(picks: pd.DataFrame, all_matches_frame: pd.DataFrame) -> pd.DataFrame:
    """按北京时间销售日统计周一至周日出单分布与空窗率（覆盖有赛日与全赛季日历日）。"""
    all_days = pd.to_datetime(wave4._sale_day(all_matches_frame)).drop_duplicates().sort_values()
    match_day_set = set(all_days.dt.strftime("%Y-%m-%d"))

    # 每个赛季按该季首尾比赛日生成完整自然日历，避免休赛期干扰
    cal_days_list = []
    for _, grp in all_matches_frame.groupby("season", sort=True):
        sdays = pd.to_datetime(wave4._sale_day(grp))
        cal_days_list.append(pd.date_range(sdays.min(), sdays.max(), freq="D"))
    cal_days = pd.DatetimeIndex(sorted(set().union(*[set(d) for d in cal_days_list])))

    if picks.empty:
        pick_counts = pd.Series(dtype=int)
    else:
        pdays = pd.to_datetime(wave4._sale_day(picks)).dt.strftime("%Y-%m-%d")
        pick_counts = pdays.value_counts()

    rows = []
    for wd in range(7):
        wd_cal = [d.strftime("%Y-%m-%d") for d in cal_days if d.weekday() == wd]
        wd_match = [d for d in wd_cal if d in match_day_set]
        c_cal = np.array([int(pick_counts.get(d, 0)) for d in wd_cal], dtype=int)
        c_match = np.array([int(pick_counts.get(d, 0)) for d in wd_match], dtype=int)
        rows.append({
            "weekday_idx": wd,
            "weekday": WEEKDAY_CN[wd],
            "total_picks": int(c_cal.sum()),
            "match_days": int(len(wd_match)),
            "pick_days": int((c_match > 0).sum()) if len(c_match) else 0,
            "match_day_zero_pct": round(float((c_match == 0).mean() * 100.0), 1) if len(c_match) else 100.0,
            "avg_on_match_day": round(float(c_match.mean()), 2) if len(c_match) else 0.0,
            "median_on_match_day": round(float(np.median(c_match)), 2) if len(c_match) else 0.0,
            "max_in_day": int(c_match.max()) if len(c_match) else 0,
            "cal_days": int(len(wd_cal)),
            "cal_day_zero_pct": round(float((c_cal == 0).mean() * 100.0), 1) if len(c_cal) else 100.0,
        })
    # 汇总行
    all_m = [d.strftime("%Y-%m-%d") for d in cal_days if d.strftime("%Y-%m-%d") in match_day_set]
    all_c = [d.strftime("%Y-%m-%d") for d in cal_days]
    cm = np.array([int(pick_counts.get(d, 0)) for d in all_m], dtype=int)
    cc = np.array([int(pick_counts.get(d, 0)) for d in all_c], dtype=int)
    rows.append({
        "weekday_idx": 7,
        "weekday": "合计/全周",
        "total_picks": int(cc.sum()),
        "match_days": int(len(all_m)),
        "pick_days": int((cm > 0).sum()) if len(cm) else 0,
        "match_day_zero_pct": round(float((cm == 0).mean() * 100.0), 1) if len(cm) else 100.0,
        "avg_on_match_day": round(float(cm.mean()), 2) if len(cm) else 0.0,
        "median_on_match_day": round(float(np.median(cm)), 2) if len(cm) else 0.0,
        "max_in_day": int(cm.max()) if len(cm) else 0,
        "cal_days": int(len(all_c)),
        "cal_day_zero_pct": round(float((cc == 0).mean() * 100.0), 1) if len(cc) else 100.0,
    })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.perf_counter()
    print("[1/5] 加载现役干净版 V3.2 双轨 36 窗 RawOOFStore...", flush=True)
    early_all = prob_lab._load_track_with_raw_odd(EARLY_RAW, EARLY_MODEL, EARLY_OOF, EARLY_DS, "early")
    live_all = prob_lab._load_track_with_raw_odd(LIVE_RAW, LIVE_MODEL, LIVE_OOF, LIVE_DS, "live")
    early18 = b0_eval._pool_rows(early_all, "excl_corner_hcap")
    live18 = b0_eval._pool_rows(live_all, "excl_corner_hcap")

    # 挂载 F2 sidecar 并逐月严格因果拟合 H0+F2 概率头（零泄露）
    print("[2/5] 挂载 F2 微特征并跑 36 窗严格因果 H0+F2 概率头...", flush=True)
    sidecar = pd.read_parquet(SIDECAR, use_threads=False)
    sidecar["match_id"] = pd.to_numeric(sidecar["match_id"], errors="raise").astype(np.int64)
    sidecar = sidecar.drop_duplicates(list(KEY))
    live18 = live18.merge(sidecar[[*KEY, F2_COL]], on=list(KEY), how="left", validate="one_to_one")
    live18[F2_COL] = pd.to_numeric(live18[F2_COL], errors="coerce").fillna(0.0)
    live_prob = prob_lab.run_monthly_prob_head(live18, extra_cols=(F2_COL,))

    # 构造两大核心赛道：主推 S2（18 池，同大类双确认，score>=1.80）+ 独立精选角球 3 池（纯临场，score>=1.50）
    print("[3/5] 构造主推 S2、独立精选角球与 VIP 星标，并仅在 Dev 集标定 80 分起跳映射锚点...", flush=True)
    s0 = _filtered_picks(live_prob, 1.80)
    e0 = _filtered_picks(early18, 1.80)
    s2 = s0.merge(e0[["match_id", "mcat"]].rename(columns={"mcat": "e_mcat"}), on="match_id", how="inner")
    s2 = s2.loc[s2["mcat"].astype(str).eq(s2["e_mcat"].astype(str))].copy()
    s2["track_src"] = "主推S2"
    s2["vip_star"] = s2["cold_start"].astype(bool) | (s2["p_unb"].ge(0.66) & s2["ev"].ge(0.0))

    live_corner_pool = live_prob.loc[live_prob["market_key"].astype(str).isin(CORNER_MARKETS)].copy()
    corner = _filtered_picks(live_corner_pool, 1.50)
    corner["track_src"] = "精选角球"
    corner["vip_star"] = corner["cold_start"].astype(bool) | (corner["p_unb"].ge(0.66) & corner["ev"].ge(0.0))

    # 仅用 Dev 集（2023-24 ~ 2025-26）标定百分制 90 分锚点（约 P80~P85 分位，且取简洁 0.05 步长整数锚点防过拟合）
    s2_dev_scores = pd.to_numeric(s2.loc[s2["season"].isin(prob_lab.DEV_SEASONS), "score"], errors="coerce")
    cn_dev_scores = pd.to_numeric(corner.loc[corner["season"].isin(prob_lab.DEV_SEASONS), "score"], errors="coerce")
    s2_q80 = float(s2_dev_scores.quantile(0.80))
    cn_q80 = float(cn_dev_scores.quantile(0.80))
    # 简洁业务锚点：Dev 上取最接近 P80 的 0.05 整档（确保 90+ 约占 15%-20% 头部精英单）
    s2_anchor90 = round(s2_q80 * 20.0) / 20.0
    cn_anchor90 = round(cn_q80 * 20.0) / 20.0
    # 保证锚点严格大于门槛
    s2_anchor90 = max(s2_anchor90, 2.10)
    cn_anchor90 = max(cn_anchor90, 1.80)

    s2["board_score"] = _map_board_score(s2["score"].to_numpy(float), gate=1.80, p90_anchor=s2_anchor90)
    s2["board_tier"] = _bucket_label(s2["board_score"].to_numpy(float))
    corner["board_score"] = _map_board_score(corner["score"].to_numpy(float), gate=1.50, p90_anchor=cn_anchor90)
    corner["board_tier"] = _bucket_label(corner["board_score"].to_numpy(float))

    # 合并看板池：按合同键去重（保留主推 S2 优先）
    s2["_ckey"] = _contract(s2)
    corner["_ckey"] = _contract(corner)
    combined = pd.concat([s2, corner], ignore_index=True, sort=False).drop_duplicates("_ckey", keep="first")

    # 14 列标准汇总（Dev 周数按全量 Dev 销售周数）
    dev_live = live18.loc[live18["season"].isin(prob_lab.DEV_SEASONS)]
    dev_sd = pd.to_datetime(wave4._sale_day(dev_live))
    dev_iso = dev_sd.dt.isocalendar()
    dev_weeks = max(1, len(set(zip(dev_live["season"].astype(str), dev_iso.year.astype(int), dev_iso.week.astype(int)))))

    print("[4/5] 汇总 14 列标准表、80/85/90 分段标定、周内出单分布与 VIP 叠加...", flush=True)
    s2_u1 = s2.assign(stake=1.0)
    s2_vip = s2.assign(stake=np.where(s2["vip_star"], 1.5, 1.0))
    s2_star_only = s2.loc[s2["vip_star"]].assign(stake=1.0)
    cn_u1 = corner.assign(stake=1.0)
    comb_u1 = combined.assign(stake=1.0)
    comb_vip = combined.assign(stake=np.where(combined["vip_star"], 1.5, 1.0))
    # 方案：仅主推 S2 内用 VIP 1.5u 星标，独立角球保持 1.0u
    comb_s2vip = combined.assign(
        stake=np.where(combined["track_src"].eq("主推S2") & combined["vip_star"], 1.5, 1.0)
    )

    summary_rows = [
        prob_lab._eval_14col(s2_u1, dev_weeks, "主推 S2（均注 1.0u）"),
        prob_lab._eval_14col(s2_star_only, dev_weeks, "主推 S2 · VIP 星标子集（H0+F2）"),
        prob_lab._eval_14col(s2_vip, dev_weeks, "主推 S2 · VIP 包含式（1.5u/1.0u）"),
        prob_lab._eval_14col(cn_u1, dev_weeks, "独立角球 3 池（纯临场≥1.50，1.0u）"),
        prob_lab._eval_14col(comb_u1, dev_weeks, "合并看板 S2+角球（均注 1.0u）"),
        prob_lab._eval_14col(comb_s2vip, dev_weeks, "合并看板 S2+角球（仅S2叠VIP 1.5u）"),
        prob_lab._eval_14col(comb_vip, dev_weeks, "合并看板 S2+角球（全池叠VIP 1.5u）"),
    ]
    for r in summary_rows:
        r["table_row"] = r["name"]

    # 80-84 / 85-89 / 90+ 分段明细（Dev 与 2026-27 严格分列）
    tier_records = []
    for pool_name, df in (("主推S2", s2_u1), ("独立角球", cn_u1), ("合并看板(S2+角球)", comb_u1), ("合并看板+VIP(1.5u/1.0u)", comb_s2vip)):
        for split_name, split_mask in (
            ("Dev(23-26)", df["season"].isin(prob_lab.DEV_SEASONS)),
            ("2026-27", df["season"].eq(prob_lab.REF_SEASON)),
        ):
            sub = df.loc[split_mask]
            for tier in ("80-84", "85-89", "90+", "全部(80+)"):
                tdf = sub if tier == "全部(80+)" else sub.loc[sub["board_tier"].eq(tier)]
                m = _eval_bucket_metrics(tdf)
                vip_rate = round(float(tdf["vip_star"].mean() * 100.0), 1) if len(tdf) else 0.0
                tier_records.append({
                    "pool": pool_name,
                    "split": split_name,
                    "tier": tier,
                    "vip_star_pct": vip_rate,
                    **m,
                })
    tier_df = pd.DataFrame(tier_records)

    # 周一至周日每日出单分布（分别按 Dev 和 2026-27）
    wd_dev_s2 = _weekday_distribution(s2.loc[s2["season"].isin(prob_lab.DEV_SEASONS)], dev_live)
    wd_dev_comb = _weekday_distribution(combined.loc[combined["season"].isin(prob_lab.DEV_SEASONS)], dev_live)
    ref_live = live18.loc[live18["season"].eq(prob_lab.REF_SEASON)]
    wd_ref_s2 = _weekday_distribution(s2.loc[s2["season"].eq(prob_lab.REF_SEASON)], ref_live)
    wd_ref_comb = _weekday_distribution(combined.loc[combined["season"].eq(prob_lab.REF_SEASON)], ref_live)

    # 落盘输出
    print("[5/5] 落盘标定报告与 CSV 明细...", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tier_df.to_csv(OUT_DIR / "board_tier_calibration.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "board_summary_14col.csv", index=False, encoding="utf-8-sig")
    wd_dev_s2.to_csv(OUT_DIR / "weekday_dev_s2.csv", index=False, encoding="utf-8-sig")
    wd_dev_comb.to_csv(OUT_DIR / "weekday_dev_combined.csv", index=False, encoding="utf-8-sig")
    wd_ref_comb.to_csv(OUT_DIR / "weekday_2627_combined.csv", index=False, encoding="utf-8-sig")

    s2_slope = round(10.0 / (s2_anchor90 - 1.80), 2)
    cn_slope = round(10.0 / (cn_anchor90 - 1.50), 2)

    lines = [
        "# 会员看板产品化数值标定报告（菜 A）",
        "",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}（总耗时 `{time.perf_counter() - t0:.1f}s`）",
        "- 数据真源：现役干净版 `V3.2` 36 窗 `RawOOFStore`（早盘 `B0_early` + 临场 `V32_clean_base_live`），18 池、`R5+`、`hk ≥ 0.76`，逐窗严格因果前缀 `H0+F2`。",
        "- 标定原则：百分制锚点 **仅在 Dev（2023-24 ~ 2025-26）** 确定并取 `0.05` 整档，直接零改动外推到 `2026-27` 封存季验收。",
        "",
        "## 一、统一百分制映射方案（80 分起跳）",
        "",
        "采用单调分段线性映射 `board_score = clip(round(80 + (score - gate) * slope, 1), 80.0, 99.0)`，两条赛道各自对齐「入池门槛 = 80 分、Dev 约 P80 精英锚点 = 90 分」：",
        "",
        "| 赛道 | 入池门槛（80 分锚点） | Dev P80 原始分 | 推荐 90 分锚点 | 斜率 `slope` | 公式 |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
        f"| 主推 S2（18 池双确认） | `1.80` | `{s2_q80:.3f}` | `{s2_anchor90:.2f}` | `{s2_slope:.2f}` | `min(99, 80 + (score - 1.80) * {s2_slope:.2f})` |",
        f"| 独立精选角球 3 池（纯临场） | `1.50` | `{cn_q80:.3f}` | `{cn_anchor90:.2f}` | `{cn_slope:.2f}` | `min(99, 80 + (score - 1.50) * {cn_slope:.2f})` |",
        "",
        "- **档位展示建议**：`80–84`（稳健参考）、`85–89`（高信心主推）、`90+`（头部核心）；命中 `H0+F2` 时额外挂 **VIP 星标（建议 1.5u vs 普通 1.0u）**。",
        "",
        "## 二、核心方案 14 列总成绩对比（Dev 113 周 vs 2026-27 单列）",
        "",
        *prob_lab._format_table(summary_rows),
        "",
        "## 三、80–84 / 85–89 / 90+ 分段实测标定（Dev 与 2026-27 双口径）",
        "",
        "| 候选池 | 季段 | 百分制档位 | 注数 | VIP星标占比 | 不败率 | 去走胜率 | 净单位 | 实水PnL | 实际ROI | 最大实水回撤 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in tier_df.iterrows():
        lines.append(
            f"| {r['pool']} | {r['split']} | {r['tier']} | {int(r['bets'])} | {r['vip_star_pct']:.1f}% | "
            f"{r['unbeaten_pct']:.2f}% | {r['win_dec_pct']:.2f}% | {r['unit_sum']:+.2f}u | "
            f"{r['pnl_sum']:+.2f}u | {r['roi_pct']:+.2f}% | -{r['pnl_dd']:.2f}u |"
        )

    lines += [
        "",
        "## 四、周一至周日每日出单分布与空窗率（北京时间销售日）",
        "",
        "### Dev（2023-24 ~ 2025-26）：单轨 S2 vs 合并看板（S2 + 独立角球）",
        "",
        "| 星期 | 有赛日数 | S2总单 | S2有赛日均单 | S2有赛日空窗率 | 合并总单 | 合并有赛日均单 | 合并有赛日空窗率 | 合并单日最高 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i in range(len(wd_dev_s2)):
        rs, rc = wd_dev_s2.iloc[i], wd_dev_comb.iloc[i]
        lines.append(
            f"| {rs['weekday']} | {int(rs['match_days'])} | {int(rs['total_picks'])} | {rs['avg_on_match_day']:.2f} | "
            f"{rs['match_day_zero_pct']:.1f}% | {int(rc['total_picks'])} | {rc['avg_on_match_day']:.2f} | "
            f"{rc['match_day_zero_pct']:.1f}% | {int(rc['max_in_day'])} |"
        )

    lines += [
        "",
        "### 2026-27 封存季：单轨 S2 vs 合并看板（S2 + 独立角球）",
        "",
        "| 星期 | 有赛日数 | S2总单 | S2有赛日均单 | S2有赛日空窗率 | 合并总单 | 合并有赛日均单 | 合并有赛日空窗率 | 合并单日最高 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i in range(len(wd_ref_s2)):
        rs, rc = wd_ref_s2.iloc[i], wd_ref_comb.iloc[i]
        lines.append(
            f"| {rs['weekday']} | {int(rs['match_days'])} | {int(rs['total_picks'])} | {rs['avg_on_match_day']:.2f} | "
            f"{rs['match_day_zero_pct']:.1f}% | {int(rc['total_picks'])} | {rc['avg_on_match_day']:.2f} | "
            f"{rc['match_day_zero_pct']:.1f}% | {int(rc['max_in_day'])} |"
        )

    report_path = OUT_DIR / "calibration_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    meta = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "s2_anchor90": s2_anchor90,
        "s2_slope": s2_slope,
        "corner_anchor90": cn_anchor90,
        "corner_slope": cn_slope,
        "dev_weeks": dev_weeks,
    }
    (OUT_DIR / "calibration_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    print(f"DONE -> {report_path} ({meta['elapsed_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

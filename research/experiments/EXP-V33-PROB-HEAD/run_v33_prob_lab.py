"""V3.3 专家 P0 扫尾（S2_E_support / S2_PHYS_VETO）与盘口支持集约束 r/t 概率头逐月验证。

严格遵守：
- 复用现役 36 窗早盘 B0_early (eq6_z30) 与临场 T4_F09_F14_d991_live (eq6_z30) RawOOFStore；
- 左连主数据集补齐 team_played_min (R5+ 前 4 轮停推)、is_half、league、kickoff_utc；
- 严格按月窗时间顺序前缀拟合 r/t 概率头（decision_as_of_utc < cutoff & ready_at <= cutoff）；
- 严格采用 14 列单行固定模板（18 池、Dev 113 周 + 2026-27 单列）+ 4 周区块配对 Bootstrap + 校准核验；
- 预留 --sidecar-parquet / --extra-cols，支持 Track 3 筛出的 F1/F2/F5/F6 直接做 H0+F 嵌套 PK。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.core.raw_oof_store import (
    RawOOFStore,
    combine_spec_component_scores,
    combine_view_family_duals,
    compute_ref_scales_from_duals,
)
from model.core.pools import filter_pool
from model.core.settlement_probability_head import SettlementProbabilityHead, _settle_diff
from model.features.v32_new_features import KEY
from model.pipelines.paths import DATASETS_DIR

EARLY_OOF = ROOT / "research/experiments/EXP-V32-W1-BASELINE/pipeline/B0/oof.parquet"
EARLY_RAW = ROOT / "research/experiments/EXP-V32-W1-BASELINE/raw_oof"
EARLY_DS = DATASETS_DIR / "big5_v32_early1900_dataset.parquet"
EARLY_MODEL = "B0_early"

LIVE_OOF = ROOT / "research/experiments/EXP-V32-L3-PK/live/T4_F09_F14_d991/oof.parquet"
LIVE_RAW = ROOT / "research/experiments/EXP-V32-L3-PK/live/raw_oof"
LIVE_DS = DATASETS_DIR / "big5_v32_live_t20_dataset.parquet"
LIVE_MODEL = "T4_F09_F14_d991_live"

OUT_DIR = Path(__file__).resolve().parent / "outputs"
EQUAL_6FAM = {"lin_reg": 1.0, "cls_bt": 1.0, "krr_nys": 1.0, "lgb_reg": 1.0, "xgb_reg": 1.0, "lgb_cls": 1.0}
DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REF_SEASON = "2026-27"


def _choose_simple(frame: pd.DataFrame, gate: float, *, min_hk: float = 0.76) -> pd.DataFrame:
    """按固定水位与分数门槛每场取最高分 1 单，供离线概率头验证脚本自包含运行。"""
    if frame.empty:
        return frame.assign(stake=pd.Series(dtype=float))
    odds = pd.to_numeric(frame.get("exec_hk", frame["hk_odds"]), errors="coerce")
    score = pd.to_numeric(frame["score"], errors="coerce")
    picked = frame.loc[odds.ge(min_hk) & score.ge(gate)].copy()
    if picked.empty:
        return picked.assign(stake=pd.Series(dtype=float))
    picked = picked.sort_values(["score", "pair_id"], ascending=[False, True], kind="mergesort")
    picked = picked.drop_duplicates("match_id", keep="first").copy()
    picked["stake"] = 1.0
    return picked


def _load_track_with_raw_odd(
    raw_dir: Path, model_name: str, oof_path: Path, ds_path: Path, track: str,
) -> pd.DataFrame:
    """加载 36 窗 OOF，零泄露重放 eq6_z30 的 score_policy 与 score_raw_odd，并补齐轮次与决策时点。"""
    oof = pd.read_parquet(oof_path, use_threads=False)
    if "track" in oof.columns:
        oof = oof.loc[oof["track"].astype(str).eq(track)].copy()
    oof["match_id"] = pd.to_numeric(oof["match_id"], errors="raise").astype(np.int64)
    oof["season"] = oof["season"].astype(str)

    store = RawOOFStore(raw_dir)
    parts: list[pd.DataFrame] = []
    for wid in store.list_windows(model_name):
        loaded = store.load_window_raw(model_name, wid)
        valid = loaded["valid_raw"]
        cal = loaded["cal_tail_raw"]
        meta = loaded["metadata"]
        policy_parts, raw_parts = [], []
        for idx, comp in enumerate(meta["components"]):
            views = list(comp["views"])
            w = float(comp["weight"])
            cal_duals = {(v, f): cal[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=np.float64) for v in views for f in EQUAL_6FAM}
            scales = compute_ref_scales_from_duals(cal, cal_duals, views, EQUAL_6FAM, cal_rounds=meta.get("cal_rounds", []))
            va_duals = {(v, f): valid[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=np.float64) for v in views for f in EQUAL_6FAM}
            bundle = combine_view_family_duals(valid, va_duals, views, EQUAL_6FAM, scales, zpen_gamma=0.30, mkt_zcal=False, return_bundle=True)
            policy_parts.append((w, bundle["score_policy"]))
            raw_parts.append((w, bundle["score_raw_odd"]))
        out = valid[list(KEY)].copy()
        out["match_id"] = pd.to_numeric(out["match_id"], errors="raise").astype(np.int64)
        out["score"] = combine_spec_component_scores(policy_parts)
        out["score_raw_odd"] = combine_spec_component_scores(raw_parts)
        out["window_id"] = str(wid)
        parts.append(out)

    rep = pd.concat(parts, ignore_index=True).drop_duplicates(list(KEY))
    drop_cols = [c for c in ("score", "score_raw_odd", "window_id") if c in oof.columns]
    merged = oof.drop(columns=drop_cols).merge(rep, on=list(KEY), how="inner", validate="one_to_one")

    # 按需从主数据集补连轮次、半场、联赛、目标队与真实赛果成熟时间字段
    _ready_cols = ("ready_at", "actual_end_at", "label_available_at", "outcome_available_at")
    need_ds = [
        c for c in ("team_played_min", "league", "is_half", "target_team", "decision_as_of_utc", *_ready_cols)
        if c not in merged.columns
    ]
    if need_ds and ds_path.is_file():
        import pyarrow.parquet as pq
        avail = set(pq.read_schema(ds_path).names)
        read_cols = [c for c in need_ds if c in avail]
        if read_cols:
            ds = pd.read_parquet(ds_path, columns=[*KEY, *read_cols], use_threads=False)
            ds["match_id"] = pd.to_numeric(ds["match_id"], errors="raise").astype(np.int64)
            ds = ds.drop_duplicates(list(KEY))
            merged = merged.merge(ds, on=list(KEY), how="left", validate="one_to_one")

    merged["round_no"] = pd.to_numeric(merged["team_played_min"], errors="coerce") + 1
    ko = pd.to_datetime(merged["kickoff_utc"], format="mixed", utc=True)
    if "decision_as_of_utc" not in merged.columns or merged["decision_as_of_utc"].isna().all():
        if track == "live":
            merged["decision_as_of_utc"] = ko - pd.Timedelta(minutes=20)
        else:
            # 早盘 19:00 BJT（对应 11:00 UTC）覆盖至次日 12:00 BJT 销售日
            ko_bjt = ko.dt.tz_convert("Asia/Shanghai")
            sday = np.where(ko_bjt.dt.hour >= 12, ko_bjt.dt.normalize(), (ko_bjt - pd.Timedelta(days=1)).dt.normalize())
            merged["decision_as_of_utc"] = pd.to_datetime(sday).dt.tz_localize("Asia/Shanghai") + pd.Timedelta(hours=19)
            merged["decision_as_of_utc"] = merged["decision_as_of_utc"].dt.tz_convert("UTC")
    else:
        merged["decision_as_of_utc"] = pd.to_datetime(merged["decision_as_of_utc"], format="mixed", utc=True)
    # 比赛标签成熟时间在 kickoff+150min 与已有真实完赛/标签可用时间之间取保守最大值，绝不提前覆写。
    ready = ko + pd.Timedelta(minutes=150)
    for rcol in _ready_cols:
        if rcol in merged.columns:
            cand = pd.to_datetime(merged[rcol], format="mixed", utc=True, errors="coerce")
            ready = pd.Series(np.where(cand.notna() & (cand > ready), cand, ready), index=merged.index)
            ready = pd.to_datetime(ready, utc=True)
    merged["ready_at"] = ready
    return merged.reset_index(drop=True)


def _contract_key(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["match_id"].astype(str) + "|" + frame["market_key"].astype(str) + "|"
        + frame["side_tag"].astype(str) + "|" + frame["line"].astype(float).round(3).astype(str)
    )


def apply_e_support(picks: pd.DataFrame, early_pool: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """专家 P0.3：仅当早盘存在完全同合同且 score_raw_odd < 0 时否决；缺失/换线标 not_comparable 保留。"""
    peer = early_pool[["match_id", "market_key", "side_tag", "line", "score_raw_odd"]].copy()
    peer["ckey"] = _contract_key(peer)
    lookup = peer.groupby("ckey")["score_raw_odd"].min()
    out = picks.copy()
    out["ckey"] = _contract_key(out)
    out["early_raw_odd"] = out["ckey"].map(lookup)
    status = np.where(
        out["early_raw_odd"].isna(), "not_comparable",
        np.where(out["early_raw_odd"] < 0.0, "veto", "supported"),
    )
    out["e_support_status"] = status
    counts = {k: int((status == k).sum()) for k in ("supported", "not_comparable", "veto")}
    return out.loc[out["e_support_status"] != "veto"].copy(), out.loc[out["e_support_status"] == "veto"].copy(), counts


def _nonloss_interval(line: float, side: str, max_count: int = 80) -> tuple[int, float] | None:
    """计算非负整数计数盘口的不亏闭区间 [lo, hi]。"""
    good = [n for n in range(max_count + 1) if _settle_diff(float(n), float(line), side) >= 0.0]
    if not good:
        return None
    lo, hi = min(good), max(good)
    if good != list(range(lo, hi + 1)):
        return None
    return lo, (float("inf") if hi == max_count else float(hi))


def _count_constraint(row: pd.Series) -> tuple[str, int, float] | None:
    """将 total / team_total 合同解析为计数约束 (var, lo, hi)。"""
    kind = str(row.get("kind", "")).lower()
    mk = str(row.get("market_key", "")).lower()
    side = str(row.get("side_tag", "")).lower()
    if side not in {"over", "under"}:
        return None
    if kind not in {"total", "team_total"} and "total" not in mk:
        return None
    interval = _nonloss_interval(float(row["line"]), side)
    if interval is None:
        return None
    if kind == "team_total" or mk.startswith(("home_", "away_")) or "team" in mk:
        team = str(row.get("target_team", "")).lower()
        if mk.startswith("home_") or team in {"home", "主队", "主"}:
            var = "home"
        elif mk.startswith("away_") or team in {"away", "客队", "客"}:
            var = "away"
        else:
            return None
    else:
        var = "total"
    return var, interval[0], interval[1]


def phys_incompatible(first: pd.Series, second: pd.Series) -> bool | None:
    """精确判定同品类同时段两份计数合同是否存在共同不亏非负整数解 (x_H, x_A)。"""
    a, b = _count_constraint(first), _count_constraint(second)
    if a is None or b is None:
        return None
    va, lo_a, hi_a = a
    vb, lo_b, hi_b = b
    if va == vb:
        return max(lo_a, lo_b) > min(hi_a, hi_b)
    if va == "total" and vb in {"home", "away"}:
        return lo_b > hi_a
    if vb == "total" and va in {"home", "away"}:
        return lo_a > hi_b
    # home 与 away 非负计数互相独立，总可同时满足各自区间
    return False


def apply_phys_veto(picks: pd.DataFrame, live_pool: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """专家 P0.4：同场同品类同时段高分 (>=1.8) 逻辑合同两两检查，仅精确证明不相容时否决。"""
    high = live_pool.loc[live_pool["score"].ge(1.8) & live_pool["hk_odds"].ge(0.76)].copy()
    high["ckey"] = _contract_key(high)
    high = high.drop_duplicates("ckey")
    by_grp = {
        k: grp for k, grp in high.groupby(["match_id", "mcat", "is_half"], sort=False)
    }
    veto_ids: set[int] = set()
    for _, row in picks.iterrows():
        key = (row["match_id"], row["mcat"], row.get("is_half", 0))
        grp = by_grp.get(key)
        if grp is None or len(grp) < 2:
            continue
        r_ck = f"{row['match_id']}|{row['market_key']}|{row['side_tag']}|{round(float(row['line']), 3)}"
        for _, other in grp.iterrows():
            if other["ckey"] == r_ck:
                continue
            if phys_incompatible(row, other) is True:
                veto_ids.add(int(row["match_id"]))
                break
    mask = picks["match_id"].astype(np.int64).isin(veto_ids)
    return picks.loc[~mask].copy(), picks.loc[mask].copy()


def run_monthly_prob_head(
    live_pool: pd.DataFrame, extra_cols: Sequence[str] = (), min_matches: int = 200, c: float = 0.1,
) -> pd.DataFrame:
    """按真实月窗时间顺序，仅用严格历史前缀 (decision < cutoff & ready <= cutoff) 拟合 r/t 概率头。"""
    df = live_pool.copy()
    # 概率头必须消费严格奇对称的 score_raw_odd；仅缺列合成输入回退 score。
    z_col = "score_raw_odd" if "score_raw_odd" in df.columns else "score"
    df["z"] = pd.to_numeric(df[z_col], errors="coerce").astype(float)
    windows = sorted(df["window_id"].astype(str).unique())
    out_parts: list[pd.DataFrame] = []
    for wid in windows:
        valid = df.loc[df["window_id"].astype(str).eq(wid)].copy()
        cutoff = valid["decision_as_of_utc"].min()
        head = SettlementProbabilityHead(min_matches=min_matches, c=c)
        head.fit_prefix(df, cutoff=cutoff, extra_cols=extra_cols)
        pred = head.predict(valid, side=None, extra_cols=extra_cols)
        out_parts.append(pred)
    return pd.concat(out_parts, ignore_index=True)


def _sale_day(df: pd.DataFrame) -> pd.Series:
    """按北京时间 12:00 切日计算销售日（YYYY-MM-DD），自包含避免外部未定义依赖。"""
    ko = pd.to_datetime(df["kickoff_utc"], format="mixed", utc=True).dt.tz_convert("Asia/Shanghai")
    shifted = ko - pd.Timedelta(hours=12)
    return shifted.dt.strftime("%Y-%m-%d")


def _pk_metrics(df: pd.DataFrame) -> dict[str, float]:
    """向量化计算固定 1u 选单的 14 列所需核心统计指标。"""
    if df.empty:
        return {
            "bets": 0, "unbeaten_pct": 0.0, "win_dec_pct": 0.0, "unit_sum": 0.0,
            "sale_day_unit_dd": 0.0, "pnl_sum": 0.0, "sale_day_pnl_dd": 0.0,
            "roi_pct": 0.0, "longest_losing_bet_streak": 0, "longest_losing_sale_days": 0,
        }
    d = df.sort_values("kickoff_utc", kind="mergesort")
    u = pd.to_numeric(d["unit"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    hk = pd.to_numeric(d.get("exec_hk", d["hk_odds"]), errors="coerce").fillna(0.0).to_numpy(dtype=float)
    pnl = np.where(u > 0.0, u * hk, u)
    unb = float((u >= -1e-12).mean() * 100.0)
    dec = np.abs(u) > 1e-12
    win_dec = float((u[dec] > 0.0).mean() * 100.0) if dec.any() else 0.0
    # 逐单最长连黑
    cur_s = max_s = 0
    for val in u:
        if val < -1e-12:
            cur_s += 1
            if cur_s > max_s:
                max_s = cur_s
        elif val > 1e-12:
            cur_s = 0
    sdays = _sale_day(d)
    day_df = pd.DataFrame({"sday": sdays.to_numpy(), "u": u, "pnl": pnl}).groupby("sday", sort=True).sum()
    u_cum = day_df["u"].cumsum().to_numpy(dtype=float)
    p_cum = day_df["pnl"].cumsum().to_numpy(dtype=float)
    u_dd = float(np.max(np.maximum.accumulate(np.r_[0.0, u_cum]) - np.r_[0.0, u_cum]))
    p_dd = float(np.max(np.maximum.accumulate(np.r_[0.0, p_cum]) - np.r_[0.0, p_cum]))
    cur_d = max_d = 0
    for dv in day_df["pnl"].to_numpy(dtype=float):
        if dv < -1e-12:
            cur_d += 1
            if cur_d > max_d:
                max_d = cur_d
        elif dv > 1e-12:
            cur_d = 0
    return {
        "bets": int(len(u)),
        "unbeaten_pct": unb,
        "win_dec_pct": win_dec,
        "unit_sum": float(u.sum()),
        "sale_day_unit_dd": u_dd,
        "pnl_sum": float(pnl.sum()),
        "sale_day_pnl_dd": p_dd,
        "roi_pct": float(pnl.sum() / len(u) * 100.0),
        "longest_losing_bet_streak": int(max_s),
        "longest_losing_sale_days": int(max_d),
    }


def _active_weeks(df: pd.DataFrame) -> int:
    sday = pd.to_datetime(_sale_day(df))
    iso = sday.dt.isocalendar()
    return max(1, int(iso[["year", "week"]].drop_duplicates().shape[0]))


def _mcat_mix(picks: pd.DataFrame) -> str:
    n = len(picks)
    if n == 0:
        return "0.0% / 0.0% / 0.0%"
    vc = picks["mcat"].astype(str).value_counts()
    return f"{vc.get('goal', 0)/n*100:.1f}% / {vc.get('corner', 0)/n*100:.1f}% / {vc.get('card', 0)/n*100:.1f}%"


def _eval_14col(picks: pd.DataFrame, dev_weeks: int, name: str) -> dict[str, Any]:
    dev_pk = picks.loc[picks["season"].isin(DEV_SEASONS)]
    ref_pk = picks.loc[picks["season"].eq(REF_SEASON)]
    md = _pk_metrics(dev_pk)
    mr = _pk_metrics(ref_pk)
    s_pnls = {s: round(float(_pk_metrics(dev_pk.loc[dev_pk["season"].eq(s)])["pnl_sum"]), 2) for s in DEV_SEASONS}
    s_unb = {s: round(float(_pk_metrics(dev_pk.loc[dev_pk["season"].eq(s)])["unbeaten_pct"]), 1) for s in DEV_SEASONS}
    return {
        "name": name, "bets": int(md["bets"]), "wpw": round(float(md["bets"]) / dev_weeks, 2),
        "mix": _mcat_mix(dev_pk), "unbeaten_pct": round(float(md["unbeaten_pct"]), 2),
        "win_dec_pct": round(float(md["win_dec_pct"]), 2), "unit_sum": round(float(md["unit_sum"]), 1),
        "unit_dd": round(float(md["sale_day_unit_dd"]), 1), "pnl_sum": round(float(md["pnl_sum"]), 2),
        "pnl_dd": round(float(md["sale_day_pnl_dd"]), 2), "roi_pct": round(float(md["roi_pct"]), 2),
        "bet_streak": int(md["longest_losing_bet_streak"]), "day_streak": int(md["longest_losing_sale_days"]),
        "ref_unit": round(float(mr["unit_sum"]), 1), "ref_pnl": round(float(mr["pnl_sum"]), 2),
        "ref_bets": int(mr["bets"]), "s_pnls": s_pnls, "s_unb": s_unb,
        "all_3_pos": all(v > 0 for v in s_pnls.values()),
    }


def _paired_week_bootstrap(
    base_pk: pd.DataFrame, cand_pk: pd.DataFrame, all_dev_weeks: list[tuple[str, int, int]], reps: int = 2000, seed: int = 42,
) -> dict[str, str]:
    """按专家 P2.6：在每季内按 4 个销售周区块配对有放回重采样，报告 Δ不败率、ΔPnL、ΔROI 的 95% 区间。"""
    def _week_stats(df: pd.DataFrame) -> dict[tuple[str, int, int], np.ndarray]:
        if df.empty:
            return {}
        d = df.loc[df["season"].isin(DEV_SEASONS)].copy()
        if d.empty:
            return {}
        sday = pd.to_datetime(_sale_day(d))
        iso = sday.dt.isocalendar()
        u = d["unit"].astype(float).to_numpy()
        hk = d["hk_odds"].astype(float).to_numpy()
        pnl = np.where(u > 0, u * hk, u)
        unb = (u >= -1e-12).astype(float)
        d["_wkey"] = list(zip(d["season"].astype(str), iso["year"].astype(int), iso["week"].astype(int)))
        d["_unb"] = unb
        d["_pnl"] = pnl
        d["_n"] = 1.0
        agg = d.groupby("_wkey")[["_n", "_unb", "_pnl"]].sum()
        return {k: row for k, row in zip(agg.index, agg.to_numpy(dtype=float))}

    bw, cw = _week_stats(base_pk), _week_stats(cand_pk)
    # 按季划分连续 4 周区块
    blocks_by_season: list[list[list[tuple[str, int, int]]]] = []
    for s in DEV_SEASONS:
        sw = [w for w in all_dev_weeks if w[0] == s]
        blocks = [sw[i:i + 4] for i in range(0, len(sw), 4)]
        if blocks:
            blocks_by_season.append(blocks)

    rng = np.random.default_rng(seed)
    d_unb, d_pnl, d_roi = [], [], []
    for _ in range(reps):
        b_tot = np.zeros(3)
        c_tot = np.zeros(3)
        for blocks in blocks_by_season:
            picks_idx = rng.integers(0, len(blocks), size=len(blocks))
            for bi in picks_idx:
                for wk in blocks[bi]:
                    if wk in bw:
                        b_tot += bw[wk]
                    if wk in cw:
                        c_tot += cw[wk]
        if b_tot[0] > 0 and c_tot[0] > 0:
            d_unb.append((c_tot[1] / c_tot[0] - b_tot[1] / b_tot[0]) * 100.0)
            d_pnl.append(c_tot[2] - b_tot[2])
            d_roi.append((c_tot[2] / c_tot[0] - b_tot[2] / b_tot[0]) * 100.0)
    if not d_unb:
        return {"d_unb": "-", "d_pnl": "-", "d_roi": "-"}
    def _ci(arr: list[float], suf: str) -> str:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return f"[{lo:+.2f}{suf}, {hi:+.2f}{suf}]"
    return {"d_unb": _ci(d_unb, "pp"), "d_pnl": _ci(d_pnl, "u"), "d_roi": _ci(d_roi, "pp")}


def _calibration_metrics(df: pd.DataFrame) -> dict[str, float]:
    """计算真 y_unb 的 Brier / LogLoss 与合法状态 NLL（仅在非 cold_start 的 Dev 行上计算）。"""
    sub = df.loc[df["season"].isin(DEV_SEASONS) & (~df["cold_start"].astype(bool)) & df["p_unb"].notna()].copy()
    if sub.empty:
        return {"n": 0, "brier_unb": np.nan, "logloss_unb": np.nan, "state_nll": np.nan, "mean_p_unb": np.nan, "emp_unb": np.nan}
    y_unb = (sub["unit"].astype(float) >= -1e-12).astype(float).to_numpy()
    p = np.clip(sub["p_unb"].astype(float).to_numpy(), 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((p - y_unb) ** 2))
    ll = float(-np.mean(y_unb * np.log(p) + (1.0 - y_unb) * np.log(1.0 - p)))
    nll_list = []
    for u, st_map in zip(sub["unit"].astype(float), sub["states"]):
        u_key = 0.0 if abs(u) < 1e-9 else round(float(u) * 2) / 2.0
        prob = float(st_map.get(u_key, 1e-6)) if isinstance(st_map, dict) else 1e-6
        nll_list.append(-np.log(max(prob, 1e-6)))
    return {
        "n": int(len(sub)), "brier_unb": round(brier, 5), "logloss_unb": round(ll, 5),
        "state_nll": round(float(np.mean(nll_list)), 5),
        "mean_p_unb": round(float(np.mean(p) * 100.0), 2),
        "emp_unb": round(float(np.mean(y_unb) * 100.0), 2),
    }


def _format_table(rows: list[dict[str, Any]]) -> list[str]:
    hdr = "| 方案 / 版本 | 注数 | 周均单数 | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日 | 2026-27 纯 unit |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    out = [hdr, sep]
    valid = [r for r in rows if r["bets"] >= 300] or rows
    best = {
        "unbeaten_pct": max(r["unbeaten_pct"] for r in valid),
        "win_dec_pct": max(r["win_dec_pct"] for r in valid),
        "unit_sum": max(r["unit_sum"] for r in valid),
        "unit_dd": min(r["unit_dd"] for r in valid),
        "pnl_sum": max(r["pnl_sum"] for r in valid),
        "pnl_dd": min(r["pnl_dd"] for r in valid),
        "roi_pct": max(r["roi_pct"] for r in valid),
        "bet_streak": min(r["bet_streak"] for r in valid),
        "day_streak": min(r["day_streak"] for r in valid),
        "ref_unit": max(r["ref_unit"] for r in valid),
    }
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
            f"| {_b(s_unb, ok and r['unbeaten_pct'] == best['unbeaten_pct'])} "
            f"| {_b(s_wd, ok and r['win_dec_pct'] == best['win_dec_pct'])} "
            f"| {_b(s_u, ok and r['unit_sum'] == best['unit_sum'])} "
            f"| {_b(s_udd, ok and r['unit_dd'] == best['unit_dd'])} "
            f"| {_b(s_pnl, ok and r['pnl_sum'] == best['pnl_sum'])} "
            f"| {_b(s_pdd, ok and r['pnl_dd'] == best['pnl_dd'])} "
            f"| {_b(s_roi, ok and r['roi_pct'] == best['roi_pct'])} "
            f"| {_b(str(r['bet_streak']), ok and r['bet_streak'] == best['bet_streak'])} "
            f"| {_b(str(r['day_streak']), ok and r['day_streak'] == best['day_streak'])} "
            f"| {_b(s_ref, ok and r['ref_unit'] == best['ref_unit'])} |"
        )
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V3.3 P0 扫尾与 r/t 概率头逐月验证")
    parser.add_argument("--sidecar-parquet", type=Path, default=None, help="可选新特征旁路 Parquet")
    parser.add_argument("--extra-cols", type=str, default="", help="逗号分隔新特征列名")
    parser.add_argument("--out-name", type=str, default="v33_prob_head_report.md", help="输出报告文件名")
    args = parser.parse_args(argv)
    extra_cols = [c.strip() for c in args.extra_cols.split(",") if c.strip()]

    t0 = time.perf_counter()
    print("[1/5] 加载并零泄露重放 36 窗早/临 RawOOF（eq6_z30，含 score_raw_odd）...", flush=True)
    early_df = _load_track_with_raw_odd(EARLY_RAW, EARLY_MODEL, EARLY_OOF, EARLY_DS, "early")
    live_df = _load_track_with_raw_odd(LIVE_RAW, LIVE_MODEL, LIVE_OOF, LIVE_DS, "live")
    p18_e = filter_pool(early_df, "excl_corner_hcap")
    p18_l = filter_pool(live_df, "excl_corner_hcap")

    if args.sidecar_parquet and extra_cols:
        sc = pd.read_parquet(args.sidecar_parquet, use_threads=False)
        sc["match_id"] = pd.to_numeric(sc["match_id"], errors="raise").astype(np.int64)
        sc = sc.drop_duplicates(list(KEY))
        p18_l = p18_l.merge(sc[[*KEY, *extra_cols]], on=list(KEY), how="left", validate="one_to_one")
        for c in extra_cols:
            p18_l[c] = pd.to_numeric(p18_l[c], errors="coerce").fillna(0.0)

    dev_p18 = p18_l.loc[p18_l["season"].isin(DEV_SEASONS)]
    dev_weeks = _active_weeks(dev_p18)
    sday_all = pd.to_datetime(_sale_day(dev_p18))
    iso_all = sday_all.dt.isocalendar()
    all_dev_week_keys = sorted(set(zip(dev_p18["season"].astype(str), iso_all["year"].astype(int), iso_all["week"].astype(int))))

    print(f"[2/5] 逐月严格因果前缀拟合 r/t 二头概率头 (extra_cols={extra_cols or 'none'})...", flush=True)
    p18_l_prob = run_monthly_prob_head(p18_l, extra_cols=extra_cols)
    cal_all = _calibration_metrics(p18_l_prob)

    print("[3/5] 构造旧 S2、新版 S2(same_category_swap) 及专家 P0 扫尾规则...", flush=True)
    pk_e = _choose_simple(p18_e, 1.8, min_hk=0.76)
    pk_e = pk_e.loc[pk_e["round_no"].ge(5)].copy()
    pk_l = _choose_simple(p18_l_prob, 1.8, min_hk=0.76)
    pk_l = pk_l.loc[pk_l["round_no"].ge(5)].copy()

    e_info = pk_e[["match_id", "mcat"]].rename(columns={"mcat": "e_mcat"})
    s2_old = pk_l.merge(e_info, on="match_id", how="inner")
    s2_new = s2_old.loc[s2_old["mcat"].astype(str) == s2_old["e_mcat"].astype(str)].copy()

    # P0 扫尾（基于新版 S2；早盘保留完整 score_raw_odd 字段）
    s2_e_sup, s2_e_veto, e_sup_counts = apply_e_support(s2_new, early_df)
    s2_phys, s2_phys_veto = apply_phys_veto(s2_new, p18_l_prob)

    print("[4/5] 评估 r/t 概率头在 S2 上的 veto 门控与同场 EV 重排...", flush=True)
    tag = "H0" if not extra_cols else f"H0+{'+'.join(extra_cols)}"
    # 冷启动月（cold_start=True）严格按专家规范维持基线保留，不误杀
    cs_mask = s2_new["cold_start"].astype(bool)
    h_ev0 = s2_new.loc[cs_mask | (s2_new["ev"] >= 0.0)].copy()
    h_p64_ev0 = s2_new.loc[cs_mask | ((s2_new["p_unb"] >= 0.64) & (s2_new["ev"] >= 0.0))].copy()
    h_p66_ev0 = s2_new.loc[cs_mask | ((s2_new["p_unb"] >= 0.66) & (s2_new["ev"] >= 0.0))].copy()
    h_p68_ev0 = s2_new.loc[cs_mask | ((s2_new["p_unb"] >= 0.68) & (s2_new["ev"] >= 0.0))].copy()

    # 第二阶段：同场原候选池（score>=1.8, hk>=0.76, 同大类资格）内按 EV 重排
    cand_pool = p18_l_prob.loc[
        p18_l_prob["round_no"].ge(5) & p18_l_prob["score"].ge(1.8) & p18_l_prob["hk_odds"].ge(0.76)
    ].merge(e_info, on="match_id", how="inner")
    cand_pool = cand_pool.loc[cand_pool["mcat"].astype(str) == cand_pool["e_mcat"].astype(str)].copy()

    def _rerank_ev(pool: pd.DataFrame, min_p_unb: float) -> pd.DataFrame:
        ok = pool["cold_start"].astype(bool) | ((pool["p_unb"] >= min_p_unb) & (pool["ev"] >= 0.0))
        sub = pool.loc[ok].copy()
        sub["_rank_ev"] = np.where(sub["cold_start"].astype(bool), sub["score"], sub["ev"])
        sub = sub.sort_values(["_rank_ev", "score", "market_key", "line"], ascending=[False, False, True, True], kind="stable")
        return sub.drop_duplicates("match_id", keep="first").reset_index(drop=True)

    h_rr_ev = _rerank_ev(cand_pool, 0.0)
    h_rr_p64 = _rerank_ev(cand_pool, 0.64)
    h_rr_p66 = _rerank_ev(cand_pool, 0.66)

    cands: list[tuple[str, pd.DataFrame]] = [
        ("旧 S2 基线（含跨类换盘）", s2_old),
        ("**新版 S2 (same_category_swap)**", s2_new),
        ("P0: S2 + S2_E_support（早盘同合同不反对）", s2_e_sup),
        ("P0: S2 + S2_PHYS_VETO（同场物理矛盾否决）", s2_phys),
        (f"{tag}: S2 + EV ≥ 0", h_ev0),
        (f"{tag}: S2 + P_unb ≥ 0.64 & EV ≥ 0", h_p64_ev0),
        (f"{tag}: S2 + P_unb ≥ 0.66 & EV ≥ 0（专家预注册）", h_p66_ev0),
        (f"{tag}: S2 + P_unb ≥ 0.68 & EV ≥ 0", h_p68_ev0),
        (f"{tag}: 同场候选按 EV 重排 (EV ≥ 0)", h_rr_ev),
        (f"{tag}: 同场候选按 EV 重排 (P_unb ≥ 0.64)", h_rr_p64),
        (f"{tag}: 同场候选按 EV 重排 (P_unb ≥ 0.66)", h_rr_p66),
    ]
    rows = [_eval_14col(df, dev_weeks, nm) for nm, df in cands]
    cal_s2 = _calibration_metrics(s2_new)

    print("[5/5] 计算 4 周区块配对 Bootstrap 95% 区间并落盘报告...", flush=True)
    lines = [
        f"# V3.3 P0 扫尾与 r/t 概率头逐月验证报告（{tag}）",
        "",
        f"- 完工时间：{time.strftime('%Y-%m-%d %H:%M:%S')}，耗时 `{time.perf_counter() - t0:.1f}s`，`extra_cols={extra_cols or 'none'}`。",
        f"- 严格口径：36 窗早/临现役 `eq6_z30`、18 池、`R5+`、`hk ≥ 0.76`、`score ≥ 1.8`，逐月严格历史前缀拟合 `r/t` 概率头（冷启动 `<200` 场保持基线不误杀）。",
        f"- P0 触发明细：`S2_E_support` `{e_sup_counts}`（删 `{len(s2_e_veto)}` 单）；`S2_PHYS_VETO` 删 `{len(s2_phys_veto)}` 单。",
        f"- 概率校准核验（Dev 非冷启动）：全 18 池（`n={cal_all['n']}`）`Brier(y_unb)={cal_all['brier_unb']}`、`LogLoss={cal_all['logloss_unb']}`、`StateNLL={cal_all['state_nll']}`（预测均不败 `{cal_all['mean_p_unb']}%` vs 实测 `{cal_all['emp_unb']}%`）；S2 赢家子集（`n={cal_s2['n']}`）`Brier={cal_s2['brier_unb']}`（预测均不败 `{cal_s2['mean_p_unb']}%` vs 实测 `{cal_s2['emp_unb']}%`）。",
        "",
        "## 一、14 列单行固定总表",
        "",
        *_format_table(rows),
        "",
        "## 二、三季稳定性 & 4 周区块配对 Bootstrap 95% 区间（对比新版 S2）",
        "",
    ]
    for (nm, df), r in zip(cands, rows):
        sp = " / ".join(f"{k}:{v:+.1f}u({r['s_unb'][k]:.1f}%)" for k, v in r["s_pnls"].items())
        ci_txt = ""
        if df is not s2_new and df is not s2_old:
            ci = _paired_week_bootstrap(s2_new, df, all_dev_week_keys, reps=2000)
            ci_txt = f" | 95%CI: Δ不败{ci['d_unb']} ΔPnL{ci['d_pnl']} ΔROI{ci['d_roi']}"
        lines.append(
            f"- {nm}：注 `{r['bets']}`（周均 `{r['wpw']}`），不败 `{r['unbeaten_pct']:.2f}%`，实水 `{r['pnl_sum']:+.2f}u`（ROI `{r['roi_pct']:.2f}%`，DD `{r['pnl_dd']:.2f}u`），"
            f"`26-27` `{r['ref_unit']:+.1f}`（`{r['ref_bets']}`单 `{r['ref_pnl']:+.2f}u`），三季全正=`{r['all_3_pos']}` | {sp}{ci_txt}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / args.out_name
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"报告已写入：{out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

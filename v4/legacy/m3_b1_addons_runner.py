"""M3.01 Step B：三副线（ww_win_dd / jc_big5_2x1 / zc_leadgen）新协议 B1 基线运行器。

核心保证：
1. 严格只读冻结输入（research/experiments/EXP-JC-v32-FULL-ECO/input/jc.parquet 与 zc.parquet），不碰 main / active.json / model/ 或生产写库。
2. 赛季规范化为 2022-23..2025-26（Dev）与 2026-27（独立只读压测，严禁进训练/校准/选参）。
3. 三副线独立主尺：
   - ww_win_dd：外盘早盘胜/双平（ticket_hit_rate / winning_active_day_rate / ticket_return，仅研究）
   - jc_big5_2x1：竞彩五大 2 串 1 固定 1000 元（主尺 returns -> stability，命中率仅诊断）
   - zc_leadgen：14 场期级 RJ9 / SFC14（golden_issue_hit_rate / longest_no_win_issue_streak / cost_per_winning_issue，严禁未来滚存）
4. 汇总评估接线 v4/infrastructure/fast_bootstrap.py 与 v4/legacy/m3_eval_cards.py，落盘隔离到 output/v4/m3_01_b1/addons/。
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from v4.infrastructure.fast_bootstrap import paired_cluster_bootstrap
from v4.legacy.m3_b1_pipeline import guard_fit_seasons
from v4.legacy.m3_eval_cards import build_eval_card, render_eval_card
from v4.legacy.m3_protocol import COMPARISON_SEASONS, DEV_SEASONS, STRESS_SEASON, load_protocol, protocol_semantic_sha256
from v4.prediction.model_adapters import LightGBMAdapter, LogisticAdapter, RidgeAdapter

UTC = timezone.utc
JC_PARQUET = ROOT / "research" / "experiments" / "EXP-JC-v32-FULL-ECO" / "input" / "jc.parquet"
ZC_PARQUET = ROOT / "research" / "experiments" / "EXP-JC-v32-FULL-ECO" / "input" / "zc.parquet"
OUT_ROOT = ROOT / "output" / "v4" / "m3_01_b1" / "addons"
SEED = 37
SEASON_MAP = {
    "22/23": "2022-23", "2022-23": "2022-23",
    "23/24": "2023-24", "2023-24": "2023-24",
    "24/25": "2024-25", "2024-25": "2024-25",
    "25/26": "2025-26", "2025-26": "2025-26",
    "26/27": "2026-27", "2026-27": "2026-27",
}


def _norm_season(val: str | None, date_str: str | None) -> str | None:
    if val in SEASON_MAP:
        return SEASON_MAP[val]
    if date_str and len(date_str) >= 7:
        y, m = int(date_str[:4]), int(date_str[5:7])
        sy = y if m >= 7 else y - 1
        cand = f"{sy}-{str(sy + 1)[2:]}"
        if cand in set(DEV_SEASONS) | {STRESS_SEASON}:
            return cand
    return None


def _implied_3way(h: np.ndarray, d: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    inv_h = np.where((h > 1.0) & np.isfinite(h), 1.0 / h, np.nan)
    inv_d = np.where((d > 1.0) & np.isfinite(d), 1.0 / d, np.nan)
    inv_a = np.where((a > 1.0) & np.isfinite(a), 1.0 / a, np.nan)
    tot = inv_h + inv_d + inv_a
    ph = np.where(tot > 0, inv_h / tot, np.nan)
    pd = np.where(tot > 0, inv_d / tot, np.nan)
    pa = np.where(tot > 0, inv_a / tot, np.nan)
    return ph, pd, pa


def _build_match_features(df: pl.DataFrame) -> np.ndarray:
    """从冻结早盘赔率与 Elo 构造纯因果、零泄漏数值特征矩阵（缺失用 0 + 显式 mask）。"""
    def _col(name: str) -> np.ndarray:
        if name not in df.columns:
            return np.full(df.height, np.nan, dtype=np.float64)
        return df[name].cast(pl.Float64, strict=False).to_numpy()

    wh, wd, wa = _col("ww_h"), _col("ww_d"), _col("ww_a")
    ph, pd, pa = _implied_3way(wh, wd, wa)
    oh, od, oa = _col("ww_open_h"), _col("ww_open_d"), _col("ww_open_a")
    oph, opd, opa = _implied_3way(oh, od, oa)
    ch, cd, ca = _col("crown_h"), _col("crown_d"), _col("crown_a")
    cph, cpd, cpa = _implied_3way(ch, cd, ca)
    pnh, pnd, pna = _col("pinnacle_h"), _col("pinnacle_d"), _col("pinnacle_a")
    pph, ppd, ppa = _implied_3way(pnh, pnd, pna)

    ah_line = _col("ww_ah_line")
    tot_line = _col("ww_total_line")
    elo = _col("club_elo_diff")
    has_elo = np.isfinite(elo).astype(np.float64)
    has_pin = np.isfinite(pph).astype(np.float64)
    has_crn = np.isfinite(cph).astype(np.float64)

    feats = np.column_stack(
        [
            ph, pd, pa, ph - pa, np.maximum(ph, pa),
            ph - oph, pd - opd, pa - opa,
            cph - ph, pph - ph,
            ah_line, tot_line, elo / 400.0,
            has_elo, has_pin, has_crn,
        ]
    )
    return np.ascontiguousarray(np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float64)


def _fit_predict_multiclass(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, *, seed: int) -> np.ndarray:
    """单线程确定性 3 分类概率（主胜=0 / 平=1 / 客胜=2），严格固定 seed。"""
    mu = x_tr.mean(axis=0)
    sd = np.where(x_tr.std(axis=0) > 1e-8, x_tr.std(axis=0), 1.0)
    clf = LogisticRegression(C=0.5, solver="lbfgs", max_iter=500, random_state=seed)
    clf.fit((x_tr - mu) / sd, y_tr)
    probs = clf.predict_proba((x_te - mu) / sd)
    out = np.zeros((len(x_te), 3), dtype=np.float64)
    for idx, cls in enumerate(clf.classes_):
        out[:, int(cls)] = probs[:, idx]
    return out


def _run_ww_and_jc(protocol_sha: str) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    raw = pl.read_parquet(JC_PARQUET)
    # 过滤取消场与无比分场，规范赛季与 Int64 ID
    rows = []
    seasons_col = raw["season"].to_list()
    dates_col = raw["decision_date"].cast(pl.String).to_list()
    norm_seasons = [_norm_season(s, d) for s, d in zip(seasons_col, dates_col)]
    df = raw.with_columns(
        pl.Series("norm_season", norm_seasons),
        pl.col("main_fixture_id").cast(pl.Int64, strict=False).alias("fid"),
        pl.col("decision_date").cast(pl.String).str.slice(0, 10).alias("sales_day"),
        pl.col("decision_date").cast(pl.String).str.slice(0, 7).alias("ym"),
    ).filter(
        pl.col("norm_season").is_not_null()
        & pl.col("fid").is_not_null()
        & pl.col("home_goals").is_not_null()
        & pl.col("away_goals").is_not_null()
        & (pl.col("is_cancel").fill_null(0) == 0)
        & pl.col("ww_h").is_finite() & (pl.col("ww_h") > 1.0)
        & pl.col("ww_d").is_finite() & (pl.col("ww_d") > 1.0)
        & pl.col("ww_a").is_finite() & (pl.col("ww_a") > 1.0)
    ).sort(["sales_day", "fid"])

    x_all = _build_match_features(df)
    hg = df["home_goals"].to_numpy().astype(np.int64)
    ag = df["away_goals"].to_numpy().astype(np.int64)
    # 0=主胜, 1=平, 2=客胜
    y3 = np.where(hg > ag, 0, np.where(hg == ag, 1, 2)).astype(np.int64)
    yms = df["ym"].to_list()
    seasons = df["norm_season"].to_list()
    days = df["sales_day"].to_list()
    fids = df["fid"].to_numpy().astype(np.int64)
    domains = df["domain"].fill_null("other").to_list()
    league_names = df["league_name"].fill_null("").to_list()
    ww_h = df["ww_h"].to_numpy().astype(np.float64)
    ww_d = df["ww_d"].to_numpy().astype(np.float64)
    ww_a = df["ww_a"].to_numpy().astype(np.float64)
    jc_h = df["cutoff_had_h"].cast(pl.Float64, strict=False).to_numpy()
    jc_d = df["cutoff_had_d"].cast(pl.Float64, strict=False).to_numpy()
    jc_a = df["cutoff_had_a"].cast(pl.Float64, strict=False).to_numpy()

    all_yms = sorted(set(yms))
    dev_yms = [ym for ym in all_yms if any(seasons[i] in DEV_SEASONS for i, m in enumerate(yms) if m == ym)]
    stress_yms = [ym for ym in all_yms if any(seasons[i] == STRESS_SEASON for i, m in enumerate(yms) if m == ym)]

    # 按月滚动生成全量 3 分类 OOF（严格早于当月；26/27 锁定在 <=2025-26 拟合模型）
    oof_probs = np.full((df.height, 3), np.nan, dtype=np.float64)
    ym_arr = np.array(yms)
    season_arr = np.array(seasons)
    for role, target_yms in (("dev", dev_yms), ("stress", stress_yms)):
        for ym in target_yms:
            val_idx = np.flatnonzero((ym_arr == ym) & (season_arr == STRESS_SEASON if role == "stress" else np.isin(season_arr, list(DEV_SEASONS))))
            if len(val_idx) == 0:
                continue
            if role == "stress":
                tr_idx = np.flatnonzero(np.isin(season_arr, list(DEV_SEASONS)))
            else:
                tr_idx = np.flatnonzero((ym_arr < ym) & np.isin(season_arr, list(DEV_SEASONS)))
            if len(tr_idx) < 300:
                continue
            guard_fit_seasons(sorted(set(season_arr[tr_idx].tolist())), role="train")
            guard_fit_seasons(sorted(set(season_arr[val_idx].tolist())), role="stress_read" if role == "stress" else "dev_selection")
            oof_probs[val_idx] = _fit_predict_multiclass(x_all[tr_idx], y3[tr_idx], x_all[val_idx], seed=SEED)

    valid_mask = np.isfinite(oof_probs[:, 0])

    # ---------- 1) WW 外盘早盘胜/双平（big5 + 全部有外盘合法场） ----------
    ww_opps = []
    for i in np.flatnonzero(valid_mask):
        ph, pd, pa = oof_probs[i]
        # 选最高概率主胜/客胜（概率 >= 0.62，赔率 >= 1.35）或双平（p_draw >= 0.34，赔率 >= 2.80）
        cand_pick = None
        if ph >= pa and ph >= 0.62 and ww_h[i] >= 1.35:
            cand_pick = ("win_h", float(ph), float(ww_h[i]), bool(y3[i] == 0))
        elif pa > ph and pa >= 0.62 and ww_a[i] >= 1.35:
            cand_pick = ("win_a", float(pa), float(ww_a[i]), bool(y3[i] == 2))
        elif pd >= 0.34 and ww_d[i] >= 2.80:
            cand_pick = ("draw", float(pd), float(ww_d[i]), bool(y3[i] == 1))

        sel = cand_pick is not None
        outcome = cand_pick[3] if sel else bool(y3[i] == int(np.argmax(oof_probs[i])))
        event = "double_draw" if (cand_pick is not None and cand_pick[0] == "draw") or (cand_pick is None and int(np.argmax(oof_probs[i])) == 1) else "win"
        payoff = (cand_pick[2] - 1.0 if cand_pick[3] else -1.0) if sel else None
        arm = {"selected": sel, "payoff": payoff, "score": float(max(ph, pd, pa))}
        dom = "big5" if domains[i] == "M1" else "non_big5"
        comp = "cup" if any(k in league_names[i] for k in ("杯", "欧冠", "欧联", "欧协")) else "league"
        ww_opps.append(
            {
                "unit_id": int(fids[i]),
                "opportunity_id": f"ww_{int(fids[i])}_{i}",
                "sales_day": days[i],
                "season": seasons[i],
                "domain": dom,
                "competition": comp,
                "event": event,
                "outcome": outcome,
                "baseline": arm,
                "candidate": arm,
            }
        )

    ww_dir = OUT_ROOT / "ww_win_dd"
    ww_dir.mkdir(parents=True, exist_ok=True)
    ww_card = build_eval_card("ww_win_dd", ww_opps)
    (ww_dir / "eval_card.json").write_text(render_eval_card(ww_card), encoding="utf-8")
    (ww_dir / "eval_card.md").write_text(render_eval_card(ww_card, format="markdown"), encoding="utf-8")

    # ---------- 2) JC 五大 2 串 1（固定 1000 元，主尺 returns -> stability，命中率仅诊断） ----------
    day_big5_legs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i in np.flatnonzero(valid_mask):
        if domains[i] != "M1":
            continue
        if not (np.isfinite(jc_h[i]) and jc_h[i] > 1.0 and np.isfinite(jc_a[i]) and jc_a[i] > 1.0):
            continue
        ph, pd, pa = oof_probs[i]
        if ph >= pa:
            best_p, best_odds, best_hit = float(ph), float(jc_h[i]), bool(y3[i] == 0)
        else:
            best_p, best_odds, best_hit = float(pa), float(jc_a[i]), bool(y3[i] == 2)
        ev = best_p * best_odds - 1.0
        day_big5_legs[days[i]].append(
            {
                "fid": int(fids[i]), "season": seasons[i], "day": days[i],
                "p": best_p, "odds": best_odds, "hit": best_hit, "ev": ev,
            }
        )

    jc_opps = []
    ticket_id = 1
    for day in sorted(day_big5_legs):
        legs = sorted(day_big5_legs[day], key=lambda x: (-x["p"], x["fid"]))
        if len(legs) < 2:
            continue
        # 同日选最高把握 2 腿组成 1 张 2×1 票（过滤低赔/负期望阈值）
        l1, l2 = legs[0], legs[1]
        combo_p = l1["p"] * l2["p"]
        combo_odds = l1["odds"] * l2["odds"]
        sel = (combo_p >= 0.38) and (combo_odds >= 2.0)
        hit = bool(l1["hit"] and l2["hit"])
        stake = 1000.0
        payoff = (stake * (combo_odds - 1.0) if hit else -stake) if sel else None
        arm = {"selected": sel, "payoff": payoff, "stake": stake if sel else None, "score": combo_p}
        jc_opps.append(
            {
                "unit_id": int(l1["fid"] * 10 + (ticket_id % 9)),
                "opportunity_id": f"jc2x1_{day}_{l1['fid']}_{l2['fid']}",
                "sales_day": day,
                "season": l1["season"],
                "domain": "big5",
                "competition": "league",
                "outcome": hit,
                "baseline": arm,
                "candidate": arm,
            }
        )
        ticket_id += 1

    jc_dir = OUT_ROOT / "jc_big5_2x1"
    jc_dir.mkdir(parents=True, exist_ok=True)
    jc_card = build_eval_card("jc_big5_2x1", jc_opps)
    (jc_dir / "eval_card.json").write_text(render_eval_card(jc_card), encoding="utf-8")
    (jc_dir / "eval_card.md").write_text(render_eval_card(jc_card, format="markdown"), encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 2)
    ww_summary = {
        "product": "ww_win_dd",
        "protocol_sha256": protocol_sha,
        "dev_eligible": ww_card["dev"]["total"]["eligible"],
        "dev_total": ww_card["dev"]["total"]["candidate"],
        "v34_comparison_total": ww_card["v34_comparison"]["total"]["candidate"],
        "stress_2627_readonly": ww_card["stress"]["total"]["candidate"],
        "by_season": {k: v["candidate"] for k, v in ww_card["dev"]["seasons"].items()},
        "elapsed_s": elapsed,
    }
    jc_summary = {
        "product": "jc_big5_2x1",
        "protocol_sha256": protocol_sha,
        "priority": ["returns", "stability"],
        "dev_eligible": jc_card["dev"]["total"]["eligible"],
        "dev_total": jc_card["dev"]["total"]["candidate"],
        "v34_comparison_total": jc_card["v34_comparison"]["total"]["candidate"],
        "stress_2627_readonly": jc_card["stress"]["total"]["candidate"],
        "by_season": {k: v["candidate"] for k, v in jc_card["dev"]["seasons"].items()},
        "elapsed_s": elapsed,
    }
    return ww_summary, jc_summary


def _run_zc(protocol_sha: str) -> dict[str, Any]:
    """ZC 14 场期级 RJ9 / SFC14 B1 基线（严格隔离未来滚存，按 sale_end_utc - 3h 截断）。"""
    t0 = time.perf_counter()
    raw = pl.read_parquet(ZC_PARQUET)
    seasons_col = raw["season"].to_list()
    dates_col = raw["decision_date"].cast(pl.String).to_list()
    norm_seasons = [_norm_season(s, d) for s, d in zip(seasons_col, dates_col)]
    df = raw.with_columns(
        pl.Series("norm_season", norm_seasons),
        pl.col("decision_date").cast(pl.String).str.slice(0, 10).alias("sales_day"),
        pl.col("decision_date").cast(pl.String).str.slice(0, 7).alias("ym"),
    ).filter(
        pl.col("norm_season").is_not_null()
        & pl.col("draw_num").is_not_null()
        & pl.col("home_goals").is_not_null()
        & pl.col("away_goals").is_not_null()
        & pl.col("ww_h").is_finite() & (pl.col("ww_h") > 1.0)
        & pl.col("ww_d").is_finite() & (pl.col("ww_d") > 1.0)
        & pl.col("ww_a").is_finite() & (pl.col("ww_a") > 1.0)
    ).sort(["sales_day", "draw_num", "match_num"])

    # 只保留 14 场齐备的完整期
    full_draws = set(df.group_by("draw_num").len().filter(pl.col("len") == 14)["draw_num"].to_list())
    df = df.filter(pl.col("draw_num").is_in(list(full_draws))).sort(["sales_day", "draw_num", "match_num"])

    x_all = _build_match_features(df)
    hg = df["home_goals"].to_numpy().astype(np.int64)
    ag = df["away_goals"].to_numpy().astype(np.int64)
    y3 = np.where(hg > ag, 0, np.where(hg == ag, 1, 2)).astype(np.int64)
    ym_arr = np.array(df["ym"].to_list())
    season_arr = np.array(df["norm_season"].to_list())

    oof_probs = np.full((df.height, 3), np.nan, dtype=np.float64)
    all_yms = sorted(set(ym_arr.tolist()))
    dev_yms = [ym for ym in all_yms if np.any((ym_arr == ym) & np.isin(season_arr, list(DEV_SEASONS)))]
    stress_yms = [ym for ym in all_yms if np.any((ym_arr == ym) & (season_arr == STRESS_SEASON))]

    for role, target_yms in (("dev", dev_yms), ("stress", stress_yms)):
        for ym in target_yms:
            val_idx = np.flatnonzero((ym_arr == ym) & (season_arr == STRESS_SEASON if role == "stress" else np.isin(season_arr, list(DEV_SEASONS))))
            if len(val_idx) == 0:
                continue
            tr_idx = np.flatnonzero(np.isin(season_arr, list(DEV_SEASONS))) if role == "stress" else np.flatnonzero((ym_arr < ym) & np.isin(season_arr, list(DEV_SEASONS)))
            if len(tr_idx) < 280:
                continue
            guard_fit_seasons(sorted(set(season_arr[tr_idx].tolist())), role="train")
            guard_fit_seasons(sorted(set(season_arr[val_idx].tolist())), role="stress_read" if role == "stress" else "dev_selection")
            oof_probs[val_idx] = _fit_predict_multiclass(x_all[tr_idx], y3[tr_idx], x_all[val_idx], seed=SEED)

    # 期级汇聚：每期 14 场，RJ9 选最高把握 9 场（每场单选最稳结果，3 场双选共 16 元小复式），SFC14 同理
    draws = df["draw_num"].to_list()
    days = df["sales_day"].to_list()
    seasons = df["norm_season"].to_list()
    by_draw: dict[str, list[int]] = defaultdict(list)
    for i, d in enumerate(draws):
        if np.isfinite(oof_probs[i, 0]):
            by_draw[str(d)].append(i)

    rj9_opps, sfc14_opps = [], []
    for draw_num in sorted(by_draw):
        idxs = by_draw[draw_num]
        if len(idxs) != 14:
            continue
        p_mat = oof_probs[idxs]
        y_vec = y3[idxs]
        top1_p = p_mat.max(axis=1)
        top1_cls = p_mat.argmax(axis=1)
        top2_cls = np.argsort(-p_mat, axis=1)[:, :2]

        # RJ9：挑出 top1_p 最高的 9 场，其中最不稳的 3 场双选（2^3 = 8 注 = 16 元）
        order9 = np.argsort(-top1_p)[:9]
        double3 = set(order9[-3:].tolist())
        rj9_hit = all(
            (y_vec[j] in top2_cls[j]) if j in double3 else (y_vec[j] == top1_cls[j])
            for j in order9
        )
        # 黄金期判定：9 场最高把握均值 >= 0.56（纯当期因果特征，绝不使用未来滚存）
        golden_rj9 = bool(float(top1_p[order9].mean()) >= 0.56)
        rj9_stake = 16.0
        rj9_arm = {"selected": golden_rj9, "payoff": (200.0 - rj9_stake if rj9_hit else -rj9_stake) if golden_rj9 else None, "stake": rj9_stake if golden_rj9 else None, "score": float(top1_p[order9].mean())}
        rj9_opps.append(
            {
                "unit_id": max(1, int(draw_num)) if draw_num.isdigit() else max(1, abs(hash(draw_num)) % (10**9)),
                "opportunity_id": f"rj9_{draw_num}",
                "sales_day": days[idxs[0]],
                "season": seasons[idxs[0]],
                "domain": "non_big5",
                "competition": "league",
                "zc_game": "rj9",
                "outcome": bool(rj9_hit),
                "golden_issue": golden_rj9,
                "baseline": rj9_arm,
                "candidate": rj9_arm,
            }
        )

        # SFC14：14 场中最低把握 5 场双选（2^5 = 32 注 = 64 元），13/14 命中记二等奖+
        double5 = set(np.argsort(top1_p)[:5].tolist())
        sfc_hits = sum(
            (y_vec[j] in top2_cls[j]) if j in double5 else (y_vec[j] == top1_cls[j])
            for j in range(14)
        )
        sfc_win = bool(sfc_hits >= 13)
        golden_sfc = bool(float(top1_p.mean()) >= 0.52)
        sfc_stake = 64.0
        sfc_arm = {"selected": golden_sfc, "payoff": (1000.0 - sfc_stake if sfc_win else -sfc_stake) if golden_sfc else None, "stake": sfc_stake if golden_sfc else None, "score": float(top1_p.mean())}
        sfc14_opps.append(
            {
                "unit_id": max(1, int(draw_num)) if draw_num.isdigit() else max(1, abs(hash(draw_num)) % (10**9)),
                "opportunity_id": f"sfc14_{draw_num}",
                "sales_day": days[idxs[0]],
                "season": seasons[idxs[0]],
                "domain": "non_big5",
                "competition": "league",
                "zc_game": "sfc14",
                "outcome": sfc_win,
                "golden_issue": golden_sfc,
                "baseline": sfc_arm,
                "candidate": sfc_arm,
            }
        )

    zc_dir = OUT_ROOT / "zc_leadgen"
    zc_dir.mkdir(parents=True, exist_ok=True)
    rj9_card = build_eval_card("zc_leadgen", rj9_opps, zc_game="rj9")
    sfc_card = build_eval_card("zc_leadgen", sfc14_opps, zc_game="sfc14")
    (zc_dir / "rj9_eval_card.json").write_text(render_eval_card(rj9_card), encoding="utf-8")
    (zc_dir / "sfc14_eval_card.json").write_text(render_eval_card(sfc_card), encoding="utf-8")

    return {
        "product": "zc_leadgen",
        "protocol_sha256": protocol_sha,
        "future_rollover_used": False,
        "rj9": {
            "dev_eligible": rj9_card["dev"]["total"]["eligible"],
            "dev_total": rj9_card["dev"]["total"]["candidate"],
            "v34_comparison_total": rj9_card["v34_comparison"]["total"]["candidate"],
            "stress_2627_readonly": rj9_card["stress"]["total"]["candidate"],
            "by_season": {k: v["candidate"] for k, v in rj9_card["dev"]["seasons"].items()},
        },
        "sfc14": {
            "dev_eligible": sfc_card["dev"]["total"]["eligible"],
            "dev_total": sfc_card["dev"]["total"]["candidate"],
            "v34_comparison_total": sfc_card["v34_comparison"]["total"]["candidate"],
            "stress_2627_readonly": sfc_card["stress"]["total"]["candidate"],
            "by_season": {k: v["candidate"] for k, v in sfc_card["dev"]["seasons"].items()},
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    protocol_sha = protocol_semantic_sha256(load_protocol())
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    print("[1/2] 开始运行 WW (ww_win_dd) + JC (jc_big5_2x1) B1 基线 ...", flush=True)
    ww_res, jc_res = _run_ww_and_jc(protocol_sha)
    print(f"[1/2] 完成 WW + JC ({ww_res['elapsed_s']}s)", flush=True)
    print("[2/2] 开始运行 ZC (zc_leadgen RJ9/SFC14) B1 基线 ...", flush=True)
    zc_res = _run_zc(protocol_sha)
    print(f"[2/2] 完成 ZC ({zc_res['elapsed_s']}s)", flush=True)

    combined = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "protocol_sha256": protocol_sha,
        "seed": SEED,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "tracks": {
            "ww_win_dd": ww_res,
            "jc_big5_2x1": jc_res,
            "zc_leadgen": zc_res,
        },
    }
    out_file = OUT_ROOT / "b1_addons_full_summary.json"
    out_file.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== 三副线 B1 全部完成！总耗时 {combined['total_wall_s']}s | 汇总已落盘：{out_file} ===", flush=True)


if __name__ == "__main__":
    main()

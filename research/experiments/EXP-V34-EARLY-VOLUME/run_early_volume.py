"""EXP-V34-EARLY-VOLUME：早盘稳选保胜率扩量零训练扫描（严禁碰 26/27 调参）。

基于现役冻结早盘 CLEAN_EARLY_1900 36 窗 RawOOFStore，在坚守 min_hk=0.76、停推算角、
round_no>=5 红线前提下，按 V3.4 早盘 A 档权重（F1_tree75）重放少量结构化规则，
检验是否存在“不败率 >= 65.0%、纯 unit 回撤与连亏日不恶化、单量显著提升”的可行解。
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core.picks_common import split_daily_tiers
from model.configs import get_spec
from model.core.pools import filter_pool
from model.core.raw_oof_store import (
    RawOOFStore,
    combine_spec_component_scores,
    combine_view_family_duals,
    compute_ref_scales_from_duals,
)
from scripts import eval_benchmark as eb


def _replay_early_f1_tree75() -> pd.DataFrame:
    """用 V3.4 早盘 A 档 F1_tree75 权重逐窗只读重放 CLEAN_EARLY_1900 36 窗 OOF。"""
    spec = get_spec("v34_early_clean")
    fam_w = {str(k): float(v) for k, v in spec.family_weights.items()}
    store = RawOOFStore(eb.EARLY_OOF_DIR)
    windows = sorted(store.list_windows(eb.EARLY_NAME))
    frames: list[pd.DataFrame] = []
    for wid in windows:
        stored = store.load_window_raw(eb.EARLY_NAME, wid)
        meta, valid, cal = stored["metadata"], stored["valid_raw"], stored["cal_tail_raw"]
        raw_parts, pen_parts = [], []
        for idx, comp in enumerate(meta["components"]):
            views = list(comp["views"])
            w = float(comp["weight"])
            va_duals = {(v, f): valid[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=float) for v in views for f in fam_w}
            cal_duals = {(v, f): cal[f"comp__{idx}__{v}__{f}"].to_numpy(dtype=float) for v in views for f in fam_w}
            scales = compute_ref_scales_from_duals(cal, cal_duals, views, fam_w, cal_rounds=meta.get("cal_rounds"))
            bundle = combine_view_family_duals(valid, va_duals, views, fam_w, scales, zpen_gamma=1.0, mkt_zcal=False, return_bundle=True)
            raw_parts.append((w, bundle["score_raw_odd"]))
            pen_parts.append((w, bundle["peer_conflict_penalty"]))
        raw = combine_spec_component_scores(raw_parts)
        pen = combine_spec_component_scores(pen_parts)
        frame = valid.loc[:, [c for c in valid.columns if not c.startswith("comp__")]].copy()
        frame["match_id"] = pd.to_numeric(frame["match_id"], errors="raise").astype(np.int64)
        frame["score_zpen_0"] = raw
        frame["score_zpen_015"] = raw - 0.15 * pen
        frame["score_zpen_030"] = raw - 0.30 * pen
        kickoff = pd.to_datetime(frame["kickoff_utc"], utc=True, format="mixed")
        sale_day = (kickoff.dt.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).dt.normalize()
        frame["sales_day"] = sale_day.dt.strftime("%Y-%m-%d")
        iso = sale_day.dt.isocalendar()
        frame["sales_week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
        frames.append(frame)

    replayed = pd.concat(frames, ignore_index=True)
    ds = pd.read_parquet(eb.EARLY_DS, columns=["match_id", "team_played_min", "league"], use_threads=False)
    ds["match_id"] = pd.to_numeric(ds["match_id"], errors="raise").astype(np.int64)
    ds_u = ds.drop_duplicates("match_id")[["match_id", "team_played_min", "league"]]
    replayed = replayed.merge(ds_u, on="match_id", how="left", validate="many_to_one")
    replayed["round_no"] = pd.to_numeric(replayed["team_played_min"], errors="coerce") + 1
    return replayed


def _is_derived_corner(frame: pd.DataFrame) -> pd.Series:
    mcat = frame.get("mcat", pd.Series("", index=frame.index)).astype(str)
    po = frame.get("price_origin", pd.Series("", index=frame.index)).astype(str)
    is_star = pd.to_numeric(frame.get("is_star", pd.Series(0, index=frame.index)), errors="coerce").fillna(0).astype(np.int64)
    return mcat.eq("corner") & (po.eq("model_derived") | is_star.eq(1))


def main() -> int:
    t0 = perf_counter()
    print("[0/3] 加载 CLEAN_EARLY_1900 36 窗 OOF 并按 V3.4 F1_tree75 权重重放...", flush=True)
    active = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8"))
    oof = _replay_early_f1_tree75()
    base_pool = filter_pool(oof, "all_20")
    base_pool = base_pool.loc[
        pd.to_numeric(base_pool["round_no"], errors="coerce").ge(5)
        & pd.to_numeric(base_pool["hk_odds"], errors="coerce").ge(0.76)
        & (~_is_derived_corner(base_pool))
    ].copy()
    active_weeks, season_weeks, _ = eb._week_context(base_pool)
    watch_default = set(active.get("watchlist_only_markets") or [])
    print(f"[1/3] 早盘合法池就绪（{len(base_pool)} 行，{active_weeks} 活跃周，耗时 {perf_counter()-t0:.1f}s）", flush=True)

    # 结构化小网格：仅考察门槛、zpen、释放部分非角球观察项、真盘空场补漏（绝不触碰 26/27 调参）
    candidates = [
        ("E0_现役基准(z0.30@1.85)", "score_zpen_030", 1.85, watch_default, None),
        ("E1_降门槛(z0.30@1.80)", "score_zpen_030", 1.80, watch_default, None),
        ("E2_降门槛(z0.30@1.75)", "score_zpen_030", 1.75, watch_default, None),
        ("E3_降门槛(z0.30@1.72)", "score_zpen_030", 1.72, watch_default, None),
        ("E4_轻zpen(z0.15@1.85)", "score_zpen_015", 1.85, watch_default, None),
        ("E5_轻zpen(z0.15@1.80)", "score_zpen_015", 1.80, watch_default, None),
        ("E6_无zpen(z0.00@1.85)", "score_zpen_0", 1.85, watch_default, None),
        ("E7_真角空场补漏(全场大小角>=1.70)", "score_zpen_030", 1.85, watch_default, {"全场大小角": 1.70}),
        ("E8_真球真角补漏(大小球/让球/大小角>=1.70)", "score_zpen_030", 1.85, watch_default, {"全场大小角": 1.70, "全场大小球": 1.70, "全场让球": 1.70}),
        ("E9_释半场大小角(z0.30@1.85)", "score_zpen_030", 1.85, watch_default - {"半场大小角"}, None),
        ("E10_释半场球盘(z0.30@1.85)", "score_zpen_030", 1.85, watch_default - {"半场大小球", "半场让球"}, None),
    ]

    rows = []
    base_picks = None
    for name, scol, reg, wset, m_ov in candidates:
        elig = base_pool.loc[~base_pool["market"].isin(wset)].copy()
        elig["score"] = pd.to_numeric(elig[scol], errors="coerce")
        thr = {**(active.get("thresholds") or {}), "regular": reg}
        picks, _, _ = split_daily_tiers(elig, thresholds=thr, match_cap=1, market_regular_thresholds=m_ov)
        if base_picks is None:
            base_picks = picks
        ev = eb.evaluate(picks, active_weeks, season_weeks)
        s_pct = "/".join(
            f"{(ev['season_metrics'][s]['picks'] / max(1, ev['picks']) * 100.0):.1f}%"
            for s in eb.DEV_SEASONS
        )
        rows.append({
            "name": name,
            "picks": ev["picks"],
            "weekly_picks": ev["weekly_picks"],
            "season_share": s_pct,
            "mcat_mix": ev["mcat_mix"],
            "unbeaten_rate": ev["unbeaten_rate"],
            "win_rate_no_push": ev["win_rate_no_push"],
            "pure_unit": ev["pure_unit"],
            "pure_unit_dd": ev["pure_unit_dd"],
            "pnl_u": ev["pnl_u"],
            "max_dd_u": ev["max_dd_u"],
            "roi_pct": ev["roi_pct"],
            "max_losing_streak": ev["max_losing_streak"],
            "max_losing_days": ev["max_losing_days"],
            "pure_unit_2627": ev["reference_26_27"]["pure_unit"],
            "diff_rbp": eb.diff_rbp(base_picks, picks) if name != candidates[0][0] else "基准",
            "season_metrics": ev["season_metrics"],
        })

    b0 = rows[0]
    qualified = [
        r for r in rows[1:]
        if r["unbeaten_rate"] >= 65.0
        and r["pure_unit_dd"] <= b0["pure_unit_dd"]
        and r["max_losing_days"] <= b0["max_losing_days"]
        and r["picks"] >= b0["picks"] + 50
        and r["pure_unit"] > b0["pure_unit"]
    ]
    if qualified:
        best = max(qualified, key=lambda x: (x["pure_unit"], x["unbeaten_rate"]))
        verdict = "PASS"
        reason = f"{best['name']} 达标：单量 {b0['picks']}→{best['picks']}，不败率 {best['unbeaten_rate']:.2f}%（>=65%），纯 unit {b0['pure_unit']}→{best['pure_unit']}，回撤/连亏日未恶化。"
    else:
        near = [r for r in rows[1:] if r["unbeaten_rate"] >= 65.0 and r["picks"] > b0["picks"]]
        if near:
            best = max(near, key=lambda x: x["pure_unit"])
            verdict = "INCONCLUSIVE"
            reason = f"存在微幅扩量候选（{best['name']}，{best['picks']} 单 / {best['unbeaten_rate']:.2f}%），但增量不足 +50 单或回撤/连亏日略扩。"
        else:
            verdict = "REJECT"
            reason = "在坚守 min_hk=0.76 与停推算角前提下，扩量候选均跌破 65.0% 不败率或导致回撤/连亏日恶化，现役 1.85 档已是帕累托前沿。"

    md = [
        "# EXP-V34-EARLY-VOLUME：早盘稳选保胜率扩量零训练扫描",
        "",
        "- 日期：2026-12-15｜口径：现役 `CLEAN_EARLY_1900` 36 窗 OOF + `V3.4 F1_tree75` 权重，严守 `min_hk=0.76`、停推算角、`round_no >= 5`，严禁 `26/27` 调参。",
        f"- **最终裁决**：`{verdict}` — {reason}",
        "",
        "## 一、标准 15 列 A/B 扫描总表",
        "",
        "| 方案 / 版本 | 注数 | 周均单数 | 各季占比 (23/24/25) | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日 | 2026-27 纯 unit | 相对基准增删 |",
        "| :--- | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        md.append(
            f"| {r['name']} | {r['picks']} | {r['weekly_picks']:.2f} | {r['season_share']} | {r['mcat_mix']} "
            f"| {r['unbeaten_rate']:.2f}% | {r['win_rate_no_push']:.2f}% | {r['pure_unit']:+.1f} | {r['pure_unit_dd']:.1f} "
            f"| {r['pnl_u']:+.2f}u | {r['max_dd_u']:.2f}u | {r['roi_pct']:+.2f}% | {r['max_losing_streak']} "
            f"| {r['max_losing_days']} | {r['pure_unit_2627']:+.1f} | {r['diff_rbp']} |"
        )

    md.extend(["", "## 二、基准与前 3 扩量候选分季明细", ""])
    for r in [b0, *sorted(rows[1:], key=lambda x: (-int(x["unbeaten_rate"] >= 65.0), -x["pure_unit"]))[:3]]:
        parts = []
        for s in (*eb.DEV_SEASONS, eb.REFERENCE_SEASON):
            sm = r["season_metrics"][s]
            parts.append(f"`{s}`: {sm['picks']}单 {sm['unbeaten_rate']:.1f}% / {sm['pure_unit']:+.1f}u")
        md.append(f"- **{r['name']}**：" + "｜".join(parts))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT_DIR / "summary.json").write_text(
        json.dumps({"verdict": verdict, "reason": reason, "baseline": b0, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[3/3] EXP-V34-EARLY-VOLUME 完成：verdict={verdict}（耗时 {perf_counter()-t0:.1f}s）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

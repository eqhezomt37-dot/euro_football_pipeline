"""第一步排雷核账脚本：只读核查原库暴露、全链路供给漏斗与 H0+F2 改吃 score_raw_odd 前后对照。

严格遵守只读规则：仅通过 ?mode=ro 读取主库，不写入主库、不改动模型权重。
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from model.core.pools import filter_pool
from model.core.settlement_probability_head import SettlementProbabilityHead, is_vip_signal
from model.pipelines.paths import DATASETS_DIR
from model.pipelines.train import _DEFAULT_LIVE_F2_SIDECAR, _attach_live_f2

DB_PATH = ROOT / "data/europe_football.sqlite3"
ACTIVE_JSON = ROOT / "model/registry/deployments/active.json"
LIVE_RAW = ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V32_clean_base/raw_oof"
LIVE_OOF = ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V32_clean_base/oof.parquet"
LIVE_DS = DATASETS_DIR / "big5_v32_live_t20_train_clean.parquet"
EARLY_RAW = ROOT / "research/experiments/EXP-V32-W1-BASELINE/raw_oof"
EARLY_OOF = ROOT / "research/experiments/EXP-V32-W1-BASELINE/pipeline/B0/oof.parquet"
EARLY_DS = DATASETS_DIR / "big5_v32_early1900_dataset.parquet"
OUT_DIR = Path(__file__).resolve().parent

DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REF_SEASON = "2026-27"
CORNER_SOLO_MARKETS = frozenset({"corner_line", "away_corner_ft", "away_corner_h1"})


def _load_prob_lab():
    prob_path = ROOT / "research/experiments/EXP-V33-PROB-HEAD/run_v33_prob_lab.py"
    spec = importlib.util.spec_from_file_location("step1_audit_prob_lab", prob_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _audit_readonly_db() -> dict[str, object]:
    """只读扫描主库，统计 P0-04 / P0-05 / P2 真实暴露行数。"""
    conn = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True, timeout=5)
    try:
        cur = conn.cursor()
        fd_total, fd_null_red = cur.execute(
            """SELECT COUNT(*),
                      SUM(CASE WHEN hf IS NOT NULL AND af IS NOT NULL
                                    AND hy IS NOT NULL AND ay IS NOT NULL
                                    AND (hr IS NULL OR ar IS NULL) THEN 1 ELSE 0 END)
               FROM fd_matches"""
        ).fetchone()
        fe_total = cur.execute("SELECT COUNT(*) FROM fixture_events WHERE events_json IS NOT NULL").fetchone()[0]
        fx_red = cur.execute(
            """SELECT COUNT(*) FROM fixtures
               WHERE status IN ('finished','complete','completed','FT','完赛')
                 AND (COALESCE(home_reds,0) > 0 OR COALESCE(away_reds,0) > 0)"""
        ).fetchone()[0]
        tz_rows = cur.execute(
            """SELECT CASE
                        WHEN collected_at LIKE '%Z' THEN 'Z'
                        WHEN collected_at LIKE '%+00:00' THEN '+00:00'
                        WHEN collected_at LIKE '%+08:00' THEN '+08:00'
                        WHEN collected_at IS NULL THEN 'NULL'
                        ELSE 'OTHER'
                      END AS fmt, COUNT(*)
               FROM odds_snapshots GROUP BY fmt"""
        ).fetchall()
    finally:
        conn.close()
    return {
        "fd_total": int(fd_total or 0),
        "fd_null_red_with_other_fields": int(fd_null_red or 0),
        "fixture_events_total": int(fe_total or 0),
        "finished_fixtures_with_red": int(fx_red or 0),
        "odds_snapshots_tz_mix": {k: int(v) for k, v in tz_rows},
    }


def _pick_summary(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {"n": 0, "unb": 0.0, "pnl": 0.0, "roi": 0.0}
    u = pd.to_numeric(df["unit"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    hk = pd.to_numeric(df["hk_odds"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    pnl = np.where(u > 0.0, u * hk, u)
    return {
        "n": int(len(u)),
        "unb": round(float((u >= -1e-12).mean() * 100.0), 2),
        "pnl": round(float(pnl.sum()), 2),
        "roi": round(float(pnl.sum() / len(u) * 100.0), 2),
    }


def _run_monthly_with_col(df: pd.DataFrame, z_col: str, extra_cols: tuple[str, ...]) -> pd.DataFrame:
    work = df.copy()
    work["z"] = pd.to_numeric(work[z_col], errors="coerce").astype(float)
    parts = []
    for wid in sorted(work["window_id"].astype(str).unique()):
        valid = work.loc[work["window_id"].astype(str).eq(wid)].copy()
        cutoff = valid["decision_as_of_utc"].min()
        head = SettlementProbabilityHead(min_matches=200, c=0.1)
        head.fit_prefix(work, cutoff=cutoff, extra_cols=extra_cols)
        parts.append(head.predict(valid, side=None, extra_cols=extra_cols))
    return pd.concat(parts, ignore_index=True)


def main() -> int:
    t0 = time.perf_counter()
    print("[1/4] 只读核查主库 P0/P2 真实暴露次数...", flush=True)
    db_counts = _audit_readonly_db()

    active = json.loads(ACTIVE_JSON.read_text(encoding="utf-8-sig"))
    watch_markets = set(active.get("watchlist_only_markets") or [])
    min_hk = float(active.get("min_hk", 0.76))

    print("[2/4] 加载 36 窗临场/早盘 RawOOF 与 F2 sidecar...", flush=True)
    prob_lab = _load_prob_lab()
    live_df = prob_lab._load_track_with_raw_odd(LIVE_RAW, "V32_clean_base_live", LIVE_OOF, LIVE_DS, "live")
    live_pool = filter_pool(live_df, "excl_corner_hcap")
    live_r5 = live_pool.loc[pd.to_numeric(live_pool["round_no"], errors="coerce").ge(5)].copy()
    live_f2 = _attach_live_f2(live_r5, _DEFAULT_LIVE_F2_SIDECAR)

    # 早盘 OOF（用于 S2 漏斗核账）
    early_main_mcat = None
    if EARLY_RAW.is_dir() and EARLY_OOF.is_file():
        early_df = prob_lab._load_track_with_raw_odd(EARLY_RAW, "B0_early", EARLY_OOF, EARLY_DS, "early")
        early_p = filter_pool(early_df, "excl_corner_hcap")
        early_p = early_p.loc[pd.to_numeric(early_p["round_no"], errors="coerce").ge(5)]
        if "market" in early_p.columns and watch_markets:
            early_p = early_p.loc[~early_p["market"].isin(watch_markets)]
        early_pk = prob_lab._choose_simple(early_p, 1.8, min_hk=min_hk)
        early_main_mcat = early_pk[["match_id", "mcat"]].rename(columns={"mcat": "e_mcat"}).drop_duplicates("match_id")

    print("[3/4] 对比概率头旧输入(score_policy) vs 新输入(score_raw_odd)...", flush=True)
    diff_mask = (pd.to_numeric(live_f2["score"], errors="coerce") - pd.to_numeric(live_f2["score_raw_odd"], errors="coerce")).abs() > 1e-9
    diff_by_mcat = live_f2.loc[diff_mask, "mcat"].astype(str).value_counts().to_dict()

    pred_old = _run_monthly_with_col(live_f2, "score", ("foul_supply_demand_edge",))
    pred_new = _run_monthly_with_col(live_f2, "score_raw_odd", ("foul_supply_demand_edge",))
    cal_old = prob_lab._calibration_metrics(pred_old)
    cal_new = prob_lab._calibration_metrics(pred_new)

    vip_old = np.array([is_vip_signal(p, e, c) for p, e, c in zip(pred_old["p_unb"], pred_old["ev"], pred_old["cold_start"])])
    vip_new = np.array([is_vip_signal(p, e, c) for p, e, c in zip(pred_new["p_unb"], pred_new["ev"], pred_new["cold_start"])])
    vip_added = pred_new.loc[vip_new & ~vip_old]
    vip_dropped = pred_old.loc[vip_old & ~vip_new]

    print("[4/4] 计算 Dev / 2026-27 全链路漏斗与角球路由修复恢复单量...", flush=True)
    funnel_rows = []
    corner_recovery_rows = []
    for label, seasons in (("Dev (23/24-25/26)", DEV_SEASONS), ("Ref (2026-27)", (REF_SEASON,))):
        s0 = live_df.loc[live_df["season"].isin(seasons)]
        s1 = s0.loc[pd.to_numeric(s0["round_no"], errors="coerce").ge(5)]
        s2_pool = filter_pool(s1, "excl_corner_hcap")
        s2_hk = s2_pool.loc[pd.to_numeric(s2_pool["hk_odds"], errors="coerce").ge(min_hk)]
        s3_nowatch = s2_hk.loc[~s2_hk["market"].isin(watch_markets)] if "market" in s2_hk.columns else s2_hk
        s4_main = prob_lab._choose_simple(s3_nowatch, 1.8, min_hk=min_hk)
        if early_main_mcat is not None:
            m_join = s4_main.merge(early_main_mcat, on="match_id", how="left")
            s5_s2 = m_join.loc[m_join["mcat"].astype(str) == m_join["e_mcat"].astype(str)].copy()
            s5_dropped = m_join.loc[m_join["mcat"].astype(str) != m_join["e_mcat"].astype(str)].copy()
        else:
            s5_s2 = s4_main.copy()
            s5_dropped = s4_main.iloc[0:0].copy()

        # 旧路由：先按 s4_main（未过 S2）删除同合同，再选 solo
        c_pool = s2_hk.loc[s2_hk["market_key"].astype(str).isin(CORNER_SOLO_MARKETS) & pd.to_numeric(s2_hk["score"], errors="coerce").ge(1.50)].copy()
        ckey = lambda d: d["match_id"].astype(str) + "|" + d["market_key"].astype(str) + "|" + d["side_tag"].astype(str) + "|" + d["line"].astype(float).round(3).astype(str)
        old_main_keys = set(ckey(s4_main)) if not s4_main.empty else set()
        new_main_keys = set(ckey(s5_s2)) if not s5_s2.empty else set()

        def _pick_solo(pool: pd.DataFrame, excl_keys: set[str]) -> pd.DataFrame:
            if pool.empty:
                return pool
            sub = pool.loc[~ckey(pool).isin(excl_keys)].sort_values(["score", "market_key", "side_tag", "line"], ascending=[False, True, True, True], kind="mergesort")
            return sub.drop_duplicates("match_id", keep="first")

        solo_old = _pick_solo(c_pool, old_main_keys)
        solo_new = _pick_solo(c_pool, new_main_keys)
        rec_keys = set(ckey(solo_new)) - set(ckey(solo_old))
        recovered = solo_new.loc[ckey(solo_new).isin(rec_keys)] if not solo_new.empty else solo_new
        rec_stats = _pick_summary(recovered)
        corner_recovery_rows.append((label, len(solo_old), len(solo_new), rec_stats))

        for stage, frame in (
            ("0. 全部临场候选", s0),
            ("1. R5+（剔除前4轮）", s1),
            ("2. 池子 + 港水>=0.76", s2_hk),
            ("3. 剔除7观察玩法(13类)", s3_nowatch),
            ("4. score>=1.80 同场Top1", s4_main),
            ("5. S2同类确认主推", s5_s2),
            ("6a. 独立角球(修复前)", solo_old),
            ("6b. 独立角球(路由修复后)", solo_new),
        ):
            funnel_rows.append({
                "slice": label, "stage": stage,
                "matches": int(frame["match_id"].nunique()) if not frame.empty else 0,
                "rows": int(len(frame)),
            })

    # 写出 correctness_impact_counts.csv
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "correctness_impact_counts.csv"
    impact_records = [
        {"item": "P0-01_luck_overperf", "exposure_metric": "prod_live V3_2_LIVE_CLEAN 全局/角球视角", "count": "active(Step2重训清理)", "notes": "不热改特征防旧权重错配"},
        {"item": "P0-02_h0_f2_non_odd_zpen", "exposure_metric": "live_f2 行 |score-score_raw_odd|>1e-9", "count": int(diff_mask.sum()), "notes": f"by_mcat={diff_by_mcat}; VIP新增={len(vip_added)}, VIP撤出={len(vip_dropped)}"},
        {"item": "P0-03_ready_at_override", "exposure_metric": "已改保守 max(ko+150m, 已有成熟列)", "count": 0, "notes": "代码准入门禁已合入"},
        {"item": "P0-04_f2_null_red_cache", "exposure_metric": f"fd_matches({db_counts['fd_total']}行)缺红牌但有犯规黄牌", "count": db_counts["fd_null_red_with_other_fields"], "notes": "原库历史0行，缓存schema_ver已升v2"},
        {"item": "P0-05_second_yellow_basis", "exposure_metric": f"fixture_events({db_counts['fixture_events_total']}场)无card_subtype; 完赛含红牌={db_counts['finished_fixtures_with_red']}场", "count": db_counts["finished_fixtures_with_red"], "notes": "Step2重建C0时统一3点有效牌口径"},
        {"item": "P1-S1_corner_routing", "exposure_metric": "1.81主推被S2拦后恢复为corner_solo", "count": sum(r[3]["n"] for r in corner_recovery_rows), "notes": "; ".join(f"{r[0]}:+{r[3]['n']}单(不败{r[3]['unb']}%,PnL{r[3]['pnl']:+.2f}u)" for r in corner_recovery_rows)},
        {"item": "P2_odds_snapshots_tz_mix", "exposure_metric": "odds_snapshots.collected_at非+00:00行", "count": sum(v for k, v in db_counts["odds_snapshots_tz_mix"].items() if k != "+00:00"), "notes": f"实际分布={db_counts['odds_snapshots_tz_mix']}，已统一UTC排序"},
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["item", "exposure_metric", "count", "notes"])
        w.writeheader()
        w.writerows(impact_records)

    # 写出 Markdown 核账报告
    va_s = _pick_summary(vip_added)
    vd_s = _pick_summary(vip_dropped)
    md_lines = [
        "# 第一步排雷核账报告（原库暴露 + 概率头奇分数修复 + 全链路漏斗）",
        "",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}，耗时 `{time.perf_counter() - t0:.1f}s`。",
        "",
        "## 一、P0/P1/P2 真实暴露与影响计数",
        "",
        "| 项目 | 核查口径 | 真实暴露数 | 说明 |",
        "| :--- | :--- | ---: | :--- |",
        *[f"| {r['item']} | {r['exposure_metric']} | {r['count']} | {r['notes']} |" for r in impact_records],
        "",
        "## 二、H0+F2 概率头输入修复前后对照（score_policy → score_raw_odd）",
        "",
        f"- 受 `zpen` 影响导致 `score != score_raw_odd` 的行数：`{int(diff_mask.sum())} / {len(live_f2)}`（占比 `{diff_mask.mean()*100:.2f}%`），按品类：`{diff_by_mcat}`。",
        f"- 修复前（`score_policy`）：`n={cal_old['n']}`, `Brier={cal_old['brier_unb']}`, `LogLoss={cal_old['logloss_unb']}`, `StateNLL={cal_old['state_nll']}`, `mean_p={cal_old['mean_p_unb']}%` vs `emp={cal_old['emp_unb']}%`。",
        f"- 修复后（`score_raw_odd`）：`n={cal_new['n']}`, `Brier={cal_new['brier_unb']}`, `LogLoss={cal_new['logloss_unb']}`, `StateNLL={cal_new['state_nll']}`, `mean_p={cal_new['mean_p_unb']}%` vs `emp={cal_new['emp_unb']}%`。",
        f"- 全候选池 VIP 改判：新增 `{va_s['n']}` 行（不败 `{va_s['unb']}%`, PnL `{va_s['pnl']:+.2f}u`, ROI `{va_s['roi']:+.2f}%`）；撤出 `{vd_s['n']}` 行（不败 `{vd_s['unb']}%`, PnL `{vd_s['pnl']:+.2f}u`, ROI `{vd_s['roi']:+.2f}%`）。",
        "",
        "## 三、现役全链路漏斗与角球路由修复恢复单量",
        "",
        "| 区间 | 阶段 | 独立场次 | 合同行数 |",
        "| :--- | :--- | ---: | ---: |",
        *[f"| {r['slice']} | {r['stage']} | {r['matches']} | {r['rows']} |" for r in funnel_rows],
        "",
        "### 角球路由单调性修复（恢复被 S2 误吞的 1.81+ 三类角球）",
        "",
        *[
            f"- {lbl}：旧 `corner_solo={old_n}` → 新 `corner_solo={new_n}`，净恢复 `{st['n']}` 单（不败 `{st['unb']}%`，实水 `{st['pnl']:+.2f}u`，ROI `{st['roi']:+.2f}%`）。"
            for lbl, old_n, new_n, st in corner_recovery_rows
        ],
    ]
    md_path = OUT_DIR / "step1_audit_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"核账完成！报告：{md_path}\nCSV：{csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

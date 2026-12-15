"""EXP-T3-HPARAM-FAMILIES 历史 CatBoost 可比裸分核查（只读原始 OOF，零重训）。

直读 research/experiments/EXP-T3-HPARAM-FAMILIES/raw_oof/，在同一数据宇宙上补算
baseline_l3c vs add7_catboost_reg / add7_cat_inner_tuned / replace_lgb_catboost_reg /
replace_lgb_cat_inner_tuned 的纯模型可比裸分（Rank IC、LogLoss/Brier、严格等量 Top-K），
判断是否当年仅被旧死阈值放量错杀，给出 PASS_TO_L2 / REJECT 门禁裁决。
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
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[3]
T3_OOF = ROOT / "research/experiments/EXP-T3-HPARAM-FAMILIES/raw_oof"
OUT_DIR = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "code"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model.core.pools import filter_pool
from scripts import eval_benchmark as eb

ARMS = (
    "baseline_l3c",
    "add7_catboost_reg",
    "add7_cat_inner_tuned",
    "replace_lgb_catboost_reg",
    "replace_lgb_cat_inner_tuned",
)


def _eval_bare_arm(oof: pd.DataFrame) -> dict[str, Any]:
    """在统一合法宇宙（all_20 + R5+ + min_hk>=0.76）上计算纯模型可比裸分。"""
    elig = filter_pool(oof, "all_20")
    elig = elig.loc[
        pd.to_numeric(elig["round_no"], errors="coerce").ge(5)
        & pd.to_numeric(elig["hk_odds"], errors="coerce").ge(0.76)
    ].copy()
    dev = elig.loc[elig["season"].astype(str).isin(eb.DEV_SEASONS)].copy()
    score = pd.to_numeric(dev["score_raw_odd"], errors="coerce").to_numpy(dtype=float)
    unit = pd.to_numeric(dev["unit"], errors="coerce").to_numpy(dtype=float)
    rank_ic = float(spearmanr(score, unit).statistic)

    # 因果分季 Platt 校准计算可比 LogLoss / Brier（仅用更早季拟合逻辑回归，在 24-25/25-26 评估）
    decisive = np.abs(unit) > 1e-12
    dev_dec = dev.loc[decisive].copy()
    dev_dec["y_bin"] = (pd.to_numeric(dev_dec["unit"], errors="coerce") > 0).astype(np.int64)
    ll_list, br_list = [], []
    for target_s, train_s in (("2024-25", ("2023-24",)), ("2025-26", ("2023-24", "2024-25"))):
        tr = dev_dec.loc[dev_dec["season"].isin(train_s)]
        te = dev_dec.loc[dev_dec["season"].eq(target_s)]
        lr = LogisticRegression(C=1.0)
        lr.fit(tr[["score_raw_odd"]].to_numpy(dtype=float), tr["y_bin"].to_numpy(dtype=np.int64))
        p = np.clip(lr.predict_proba(te[["score_raw_odd"]].to_numpy(dtype=float))[:, 1], 1e-6, 1.0 - 1e-6)
        y_te = te["y_bin"].to_numpy(dtype=np.int64)
        ll_list.append(float(log_loss(y_te, p)))
        br_list.append(float(brier_score_loss(y_te, p)))

    # 严格等量 Top-K（每场最多 1 单，Dev 合计 K=1300 及每季等量 K=400）
    dev["match_id"] = pd.to_numeric(dev["match_id"], errors="raise").astype(np.int64)
    best_per_match = (
        dev.sort_values(["score_raw_odd", "match_id", "market_key", "side_tag", "line"],
                        ascending=[False, True, True, True, True], kind="mergesort")
        .drop_duplicates("match_id")
    )
    top1300 = best_per_match.head(1300)
    m1300 = eb.risk_metrics(top1300, active_weeks=113)
    season_topk = {}
    for s in eb.DEV_SEASONS:
        sub = best_per_match.loc[best_per_match["season"].eq(s)].head(400)
        season_topk[s] = eb.risk_metrics(sub, active_weeks=38)

    return {
        "rank_ic": round(rank_ic, 5),
        "causal_logloss": round(float(np.mean(ll_list)), 5),
        "causal_brier": round(float(np.mean(br_list)), 5),
        "top1300_unbeaten": m1300["unbeaten_rate"],
        "top1300_win_no_push": m1300["win_rate_no_push"],
        "top1300_pure_unit": m1300["pure_unit"],
        "top1300_pnl_u": m1300["pnl_u"],
        "top1300_dd": m1300["pure_unit_dd"],
        "season_top400_unbeaten": {s: season_topk[s]["unbeaten_rate"] for s in eb.DEV_SEASONS},
        "season_top400_unit": {s: season_topk[s]["pure_unit"] for s in eb.DEV_SEASONS},
    }


def main() -> int:
    t0 = perf_counter()
    results: dict[str, dict[str, Any]] = {}
    for idx, arm in enumerate(ARMS, 1):
        print(f"[{idx}/{len(ARMS)}] 只读回放 EXP-T3-HPARAM-FAMILIES/raw_oof/{arm}...", flush=True)
        oof = eb.replay_oof(T3_OOF, arm, eb.LIVE_DS, track="live")
        results[arm] = _eval_bare_arm(oof)

    base = results["baseline_l3c"]
    best_cb_name = max(ARMS[1:], key=lambda a: (results[a]["top1300_pure_unit"], results[a]["rank_ic"]))
    best_cb = results[best_cb_name]

    # 门禁：历史可比裸分必须显著优于同底表 baseline_l3c（Top-1300 不败率 >= +0.3pp 且纯 unit >= +8u 且 Rank IC 提升且至少 2/3 季胜出）
    seasons_won = sum(
        1 for s in eb.DEV_SEASONS
        if best_cb["season_top400_unit"][s] > base["season_top400_unit"][s]
    )
    du = best_cb["top1300_unbeaten"] - base["top1300_unbeaten"]
    dp = best_cb["top1300_pure_unit"] - base["top1300_pure_unit"]
    dic = best_cb["rank_ic"] - base["rank_ic"]
    if du >= 0.30 and dp >= 8.0 and dic > 0 and seasons_won >= 2:
        verdict = "PASS_TO_L2"
        reason = f"历史可比裸分 `{best_cb_name}` 相对 `baseline_l3c` 严格等量 Top-1300 不败率 {du:+.2f}pp、纯 unit {dp:+.1f}u、Rank IC {dic:+.5f}（{seasons_won}/3 季胜），确属当年被死阈值放量错杀，准予进批次 3 单配方 L2 复核。"
    else:
        verdict = "REJECT"
        reason = f"历史可比裸分最佳 `{best_cb_name}` 相对 `baseline_l3c` 严格等量 Top-1300 不败率仅 {du:+.2f}pp、纯 unit {dp:+.1f}u、Rank IC {dic:+.5f}（{seasons_won}/3 季胜），当年裸分本身即未显著胜出，直接止损不进批次 3。"

    md = [
        "# EXP-T3-HPARAM-FAMILIES CatBoost 历史可比裸分核查（零重训）",
        "",
        "- 日期：2026-12-15｜口径：直读 `EXP-T3-HPARAM-FAMILIES/raw_oof/` 36 窗，在同底表同宇宙（`all_20` + `R5+` + `min_hk=0.76`）上剥离死阈值与策略插件，按纯模型裸分（Rank IC / 因果 LogLoss & Brier / 严格等量 Top-1300）公平复核。",
        f"- **门禁裁决**：`{verdict}` — {reason}",
        "",
        "| 候选臂 | Rank IC | 因果 LogLoss | 因果 Brier | Top-1300 不败率 | Top-1300 纯 unit | Top-1300 实水 PnL | 23/24/25 等量 Top-400 纯 unit |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for arm in ARMS:
        r = results[arm]
        su = " / ".join(f"{r['season_top400_unit'][s]:+.1f}" for s in eb.DEV_SEASONS)
        md.append(
            f"| `{arm}` | {r['rank_ic']:.5f} | {r['causal_logloss']:.5f} | {r['causal_brier']:.5f} "
            f"| {r['top1300_unbeaten']:.2f}% | {r['top1300_pure_unit']:+.1f} | {r['top1300_pnl_u']:+.2f}u | {su} |"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "catboost_bare_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT_DIR / "catboost_bare_summary.json").write_text(
        json.dumps({"verdict": verdict, "reason": reason, "best_arm": best_cb_name, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[DONE] CatBoost 历史裸分核查完成：verdict={verdict}（耗时 {perf_counter()-t0:.1f}s）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

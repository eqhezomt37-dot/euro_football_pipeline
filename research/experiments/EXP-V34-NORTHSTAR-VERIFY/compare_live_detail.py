"""临场核心候选细分对比（F0_eq6 + zpen_0.15 @ 1.82 vs F2_drop_Lfh），含分季出单占比新列。"""
from __future__ import annotations

import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(HERE))

from scripts.eval_benchmark import (  # noqa: E402
    ACTIVE_PATH,
    DEV_SEASONS,
    J1_DS,
    J1_NAME,
    J1_OOF_DIR,
    REFERENCE_SEASON,
    _eligible_pool,
    _r5_pool,
    _report_metrics,
    _select_variants,
    _week_context,
    risk_metrics,
    season_drift,
    slice_report,
)
import run_v34_northstar as v34  # noqa: E402

OUT_MD = HERE / "live_detail_compare.md"


def season_share_str(metrics: dict) -> str:
    """Dev 三季在方案总出单量中的占比（23-24 / 24-25 / 25-26）。"""
    total = max(1, int(metrics["picks"]))
    parts = []
    for s in DEV_SEASONS:
        cnt = int(metrics["season_metrics"][s]["picks"])
        parts.append(f"{cnt / total * 100.0:.1f}%")
    return " / ".join(parts)


def main() -> None:
    v34.set_below_normal_priority()
    active = json.loads(ACTIVE_PATH.read_text(encoding="utf-8"))
    oof, _ = v34.replay_track_all_bases("live_j1", J1_OOF_DIR, J1_NAME, J1_DS)
    base_pool = _eligible_pool(oof, active)
    r5 = _r5_pool(oof, active)
    active_weeks, season_weeks, _ = _week_context(base_pool)
    watch6 = frozenset(active.get("watchlist_only_markets") or [])

    candidates = [
        ("F0_eq6 + zpen_0.30 @ 1.80（现役）", "F0_eq6__z030", 1.80),
        ("F0_eq6 + zpen_0.15 @ 1.82", "F0_eq6__z015", 1.82),
        ("F2_drop_Lfh + zpen_0.30 @ 1.80", "F2_drop_Lfh__z030", 1.80),
        ("F2_drop_Lfh + zpen_0.15 @ 1.80", "F2_drop_Lfh__z015", 1.80),
        ("F2_drop_Lfh + zpen_0.15 @ 1.82", "F2_drop_Lfh__z015", 1.82),
    ]

    picks_map: dict[str, pd.DataFrame] = {}
    for label, col, gate in candidates:
        picks_map[label] = _select_variants(
            base_pool, active, [(label, col, watch6)], score_min=gate, prepared=True
        )[label]

    base_label = candidates[0][0]
    base_picks = picks_map[base_label]

    lines = [
        "# 临场 `live_j1` 核心候选细分对比（含新列：各季出单占比）",
        "",
        "## 1. 标准 15 列总表（新增「各季出单占比 23/24/25」）",
        "",
        "| 方案 / 版本 | 注数 | 周均单数 | 各季出单占比 (23/24/25) | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日 | 2026-27 纯 unit |",
        "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    metrics_map = {}
    for label, _, _ in candidates:
        p = picks_map[label]
        m = _report_metrics(p, active_weeks, season_weeks, None if label == base_label else base_picks)
        metrics_map[label] = m
        ref_u = float(m["reference_26_27"]["pure_unit"])
        lines.append(
            f"| {label} | {m['picks']} | {m['weekly_picks']:.2f} | {season_share_str(m)} | {m['mcat_mix']} | "
            f"{m['unbeaten_rate']:.2f}% | {m['win_rate_no_push']:.2f}% | {m['pure_unit']:+.3f} | {m['pure_unit_dd']:.3f} | "
            f"{m['pnl_u']:+.3f} | {m['max_dd_u']:.3f} | {m['roi_pct']:+.2f}% | "
            f"{m['max_losing_streak']} | {m['max_losing_days']} | {ref_u:+.3f} |"
        )
    lines.append("")
    for label, _, _ in candidates:
        m = metrics_map[label]
        lines.append(f"- `{label}`：相对现役差异 `{m['diff_rbp']}`")
    lines.append("")

    # 2. 分季明细（含该季占总单比 + 出单率）
    lines.extend([
        "## 2. 分季拆账（注数 / 占 Dev 比例 / 赛季出单率 / 不败率 / 纯 unit / 实水 PnL / 回撤 / 连黑）",
        "",
        "| 方案 | 赛季 | 注数 | 占 Dev 比 | 出单率 | 红/黑/走 | 不败率 | 纯 unit | 实水 PnL | 实水回撤 | 连黑单 |",
        "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, _, _ in candidates:
        p = picks_map[label]
        m = metrics_map[label]
        d = season_drift(r5, p, season_weeks)
        dev_tot = max(1, int(m["picks"]))
        for s in (*DEV_SEASONS, REFERENCE_SEASON):
            sm = m["season_metrics"][s]
            sd = d["seasons"][s]
            share = f"{sm['picks'] / dev_tot * 100.0:.1f}%" if s in DEV_SEASONS else "参考季"
            lines.append(
                f"| {label} | {s} | {sm['picks']} | {share} | {sd['pick_rate_pct']:.2f}% | "
                f"{sm['wins']}/{sm['losses']}/{sm['pushes']} | {sm['unbeaten_rate']:.2f}% | "
                f"{sm['pure_unit']:+.3f} | {sm['pnl_u']:+.3f} | {sm['max_dd_u']:.3f} | {sm['max_losing_streak']} |"
            )
    lines.append("")

    # 3. 球角牌 × 真盘/推盘 关键切片
    lines.extend([
        "## 3. 真盘与推盘 × 球角牌 9 切片对比（Dev 三季）",
        "",
        "| 方案 | 来源 | 品类 | 注数 | 红/黑/走 | 不败率 | 去走胜率 | 纯 unit | 实水 PnL | 实水回撤 | ROI | 连黑 |",
        "| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label in (candidates[0][0], candidates[1][0], candidates[2][0], candidates[4][0]):
        for s in slice_report(picks_map[label], active_weeks, season_weeks):
            if s["origin"] == "all" or s["mcat"] in ("corner", "card"):
                lines.append(
                    f"| {label} | {s['origin']} | {s['mcat']} | {s['picks']} | {s['wins']}/{s['losses']}/{s['pushes']} | "
                    f"{s['unbeaten_rate']:.2f}% | {s['win_rate_no_push']:.2f}% | {s['pure_unit']:+.3f} | "
                    f"{s['pnl_u']:+.3f} | {s['max_dd_u']:.3f} | {s['roi_pct']:+.2f}% | {s['max_losing_streak']} |"
                )
    lines.append("")

    # 4. 近 1 年 / 近半年分段表现（2025-08 起：25-26 上半季、25-26 下半季、26-27）
    lines.extend([
        "## 4. 近一年半时间切片（验证近期退化与抗波动性）",
        "",
        "| 方案 | 时段 | 注数 | 球 / 角 / 牌占比 | 红/黑/走 | 不败率 | 纯 unit | 实水 PnL | 实水回撤 | 连黑 |",
        "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    periods = (
        ("2025-08 ~ 2025-12（25-26 上半）", "2025-08-01", "2026-01-01"),
        ("2026-01 ~ 2026-06（25-26 下半）", "2026-01-01", "2026-07-01"),
        ("2026-08 ~ 2026-12（26-27 开放）", "2026-08-01", "2027-01-01"),
    )
    for label, _, _ in candidates:
        p = picks_map[label]
        sd = p["sales_day"].astype(str)
        for pname, lo, hi in periods:
            sub = p.loc[(sd >= lo) & (sd < hi)]
            rm = risk_metrics(sub, active_weeks=20)
            lines.append(
                f"| {label} | {pname} | {rm['picks']} | {rm['mcat_mix']} | "
                f"{rm['wins']}/{rm['losses']}/{rm['pushes']} | {rm['unbeaten_rate']:.2f}% | "
                f"{rm['pure_unit']:+.3f} | {rm['pnl_u']:+.3f} | {rm['max_dd_u']:.3f} | {rm['max_losing_streak']} |"
            )

    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"细分对比已写入：{OUT_MD}", flush=True)


if __name__ == "__main__":
    main()

"""上线前真实快照 vs 训练集 54 特征全量分布体检脚本（防训练/线上口径偏移闸门）。

用法：
  python -B scripts/audit_live_feature_parity.py --track live --days 10
  python -B scripts/audit_live_feature_parity.py --track early --days 10
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.common import BIG5_LEAGUES, open_readonly_db
from model.configs import get_spec
from model.core.feature_sets import get_feature_set
from model.features.v2_prematch import build_v2_prematch_rows
from model.features.v2_schedule_reader import discover_sales_day_matches, load_v2_history_state
from model.pipelines.paths import DATASETS_DIR

DB_PATH = ROOT / "data" / "europe_football.sqlite3"
BEIJING = timezone(timedelta(hours=8))


def _collect_recent_sales_days(db_path: Path, days: int) -> list[tuple[datetime, datetime]]:
    """按近 N 天存在五大联赛赔率快照的开球日期，生成对应销售日 (date, cutoff_utc) 列表。"""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with open_readonly_db(db_path) as conn:
        rows = conn.execute(
            """SELECT DISTINCT kickoff_utc FROM odds_snapshots
               WHERE league IN ('英超','西甲','意甲','德甲','法甲')
                 AND collected_at >= ?""",
            (since,),
        ).fetchall()
    day_max_ko: dict[object, datetime] = {}
    for (ko_raw,) in rows:
        try:
            ko = datetime.fromisoformat(str(ko_raw).replace("Z", "+00:00")).astimezone(timezone.utc)
        except Exception:
            continue
        ko_bj = ko.astimezone(BEIJING)
        sday = (ko_bj - timedelta(hours=12)).date()
        prev = day_max_ko.get(sday)
        if prev is None or ko > prev:
            day_max_ko[sday] = ko
    return [(d, day_max_ko[d]) for d in sorted(day_max_ko)]


def run_audit(*, track: str, days: int, db_path: Path = DB_PATH) -> int:
    spec_name = "v33_live_clean" if track == "live" else "v33_early_clean"
    spec = get_spec(spec_name)
    feature_cols, _ = get_feature_set(spec.feature_set)
    ds_path = DATASETS_DIR / spec.dataset_filename

    state = load_v2_history_state(ROOT)
    sales_days = _collect_recent_sales_days(db_path, days)
    if not sales_days:
        print(f"[AUDIT] 近 {days} 天无五大联赛赛前快照，无法体检。")
        return 2

    all_matches = []
    max_as_of: datetime | None = None
    for sday, max_ko in sales_days:
        # live 模拟开球前 15 分钟全量快照，early 模拟销售日 19:00 北京时间早盘节点。
        if track == "early":
            as_of = datetime(sday.year, sday.month, sday.day, 19, 0, tzinfo=BEIJING).astimezone(timezone.utc)
        else:
            as_of = max_ko - timedelta(minutes=15)
        matches = discover_sales_day_matches(sday, state, db_path=db_path, as_of_utc=as_of)
        # 仅保留真正命中赛前快照的场次，排除历史收盘线回测回退。
        real_snaps = [m for m in matches if str(m.get("odds_source", "")).startswith("赛前快照")]
        if not real_snaps:
            continue
        all_matches.extend(real_snaps)
        if max_as_of is None or as_of > max_as_of:
            max_as_of = as_of

    if not all_matches or max_as_of is None:
        print(f"[AUDIT] 近 {days} 天未产出任何实抓赛前特征行。")
        return 2

    # 合并为单次批量特征构建，避免按天重复读历史主库（速度提升 ~6-10x）。
    print(f"[AUDIT] 开始一次性批量构建 {len(all_matches)} 场实抓赛前特征...", flush=True)
    live_df = build_v2_prematch_rows(
        all_matches,
        db_path=db_path,
        as_of_utc=max_as_of,
        track=track,
        feature_version="v3",
        include_event_edges=(track == "live"),
        kappa_profile="poisson",
    )
    if live_df.empty:
        print(f"[AUDIT] 近 {days} 天未产出任何实抓赛前特征行。")
        return 2
    # 与训练集最近 2 季同口径对照
    tr_cols = [c for c in [*feature_cols, "season", "mcat", "price_origin"] if c]
    tr_df = pd.read_parquet(ds_path, columns=list(dict.fromkeys(tr_cols)), use_threads=False)
    if "season" in tr_df.columns:
        recent_seasons = sorted(tr_df["season"].dropna().astype(str).unique())[-2:]
        tr_df = tr_df.loc[tr_df["season"].astype(str).isin(recent_seasons)].copy()

    n_m = len(all_matches)
    ref_hits = sum(1 for m in all_matches if str(m.get("ref_name") or "").strip())
    conf_hits = sum(1 for m in all_matches if str(m.get("lineup_status") or "") == "confirmed")

    print("=" * 84)
    print(f"[特征分布体检] track={track} | 配方={spec.name} | 对照底表={spec.dataset_filename}")
    print(f"实抓样本：{n_m} 场 / {len(live_df):,} 行 | 主裁命中={ref_hits}/{n_m} ({100*ref_hits/n_m:.1f}%) | 官方确认首发={conf_hits}/{n_m} ({100*conf_hits/n_m:.1f}%)")
    print("=" * 84)

    red_flags: list[str] = []
    yellow_flags: list[str] = []

    if n_m >= 5 and ref_hits / n_m < 0.50:
        red_flags.append(f"赛前主裁命中率过低: {ref_hits}/{n_m} ({100*ref_hits/n_m:.1f}%)")
    if track == "live" and n_m >= 5 and conf_hits / n_m < 0.50:
        red_flags.append(f"临场确认首发率过低: {conf_hits}/{n_m} ({100*conf_hits/n_m:.1f}%)")

    # 周期性窗口特征（如仅在 FIFA 国际比赛日后 14 天内非零，训练集常态 75%+ 为零），非窗口期为 0 属正常。
    seasonal_sparse_cols = frozenset({
        "fifa_callups_dir", "fifa_starters_dir", "fifa_longhaul_dir", "fifa_mins_dir",
    })

    print(f"{'特征名':28s} | {'线上mean':>8s} {'训练mean':>8s} | {'线上std':>7s} {'训练std':>7s} | {'线上0%':>6s} {'训练0%':>6s} | 状态")
    print("-" * 84)
    for col in feature_cols:
        if col not in live_df.columns or col not in tr_df.columns:
            red_flags.append(f"缺列: {col}")
            print(f"{col:28s} | {'MISSING':>8s} {'-':>8s} | {'-':>7s} {'-':>7s} | {'-':>6s} {'-':>6s} | RED(缺列)")
            continue
        lv = pd.to_numeric(live_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        tv = pd.to_numeric(tr_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        l_mu, t_mu = (float(np.mean(lv)) if lv.size else 0.0), (float(np.mean(tv)) if tv.size else 0.0)
        l_sd, t_sd = (float(np.std(lv)) if lv.size else 0.0), (float(np.std(tv)) if tv.size else 0.0)
        l_z = float(np.mean(np.abs(lv) < 1e-9)) * 100 if lv.size else 100.0
        t_z = float(np.mean(np.abs(tv) < 1e-9)) * 100 if tv.size else 100.0

        status = "OK"
        # 训练集非退化而线上彻底全零，直接标红（周期性稀疏窗特征降级为提示）。
        if t_sd > 1e-3 and l_sd < 1e-6:
            if col in seasonal_sparse_cols and t_z >= 70.0:
                status = "INFO(非窗口期)"
            else:
                status = "RED(线上全零/常量)"
                red_flags.append(f"{col}: 线上退化为常量 (std={l_sd:.4f} vs train {t_sd:.4f})")
        elif t_sd > 1e-3 and (l_sd / t_sd < 0.35 or l_sd / t_sd > 2.8):
            status = "YELLOW(std偏移)"
            yellow_flags.append(f"{col}: std比={l_sd/t_sd:.2f} (live={l_sd:.4f}, train={t_sd:.4f})")
        elif (l_z - t_z) > 35.0:
            status = "YELLOW(零值率骤升)"
            yellow_flags.append(f"{col}: 零值率 {l_z:.1f}% vs train {t_z:.1f}%")

        if status != "OK" or col in ("mkt_water_skew", "ref_cards_bayes", "card_ref_inter", "continuity_w_dir", "live_xi_overlap_dir"):
            print(f"{col:28s} | {l_mu:+8.4f} {t_mu:+8.4f} | {l_sd:7.4f} {t_sd:7.4f} | {l_z:5.1f}% {t_z:5.1f}% | {status}")

    print("-" * 84)
    print(f"[汇总] 核查 {len(feature_cols)} 列 | RED={len(red_flags)} | YELLOW={len(yellow_flags)}")
    for msg in red_flags:
        print(f"  [RED]    {msg}")
    for msg in yellow_flags[:12]:
        print(f"  [YELLOW] {msg}")
    return 1 if red_flags else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="上线前真实快照 vs 训练集 54 特征分布体检")
    parser.add_argument("--track", choices=("live", "early"), default="live")
    parser.add_argument("--days", type=int, default=10)
    args = parser.parse_args()
    return run_audit(track=args.track, days=args.days)


if __name__ == "__main__":
    raise SystemExit(main())

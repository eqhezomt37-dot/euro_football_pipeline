"""上线实抓特征与训练分布体检，覆盖 V3 主模型、addons 与传统足彩。"""
from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.common import open_readonly_db
from model.configs import get_spec
from model.core.feature_sets import get_feature_set
from model.features.v2_prematch import build_v2_prematch_rows
from model.features.v2_schedule_reader import discover_sales_day_matches, load_v2_history_state
from model.features.build_big5_v2 import DEFAULT_CKPT_DIR, load_checkpoint_dict
from model.pipelines.paths import DATASETS_DIR

DB_PATH = ROOT / "data" / "europe_football.sqlite3"
AUDIT_DIR = ROOT / "output" / "studio_feed" / "snapshots" / "audit"
FIFA_PATH = ROOT / "data" / "reference" / "FIFA国际比赛日窗口.csv"
ACTIVE_PATH = ROOT / "model" / "registry" / "deployments" / "active.json"
BEIJING = timezone(timedelta(hours=8))
ZC_COLS = ("goal_line_gap", "elo_prob_gap", "home_odds_move", "draw_odds_move", "market_gap")


def _collect_recent_sales_days(db_path: Path, days: int) -> list[tuple[date, datetime]]:
    """按近 N 天抓取的五大联赛快照返回销售日与当天最晚开球时刻。"""
    since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with open_readonly_db(db_path) as conn:
        rows = conn.execute(
            "SELECT DISTINCT kickoff_utc FROM odds_snapshots WHERE league IN ('英超','西甲','意甲','德甲','法甲') AND collected_at >= ?",
            (since,),
        ).fetchall()
    day_max: dict[date, datetime] = {}
    for (raw,) in rows:
        try:
            ko = datetime.fromisoformat(str(raw).replace("Z", "+00:00")).astimezone(timezone.utc)
        except (TypeError, ValueError):
            continue
        day = (ko.astimezone(BEIJING) - timedelta(hours=12)).date()
        day_max[day] = max(ko, day_max.get(day, ko))
    return [(day, day_max[day]) for day in sorted(day_max)]


def _checkpoint_watermark() -> pd.Timestamp | None:
    """读取当前 V2 检查点水位，用于提前跳过无法安全倒带的时点。"""
    candidates = sorted(DEFAULT_CKPT_DIR.glob("*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True)
    candidates += sorted(DEFAULT_CKPT_DIR.glob("*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not candidates:
        return None
    try:
        value = load_checkpoint_dict(candidates[0]).get("watermark")
        stamp = pd.to_datetime(value, utc=True, errors="coerce")
        return stamp if pd.notna(stamp) else None
    except (OSError, ValueError, TypeError, KeyError):
        return None


def _build_real_rows(track: str, days: int, db_path: Path) -> tuple[list[dict], pd.DataFrame]:
    """early 按销售日、live 按开球波次构建，保证每批只见自己的决策时点。"""
    state = load_v2_history_state(ROOT)
    sales_days = _collect_recent_sales_days(db_path, days)
    watermark = _checkpoint_watermark()
    gathered: list[dict] = []
    frames: list[pd.DataFrame] = []
    for sday, _ in sales_days:
        if track == "early":
            cutoff = datetime(sday.year, sday.month, sday.day, 19, 0, tzinfo=BEIJING).astimezone(timezone.utc)
            groups = [(cutoff, None)]
        else:
            discovered = discover_sales_day_matches(sday, state, db_path=db_path, as_of_utc=datetime.now(timezone.utc))
            live_matches = [m for m in discovered if str(m.get("odds_source", "")).startswith("赛前快照")]
            by_kickoff: dict[datetime, list[dict]] = {}
            for match in live_matches:
                ko = pd.to_datetime(match.get("kickoff_utc"), utc=True, errors="coerce")
                if pd.notna(ko):
                    by_kickoff.setdefault(ko.to_pydatetime(), []).append(match)
            # 这里只用当前可见赛程枚举波次；每个波次的实际比赛对象必须在对应决策时点重读。
            groups = [(ko - timedelta(minutes=15), ko) for ko in sorted(by_kickoff)]
        for cutoff, fixed_matches in groups:
            if watermark is not None and pd.Timestamp(cutoff) < watermark:
                print(f"[AUDIT][SKIP] {track} {sday} 时点 {cutoff.isoformat()} 早于 checkpoint watermark {watermark.isoformat()}。")
                continue
            if fixed_matches is None:
                matches = discover_sales_day_matches(sday, state, db_path=db_path, as_of_utc=cutoff)
                matches = [m for m in matches if str(m.get("odds_source", "")).startswith("赛前快照")]
            else:
                # 同波次同截止点重新发现，确保盘口与阵容快照也受 as_of 约束。
                kickoff = fixed_matches
                matches = discover_sales_day_matches(sday, state, db_path=db_path, as_of_utc=cutoff)
                matches = [m for m in matches if str(m.get("odds_source", "")).startswith("赛前快照")
                           and pd.to_datetime(m.get("kickoff_utc"), utc=True, errors="coerce") == pd.Timestamp(kickoff)]
            if not matches:
                continue
            frame = build_v2_prematch_rows(matches, db_path=db_path, as_of_utc=cutoff, track=track,
                feature_version="v3", include_event_edges=(track == "live"), kappa_profile="poisson")
            if not frame.empty:
                gathered.extend(matches)
                frames.append(frame)
    return gathered, pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _fifa_window_mask(kickoffs: list, fifa_path: Path = FIFA_PATH) -> np.ndarray:
    """判定开球日期是否落在任一 FIFA 窗口结束后 0 至 14 天内。"""
    windows = pd.read_csv(fifa_path, encoding="utf-8-sig")
    ends = pd.to_datetime(windows["结束日期"], errors="coerce").dropna().dt.date.tolist()
    values = pd.to_datetime(pd.Series(kickoffs), utc=True, errors="coerce")
    return np.array([any(0 <= (stamp.date() - end).days <= 14 for end in ends) if pd.notna(stamp) else False for stamp in values])


def _column_status(col: str, live: pd.Series, train: pd.Series, *, fifa_in_window: bool = False) -> tuple[str, list[str], list[str], dict]:
    """计算单列分布及缺失率告警；保留 NaN 作为独立质量指标。"""
    lv_all = pd.to_numeric(live, errors="coerce").to_numpy(dtype=float)
    tv_all = pd.to_numeric(train, errors="coerce").to_numpy(dtype=float)
    l_nan = float(np.isnan(lv_all).mean() * 100) if lv_all.size else 100.0
    t_nan = float(np.isnan(tv_all).mean() * 100) if tv_all.size else 100.0
    lv, tv = lv_all[np.isfinite(lv_all)], tv_all[np.isfinite(tv_all)]
    l_mu = float(lv.mean()) if lv.size else 0.0
    t_mu = float(tv.mean()) if tv.size else 0.0
    l_sd = float(lv.std()) if lv.size else 0.0
    t_sd = float(tv.std()) if tv.size else 0.0
    l_zero = float(np.mean(np.abs(lv) < 1e-9) * 100) if lv.size else 100.0
    t_zero = float(np.mean(np.abs(tv) < 1e-9) * 100) if tv.size else 100.0
    red: list[str] = []
    yellow: list[str] = []
    status = "OK"
    fifa_cols = {"fifa_callups_dir", "fifa_starters_dir", "fifa_longhaul_dir", "fifa_mins_dir"}
    if l_nan >= 100 and t_nan < 95:
        status = "RED(全NaN)"
        red.append(f"{col}: 线上 100% NaN，训练 {t_nan:.1f}%")
    elif l_nan - t_nan >= 20:
        status = "YELLOW(缺失率骤升)"
        yellow.append(f"{col}: NaN率 {l_nan:.1f}% vs train {t_nan:.1f}%")
    elif col == "ref_cards_bayes" and lv.size:
        constant_share = float(np.mean(np.isclose(np.abs(lv), 4.0, atol=1e-6)) * 100)
        train_share = float(np.mean(np.isclose(np.abs(tv), 4.0, atol=1e-6)) * 100) if tv.size else 0.0
        if constant_share > 50 and constant_share - train_share >= 25:
            status = "RED(裁判兜底常数占比过高)"
            red.append(f"{col}: |值|=4.0 占比 {constant_share:.1f}% vs train {train_share:.1f}%")
    if status == "OK" and col in fifa_cols and t_sd > 1e-3 and l_sd < 1e-6:
        if fifa_in_window:
            status = "RED(FIFA窗口期内全零)"
            red.append(f"{col}: 样本包含 FIFA 窗口后 14 天内比赛但线上全零")
        else:
            status = "INFO(非窗口期)"
    if status == "OK" and t_sd > 1e-3 and l_sd < 1e-6:
        status = "RED(线上全零/常量)"
        red.append(f"{col}: 线上退化为常量 (std={l_sd:.4f} vs train {t_sd:.4f})")
    elif status == "OK" and t_sd > 1e-3 and (l_sd / t_sd < 0.35 or l_sd / t_sd > 2.8):
        status = "YELLOW(std偏移)"
        yellow.append(f"{col}: std比={l_sd/t_sd:.2f}")
    elif status == "OK" and l_zero - t_zero > 35:
        status = "YELLOW(零值率骤升)"
        yellow.append(f"{col}: 零值率 {l_zero:.1f}% vs train {t_zero:.1f}%")
    return status, red, yellow, {"l_mu": l_mu, "t_mu": t_mu, "l_sd": l_sd, "t_sd": t_sd, "l_zero": l_zero, "t_zero": t_zero, "l_nan": l_nan, "t_nan": t_nan}


def run_audit(*, track: str, days: int, db_path: Path = DB_PATH, audit_dir: Path = AUDIT_DIR) -> int:
    if track in ("addons", "zc"):
        return _run_json_audit(track, days, audit_dir)
    tracks = ("early", "live") if track == "all" else (track,)
    codes = [_run_main_audit(item, days, db_path) for item in tracks]
    if track == "all":
        codes.extend([_run_json_audit("addons", days, audit_dir), _run_json_audit("zc", days, audit_dir)])
    return 1 if any(code == 1 for code in codes) else (2 if all(code == 2 for code in codes) else 0)


def _run_main_audit(track: str, days: int, db_path: Path) -> int:
    spec = get_spec("v33_live_clean" if track == "live" else "v33_early_clean")
    feature_cols, _ = get_feature_set(spec.feature_set)
    ds_path = DATASETS_DIR / spec.dataset_filename
    matches, live_df = _build_real_rows(track, days, db_path)
    if live_df.empty:
        print(f"[AUDIT] {track}: 近 {days} 天未产出可用实抓赛前特征行。")
        return 2
    train = pd.read_parquet(ds_path, columns=list(dict.fromkeys([*feature_cols, "season"])), use_threads=False)
    if "season" in train:
        seasons = sorted(train.season.dropna().astype(str).unique())[-2:]
        train = train.loc[train.season.astype(str).isin(seasons)]
    n = len(matches)
    ref_hits = sum(bool(str(m.get("ref_name") or "").strip()) for m in matches)
    conf_hits = sum(str(m.get("lineup_status") or "") == "confirmed" for m in matches)
    print(f"[特征分布体检] track={track} | 配方={spec.name} | 实抓样本={n} 场 / {len(live_df)} 行 | 主裁命中={ref_hits}/{n} | 确认首发={conf_hits}/{n}")
    red: list[str] = []
    yellow: list[str] = []
    if n >= 5 and ref_hits / n < .5:
        red.append(f"赛前主裁命中率过低: {ref_hits}/{n}")
    if track == "live" and n >= 5 and conf_hits / n < .5:
        red.append(f"临场确认首发率过低: {conf_hits}/{n}")
    fifa_mask = _fifa_window_mask([m.get("kickoff_utc") for m in matches])
    print(f"{'特征名':28s} | {'线上mean':>8s} {'训练mean':>8s} | {'线上std':>7s} {'训练std':>7s} | {'线上0%':>6s} {'训练0%':>6s} | {'线上NaN%':>8s} {'训练NaN%':>8s} | 状态")
    for col in feature_cols:
        if col not in live_df or col not in train:
            red.append(f"缺列: {col}")
            print(f"{col:28s} | {'-':>8} {'-':>8} | {'-':>7} {'-':>7} | {'-':>6} {'-':>6} | {'-':>8} {'-':>8} | RED(缺列)")
            continue
        fifa_live = bool(fifa_mask.any())
        status, r, y, s = _column_status(col, live_df[col], train[col], fifa_in_window=fifa_live)
        red.extend(r); yellow.extend(y)
        if status != "OK" or col in ("mkt_water_skew", "ref_cards_bayes", "card_ref_inter", "continuity_w_dir", "live_xi_overlap_dir"):
            print(f"{col:28s} | {s['l_mu']:+8.4f} {s['t_mu']:+8.4f} | {s['l_sd']:7.4f} {s['t_sd']:7.4f} | {s['l_zero']:5.1f}% {s['t_zero']:5.1f}% | {s['l_nan']:7.1f}% {s['t_nan']:7.1f}% | {status}")
    print(f"[汇总] 核查 {len(feature_cols)} 列 | RED={len(red)} | YELLOW={len(yellow)}")
    for msg in red: print(f"  [RED] {msg}")
    for msg in yellow[:12]: print(f"  [YELLOW] {msg}")
    return 1 if red else 0


def _load_addon_bundles() -> tuple[list[str], dict]:
    import joblib
    active = json.loads(ACTIVE_PATH.read_text(encoding="utf-8"))["addons"]
    jc = joblib.load(ROOT / active["jc_big5_2x1"]["package_path"])
    ww = joblib.load(ROOT / active["ww_win_dd"]["package_path"])
    return list(ww["feature_cols"]), {"jc": jc, "ww": ww}


def _run_json_audit(track: str, days: int, audit_dir: Path) -> int:
    prefix = "early_" if track == "addons" else "zc_"
    paths = sorted(audit_dir.glob(f"{prefix}*.json"))[-max(1, days):]
    if not paths:
        print(f"[AUDIT] {track}: {audit_dir} 中没有近 {days} 期 {prefix}*.json 审计文件，跳过。")
        return 0
    red: list[str] = []; yellow: list[str] = []
    if track == "addons":
        try:
            cols, bundles = _load_addon_bundles()
        except (OSError, KeyError, ValueError, ImportError) as exc:
            print(f"[AUDIT] 无法读取 addons 冻结包统计量：{exc}")
            return 2
        docs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        rows = [row for doc in docs for row in (doc.get("rows") or [])]
        if not rows:
            print("[AUDIT] addons 审计文件没有 ww 特征行。")
            return 0
        matrix = np.array([row.get("features", []) for row in rows], dtype=float)
        audit_cols = docs[-1].get("feature_cols") or cols
        if matrix.ndim != 2 or matrix.shape[1] != len(audit_cols):
            print("[AUDIT] addons 特征矩阵与 feature_cols 不匹配。")
            return 2
        print(f"[addons] 文件={len(paths)} 行={len(rows)} 特征列={len(audit_cols)}")
        fifa_mask = _fifa_window_mask([row.get("kickoff_utc") for row in rows])
        fifa_in_window = bool(fifa_mask.any())
        train_constant_cols = {"open_bm_spread", "open_line_shift_abs"}
        low_frequency_cols = {"sandwich_euro_dir", "new_coach_w5_dir"}
        for j, col in enumerate(audit_cols):
            vals = matrix[:, j]; finite = vals[np.isfinite(vals)]
            if not finite.size:
                red.append(f"{col}: 全 NaN"); continue
            is_zero = bool(np.all(np.abs(finite) < 1e-9))
            if col in train_constant_cols:
                # 生产与训练合同均将这两列固定为 0，不作为线上退化信号。
                if is_zero:
                    print(f"[addons] {col}: INFO(训练底表恒零)")
                continue
            info_only = False
            if is_zero:
                if col == "fifa_callups_dir":
                    status = "INFO(非窗口期)" if not fifa_in_window else "RED(FIFA窗口期内全零)"
                    print(f"[addons] {col}: {status}")
                    if fifa_in_window:
                        red.append(f"{col}: 样本包含 FIFA 窗口后 14 天内比赛但线上全零")
                    else:
                        info_only = True
                elif col in low_frequency_cols and len(rows) <= 60:
                    print(f"[addons] {col}: INFO(低频事件/小样本 {len(rows)} 行)")
                    info_only = True
                else:
                    red.append(f"{col}: 全零")
            nan_rate = 1 - finite.size / len(vals)
            if nan_rate >= 1: red.append(f"{col}: 全 NaN")
            elif nan_rate >= .20: yellow.append(f"{col}: NaN率={nan_rate:.1%}")
            for name, bundle in bundles.items() if not info_only else ():
                if col not in bundle["feature_cols"]: continue
                idx = bundle["feature_cols"].index(col); sd = float(bundle["sd"][idx]); mu = float(bundle["mu"][idx])
                if sd > 1e-6 and (finite.std() / sd < .35 or finite.std() / sd > 2.8):
                    yellow.append(f"{name}.{col}: std比={finite.std()/sd:.2f}")
        inj_cols = [c for c in ("tm_injury_lag1d_dir", "tm_fresh_injury_lag1d_dir", "tm_susp_lag1d_dir") if c in audit_cols]
        for col in inj_cols:
            vals = matrix[:, audit_cols.index(col)]; zero = float(np.mean(np.isfinite(vals) & (np.abs(vals) < 1e-9)) * 100)
            print(f"[addons] {col} 零值率={zero:.1f}%")
        _audit_absence_freshness(red, yellow)
    else:
        docs = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        print(f"[zc] 文件={len(paths)}")
        for path, doc in zip(paths, docs):
            matrix = np.asarray(doc.get("features") or [], dtype=float)
            if matrix.ndim != 2 or matrix.shape[1] != 5:
                red.append(f"{path.name}: features 形状不是 N×5"); continue
            for j, col in enumerate(ZC_COLS):
                vals = matrix[:, j]
                if not np.isfinite(vals).all(): red.append(f"{path.name}.{col}: 含 NaN")
                if vals.size and np.all(np.abs(vals[np.isfinite(vals)]) < 1e-9): red.append(f"{path.name}.{col}: 全零")
            quotes = doc.get("quotes") or []
            if quotes:
                odds = [q for q in quotes if all(pd.notna(q.get(k)) for k in ("ww_h", "ww_d", "ww_a"))]
                elo = [q for q in quotes if pd.notna(q.get("club_elo_diff")) or pd.notna(q.get("national_elo_diff"))]
                if len(odds) / len(quotes) < .5: yellow.append(f"{path.name}: 赔率覆盖率仅 {len(odds)}/{len(quotes)}")
                if len(elo) / len(quotes) < .5: yellow.append(f"{path.name}: Elo 覆盖率仅 {len(elo)}/{len(quotes)}")
    print(f"[汇总] track={track} RED={len(red)} YELLOW={len(yellow)}")
    for msg in red: print(f"  [RED] {msg}")
    for msg in yellow[:20]: print(f"  [YELLOW] {msg}")
    return 1 if red else 0


def _audit_absence_freshness(red: list[str], yellow: list[str]) -> None:
    """只读检查伤停快照表最近更新时间，缺表时给出明确提示。"""
    try:
        with open_readonly_db(DB_PATH) as conn:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(tm_absences_snapshot)")}
            stamp_col = next((name for name in ("updated_at", "snapshot_at", "snapshot_date", "collected_at") if name in columns), None)
            if not stamp_col:
                yellow.append("tm_absences_snapshot 找不到快照时间列")
                return
            row = conn.execute(f"SELECT MAX({stamp_col}) FROM tm_absences_snapshot").fetchone()
        latest = pd.to_datetime(row[0], utc=True, errors="coerce") if row and row[0] else pd.NaT
        if pd.isna(latest) or (pd.Timestamp.now(tz="UTC") - latest).days > 7:
            yellow.append(f"tm_absences_snapshot 超过 7 天未更新（最新={row[0] if row else None}）")
    except Exception as exc:
        yellow.append(f"无法读取 tm_absences_snapshot 新鲜度：{exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="真实特征与训练分布体检")
    parser.add_argument("--track", choices=("live", "early", "addons", "zc", "all"), default="live")
    parser.add_argument("--days", type=int, default=10)
    parser.add_argument("--audit-dir", type=Path, default=AUDIT_DIR)
    args = parser.parse_args()
    return run_audit(track=args.track, days=args.days, audit_dir=args.audit_dir)


if __name__ == "__main__":
    raise SystemExit(main())

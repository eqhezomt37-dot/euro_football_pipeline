"""复用 V3.3 双轨逐行 OOF 分数扫描最低港水门槛。"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "code", ROOT / "research/experiments/EXP-V33-C0-C1"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from model.core.pools import filter_pool
from model.core.raw_oof_store import RawOOFStore
from core.common import DB
from model.pipelines.predict_daily import _calc_live_steam_6h

import run_c0_c1_experiment as c1exp

GATES = (0.76, 0.74, 0.72, 0.70, 0.68, 0.65)
REPORT = Path(__file__).resolve().parent / "water_gate_scan_v33.md"
PICKS_REPORT = Path(__file__).resolve().parent / "water_gate_scan_v33_picks.csv"
SMOKE_REPORT = Path(__file__).resolve().parent / "outputs" / "smoke" / "water_gate_scan_smoke.md"
STORE = RawOOFStore(c1exp.EXP_RAW_DIR)
_STEAM_CACHE: dict[tuple[str, str, str, str], float | None] = {}


def _load_rows(track: str, window_id: str | None = None) -> pd.DataFrame:
    if track == "early":
        dataset = pd.read_parquet(c1exp.EARLY_DS, columns=[*c1exp.KEY, "team_played_min", "league", "is_half", "label_available_at"], use_threads=False)
        dataset["match_id"] = pd.to_numeric(dataset["match_id"], errors="raise").astype(np.int64)
        dataset = dataset.drop_duplicates(list(c1exp.KEY))
        windows = [window_id] if window_id else RawOOFStore(c1exp.EARLY_RAW).list_windows("B0_early")
        rows = c1exp._replay_2seed_merged(
            STORE, "C1_early_s42", "C1_early_s2024", dataset,
            fallback_full_mname="C1_early", window_ids=windows,
        )
        # 早盘快照锚定北京时间 19:00；销售日与实验逐单标签保持一致。
        ko_bj = pd.to_datetime(rows["kickoff_utc"], format="mixed", utc=True).dt.tz_convert("Asia/Shanghai")
        sales_day = (ko_bj - pd.Timedelta(hours=12)).dt.normalize()
        rows["decision_as_of_utc"] = (sales_day + pd.Timedelta(hours=19)).dt.tz_convert("UTC")
        return rows

    dataset = pd.read_parquet(c1exp.LIVE_DS, columns=[*c1exp.KEY, "team_played_min", "league", "is_half", "label_available_at"], use_threads=False)
    dataset["match_id"] = pd.to_numeric(dataset["match_id"], errors="raise").astype(np.int64)
    dataset = dataset.drop_duplicates(list(c1exp.KEY))
    windows = [window_id] if window_id else RawOOFStore(c1exp.L0_RAW).list_windows("V32_clean_base_live")
    rows = c1exp._replay_2seed_merged(
        STORE, "C1_live_s42", "C1_live_s2024", dataset,
        fallback_full_mname="C1_live", window_ids=windows,
    )
    return rows


def _eligible(rows: pd.DataFrame, active: dict) -> pd.DataFrame:
    # 按现役池与轮次过滤；本扫描只比较 1u 选单，不构造概率头分层。
    frame = filter_pool(rows, active.get("pool", "all_20"))
    frame = frame.loc[pd.to_numeric(frame["round_no"], errors="coerce").ge(int(active.get("min_season_round", 5)))].copy()
    frame = frame.loc[~frame["market"].astype(str).isin(set(active.get("watchlist_only_markets") or []))].copy()
    return frame


def _select(frame: pd.DataFrame, min_hk: float, score_gate: float = 1.8) -> pd.DataFrame:
    hk = pd.to_numeric(frame["hk_odds"], errors="coerce")
    score = pd.to_numeric(frame["score"], errors="coerce")
    candidates = frame.loc[hk.ge(min_hk) & score.ge(score_gate)].copy()
    if candidates.empty:
        return candidates
    # 水门先于同场最高分去重，确保降水门时高分低水单可被新候选替换。
    return candidates.sort_values(["score", "pair_id"], ascending=[False, True], kind="mergesort").drop_duplicates("match_id").copy()


def _sales_days(frame: pd.DataFrame) -> pd.Series:
    ko_bj = pd.to_datetime(frame["kickoff_utc"], format="mixed", utc=True).dt.tz_convert("Asia/Shanghai")
    return (ko_bj - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")


def _local_steam_filter(picks: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, int, int]:
    """复用生产泊松避雷计算，只读本地历史快照；不可重建的 API ticks 按生产 fail-open。"""
    if picks.empty:
        return picks.copy(), 0, 0
    keep = np.ones(len(picks), dtype=bool)
    observed = vetoed = 0
    for pos, row in enumerate(picks.to_dict(orient="records")):
        decision = pd.to_datetime(row.get("decision_as_of_utc"), utc=True, errors="coerce")
        if pd.isna(decision):
            continue
        key = (str(row.get("fixture_id", row.get("match_id", ""))), str(row.get("market_key", "")),
               str(row.get("side_tag", "")), decision.isoformat())
        if key not in _STEAM_CACHE:
            steam, _ = _calc_live_steam_6h(
                row, db_path=DB, as_of=decision.to_pydatetime(), history_fetcher=lambda *_: None,
            )
            _STEAM_CACHE[key] = steam
        steam = _STEAM_CACHE[key]
        if steam is None:
            continue
        observed += 1
        if steam < threshold:
            keep[pos] = False
            vetoed += 1
    return picks.loc[keep].copy(), observed, vetoed


def metrics(frame: pd.DataFrame, opportunities: int) -> dict:
    """按 90 分钟结算 unit；日级聚合后统一计算回撤及亏损销售日。"""
    if frame.empty:
        return {"opportunities": opportunities, "bets": 0, "coverage_pct": 0.0, "red": 0, "black": 0,
                "push": 0, "unbeaten_pct": 0.0, "longest_losing_streak": 0,
                "win_pct_ex_push": 0.0, "unit_total": 0.0,
                "losing_sales_days": 0, "unit_max_dd": 0.0, "pnl": 0.0, "pnl_max_dd": 0.0, "roi_pct": 0.0}
    data = frame.sort_values(["kickoff_utc", "match_id", "pair_id"], kind="mergesort")
    unit_s = pd.to_numeric(data["unit"], errors="coerce")
    hk_s = pd.to_numeric(data["hk_odds"], errors="coerce")
    if unit_s.isna().any() or hk_s.isna().any():
        raise ValueError("入选历史单缺少 unit/hk_odds，不得伪记为走盘或零水")
    unit = unit_s.to_numpy(float)
    hk = hk_s.to_numpy(float)
    stake = np.ones(len(data))
    pnl = np.where(unit > 0, unit * hk, unit) * stake
    day = _sales_days(data)
    daily = pd.DataFrame({"day": day.to_numpy(), "unit": unit * stake, "pnl": pnl}).groupby("day", sort=True).sum()
    unit_curve = np.r_[0.0, daily["unit"].cumsum().to_numpy(float)]
    pnl_curve = np.r_[0.0, daily["pnl"].cumsum().to_numpy(float)]
    current = longest = 0
    for value in unit:
        if value < -1e-12:
            current += 1
            longest = max(longest, current)
        elif value > 1e-12:
            current = 0
    losing_days = 0
    current = 0
    for value in daily["pnl"].to_numpy(float):
        if value < -1e-12:
            current += 1
            losing_days = max(losing_days, current)
        elif value > 1e-12:
            current = 0
    return {
        "opportunities": opportunities, "bets": len(data),
        "coverage_pct": round(len(data) / max(1, opportunities) * 100, 2),
        "red": int((unit > 1e-12).sum()), "black": int((unit < -1e-12).sum()),
        "push": int((np.abs(unit) <= 1e-12).sum()),
        "unbeaten_pct": round(float((unit >= -1e-12).mean() * 100), 2),
        "win_pct_ex_push": round(float((unit > 1e-12).sum() / max(1, (np.abs(unit) > 1e-12).sum()) * 100), 2),
        "unit_total": round(float(unit.sum()), 2),
        "longest_losing_streak": longest, "losing_sales_days": losing_days,
        "unit_max_dd": round(float(np.max(np.maximum.accumulate(unit_curve) - unit_curve)), 2),
        "pnl": round(float(pnl.sum()), 2),
        "pnl_max_dd": round(float(np.max(np.maximum.accumulate(pnl_curve) - pnl_curve)), 2),
        "roi_pct": round(float(pnl.sum() / max(1e-12, stake.sum()) * 100), 2),
    }


def _pick_key(row: pd.Series) -> tuple:
    """按完整合同键比较替换，避免对偶盘口共用 pair_id 时混淆。"""
    return (str(row.get("match_id", "")), str(row.get("market_key", "")),
            str(row.get("side_tag", "")), float(row.get("line", 0.0)))


def scan_track(
    rows: pd.DataFrame, track: str, gates: tuple[float, ...] = GATES, window_id: str | None = None,
    prepared: bool = False,
) -> pd.DataFrame:
    active = __import__("json").loads((ROOT / "model/registry/deployments/active.json").read_text(encoding="utf-8-sig"))
    frame = rows.copy() if prepared else _eligible(rows, active)
    if window_id:
        frame = frame.loc[frame["window_id"].astype(str).eq(window_id)].copy()
    opportunities = int(frame["match_id"].nunique())
    by_season = [*(c1exp.DEV_SEASONS), c1exp.REF_SEASON]
    output = []
    picks_by_gate = {}
    for gate in gates:
        picks = _select(frame, gate)
        steam_observed = steam_vetoed = 0
        if track == "live" and active.get("live_steam_veto_threshold") is not None:
            picks, steam_observed, steam_vetoed = _local_steam_filter(picks, float(active["live_steam_veto_threshold"]))
        picks_by_gate[gate] = picks
        for season in by_season:
            selected = picks.loc[picks["season"].astype(str).eq(season)].copy()
            season_opportunities = int(frame.loc[frame["season"].astype(str).eq(season), "match_id"].nunique())
            dev = season in c1exp.DEV_SEASONS
            output.append({"track": track, "min_hk": gate, "season": season,
                           "scope": "Dev" if dev else "2026-27参考季", "ledger": "1u纯选单",
                           "steam_observed": steam_observed, "steam_vetoed": steam_vetoed,
                           **metrics(selected, season_opportunities)})
        # Dev 合计在全期逐单时间序列上重算连黑与回撤，不能相加分季的序列指标。
        dev_rows = picks.loc[picks["season"].astype(str).isin(c1exp.DEV_SEASONS)].copy()
        dev_opportunities = int(frame.loc[frame["season"].astype(str).isin(c1exp.DEV_SEASONS), "match_id"].nunique())
        output.append({"track": track, "min_hk": gate, "season": "Dev 合计", "scope": "Dev 全期", "ledger": "1u纯选单",
                       "steam_observed": steam_observed, "steam_vetoed": steam_vetoed,
                       **metrics(dev_rows, dev_opportunities)})
    # 与 0.76 基准比较降水门新增或替换的单，逐单展示原单和新单 unit 符号，避免总账掩盖错失。
    base = picks_by_gate.get(0.76, _select(frame, 0.76))
    base_by_mid = base.set_index("match_id")
    for gate in gates:
        if gate >= 0.76:
            continue
        cand = picks_by_gate[gate].set_index("match_id")
        for mid in base_by_mid.index.union(cand.index):
            old = base_by_mid.loc[mid] if mid in base_by_mid.index else None
            new = cand.loc[mid] if mid in cand.index else None
            if old is not None and new is not None and _pick_key(old) == _pick_key(new):
                continue
            def color(row):
                if row is None:
                    return "未选"
                u = float(row["unit"])
                return "红" if u > 0 else "黑" if u < 0 else "走"
            output.append({"track": track, "min_hk": gate, "season": str((new if new is not None else old)["season"]),
                           "scope": "替换明细", "ledger": "选单变动",
                           "match_id": mid, "old_pair_id": None if old is None else old["pair_id"],
                           "old_result": color(old), "new_pair_id": None if new is None else new["pair_id"],
                           "new_result": color(new),
                           "old_contract": None if old is None else "|".join(map(str, _pick_key(old))),
                           "new_contract": None if new is None else "|".join(map(str, _pick_key(new))),
                           "delta_red": int(new is not None and float(new["unit"]) > 0) - int(old is not None and float(old["unit"]) > 0),
                           "delta_black": int(new is not None and float(new["unit"]) < 0) - int(old is not None and float(old["unit"]) < 0)})
    return pd.DataFrame(output)


def supplemental_summary(picks: pd.DataFrame) -> pd.DataFrame:
    """按 match_id 保留 0.76 原单，仅补 0.72 新增比赛，并重算合并风险。"""
    rows = []
    for track in ("early", "live"):
        track_picks = picks.loc[picks["track"].eq(track)]
        base = track_picks.loc[track_picks["min_hk"].eq(0.76)].copy()
        low = track_picks.loc[track_picks["min_hk"].eq(0.72)]
        added = low.loc[~low["match_id"].isin(base["match_id"])].copy()
        for season, scope in [*((s, "Dev") for s in c1exp.DEV_SEASONS), (c1exp.REF_SEASON, "2026-27参考季"), ("Dev 合计", "Dev 全期")]:
            if season == "Dev 合计":
                base_scope = base.loc[base["season"].astype(str).isin(c1exp.DEV_SEASONS)]
                added_scope = added.loc[added["season"].astype(str).isin(c1exp.DEV_SEASONS)]
            else:
                base_scope = base.loc[base["season"].astype(str).eq(season)]
                added_scope = added.loc[added["season"].astype(str).eq(season)]
            combined = pd.concat([base_scope, added_scope], ignore_index=True)
            baseline = metrics(base_scope, opportunities=0)
            delta = metrics(added_scope, opportunities=0)
            merged = metrics(combined, opportunities=0)
            rows.append({"track": track, "season": season, "scope": scope,
                         "base_bets": baseline["bets"], "added_bets": delta["bets"],
                         "added_red": delta["red"], "added_black": delta["black"], "added_push": delta["push"],
                         "combined_bets": merged["bets"], "combined_red": merged["red"],
                         "combined_black": merged["black"], "combined_push": merged["push"],
                         "combined_win_pct_ex_push": merged["win_pct_ex_push"],
                         "combined_unit_total": merged["unit_total"],
                         "combined_longest_losing_streak": merged["longest_losing_streak"],
                         "combined_unit_max_dd": merged["unit_max_dd"],
                         "combined_pnl": merged["pnl"], "combined_pnl_max_dd": merged["pnl_max_dd"]})
    return pd.DataFrame(rows)


def refresh_report_from_csv() -> None:
    """只用已生成汇总和逐单 CSV 刷新报告，不重新读取 OOF。"""
    lines = REPORT.read_text(encoding="utf-8").splitlines()
    header_at = next(i for i, line in enumerate(lines) if line.startswith("| track"))
    table_lines = []
    for line in lines[header_at:]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells and all(set(cell) <= set(":- ") for cell in cells):
            continue
        table_lines.append(cells)
    table = pd.DataFrame(table_lines[1:], columns=table_lines[0])
    report_cols = ["track", "min_hk", "season", "scope", "ledger", "steam_observed", "steam_vetoed",
                   "opportunities", "bets", "coverage_pct", "red", "black", "push", "win_pct_ex_push",
                   "unit_total", "unbeaten_pct", "longest_losing_streak", "losing_sales_days", "unit_max_dd",
                   "pnl", "pnl_max_dd", "roi_pct", "delta_red", "delta_black"]
    summary = table[[col for col in report_cols if col in table.columns]]
    picks = pd.read_csv(PICKS_REPORT, encoding="utf-8-sig")
    supplemental = supplemental_summary(picks).to_markdown(index=False)
    prefix = "\n".join(lines[:lines.index("## 早盘 / 临场分季及 Dev 全期汇总")])
    REPORT.write_text(
        prefix + "\n\n## 早盘 / 临场分季及 Dev 全期汇总\n\n" + summary.to_markdown(index=False) + "\n\n"
        + "## 0.76 优先、0.72 补无单场次\n\n" + supplemental + "\n\n"
        + "按 match_id 保留 0.76 原单；仅当该场次 0.76 无单时，补入 0.72 选单。连黑和回撤在合并后的完整序列上重算。\n\n"
        + f"逐单选单 CSV：`{PICKS_REPORT.name}`。替换对照严格按 `match_id + market_key + side_tag + line`；净增红黑相对 0.76 基准。\n",
        encoding="utf-8",
    )


def load_both() -> tuple[pd.DataFrame, pd.DataFrame]:
    expected = 36
    early_windows = RawOOFStore(c1exp.EARLY_RAW).list_windows("B0_early")
    live_windows = RawOOFStore(c1exp.L0_RAW).list_windows("V32_clean_base_live")
    if len(early_windows) != expected or len(live_windows) != expected:
        raise ValueError(f"全量扫描要求 36 窗，当前 early={len(early_windows)}、live={len(live_windows)}")
    print(f"[0/3] 确认 early/live 均有 36 个窗口", flush=True)
    t0 = time.perf_counter()
    early = _load_rows("early")
    print(f"[1/3] early rows={len(early)}; windows={early['window_id'].nunique()}，耗时 {time.perf_counter()-t0:.1f}s", flush=True)
    if early["window_id"].nunique() != expected:
        raise ValueError(f"early 实际覆盖 {early['window_id'].nunique()} 窗，要求 36 窗")
    t1 = time.perf_counter()
    live = _load_rows("live")
    print(f"[2/3] live rows={len(live)}; windows={live['window_id'].nunique()}，耗时 {time.perf_counter()-t1:.1f}s", flush=True)
    if live["window_id"].nunique() != expected:
        raise ValueError(f"live 实际覆盖 {live['window_id'].nunique()} 窗，要求 36 窗")
    return early, live


def main() -> int:
    parser = argparse.ArgumentParser(description="复用 V3.3 OOF 逐行评分扫描水位门槛")
    parser.add_argument("--smoke-window", default=None, help="仅输出指定 RawOOF 窗口，供全量前单窗复核")
    parser.add_argument("--output", default=None, help="可选报告路径；全量默认写研究报告，smoke 写隔离目录")
    parser.add_argument("--refresh-report-from-csv", action="store_true", help="复用现有汇总与逐单 CSV 刷新报告，不读 OOF")
    args = parser.parse_args()
    import json

    if args.refresh_report_from_csv:
        refresh_report_from_csv()
        print(f"[完成] 已从逐单 CSV 刷新报告：{REPORT}", flush=True)
        return 0

    if args.smoke_window:
        t0 = time.perf_counter()
        print(f"[1/3] 读取 early 单窗 {args.smoke_window} ...", flush=True)
        early = _load_rows("early", args.smoke_window)
        print(f"[1/3] early rows={len(early)}，耗时 {time.perf_counter()-t0:.1f}s", flush=True)
        t1 = time.perf_counter()
        print(f"[2/3] 读取 live 单窗 {args.smoke_window} ...", flush=True)
        live = _load_rows("live", args.smoke_window)
        print(f"[2/3] live rows={len(live)}，耗时 {time.perf_counter()-t1:.1f}s", flush=True)
    else:
        early, live = load_both()
    active = json.loads((ROOT / "model/registry/deployments/active.json").read_text(encoding="utf-8-sig"))
    early_frame = _eligible(early, active)
    live_frame = _eligible(live, active)
    if args.smoke_window:
        t2 = time.perf_counter()
        print(f"[3/3] 扫描六档水门（只做 1u；live 本地避雷快照）...", flush=True)
        early_rows = scan_track(early_frame, "early", window_id=args.smoke_window, prepared=True)
        live_rows = scan_track(live_frame, "live", window_id=args.smoke_window, prepared=True)
        print(f"[3/3] 扫描完成，耗时 {time.perf_counter()-t2:.1f}s", flush=True)
        output = Path(args.output) if args.output else SMOKE_REPORT
        label = f"单窗试跑：{args.smoke_window}（非全量结果）"
    else:
        t2 = time.perf_counter()
        print("[3/3] 计算六档选单、逐季及 Dev 全期指标（1u）...", flush=True)
        early_rows = scan_track(early_frame, "early", prepared=True)
        live_rows = scan_track(live_frame, "live", prepared=True)
        print(f"[3/3] 扫描完成，耗时 {time.perf_counter()-t2:.1f}s", flush=True)
        output = Path(args.output) if args.output else REPORT
        label = "全量 36 窗复用结果；1u 纯选单"
    rows = pd.concat([early_rows, live_rows], ignore_index=True)
    summary = rows.loc[rows["ledger"].ne("选单变动")].copy()
    if not args.smoke_window:
        # 各档与 0.76 基准按 track + season + scope 对齐，直接计算红黑净增。
        base = summary.loc[summary["min_hk"].eq(0.76), ["track", "season", "scope", "red", "black"]].rename(
            columns={"red": "base_red", "black": "base_black"}
        )
        summary = summary.merge(base, on=["track", "season", "scope"], how="left", validate="many_to_one")
        summary["delta_red"] = summary["red"] - summary["base_red"]
        summary["delta_black"] = summary["black"] - summary["base_black"]
        # 逐单 CSV 保留全部门槛的实际选单及合同键、标签和来源窗口，便于复核替换。
        pick_rows = []
        for track, frame in (("early", early_frame), ("live", live_frame)):
            for gate in GATES:
                picks = _select(frame, gate)
                if track == "live" and active.get("live_steam_veto_threshold") is not None:
                    picks, _, _ = _local_steam_filter(picks, float(active["live_steam_veto_threshold"]))
                picks = picks.copy()
                picks.insert(0, "track", track)
                picks.insert(1, "min_hk", gate)
                pick_rows.append(picks)
        pick_df = pd.concat(pick_rows, ignore_index=True)
        wanted = ["track", "min_hk", "season", "window_id", "match_id", "market_key", "side_tag", "line",
                  "pair_id", "market", "mcat", "round_no", "score", "hk_odds", "unit", "kickoff_utc"]
        pick_df[[c for c in wanted if c in pick_df.columns]].to_csv(PICKS_REPORT, index=False, encoding="utf-8-sig")
        supplemental = supplemental_summary(pick_df).to_markdown(index=False)
    else:
        supplemental = ""
    report_cols = ["track", "min_hk", "season", "scope", "ledger", "steam_observed", "steam_vetoed",
                   "opportunities", "bets", "coverage_pct", "red", "black", "push", "win_pct_ex_push",
                   "unit_total", "unbeaten_pct", "longest_losing_streak", "losing_sales_days", "unit_max_dd",
                   "pnl", "pnl_max_dd", "roi_pct", "delta_red", "delta_black"]
    table = summary[[c for c in report_cols if c in summary.columns]].to_markdown(index=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "# V3.3 五大最低港水扫描\n\n"
        f"- 状态：{label}\n"
        f"- 门槛：`{', '.join(f'{g:.2f}' for g in GATES)}`；评分门槛 `1.80`；最低轮次 `R5+`。\n"
        "- 选单顺序：active pool → R5+ → 观察玩法排除 → 港水门槛 → score ≥ 1.80 → 同场最高分 1 单。\n"
        + ("- 本扫描采用 1u 纯选单，不混入未复核的 H0+F2 分层；实时避雷只使用本地快照，缺失时按生产 fail-open。\n" if not args.smoke_window else "- 本单窗试跑只核 1u 选单，不拟合或重放 H0+F2。\n")
        + "- 实水账按 `unit>0: unit×hk`、`unit<=0: unit`；销售日按北京时间 12:00 切分。\n\n"
        "## 早盘 / 临场分季及 Dev 全期汇总\n\n" + table + "\n\n"
        + ("## 0.76 优先、0.72 补无单场次\n\n" + supplemental + "\n\n"
           "按 match_id 保留 0.76 原单；仅当该场次 0.76 无单时，补入 0.72 选单。连黑和回撤在合并后的完整序列上重算。\n\n" if supplemental else "")
        + (f"逐单选单 CSV：`{PICKS_REPORT.name}`。替换对照严格按 `match_id + market_key + side_tag + line`；净增红黑相对 0.76 基准。\n" if not args.smoke_window else ""),
        encoding="utf-8",
    )
    print(f"[已完成/2] early rows={len(early_rows)}; live rows={len(live_rows)}; output={output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

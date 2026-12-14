"""V3 统一 36 窗 OOF 评估入口；只读 OOF 与 active.json，结果写入研究总榜。"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

# 数值库导入前固定单线程，并禁止 Python 字节码缓存。
for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OOF_DIR = ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V33_F2_F5_d991/raw_oof"
DEFAULT_NAME = "V33_F2_F5_d991_live"
DEFAULT_RUN_NAME = "V3.3_live_prod_baseline"
ACTIVE_PATH = ROOT / "model/registry/deployments/active.json"
LIVE_DS = ROOT / "model/artifacts/datasets/big5_v32_live_t20_train_clean.parquet"
LEADERBOARD_CSV = ROOT / "research/leaderboard.csv"
LEADERBOARD_MD = ROOT / "docs/模型实验冠军总榜.md"
FAMILY_WEIGHTS = {name: 1.0 for name in ("lin_reg", "cls_bt", "krr_nys", "lgb_reg", "xgb_reg", "lgb_cls")}
ZPEN_MAX_ABS_ERROR = 0.0
DEV_SEASONS = ("2023-24", "2024-25", "2025-26")
REFERENCE_SEASON = "2026-27"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code"))
from core.picks_common import split_daily_tiers  # noqa: E402
from model.core.pools import POOL_ALIASES, filter_pool  # noqa: E402
from model.core.raw_oof_store import (  # noqa: E402
    RawOOFStore,
    combine_spec_component_scores,
    combine_view_family_duals,
    compute_ref_scales_from_duals,
)


def _zpen_parts(valid: pd.DataFrame, cal: pd.DataFrame, metadata: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """同窗算一次冻结标尺、原始底分和单位 zpen 扣分。"""
    global ZPEN_MAX_ABS_ERROR
    raw_parts: list[tuple[float, np.ndarray]] = []
    penalty_parts: list[tuple[float, np.ndarray]] = []
    direct_parts: list[tuple[float, np.ndarray]] = []
    for idx, component in enumerate(metadata["components"]):
        views = list(component["views"])
        weight = float(component["weight"])
        family_weights = {str(key): float(value) for key, value in component.get("family_weights", FAMILY_WEIGHTS).items()}
        va_duals = {(view, fam): valid[f"comp__{idx}__{view}__{fam}"].to_numpy(dtype=float)
                    for view in views for fam in family_weights}
        cal_duals = {(view, fam): cal[f"comp__{idx}__{view}__{fam}"].to_numpy(dtype=float)
                     for view in views for fam in family_weights}
        scales = compute_ref_scales_from_duals(cal, cal_duals, views, family_weights,
                                                cal_rounds=metadata.get("cal_rounds"))
        # zpen 对 gamma 线性；gamma=1 提取原始分数与单位扣分供各档共用。
        bundle = combine_view_family_duals(valid, va_duals, views, family_weights, scales,
                                            zpen_gamma=1.0, mkt_zcal=False, return_bundle=True)
        direct = combine_view_family_duals(valid, va_duals, views, family_weights, scales,
                                            zpen_gamma=0.30, mkt_zcal=False, return_bundle=True)
        raw_parts.append((weight, bundle["score_raw_odd"]))
        penalty_parts.append((weight, bundle["peer_conflict_penalty"]))
        direct_parts.append((weight, direct["score_policy"]))
    raw = combine_spec_component_scores(raw_parts)
    penalty = combine_spec_component_scores(penalty_parts)
    cached = raw - 0.30 * penalty
    direct = combine_spec_component_scores(direct_parts)
    error = float(np.max(np.abs(cached - direct))) if len(cached) else 0.0
    ZPEN_MAX_ABS_ERROR = max(ZPEN_MAX_ABS_ERROR, error)
    if error > 1e-15:
        raise AssertionError(f"zpen 线性缓存与现役重放误差超过 1e-15：{error:.3g}")
    return raw, penalty


def _derived_half_mask(frame: pd.DataFrame) -> np.ndarray:
    """识别不触发 zpen 的推导半场 team_total 与半场让角。"""
    market_key = frame.get("market_key", pd.Series("", index=frame.index)).fillna("").astype(str)
    is_half = pd.to_numeric(frame.get("is_half", pd.Series(0, index=frame.index)), errors="coerce")
    derived = frame.get("price_origin", pd.Series("", index=frame.index)).eq("model_derived")
    team_h1 = market_key.str.startswith(("home_", "away_")) & market_key.str.endswith("_h1")
    corner_h1 = market_key.eq("corner_asian_half")
    return (derived & is_half.eq(1) & (team_h1 | corner_h1)).to_numpy(dtype=bool)


def replay_oof(oof_dir: Path, name: str) -> pd.DataFrame:
    """逐窗单次读取 valid/cal Parquet，并缓存不同 zpen 档位分数。"""
    store = RawOOFStore(oof_dir)
    windows = sorted(store.list_windows(name))
    if len(windows) != 36:
        raise ValueError(f"统一基准要求 36 个窗口，实际找到 {len(windows)} 个：{oof_dir / name}")
    frames: list[pd.DataFrame] = []
    started = previous = time.perf_counter()
    print(f"[0/{len(windows)}] 开始逐窗只读一次 OOF，并缓存多档 zpen 分数", flush=True)
    for i, window_id in enumerate(windows, 1):
        stored = store.load_window_raw(name, window_id)
        metadata, valid, cal = stored["metadata"], stored["valid_raw"], stored["cal_tail_raw"]
        raw, unit_penalty = _zpen_parts(valid, cal, metadata)
        frame = valid.loc[:, [col for col in valid.columns if not col.startswith("comp__")]].copy()
        frame["match_id"] = pd.to_numeric(frame["match_id"], errors="raise").astype("int64")
        frame["score_raw_odd"] = raw
        frame["score_zpen_0"] = raw
        frame["score_zpen_015"] = raw - 0.15 * unit_penalty
        frame["score_zpen_030"] = raw - 0.30 * unit_penalty
        frame["score_zpen_030_no_derived_half"] = raw - 0.30 * unit_penalty * (~_derived_half_mask(frame))
        frame["zpen_penalty"] = unit_penalty * 0.30
        frame["window_id"] = window_id
        kickoff = pd.to_datetime(frame["kickoff_utc"], utc=True, format="mixed")
        sale_day = (kickoff.dt.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).dt.normalize()
        frame["sales_day"] = sale_day.dt.strftime("%Y-%m-%d")
        frames.append(frame)
        now = time.perf_counter()
        elapsed = now - started
        eta = elapsed * (len(windows) - i) / max(i, 1)
        print(f"[{i}/{len(windows)}] {window_id} 本步 {now-previous:.1f}s 累计 {elapsed:.1f}s 预计剩余 {eta:.1f}s", flush=True)
        previous = now
    replayed = pd.concat(frames, ignore_index=True)
    # RawOOFStore 刻意不复制轮次元信息；沿用实验脚本同一只读赛前数据集补赛季轮次。
    ds_cols = ["match_id", "team_played_min", "league"]
    ds = pd.read_parquet(LIVE_DS, columns=ds_cols, use_threads=False)
    ds["match_id"] = pd.to_numeric(ds["match_id"], errors="raise").astype("int64")
    replayed = replayed.merge(ds.drop_duplicates("match_id"), on="match_id", how="left", validate="many_to_one")
    replayed["round_no"] = pd.to_numeric(replayed["team_played_min"], errors="coerce") + 1
    print(f"zpen gamma=0.30 缓存对生产重放最大误差：{ZPEN_MAX_ABS_ERROR:.3g}（门槛 1e-15）", flush=True)
    return replayed


def select_picks(frame: pd.DataFrame, active: dict[str, Any], *, score_col: str,
                 watchlist: set[str]) -> pd.DataFrame:
    """按现役 R5+、all_20、水门、分数门槛、观察名单和同场单选重放正式池。"""
    eligible = frame.loc[pd.to_numeric(frame["round_no"], errors="coerce").ge(int(active.get("min_season_round", 5)))].copy()
    pool = POOL_ALIASES.get(str(active.get("pool", "all_20")), str(active.get("pool", "all_20")))
    eligible = filter_pool(eligible, pool)
    eligible = eligible.loc[pd.to_numeric(eligible["hk_odds"], errors="coerce").ge(float(active.get("min_hk", 0.76)))].copy()
    eligible["score"] = pd.to_numeric(eligible[score_col], errors="coerce")
    if watchlist:
        market = eligible.get("market", pd.Series("", index=eligible.index))
        eligible = eligible.loc[~market.isin(watchlist)].copy()
    # active.json 当前关闭发牌熔断；没有因果状态快照时不重建历史阈值状态。
    if active.get("card_drift_breaker_threshold") is not None:
        raise ValueError("active.json 启用了牌类熔断，但该 OOF 未包含可复算的因果漂移快照")
    actionable, _, _ = split_daily_tiers(
        eligible, thresholds=active.get("thresholds"),
        watchlist_top_n=int(active.get("daily_watchlist_top_n", 2)),
        match_cap=int(active.get("max_picks_per_match", 1)),
    )
    return actionable


def _pnl_values(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    unit = pd.to_numeric(frame["unit"], errors="coerce").fillna(0).to_numpy(dtype=float)
    hk = pd.to_numeric(frame["hk_odds"], errors="coerce").fillna(0).to_numpy(dtype=float)
    return unit, np.where(unit > 0, unit * hk, unit)


def risk_metrics(frame: pd.DataFrame) -> dict[str, float | int]:
    """计算平注实水指标；回撤按北京时间销售日聚合，连黑按逐单结算顺序。"""
    if frame.empty:
        return {"picks": 0, "win_rate_no_push": 0.0, "pnl_u": 0.0, "roi_pct": 0.0,
                "max_dd_u": 0.0, "max_losing_streak": 0}
    ordered = frame.sort_values(["kickoff_utc", "match_id"], kind="mergesort")
    unit, pnl = _pnl_values(ordered)
    decisive = unit != 0
    win_rate = float((unit > 0).sum() / decisive.sum() * 100) if decisive.any() else 0.0
    daily = pd.Series(pnl, index=ordered["sales_day"].astype(str)).groupby(level=0, sort=True).sum()
    cumulative = np.r_[0.0, daily.cumsum().to_numpy(dtype=float)]
    drawdown = float(np.max(np.maximum.accumulate(cumulative) - cumulative)) if len(cumulative) else 0.0
    changes = np.diff(np.r_[False, unit < 0, False].astype(np.int8))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    streak = int((ends - starts).max()) if len(starts) else 0
    return {"picks": int(len(ordered)), "win_rate_no_push": round(win_rate, 2),
            "pnl_u": round(float(pnl.sum()), 3), "roi_pct": round(float(pnl.sum() / len(pnl) * 100), 2),
            "max_dd_u": round(drawdown, 3), "max_losing_streak": streak}


def evaluate(picks: pd.DataFrame) -> dict[str, Any]:
    dev = picks.loc[picks["season"].astype(str).isin(DEV_SEASONS)]
    result: dict[str, Any] = risk_metrics(dev)
    season_metrics = {season: risk_metrics(dev.loc[dev["season"].astype(str).eq(season)]) for season in DEV_SEASONS}
    result["seasons_all_pos"] = all(float(item["pnl_u"]) > 0 for item in season_metrics.values())
    result["season_pnl_u"] = {season: item["pnl_u"] for season, item in season_metrics.items()}
    result["reference_26_27"] = risk_metrics(picks.loc[picks["season"].astype(str).eq(REFERENCE_SEASON)])
    return result


def plugin_ablation(oof: pd.DataFrame, active: dict[str, Any]) -> list[dict[str, Any]]:
    watch = set(active.get("watchlist_only_markets") or [])
    variants = [
        ("B0_bare", "score_zpen_0", set()),
        ("+watchlist_6", "score_zpen_0", watch),
        ("+zpen_0.15", "score_zpen_015", watch),
        ("+zpen_0.30", "score_zpen_030", watch),
        ("+zpen_0.30_no_derived_half", "score_zpen_030_no_derived_half", watch),
    ]
    rows = [{"variant": label, **evaluate(select_picks(oof, active, score_col=score, watchlist=markets))}
            for label, score, markets in variants]
    # 从现役 +zpen_0.30 方案逐项移除观察名单标签；zpen 单独回退到 0。
    for market in sorted(watch):
        rows.append({"variant": f"LOO - {market}", **evaluate(select_picks(
            oof, active, score_col="score_zpen_030", watchlist=watch - {market}))})
    rows.append({"variant": "LOO - zpen", **evaluate(select_picks(
        oof, active, score_col="score_zpen_0", watchlist=watch))})
    rows.append({"variant": "LOO - card_drift_breaker", "status": "现役配置关闭", **evaluate(select_picks(
        oof, active, score_col="score_zpen_030", watchlist=watch))})
    rows.append({"variant": "LOO - VIP_stake", "status": "1u 平注基准下关闭", **evaluate(select_picks(
        oof, active, score_col="score_zpen_030", watchlist=watch))})
    return rows


CSV_FIELDS = ("run_name", "note", "oof_dir", "model_name", "picks", "win_rate_no_push", "pnl_u", "roi_pct",
              "max_dd_u", "max_losing_streak", "seasons_all_pos", "season_pnl_u_json", "reference_26_27_json",
              "delta_pnl_u", "delta_roi_pct", "delta_dd_u")


def _csv_row(run_name: str, note: str, oof_dir: Path, model_name: str,
             metrics: dict[str, Any]) -> dict[str, str]:
    try:
        displayed_oof_dir = str(oof_dir.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        displayed_oof_dir = str(oof_dir.resolve())
    return {
        "run_name": run_name, "note": note, "oof_dir": displayed_oof_dir,
        "model_name": model_name, "picks": str(metrics["picks"]),
        "win_rate_no_push": str(metrics["win_rate_no_push"]), "pnl_u": str(metrics["pnl_u"]),
        "roi_pct": str(metrics["roi_pct"]), "max_dd_u": str(metrics["max_dd_u"]),
        "max_losing_streak": str(metrics["max_losing_streak"]),
        "seasons_all_pos": str(metrics["seasons_all_pos"]).lower(),
        "season_pnl_u_json": json.dumps(metrics["season_pnl_u"], ensure_ascii=False, sort_keys=True),
        "reference_26_27_json": json.dumps(metrics["reference_26_27"], ensure_ascii=False, sort_keys=True),
        "delta_pnl_u": "0.000", "delta_roi_pct": "0.00", "delta_dd_u": "0.000",
    }


def render_leaderboard(rows: list[dict[str, str]], ablations: list[dict[str, Any]], anchor_name: str) -> str:
    champion = max(rows, key=lambda row: (float(row["pnl_u"]), -float(row["max_dd_u"]), int(row["picks"])))
    lines = [
        "# 模型实验冠军总榜", "",
        "本页集中记录统一 36 窗 OOF 实验结果；评估口径见 [模型评估与实验规范](模型评估与实验规范.md)。", "",
        "## 当前冠军锚点", "",
        f"当前冠军：**{champion['run_name']}**，Dev 三季实水 PnL {champion['pnl_u']}u，ROI {champion['roi_pct']}%，日级最大回撤 {champion['max_dd_u']}u。",
        f"首发锚点：{anchor_name}。26-27 为开放参考季，单独列示，不参与 Dev 冠军判断。", "",
        "## 历史打擂榜", "",
        "| Run | 注数 | 去走胜率 | 实水 PnL (u) | ROI (%) | 日级最大回撤 (u) | 最长连黑 | Dev 三季全正 | ΔPnL / ΔROI / ΔDD |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :--- |",
    ]
    for row in sorted(rows, key=lambda item: (float(item["pnl_u"]), item["run_name"]), reverse=True):
        lines.append(f"| {row['run_name']} | {row['picks']} | {row['win_rate_no_push']}% | {float(row['pnl_u']):+.3f} | {row['roi_pct']}% | {row['max_dd_u']} | {row['max_losing_streak']} | {row['seasons_all_pos']} | {row['delta_pnl_u']}u / {row['delta_roi_pct']}pp / {row['delta_dd_u']}u |")
    lines.extend(["", "### 26-27 开放参考季", "",
                  "| Run | 注数 | 实水 PnL (u) | ROI (%) | 日级最大回撤 (u) |",
                  "| :--- | ---: | ---: | ---: | ---: |"])
    for row in rows:
        ref = json.loads(row["reference_26_27_json"])
        lines.append(f"| {row['run_name']} | {ref['picks']} | {float(ref['pnl_u']):+.3f} | {ref['roi_pct']}% | {ref['max_dd_u']} |")
    lines.extend(["", "## 裸模与插件逐项体检", "",
                  "六项观察名单标签分别执行 LOO；现役牌类熔断关闭。全表使用 1u 平注，主指标汇总 Dev 三季。",
                  "派生半场档对 home/away_*_h1 与 corner_asian_half 的推导盘口关闭 zpen 扣分。", "",
                  "| 方案 | 状态 | 注数 | 去走胜率 | 实水 PnL (u) | ROI (%) | 日级最大回撤 (u) | 最长连黑 | Dev 三季全正 |",
                  "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"])
    for row in ablations:
        lines.append(f"| {row['variant']} | {row.get('status', '启用')} | {row['picks']} | {row['win_rate_no_push']}% | {float(row['pnl_u']):+.3f} | {row['roi_pct']}% | {row['max_dd_u']} | {row['max_losing_streak']} | {row['seasons_all_pos']} |")
    lines.extend(["", "## 使用命令", "",
                  "设置 OMP_NUM_THREADS、OPENBLAS_NUM_THREADS、MKL_NUM_THREADS、NUMEXPR_NUM_THREADS 和 PYTHONDONTWRITEBYTECODE 为 1。",
                  "运行：python -B -u scripts/eval_benchmark.py --plugin-ablation --append-leaderboard", "",
                  "首发锚点使用 V3.3 F2/F5 双 seed 临场 T-20 RawOOFStore 的 36 个窗口。冠军比较仅使用开发季 2023-24 / 2024-25 / 2025-26，26-27 作为开放参考单独展示。", ""])
    return "\n".join(lines)


def update_leaderboard(row: dict[str, str], ablations: list[dict[str, Any]]) -> None:
    """按 run_name 幂等覆盖 CSV 行并确定性重渲染 Markdown。"""
    LEADERBOARD_CSV.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, str]] = []
    if LEADERBOARD_CSV.exists():
        with LEADERBOARD_CSV.open("r", encoding="utf-8-sig", newline="") as stream:
            existing = list(csv.DictReader(stream))
    previous = [item for item in existing if item["run_name"] != row["run_name"]]
    champ = max(previous, key=lambda item: float(item["pnl_u"])) if previous else None
    if champ:
        row["delta_pnl_u"] = f"{float(row['pnl_u']) - float(champ['pnl_u']):.3f}"
        row["delta_roi_pct"] = f"{float(row['roi_pct']) - float(champ['roi_pct']):.2f}"
        row["delta_dd_u"] = f"{float(row['max_dd_u']) - float(champ['max_dd_u']):.3f}"
    updated = previous + [row]
    with LEADERBOARD_CSV.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(updated)
    anchor = next((item["run_name"] for item in updated if item["run_name"] == DEFAULT_RUN_NAME), updated[0]["run_name"])
    LEADERBOARD_MD.parent.mkdir(parents=True, exist_ok=True)
    LEADERBOARD_MD.write_text(render_leaderboard(updated, ablations, anchor), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="V3 统一 36 窗 OOF 评估与插件体检")
    parser.add_argument("--oof-dir", type=Path, default=DEFAULT_OOF_DIR, help="RawOOFStore 根目录")
    parser.add_argument("--name", default=DEFAULT_NAME, help="RawOOFStore 模型臂名称")
    parser.add_argument("--note", default="V3.3 F2/F5 临场双 seed 36 窗基线", help="总榜备注")
    parser.add_argument("--append-leaderboard", action="store_true", help="幂等更新 CSV 并重渲染 Markdown 总榜")
    parser.add_argument("--plugin-ablation", action="store_true", help="生成裸模、插件阶梯与 LOO 对照")
    args = parser.parse_args()
    oof_dir = args.oof_dir if args.oof_dir.is_absolute() else ROOT / args.oof_dir
    active = json.loads(ACTIVE_PATH.read_text(encoding="utf-8-sig"))
    oof = replay_oof(oof_dir, args.name)
    ablations = plugin_ablation(oof, active)
    anchor = next(row for row in ablations if row["variant"] == "+zpen_0.30")
    run_name = DEFAULT_RUN_NAME if args.name == DEFAULT_NAME else args.name
    row = _csv_row(run_name, args.note, oof_dir, args.name, anchor)
    print("\n| 方案 | 注数 | 去走胜率 | PnL(u) | ROI(%) | 最大回撤(u) | 最长连黑 | Dev全正 |", flush=True)
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |", flush=True)
    for item in ablations:
        print(f"| {item['variant']} | {item['picks']} | {item['win_rate_no_push']} | {item['pnl_u']} | {item['roi_pct']} | {item['max_dd_u']} | {item['max_losing_streak']} | {item['seasons_all_pos']} |", flush=True)
    print(f"26-27 开放参考季：{anchor['reference_26_27']}", flush=True)
    if args.append_leaderboard:
        update_leaderboard(row, ablations)
        print(f"总榜已更新：{LEADERBOARD_CSV} / {LEADERBOARD_MD}", flush=True)


if __name__ == "__main__":
    main()

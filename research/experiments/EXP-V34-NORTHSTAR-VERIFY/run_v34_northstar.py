"""V3.4 现役双轨（live_j1 与 early）零训练完整北极星验证脚本。

只读复用现役 36 窗双 seed RawOOFStore 与 scripts/eval_benchmark.py 同源口径，
不触发任何模型训练、不写 SQLite 主库、不改线上 active.json 与总榜。
"""
from __future__ import annotations

import os

# 数值库导入前强制单线程并禁用 Python 字节码缓存，防止线程争抢与缓存残留。
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ctypes
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "code"))

from model.core.raw_oof_store import (  # noqa: E402
    RawOOFStore,
    combine_spec_component_scores,
    combine_view_family_duals,
    compute_ref_scales_from_duals,
)
from scripts.eval_benchmark import (  # noqa: E402
    ACTIVE_PATH,
    DEV_SEASONS,
    EARLY_DS,
    EARLY_NAME,
    EARLY_OOF_DIR,
    J1_DS,
    J1_NAME,
    J1_OOF_DIR,
    REFERENCE_SEASON,
    _eligible_pool,
    _pnl_values,
    _r5_pool,
    _report_metrics,
    _select_variants,
    _week_context,
    diff_rbp,
    evaluate,
    season_drift,
    slice_report,
    topk_report,
)

# 固定底座配方：保持极简低自由度，避免组合爆炸。
ALL_FAMILIES = ("lin_reg", "cls_bt", "krr_nys", "lgb_reg", "xgb_reg", "lgb_cls")
ALL_VIEWS = ("L6d", "L6c", "L3c", "L7d", "L1c", "Lfh")
VIEWS_NO_LFH = tuple(v for v in ALL_VIEWS if v != "Lfh")
WEIGHT_EQ6 = {fam: 1.0 for fam in ALL_FAMILIES}
WEIGHT_TREE75 = {
    "lgb_reg": 0.25,
    "xgb_reg": 0.25,
    "lgb_cls": 0.25,
    "lin_reg": 1.0 / 12.0,
    "cls_bt": 1.0 / 12.0,
    "krr_nys": 1.0 / 12.0,
}

BASE_SPECS: dict[str, tuple[tuple[str, ...], dict[str, float], str]] = {
    "F0_eq6": (ALL_VIEWS, WEIGHT_EQ6, "现役等权 6 视角 × 6 族"),
    "F1_tree75": (ALL_VIEWS, WEIGHT_TREE75, "6 视角 + 树族占 75%（线性/核族占 25%）"),
    "F2_drop_Lfh": (VIEWS_NO_LFH, WEIGHT_EQ6, "去 Lfh 5 视角 + 6 族等权"),
    "F3_tree75_drop_Lfh": (VIEWS_NO_LFH, WEIGHT_TREE75, "去 Lfh 5 视角 + 树族占 75%"),
}

# 临场细扫门槛与早盘门槛设置。
LIVE_GATES = (1.80, 1.82, 1.84, 1.85, 1.86, 1.88, 1.90)
EARLY_GATES = (1.80, 1.85, 1.90)
ZPEN_LEVELS = (0.30, 0.15)

REPORT_PATH = HERE / "report.md"
SUMMARY_PATH = HERE / "summary.json"


def set_below_normal_priority() -> None:
    """Windows 下显式声明句柄类型并设置 BelowNormal 优先级，防止卡顿。"""
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel32.SetPriorityClass.restype = ctypes.c_int
        handle = kernel32.GetCurrentProcess()
        kernel32.SetPriorityClass(handle, 0x00004000)
    except (AttributeError, OSError):
        pass


def compute_window_base_scores(
    valid: pd.DataFrame,
    cal: pd.DataFrame,
    metadata: dict[str, Any],
    views: tuple[str, ...],
    family_weights: dict[str, float],
    *,
    verify_gamma_030: bool = False,
) -> tuple[np.ndarray, np.ndarray, float]:
    """在单窗内严格按 eval_benchmark 同源逻辑合成双 seed 原始分与单位 zpen 扣分。"""
    raw_parts: list[tuple[float, np.ndarray]] = []
    pen_parts: list[tuple[float, np.ndarray]] = []
    direct_parts: list[tuple[float, np.ndarray]] = []
    cal_rounds = metadata.get("cal_rounds")

    for idx, component in enumerate(metadata["components"]):
        comp_views = list(views)
        weight = float(component["weight"])
        va_duals = {
            (view, fam): valid[f"comp__{idx}__{view}__{fam}"].to_numpy(dtype=float)
            for view in comp_views
            for fam in family_weights
        }
        cal_duals = {
            (view, fam): cal[f"comp__{idx}__{view}__{fam}"].to_numpy(dtype=float)
            for view in comp_views
            for fam in family_weights
        }
        scales = compute_ref_scales_from_duals(
            cal, cal_duals, comp_views, family_weights, cal_rounds=cal_rounds
        )
        bundle = combine_view_family_duals(
            valid, va_duals, comp_views, family_weights, scales,
            zpen_gamma=1.0, mkt_zcal=False, return_bundle=True,
        )
        raw_parts.append((weight, bundle["score_raw_odd"]))
        pen_parts.append((weight, bundle["peer_conflict_penalty"]))
        if verify_gamma_030:
            direct = combine_view_family_duals(
                valid, va_duals, comp_views, family_weights, scales,
                zpen_gamma=0.30, mkt_zcal=False, return_bundle=True,
            )
            direct_parts.append((weight, direct["score_policy"]))

    raw = combine_spec_component_scores(raw_parts)
    unit_pen = combine_spec_component_scores(pen_parts)
    max_err = 0.0
    if verify_gamma_030 and len(raw):
        direct_all = combine_spec_component_scores(direct_parts)
        max_err = float(np.max(np.abs((raw - 0.30 * unit_pen) - direct_all)))
        if max_err > 1e-12:
            raise AssertionError(f"zpen=0.30 缓存误差超限：{max_err:.3g}")
    return raw, unit_pen, max_err


def replay_track_all_bases(
    track: str, oof_dir: Path, arm_name: str, dataset_path: Path
) -> tuple[pd.DataFrame, float]:
    """逐窗只读一次 OOF，一次性产出 4 个底座的 zpen=0.30 与 zpen=0.15 分数列。"""
    store = RawOOFStore(oof_dir)
    windows = sorted(store.list_windows(arm_name))
    if len(windows) != 36:
        raise ValueError(f"{track} 要求 36 个月窗，实际找到 {len(windows)} 个：{oof_dir / arm_name}")

    frames: list[pd.DataFrame] = []
    max_f0_err = 0.0
    t0 = prev = time.perf_counter()
    print(f"[0/{len(windows)}] [{track}] 开始逐窗只读重放 4 个底座（{arm_name}）", flush=True)

    for i, window_id in enumerate(windows, 1):
        stored = store.load_window_raw(arm_name, window_id)
        meta, valid, cal = stored["metadata"], stored["valid_raw"], stored["cal_tail_raw"]
        frame = valid.loc[:, [c for c in valid.columns if not c.startswith("comp__")]].copy()
        frame["match_id"] = pd.to_numeric(frame["match_id"], errors="raise").astype("int64")
        frame["window_id"] = window_id

        for base_id, (views, fw, _) in BASE_SPECS.items():
            raw, unit_pen, err = compute_window_base_scores(
                valid, cal, meta, views, fw, verify_gamma_030=(base_id == "F0_eq6")
            )
            if base_id == "F0_eq6":
                max_f0_err = max(max_f0_err, err)
            frame[f"{base_id}__z030"] = raw - 0.30 * unit_pen
            frame[f"{base_id}__z015"] = raw - 0.15 * unit_pen

        kickoff = pd.to_datetime(frame["kickoff_utc"], utc=True, format="mixed")
        sale_day = (kickoff.dt.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).dt.normalize()
        frame["sales_day"] = sale_day.dt.strftime("%Y-%m-%d")
        iso_week = sale_day.dt.isocalendar()
        frame["sales_week"] = iso_week["year"].astype(str) + "-W" + iso_week["week"].astype(str).str.zfill(2)
        frames.append(frame)

        now = time.perf_counter()
        elapsed = now - t0
        eta = elapsed * (len(windows) - i) / max(i, 1)
        if i in (1, 12, 24, len(windows)):
            print(
                f"[{i}/{len(windows)}] [{track}] {window_id} 本步 {now - prev:.1f}s 累计 {elapsed:.1f}s 预计剩余 {eta:.1f}s",
                flush=True,
            )
        prev = now

    replayed = pd.concat(frames, ignore_index=True)

    # 从关联只读 Parquet 补齐轮次与联赛元信息，严格校验 match_id 唯一且零缺失。
    ds = pd.read_parquet(dataset_path, columns=["match_id", "team_played_min", "league"], use_threads=False)
    ds["match_id"] = pd.to_numeric(ds["match_id"], errors="raise").astype("int64")
    ds_meta = ds.groupby("match_id", sort=False).agg(
        n_played=("team_played_min", "nunique"),
        n_league=("league", "nunique"),
        team_played_min=("team_played_min", "first"),
        league=("league", "first"),
    )
    if (ds_meta["n_played"].ne(1) | ds_meta["n_league"].ne(1)).any():
        raise ValueError(f"{track} 数据集存在同一 match_id 轮次/联赛不一致")
    ds_unique = ds_meta[["team_played_min", "league"]].reset_index()
    oof_ids = replayed["match_id"].drop_duplicates()
    if not oof_ids.isin(ds_unique["match_id"]).all():
        raise ValueError(f"{track} OOF 存在未匹配到数据集的 match_id")
    replayed = replayed.merge(ds_unique, on="match_id", how="left", validate="many_to_one")
    replayed["round_no"] = pd.to_numeric(replayed["team_played_min"], errors="coerce") + 1
    if replayed["round_no"].isna().any():
        raise ValueError(f"{track} round_no 出现缺失值")
    print(f"[{track}] 36 窗重放完成：共 {len(oof_ids)} 场，F0 zpen 校验最大误差 {max_f0_err:.3g}", flush=True)
    return replayed, max_f0_err


def paired_day_bootstrap(
    candidate: pd.DataFrame, baseline: pd.DataFrame, *, n_boot: int = 3000, seed: int = 20261214
) -> dict[str, float]:
    """按 Dev 销售日配对 bootstrap，检验候选相对现役的实水 PnL 差值区间。"""
    def _daily_pnl(df: pd.DataFrame) -> dict[str, float]:
        sub = df.loc[df["season"].astype(str).isin(DEV_SEASONS)]
        if sub.empty:
            return {}
        _, pnl = _pnl_values(sub)
        return pd.Series(pnl, index=sub["sales_day"].astype(str)).groupby(level=0, sort=True).sum().to_dict()

    a = _daily_pnl(candidate)
    b = _daily_pnl(baseline)
    days = sorted(set(a) | set(b))
    if not days:
        return {"delta_pnl_u": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_two_sided": 1.0}
    delta = np.asarray([a.get(d, 0.0) - b.get(d, 0.0) for d in days], dtype=float)
    obs = float(delta.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    draws = delta[idx].sum(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    # 零假设中心化后计算双侧 p 值，避免只看原始抽样偏移。
    centered = draws - float(np.mean(draws))
    p_val = float((1 + np.count_nonzero(np.abs(centered) >= abs(obs))) / (n_boot + 1))
    return {
        "delta_pnl_u": round(obs, 3),
        "ci_low": round(float(lo), 3),
        "ci_high": round(float(hi), 3),
        "p_two_sided": round(p_val, 4),
    }


def northstar_row_md(label: str, row: dict[str, Any]) -> str:
    """按评估规范标准 14 列单行模板格式化一行 Markdown 表格。"""
    ref_u = float(row["reference_26_27"]["pure_unit"])
    return (
        f"| {label} | {row['picks']} | {row['weekly_picks']:.2f} | {row['mcat_mix']} | "
        f"{row['unbeaten_rate']:.2f}% | {row['win_rate_no_push']:.2f}% | "
        f"{row['pure_unit']:+.3f} | {row['pure_unit_dd']:.3f} | "
        f"{row['pnl_u']:+.3f} | {row['max_dd_u']:.3f} | {row['roi_pct']:+.2f}% | "
        f"{row['max_losing_streak']} | {row['max_losing_days']} | {ref_u:+.3f} |"
    )


def northstar_header_md() -> list[str]:
    return [
        "| 方案 / 版本 | 注数 | 周均单数 | 球 / 角 / 牌占比 | 不败率 | 去走胜率 | 纯 unit | 纯 unit 回撤 | 实水 PnL | 实水回撤 | 实际 ROI | 最长连黑单 | 最长连亏日 | 2026-27 纯 unit |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]


def season_rows_md(label: str, drift: dict[str, Any], metrics: dict[str, Any]) -> list[str]:
    """生成逐季 4 行表（含出单率、不败率、纯 unit、实水 PnL、实水回撤）。"""
    lines = []
    for season in (*DEV_SEASONS, REFERENCE_SEASON):
        d = drift["seasons"][season]
        m = metrics["season_metrics"][season]
        lines.append(
            f"| {label} | {season} | {d['effective_matches_r5_plus']} | {m['picks']} | "
            f"{d['pick_rate_pct']:.2f}% | {m['wins']}/{m['losses']}/{m['pushes']} | "
            f"{m['unbeaten_rate']:.2f}% | {m['pure_unit']:+.3f} | {m['pnl_u']:+.3f} | {m['max_dd_u']:.3f} |"
        )
    return lines


def evaluate_track(track: str, oof: pd.DataFrame, active: dict[str, Any]) -> dict[str, Any]:
    """对单轨完成第 1 层底座比拼 + 第 2 层插件/门槛扫描。"""
    base_pool = _eligible_pool(oof, active)
    r5 = _r5_pool(oof, active)
    active_weeks, season_weeks, _ = _week_context(base_pool)
    watch6 = frozenset(active.get("watchlist_only_markets") or [])
    watch5 = frozenset(m for m in watch6 if m != "全场主队角球*")

    # 第 1 层：锁定现役插件 (+watchlist_6 + zpen_0.30, gate=1.80) 对比 4 个底座。
    l1_variants = [(base_id, f"{base_id}__z030", watch6) for base_id in BASE_SPECS]
    l1_picks = _select_variants(base_pool, active, l1_variants, score_min=1.80, prepared=True)
    f0_picks = l1_picks["F0_eq6"]

    l1_rows: list[dict[str, Any]] = []
    l1_slices: dict[str, list[dict[str, Any]]] = {}
    l1_drifts: dict[str, dict[str, Any]] = {}
    for base_id in BASE_SPECS:
        picks = l1_picks[base_id]
        met = _report_metrics(picks, active_weeks, season_weeks, None if base_id == "F0_eq6" else f0_picks)
        met["base_id"] = base_id
        met["desc"] = BASE_SPECS[base_id][2]
        met["bootstrap_vs_f0"] = (
            {"delta_pnl_u": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_two_sided": 1.0}
            if base_id == "F0_eq6"
            else paired_day_bootstrap(picks, f0_picks)
        )
        l1_rows.append(met)
        l1_slices[base_id] = slice_report(picks, active_weeks, season_weeks)
        l1_drifts[base_id] = season_drift(r5, picks, season_weeks)

    l1_topk = topk_report(base_pool, active, l1_variants, f0_picks, active_weeks, season_weeks)

    # 选出第 1 层非 F0 里按北极星排序最靠前的挑战底座（先红线通过、再不败率、再实水回撤）。
    challengers = [r for r in l1_rows if r["base_id"] != "F0_eq6"]
    challengers.sort(
        key=lambda r: (
            not bool(r["guard_pass"]),
            -float(r["unbeaten_rate"]),
            float(r["max_dd_u"]),
            -float(r["pure_unit"]),
        )
    )
    top_challenger = challengers[0]["base_id"]

    # 第 2 层：按轨道聚焦用户关心的插件与门槛扫描。
    l2_rows: list[dict[str, Any]] = []
    l2_drifts: dict[str, dict[str, Any]] = {}
    l2_extra_topk: list[dict[str, Any]] = []
    l2_slices: dict[str, list[dict[str, Any]]] = {}

    if track == "live_j1":
        # 临场重点：F0_eq6 与第 1 层最强挑战底座，扫 zpen 0.30/0.15 × 细门槛 1.80..1.90。
        target_bases = ["F0_eq6"] + ([top_challenger] if top_challenger != "F0_eq6" else [])
        for base_id in target_bases:
            for zpen in ZPEN_LEVELS:
                col = f"{base_id}__z{int(round(zpen * 100)):03d}"
                for gate in LIVE_GATES:
                    label = f"{base_id} + zpen_{zpen:.2f} @ {gate:.2f}"
                    picks = _select_variants(
                        base_pool, active, [(label, col, watch6)], score_min=gate, prepared=True
                    )[label]
                    met = _report_metrics(picks, active_weeks, season_weeks, f0_picks)
                    met["label"] = label
                    met["base_id"] = base_id
                    met["zpen"] = zpen
                    met["gate"] = gate
                    met["watchlist"] = "watch6"
                    l2_rows.append(met)
                    if gate in (1.80, 1.84, 1.85, 1.86) and zpen == 0.15:
                        l2_drifts[label] = season_drift(r5, picks, season_weeks)
                        l2_slices[label] = slice_report(picks, active_weeks, season_weeks)

        # 补充对照：临场放回「全场主队角球*」（watch5）逐季对比。
        label_w5 = "F0_eq6 + watch5(放回主队角*) + zpen_0.30 @ 1.80"
        picks_w5 = _select_variants(
            base_pool, active, [(label_w5, "F0_eq6__z030", watch5)], score_min=1.80, prepared=True
        )[label_w5]
        met_w5 = _report_metrics(picks_w5, active_weeks, season_weeks, f0_picks)
        met_w5.update({"label": label_w5, "base_id": "F0_eq6", "zpen": 0.30, "gate": 1.80, "watchlist": "watch5"})
        l2_rows.append(met_w5)
        l2_drifts[label_w5] = season_drift(r5, picks_w5, season_weeks)

        # 补充等量 Top-K：对比 F0/challenger × zpen 0.30/0.15 在同注数下的排序实力。
        tk_variants = [
            (f"{b} + zpen_{z:.2f}", f"{b}__z{int(round(z * 100)):03d}", watch6)
            for b in target_bases
            for z in ZPEN_LEVELS
        ]
        l2_extra_topk = topk_report(base_pool, active, tk_variants, f0_picks, active_weeks, season_weeks)
    else:
        # 早盘重点：F0_eq6 与 F1_tree75（若最强非 F1 则一并纳入），对比 watch6 vs watch5 × zpen 0.30/0.15 × 门槛 1.80/1.85/1.90。
        target_bases = ["F0_eq6", "F1_tree75"]
        if top_challenger not in target_bases:
            target_bases.append(top_challenger)
        for base_id in target_bases:
            for w_label, w_set in (("watch6", watch6), ("watch5(放回主队角*)", watch5)):
                for zpen in ZPEN_LEVELS:
                    col = f"{base_id}__z{int(round(zpen * 100)):03d}"
                    for gate in EARLY_GATES:
                        label = f"{base_id} + {w_label} + zpen_{zpen:.2f} @ {gate:.2f}"
                        picks = _select_variants(
                            base_pool, active, [(label, col, w_set)], score_min=gate, prepared=True
                        )[label]
                        met = _report_metrics(picks, active_weeks, season_weeks, f0_picks)
                        met["label"] = label
                        met["base_id"] = base_id
                        met["zpen"] = zpen
                        met["gate"] = gate
                        met["watchlist"] = w_label
                        l2_rows.append(met)
                        if gate in (1.80, 1.85) and base_id in ("F0_eq6", "F1_tree75"):
                            l2_drifts[label] = season_drift(r5, picks, season_weeks)
                            if gate == 1.80:
                                l2_slices[label] = slice_report(picks, active_weeks, season_weeks)

        tk_variants = [
            (f"{b} + {wl} + zpen_{z:.2f}", f"{b}__z{int(round(z * 100)):03d}", ws)
            for b in ("F0_eq6", "F1_tree75")
            for wl, ws in (("watch6", watch6), ("watch5", watch5))
            for z in ZPEN_LEVELS
        ]
        l2_extra_topk = topk_report(base_pool, active, tk_variants, f0_picks, active_weeks, season_weeks)

    return {
        "track": track,
        "active_weeks": active_weeks,
        "top_challenger": top_challenger,
        "l1_rows": l1_rows,
        "l1_topk": l1_topk,
        "l1_slices": l1_slices,
        "l1_drifts": l1_drifts,
        "l2_rows": l2_rows,
        "l2_drifts": l2_drifts,
        "l2_slices": l2_slices,
        "l2_extra_topk": l2_extra_topk,
    }


def render_report(results: dict[str, dict[str, Any]], max_errors: dict[str, float]) -> str:
    """生成完整北极星 Markdown 总报告。"""
    lines: list[str] = [
        "# EXP-V34-NORTHSTAR-VERIFY：现役双轨（live_j1 + early）零训练北极星验真报告",
        "",
        "- **口径说明**：只读复用现役原生 `live_j1`（36 窗双 seed，硬终盘 `σ=0.008`）与无泄漏 `early`（36 窗双 seed，19:00）`RawOOFStore`，复用 `scripts/eval_benchmark.py` 同源核算函数；`1u` 平注，R5+、`all_20`、`hk >= 0.76`、同场最多 1 单。",
        f"- **一致性硬校验**：重放现役 `F0_eq6 + watchlist_6 + zpen_0.30` 缓存误差 `live_j1 = {max_errors['live_j1']:.3g}`、`early = {max_errors['early']:.3g}`（门槛 `<= 1e-12`）。",
        "- **防过拟合边界**：所有排序、显著性检验与门槛扫描严格基于 Dev 三季（`2023-24 / 2024-25 / 2025-26`）；`2026-27` 仅列最右参考列，不参与挑选。",
        "",
    ]

    for track, title in (("live_j1", "一、现役临场 `live_j1`（原生 J1 36 窗，纠偏真考卷）"), ("early", "二、无泄漏早盘 `early`（19:00 36 窗）")):
        res = results[track]
        lines.extend([f"## {title}", ""])

        # 第 1 层总表
        lines.extend(["### 1. 第 1 层：锁定现役插件（`+watchlist_6 + zpen_0.30 @ 1.80`）对比 4 个底座", ""])
        lines.extend(northstar_header_md())
        for row in res["l1_rows"]:
            lines.append(northstar_row_md(row["base_id"], row))
        lines.append("")
        for row in res["l1_rows"]:
            bs = row["bootstrap_vs_f0"]
            lines.append(
                f"- `{row['base_id']}`（{row['desc']}）：红线={row['guard_pass']}，红/黑/走 `{row['wins']}/{row['losses']}/{row['pushes']}`，"
                f"相对 F0 差异：`{row['diff_rbp']}`；销售日配对 bootstrap `ΔPnL = {bs['delta_pnl_u']:+.3f}u`，95% CI `[{bs['ci_low']:+.3f}, {bs['ci_high']:+.3f}]`，双侧 `p = {bs['p_two_sided']:.4f}`。"
            )
        lines.append("")

        # 第 1 层等量 Top-K
        lines.extend(["### 2. 第 1 层严格等量 Top-K 对照", ""])
        lines.extend(northstar_header_md())
        for row in res["l1_topk"]:
            lines.append(northstar_row_md(f"{row['variant']} Top-K", row))
        lines.append("")
        for row in res["l1_topk"]:
            lines.append(f"- `{row['variant']} Top-K`（Dev {row['topk_dev']} 单 / 26-27 {row['topk_ref']} 单）：相对 F0 差异 `{row['diff_rbp']}`。")
        lines.append("")

        # 第 1 层分季明细
        lines.extend(["### 3. 第 1 层分季明细与出单率检查", ""])
        lines.append("| 底座 | 赛季 | R5+ 场次 | 注数 | 出单率 | 红/黑/走 | 不败率 | 纯 unit | 实水 PnL | 实水回撤 |")
        lines.append("| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |")
        for row in res["l1_rows"]:
            lines.extend(season_rows_md(row["base_id"], res["l1_drifts"][row["base_id"]], row))
        lines.append("")

        # 第 1 层 9 切片（F0 vs top_challenger）
        show_slice_ids = ["F0_eq6", res["top_challenger"]]
        if track == "early" and "F1_tree75" not in show_slice_ids:
            show_slice_ids.append("F1_tree75")
        lines.extend(["### 4. 第 1 层真盘与推盘 × 球角牌 9 切片（基准 vs 核心候选）", ""])
        lines.append("| 底座 | 来源 | 品类 | 注数 | 红/黑/走 | 不败率 | 去走胜率 | 纯 unit | 实水 PnL | 实水回撤 | ROI |")
        lines.append("| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for bid in show_slice_ids:
            for s in res["l1_slices"][bid]:
                lines.append(
                    f"| {bid} | {s['origin']} | {s['mcat']} | {s['picks']} | {s['wins']}/{s['losses']}/{s['pushes']} | "
                    f"{s['unbeaten_rate']:.2f}% | {s['win_rate_no_push']:.2f}% | {s['pure_unit']:+.3f} | "
                    f"{s['pnl_u']:+.3f} | {s['max_dd_u']:.3f} | {s['roi_pct']:+.2f}% |"
                )
        lines.append("")

        # 第 2 层插件与门槛细扫
        lines.extend(["### 5. 第 2 层：插件（`zpen` / 观察名单）与门槛扫描", ""])
        lines.extend(northstar_header_md())
        for row in res["l2_rows"]:
            lines.append(northstar_row_md(row["label"], row))
        lines.append("")
        lines.append("**相对现役基准（`F0_eq6 + watchlist_6 + zpen_0.30 @ 1.80`）红黑走增减与三季红线：**")
        lines.append("")
        for row in res["l2_rows"]:
            lines.append(
                f"- `{row['label']}`：红线={row['guard_pass']}，三季实水 `{row['season_pnl_u']}`，相对现役差异 `{row['diff_rbp']}`。"
            )
        lines.append("")

        # 第 2 层关键方案等量 Top-K
        lines.extend(["### 6. 第 2 层关键组合等量 Top-K 对照", ""])
        lines.extend(northstar_header_md())
        for row in res["l2_extra_topk"]:
            lines.append(northstar_row_md(f"{row['variant']} Top-K", row))
        lines.append("")

        # 第 2 层关键组合分季明细
        if res["l2_drifts"]:
            lines.extend(["### 7. 第 2 层关键候选分季拆账", ""])
            lines.append("| 候选方案 | 赛季 | R5+ 场次 | 注数 | 出单率 | 红/黑/走 | 不败率 | 纯 unit | 实水 PnL | 实水回撤 |")
            lines.append("| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |")
            row_map = {r["label"]: r for r in res["l2_rows"]}
            for lbl, drift in res["l2_drifts"].items():
                lines.extend(season_rows_md(lbl, drift, row_map[lbl]))
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    set_below_normal_priority()
    t0 = time.perf_counter()
    active = json.loads(ACTIVE_PATH.read_text(encoding="utf-8"))
    results: dict[str, dict[str, Any]] = {}
    max_errors: dict[str, float] = {}

    tracks = (
        ("live_j1", J1_OOF_DIR, J1_NAME, J1_DS),
        ("early", EARLY_OOF_DIR, EARLY_NAME, EARLY_DS),
    )
    print(f"[0/{len(tracks)}] 启动 V3.4 现役双轨零训练北极星验真", flush=True)
    for idx, (track, oof_dir, arm_name, ds_path) in enumerate(tracks, 1):
        step_start = time.perf_counter()
        oof, err = replay_track_all_bases(track, oof_dir, arm_name, ds_path)
        max_errors[track] = err
        results[track] = evaluate_track(track, oof, active)
        elapsed = time.perf_counter() - t0
        eta = elapsed * (len(tracks) - idx) / idx
        print(
            f"[{idx}/{len(tracks)}] [{track}] 评测完毕，本轨耗时 {time.perf_counter() - step_start:.1f}s，预计剩余 {eta:.1f}s",
            flush=True,
        )

    report_md = render_report(results, max_errors)
    REPORT_PATH.write_text(report_md, encoding="utf-8")
    SUMMARY_PATH.write_text(
        json.dumps({"max_errors": max_errors, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"全部完成，总耗时 {time.perf_counter() - t0:.1f}s；报告已写入：{REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()

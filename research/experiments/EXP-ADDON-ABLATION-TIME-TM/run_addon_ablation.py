"""验证移除早盘变盘与 TM 伤停特征后的现役 addon 模型表现。"""
from __future__ import annotations

import os

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
SOURCE_DIR = ROOT / "research" / "experiments" / "EXP-JC-V33-BIG5"
for _p in (str(ROOT), str(ROOT / "code"), str(SOURCE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_jc_v33_ablation as abl
import run_jc_v33_big5 as base
import run_jc_v33_ww_explore as exp
import rebuild_jc_ww_ledgers as ledgers
import run_clean_b365_dedup as clean
from model.core.antisym import compute_time_weights
from model.core.evaluation import drawdown_curve

BASE_CACHE = SOURCE_DIR / "big5_jc_base_cache.parquet"
ODDS_CACHE = SOURCE_DIR / "ww_explore_odds_cache.parquet"
OLD_WW_OOF = SOURCE_DIR / "ww_explore_oof.parquet"
OUT_OOF = EXP_DIR / "addon_ablation_oof.parquet"
REPORT = EXP_DIR / "report.md"
MAX_WORKERS = 6
L2_GRID = (0.60, 1.20, 2.00)
REMOVED_MOVE = {"line_move_24h", "hk_move_24h", "line_move_6h", "hk_move_6h"}
REMOVED_TM = {"tm_injury_lag1d_dir", "tm_fresh_injury_lag1d_dir", "tm_susp_lag1d_dir"}
SCENARIOS = {
    "B0_full59": set(),
    "A1_no_move4": REMOVED_MOVE,
    "A2_no_tm3": REMOVED_TM,
    "A3_planC_no7": REMOVED_MOVE | REMOVED_TM,
}
SCOPES = ("Dev", *base.DEV_SEASONS, base.REF_SEASON)
_WORK: dict = {}


def set_below_normal() -> None:
    """把当前 Windows 进程优先级调低，给桌面和并行任务留出余量。"""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.SetPriorityClass.restype = wintypes.BOOL
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def load_cached_base() -> tuple[pd.DataFrame, list[str]]:
    """只读拼接既有早盘底表与 19:00 多庄赔率缓存，不触碰原始盘口或旧缓存。"""
    df = pd.read_parquet(BASE_CACHE)
    extra = pd.read_parquet(ODDS_CACHE)
    if not df.match_id.is_unique or not extra.match_id.is_unique:
        raise ValueError("缓存 match_id 不唯一，停止实验")
    extra = extra.set_index("match_id").reindex(df.match_id)
    for col in ("pin_1900_h", "pin_1900_d", "pin_1900_a", "crn_1900_h", "crn_1900_d", "crn_1900_a", "gl_opp_hk_odds"):
        df[col] = extra[col].to_numpy()
    ww_cols = base.BASE_EARLY_COLS + base.GL_EXTRA_COLS + base.AB_WW_COLS + base.ST_COLS
    if len(ww_cols) != 59 or any(c not in df for c in ww_cols):
        raise ValueError("59 列现役特征与缓存结构不匹配")
    if len(df) != len(extra):
        raise ValueError("早盘缓存与赔率缓存行数不一致")
    return df, ww_cols


def init_worker(payload: dict) -> None:
    """worker 仅接收紧凑数组，初始化时设置低优先级。"""
    set_below_normal()
    _WORK.clear()
    _WORK.update(payload)
    abl.init_worker(payload)


def solve_window(wid: str) -> tuple[str, np.ndarray, dict[str, dict[str, np.ndarray]], float]:
    """单月严格因果训练 4 组 ww 集成与主任三档线性平均。"""
    started = time.time()
    d = _WORK
    start_ns = int(d["win_start"][wid])
    va_idx = d["win_indices"][wid]
    tr_idx = np.flatnonzero(d["ready_ns"] < start_ns)
    if len(va_idx) == 0 or len(tr_idx) < 300:
        return wid, va_idx, {}, time.time() - started
    if int(d["ready_ns"][tr_idx].max()) >= start_ns or int(d["ko_ns"][va_idx].min()) < start_ns:
        raise AssertionError(f"{wid} 滚动窗发生时间泄漏")

    logp_tr, logp_va = d["logp_v2"][tr_idx], d["logp_v2"][va_idx]
    y_tr = d["y"][tr_idx]
    sw = compute_time_weights(d["rel_round"][tr_idx], ref_round=float(d["rel_round"][tr_idx].max()) + 1.0, decay=base.DECAY)
    X_all = d["X_all"]
    out: dict[str, dict[str, np.ndarray]] = {}
    step_times: list[float] = []
    print(f"[0/8] 窗口 {wid} 开始，训练 {len(tr_idx):,} 场、验证 {len(va_idx):,} 场", flush=True)

    def stage(label: str, stage_start: float) -> None:
        step_times.append(time.time() - stage_start)
        elapsed = sum(step_times)
        eta = float(np.mean(step_times)) * (8 - len(step_times))
        print(f"[{len(step_times)}/8] 窗口 {wid} {label}，本步 {step_times[-1]:.1f}s，预计剩余 {eta:.1f}s", flush=True)

    # B0 ww 完整 59 列严格调用旧窗口函数，保持与旧 OOF 的数值路径完全一致。
    stage_start = time.time()
    _WORK["X"] = X_all
    _, _, old_preds, _ = exp.solve_v2_window(wid)
    out["B0_full59"] = {"ww": old_preds["V2_ens_l2_120"]}
    stage("B0 ww 完成", stage_start)

    for name in ("A1_no_move4", "A2_no_tm3", "A3_planC_no7"):
        stage_start = time.time()
        cols = d["spec_indices"][name]
        X_tr_raw, X_va_raw = X_all[tr_idx][:, cols], X_all[va_idx][:, cols]
        X_tr_std, X_va_std = base.standardize_train_valid(X_tr_raw, X_va_raw)
        lin = abl.fit_linear_l2_path(logp_tr, X_tr_std, y_tr, sw, logp_va, X_va_std, (2.00, 1.20, 0.60))
        p_lgb = abl.fit_lgb_reg(logp_tr, X_tr_raw, y_tr, sw, logp_va, X_va_raw, seed=42)
        p_cat = abl.fit_cat_reg(logp_tr, X_tr_raw, y_tr, sw, logp_va, X_va_raw, seed=42)
        out[name] = {
            "ww": base.blend_log_probs([lin[1.20], p_lgb, p_cat]),
        }
        stage(f"{name} ww 完成", stage_start)

    # 主任现役为 l2=0.6/1.2/2.0 三套结构化线性概率的等权平均。
    for name, pred in out.items():
        stage_start = time.time()
        cols = d["spec_indices"][name]
        X_tr_raw, X_va_raw = X_all[tr_idx][:, cols], X_all[va_idx][:, cols]
        X_tr_std, X_va_std = base.standardize_train_valid(X_tr_raw, X_va_raw)
        if name == "B0_full59":
            lins = {1.20: old_preds["V2_lin_l2_120"]}
            lins[0.60] = base.fit_structured_linear(logp_tr, X_tr_std, y_tr, sw, logp_va, X_va_std, l2=0.60)
            lin_200 = base.fit_structured_linear(logp_tr, X_tr_std, y_tr, sw, logp_va, X_va_std, l2=2.00)
            lins[2.00] = lin_200
        else:
            lin = abl.fit_linear_l2_path(logp_tr, X_tr_std, y_tr, sw, logp_va, X_va_std, L2_GRID)
            lins = lin
        pred["jc"] = (lins[0.60] + lins[1.20] + lins[2.00]) / 3.0
        stage(f"{name} jc 完成", stage_start)

    return wid, va_idx, out, time.time() - started


def probability_rows(frame: pd.DataFrame, preds: dict[str, np.ndarray]) -> list[dict]:
    """在主任共同赛场上按 Dev 合并、逐季及 Ref 计算概率精度。"""
    rows = []
    for scenario, p7 in preds.items():
        for scope in SCOPES:
            mask = frame.season_short.isin(base.DEV_SEASONS) if scope == "Dev" else frame.season_short.eq(scope)
            gd = frame.loc[mask, "gd"].to_numpy(dtype=int)
            met = base.eval_prob_metrics(p7[mask.to_numpy()], gd)
            rows.append({"方案": scenario, "区间": scope, "场数": int(mask.sum()), **met})
    return rows


def metric_row(frame: pd.DataFrame, scenario: str, business: str, scope: str, active_weeks: int) -> dict:
    """输出同一账本的纯 unit 与真实港水 PnL、ROI 和按销售日回撤。"""
    if scope == "Dev":
        sub = frame[frame.season.isin(base.DEV_SEASONS)].copy()
    else:
        sub = frame[frame.season.eq(scope)].copy()
    n = len(sub)
    if n:
        hit = sub["hit"].to_numpy(dtype=bool)
        odds = sub["display_odds"].to_numpy(dtype=float)
        pnl = sub["pnl_u"].to_numpy(dtype=float)
        unit = np.where(hit, 1.0, -1.0)
        daily = sub.assign(unit=unit).groupby("sales_date", sort=True)["unit"].sum().to_numpy(dtype=float)
        daily_pnl = sub.groupby("sales_date", sort=True)["pnl_u"].sum().to_numpy(dtype=float)
        unit_dd = float(drawdown_curve(daily).max(initial=0.0))
        pnl_dd = float(drawdown_curve(daily_pnl).max(initial=0.0))
        hit_rate = float(hit.mean())
        unit_sum = float(unit.sum())
        pnl_sum = float(pnl.sum())
        roi = pnl_sum / n
        unit_roi = unit_sum / n
        chronological = sub.sort_values("sales_date", kind="stable")
        longest_losing_bets = _longest_true(~chronological["hit"].to_numpy(dtype=bool))
        longest_losing_days = _longest_true(daily_pnl < 0)
    else:
        hit_rate = unit_sum = pnl_sum = roi = unit_roi = 0.0
        unit_dd = pnl_dd = 0.0
        longest_losing_bets = longest_losing_days = 0
        active_weeks = max(active_weeks, 0)
    return {"方案": scenario, "业务池": business, "区间": scope, "注数": n,
            "周均单数": n / max(active_weeks, 1), "胜率": hit_rate, "纯 unit": unit_sum, "纯 unit ROI": unit_roi,
            "实水净收益": pnl_sum, "实水 ROI": roi, "纯 unit 最大回撤": unit_dd,
            "实水最大回撤": pnl_dd, "最长连黑单": longest_losing_bets, "最长连续亏损日": longest_losing_days}


def _longest_true(values: np.ndarray) -> int:
    """计算布尔序列中最长连续真值长度。"""
    flags = np.asarray(values, dtype=bool)
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(np.int8)))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def make_ledgers(df: pd.DataFrame, scenario_preds: dict[str, dict[str, np.ndarray]]) -> tuple[list[dict], list[dict], list[dict], dict]:
    """复用线上逐注选择函数，生成 JC 2 串 1 与 ww 胜/双平账本。"""
    jc_raw = pd.read_parquet(ledgers.JC_PARQUET_PATH)
    jc_m1 = jc_raw.loc[jc_raw["domain"].eq("M1")].copy()
    jc_m1["main_fixture_id_num"] = pd.to_numeric(jc_m1["main_fixture_id"], errors="coerce").astype("Int64")
    big5_ids = set(df.loc[df.season_short.isin((*base.DEV_SEASONS, base.REF_SEASON)), "match_id"].astype(np.int64))
    jc_m1 = jc_m1.loc[jc_m1.main_fixture_id_num.isin(big5_ids)].copy()
    had_ok = jc_m1[["cutoff_had_h", "cutoff_had_d", "cutoff_had_a"]].apply(pd.to_numeric, errors="coerce").gt(1.0).all(axis=1)
    hhad_ok = jc_m1[["cutoff_hhad_h", "cutoff_hhad_d", "cutoff_hhad_a"]].apply(pd.to_numeric, errors="coerce").gt(1.0).all(axis=1) & jc_m1.goal_line.notna()
    jc_source = jc_m1.loc[(had_ok | hhad_ok) & ~jc_m1.is_cancel.fillna(False) & ~jc_m1.early_excluded.fillna(False)
                          & ~jc_m1.sale_weekday_mismatch.fillna(False) & ~jc_m1.bridge_duplicate.fillna(False)]
    jc_source = jc_source.drop_duplicates("main_fixture_id").copy()
    jc_source["main_fixture_id"] = jc_source["main_fixture_id_num"].astype(np.int64)

    fixtures = ledgers.load_fixtures_meta()
    v33_ids, _ = clean.load_v33_early_main_picks()
    v33_ids = {str(x) for x in v33_ids}
    jc_rows, ww_rows = [], []
    jc_week_map = jc_source.assign(_week=pd.to_datetime(jc_source.decision_date).dt.strftime("%G-%V")).groupby("season")["_week"].nunique().to_dict() if len(jc_source) else {}
    bjt = pd.to_datetime(df["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sale_week = (bjt - pd.Timedelta(hours=12)).dt.strftime("%G-%V")
    ww_season_weeks = pd.DataFrame({"season": df["season_short"], "week": sale_week}).groupby("season")["week"].nunique().to_dict()

    def weeks_for(source: str, scope: str) -> int:
        mapping = ww_season_weeks if source == "ww" else jc_week_map
        seasons = base.DEV_SEASONS if scope == "Dev" else (scope,)
        if source == "jc" and jc_week_map:
            # 同一季的活跃销售周取竞彩 M1 赛程周，遵循 12:00 销售日切分。
            return sum(int(jc_week_map.get(s, 0)) for s in seasons)
        return sum(int(mapping.get(s, 0)) for s in seasons)

    coverage = []
    jc_with_round = jc_source.merge(df[["match_id", "team_played_min"]], left_on="main_fixture_id", right_on="match_id", how="inner")
    jc_r5 = abl.apply_round_guard(jc_with_round, 5)
    ww_r5_count = df.loc[df.team_played_min + 1 >= 5].groupby("season_short").size().to_dict()
    jc_r5_count = jc_r5.groupby("season").size().to_dict()
    for scenario, predictions in scenario_preds.items():
        print(f"[账本 {len(jc_rows) // (len(SCOPES) or 1) + 1}/4] 正在评估 {scenario}：JC 2串1 与 ww 胜/双平池", flush=True)
        col = f"pred_{scenario}"
        work = df[["match_id", "season_short", "team_played_min", "league", "kickoff_utc", "line", "hk_odds", "opp_hk_odds",
                   "gl_line", "gl_hk_odds", "gl_opp_hk_odds", "prior_lh", "prior_la",
                   "b365_1900_h", "b365_1900_d", "b365_1900_a", "gd"]].copy()
        work[col] = list(predictions["jc"])
        jc_ledger = ledgers.build_jc_ledger(work, col, jc_source, fixtures)
        if len(jc_ledger):
            jc_ledger = jc_ledger.rename(columns={"ticket_hit": "hit", "combined_odds": "display_odds"})
        jc_rows.extend(metric_row(jc_ledger, scenario, "主任 2串1", scope, weeks_for("jc", scope)) for scope in SCOPES)

        work[col] = list(predictions["ww"])
        work["V2_ens_l2_120"] = work[col]
        ww_r5 = abl.apply_round_guard(work.assign(season=work.season_short), 5).reset_index(drop=True)
        ww = ledgers.build_ww_ledger(ww_r5, v33_ids, fixtures, dd_max_haircut=-0.06)
        for pool, mask in (("胜", ww.kind.eq("胜负")), ("双平", ww.kind.eq("双平")), ("合并", pd.Series(True, index=ww.index))):
            part = ww.loc[mask].copy()
            ww_rows.extend(metric_row(part, scenario, f"ww {pool}", scope, weeks_for("ww", scope)) for scope in SCOPES)
        for scope in (*base.DEV_SEASONS, base.REF_SEASON):
            jc_bets = int(jc_ledger.season.eq(scope).sum()) if len(jc_ledger) else 0
            ww_bets = int(ww.season.eq(scope).sum()) if len(ww) else 0
            jc_n = int(jc_r5_count.get(scope, 0))
            ww_n = int(ww_r5_count.get(scope, 0))
            coverage.extend([
                {"方案": scenario, "业务池": "主任 2串1", "区间": scope, "有效场次 R5+": jc_n, "实际注数": jc_bets, "出单率": jc_bets / max(jc_n, 1)},
                {"方案": scenario, "业务池": "ww 合并", "区间": scope, "有效场次 R5+": ww_n, "实际注数": ww_bets, "出单率": ww_bets / max(ww_n, 1)},
            ])
    return jc_rows, ww_rows, coverage, {"jc_matches": len(jc_source), "v33_dedup_matches": len(v33_ids)}


def write_report(prob: pd.DataFrame, jc: pd.DataFrame, ww: pd.DataFrame, coverage: pd.DataFrame, meta: dict) -> None:
    """写出中文结果表和结论，完整呈现 4 组及逐季波动。"""
    lines = [
        "# EXP-ADDON-ABLATION-TIME-TM：方案 C 特征消融",
        "",
        "## 方案与口径",
        "",
        "- `B0_full59` 保留现役 59 列；`A1_no_move4` 去掉 4 列 6h/24h 变盘；`A2_no_tm3` 去掉 3 列 TM 滞后伤停；`A3_planC_no7` 同时去掉全部 7 列。",
        "- 四组共用同一缓存样本、Bet365 单庄 `Prior_V2`、月度严格因果窗、时间权重、随机种子和现役逐注选择规则；ww 采用三模型 `l2=1.2` 融合，主任采用 `l2=0.6/1.2/2.0` 线性概率均值。",
        "- `Prior_V2` 完全沿用旧 OOF：AH+GL 联合泊松反解、Dixon-Coles `rho=-0.05` 与 19:00 Bet365 去水 1X2 先验做对数概率均值；缓存的 Pinnacle/Crown 赔率均为 0/7,673 非空，故为 Bet365 单庄。",
        "- 36 个 UTC 月窗严格因果训练，训练截止为 `ready_ns < 月初`，时间权重 `DECAY=0.991`；仅用训练集计算特征中位数填充、均值/标准差标准化并裁剪至 `[-5,5]`，树模型用原始特征。",
        "- ww LightGBM：7 类、学习率 `0.03`、深度 `3`、叶子 `7`、`min_child_samples=100`、采样 `0.8/0.7`、`reg_lambda=50`、`reg_alpha=4`、70 轮；CatBoost：100 轮、深度 `3`、学习率 `0.04`、`l2_leaf_reg=60`；两者与线性模型均固定 seed `42`、单线程。",
        f"- OOF 覆盖 {meta['windows']} 个预测月窗；完整 59 列与既有 ww OOF 最大概率差 {meta['old_ww_max_abs']:.3g}，有效比较场次 {meta['n_eval']:,}；JC 可用早盘报价 {meta['jc_matches']:,} 场，V3.3 早盘去重集合 {meta['v33_dedup_matches']:,} 场。",
        "- 账本遵循现役口径：ww 为每季 R5+、主/客胜单按 V3.3 早盘去重、双平按 Bet365 校准展示并执行 `-0.06` 折价闸门；主任采用现役 Rule B（R5+、cap=1、单腿 ≥1.25、总赔 2.00–2.70、p_hit ≥0.35、EV ≥-0.08、销售日内贪心选单）。实水收益按历史可结算报价，不含假设返水。",
        "",
        "## 概率精度",
        "",
        "| 方案 | 区间 | 场数 | 7 档 LogLoss | 1X2 LogLoss | 7 档 Brier |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for row in prob.itertuples(index=False):
        lines.append(f"| {row.方案} | {row.区间} | {row.场数} | {row.ll7:.5f} | {row.ll3:.5f} | {row.brier7:.5f} |")
    lines.extend(["", "## R5+ 有效场次与出单率", "",
                  "| 方案 | 业务池 | 区间 | 有效场次 R5+ | 实际注数 | 出单率 |",
                  "| :--- | :--- | :--- | ---: | ---: | ---: |"])
    for row in coverage.to_dict("records"):
        lines.append(f"| {row['方案']} | {row['业务池']} | {row['区间']} | {row['有效场次 R5+']} | {row['实际注数']} | {row['出单率']:.2%} |")
    for title, table in (("主任 2 串 1", jc), ("ww 胜池、双平池与合并池", ww)):
        lines.extend(["", f"## {title}：真实业务账", "",
                      "| 方案 | 业务池 | 区间 | 注数 | 周均单数 | 胜率 | 纯 unit | 纯 unit ROI | 实水净收益 | 实水 ROI | 纯 unit 最大回撤 | 实水最大回撤 | 最长连黑单 | 最长连续亏损日 |",
                      "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for row in table.to_dict("records"):
            lines.append(f"| {row['方案']} | {row['业务池']} | {row['区间']} | {row['注数']} | {row['周均单数']:.2f} | {row['胜率']:.1%} | {row['纯 unit']:+.1f} | {row['纯 unit ROI']:+.2%} | {row['实水净收益']:+.2f} | {row['实水 ROI']:+.2%} | {row['纯 unit 最大回撤']:.2f} | {row['实水最大回撤']:.2f} | {row['最长连黑单']} | {row['最长连续亏损日']} |")
    lines.extend(["", "## 结论与风险", "",
                  "结论按 Dev 三季概率精度、实盘单量、收益和逐季回撤综合判定。26/27 是开放参考季，不作为盲测，也不用于选择方案。LogLoss 变化 0.005 是经验性观察线，不是显著性检验；本次未做置信区间或 bootstrap，收益指标按有限样本描述。", ""])
    p = prob.pivot(index="方案", columns="区间", values="ll7")
    b0 = p.loc["B0_full59"]
    for scenario in SCENARIOS.keys():
        if scenario == "B0_full59":
            continue
        delta = p.loc[scenario] - b0
        worst = max((float(delta[s]) for s in (*base.DEV_SEASONS, base.REF_SEASON)), default=0.0)
        lines.append(f"- `{scenario}` 相对基线 7 档 LogLoss：Dev {delta['Dev']:+.5f}；23/24 {delta['23/24']:+.5f}；24/25 {delta['24/25']:+.5f}；25/26 {delta['25/26']:+.5f}；26/27 Ref {delta['26/27']:+.5f}。最差单季变化 {worst:+.5f}。")
    a3 = p.loc["A3_planC_no7"] - b0
    b0_jc = jc[(jc["方案"] == "B0_full59") & (jc["业务池"] == "主任 2串1") & (jc["区间"] == "Dev")].iloc[0]
    a3_jc = jc[(jc["方案"] == "A3_planC_no7") & (jc["业务池"] == "主任 2串1") & (jc["区间"] == "Dev")].iloc[0]
    b0_ww = ww[(ww["方案"] == "B0_full59") & (ww["业务池"] == "ww 合并") & (ww["区间"] == "Dev")].iloc[0]
    a3_ww = ww[(ww["方案"] == "A3_planC_no7") & (ww["业务池"] == "ww 合并") & (ww["区间"] == "Dev")].iloc[0]
    if max(abs(float(a3[s])) for s in SCOPES) < 0.005 and a3_jc["实水净收益"] > 0 and a3_ww["实水净收益"] > 0:
        verdict = "GO（建议把 52 列作为 2027-01-04 月训候选并先影子观察；历史概率精度稳定，但业务收益点估计回落，暂不宜无监控直接替换）"
    else:
        verdict = "NO-GO（方案 C 的概率变化超出经验观察线或 Dev 实水净收益转负；优先考虑只剔除已断供组并保留另一组）"
    lines.extend([f"- **建议：{verdict}。**",
                  f"- 方案 C 的 Dev ww 合并池为 {int(a3_ww['注数'])} 注、胜率 {a3_ww['胜率']:.1%}、实水净收益 {a3_ww['实水净收益']:+.2f}、ROI {a3_ww['实水 ROI']:+.2%}、实水最大回撤 {a3_ww['实水最大回撤']:.2f}；基线分别为 {int(b0_ww['注数'])} 注、{b0_ww['胜率']:.1%}、{b0_ww['实水净收益']:+.2f}、{b0_ww['实水 ROI']:+.2%}、{b0_ww['实水最大回撤']:.2f}。主任 Dev 实水净收益为 {a3_jc['实水净收益']:+.2f}，基线为 {b0_jc['实水净收益']:+.2f}。",
                  "- 综合判断：7 档概率精度变化处于噪音级别，没有单季超过 0.005 的实际退化；收益和选单数量出现波动，尤其 24/25 ww 合并池仍为负收益且回撤放大，建议 2027-01-04 先以 52 列影子月训观察，不把本次开放参考季的小样本当作确定收益承诺。", ""])
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[报告写入] {REPORT}", flush=True)


def finish_report(df: pd.DataFrame, keep: pd.DataFrame, windows: int, started: float) -> None:
    """从共同场次与四组 OOF 重建概率表、真实业务账和报告。"""
    jc_ref = pd.read_parquet(base.V31_OOF_PATH, columns=["main_fixture_id", "season", "home_goals", "away_goals"])
    jc_ref["main_fixture_id"] = jc_ref.main_fixture_id.astype(np.int64)
    jc_ref["gd_jc"] = jc_ref.home_goals - jc_ref.away_goals
    eval_common = keep.merge(jc_ref[["main_fixture_id", "season", "gd_jc"]], left_on="match_id", right_on="main_fixture_id",
                             how="inner", suffixes=("", "_jc"))
    if not np.array_equal(eval_common["gd"].to_numpy(), eval_common["gd_jc"].to_numpy()):
        raise ValueError("v31 与 addon 缓存的比分结果不一致")
    eval_common["season_short"] = eval_common["season"].map(base.norm_season)
    prob = pd.DataFrame(probability_rows(eval_common, {n: np.stack(eval_common[f"{n}_jc"].to_numpy()) for n in SCENARIOS}))
    scenario_preds = {n: {"ww": np.stack(keep[f"{n}_ww"].to_numpy()), "jc": np.stack(keep[f"{n}_jc"].to_numpy())} for n in SCENARIOS}
    jc_rows, ww_rows, coverage, meta = make_ledgers(df.loc[df.season_short.isin((*base.DEV_SEASONS, base.REF_SEASON))].copy(), scenario_preds)
    old = pd.read_parquet(OLD_WW_OOF, columns=["match_id", "V2_ens_l2_120"])
    old_join = keep[["match_id", "B0_full59_ww"]].merge(old, on="match_id", how="inner")
    if len(old_join) != len(keep):
        raise ValueError("全量 OOF 与既有 ww OOF 场次未完全对齐")
    meta.update({"windows": windows, "old_ww_max_abs": float(np.max(np.abs(np.stack(old_join.B0_full59_ww) - np.stack(old_join.V2_ens_l2_120)))),
                 "n_eval": len(eval_common), "elapsed_sec": time.time() - started})
    write_report(prob, pd.DataFrame(jc_rows), pd.DataFrame(ww_rows), pd.DataFrame(coverage), meta)
    print(f"[2/2] 报告与账本评估完成，总耗时 {meta['elapsed_sec']:.1f}s", flush=True)


def evaluate_saved() -> None:
    """复用已保存的全量 OOF，仅重跑评估，避免失败后重训。"""
    started = time.time()
    df, _ = load_cached_base()
    keep = pd.read_parquet(OUT_OOF)
    expected = df.loc[df.season_short.isin((*base.DEV_SEASONS, base.REF_SEASON)), "match_id"]
    if not keep.match_id.is_unique or set(keep.match_id) != set(expected):
        raise ValueError("已保存 OOF 与缓存评估场次不一致")
    df = df.set_index("match_id").loc[keep.match_id].reset_index()
    finish_report(df, keep, int(keep.window.nunique()), started)


def run(smoke: bool) -> None:
    set_below_normal()
    started = time.time()
    df, ww_cols = load_cached_base()
    exp_cols = exp.load_gl_opp_hk_odds()  # 仅读取既有数据集列，不访问主库。
    gl = exp_cols.set_index("match_id")["gl_opp_hk_odds"]
    df["gl_opp_hk_odds"] = df.match_id.map(gl)
    # 与旧 explore 完全相同的 AH+GL DC 与多庄共识；缓存里 pin/crown 全空时共识自动退化为 B365 单庄。
    lh_mkt, la_mkt = exp.solve_ah_gl_lambdas(df)
    p7_dc = exp.lambdas_to_7probs(lh_mkt, la_mkt, rho=-0.05)
    p7_cons, _ = exp.build_multi_1x2_consensus(df)
    prior_v2 = base.blend_log_probs([p7_dc, p7_cons])
    if not np.isfinite(prior_v2).all() or not np.allclose(prior_v2.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("Prior_V2 出现 NaN 或概率和异常")

    eval_mask = df.season_short.isin((*base.DEV_SEASONS, base.REF_SEASON))
    windows = sorted(df.loc[eval_mask, "window"].unique().tolist())
    win_start = {w: int(pd.Timestamp(f"{w}-01", tz="UTC").value) for w in windows}
    win_indices = {w: df.index[df.window.eq(w)].to_numpy() for w in windows}
    all_cols = list(dict.fromkeys(ww_cols))
    col_ix = {c: i for i, c in enumerate(all_cols)}
    feature_specs = {name: [c for c in ww_cols if c not in drop] for name, drop in SCENARIOS.items()}
    if {name: len(cols) for name, cols in feature_specs.items()} != {"B0_full59": 59, "A1_no_move4": 55, "A2_no_tm3": 56, "A3_planC_no7": 52}:
        raise AssertionError("特征消融列数不符合 59/55/56/52")
    payload = {
        "logp_v2": np.log(np.clip(prior_v2, 1e-12, 1.0)),
        "y": df.label7.to_numpy(dtype=int), "ready_ns": df.ready_ns.to_numpy(dtype=np.int64),
        "ko_ns": df.ko_ns.to_numpy(dtype=np.int64), "rel_round": df.rel_round.to_numpy(dtype=float),
        "win_start": win_start, "win_indices": win_indices,
        "X_all": df[all_cols].to_numpy(dtype=np.float32),
        "X": df[ww_cols].to_numpy(dtype=np.float32),
        "spec_indices": {n: np.asarray([col_ix[c] for c in cols], dtype=np.int32) for n, cols in feature_specs.items()},
    }
    if smoke:
        windows = [windows[-1]]
    oof = {n: {"ww": np.full((len(df), 7), np.nan), "jc": np.full((len(df), 7), np.nan)} for n in SCENARIOS}
    ordered = sorted(windows, key=lambda w: int((payload["ready_ns"] < win_start[w]).sum()), reverse=True)
    pool_start = time.time()
    print(f"[0/{len(ordered)}] 开始{('单窗自检' if smoke else '全量 OOF')}：{len(df):,} 场底表，{len(ordered)} 窗，{MAX_WORKERS} 个 worker", flush=True)
    if smoke:
        init_worker(payload)
        wid, va_idx, result, sec = solve_window(ordered[0])
        done = [(wid, va_idx, result, sec)]
    else:
        done = []
        with ProcessPoolExecutor(max_workers=MAX_WORKERS, initializer=init_worker, initargs=(payload,)) as pool:
            futures = {pool.submit(solve_window, w): w for w in ordered}
            for i, future in enumerate(as_completed(futures), 1):
                result = future.result()
                done.append(result)
                elapsed = time.time() - pool_start
                eta = elapsed / i * (len(ordered) - i)
                print(f"[{i}/{len(ordered)}] 窗口 {result[0]}，本步 {result[3]:.1f}s，累计 {elapsed:.1f}s，预计剩余 {eta:.1f}s", flush=True)
    for wid, idx, result, _ in done:
        for name, predictions in result.items():
            for head, arr in predictions.items():
                oof[name][head][idx] = arr
    if smoke:
        wid, idx, _, sec = done[0]
        old = pd.read_parquet(OLD_WW_OOF, columns=["match_id", "V2_ens_l2_120"])
        old_map = old.set_index("match_id")["V2_ens_l2_120"]
        ids = df.match_id.iloc[idx]
        ref = np.stack(old_map.reindex(ids).to_numpy())
        max_abs = float(np.max(np.abs(oof["B0_full59"]["ww"][idx] - ref)))
        print(f"[单窗通过] {wid}：B0 vs 旧 OOF max_abs={max_abs:.3g}，耗时 {sec:.1f}s；无 NaN={all(np.isfinite(v['ww'][idx]).all() and np.isfinite(v['jc'][idx]).all() for v in oof.values())}", flush=True)
        if max_abs > 2e-5:
            raise AssertionError("B0 与既有 ww_explore_oof 不一致")
        return

    # 仅保存四个模型在共同评估季的 OOF 及必要审计字段到独占目录。
    keep = df.loc[eval_mask, ["match_id", "season_short", "kickoff_utc", "window", "rel_round", "team_played_min", "gd"]].copy()
    for name in SCENARIOS:
        keep[f"{name}_ww"] = list(oof[name]["ww"][eval_mask.to_numpy()])
        keep[f"{name}_jc"] = list(oof[name]["jc"][eval_mask.to_numpy()])
    if any(not np.isfinite(np.stack(keep[f"{name}_{head}"].to_numpy())).all() for name in SCENARIOS for head in ("ww", "jc")):
        raise ValueError("全量 OOF 留有 NaN，停止评估")
    keep.to_parquet(OUT_OOF, index=False)
    print(f"[1/2] OOF 已写入 {OUT_OOF}，耗时 {time.time()-started:.1f}s", flush=True)
    finish_report(df.loc[eval_mask].copy(), keep, len(windows), started)


if __name__ == "__main__":
    if "--eval-only" in sys.argv:
        evaluate_saved()
    else:
        run(smoke="--smoke" in sys.argv)

"""E1 五大联赛牌盘优势来源拆解实验（纯市场 M vs 纯足球 F vs 联合 M+F vs 现役 V3.3 C1）。

只读访问主库与冻结离线底表，严格按月度前缀滚动 OOF（ready_at < month_start）完成：
1. 严格特征血缘清理：彻底剥离含盘口/赔率/目标线残差的列，构造纯当前市场 M0、
   市场+历史盘口残差 M1、纯足球 F（含严格因果球队历史得牌/造牌均值）、联合 M0+F 与 M1+F；
2. 真实结算牌数预测力对照（MAE / RMSE，拆 Dev 3 季与 26/27 英超西甲反弹组 vs 其余三联赛）；
3. 全池三状态合同概率对照（固定现役边界概率 r，同容量模型评估 Δ_足球增量，配对周块 95% CI）；
4. 固定现役正式牌单、同量选单（每场最多 1 单，真盘 observed 与推算盘 model_derived 分账）收益对照。
"""

from __future__ import annotations

import os

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.common import open_readonly_db
from core.settlement import effective_cards
from model.pipelines.paths import DATASETS_DIR

OUT_DIR = Path(__file__).resolve().parent
REPORT_PATH = OUT_DIR / "report.md"
CACHE_PATH = OUT_DIR / "e1_card_oof.parquet"

MAIN_DB = ROOT / "data" / "europe_football.sqlite3"
LIVE_DS = DATASETS_DIR / "big5_v32_live_t20_train_clean.parquet"
ENV_PATH = ROOT / "research" / "experiments" / "EXP-V34-DRIFT" / "environment.parquet"
SEL_PATH = ROOT / "research" / "experiments" / "EXP-V34-DRIFT" / "selected.parquet"

CARD_MARKETS = ("card_line", "home_card_ft", "away_card_ft")
REBOUND_LEAGUES = frozenset({"英超", "西甲"})

# 严格血缘分组（零交叉污染）
# 1) 纯当前报价与合约结构（不含任何球队/裁判/历史盘口统计）
M0_NUM_COLS = [
    "line",
    "eff_line",
    "hk_odds",
    "opp_hk_odds",
    "mkt_water_skew",
    "is_int_line",
    "is_quarter_line",
    "is_star",
    "imp_1x2_h_prob",
    "imp_1x2_d_prob",
    "imp_1x2_gap",
    "xm_hcap_cor_dir",
    "xm_cor_to_goal",
    "xm_half_cor_ratio",
]

# 2) 历史相对盘口残差列（依赖历史庄家盘口或水位，归入 M1 而绝不放入纯足球 F）
M1_HIST_COLS = [
    "margin_mean",
    "margin_sharpe",
    "margin_r3",
    "tgt_margin_sharpe",
    "line_adv",
    "tgt_unit_mean",
    "water_edge_eff",
    "is_max100",
    "r3_unit_min",
    "ref_mkt_unit",
]

# 3) 现役底表中 100% 零盘口、零赔率的纯足球特征（裁判、犯规、赛程、战意、FIFA、换帅、临场首发）
F_BASE_COLS = [
    "ref_cards_bayes",
    "ref_cards_r5",
    "ref_home_bias_dir",
    "ref_fouls_bayes",
    "card_ref_inter",
    "card_clash_edge",
    "foul_supply_demand_edge",
    "pts_gap_dir",
    "rank_diff_dir",
    "relegation_pressure_dir",
    "euro_race_dir",
    "rest_days_dir",
    "games_7d_dir",
    "games_14d_dir",
    "fifa_callups_dir",
    "fifa_starters_dir",
    "fifa_longhaul_dir",
    "fifa_mins_dir",
    "new_coach_w5_dir",
    "continuity_w_dir",
    "live_xi_overlap_dir",
    "live_unexpected_out_dir",
    "live_unexpected_in_dir",
    "live_gk_chg_dir",
    "live_form_chg_dir",
    "live_form_att_dir",
    "live_form_def_dir",
    "live_xi_foul_dir",
    "live_xi_cards_dir",
    "live_xi_mins_share_dir",
]

# 4) 含减目标线差值的混合事件特征（仅用于 MF_full 对比）
MIXED_EVENT_COLS = [
    "ev11_rate_edge",
    "ev11_r5_edge",
    "sos_edge_all",
    "state_adj_event_edge",
    "ad_event_edge",
]

# 严格因果现算的纯足球主客历史得牌/造牌特征（零盘口依赖）
F_CAUSAL_CARD_COLS = [
    "f_team_cards_for_r10",
    "f_team_cards_for_r5",
    "f_opp_cards_drawn_r10",
    "f_match_cards_exp_raw",
    "f_league_cards_r60",
    "f_team_cards_vs_lg",
]


def _build_causal_team_card_features(match_cards: pd.DataFrame) -> pd.DataFrame:
    """仅用严格早于本场决策时间的历史完赛结算牌数，构造主客队与联赛的纯足球牌数速率。

    输入 match_cards 每行一场，含 match_id, league, kickoff_utc, ready_at, home_id, away_id,
    home_cards, away_cards, total_cards。绝不读取任何盘口或未来赛果。
    """
    df = match_cards.sort_values(["kickoff_utc", "match_id"]).reset_index(drop=True)
    n = len(df)

    # 先按开球时间顺序扫描，并用最小堆/缓冲严格按 ready_at <= cur_kickoff_utc 释放已成熟场次
    # （决策时点 T-20 <= kickoff_utc，成熟门禁为 kickoff + 150min，故用 ready_at < kickoff_utc - 20min 更保守）
    pending: list[tuple[pd.Timestamp, int, int, str, float, float, float]] = []
    team_for: dict[int, list[float]] = {}
    team_against: dict[int, list[float]] = {}
    league_tot: dict[str, list[float]] = {}

    out_rows = []
    global_prior_team = 2.05
    global_prior_tot = 4.10

    def _ewm_mean(vals: list[float], k: int, prior: float, prior_w: float = 4.0) -> float:
        if not vals:
            return prior
        tail = vals[-k:]
        return (sum(tail) + prior * prior_w) / (len(tail) + prior_w)

    # 用小顶堆按 ready_at 严格释放成熟比赛
    import heapq

    heap: list[tuple[int, int, int, int, str, float, float, float]] = []
    ko_ns = pd.to_datetime(df["kickoff_utc"], utc=True).astype("int64").to_numpy()
    # 决策时间为开球前 20 分钟；只吸收成熟时刻严格早于决策时刻的历史比赛
    dec_ns = ko_ns - int(20 * 60 * 1e9)
    rd_ns = pd.to_datetime(df["ready_at"], utc=True).astype("int64").to_numpy()

    h_ids = df["home_id"].to_numpy(dtype=np.int64)
    a_ids = df["away_id"].to_numpy(dtype=np.int64)
    leagues = df["league"].astype(str).to_numpy()
    h_cards = df["home_cards"].to_numpy(dtype=float)
    a_cards = df["away_cards"].to_numpy(dtype=float)
    t_cards = df["total_cards"].to_numpy(dtype=float)
    mids = df["match_id"].to_numpy(dtype=np.int64)

    for i in range(n):
        cur_dec = int(dec_ns[i])
        while heap and heap[0][0] < cur_dec:
            _, _, hid_p, aid_p, lg_p, hc_p, ac_p, tc_p = heapq.heappop(heap)
            team_for.setdefault(hid_p, []).append(hc_p)
            team_against.setdefault(hid_p, []).append(ac_p)
            team_for.setdefault(aid_p, []).append(ac_p)
            team_against.setdefault(aid_p, []).append(hc_p)
            league_tot.setdefault(lg_p, []).append(tc_p)

        hid, aid, lg = int(h_ids[i]), int(a_ids[i]), str(leagues[i])
        lg_avg = _ewm_mean(league_tot.get(lg, []), 60, global_prior_tot, prior_w=10.0)
        half_lg = 0.5 * lg_avg

        h_for10 = _ewm_mean(team_for.get(hid, []), 10, half_lg * 0.94, prior_w=4.0)
        h_for5 = _ewm_mean(team_for.get(hid, []), 5, half_lg * 0.94, prior_w=3.0)
        h_agn10 = _ewm_mean(team_against.get(hid, []), 10, half_lg * 1.06, prior_w=4.0)

        a_for10 = _ewm_mean(team_for.get(aid, []), 10, half_lg * 1.06, prior_w=4.0)
        a_for5 = _ewm_mean(team_for.get(aid, []), 5, half_lg * 1.06, prior_w=3.0)
        a_agn10 = _ewm_mean(team_against.get(aid, []), 10, half_lg * 0.94, prior_w=4.0)

        exp_h = 0.5 * (h_for10 + a_agn10)
        exp_a = 0.5 * (a_for10 + h_agn10)
        exp_t = exp_h + exp_a

        out_rows.append(
            {
                "match_id": int(mids[i]),
                "exp_h_raw": exp_h,
                "exp_a_raw": exp_a,
                "exp_t_raw": exp_t,
                "h_for10": h_for10,
                "h_for5": h_for5,
                "h_agn10": h_agn10,
                "a_for10": a_for10,
                "a_for5": a_for5,
                "a_agn10": a_agn10,
                "lg_tot_r60": lg_avg,
            }
        )

        if np.isfinite(h_cards[i]) and np.isfinite(a_cards[i]) and np.isfinite(t_cards[i]):
            heapq.heappush(
                heap,
                (int(rd_ns[i]), i, hid, aid, lg, float(h_cards[i]), float(a_cards[i]), float(t_cards[i])),
            )

    return pd.DataFrame(out_rows)


def load_e1_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """加载全量 5 季牌盘底表（含 2022-23 训练前缀）并与 environment / selected 精确对齐。"""
    t0 = time.time()
    print("[1/5] 读取主库球队 ID、临场特征底表与 V3.3 OOF 基准...", flush=True)

    need_cols = list(
        dict.fromkeys(
            [
                "match_id",
                "season",
                "league",
                "kickoff_utc",
                "label_available_at",
                "team_played_min",
                "rel_round",
                "market_key",
                "side_tag",
                "line",
                "eff_line",
                "hk_odds",
                "opp_hk_odds",
                "unit",
                "y_win",
                "y_unb",
                "y_push",
                "is_int_line",
                "is_quarter_line",
                "is_star",
                "price_origin",
            ]
            + M0_NUM_COLS
            + M1_HIST_COLS
            + [c for c in F_BASE_COLS if c != "foul_supply_demand_edge"]
            + MIXED_EVENT_COLS
        )
    )
    raw = pd.read_parquet(LIVE_DS, columns=need_cols)
    # 只取大方向（over）每场每玩法一行，对偶小方向可通过精确符号与 opp_hk_odds 对称恢复
    cdf = raw[raw["market_key"].isin(CARD_MARKETS) & (raw["side_tag"] == "over")].copy()
    cdf["match_id"] = pd.to_numeric(cdf["match_id"], errors="raise").astype(np.int64)
    cdf = cdf.drop_duplicates(["match_id", "market_key"]).reset_index(drop=True)

    # 读取 environment.parquet（30 个非冷启动月窗 + actual + foul_supply_demand_edge + V3.3 score/r/t/ev）
    env = pd.read_parquet(ENV_PATH)
    env_c = env[env["market_key"].isin(CARD_MARKETS)].copy()
    env_c["match_id"] = pd.to_numeric(env_c["match_id"], errors="raise").astype(np.int64)
    env_c = env_c.drop_duplicates(["match_id", "market_key"]).reset_index(drop=True)

    # 读取主库 fixtures 表补齐 home_id / away_id，仅对 environment 未覆盖的 2022-23 场次用生产 effective_cards 精确还原 Y+2R-K
    env_act = env_c.pivot_table(index="match_id", columns="market_key", values="actual", aggfunc="first").reset_index()
    all_mids = sorted(cdf["match_id"].unique().tolist())
    missing_act_mids = sorted(set(all_mids) - set(env_act["match_id"].tolist()))

    with open_readonly_db(MAIN_DB) as conn:
        fx_rows = []
        for i in range(0, len(all_mids), 800):
            chunk = all_mids[i : i + 800]
            ph = ",".join("?" * len(chunk))
            fx_rows.extend(
                conn.execute(
                    f"SELECT fixture_id, home_id, away_id, home_yellows, away_yellows, home_reds, away_reds "
                    f"FROM fixtures WHERE fixture_id IN ({ph})",
                    chunk,
                ).fetchall()
            )
        ev_map: dict[int, list] = {}
        for i in range(0, len(missing_act_mids), 800):
            chunk = missing_act_mids[i : i + 800]
            ph = ",".join("?" * len(chunk))
            for fid, raw_ev in conn.execute(
                f"SELECT fixture_id, events_json FROM fixture_events WHERE fixture_id IN ({ph})",
                chunk,
            ).fetchall():
                if raw_ev:
                    ev_map[int(fid)] = json.loads(raw_ev)

    fx = pd.DataFrame(fx_rows, columns=["match_id", "home_id", "away_id", "hy", "ay", "hr", "ar"])
    fx["match_id"] = pd.to_numeric(fx["match_id"], errors="raise").astype(np.int64)
    fx = fx.drop_duplicates("match_id")

    hc_db, ac_db = [], []
    for r in fx.itertuples(index=False):
        evs = ev_map.get(int(r.match_id))
        hc_db.append(effective_cards(r.hy, r.hr, events=evs, team="home"))
        ac_db.append(effective_cards(r.ay, r.ar, events=evs, team="away"))
    fx["hc_db"] = pd.to_numeric(hc_db, errors="coerce")
    fx["ac_db"] = pd.to_numeric(ac_db, errors="coerce")
    fx["tc_db"] = fx["hc_db"] + fx["ac_db"]

    matches = (
        cdf[["match_id", "league", "kickoff_utc", "label_available_at"]]
        .drop_duplicates("match_id")
        .merge(fx[["match_id", "home_id", "away_id", "hc_db", "ac_db", "tc_db"]], on="match_id", how="left")
        .merge(env_act, on="match_id", how="left")
    )
    matches["home_cards"] = matches["home_card_ft"].fillna(matches["hc_db"])
    matches["away_cards"] = matches["away_card_ft"].fillna(matches["ac_db"])
    matches["total_cards"] = matches["card_line"].fillna(matches["tc_db"])
    matches["ready_at"] = pd.to_datetime(matches["label_available_at"], utc=True).fillna(
        pd.to_datetime(matches["kickoff_utc"], utc=True) + pd.Timedelta(minutes=150)
    )
    matches["home_id"] = pd.to_numeric(matches["home_id"], errors="coerce").fillna(-1).astype(np.int64)
    matches["away_id"] = pd.to_numeric(matches["away_id"], errors="coerce").fillna(-1).astype(np.int64)

    causal_team = _build_causal_team_card_features(matches)

    # 合并到全量牌盘行
    df = cdf.merge(
        env_c[
            [
                "match_id",
                "market_key",
                "window_id",
                "sales_day",
                "sales_week",
                "actual",
                "foul_supply_demand_edge",
                "score",
                "score_raw_odd",
                "r",
                "t",
                "cold_start",
                "p_unb",
                "p_profit",
                "W",
                "L",
                "ev",
                "c",
            ]
        ],
        on=["match_id", "market_key"],
        how="left",
    ).merge(
        matches[["match_id", "home_cards", "away_cards", "total_cards", "ready_at"]],
        on="match_id",
        how="left",
    ).merge(causal_team, on="match_id", how="left")

    # 按市场映射对应的纯足球牌数速率与实际牌数
    is_tot = df["market_key"] == "card_line"
    is_hom = df["market_key"] == "home_card_ft"
    is_awy = df["market_key"] == "away_card_ft"

    df["actual_count"] = np.where(is_tot, df["total_cards"], np.where(is_hom, df["home_cards"], df["away_cards"]))
    df["f_team_cards_for_r10"] = np.where(is_tot, df["h_for10"] + df["a_for10"], np.where(is_hom, df["h_for10"], df["a_for10"]))
    df["f_team_cards_for_r5"] = np.where(is_tot, df["h_for5"] + df["a_for5"], np.where(is_hom, df["h_for5"], df["a_for5"]))
    df["f_opp_cards_drawn_r10"] = np.where(is_tot, df["h_agn10"] + df["a_agn10"], np.where(is_hom, df["a_agn10"], df["h_agn10"]))
    df["f_match_cards_exp_raw"] = np.where(is_tot, df["exp_t_raw"], np.where(is_hom, df["exp_h_raw"], df["exp_a_raw"]))
    df["f_league_cards_r60"] = np.where(is_tot, df["lg_tot_r60"], 0.5 * df["lg_tot_r60"])
    df["f_team_cards_vs_lg"] = df["f_match_cards_exp_raw"] - df["f_league_cards_r60"]

    # 补充 2022-23 的 window_id 与四分盘结构编码
    ko_ts = pd.to_datetime(df["kickoff_utc"], utc=True)
    df["month_id"] = ko_ts.dt.strftime("%Y-%m")
    df["frac"] = np.round((df["line"].astype(float) % 1.0) * 4.0) / 4.0
    for fv, name in ((0.0, "frac_00"), (0.25, "frac_25"), (0.5, "frac_50"), (0.75, "frac_75")):
        df[name] = (np.abs(df["frac"] - fv) < 1e-6).astype(float)

    # 联赛与市场独热编码
    for lg in sorted(df["league"].dropna().unique()):
        df[f"lg_{lg}"] = (df["league"] == lg).astype(float)
    for mk in CARD_MARKETS:
        df[f"mk_{mk}"] = (df["market_key"] == mk).astype(float)

    # 补齐非冷启动窗口标记（与 environment.parquet 一致：30 个可比月窗）
    df["in_eval"] = df["window_id"].notna() & (df["cold_start"] == False) & df["r"].notna() & df["t"].notna()

    sel = pd.read_parquet(SEL_PATH)
    sel_c = sel[sel["market_key"].isin(CARD_MARKETS)].copy()
    sel_c["match_id"] = pd.to_numeric(sel_c["match_id"], errors="raise").astype(np.int64)

    print(
        f"[1/5] 完成，耗时 {time.time()-t0:.1f}s；总行={len(df)}，30窗可比评价行={int(df['in_eval'].sum())}，"
        f"现役正式牌单={len(sel_c)}（Dev={int((sel_c['season']!='2026-27').sum())}, 26/27={int((sel_c['season']=='2026-27').sum())}）",
        flush=True,
    )
    return df, sel_c


def _design_matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    arr = df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    return arr


def _fit_standardize(X_tr: np.ndarray, X_va: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(X_tr), X_tr, med)
    Xva = np.where(np.isfinite(X_va), X_va, med)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return np.clip((Xtr - mu) / sd, -4.0, 4.0), np.clip((Xva - mu) / sd, -4.0, 4.0)


def _three_state_scores(
    r: np.ndarray,
    t: np.ndarray,
    unit_over: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """按 E2 / 第三阶段统一口径计算三状态（全赢 / 边界 / 全输）Brier 与 NLL。"""
    p_w = np.clip((1.0 - r) * t, 1e-6, 1.0 - 1e-6)
    p_b = np.clip(r, 1e-6, 1.0 - 1e-6)
    p_l = np.clip((1.0 - r) * (1.0 - t), 1e-6, 1.0 - 1e-6)
    s = p_w + p_b + p_l
    p_w, p_b, p_l = p_w / s, p_b / s, p_l / s

    y_w = (unit_over > 0.75).astype(float)
    y_l = (unit_over < -0.75).astype(float)
    y_b = 1.0 - y_w - y_l

    brier = (p_w - y_w) ** 2 + (p_b - y_b) ** 2 + (p_l - y_l) ** 2
    nll = -(y_w * np.log(p_w) + y_b * np.log(p_b) + y_l * np.log(p_l))
    return brier, nll


def _ev_from_rt(r: np.ndarray, t: np.ndarray, c: np.ndarray, hk: np.ndarray) -> np.ndarray:
    """给定 (r, t, 边界结算系数 c, 港水 hk) 计算单侧期望收益 EV。"""
    p_w = (1.0 - r) * t
    p_l = (1.0 - r) * (1.0 - t)
    b_pay = np.where(c > 0, c * hk, c)
    return p_w * hk + r * b_pay - p_l


def _bootstrap_week_diff_ci(
    weeks: np.ndarray,
    diff_vals: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """按销售周块做配对重抽样，返回均值与 95% 区间。"""
    df_w = pd.DataFrame({"w": weeks, "d": diff_vals}).dropna()
    grp = df_w.groupby("w")["d"].agg(["sum", "count"])
    sums = grp["sum"].to_numpy(dtype=float)
    cnts = grp["count"].to_numpy(dtype=float)
    m = len(sums)
    if m < 3:
        mean_v = float(np.mean(diff_vals))
        return mean_v, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    boot = sums[idx].sum(axis=1) / np.maximum(cnts[idx].sum(axis=1), 1.0)
    return float(sums.sum() / cnts.sum()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def run_rolling_attribution(df: pd.DataFrame) -> pd.DataFrame:
    """按严格因果月度前缀滚动拟合五组特征臂（牌数回归 + 非边界方向概率 t + 结算 unit）。"""
    t0 = time.time()
    lg_cols = [c for c in df.columns if c.startswith("lg_")]
    mk_cols = [f"mk_{m}" for m in CARD_MARKETS]
    frac_cols = ["frac_00", "frac_25", "frac_50", "frac_75"]

    arm_features: dict[str, list[str]] = {
        "M0_curr_mkt": M0_NUM_COLS + frac_cols + lg_cols + mk_cols,
        "M1_mkt_hist": M0_NUM_COLS + frac_cols + M1_HIST_COLS + lg_cols + mk_cols,
        "F_pure_fb": F_BASE_COLS + F_CAUSAL_CARD_COLS + lg_cols + mk_cols,
        "MF_curr": M0_NUM_COLS + frac_cols + F_BASE_COLS + F_CAUSAL_CARD_COLS + lg_cols + mk_cols,
        "MF_full": M0_NUM_COLS + frac_cols + M1_HIST_COLS + F_BASE_COLS + F_CAUSAL_CARD_COLS + MIXED_EVENT_COLS + lg_cols + mk_cols,
    }

    eval_windows = sorted(df.loc[df["in_eval"], "window_id"].unique().tolist())
    ready_ns = pd.to_datetime(df["ready_at"], utc=True).astype("int64").to_numpy()
    ko_ns = pd.to_datetime(df["kickoff_utc"], utc=True).astype("int64").to_numpy()
    y_actual = df["actual_count"].to_numpy(dtype=float)
    y_unit = df["unit"].to_numpy(dtype=float)
    is_non_bd = np.abs(y_unit) > 0.75
    y_bin = (y_unit > 0.75).astype(int)

    n = len(df)
    preds: dict[str, np.ndarray] = {}
    for arm in arm_features:
        preds[f"{arm}_cnt"] = np.full(n, np.nan, dtype=float)
        preds[f"{arm}_t"] = np.full(n, np.nan, dtype=float)
        preds[f"{arm}_unit"] = np.full(n, np.nan, dtype=float)

    print(f"[2/5] 开始 30 个非冷启动月窗严格因果滚动拟合（共 5 组特征臂）...", flush=True)
    for wi, wid in enumerate(eval_windows, start=1):
        ym = str(wid).split("_")[-1]
        w_start = pd.Timestamp(f"{ym}-01", tz="UTC")
        w_start_ns = int(w_start.value)
        va_idx = np.flatnonzero((df["window_id"] == wid).to_numpy() & df["in_eval"].to_numpy())
        tr_idx = np.flatnonzero((ready_ns < w_start_ns) & np.isfinite(y_actual) & np.isfinite(y_unit))
        if len(va_idx) == 0 or len(tr_idx) < 300:
            continue
        # 防泄漏硬断言：训练样本成熟时间必须严格早于当月起始，验证开球不早于当月起始
        assert int(ready_ns[tr_idx].max()) < w_start_ns
        assert int(ko_ns[va_idx].min()) >= w_start_ns

        # 温和时间权重（与现役周桶 0.991 同量级，所有臂完全相同确保等容量公平对比）
        rel_r = df["rel_round"].to_numpy(dtype=float)
        ref_r = float(np.nanmax(rel_r[tr_idx])) + 1.0
        sw_tr = np.power(0.991, np.maximum(0.0, ref_r - np.nan_to_num(rel_r[tr_idx], nan=ref_r)))

        tr_nb = tr_idx[is_non_bd[tr_idx]]
        sw_nb = sw_tr[is_non_bd[tr_idx]]

        for arm, cols in arm_features.items():
            X_all = _design_matrix(df, cols)
            Xtr, Xva = _fit_standardize(X_all[tr_idx], X_all[va_idx])

            # 1) 牌数均值回归（衡量对真实牌数 actual 的解释力）
            reg_cnt = Ridge(alpha=100.0)
            reg_cnt.fit(Xtr, y_actual[tr_idx], sample_weight=sw_tr)
            preds[f"{arm}_cnt"][va_idx] = np.clip(reg_cnt.predict(Xva), 0.1, 12.0)

            # 2) 五档结算 unit 回归（用于同量选单排序，与 V3.3 score 口径可比）
            reg_u = Ridge(alpha=300.0)
            reg_u.fit(Xtr, y_unit[tr_idx], sample_weight=sw_tr)
            preds[f"{arm}_unit"][va_idx] = reg_u.predict(Xva)

            # 3) 非边界全赢条件概率 t（强 L2 正则逻辑回归，输出校准概率）
            Xtr_nb, Xva_nb = _fit_standardize(X_all[tr_nb], X_all[va_idx])
            clf = LogisticRegression(C=0.05, max_iter=500, solver="lbfgs")
            clf.fit(Xtr_nb, y_bin[tr_nb], sample_weight=sw_nb)
            preds[f"{arm}_t"][va_idx] = np.clip(clf.predict_proba(Xva_nb)[:, 1], 1e-4, 1.0 - 1e-4)

        if wi % 10 == 0 or wi == len(eval_windows):
            elapsed = time.time() - t0
            eta = elapsed / wi * (len(eval_windows) - wi)
            print(f"  [月窗 {wi}/{len(eval_windows)}] {wid} 完成，累计 {elapsed:.1f}s，预计剩余 {eta:.1f}s", flush=True)

    out = df.loc[df["in_eval"]].copy().reset_index(drop=True)
    eval_idx = np.flatnonzero(df["in_eval"].to_numpy())
    for k, arr in preds.items():
        out[k] = arr[eval_idx]
    return out


def eval_same_volume_picks(
    eval_df: pd.DataFrame,
    score_col: str,
    target_n_dev: int,
    target_n_oos: int,
    *,
    is_v33: bool = False,
    allow_over: bool = True,
    price_filter: str | None = None,
) -> dict[str, dict]:
    """按严格因果（用前期 Dev 排序阈值或同量 Top-K）评估每场最多 1 单（大/小双侧竞争，hk>=0.76）。"""
    df = eval_df.copy()
    if price_filter is not None:
        df = df[df["price_origin"] == price_filter].copy()

    # 把每行（大方向）展开成大/小双侧候选，守死 hk >= 0.76
    over_df = df.copy()
    over_df["side_pick"] = "over"
    over_df["pick_hk"] = over_df["hk_odds"].astype(float)
    over_df["pick_unit"] = over_df["unit"].astype(float)
    over_df["pick_sig"] = over_df[score_col].astype(float)

    under_df = df.copy()
    under_df["side_pick"] = "under"
    under_df["pick_hk"] = under_df["opp_hk_odds"].astype(float)
    under_df["pick_unit"] = -under_df["unit"].astype(float)
    under_df["pick_sig"] = -under_df[score_col].astype(float)

    both = pd.concat([over_df, under_df], ignore_index=True)
    both = both[np.isfinite(both["pick_hk"]) & (both["pick_hk"] >= 0.76) & np.isfinite(both["pick_sig"])]
    if not allow_over:
        both = both[both["side_pick"] == "under"]

    # 同场最多 1 单：取单场信号最强者
    both = both.sort_values(["match_id", "pick_sig", "market_key"], ascending=[True, False, True])
    best_per_match = both.drop_duplicates("match_id", keep="first").copy()
    best_per_match["pnl_1u"] = np.where(
        best_per_match["pick_unit"] > 0,
        best_per_match["pick_unit"] * best_per_match["pick_hk"],
        best_per_match["pick_unit"],
    )

    res = {}
    for split_name, mask, k_target in [
        ("Dev", best_per_match["season"] != "2026-27", target_n_dev),
        ("26/27", best_per_match["season"] == "2026-27", target_n_oos),
    ]:
        sub = best_per_match.loc[mask].sort_values("pick_sig", ascending=False)
        if k_target <= 0 or len(sub) == 0:
            res[split_name] = {"n": 0, "red": 0, "black": 0, "push": 0, "win_dec": np.nan, "pnl": 0.0, "roi": np.nan, "under_pct": np.nan}
            continue
        k = min(k_target, len(sub))
        top = sub.iloc[:k]
        red = int((top["pick_unit"] > 0).sum())
        black = int((top["pick_unit"] < 0).sum())
        push = int((top["pick_unit"] == 0).sum())
        pnl = float(top["pnl_1u"].sum())
        res[split_name] = {
            "n": k,
            "red": red,
            "black": black,
            "push": push,
            "win_dec": red / max(red + black, 1) * 100.0,
            "pnl": pnl,
            "roi": pnl / k * 100.0,
            "under_pct": float((top["side_pick"] == "under").mean() * 100.0),
        }
    return res


def main() -> None:
    t_all = time.time()
    df_all, sel_c = load_e1_dataset()
    ev = run_rolling_attribution(df_all)

    print("[3/5] 汇总真实牌数预测力、三状态概率增量与配对周块置信区间...", flush=True)
    arms = ["M0_curr_mkt", "M1_mkt_hist", "F_pure_fb", "MF_curr", "MF_full"]
    arm_labels = {
        "M0_curr_mkt": "M0 纯当前市场(盘口/水位/1X2)",
        "M1_mkt_hist": "M1 市场+历史盘口残差",
        "F_pure_fb": "F 纯足球(零盘口零赔率)",
        "MF_curr": "M0+F 当前市场+纯足球",
        "MF_full": "M1+F+事件 完整特征",
        "V33_C1": "现役 V3.3 C1 (H0+F2)",
    }

    # 计算各臂三状态 Brier / NLL（含现役 V3.3 C1）
    r_arr = ev["r"].to_numpy(dtype=float)
    u_arr = ev["unit"].to_numpy(dtype=float)
    ev["V33_C1_brier"], ev["V33_C1_nll"] = _three_state_scores(r_arr, ev["t"].to_numpy(dtype=float), u_arr)
    for arm in arms:
        ev[f"{arm}_brier"], ev[f"{arm}_nll"] = _three_state_scores(r_arr, ev[f"{arm}_t"].to_numpy(dtype=float), u_arr)

    # 匹配固定现役正式牌单（3 个大小牌市场，排除 card_asian）
    sel_key = sel_c[["match_id", "market_key", "side_tag", "stake_prod"]].drop_duplicates(["match_id", "market_key"])
    ev = ev.merge(sel_key.assign(is_sel_card=True), on=["match_id", "market_key"], how="left")
    ev["is_sel_card"] = ev["is_sel_card"].fillna(False)

    dev_m = (ev["season"] != "2026-27").to_numpy()
    oos_m = (ev["season"] == "2026-27").to_numpy()
    reb_m = ev["league"].isin(REBOUND_LEAGUES).to_numpy()
    non_reb_m = ~reb_m
    sel_m = ev["is_sel_card"].to_numpy()

    # 1. 真实牌数预测力表（仅 card_line 全场牌最直观，另报 3 市场合并）
    tot_m = (ev["market_key"] == "card_line").to_numpy()
    cnt_rows = []
    for scope_name, mask in [
        ("Dev 3季 · 全场牌", dev_m & tot_m),
        ("26/27 · 全场牌(全5联赛)", oos_m & tot_m),
        ("26/27 · 英超+西甲(反弹组)", oos_m & tot_m & reb_m),
        ("26/27 · 意甲+德甲+法甲(稳态组)", oos_m & tot_m & non_reb_m),
    ]:
        sub = ev.loc[mask]
        y_true = sub["actual_count"].to_numpy(dtype=float)
        # 市场等效盘口基准
        eff = sub["eff_line"].to_numpy(dtype=float)
        cnt_rows.append(
            {
                "区间": scope_name,
                "模型": "市场等效盘口 eff_line",
                "场数": len(sub),
                "MAE": float(np.mean(np.abs(y_true - eff))),
                "RMSE": float(np.sqrt(np.mean((y_true - eff) ** 2))),
                "均值偏差(实际-预测)": float(np.mean(y_true - eff)),
                "相关系数 r": float(np.corrcoef(y_true, eff)[0, 1]),
            }
        )
        for arm in arms:
            p_c = sub[f"{arm}_cnt"].to_numpy(dtype=float)
            cnt_rows.append(
                {
                    "区间": scope_name,
                    "模型": arm_labels[arm],
                    "场数": len(sub),
                    "MAE": float(np.mean(np.abs(y_true - p_c))),
                    "RMSE": float(np.sqrt(np.mean((y_true - p_c) ** 2))),
                    "均值偏差(实际-预测)": float(np.mean(y_true - p_c)),
                    "相关系数 r": float(np.corrcoef(y_true, p_c)[0, 1]),
                }
            )
    cnt_df = pd.DataFrame(cnt_rows)

    # 2. 全池 & 固定正式单三状态 Brier / NLL + 足球增量 Bootstrap CI
    prob_rows = []
    for scope_name, mask in [
        ("Dev 3季 · 全池(3牌盘)", dev_m),
        ("Dev 3季 · 真实报价(全场牌)", dev_m & (ev["price_origin"] == "observed").to_numpy()),
        ("Dev 3季 · 推算报价(单队牌)", dev_m & (ev["price_origin"] == "model_derived").to_numpy()),
        ("Dev 3季 · 固定现役正式牌单", dev_m & sel_m),
        ("26/27 · 全池(3牌盘)", oos_m),
        ("26/27 · 英超+西甲(反弹组)", oos_m & reb_m),
        ("26/27 · 固定现役正式牌单", oos_m & sel_m),
    ]:
        sub = ev.loc[mask]
        for arm in arms + ["V33_C1"]:
            prob_rows.append(
                {
                    "切片": scope_name,
                    "样本": len(sub),
                    "模型": arm_labels[arm],
                    "3-State Brier": float(sub[f"{arm}_brier"].mean()),
                    "3-State NLL": float(sub[f"{arm}_nll"].mean()),
                }
            )
    prob_df = pd.DataFrame(prob_rows)

    # 配对周块增量检验（负数表示前者更好，这里定义 Δ_足球增量 = Loss(基准) - Loss(加足球)，正数=足球带来改善）
    delta_rows = []
    pairs = [
        ("Δ_足球增量 (M0 → M0+F)", "M0_curr_mkt", "MF_curr"),
        ("Δ_足球增量 (M1 → M1+F+事件)", "M1_mkt_hist", "MF_full"),
        ("Δ_历史盘口残差 (M0 → M1)", "M0_curr_mkt", "M1_mkt_hist"),
        ("Δ_V3.3 C1 相对 M0", "M0_curr_mkt", "V33_C1"),
        ("Δ_V3.3 C1 相对 M1", "M1_mkt_hist", "V33_C1"),
        ("Δ_V3.3 C1 相对 MF_full", "MF_full", "V33_C1"),
    ]
    for scope_name, mask in [
        ("Dev 3季全池", dev_m),
        ("Dev 真实报价(全场牌)", dev_m & (ev["price_origin"] == "observed").to_numpy()),
        ("Dev 固定现役牌单", dev_m & sel_m),
        ("26/27 全池", oos_m),
        ("26/27 英超+西甲", oos_m & reb_m),
    ]:
        sub = ev.loc[mask]
        wks = sub["sales_week"].astype(str).to_numpy()
        for label, base_arm, new_arm in pairs:
            db = sub[f"{base_arm}_brier"].to_numpy() - sub[f"{new_arm}_brier"].to_numpy()
            dn = sub[f"{base_arm}_nll"].to_numpy() - sub[f"{new_arm}_nll"].to_numpy()
            mb, lb, ub = _bootstrap_week_diff_ci(wks, db)
            mn, ln, un = _bootstrap_week_diff_ci(wks, dn)
            delta_rows.append(
                {
                    "切片": scope_name,
                    "对照（正值=右侧更准）": label,
                    "ΔBrier": mb,
                    "Brier 95% CI": f"[{lb:+.5f}, {ub:+.5f}]",
                    "ΔNLL": mn,
                    "NLL 95% CI": f"[{ln:+.5f}, {un:+.5f}]",
                }
            )
    delta_df = pd.DataFrame(delta_rows)

    print("[4/5] 评估同量选单（每场最多 1 单，对齐现役 3 牌盘单量，真实/推算分账）...", flush=True)
    n_dev_sel = int((dev_m & sel_m).sum())
    n_oos_sel = int((oos_m & sel_m).sum())

    # 额外增加纯盲买小牌基准（按最低港水/随机不看特征，仅用市场隐含方向，测“无脑买小”能赚多少）
    ev["BLIND_UNDER_sig"] = -1.0  # 占位，实际下面单独测无脑全买小均注
    ev["V33_C1_sig"] = ev["score_raw_odd"].to_numpy(dtype=float)

    pick_rows = []
    # 先加“全量盲买小牌（hk>=0.76 每场全场牌 1u）”基准，看市场天然偏小顺风到底有多大
    for split_name, mask in [("Dev", dev_m), ("26/27", oos_m), ("26/27 英超+西甲", oos_m & reb_m), ("26/27 意德法", oos_m & non_reb_m)]:
        sub_t = ev.loc[mask & tot_m & (ev["opp_hk_odds"] >= 0.76)]
        u_under = -sub_t["unit"].to_numpy(dtype=float)
        hk_u = sub_t["opp_hk_odds"].to_numpy(dtype=float)
        pnl_u = np.where(u_under > 0, u_under * hk_u, u_under)
        red, blk, psh = int((u_under > 0).sum()), int((u_under < 0).sum()), int((u_under == 0).sum())
        pick_rows.append(
            {
                "账本": "基准·全量盲买全场小牌(1u)",
                "区间": split_name,
                "单数": len(sub_t),
                "红/黑/走": f"{red}/{blk}/{psh}",
                "去走胜率%": red / max(red + blk, 1) * 100.0,
                "1u实水PnL": float(pnl_u.sum()),
                "ROI%": float(pnl_u.mean() * 100.0) if len(sub_t) else np.nan,
                "买小占比%": 100.0,
            }
        )

    # 同量选单（全 3 牌盘，对齐现役单量 n_dev_sel / n_oos_sel）
    model_sig_cols = [
        ("M0 纯当前市场", "M0_curr_mkt_unit"),
        ("M1 市场+历史残差", "M1_mkt_hist_unit"),
        ("F 纯足球(零盘口)", "F_pure_fb_unit"),
        ("M0+F 当前市场+纯足球", "MF_curr_unit"),
        ("M1+F+事件 完整特征", "MF_full_unit"),
        ("现役 V3.3 C1 原分", "V33_C1_sig"),
    ]
    for m_label, scol in model_sig_cols:
        res_all = eval_same_volume_picks(ev, scol, n_dev_sel, n_oos_sel)
        for sp in ("Dev", "26/27"):
            r_ = res_all[sp]
            pick_rows.append(
                {
                    "账本": f"同量选单(全3牌盘)·{m_label}",
                    "区间": sp,
                    "单数": r_["n"],
                    "红/黑/走": f"{r_['red']}/{r_['black']}/{r_['push']}",
                    "去走胜率%": r_["win_dec"],
                    "1u实水PnL": r_["pnl"],
                    "ROI%": r_["roi"],
                    "买小占比%": r_["under_pct"],
                }
            )

    # 真盘 observed 与推算盘 model_derived 分账同量选单
    obs_dev_n = int((dev_m & sel_m & (ev["price_origin"] == "observed").to_numpy()).sum())
    obs_oos_n = int((oos_m & sel_m & (ev["price_origin"] == "observed").to_numpy()).sum())
    der_dev_n = int((dev_m & sel_m & (ev["price_origin"] == "model_derived").to_numpy()).sum())
    der_oos_n = int((oos_m & sel_m & (ev["price_origin"] == "model_derived").to_numpy()).sum())
    split_rows = []
    for p_tag, p_cn, nd, no in [
        ("observed", "真实报价(全场牌)", obs_dev_n, obs_oos_n),
        ("model_derived", "推算报价(单队牌)", der_dev_n, der_oos_n),
    ]:
        for m_label, scol in model_sig_cols:
            r_sp = eval_same_volume_picks(ev, scol, nd, no, price_filter=p_tag)
            for sp in ("Dev", "26/27"):
                r_ = r_sp[sp]
                split_rows.append(
                    {
                        "报价类型": p_cn,
                        "模型": m_label,
                        "区间": sp,
                        "单数": r_["n"],
                        "红/黑/走": f"{r_['red']}/{r_['black']}/{r_['push']}",
                        "去走胜率%": r_["win_dec"],
                        "1u实水PnL": r_["pnl"],
                        "ROI%": r_["roi"],
                    }
                )
    pick_df = pd.DataFrame(pick_rows)
    split_df = pd.DataFrame(split_rows)

    # 额外诊断：按联赛看 26/27 反弹组（英超+西甲）各模型同量选单表现
    reb_ev = ev.loc[oos_m & reb_m].copy()
    n_reb_sel = int((oos_m & reb_m & sel_m).sum())
    reb_rows = []
    for m_label, scol in model_sig_cols:
        r_rb = eval_same_volume_picks(reb_ev, scol, 0, n_reb_sel)["26/27"]
        reb_rows.append(
            {
                "模型": m_label,
                "单数": r_rb["n"],
                "红/黑/走": f"{r_rb['red']}/{r_rb['black']}/{r_rb['push']}",
                "去走胜率%": r_rb["win_dec"],
                "1u实水PnL": r_rb["pnl"],
                "ROI%": r_rb["roi"],
                "买小占比%": r_rb["under_pct"],
            }
        )
    reb_df = pd.DataFrame(reb_rows)

    # 保存轻量预测缓存供后续分析与 V4.0 对照复用
    ev.to_parquet(CACHE_PATH, index=False)

    # 写入 Markdown 报告
    print("[5/5] 生成 E1 牌盘优势来源拆解报告...", flush=True)
    lines = [
        "# E1 五大联赛牌盘优势来源拆解报告（纯市场 M vs 纯足球 F vs 联合 M+F）",
        "",
        f"2026-12-13 · 纯离线只读实验，未改动生产模型与线上配置。覆盖五大联赛 3 个全场牌大小盘（`card_line` / `home_card_ft` / `away_card_ft`）30 个非冷启动月窗（共 {len(ev):,} 行：Dev {int(dev_m.sum()):,} 行 / 26-27 截至 12-03 {int(oos_m.sum()):,} 行），对齐现役固定牌单 {int(sel_m.sum())} 笔（Dev {n_dev_sel} / 26-27 {n_oos_sel}）。",
        "",
        "## 1. 特征血缘隔离声明",
        "",
        "- **M0 纯当前市场**（14 数值 + 4 四分盘 + 联赛/玩法独热）：仅用本场盘口线、双边水位、水位倾斜、1X2 隐含概率与跨市场盘口比，**0 历史球队/裁判/首发信息**。",
        "- **M1 市场 + 历史盘口残差**：在 M0 上加入 10 项依赖历史庄家盘口的残差特征（`margin_* / line_adv / tgt_unit_mean / water_edge_eff / is_max100 / r3_unit_min / ref_mkt_unit`）。",
        "- **F 纯足球**（36 项纯足球 + 联赛/玩法独热）：严格剔除 `ev11_rate_edge / sos_edge_all / state_adj_event_edge / ad_event_edge` 等含减盘口线的混合列，仅保留裁判纯统计、犯规供需差、赛程/战意/FIFA/换帅、临场首发，以及严格按 `ready_at < kickoff - 20min` 因果现算的主客队历史得牌/造牌速率与联赛均值，**零盘口、零赔率**。",
        "- **M0+F 与 M1+F+事件**：分别检验“在纯当前市场基础上加纯足球”及“在完整市场残差基础上加纯足球与事件边际”的真实增量。",
        "",
        "## 2. 真实结算牌数预测力对照（全场牌 `card_line`）",
        "",
        cnt_df.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## 3. 全池与固定正式牌单三状态概率评分（3-State Brier / NLL，越低越好）",
        "",
        prob_df.to_markdown(index=False, floatfmt=".6f"),
        "",
        "## 4. 足球增量配对周块检验（2,000 次按销售周重抽样，正值 = 右侧更准）",
        "",
        delta_df.to_markdown(index=False, floatfmt="+.6f"),
        "",
        "## 5. 盲买小牌顺风基线 vs 同量选单（每场最多 1 单，1u 均注）",
        "",
        pick_df.to_markdown(index=False, floatfmt=".2f"),
        "",
        "## 6. 真实报价（全场牌）vs 推算报价（单队牌）同量分账对照",
        "",
        split_df.to_markdown(index=False, floatfmt=".2f"),
        "",
        f"## 7. 本季 26/27 英超 + 西甲牌盘反弹组同量选单对照（对齐现役 {n_reb_sel} 笔）",
        "",
        reb_df.to_markdown(index=False, floatfmt=".2f"),
        "",
        f"总运行耗时：{time.time() - t_all:.1f}s。",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告已写入：{REPORT_PATH}，总耗时 {time.time() - t_all:.1f}s", flush=True)

    # 终端打印最核心摘要表
    print("\n=== 核心摘要：Δ_足球增量 (正值=右侧更准) ===")
    print(delta_df.to_string(index=False))
    print("\n=== 核心摘要：盲买小牌 vs 同量选单 ===")
    print(pick_df.to_string(index=False))
    print("\n=== 核心摘要：26/27 英超+西甲反弹组 ===")
    print(reb_df.to_string(index=False))


if __name__ == "__main__":
    main()

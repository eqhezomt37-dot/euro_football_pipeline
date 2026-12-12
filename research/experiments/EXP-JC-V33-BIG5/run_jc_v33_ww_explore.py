"""五大联赛 JC-V3.3 底座升级、外庄双平赔率校准与 ww 补充池冲 60%+ 探索脚本。

核心目标：
1. 底座升级（保留线上 V3.3 全套 59 特征，仅补强底层 7 档先验）：
   - 19:00 Pinnacle + 皇冠 + Bet365 多庄 1X2 共识 + 亚盘 + 大小球联合泊松 + Dixon-Coles 低比分修正；
2. 外庄双平赔率公式校准与估算：
   - 用 19:00 亚盘 + 大小球反解泊松，先在 4,516 场主任真实 HHAD 让平上校验误差；
   - 再切外庄口径输出 标准档 (R_1x2 - 1%) 与 保守档 (R_1x2 - 2.5%, ~92.5%) 两档双平赔率；
3. 三轨冲击 ww Dev 60%+ 胜率且正实水（全量 R5+ 真实每季前 4 轮停推）：
   - 轨道 1：ww 外盘双平独立池（重点考察 |AH|<=0.75 胶着盘与全盘，天然零撞车亚盘）；
   - 轨道 2：ww 深盘胜负/不败补充（|AH|>=1.0 避开 <=0.75 浅盘重复 + 同场亚盘 EV 支配淘汰）；
   - 轨道 3：全盘放宽赔率对照基线。
"""

from __future__ import annotations

import os

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln, softmax

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
CODE_DIR = ROOT / "code"
for _p in (str(EXP_DIR), str(ROOT), str(CODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_jc_v33_big5 as base
import run_jc_v33_ablation as abl
from core.common import open_readonly_db
from model.core.antisym import compute_time_weights
from model.core.evaluation import drawdown_curve

ODDS_CACHE_PATH = EXP_DIR / "ww_explore_odds_cache.parquet"
OOF_OUT_PATH = EXP_DIR / "ww_explore_oof.parquet"
REPORT_PATH = EXP_DIR / "JC_V33_ww_explore_report.md"


def extract_1900_multi_1x2(
    match_ids: np.ndarray, cutoff_utc: pd.Series, kickoff_utc: pd.Series
) -> pd.DataFrame:
    """只读提取 19:00 真实 Pinnacle 与皇冠 1X2 赛前赔率（绝不回退终盘）。"""
    fids = [int(x) for x in np.unique(match_ids)]
    ko_ts = pd.to_datetime(kickoff_utc, utc=True)
    c19_ts = pd.to_datetime(cutoff_utc, utc=True)
    limit_ts = np.minimum(c19_ts.fillna(ko_ts - pd.Timedelta(minutes=15)), ko_ts - pd.Timedelta(minutes=15))
    limit_map = {int(fid): ts.strftime("%Y-%m-%dT%H:%M:%S") for fid, ts in zip(match_ids, limit_ts)}

    out = {
        fid: {
            "pin_1900_h": np.nan, "pin_1900_d": np.nan, "pin_1900_a": np.nan,
            "crn_1900_h": np.nan, "crn_1900_d": np.nan, "crn_1900_a": np.nan,
        }
        for fid in fids
    }
    with open_readonly_db(base.MAIN_DB_PATH) as conn:
        for i in range(0, len(fids), 800):
            chunk = fids[i : i + 800]
            ph = ",".join("?" * len(chunk))
            sql = (
                f"SELECT fixture_id, lower(bookmaker), ticks_json FROM fixture_odds_history "
                f"WHERE market='1x2' AND lower(bookmaker) IN ('pinnacle','crown') AND fixture_id IN ({ph})"
            )
            for fid, bm, raw in conn.execute(sql, chunk).fetchall():
                if not raw:
                    continue
                lim_s = limit_map.get(int(fid))
                if lim_s is None:
                    continue
                ticks = json.loads(raw)
                best = None
                best_s = ""
                for tk_item in ticks:
                    if tk_item.get("minute") is not None:
                        continue
                    rec_str = tk_item.get("recorded_at")
                    if not rec_str:
                        continue
                    if rec_str.endswith("+00:00") or rec_str.endswith("Z"):
                        cur_s = rec_str[:19]
                    else:
                        cur_s = pd.Timestamp(rec_str).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S")
                    if cur_s <= lim_s and cur_s >= best_s:
                        h, d, a = tk_item.get("home"), tk_item.get("draw"), tk_item.get("away")
                        if h and d and a and h > 1.0 and d > 1.0 and a > 1.0:
                            best = (float(h), float(d), float(a))
                            best_s = cur_s
                if best is not None:
                    pfx = "pin" if bm == "pinnacle" else "crn"
                    rec = out[int(fid)]
                    rec[f"{pfx}_1900_h"], rec[f"{pfx}_1900_d"], rec[f"{pfx}_1900_a"] = best

    rows = [{"match_id": np.int64(fid), **vals} for fid, vals in out.items()]
    return pd.DataFrame(rows)


def load_gl_opp_hk_odds() -> pd.DataFrame:
    """从早盘数据集读取 19:00 大小球下盘水位 gl_opp_hk_odds。"""
    raw = pd.read_parquet(base.EARLY_DS_PATH, columns=["match_id", "market_key", "side_tag", "opp_hk_odds"])
    gl = raw[(raw["market_key"] == "goal_line") & (raw["side_tag"] == "over")][["match_id", "opp_hk_odds"]].copy()
    gl = gl.drop_duplicates("match_id").rename(columns={"opp_hk_odds": "gl_opp_hk_odds"})
    gl["match_id"] = gl["match_id"].astype(np.int64)
    return gl


def load_or_build_explore_base(*, refresh=False) -> tuple[pd.DataFrame, list[str]]:
    """加载基础表并合并 Pinnacle/Crown 19:00 1X2 与大小球双边水位。"""
    df, ww_cols, _ = abl.load_or_build_base(refresh=refresh)
    if not refresh and ODDS_CACHE_PATH.exists():
        extra = pd.read_parquet(ODDS_CACHE_PATH)
        # 行数相同也可能换场或重排，必须按唯一场次对齐。
        if (len(extra) == len(df) and {"match_id", "pin_1900_h", "crn_1900_h", "gl_opp_hk_odds"} <= set(extra)
                and extra.match_id.is_unique and df.match_id.is_unique and df.match_id.isin(extra.match_id).all()):
            extra = extra.set_index("match_id").loc[df.match_id]
            for c in ("pin_1900_h", "pin_1900_d", "pin_1900_a", "crn_1900_h", "crn_1900_d", "crn_1900_a", "gl_opp_hk_odds"):
                df[c] = extra[c].to_numpy()
            return df, ww_cols

    t0 = time.time()
    gl = load_gl_opp_hk_odds()
    multi = extract_1900_multi_1x2(df["match_id"].to_numpy(), df["cutoff_1900_utc"], df["kickoff_utc"])
    merged = df[["match_id"]].merge(gl, on="match_id", how="left").merge(multi, on="match_id", how="left")
    merged.to_parquet(ODDS_CACHE_PATH, index=False)
    for c in ("pin_1900_h", "pin_1900_d", "pin_1900_a", "crn_1900_h", "crn_1900_d", "crn_1900_a", "gl_opp_hk_odds"):
        df[c] = merged[c].to_numpy()
    print(f"[多庄19:00缓存就绪] 耗时={time.time()-t0:.2f}s", flush=True)
    return df, ww_cols


def devig_2way_power_vec(o1: np.ndarray, o2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """向量化 2 项幂去水（亚盘 / 大小球）。"""
    valid = np.isfinite(o1) & np.isfinite(o2) & (o1 > 1.0) & (o2 > 1.0)
    p1 = np.full(len(o1), np.nan, dtype=float)
    p2 = np.full(len(o2), np.nan, dtype=float)
    if not valid.any():
        return p1, p2
    r1 = 1.0 / o1[valid]
    r2 = 1.0 / o2[valid]
    lo = np.full(len(r1), 0.2, dtype=float)
    hi = np.full(len(r1), 8.0, dtype=float)
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        above = (np.power(r1, mid) + np.power(r2, mid)) > 1.0
        lo = np.where(above, mid, lo)
        hi = np.where(above, hi, mid)
    k = 0.5 * (lo + hi)
    q1 = np.power(r1, k)
    q2 = np.power(r2, k)
    s = q1 + q2
    p1[valid] = q1 / s
    p2[valid] = q2 / s
    return p1, p2


def _poisson_pmf_matrix(lam: np.ndarray, max_g: int = 12) -> np.ndarray:
    """向量化计算 Poisson PMF 矩阵 (N, max_g+1)。"""
    g = np.arange(max_g + 1, dtype=float)[None, :]
    lam_c = np.clip(lam[:, None], 1e-6, 20.0)
    return np.exp(g * np.log(lam_c) - lam_c - gammaln(g + 1.0))


def _gl_over_expectation(lt: np.ndarray, line: np.ndarray) -> np.ndarray:
    """向量化计算给定总进球期望 lt 下，大小球盘口的去水大球期望胜率（支持整球/半球/四分之一盘）。"""
    pmf = _poisson_pmf_matrix(lt, max_g=14)
    # sf(k) = P(G > k) = 1 - sum_{0..k} pmf
    cdf = np.cumsum(pmf, axis=1)

    def single_line_prob(ln_arr: np.ndarray) -> np.ndarray:
        out = np.full(len(lt), 0.5, dtype=float)
        is_int = np.abs(ln_arr - np.round(ln_arr)) < 1e-6
        k_int = np.clip(np.round(ln_arr).astype(int), 0, 13)
        rows = np.arange(len(lt))
        p_le = cdf[rows, k_int]
        p_eq = pmf[rows, k_int]
        p_gt = np.clip(1.0 - p_le, 0.0, 1.0)
        # 整球走盘剔除：P(G > k) / (1 - P(G == k))
        out[is_int] = p_gt[is_int] / np.maximum(1.0 - p_eq[is_int], 1e-9)
        # 半球：G > floor(ln)
        k_half = np.clip(np.floor(ln_arr).astype(int), 0, 13)
        out[~is_int] = np.clip(1.0 - cdf[rows[~is_int], k_half[~is_int]], 0.0, 1.0)
        return out

    frac = np.abs((line * 4.0) - np.round(line * 4.0))
    is_quarter = (np.abs((line * 2.0) - np.round(line * 2.0)) > 1e-4) & (frac < 1e-4)
    res = np.zeros(len(lt), dtype=float)
    if (~is_quarter).any():
        res[~is_quarter] = single_line_prob(line)[~is_quarter]
    if is_quarter.any():
        res[is_quarter] = 0.5 * (single_line_prob(line - 0.25)[is_quarter] + single_line_prob(line + 0.25)[is_quarter])
    return res


def _ah_home_expectation(lh: np.ndarray, la: np.ndarray, ah_line: np.ndarray, max_g: int = 10) -> np.ndarray:
    """向量化计算给定 (lh, la) 下，亚盘主队期望得分（支持 0.25/0.5/0.75/1.0 等全盘口）。"""
    ph = _poisson_pmf_matrix(lh, max_g=max_g)
    pa = _poisson_pmf_matrix(la, max_g=max_g)
    # 计算净胜球分布 gd in [-max_g, +max_g]
    n = len(lh)
    gd_probs = np.zeros((n, 2 * max_g + 1), dtype=float)
    for d in range(-max_g, max_g + 1):
        i_start = max(0, d)
        i_end = min(max_g + 1, max_g + 1 + d)
        j_start = max(0, -d)
        j_end = min(max_g + 1, max_g + 1 - d)
        gd_probs[:, d + max_g] = (ph[:, i_start:i_end] * pa[:, j_start:j_end]).sum(axis=1)

    d_grid = np.arange(-max_g, max_g + 1, dtype=float)[None, :]

    def single_ah_prob(ln_arr: np.ndarray) -> np.ndarray:
        hcap = d_grid + ln_arr[:, None]
        is_int = np.abs(ln_arr - np.round(ln_arr)) < 1e-6
        p_win = (gd_probs * (hcap > 1e-9)).sum(axis=1)
        p_push = (gd_probs * (np.abs(hcap) <= 1e-9)).sum(axis=1)
        out = p_win.copy()
        out[is_int] = p_win[is_int] / np.maximum(1.0 - p_push[is_int], 1e-9)
        return out

    frac = np.abs((ah_line * 2.0) - np.round(ah_line * 2.0))
    is_quarter = frac > 1e-4
    res = np.zeros(n, dtype=float)
    if (~is_quarter).any():
        res[~is_quarter] = single_ah_prob(ah_line)[~is_quarter]
    if is_quarter.any():
        res[is_quarter] = 0.5 * (
            single_ah_prob(ah_line - 0.25)[is_quarter] + single_ah_prob(ah_line + 0.25)[is_quarter]
        )
    return res


def solve_ah_gl_lambdas(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """严格用 19:00 亚盘 + 大小球双边水位反解全量场次 (lh, la)，向量化二分仅需 ~0.1s。"""
    ah_line = df["line"].to_numpy(dtype=float)
    o_ah_h = 1.0 + df["hk_odds"].to_numpy(dtype=float)
    o_ah_a = 1.0 + df["opp_hk_odds"].to_numpy(dtype=float)
    gl_line = df["gl_line"].to_numpy(dtype=float)
    o_gl_o = 1.0 + df["gl_hk_odds"].to_numpy(dtype=float)
    o_gl_u = 1.0 + df["gl_opp_hk_odds"].to_numpy(dtype=float)

    p_ah_h, _ = devig_2way_power_vec(o_ah_h, o_ah_a)
    p_gl_o, _ = devig_2way_power_vec(o_gl_o, o_gl_u)

    fallback_lh = df["prior_lh"].to_numpy(dtype=float)
    fallback_la = df["prior_la"].to_numpy(dtype=float)
    valid = (
        np.isfinite(ah_line) & np.isfinite(p_ah_h)
        & np.isfinite(gl_line) & np.isfinite(p_gl_o)
        & (gl_line > 0.5) & (gl_line < 6.5)
    )

    lh_out = fallback_lh.copy()
    la_out = fallback_la.copy()
    if not valid.any():
        return lh_out, la_out

    # 1. 二分求总进球期望 lt
    gl_v = gl_line[valid]
    po_v = np.clip(p_gl_o[valid], 0.02, 0.98)
    lo_t = np.full(len(gl_v), 0.3, dtype=float)
    hi_t = np.full(len(gl_v), 7.5, dtype=float)
    for _ in range(24):
        mid_t = 0.5 * (lo_t + hi_t)
        above = _gl_over_expectation(mid_t, gl_v) > po_v
        hi_t = np.where(above, mid_t, hi_t)
        lo_t = np.where(above, lo_t, mid_t)
    lt_v = 0.5 * (lo_t + hi_t)

    # 2. 固定 lt_v，二分求主队进球期望 lh
    ah_v = ah_line[valid]
    pah_v = np.clip(p_ah_h[valid], 0.02, 0.98)
    lo_h = 0.02 * lt_v
    hi_h = 0.98 * lt_v
    for _ in range(24):
        mid_h = 0.5 * (lo_h + hi_h)
        above = _ah_home_expectation(mid_h, lt_v - mid_h, ah_v) > pah_v
        hi_h = np.where(above, mid_h, hi_h)
        lo_h = np.where(above, lo_h, mid_h)
    lh_v = 0.5 * (lo_h + hi_h)
    la_v = lt_v - lh_v

    lh_out[valid] = lh_v
    la_out[valid] = la_v
    return lh_out, la_out


def lambdas_to_7probs(lh: np.ndarray, la: np.ndarray, rho: float = 0.0) -> np.ndarray:
    """将 (lh, la) 转为 7 档净胜球分布（支持 Dixon-Coles 低比分修正）。"""
    max_g = 11
    ph = _poisson_pmf_matrix(lh, max_g=max_g)
    pa = _poisson_pmf_matrix(la, max_g=max_g)
    # 构造比分联合矩阵 (N, max_g+1, max_g+1)
    mat = ph[:, :, None] * pa[:, None, :]
    if abs(rho) > 1e-9:
        mat[:, 0, 0] *= np.maximum(0.0, 1.0 - lh * la * rho)
        mat[:, 1, 0] *= np.maximum(0.0, 1.0 + la * rho)
        mat[:, 0, 1] *= np.maximum(0.0, 1.0 + lh * rho)
        mat[:, 1, 1] *= np.maximum(0.0, 1.0 - rho)
        mat /= np.maximum(mat.sum(axis=(1, 2), keepdims=True), 1e-12)

    n = len(lh)
    p7 = np.zeros((n, 7), dtype=float)
    for d in range(-max_g, max_g + 1):
        i_start = max(0, d)
        i_end = min(max_g + 1, max_g + 1 + d)
        j_start = max(0, -d)
        j_end = min(max_g + 1, max_g + 1 - d)
        val = np.diagonal(mat, offset=-d, axis1=1, axis2=2).sum(axis=1)
        idx = int(np.clip(d, -3, 3)) + 3
        p7[:, idx] += val
    p7 = np.maximum(p7, 1e-12)
    p7 /= p7.sum(axis=1, keepdims=True)
    return p7


def build_multi_1x2_consensus(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """计算 19:00 多庄 (Pinnacle 0.50 + Crown 0.25 + Bet365 0.25) 1X2 共识与最佳赔率。"""
    books = {
        "pin": (df[["pin_1900_h", "pin_1900_d", "pin_1900_a"]].to_numpy(dtype=float), 0.50),
        "crn": (df[["crn_1900_h", "crn_1900_d", "crn_1900_a"]].to_numpy(dtype=float), 0.25),
        "b36": (df[["b365_1900_h", "b365_1900_d", "b365_1900_a"]].to_numpy(dtype=float), 0.25),
    }
    n = len(df)
    p_sum = np.zeros((n, 3), dtype=float)
    w_sum = np.zeros((n, 1), dtype=float)
    for odds, w in books.values():
        p = base.mm.devig(odds, power=True)
        ok = np.isfinite(p).all(axis=1)
        p_sum[ok] += w * p[ok]
        w_sum[ok, 0] += w
    p_cons = p_sum / np.maximum(w_sum, 1e-9)
    p7_cons, _ = base.mm.price_anchor(p_cons)
    return p7_cons, p_cons


def estimate_ww_double_draw_odds(
    df: pd.DataFrame, lh_mkt: np.ndarray, la_mkt: np.ndarray
) -> pd.DataFrame:
    """用纯泊松 (亚盘+大小球反解) 估算外庄 3-Way 欧让平赔与 ww 双平合买赔率（标准档 & 保守档）。"""
    p7_mkt = lambdas_to_7probs(lh_mkt, la_mkt, rho=0.0)
    ah_line = df["line"].to_numpy(dtype=float)
    # 约定让球方向：主让(ah_line<0)对应 H=-1 (赢1球即 d=+1)；客让(ah_line>=0)对应 H=+1 (输1球即 d=-1)
    h_sign = np.where(ah_line < 0.0, -1, 1)
    p_w1 = np.where(h_sign == -1, p7_mkt[:, 4], p7_mkt[:, 2])

    b36_odds = df[["b365_1900_h", "b365_1900_d", "b365_1900_a"]].to_numpy(dtype=float)
    pin_odds = df[["pin_1900_h", "pin_1900_d", "pin_1900_a"]].to_numpy(dtype=float)
    # 1X2 真实返还率与最优平赔（有 Pinnacle 取两家较优，否则 Bet365）
    r_b36 = 1.0 / np.sum(1.0 / b36_odds, axis=1)
    pin_ok = np.isfinite(pin_odds).all(axis=1) & (pin_odds > 1.0).all(axis=1)
    r_pin = np.where(pin_ok, 1.0 / np.sum(1.0 / np.where(pin_ok[:, None], pin_odds, 2.0), axis=1), r_b36)
    r_1x2 = np.maximum(r_b36, r_pin)
    o_draw_best = np.where(pin_ok, np.maximum(b36_odds[:, 1], pin_odds[:, 1]), b36_odds[:, 1])

    # 两档外庄 3-Way 欧让返还率：标准档 (R_1x2 - 1%)，保守档 (R_1x2 - 2.5%, 实盘验算贴合度最高)
    r_eh_std = np.clip(r_1x2 - 0.010, 0.90, 0.96)
    r_eh_cons = np.clip(r_1x2 - 0.025, 0.89, 0.945)

    p_w1_safe = np.clip(p_w1, 0.05, 0.45)
    o_eh_std = r_eh_std / p_w1_safe
    o_eh_cons = r_eh_cons / p_w1_safe

    o_dd_std = 1.0 / (1.0 / o_draw_best + 1.0 / o_eh_std)
    o_dd_cons = 1.0 / (1.0 / o_draw_best + 1.0 / o_eh_cons)

    return pd.DataFrame({
        "dd_h_sign": h_sign,
        "p_mkt_d0": p7_mkt[:, 3],
        "p_mkt_w1": p_w1,
        "r_1x2": r_1x2,
        "o_draw_best": o_draw_best,
        "o_eh_std": o_eh_std,
        "o_eh_cons": o_eh_cons,
        "o_dd_std": o_dd_std,
        "o_dd_cons": o_dd_cons,
    })


def calibrate_dd_on_jc(df: pd.DataFrame, dd_info: pd.DataFrame) -> dict[str, float]:
    """在 4,516 场主任真实 HHAD 让平上校验「亚盘+大小球反解泊松」公式的误差。"""
    v31 = pd.read_parquet(base.V31_OOF_PATH)
    v31["main_fixture_id"] = v31["main_fixture_id"].astype(np.int64)
    sub = df[["match_id", "line"]].copy()
    for c in dd_info.columns:
        sub[c] = dd_info[c].to_numpy()
    m = v31.merge(sub, left_on="main_fixture_id", right_on="match_id", how="inner")
    gl = m["goal_line"].to_numpy(dtype=float)
    had_d = m["cutoff_had_d"].to_numpy(dtype=float)
    hhad_h = m["cutoff_hhad_h"].to_numpy(dtype=float)
    hhad_d = m["cutoff_hhad_d"].to_numpy(dtype=float)
    hhad_a = m["cutoff_hhad_a"].to_numpy(dtype=float)
    ok = (np.abs(gl) == 1.0) & np.isfinite(had_d) & np.isfinite(hhad_h) & np.isfinite(hhad_d) & np.isfinite(hhad_a)
    ok &= (had_d > 1.0) & (hhad_h > 1.0) & (hhad_d > 1.0) & (hhad_a > 1.0)
    # 保证让球方向一致
    ok &= (gl.astype(int) == m["dd_h_sign"].to_numpy(dtype=int))

    r_hhad = 1.0 / (1.0 / hhad_h[ok] + 1.0 / hhad_d[ok] + 1.0 / hhad_a[ok])
    p_w1 = m.loc[ok, "p_mkt_w1"].to_numpy(dtype=float)
    o_hhad_d_est = r_hhad / np.clip(p_w1, 0.05, 0.45)
    o_hhad_d_real = hhad_d[ok]

    o_dd_real = 1.0 / (1.0 / had_d[ok] + 1.0 / o_hhad_d_real)
    o_dd_est = 1.0 / (1.0 / had_d[ok] + 1.0 / o_hhad_d_est)
    rel_err = (o_dd_est - o_dd_real) / o_dd_real
    abs_err = o_dd_est - o_dd_real

    ah_abs = np.abs(m.loc[ok, "line"].to_numpy(dtype=float))
    shallow = ah_abs <= 0.75 + 1e-6
    return {
        "n_cal": int(ok.sum()),
        "r_hhad_mean": float(np.mean(r_hhad)),
        "dd_mae": float(np.mean(np.abs(abs_err))),
        "dd_bias": float(np.mean(abs_err)),
        "dd_rel_mae": float(np.mean(np.abs(rel_err))),
        "dd_bias_shallow": float(np.mean(abs_err[shallow])) if shallow.any() else np.nan,
        "dd_bias_deep": float(np.mean(abs_err[~shallow])) if (~shallow).any() else np.nan,
    }


def solve_v2_window(wid: str) -> tuple[str, np.ndarray, dict[str, np.ndarray], float]:
    """在单个月窗上用升级版底座 Prior_V2 + F0_full59 拟合强正则线性与树集成。"""
    t0 = time.time()
    d = abl._WORKER_DATA
    start_ns = int(d["win_start"][wid])
    va_idx = d["win_indices"][wid]
    tr_idx = np.flatnonzero(d["ready_ns"] < start_ns)
    assert int(d["ready_ns"][tr_idx].max()) < start_ns
    assert int(d["ko_ns"][va_idx].min()) >= start_ns

    logp_tr = d["logp_v2"][tr_idx]
    logp_va = d["logp_v2"][va_idx]
    y_tr = d["y"][tr_idx]
    ref_round = float(d["rel_round"][tr_idx].max()) + 1.0
    sw = compute_time_weights(d["rel_round"][tr_idx], ref_round=ref_round, decay=base.DECAY)

    X_tr, X_va = base.standardize_train_valid(d["X"][tr_idx], d["X"][va_idx])
    lin_map = abl.fit_linear_l2_path(logp_tr, X_tr, y_tr, sw, logp_va, X_va, (1.20, 0.60))
    p_lgb = abl.fit_lgb_reg(logp_tr, d["X"][tr_idx], y_tr, sw, logp_va, d["X"][va_idx], seed=42)
    p_cat = abl.fit_cat_reg(logp_tr, d["X"][tr_idx], y_tr, sw, logp_va, d["X"][va_idx], seed=42)
    p_gbdt = base.blend_log_probs([p_lgb, p_cat])
    preds = {
        "V2_lin_l2_120": lin_map[1.20],
        "V2_gbdt": p_gbdt,
        "V2_ens_l2_120": base.blend_log_probs([lin_map[1.20], p_lgb, p_cat]),
        "V2_ens_l2_060": base.blend_log_probs([lin_map[0.60], p_lgb, p_cat]),
    }
    return wid, va_idx, preds, time.time() - t0


def _summarize_bets(
    mk: np.ndarray,
    won: np.ndarray,
    osel: np.ndarray,
    sales_date: np.ndarray,
    weeks: int,
) -> dict[str, float]:
    n = int(mk.sum())
    if n == 0:
        return {"bets": 0, "bpw": 0.0, "hit_rate": np.nan, "avg_odds": np.nan,
                "pnl_sum": 0.0, "pnl_dd": 0.0, "roi": np.nan, "max_ls": 0}
    pnl = np.where(won[mk], osel[mk] - 1.0, -1.0)
    sub_df = pd.DataFrame({"d": sales_date[mk], "p": pnl})
    daily_p = sub_df.groupby("d", sort=True)["p"].sum().to_numpy(dtype=float)
    return {
        "bets": n,
        "bpw": n / max(weeks, 1),
        "hit_rate": float(won[mk].mean()),
        "avg_odds": float(osel[mk].mean()),
        "pnl_sum": float(pnl.sum()),
        "pnl_dd": float(drawdown_curve(daily_p).max(initial=0.0)),
        "roi": float(pnl.mean()),
        "max_ls": abl.longest_losing_bets(won[mk]),
    }


def scan_ww_double_draw(
    frame: pd.DataFrame, model_col: str, p_cons_1x2: np.ndarray, weeks_map: dict[str, int]
) -> list[dict]:
    """轨道 1：扫描 ww 外盘双平补充池（R5+ 保护，天然零撞车亚盘）。"""
    p7 = np.stack(frame[model_col].to_numpy())
    gd = frame["gd"].to_numpy(dtype=int)
    ah_abs = np.abs(frame["line"].to_numpy(dtype=float))
    h_sign = frame["dd_h_sign"].to_numpy(dtype=int)
    p_dd = p7[:, 3] + np.where(h_sign == -1, p7[:, 4], p7[:, 2])
    won = (gd == 0) | (gd == np.where(h_sign == -1, 1, -1))

    # 市场隐含双平（按 Pinnacle+Crown+B365 共识的纯泊松，检验 Edge & 不逆平博）
    p_pin_ok = np.isfinite(frame["pin_1900_h"].to_numpy())
    p_cons_dd = frame["p_mkt_d0"].to_numpy() + frame["p_mkt_w1"].to_numpy()

    bjt = pd.to_datetime(frame["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sales_date = (bjt - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d").to_numpy()
    seasons = frame["season_short"].to_numpy()
    dev_mask = np.isin(seasons, base.DEV_SEASONS)
    oos_mask = seasons == base.REF_SEASON

    rows = []
    for price_tag, o_col in (("保守档~92.5%", "o_dd_cons"), ("标准档~94%", "o_dd_std")):
        odds = frame[o_col].to_numpy(dtype=float)
        ev = p_dd * odds - 1.0
        edge = p_dd - p_cons_dd
        for pool_tag, pool_mask in (
            ("全量五大", np.ones(len(frame), dtype=bool)),
            ("浅盘<=0.75", ah_abs <= 0.75 + 1e-6),
        ):
            for o_lo in (1.45, 1.50, 1.55, 1.60):
                for p_min in (0.55, 0.58, 0.60, 0.62):
                    for edge_min in (0.00, 0.02, 0.03):
                        sel = (
                            pool_mask
                            & np.isfinite(odds)
                            & (odds >= o_lo) & (odds <= 2.15)
                            & (p_dd >= p_min)
                            & (ev > 0.0)
                            & (edge >= edge_min)
                        )
                        if sel.sum() < 15:
                            continue
                        d_m = _summarize_bets(sel & dev_mask, won, odds, sales_date, weeks_map["Dev"])
                        o_m = _summarize_bets(sel & oos_mask, won, odds, sales_date, weeks_map[base.REF_SEASON])
                        if d_m["bets"] < 15:
                            continue
                        rows.append({
                            "price": price_tag, "pool": pool_tag,
                            "rule": f"O>={o_lo:.2f}|p>={p_min:.2f}|E>={edge_min:.2f}",
                            "dev_bets": d_m["bets"], "dev_bpw": d_m["bpw"],
                            "dev_hit": d_m["hit_rate"], "dev_odds": d_m["avg_odds"],
                            "dev_pnl": d_m["pnl_sum"], "dev_dd": d_m["pnl_dd"],
                            "dev_roi": d_m["roi"], "dev_ls": d_m["max_ls"],
                            "oos_bets": o_m["bets"], "oos_hit": o_m["hit_rate"],
                            "oos_pnl": o_m["pnl_sum"], "oos_roi": o_m["roi"],
                        })
    return rows


def scan_ww_win_and_dc(
    frame: pd.DataFrame, model_col: str, weeks_map: dict[str, int]
) -> list[dict]:
    """轨道 2 & 3：扫描外盘胜负与 1X/X2 不败补充（深盘避浅盘+亚盘EV支配 vs 全盘对照）。"""
    p7 = np.stack(frame[model_col].to_numpy())
    gd = frame["gd"].to_numpy(dtype=int)
    ah_line = frame["line"].to_numpy(dtype=float)
    ah_abs = np.abs(ah_line)

    # 19:00 外盘最优 1X2 报价（Bet365 / Pinnacle 取高）
    b36 = frame[["b365_1900_h", "b365_1900_d", "b365_1900_a"]].to_numpy(dtype=float)
    pin = frame[["pin_1900_h", "pin_1900_d", "pin_1900_a"]].to_numpy(dtype=float)
    best_1x2 = np.where(np.isfinite(pin) & (pin > 1.0), np.maximum(b36, pin), b36)
    oh, od, oa = best_1x2[:, 0], best_1x2[:, 1], best_1x2[:, 2]
    o_1x = 1.0 / (1.0 / oh + 1.0 / od)
    o_x2 = 1.0 / (1.0 / oa + 1.0 / od)

    ph = p7[:, 4:].sum(axis=1)
    pd_ = p7[:, 3]
    pa = p7[:, :3].sum(axis=1)
    p_1x = ph + pd_
    p_x2 = pa + pd_

    # 同场 19:00 亚盘最佳 EV（用于同场支配淘汰：外盘 1X2/不败必须严格优于同场亚盘真实 EV）
    o_ah_h = 1.0 + frame["hk_odds"].to_numpy(dtype=float)
    o_ah_a = 1.0 + frame["opp_hk_odds"].to_numpy(dtype=float)
    p_ah_h_mod = _ah_home_expectation(
        frame["prior_lh"].to_numpy(dtype=float), frame["prior_la"].to_numpy(dtype=float), ah_line
    )
    # 更直接用 7 档概率粗估同场 -0.5/+0.5 亚盘等价 EV 兜底
    ev_ah_h = np.where(np.isfinite(o_ah_h) & (o_ah_h > 1.0), p_ah_h_mod * o_ah_h - 1.0, -9.0)
    ev_ah_a = np.where(np.isfinite(o_ah_a) & (o_ah_a > 1.0), (1.0 - p_ah_h_mod) * o_ah_a - 1.0, -9.0)
    ev_ah_best = np.maximum(ev_ah_h, ev_ah_a)

    # Pinnacle 隐含概率（防止逆平博）
    p_pin = base.mm.devig(pin, power=True)
    p_b36 = base.mm.devig(b36, power=True)
    p_mkt_1x2 = np.where(np.isfinite(p_pin), p_pin, p_b36)

    bjt = pd.to_datetime(frame["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sales_date = (bjt - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d").to_numpy()
    seasons = frame["season_short"].to_numpy()
    dev_mask = np.isin(seasons, base.DEV_SEASONS)
    oos_mask = seasons == base.REF_SEASON

    # 四项候选：主胜 / 客胜 / 1X不败 / X2不败，逐场选 EV 最大项
    c_odds = np.column_stack([oh, oa, o_1x, o_x2])
    c_prob = np.column_stack([ph, pa, p_1x, p_x2])
    c_mkt_p = np.column_stack([
        p_mkt_1x2[:, 0], p_mkt_1x2[:, 2],
        p_mkt_1x2[:, 0] + p_mkt_1x2[:, 1], p_mkt_1x2[:, 2] + p_mkt_1x2[:, 1],
    ])
    c_won = np.column_stack([gd > 0, gd < 0, gd >= 0, gd <= 0])

    rows = []
    for track_tag, pool_mask, dom_check in (
        ("深盘避重复(|AH|>=1.0+支配)", ah_abs >= 1.0 - 1e-6, True),
        ("全盘放宽对照", np.ones(len(frame), dtype=bool), False),
    ):
        for o_lo in (1.35, 1.40, 1.45, 1.50, 1.55):
            for p_min in (0.60, 0.63, 0.65):
                for edge_min in (0.01, 0.02, 0.03):
                    ev_mat = c_prob * c_odds - 1.0
                    edge_mat = c_prob - c_mkt_p
                    ok_mat = (
                        (c_odds >= o_lo) & (c_odds <= 1.85)
                        & (c_prob >= p_min)
                        & (ev_mat > 0.0)
                        & (edge_mat >= edge_min)
                    )
                    if dom_check:
                        ok_mat &= (ev_mat > ev_ah_best[:, None])
                    masked_ev = np.where(ok_mat, ev_mat, -9.0)
                    best_k = np.argmax(masked_ev, axis=1)
                    idx_r = np.arange(len(frame))
                    sel = pool_mask & (masked_ev[idx_r, best_k] > 0.0)
                    if sel.sum() < 15:
                        continue
                    osel = c_odds[idx_r, best_k]
                    won = c_won[idx_r, best_k]
                    d_m = _summarize_bets(sel & dev_mask, won, osel, sales_date, weeks_map["Dev"])
                    o_m = _summarize_bets(sel & oos_mask, won, osel, sales_date, weeks_map[base.REF_SEASON])
                    if d_m["bets"] < 15:
                        continue
                    rows.append({
                        "track": track_tag,
                        "rule": f"O>={o_lo:.2f}|p>={p_min:.2f}|E>={edge_min:.2f}",
                        "dev_bets": d_m["bets"], "dev_bpw": d_m["bpw"],
                        "dev_hit": d_m["hit_rate"], "dev_odds": d_m["avg_odds"],
                        "dev_pnl": d_m["pnl_sum"], "dev_dd": d_m["pnl_dd"],
                        "dev_roi": d_m["roi"], "dev_ls": d_m["max_ls"],
                        "oos_bets": o_m["bets"], "oos_hit": o_m["hit_rate"],
                        "oos_pnl": o_m["pnl_sum"], "oos_roi": o_m["roi"],
                    })
    return rows


def write_explore_report(
    prob_df: pd.DataFrame,
    cal_info: dict[str, float],
    dd_df: pd.DataFrame,
    wdc_df: pd.DataFrame,
    meta: dict,
) -> None:
    lines = [
        "# EXP-JC-V33-BIG5：底座升级、外庄双平赔率校准与 ww 补充池冲 60%+ 探索报告",
        "",
        "## 一、方法沉淀：欧让 `0:1`、双平合买与亚盘+大小球反解公式",
        "",
        "- **欧让 `0:1` 平赔是什么**：外庄的 `Handicap 0:1 (Draw)`（或 `Home (-1) Draw`）与主任竞彩让球胜平负 `HHAD` `-1` 的「让平」完全等价——即主队赛前虚拟让 1 球后双方打平（实际赛果主队恰好净胜 1 球）。",
        "- **外庄双平合买赔率**：`1X2` 平局（`d=0`）与欧让 `±1` 让平（`d=±1`）等盈利合买：`O_双平 = 1 / (1 / O_1X2平 + 1 / O_欧让平)`。",
        "- **亚盘 + 大小球反解估算**：用 `19:00` 真实大小球（`gl_line` + 双边水位幂去水）解总进球强度 `lt = lh + la`，再用亚盘（`line` + 双边水位幂去水）在固定 `lt` 下二分求解 `(lh, la)`，最后按外庄 3-Way 欧让返还率 `R_eh` 给出 `O_欧让平 = R_eh / P(d=±1)`（标准档 `R_1x2 - 1%`、保守档 `R_1x2 - 2.5%`）。",
        f"- **4,516 场主任真实 HHAD 校准验证**（有效对标 **{cal_info['n_cal']:,}** 场，主任 `HHAD` 实测均值返还率 `{cal_info['r_hhad_mean']*100:.2f}%`）：推算双平与真实挂牌双平平均绝对误差 **{cal_info['dd_mae']:.3f}**（相对误差 `{cal_info['dd_rel_mae']*100:.2f}%`），整体均值偏差 `{cal_info['dd_bias']:+.3f}`（浅盘 `<=0.75` 偏差 `{cal_info['dd_bias_shallow']:+.3f}`、深盘 `>=1.0` 偏差 `{cal_info['dd_bias_deep']:+.3f}`）。",
        "",
        "## 二、升级版底座概率精度（共同五大，越低越好）",
        "",
        f"- 训练范围：`R5+`（`team_played_min + 1 >= 5`）严格每季前 4 轮停推；36 窗并行耗时 **{meta['train_sec']:.1f}s**。",
        "",
        "| 模型 | Dev 7档 LogLoss | Dev 1X2 LogLoss | Dev 7档 Brier | 26/27 7档 LogLoss | 26/27 1X2 LogLoss | 26/27 7档 Brier |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in prob_df.iterrows():
        lines.append(
            f"| {r['model']} | {r['dev_ll7']:.5f} | {r['dev_ll3']:.5f} | {r['dev_brier7']:.5f} | "
            f"{r['oos_ll7']:.5f} | {r['oos_ll3']:.5f} | {r['oos_brier7']:.5f} |"
        )

    lines += [
        "",
        "## 三、轨道 1：`ww` 外盘双平独立补充池（R5+，按 Dev 胜率≥60% 优先与 ROI 排序）",
        "",
        "| 返还率口径 | 盘口子池 | 门槛组合 | Dev 注 | Dev 周均 | Dev 胜率 | Dev 均赔 | Dev 实水PnL | Dev 日回撤 | Dev ROI | Dev 连黑 | 26/27 注 | 26/27 胜率 | 26/27 PnL |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if len(dd_df):
        dd_show = dd_df.sort_values(
            by=["dev_roi", "dev_hit"], ascending=[False, False]
        ).head(24)
        for _, r in dd_show.iterrows():
            lines.append(
                f"| {r['price']} | {r['pool']} | {r['rule']} | {int(r['dev_bets'])} | {r['dev_bpw']:.2f} | "
                f"{abl.fmt_pct(r['dev_hit'])} | {r['dev_odds']:.2f} | {r['dev_pnl']:+.2f} | {r['dev_dd']:.2f} | "
                f"{abl.fmt_pct(r['dev_roi'], True)} | {int(r['dev_ls'])} | {int(r['oos_bets'])} | "
                f"{abl.fmt_pct(r['oos_hit'])} | {r['oos_pnl']:+.2f} |"
            )

    lines += [
        "",
        "## 四、轨道 2 & 3：`ww` 外盘胜负 / 1X·X2 不败补充池（R5+，深盘避浅盘重叠+亚盘支配 vs 全盘对照）",
        "",
        "| 轨道 | 门槛组合 | Dev 注 | Dev 周均 | Dev 胜率 | Dev 均赔 | Dev 实水PnL | Dev 日回撤 | Dev ROI | Dev 连黑 | 26/27 注 | 26/27 胜率 | 26/27 PnL |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    if len(wdc_df):
        wdc_show = wdc_df.sort_values(
            by=["track", "dev_roi", "dev_hit"], ascending=[True, False, False]
        ).groupby("track", as_index=False).head(12)
        for _, r in wdc_show.iterrows():
            lines.append(
                f"| {r['track']} | {r['rule']} | {int(r['dev_bets'])} | {r['dev_bpw']:.2f} | "
                f"{abl.fmt_pct(r['dev_hit'])} | {r['dev_odds']:.2f} | {r['dev_pnl']:+.2f} | {r['dev_dd']:.2f} | "
                f"{abl.fmt_pct(r['dev_roi'], True)} | {int(r['dev_ls'])} | {int(r['oos_bets'])} | "
                f"{abl.fmt_pct(r['oos_hit'])} | {r['oos_pnl']:+.2f} |"
            )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[报告已生成] {REPORT_PATH}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-JC-V33-BIG5 底座升级与 ww 60%+ 补充池探索")
    parser.add_argument("--smoke", action="store_true", help="单窗烟雾测试")
    parser.add_argument("--eval-only", action="store_true", help="复用 OOF 仅重跑评估与扫表")
    args = parser.parse_args()

    abl.set_below_normal_priority()
    df, ww_cols = load_or_build_explore_base()

    # 1. 计算纯市场 AH+GL 泊松（用于定价）与升级版底座 Prior_V2（多庄+AH+GL+DC）
    lh_mkt, la_mkt = solve_ah_gl_lambdas(df)
    p7_ahgl = lambdas_to_7probs(lh_mkt, la_mkt, rho=0.0)
    p7_ahgl_dc = lambdas_to_7probs(lh_mkt, la_mkt, rho=-0.05)
    p7_cons, p_cons_1x2 = build_multi_1x2_consensus(df)

    prior_v2 = base.blend_log_probs([p7_ahgl_dc, p7_cons])
    prior_old = df[[f"prior_{j}" for j in range(7)]].to_numpy(dtype=float)

    df["Prior_1900"] = list(prior_old)
    df["Prior_AHGL"] = list(p7_ahgl)
    df["Prior_V2"] = list(prior_v2)

    dd_info = estimate_ww_double_draw_odds(df, lh_mkt, la_mkt)
    for c in dd_info.columns:
        df[c] = dd_info[c].to_numpy()
    cal_info = calibrate_dd_on_jc(df, dd_info)
    print(
        f"[双平校准] 主任对标={cal_info['n_cal']}场, MAE={cal_info['dd_mae']:.3f}, "
        f"Bias={cal_info['dd_bias']:+.3f} (浅盘={cal_info['dd_bias_shallow']:+.3f}, 深盘={cal_info['dd_bias_deep']:+.3f})",
        flush=True,
    )

    eval_mask = df["season_short"].isin((*base.DEV_SEASONS, base.REF_SEASON))
    windows = sorted(df.loc[eval_mask, "window"].unique().tolist())
    win_start = {w: int(pd.Timestamp(f"{w}-01", tz="UTC").value) for w in windows}
    win_indices = {w: df.index[df["window"] == w].to_numpy() for w in windows}
    if args.smoke:
        windows = [windows[-1]]

    model_names = ("V2_lin_l2_120", "V2_gbdt", "V2_ens_l2_120", "V2_ens_l2_060")
    train_sec = 0.0

    if args.eval_only and OOF_OUT_PATH.exists():
        oof_df = pd.read_parquet(OOF_OUT_PATH)
        ww_eval = df.merge(oof_df[["match_id", *model_names]], on="match_id", how="inner")
    else:
        payload = {
            "logp_v2": np.log(np.clip(prior_v2, 1e-12, 1.0)),
            "y": df["label7"].to_numpy(dtype=int),
            "ready_ns": df["ready_ns"].to_numpy(dtype=np.int64),
            "ko_ns": df["ko_ns"].to_numpy(dtype=np.int64),
            "rel_round": df["rel_round"].to_numpy(dtype=float),
            "win_start": win_start,
            "win_indices": win_indices,
            "X": df[ww_cols].to_numpy(dtype=np.float32),
        }
        oof_store = {m: np.full((len(df), 7), np.nan, dtype=float) for m in model_names}
        t_tr = time.time()
        if args.smoke:
            abl.init_worker(payload)
            wid, va_idx, preds, sec = solve_v2_window(windows[0])
            for m, arr in preds.items():
                oof_store[m][va_idx] = arr
            print(f"[单窗烟雾完成] {wid}: n={len(va_idx)}, 耗时={sec:.2f}s", flush=True)
            for m in ("Prior_1900", "Prior_AHGL", "Prior_V2", *model_names):
                arr = df[m].to_numpy() if m in df.columns else list(oof_store[m])
                met = base.eval_prob_metrics(np.stack(arr)[va_idx], df["gd"].to_numpy()[va_idx])
                print(f"  {m:15s}: LL7={met['ll7']:.5f} LL3={met['ll3']:.5f}", flush=True)
            return

        done = 0
        ordered = sorted(windows, key=lambda w: int((df["ready_ns"].to_numpy() < win_start[w]).sum()), reverse=True)
        print(f"[开始并行训练] {len(windows)} 个月窗, {base.MAX_WORKERS} 进程...", flush=True)
        with ProcessPoolExecutor(max_workers=base.MAX_WORKERS, initializer=abl.init_worker, initargs=(payload,)) as ex:
            futs = {ex.submit(solve_v2_window, w): w for w in ordered}
            for fut in as_completed(futs):
                wid, va_idx, preds, sec = fut.result()
                for m, arr in preds.items():
                    oof_store[m][va_idx] = arr
                done += 1
                if done % 6 == 0 or done == len(windows):
                    el = time.time() - t_tr
                    eta = el / done * (len(windows) - done)
                    print(f"[{done}/{len(windows)}] {wid} ({sec:.1f}s) | 累计 {el:.1f}s | 剩余 {eta:.1f}s", flush=True)
        train_sec = time.time() - t_tr
        for m in model_names:
            df[m] = list(oof_store[m])
        has_oof = np.isfinite(oof_store["V2_ens_l2_120"]).all(axis=1)
        ww_eval = df.loc[has_oof & eval_mask].copy().reset_index(drop=True)
        ww_eval[["match_id", *model_names]].to_parquet(OOF_OUT_PATH, index=False)

    # 对齐共同五大核查概率精度
    v31 = pd.read_parquet(base.V31_OOF_PATH)
    v31["main_fixture_id"] = v31["main_fixture_id"].astype(np.int64)
    jc = v31.merge(ww_eval, left_on="main_fixture_id", right_on="match_id", how="inner")
    jc["v31_M2_ww"] = jc["M2_ww"]

    prob_rows = []
    for mcol in ("Prior_1900", "Prior_AHGL", "Prior_V2", "v31_M2_ww", *model_names):
        p7 = np.stack(jc[mcol].to_numpy())
        d_m = base.eval_prob_metrics(p7[jc["season_short"].isin(base.DEV_SEASONS).to_numpy()],
                                     jc.loc[jc["season_short"].isin(base.DEV_SEASONS), "gd"].to_numpy())
        o_m = base.eval_prob_metrics(p7[jc["season_short"].eq(base.REF_SEASON).to_numpy()],
                                     jc.loc[jc["season_short"].eq(base.REF_SEASON), "gd"].to_numpy())
        prob_rows.append({
            "model": mcol,
            "dev_ll7": d_m["ll7"], "dev_ll3": d_m["ll3"], "dev_brier7": d_m["brier7"],
            "oos_ll7": o_m["ll7"], "oos_ll3": o_m["ll3"], "oos_brier7": o_m["brier7"],
        })
    prob_df = pd.DataFrame(prob_rows).sort_values("dev_ll7").reset_index(drop=True)

    # R5+ 真实前 4 轮保护下的 ww 补充池三轨扫描
    ww_r5 = abl.apply_round_guard(ww_eval, 5)
    bjt_all = pd.to_datetime(ww_eval["kickoff_utc"], utc=True) + pd.Timedelta(hours=8)
    sdate_all = bjt_all - pd.Timedelta(hours=12)
    iso_ww = sdate_all.dt.isocalendar()
    ww_week = iso_ww.year.astype(str) + "-" + iso_ww.week.astype(str).str.zfill(2)
    weeks_map = {
        "Dev": int(ww_week[ww_eval["season_short"].isin(base.DEV_SEASONS)].nunique()),
        base.REF_SEASON: int(ww_week[ww_eval["season_short"].eq(base.REF_SEASON)].nunique()),
    }
    for s in base.DEV_SEASONS:
        weeks_map[s] = int(ww_week[ww_eval["season_short"].eq(s)].nunique())

    # 选 Dev 7 档最优集成模型做主力扫描（同时扫描 V2_lin_l2_120 与 V2_ens_l2_120）
    dd_rows, wdc_rows = [], []
    for mc in ("V2_ens_l2_120", "V2_lin_l2_120"):
        for r in scan_ww_double_draw(ww_r5, mc, p_cons_1x2, weeks_map):
            r["model"] = mc
            dd_rows.append(r)
        for r in scan_ww_win_and_dc(ww_r5, mc, weeks_map):
            r["model"] = mc
            wdc_rows.append(r)

    dd_df = pd.DataFrame(dd_rows)
    wdc_df = pd.DataFrame(wdc_rows)
    # 报告展示以 V2_ens_l2_120 为主（若线性更优则在摘要提示）
    dd_main = dd_df[dd_df["model"] == "V2_ens_l2_120"] if len(dd_df) else dd_df
    wdc_main = wdc_df[wdc_df["model"] == "V2_ens_l2_120"] if len(wdc_df) else wdc_df
    write_explore_report(prob_df, cal_info, dd_main, wdc_main, {"train_sec": train_sec})

    # 输出简明控制台汇总方便直接核对最佳结果
    if len(dd_df):
        hit60 = dd_df[dd_df["dev_hit"] >= 0.60].sort_values("dev_roi", ascending=False).head(5)
        print("\n[双平 Dev>=60% Top5]:", flush=True)
        print(hit60[["model", "price", "pool", "rule", "dev_bets", "dev_hit", "dev_odds", "dev_pnl", "dev_roi", "oos_bets", "oos_hit", "oos_pnl"]].to_string(index=False))
    if len(wdc_df):
        hit60_w = wdc_df[wdc_df["dev_hit"] >= 0.60].sort_values("dev_roi", ascending=False).head(5)
        print("\n[胜负/不败 Dev>=60% Top5]:", flush=True)
        print(hit60_w[["model", "track", "rule", "dev_bets", "dev_hit", "dev_odds", "dev_pnl", "dev_roi", "oos_bets", "oos_hit", "oos_pnl"]].to_string(index=False))


if __name__ == "__main__":
    main()

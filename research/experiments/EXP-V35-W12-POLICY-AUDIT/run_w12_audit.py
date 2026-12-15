"""EXP-V35-W12-POLICY-AUDIT：W1 + W2 联合模型与专属策略适配零重训终审。

严格遵守 V3.5 评估与实验契约：
- 零主模型重训、零生产数据库写入、零生产代码与配置修改；
- 全程单线程 BLAS + Windows BelowNormal 优先级，不干扰后台 5Dollar / 德转补库；
- 唯一选单逻辑 100% 复用 `model.core.selector` 与 `model.policy.auto_adapt`，不建平行选单副本；
- 明确区分：数据资格门禁 -> 同刻(19:00)纯模型独立增量检验 -> 跨时刻(19:00 vs 终盘)移盘归因 ->
  分数尺度/协方差/zpen/旧阈值不适配专项 -> 同预算嵌套前向专武适配与 LOO 拆账 -> 26/27 仅冻结后一次只读报告。
"""
from __future__ import annotations

import os

for _env_k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parents[2]
JC_DIR = ROOT / "research" / "experiments" / "EXP-JC-V33-BIG5"
ABL_DIR = ROOT / "research" / "experiments" / "EXP-ADDON-ABLATION-TIME-TM"
DENOISE_DIR = ROOT / "research" / "experiments" / "EXP-V34-ADDON-DENOISE"

for _p in (ROOT, ROOT / "code", ROOT / "scripts", JC_DIR, ABL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_jc_v33_big5 as jc_base  # noqa: E402
import run_jc_v33_ww_explore as jc_exp  # noqa: E402
from model.configs import V34_EARLY_CLEAN, V34_LIVE_CLEAN  # noqa: E402
from model.core.postprocess import apply_zpen  # noqa: E402
from model.core.raw_oof_store import (  # noqa: E402
    RawOOFStore,
    combine_spec_component_scores,
    combine_view_family_duals,
    compute_ref_scales_from_duals,
)
from model.core.selector import (  # noqa: E402
    DEV_SEASONS,
    REFERENCE_SEASON,
    SelectorPolicy,
    bet_keys,
    filter_eligible_candidates,
    select_official_variants,
)
from model.pipelines.predict_daily import _is_derived_corner_mask  # noqa: E402
from model.policy.auto_adapt import (  # noqa: E402
    PolicyCandidate,
    _choose_inner_policy,
    run_nested_policy_adapt,
    summarize_picks_dual_ledger,
)
from scripts import eval_benchmark as eb  # noqa: E402

# ---------------- 固定输入与预注册常量 ----------------
BASE_CACHE_PATH = JC_DIR / "big5_jc_base_cache.parquet"
ODDS_CACHE_PATH = JC_DIR / "ww_explore_odds_cache.parquet"
DENOISE_OOF_PATH = DENOISE_DIR / "denoise_oof.parquet"
OUT_JSON = EXP_DIR / "summary.json"
OUT_REPORT = EXP_DIR / "report.md"

SEED = 42
N_PERM_FAST = 200
N_PERM_DEEP = 1999
N_BOOT = 1000

# 预注册净胜球截尾桶映射：索引 0..6 严格对应 gd.clip(-3, 3) + 3
GD_GRID = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float64)
CLOSE_INDICES = (2, 3, 4)      # 显式正索引：gd in {-1, 0, +1}
BLOWOUT_INDICES = (0, 1, 5, 6) # 显式正索引：|gd| >= 2

# 预注册玩法池定义
W1_SINGLE_CORNERS = ("home_corner_ft", "away_corner_ft", "home_corner_h1", "away_corner_h1")
W1_HCAP_CORNERS = ("corner_asian", "corner_asian_half")
W1_TARGET_MARKETS = W1_SINGLE_CORNERS + W1_HCAP_CORNERS
W2_PRIMARY_MARKETS = ("card_line",)
W2_ALL_CARD_TOTALS = ("card_line", "card_line_h1")

# 预注册阶段一固定标准化融合强度（不看验证集调参）
ALPHA_W1_STAGE1 = 0.25
BETA_W2_STAGE1 = 0.25
# 预注册阶段二等预算策略网格（在看结果前锁死）
EARLY_THRESHOLD_GRID = (1.75, 1.80, 1.85, 1.90, 1.95)
EARLY_ZPEN_GRID = (0.00, 0.15, 0.30)
EARLY_WEIGHT_GRID = (0.15, 0.25, 0.40)

PRE_REGISTERED_ARMS = ("A1", "A2", "A3", "B1", "B2", "B3")
ALL_ARMS = ("A0", "A1", "A2", "A3", "B1", "B2", "B3", "C0", "P0")


def _set_below_normal_priority() -> None:
    """Windows 下将进程设为 BelowNormal，不干扰后台补库。"""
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


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info() -> dict[str, str]:
    def _run(cmd: list[str]) -> str:
        res = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, check=False)
        return res.stdout.strip()

    return {
        "branch": _run(["git", "branch", "--show-current"]),
        "sha": _run(["git", "rev-parse", "HEAD"]),
        "short_sha": _run(["git", "rev-parse", "--short", "HEAD"]),
        "status_short": _run(["git", "status", "--short"]),
    }


def _replay_oof_with_weights(
    oof_dir: Path,
    arm_name: str,
    dataset_path: Path,
    *,
    family_weights: Mapping[str, float],
    default_zpen: float,
    track_label: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """逐窗读取 36 窗双 seed RawOOFStore，输出裸分与单位 zpen 扣分，并做 <=1e-12 A/A 硬校验。"""
    store = RawOOFStore(oof_dir)
    windows = sorted(store.list_windows(arm_name))
    if len(windows) != 36:
        raise ValueError(f"{track_label} 要求 36 窗，实际找到 {len(windows)} 窗")

    fw = {str(k): float(v) for k, v in family_weights.items()}
    frames: list[pd.DataFrame] = []
    max_aa_err = 0.0
    window_meta_list: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for idx_w, window_id in enumerate(windows, 1):
        stored = store.load_window_raw(arm_name, window_id)
        metadata, valid, cal = stored["metadata"], stored["valid_raw"], stored["cal_tail_raw"]
        valid = valid.reset_index(drop=True)
        cal = cal.reset_index(drop=True)

        raw_parts: list[tuple[float, np.ndarray]] = []
        pen_parts: list[tuple[float, np.ndarray]] = []
        cal_raw_parts: list[tuple[float, np.ndarray]] = []
        for c_idx, comp in enumerate(metadata["components"]):
            views = list(comp["views"])
            cw = float(comp["weight"])
            va_duals = {
                (v, fam): valid[f"comp__{c_idx}__{v}__{fam}"].to_numpy(dtype=np.float64)
                for v in views for fam in fw
            }
            cal_duals = {
                (v, fam): cal[f"comp__{c_idx}__{v}__{fam}"].to_numpy(dtype=np.float64)
                for v in views for fam in fw
            }
            scales = compute_ref_scales_from_duals(
                cal, cal_duals, views, fw, cal_rounds=metadata.get("cal_rounds")
            )
            bundle = combine_view_family_duals(
                valid, va_duals, views, fw, scales, zpen_gamma=1.0, mkt_zcal=False, return_bundle=True
            )
            cal_bundle = combine_view_family_duals(
                cal, cal_duals, views, fw, scales, zpen_gamma=0.0, mkt_zcal=False, return_bundle=True
            )
            raw_parts.append((cw, bundle["score_raw_odd"]))
            pen_parts.append((cw, bundle["peer_conflict_penalty"]))
            cal_raw_parts.append((cw, cal_bundle["score_raw_odd"]))

        raw = combine_spec_component_scores(raw_parts)
        unit_pen = combine_spec_component_scores(pen_parts)
        ref_direct = store._replay_frame(
            valid, cal, metadata, family_weights=fw, views=None, families=None,
            zpen_gamma=float(default_zpen), mkt_zcal=False, component_weights=None,
        )
        err = float(np.max(np.abs((raw - float(default_zpen) * unit_pen) - ref_direct))) if len(valid) else 0.0
        max_aa_err = max(max_aa_err, err)
        if err > 1e-12:
            raise AssertionError(f"{track_label} {window_id} A/A 校验失败：{err:.3e}")

        frame = valid.loc[:, [c for c in valid.columns if not c.startswith("comp__")]].copy()
        frame["match_id"] = pd.to_numeric(frame["match_id"], errors="raise").astype(np.int64)
        frame["score_raw_odd"] = raw
        frame["unit_zpen"] = unit_pen
        frame["score_zpen_000"] = raw
        frame["score_zpen_015"] = raw - 0.15 * unit_pen
        frame["score_zpen_030"] = raw - 0.30 * unit_pen
        frame["window_id"] = window_id
        kickoff = pd.to_datetime(frame["kickoff_utc"], utc=True, format="mixed")
        sale_day = (kickoff.dt.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).dt.normalize()
        frame["sales_day"] = sale_day.dt.strftime("%Y-%m-%d")
        iso_w = sale_day.dt.isocalendar()
        frame["sales_week"] = iso_w["year"].astype(str) + "-W" + iso_w["week"].astype(str).str.zfill(2)
        frames.append(frame)

        window_meta_list.append({
            "window_id": window_id,
            "n_valid_rows": int(len(valid)),
            "n_valid_matches": int(frame["match_id"].nunique()),
            "n_cal_rows": int(len(cal)),
            "data_snapshot_sha": str(metadata.get("data_snapshot_sha", "")),
            "protocol_sha": str(metadata.get("protocol_sha", "")),
        })

    oof = pd.concat(frames, ignore_index=True)

    # 补充赛前数据集的稳定元信息（round_no / league / price_origin / is_star / pool_tag / mcat / kind / is_half）
    import pyarrow.parquet as pq

    want_cols = [
        "match_id", "team_played_min", "league", "market_key", "side_tag", "line",
        "price_origin", "is_star", "pool_tag", "mcat", "kind", "is_half", "market",
        "opp_hk_odds", "y_unb", "y_win", "y_push",
    ]
    avail = set(pq.ParquetFile(dataset_path).schema_arrow.names)
    ds = pd.read_parquet(dataset_path, columns=[c for c in want_cols if c in avail], use_threads=False)
    ds["match_id"] = pd.to_numeric(ds["match_id"], errors="raise").astype(np.int64)

    ds_match_meta = ds.groupby("match_id", sort=False).agg(
        team_played_min=("team_played_min", "first"),
        league=("league", "first"),
    ).reset_index()
    oof = oof.merge(ds_match_meta, on="match_id", how="left", validate="many_to_one")
    oof["round_no"] = pd.to_numeric(oof["team_played_min"], errors="coerce") + 1

    # 补充行级缺列（如 opp_hk_odds / price_origin / is_star）
    row_extra_cols = [c for c in ("price_origin", "is_star", "pool_tag", "mcat", "kind", "is_half", "market", "opp_hk_odds", "y_unb", "y_win", "y_push") if c in ds.columns and c not in oof.columns]
    if row_extra_cols:
        join_keys = ["match_id", "market_key", "side_tag", "line"]
        ds_row = ds.drop_duplicates(subset=join_keys, keep="first")[join_keys + row_extra_cols]
        oof = oof.merge(ds_row, on=join_keys, how="left", validate="many_to_one")

    info = {
        "track": track_label,
        "arm_name": arm_name,
        "oof_dir": str(oof_dir.relative_to(ROOT)),
        "dataset_path": str(dataset_path.relative_to(ROOT)),
        "windows_count": len(windows),
        "windows": windows,
        "max_aa_err": max_aa_err,
        "total_rows": int(len(oof)),
        "unique_matches": int(oof["match_id"].nunique()),
        "replay_sec": round(time.perf_counter() - t0, 2),
        "data_snapshot_sha": window_meta_list[0]["data_snapshot_sha"] if window_meta_list else "",
        "protocol_sha": window_meta_list[0]["protocol_sha"] if window_meta_list else "",
    }
    return oof, info


def _load_ww_jc_and_prior() -> tuple[pd.DataFrame, dict[str, Any]]:
    """加载 19:00 WW/JC 55 列 7 档 OOF 并严格因果复原同刻 Prior_V2。"""
    t0 = time.perf_counter()
    base_df = pd.read_parquet(BASE_CACHE_PATH)
    odds_df = pd.read_parquet(ODDS_CACHE_PATH)
    denoise_df = pd.read_parquet(DENOISE_OOF_PATH)

    base_df["match_id"] = pd.to_numeric(base_df["match_id"], errors="raise").astype(np.int64)
    odds_df["match_id"] = pd.to_numeric(odds_df["match_id"], errors="raise").astype(np.int64)
    denoise_df["match_id"] = pd.to_numeric(denoise_df["match_id"], errors="raise").astype(np.int64)

    if not base_df["match_id"].is_unique or not odds_df["match_id"].is_unique or not denoise_df["match_id"].is_unique:
        raise ValueError("缓存表存在重复 match_id")

    odds_aligned = odds_df.set_index("match_id").reindex(base_df["match_id"])
    for col in ("pin_1900_h", "pin_1900_d", "pin_1900_a", "crn_1900_h", "crn_1900_d", "crn_1900_a", "gl_opp_hk_odds"):
        base_df[col] = odds_aligned[col].to_numpy()

    # 同源补全 gl_opp_hk_odds 并用严格 19:00 报价复原 Prior_V2（零终盘/未来信息）
    gl_opp = jc_exp.load_gl_opp_hk_odds()
    base_df["gl_opp_hk_odds"] = base_df["match_id"].map(gl_opp.set_index("match_id")["gl_opp_hk_odds"])
    lh_mkt, la_mkt = jc_exp.solve_ah_gl_lambdas(base_df)
    p7_ahgl_dc = jc_exp.lambdas_to_7probs(lh_mkt, la_mkt, rho=-0.05)
    p7_cons, _ = jc_exp.build_multi_1x2_consensus(base_df)
    prior_v2 = jc_base.blend_log_probs([p7_ahgl_dc, p7_cons])

    denoise_aligned = denoise_df.set_index("match_id").reindex(base_df["match_id"])
    p7_ww = np.stack([np.asarray(v, dtype=np.float64) for v in denoise_aligned["F1_no_dead_xbm4__ens"].to_numpy()])
    p7_jc = np.stack([np.asarray(v, dtype=np.float64) for v in denoise_aligned["F1_no_dead_xbm4__lin_avg"].to_numpy()])

    # 校验 7 档截尾桶编码、概率和、NaN、时点合法性
    label7_check = np.clip(base_df["gd"].to_numpy(dtype=int), -3, 3) + 3
    label7_exact = bool(np.array_equal(label7_check, base_df["label7"].to_numpy(dtype=int)))
    gd_tail_neg_gt3 = int((base_df["gd"].to_numpy(dtype=int) < -3).sum())
    gd_tail_pos_gt3 = int((base_df["gd"].to_numpy(dtype=int) > 3).sum())

    ww_finite = np.isfinite(p7_ww).all(axis=1)
    jc_finite = np.isfinite(p7_jc).all(axis=1)
    prior_finite = np.isfinite(prior_v2).all(axis=1)

    ww_sum_max_err = float(np.max(np.abs(p7_ww[ww_finite].sum(axis=1) - 1.0))) if ww_finite.any() else np.nan
    jc_sum_max_err = float(np.max(np.abs(p7_jc[jc_finite].sum(axis=1) - 1.0))) if jc_finite.any() else np.nan
    prior_sum_max_err = float(np.max(np.abs(prior_v2[prior_finite].sum(axis=1) - 1.0))) if prior_finite.any() else np.nan

    cutoff_utc = pd.to_datetime(base_df["cutoff_1900_utc"], utc=True, format="mixed")
    ko_utc = pd.to_datetime(base_df["kickoff_utc"], utc=True, format="mixed")
    cutoff_before_ko = bool((cutoff_utc < ko_utc).all())
    ready_after_ko = bool((base_df["ready_ns"].to_numpy(dtype=np.int64) > base_df["ko_ns"].to_numpy(dtype=np.int64)).all())
    min_ready_delay_min = float(np.min(base_df["ready_ns"].to_numpy(dtype=np.int64) - base_df["ko_ns"].to_numpy(dtype=np.int64)) / 60e9)

    # 计算截尾期望净胜球、close、blowout、balance 及相对同刻 Prior_V2 残差
    mu_prior = prior_v2 @ GD_GRID
    mu_ww = p7_ww @ GD_GRID
    mu_jc = p7_jc @ GD_GRID

    close_prior = prior_v2[:, CLOSE_INDICES].sum(axis=1)
    close_ww = p7_ww[:, CLOSE_INDICES].sum(axis=1)
    close_jc = p7_jc[:, CLOSE_INDICES].sum(axis=1)

    blowout_prior = prior_v2[:, BLOWOUT_INDICES].sum(axis=1)
    blowout_ww = p7_ww[:, BLOWOUT_INDICES].sum(axis=1)
    blowout_jc = p7_jc[:, BLOWOUT_INDICES].sum(axis=1)

    # 校验 close + blowout == 1（互补数核查）
    comp_err_ww = float(np.max(np.abs((close_ww[ww_finite] + blowout_ww[ww_finite]) - 1.0)))
    comp_err_prior = float(np.max(np.abs((close_prior[prior_finite] + blowout_prior[prior_finite]) - 1.0)))

    # 预注册辅助诊断 balance = 1 - |P(home) - P(away)|（显式正索引：home=4..6, away=0..2）
    bal_prior = 1.0 - np.abs(prior_v2[:, 4:].sum(axis=1) - prior_v2[:, :3].sum(axis=1))
    bal_ww = 1.0 - np.abs(p7_ww[:, 4:].sum(axis=1) - p7_ww[:, :3].sum(axis=1))
    bal_jc = 1.0 - np.abs(p7_jc[:, 4:].sum(axis=1) - p7_jc[:, :3].sum(axis=1))

    ah_line_1900 = pd.to_numeric(base_df["line"], errors="coerce").to_numpy(dtype=np.float64)
    # 盘口方向校验：主让时 ah_line_1900 < 0，故市场隐含净胜球方向为 -ah_line_1900
    valid_ah = prior_finite & np.isfinite(ah_line_1900)
    corr_mu_prior_neg_ah = float(pearsonr(mu_prior[valid_ah], -ah_line_1900[valid_ah]).statistic)

    out = pd.DataFrame({
        "match_id": base_df["match_id"].to_numpy(dtype=np.int64),
        "season_short": base_df["season_short"].astype(str),
        "jc_window": base_df["window"].astype(str),
        "cutoff_1900_utc": cutoff_utc,
        "ko_ns": base_df["ko_ns"].to_numpy(dtype=np.int64),
        "ready_ns": base_df["ready_ns"].to_numpy(dtype=np.int64),
        "ah_line_1900_home": ah_line_1900,
        "gd_actual": base_df["gd"].to_numpy(dtype=float),
        "ww_valid": ww_finite & prior_finite,
        "jc_valid": jc_finite & prior_finite,
        "mu_prior": mu_prior,
        "mu_ww": mu_ww,
        "mu_jc": mu_jc,
        "ww_w1": mu_ww - mu_prior,
        "jc_w1": mu_jc - mu_prior,
        "ww_w1_ah_aux": mu_ww + ah_line_1900,
        "jc_w1_ah_aux": mu_jc + ah_line_1900,
        "close_prior": close_prior,
        "close_ww": close_ww,
        "close_jc": close_jc,
        "ww_w2": close_ww - close_prior,
        "jc_w2": close_jc - close_prior,
        "ww_balance": bal_ww - bal_prior,
        "jc_balance": bal_jc - bal_prior,
    })

    # 各季有效率明细
    by_season = {}
    for s, g in out.groupby("season_short", sort=True):
        by_season[str(s)] = {
            "total_matches": int(len(g)),
            "ww_valid": int(g["ww_valid"].sum()),
            "jc_valid": int(g["jc_valid"].sum()),
            "ww_nan": int((~g["ww_valid"]).sum()),
        }

    qual = {
        "base_cache_rows": int(len(base_df)),
        "denoise_oof_rows": int(len(denoise_df)),
        "match_id_dtype": str(out["match_id"].dtype),
        "match_id_unique": True,
        "label7_encoding_exact_clip_m3_p3": label7_exact,
        "truncated_tail_matches_lt_neg3": gd_tail_neg_gt3,
        "truncated_tail_matches_gt_pos3": gd_tail_pos_gt3,
        "truncated_tail_note": "索引0(gd<=-3)与索引6(gd>=+3)均为截尾桶，mu_model/mu_prior为截尾净胜球期望，非无界期望",
        "ww_prob_sum_max_err": ww_sum_max_err,
        "jc_prob_sum_max_err": jc_sum_max_err,
        "prior_v2_prob_sum_max_err": prior_sum_max_err,
        "close_plus_blowout_err_ww": comp_err_ww,
        "close_plus_blowout_err_prior": comp_err_prior,
        "cutoff_1900_strictly_before_ko": cutoff_before_ko,
        "ready_ns_strictly_after_ko": ready_after_ko,
        "min_ready_delay_minutes": round(min_ready_delay_min, 1),
        "corr_mu_prior_vs_neg_ah_line_1900": round(corr_mu_prior_neg_ah, 6),
        "ah_line_sign_convention": "主让为负(ah_line_home<0)，故市场隐含净胜球方向为 -ah_line_home，辅助残差为 mu_model + ah_line_home",
        "by_season_coverage": by_season,
        "missing_reason_22_23": "22/23 为 36 窗 OOF 暖机训练集，非验证窗，故 denoise_oof 合法留空为 NaN",
        "load_sec": round(time.perf_counter() - t0, 2),
    }
    return out, qual


def _map_directional_signals(frame: pd.DataFrame) -> pd.DataFrame:
    """将 fixture 级 W1 / W2 严格反对称映射到行级目标玩法。"""
    out = frame.copy()
    mk = out["market_key"].astype(str)
    side = out["side_tag"].astype(str)

    # W1 方向符号（严格反对称）：主队角大 / 客队角小 / 主队让角 为 +1，反面为 -1
    w1_sign = np.zeros(len(out), dtype=np.float64)
    is_home_c = mk.isin(("home_corner_ft", "home_corner_h1"))
    is_away_c = mk.isin(("away_corner_ft", "away_corner_h1"))
    is_hcap_c = mk.isin(W1_HCAP_CORNERS)
    is_over = side.isin(("over", "大"))
    is_under = side.isin(("under", "小"))
    is_home = side.isin(("home", "主"))
    is_away = side.isin(("away", "客"))

    w1_sign[is_home_c & is_over] = 1.0
    w1_sign[is_home_c & is_under] = -1.0
    w1_sign[is_away_c & is_under] = 1.0
    w1_sign[is_away_c & is_over] = -1.0
    w1_sign[is_hcap_c & is_home] = 1.0
    w1_sign[is_hcap_c & is_away] = -1.0

    # W2 方向符号（严格反对称）：全场大小牌 card_line 大球侧 +1 / 小球侧 -1
    w2_sign = np.zeros(len(out), dtype=np.float64)
    is_card_line = mk.isin(W2_PRIMARY_MARKETS)
    w2_sign[is_card_line & is_over] = 1.0
    w2_sign[is_card_line & is_under] = -1.0

    # 诊断用：半场大小牌与全大小牌
    w2_all_sign = np.zeros(len(out), dtype=np.float64)
    is_card_tot = mk.isin(W2_ALL_CARD_TOTALS)
    w2_all_sign[is_card_tot & is_over] = 1.0
    w2_all_sign[is_card_tot & is_under] = -1.0

    out["w1_dir_sign"] = w1_sign
    out["w2_dir_sign"] = w2_sign
    out["w2_all_dir_sign"] = w2_all_sign

    for prefix in ("ww", "jc"):
        w1_val = pd.to_numeric(out[f"{prefix}_w1"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        w2_val = pd.to_numeric(out[f"{prefix}_w2"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        bal_val = pd.to_numeric(out[f"{prefix}_balance"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        w1_ah_val = pd.to_numeric(out[f"{prefix}_w1_ah_aux"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)

        out[f"sig_{prefix}_w1"] = w1_val * w1_sign
        out[f"sig_{prefix}_w1_ah_aux"] = w1_ah_val * w1_sign
        out[f"sig_{prefix}_w2"] = w2_val * w2_sign
        out[f"sig_{prefix}_w2_all"] = w2_val * w2_all_sign
        out[f"sig_{prefix}_bal_w2"] = bal_val * w2_sign

    # 校验正反面反对称性：同一 (match_id, market_key, line) 两边之和应为 0
    for col in ("sig_ww_w1", "sig_ww_w2", "sig_jc_w1", "sig_jc_w2"):
        pair_sums = out.groupby(["match_id", "market_key", "line"], sort=False)[col].agg(["count", "sum"])
        paired = pair_sums.loc[pair_sums["count"].eq(2), "sum"]
        max_asym = float(paired.abs().max()) if len(paired) else 0.0
        if max_asym > 1e-12:
            raise AssertionError(f"信号 {col} 反对称性校验失败：max_asym={max_asym:.3e}")
    return out


def _apply_causal_fusion_and_scales(
    frame: pd.DataFrame,
    *,
    alpha: float = ALPHA_W1_STAGE1,
    beta: float = BETA_W2_STAGE1,
    seed: int = SEED,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """严格按月度前向窗口构造标准化融合分数（零验证窗泄漏）并产出 C0 因果协方差标尺重校准与 P0 安慰剂。"""
    out = frame.copy()
    windows = sorted(out["window_id"].astype(str).unique().tolist())

    # 为每个臂预分配原始融合分（不含 zpen）与历史协方差标尺缩放后分数（C0）
    score_cols = [
        "raw_A0", "raw_A1", "raw_A2", "raw_A3",
        "raw_B1", "raw_B2", "raw_B3", "raw_C0", "raw_P0",
        "raw_A3_naive_var",
    ]
    for col in score_cols:
        out[col] = out["score_raw_odd"].to_numpy(dtype=np.float64).copy()

    # 构造单个固定 P0（比赛级同层随机置换 WW-W1/W2）
    rng = np.random.default_rng(seed)
    p0_w1 = np.zeros(len(out), dtype=np.float64)
    p0_w2 = np.zeros(len(out), dtype=np.float64)
    match_df = out[["match_id", "season", "league", "ww_w1", "ww_w2"]].drop_duplicates("match_id").copy()
    perm_w1_map: dict[int, float] = {}
    perm_w2_map: dict[int, float] = {}
    for _, grp in match_df.groupby(["season", "league"], sort=False):
        mids = grp["match_id"].to_numpy(dtype=np.int64)
        perm_idx = rng.permutation(len(mids))
        w1s = grp["ww_w1"].fillna(0.0).to_numpy(dtype=np.float64)[perm_idx]
        w2s = grp["ww_w2"].fillna(0.0).to_numpy(dtype=np.float64)[perm_idx]
        for m, v1, v2 in zip(mids, w1s, w2s):
            perm_w1_map[int(m)] = float(v1)
            perm_w2_map[int(m)] = float(v2)
    mids_all = out["match_id"].to_numpy(dtype=np.int64)
    p0_w1 = np.array([perm_w1_map.get(int(m), 0.0) for m in mids_all], dtype=np.float64) * out["w1_dir_sign"].to_numpy(dtype=np.float64)
    p0_w2 = np.array([perm_w2_map.get(int(m), 0.0) for m in mids_all], dtype=np.float64) * out["w2_dir_sign"].to_numpy(dtype=np.float64)
    out["sig_p0_w1"] = p0_w1
    out["sig_p0_w2"] = p0_w2

    # 逐窗严格因果计算标准化因子（仅使用严格更早的窗口 w' < w；第 0 窗 2023-08 为 R1-R4，合法冷启动回退 A0）
    # 同时也把每个窗口的协方差和真实缩放比记录下来供 §8 报告
    base_s = out["score_raw_odd"].to_numpy(dtype=np.float64)
    mk_arr = out["market_key"].astype(str).to_numpy()
    w1_mask_all = np.isin(mk_arr, W1_TARGET_MARKETS)
    w2_mask_all = np.isin(mk_arr, W2_PRIMARY_MARKETS)
    win_arr = out["window_id"].astype(str).to_numpy()

    scale_diag: list[dict[str, Any]] = []
    # 同时记录标准化后的 z_w1 / z_w2 供后续不同融合强度测试（不改信号本身）
    for col in ("z_ww_w1", "z_ww_w2", "z_jc_w1", "z_jc_w2", "z_p0_w1", "z_p0_w2"):
        out[col] = 0.0

    for w_idx, wid in enumerate(windows):
        cur_m = win_arr == wid
        past_m = np.isin(win_arr, windows[:w_idx]) if w_idx > 0 else np.zeros(len(out), dtype=bool)
        if not past_m.any():
            # 第 0 窗（2023-08）无更早 OOF 历史，严格保持 A0（零泄漏，且该月几乎全是 R1-R4 不进 R5+ 评估池）
            scale_diag.append({"window_id": wid, "past_rows": 0, "fallback_a0": True})
            continue

        # 仅在过去窗口对应的目标玩法行上计算信号标准差与 (score_base, z_sig) 协方差
        past_w1 = past_m & w1_mask_all & out["ww_valid"].fillna(False).to_numpy(dtype=bool)
        past_w2 = past_m & w2_mask_all & out["ww_valid"].fillna(False).to_numpy(dtype=bool)

        def _fit_hist_stats(sig_col: str, pmask: np.ndarray, weight: float) -> tuple[float, float, float, float]:
            if pmask.sum() < 20:
                return 0.0, 1.0, 0.0, 1.0
            s_p = base_s[pmask]
            x_p = out[sig_col].to_numpy(dtype=np.float64)[pmask]
            sd_x = float(np.std(x_p))
            sd_s = float(np.std(s_p))
            if sd_x < 1e-9 or sd_s < 1e-9:
                return 0.0, 1.0, 0.0, 1.0
            z_p = x_p / sd_x * sd_s  # 与目标池原分同量纲（sd_z == sd_s）
            cov_sz = float(np.cov(s_p, z_p, ddof=0)[0, 1])
            corr_sz = float(cov_sz / (sd_s * sd_s))
            var_new = sd_s * sd_s + (weight * sd_s) ** 2 + 2.0 * weight * cov_sz
            scale_exact = float(sd_s / np.sqrt(max(var_new, 1e-12)))
            return sd_x, sd_s, corr_sz, scale_exact

        ww_sd1, s_sd1, corr_s_ww1, sc_ww1 = _fit_hist_stats("sig_ww_w1", past_w1, alpha)
        ww_sd2, s_sd2, corr_s_ww2, sc_ww2 = _fit_hist_stats("sig_ww_w2", past_w2, beta)
        jc_sd1, _, corr_s_jc1, sc_jc1 = _fit_hist_stats("sig_jc_w1", past_w1, alpha)
        jc_sd2, _, corr_s_jc2, sc_jc2 = _fit_hist_stats("sig_jc_w2", past_w2, beta)
        p0_sd1, _, _, sc_p01 = _fit_hist_stats("sig_p0_w1", past_w1, alpha)
        p0_sd2, _, _, sc_p02 = _fit_hist_stats("sig_p0_w2", past_w2, beta)

        # 应用到当前窗（若单场缺 denoise_oof，默认信号为 0 自动回退 A0）
        cur_w1 = cur_m & w1_mask_all
        cur_w2 = cur_m & w2_mask_all

        def _norm_apply(sig_col: str, sd_x: float, sd_s: float, mask: np.ndarray) -> np.ndarray:
            if sd_x <= 1e-9:
                return np.zeros(int(mask.sum()), dtype=np.float64)
            return out[sig_col].to_numpy(dtype=np.float64)[mask] / sd_x * sd_s

        z_ww1_cur = _norm_apply("sig_ww_w1", ww_sd1, s_sd1, cur_w1)
        z_ww2_cur = _norm_apply("sig_ww_w2", ww_sd2, s_sd2, cur_w2)
        z_jc1_cur = _norm_apply("sig_jc_w1", jc_sd1, s_sd1, cur_w1)
        z_jc2_cur = _norm_apply("sig_jc_w2", jc_sd2, s_sd2, cur_w2)
        z_p01_cur = _norm_apply("sig_p0_w1", p0_sd1, s_sd1, cur_w1)
        z_p02_cur = _norm_apply("sig_p0_w2", p0_sd2, s_sd2, cur_w2)

        out.loc[cur_w1, "z_ww_w1"] = z_ww1_cur
        out.loc[cur_w2, "z_ww_w2"] = z_ww2_cur
        out.loc[cur_w1, "z_jc_w1"] = z_jc1_cur
        out.loc[cur_w2, "z_jc_w2"] = z_jc2_cur
        out.loc[cur_w1, "z_p0_w1"] = z_p01_cur
        out.loc[cur_w2, "z_p0_w2"] = z_p02_cur

        # A1..B3 未做协方差重缩放（保留尺度差异，专门检验 §8 的尺度漂移与旧阈值不适配）
        # C0 做严格历史协方差精确保方差因果标尺重校准（基于 A3：WW-W1 + WW-W2）
        # raw_A3_naive_var 做机械 1/sqrt(1+alpha^2) 缩放以作对照
        naive_sc1 = 1.0 / np.sqrt(1.0 + alpha * alpha)
        naive_sc2 = 1.0 / np.sqrt(1.0 + beta * beta)

        out.loc[cur_w1, "raw_A1"] = base_s[cur_w1] + alpha * z_ww1_cur
        out.loc[cur_w2, "raw_A2"] = base_s[cur_w2] + beta * z_ww2_cur
        out.loc[cur_w1, "raw_A3"] = base_s[cur_w1] + alpha * z_ww1_cur
        out.loc[cur_w2, "raw_A3"] = base_s[cur_w2] + beta * z_ww2_cur

        out.loc[cur_w1, "raw_B1"] = base_s[cur_w1] + alpha * z_jc1_cur
        out.loc[cur_w2, "raw_B2"] = base_s[cur_w2] + beta * z_jc2_cur
        out.loc[cur_w1, "raw_B3"] = base_s[cur_w1] + alpha * z_jc1_cur
        out.loc[cur_w2, "raw_B3"] = base_s[cur_w2] + beta * z_jc2_cur

        out.loc[cur_w1, "raw_C0"] = (base_s[cur_w1] + alpha * z_ww1_cur) * sc_ww1
        out.loc[cur_w2, "raw_C0"] = (base_s[cur_w2] + beta * z_ww2_cur) * sc_ww2

        out.loc[cur_w1, "raw_A3_naive_var"] = (base_s[cur_w1] + alpha * z_ww1_cur) * naive_sc1
        out.loc[cur_w2, "raw_A3_naive_var"] = (base_s[cur_w2] + beta * z_ww2_cur) * naive_sc2

        out.loc[cur_w1, "raw_P0"] = (base_s[cur_w1] + alpha * z_p01_cur) * sc_p01
        out.loc[cur_w2, "raw_P0"] = (base_s[cur_w2] + beta * z_p02_cur) * sc_p02

        scale_diag.append({
            "window_id": wid,
            "past_w1_rows": int(past_w1.sum()),
            "past_w2_rows": int(past_w2.sum()),
            "corr_base_ww_w1": round(corr_s_ww1, 4),
            "corr_base_ww_w2": round(corr_s_ww2, 4),
            "corr_base_jc_w1": round(corr_s_jc1, 4),
            "corr_base_jc_w2": round(corr_s_jc2, 4),
            "exact_scale_ww1": round(sc_ww1, 4),
            "naive_scale_w1": round(naive_sc1, 4),
            "exact_scale_ww2": round(sc_ww2, 4),
            "naive_scale_w2": round(naive_sc2, 4),
        })

    # 对所有臂计算两种 zpen 口径：
    # (1) 保留原始 zpen 语义（原分先扣原 zpen，再叠加新信号；避免把外部净胜球强行当成半全场分歧惩罚）
    # (2) 混合后再重算 zpen（检验 zpen 语义是否变形）
    for arm in ALL_ARMS:
        out[f"pol_{arm}_z000"] = out[f"raw_{arm}"].to_numpy(dtype=np.float64)
        out[f"pol_{arm}_z015"] = out[f"raw_{arm}"].to_numpy(dtype=np.float64) - 0.15 * out["unit_zpen"].to_numpy(dtype=np.float64)
        out[f"pol_{arm}_z030"] = out[f"raw_{arm}"].to_numpy(dtype=np.float64) - 0.30 * out["unit_zpen"].to_numpy(dtype=np.float64)

    # 额外为 A3 / C0 计算「先融合再重算 apply_zpen」对照列（严格逐窗用历史子组 sd，零验证窗泄漏）
    for arm in ("A3", "C0"):
        recomp = np.zeros(len(out), dtype=np.float64)
        recomp_pen = np.zeros(len(out), dtype=np.float64)
        for w_idx, wid in enumerate(windows):
            cur_m = win_arr == wid
            past_m = np.isin(win_arr, windows[:w_idx]) if w_idx > 0 else np.zeros(len(out), dtype=bool)
            cur_df = out.loc[cur_m, ["match_id", "mcat", "kind", "is_half", "side_tag", "market_key", "market", f"raw_{arm}"]].copy()
            grp_sd_map = None
            if past_m.sum() >= 50:
                past_df = out.loc[past_m, ["mcat", "kind", "is_half", f"raw_{arm}"]]
                s_past = past_df[f"raw_{arm}"].to_numpy(dtype=np.float64)
                fb_sd = max(float(np.std(s_past)), 1e-6)
                keys_p = list(zip(past_df["mcat"], past_df["kind"], past_df["is_half"].astype(int)))
                grp_sd_map = {}
                for k in set(keys_p):
                    km = np.asarray([x == k for x in keys_p], dtype=bool)
                    sd_k = float(np.std(s_past[km])) if km.sum() >= 2 else 0.0
                    grp_sd_map[k] = max(sd_k, 1e-6) if sd_k > 1e-6 else fb_sd
            b = apply_zpen(cur_df, f"raw_{arm}", gamma=0.30, grp_sd_map=grp_sd_map, return_bundle=True)
            recomp[cur_m] = b["score_policy"]
            recomp_pen[cur_m] = b["peer_conflict_penalty"]
        out[f"pol_{arm}_recomp_z030"] = recomp
        out[f"zpen_recomp_{arm}"] = recomp_pen

    return out, {"window_scales": scale_diag}


def _causal_residual_ic_and_perm(
    df: pd.DataFrame,
    sig_col: str,
    *,
    seed: int = SEED,
    n_perm_fast: int = N_PERM_FAST,
    n_perm_deep: int = N_PERM_DEEP,
    extra_control_col: str | None = None,
) -> dict[str, Any]:
    """严格滚动前向历史回归控制原分/盘口/港水/玩法方向/联赛×销售周/报价来源后的条件残差 IC 与比赛级同层置换负控。"""
    sub = df.copy().reset_index(drop=True)
    if len(sub) < 50:
        return {"n_rows": int(len(sub)), "n_matches": int(sub["match_id"].nunique()), "status": "TOO_SMALL"}

    # 仅保留非零信号覆盖行（若该臂仅作用于部分玩法，限定在受作用行或全池明确区分）
    y_all = pd.to_numeric(sub["unit"], errors="coerce").to_numpy(dtype=np.float64)
    x_sig_all = pd.to_numeric(sub[sig_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    if float(np.std(x_sig_all)) < 1e-12:
        return {
            "n_rows": int(len(sub)),
            "n_matches": int(sub["match_id"].nunique()),
            "raw_ic": 0.0,
            "resid_ic": 0.0,
            "perm_p_two_sided": 1.0,
            "perm_p_one_sided_pos": 1.0,
            "n_perm": 0,
            "note": "信号在当前池恒为零（不受影响）",
        }

    # 构造基础协变量矩阵（不含任何未来信息）
    cov_cols: list[np.ndarray] = [
        np.ones(len(sub), dtype=np.float64),
        pd.to_numeric(sub["score_raw_odd"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
        pd.to_numeric(sub["line"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64),
        pd.to_numeric(sub["hk_odds"], errors="coerce").fillna(0.85).to_numpy(dtype=np.float64),
        (sub["price_origin"].astype(str) == "observed").to_numpy(dtype=np.float64),
    ]
    if extra_control_col is not None and extra_control_col in sub.columns:
        cov_cols.append(pd.to_numeric(sub[extra_control_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64))

    # 玩法×方向固定效应独热（去掉第一列防共线）
    ms_key = sub["market_key"].astype(str) + "|" + sub["side_tag"].astype(str)
    ms_dummies = pd.get_dummies(ms_key, drop_first=True, dtype=float)
    X_ctrl = np.column_stack(cov_cols + ([ms_dummies.to_numpy(dtype=np.float64)] if ms_dummies.shape[1] > 0 else []))

    # 严格按月窗前向滚动拟合 OLS 残差（每窗只用严格更早窗口系数，防止验证窗内 OLS 泄漏）
    windows = sorted(sub["window_id"].astype(str).unique().tolist())
    win_arr = sub["window_id"].astype(str).to_numpy()
    batch_key = sub["league"].astype(str) + "|" + sub["sales_week"].astype(str)

    y_resid = np.full(len(sub), np.nan, dtype=np.float64)
    x_resid = np.full(len(sub), np.nan, dtype=np.float64)

    for w_idx, wid in enumerate(windows):
        cur_m = win_arr == wid
        if w_idx == 0:
            # 第 0 窗（通常极少或 0 行 R5+）无历史训练窗，直接跳过不泄漏
            continue
        past_m = np.isin(win_arr, windows[:w_idx])
        if past_m.sum() < X_ctrl.shape[1] + 10:
            continue
        Xp = X_ctrl[past_m]
        yp = y_all[past_m]
        xp = x_sig_all[past_m]
        # 轻微岭正则 1e-6 保证数值稳定
        xtx = Xp.T @ Xp + 1e-6 * np.eye(Xp.shape[1])
        beta_y = np.linalg.solve(xtx, Xp.T @ yp)
        beta_x = np.linalg.solve(xtx, Xp.T @ xp)
        y_resid[cur_m] = y_all[cur_m] - X_ctrl[cur_m] @ beta_y
        x_resid[cur_m] = x_sig_all[cur_m] - X_ctrl[cur_m] @ beta_x

    # 扣除 league × sales_week 批次均值（仅同批次去均值，不借用未来）
    valid_r = np.isfinite(y_resid) & np.isfinite(x_resid)
    if valid_r.sum() < 50:
        return {"n_rows": int(valid_r.sum()), "n_matches": int(sub.loc[valid_r, "match_id"].nunique()), "status": "INSUFFICIENT_HIST"}

    yr_s = pd.Series(y_resid[valid_r])
    xr_s = pd.Series(x_resid[valid_r])
    bk_v = batch_key.iloc[valid_r].reset_index(drop=True)
    yr_dm = (yr_s - yr_s.groupby(bk_v).transform("mean")).to_numpy(dtype=np.float64)
    xr_dm = (xr_s - xr_s.groupby(bk_v).transform("mean")).to_numpy(dtype=np.float64)

    obs_ic = float(spearmanr(xr_dm, yr_dm).statistic)
    obs_pearson = float(pearsonr(xr_dm, yr_dm).statistic)
    raw_ic = float(spearmanr(x_sig_all[valid_r], y_all[valid_r]).statistic)

    # 逐季条件残差 IC
    seasons_v = sub.loc[valid_r, "season"].astype(str).to_numpy()
    by_season: dict[str, dict[str, Any]] = {}
    for s in (*DEV_SEASONS, REFERENCE_SEASON):
        sm = seasons_v == s
        if sm.sum() >= 20 and float(np.std(xr_dm[sm])) > 1e-12:
            by_season[s] = {
                "rows": int(sm.sum()),
                "matches": int(sub.loc[valid_r].iloc[sm]["match_id"].nunique()),
                "resid_ic": round(float(spearmanr(xr_dm[sm], yr_dm[sm]).statistic), 5),
                "resid_pearson": round(float(pearsonr(xr_dm[sm], yr_dm[sm]).statistic), 5),
            }

    # 比赛级同层（season × league）块置换负控（先跑 200 次，若临界 p<=0.15 自动升级至 1999 次）
    # 置换的是比赛级基础信号（保持同场所有玩法和正反面结构完整不变），然后与当前行的方向符号相乘！
    dev_v = np.isin(seasons_v, DEV_SEASONS)
    sub_dev = sub.loc[valid_r].iloc[dev_v].reset_index(drop=True)
    yr_dev = yr_dm[dev_v]
    xr_dev = xr_dm[dev_v]
    dev_obs_ic = float(spearmanr(xr_dev, yr_dev).statistic) if dev_v.sum() >= 30 else np.nan
    dev_obs_pearson = float(pearsonr(xr_dev, yr_dev).statistic) if dev_v.sum() >= 30 else np.nan

    # 构造比赛级向量化块置换结构：按 (season, league) 对 match_id 分组
    # 注意：我们在 Dev 残差向量上把每个 match_id 映射到一个唯一的整数 idx，并把每行的 x 残差按 match_id 块重排
    # 更严格：直接对原始 match_id 级的 (ww_w1/ww_w2/jc_w1/jc_w2) 做置换，保持同场全部玩法与方向依赖！
    # 这里用 match_id 的 (season, league) 层内重排：对于每场 m，找到其在原数据中的信号块，
    # 为防止不同场玩法数量不同，按 (market_key, side_tag) 级别映射到目标场：
    # 实际上我们的信号在构造上是 match_val[match_id] * dir_sign[row]（或联合池里两项之和），
    # 所以在 (season, league) 内置换 match_id -> (w1_m, w2_m) 并乘以本行固定的 dir_sign，
    # 严格保持了同场所有玩法和正反方向的依赖关系！
    mids_dev = sub_dev["match_id"].to_numpy(dtype=np.int64)
    uniq_mids, inv_idx = np.unique(mids_dev, return_inverse=True)
    # 判断 sig_col 对应的底层比赛级标量列
    if "ww_w1" in sig_col and "w2" not in sig_col:
        m_scalars = sub_dev.groupby("match_id", sort=True)["ww_w1"].first().fillna(0.0).to_numpy(dtype=np.float64)
        row_signs = sub_dev["w1_dir_sign"].to_numpy(dtype=np.float64)
        mode = "single"
    elif "jc_w1" in sig_col and "w2" not in sig_col:
        m_scalars = sub_dev.groupby("match_id", sort=True)["jc_w1"].first().fillna(0.0).to_numpy(dtype=np.float64)
        row_signs = sub_dev["w1_dir_sign"].to_numpy(dtype=np.float64)
        mode = "single"
    elif "ww_w2" in sig_col or "ww_bal" in sig_col:
        src = "ww_balance" if "bal" in sig_col else "ww_w2"
        m_scalars = sub_dev.groupby("match_id", sort=True)[src].first().fillna(0.0).to_numpy(dtype=np.float64)
        row_signs = sub_dev["w2_all_dir_sign" if "all" in sig_col else "w2_dir_sign"].to_numpy(dtype=np.float64)
        mode = "single"
    elif "jc_w2" in sig_col or "jc_bal" in sig_col:
        src = "jc_balance" if "bal" in sig_col else "jc_w2"
        m_scalars = sub_dev.groupby("match_id", sort=True)[src].first().fillna(0.0).to_numpy(dtype=np.float64)
        row_signs = sub_dev["w2_all_dir_sign" if "all" in sig_col else "w2_dir_sign"].to_numpy(dtype=np.float64)
        mode = "single"
    else:
        # 联合信号（如 z_ww_w1 + z_ww_w2 或通用残差）：同场同步置换 (w1, w2) 双分量
        src_p = "jc" if "jc" in sig_col else "ww"
        m_s1 = sub_dev.groupby("match_id", sort=True)[f"{src_p}_w1"].first().fillna(0.0).to_numpy(dtype=np.float64)
        m_s2 = sub_dev.groupby("match_id", sort=True)[f"{src_p}_w2"].first().fillna(0.0).to_numpy(dtype=np.float64)
        # 标准化到可比尺度
        s1_sd = max(float(np.std(m_s1)), 1e-9)
        s2_sd = max(float(np.std(m_s2)), 1e-9)
        m_s1 = m_s1 / s1_sd
        m_s2 = m_s2 / s2_sd
        sign1 = sub_dev["w1_dir_sign"].to_numpy(dtype=np.float64)
        sign2 = sub_dev["w2_dir_sign"].to_numpy(dtype=np.float64)
        mode = "dual"

    # 构建比赛层索引（season × league）
    m_meta = sub_dev.groupby("match_id", sort=True)[["season", "league"]].first()
    strata_groups = [np.asarray(idxs, dtype=np.int64) for _, idxs in m_meta.groupby(["season", "league"], sort=False).indices.items()]

    # 对 yr_dev 做一次去均值并标准化（置换只改 x，加速 Pearson/t 统计与 Spearman）
    # 用秩变换 yr_dev_rank 即可用快速向量化 Pearson 精确等价于 Spearman！
    yr_rank = pd.Series(yr_dev).rank(method="average").to_numpy(dtype=np.float64)
    yr_rank_c = yr_rank - yr_rank.mean()
    yr_rank_norm = np.sqrt(np.sum(yr_rank_c * yr_rank_c))

    # 预计算 Dev 批次分组索引用于快速去均值
    bk_dev_codes, bk_dev_uniques = pd.factorize(sub_dev["league"].astype(str) + "|" + sub_dev["sales_week"].astype(str))
    n_bk = len(bk_dev_uniques)
    bk_counts = np.bincount(bk_dev_codes, minlength=n_bk).astype(np.float64)

    def _fast_perm_corrs(n_draws: int, draw_seed: int) -> np.ndarray:
        rng_p = np.random.default_rng(draw_seed)
        corrs = np.empty(n_draws, dtype=np.float64)
        for i in range(n_draws):
            perm_map = np.arange(len(uniq_mids), dtype=np.int64)
            for g in strata_groups:
                if len(g) > 1:
                    perm_map[g] = rng_p.permutation(g)
            if mode == "single":
                xp = m_scalars[perm_map[inv_idx]] * row_signs
            else:
                xp = m_s1[perm_map[inv_idx]] * sign1 + m_s2[perm_map[inv_idx]] * sign2
            # 批次去均值
            bk_means = np.bincount(bk_dev_codes, weights=xp, minlength=n_bk) / np.maximum(bk_counts, 1.0)
            xp_dm = xp - bk_means[bk_dev_codes]
            # 对 xp_dm 算 Spearman（向量化 argsort 两遍或直接标准化，这里 xp_dm 长度 <= 40k，argsort 极快）
            # 为绝对精确匹配 Spearman，做秩相关性：
            order = np.argsort(xp_dm, kind="mergesort")
            ranks = np.empty_like(xp_dm)
            ranks[order] = np.arange(len(xp_dm), dtype=np.float64)
            rc = ranks - ranks.mean()
            denom = np.sqrt(np.sum(rc * rc)) * yr_rank_norm
            corrs[i] = float(np.sum(rc * yr_rank_c) / denom) if denom > 1e-12 else 0.0
        return corrs

    # 观测统计量使用相同构造确保同分布对比
    if mode == "single":
        x_obs_raw = m_scalars[inv_idx] * row_signs
    else:
        x_obs_raw = m_s1[inv_idx] * sign1 + m_s2[inv_idx] * sign2
    bk_m0 = np.bincount(bk_dev_codes, weights=x_obs_raw, minlength=n_bk) / np.maximum(bk_counts, 1.0)
    x_obs_dm = x_obs_raw - bk_m0[bk_dev_codes]
    obs_stat_for_perm = float(spearmanr(x_obs_dm, yr_dev).statistic)

    perm_fast = _fast_perm_corrs(n_perm_fast, seed)
    p_two_fast = float((1 + np.sum(np.abs(perm_fast) >= abs(obs_stat_for_perm))) / (n_perm_fast + 1))
    p_pos_fast = float((1 + np.sum(perm_fast >= obs_stat_for_perm)) / (n_perm_fast + 1))

    n_perm_used = n_perm_fast
    perm_dist = perm_fast
    if p_two_fast <= 0.15 or p_pos_fast <= 0.15:
        perm_deep = _fast_perm_corrs(n_perm_deep, seed + 10007)
        n_perm_used = n_perm_deep
        perm_dist = perm_deep

    p_two = float((1 + np.sum(np.abs(perm_dist) >= abs(obs_stat_for_perm))) / (n_perm_used + 1))
    p_pos = float((1 + np.sum(perm_dist >= obs_stat_for_perm)) / (n_perm_used + 1))
    perm_sd = max(float(np.std(perm_dist)), 1e-9)
    z_stat = float((obs_stat_for_perm - float(np.mean(perm_dist))) / perm_sd)

    return {
        "n_rows_dev": int(dev_v.sum()),
        "n_matches_dev": int(len(uniq_mids)),
        "raw_ic_all": round(raw_ic, 5),
        "resid_ic_dev": round(dev_obs_ic, 5),
        "resid_pearson_dev": round(dev_obs_pearson, 5),
        "perm_obs_ic_dev": round(obs_stat_for_perm, 5),
        "perm_z_stat": round(z_stat, 3),
        "perm_p_two_sided": round(p_two, 4),
        "perm_p_one_sided_pos": round(p_pos, 4),
        "n_perm": int(n_perm_used),
        "by_season": by_season,
        "_perm_abs_z_max_ready": None,  # 供家族 max-T 校正用，单独存精简值
        "perm_null_sd": round(perm_sd, 6),
    }


def _causal_proper_scores(
    df: pd.DataFrame,
    score_col: str,
    *,
    dev_seasons: Sequence[str] = DEV_SEASONS,
) -> dict[str, Any]:
    """严格历史因果 Platt 逻辑回归校准（只用严格更早月窗拟合斜率/截距），计算 LogLoss 与 Brier。"""
    sub = df.copy().reset_index(drop=True)
    # 目标：去走净胜（unit > 0 记 1，unit < 0 记 0；剔除走水 unit == 0）以及全量不败（unit >= 0 记 1）
    u = pd.to_numeric(sub["unit"], errors="coerce").to_numpy(dtype=np.float64)
    s = pd.to_numeric(sub[score_col], errors="coerce").to_numpy(dtype=np.float64)
    win_arr = sub["window_id"].astype(str).to_numpy()
    seasons = sub["season"].astype(str).to_numpy()
    windows = sorted(sub["window_id"].astype(str).unique().tolist())

    p_unb = np.full(len(sub), np.nan, dtype=np.float64)
    p_win_np = np.full(len(sub), np.nan, dtype=np.float64)

    y_unb = (u >= 0.0).astype(np.float64)
    non_push = np.abs(u) > 1e-9
    y_np = (u > 0.0).astype(np.float64)

    def _fit_platt(sx: np.ndarray, yx: np.ndarray) -> tuple[float, float]:
        # 快速 L2 轻正则逻辑回归（2 参数，极稳不发散）
        def _loss(params: np.ndarray) -> tuple[float, np.ndarray]:
            a, b = params
            z = np.clip(a * sx + b, -30.0, 30.0)
            p = expit(z)
            nll = -np.mean(yx * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - yx) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
            reg = 1e-4 * (a * a + b * b)
            diff = (p - yx) / len(yx)
            grad = np.array([np.sum(diff * sx) + 2e-4 * a, np.sum(diff) + 2e-4 * b], dtype=np.float64)
            return float(nll + reg), grad

        res = minimize(_loss, np.array([0.1, 0.0]), jac=True, method="L-BFGS-B")
        return float(res.x[0]), float(res.x[1])

    for w_idx, wid in enumerate(windows):
        if w_idx == 0:
            continue
        cur_m = win_arr == wid
        past_m = np.isin(win_arr, windows[:w_idx]) & np.isfinite(s) & np.isfinite(u)
        if past_m.sum() < 100:
            continue
        a_u, b_u = _fit_platt(s[past_m], y_unb[past_m])
        p_unb[cur_m] = expit(np.clip(a_u * s[cur_m] + b_u, -30.0, 30.0))

        past_np = past_m & non_push
        if past_np.sum() >= 100:
            a_w, b_w = _fit_platt(s[past_np], y_np[past_np])
            p_win_np[cur_m] = expit(np.clip(a_w * s[cur_m] + b_w, -30.0, 30.0))

    def _calc(mask: np.ndarray) -> dict[str, Any]:
        m_u = mask & np.isfinite(p_unb)
        m_w = mask & non_push & np.isfinite(p_win_np)
        if m_u.sum() == 0:
            return {"rows": 0, "ll_unb": None, "brier_unb": None, "ll_nopush": None, "brier_nopush": None}
        pu = np.clip(p_unb[m_u], 1e-12, 1.0 - 1e-12)
        yu = y_unb[m_u]
        ll_u = float(-np.mean(yu * np.log(pu) + (1.0 - yu) * np.log(1.0 - pu)))
        br_u = float(np.mean((pu - yu) ** 2))
        if m_w.sum() > 0:
            pw = np.clip(p_win_np[m_w], 1e-12, 1.0 - 1e-12)
            yw = y_np[m_w]
            ll_w = float(-np.mean(yw * np.log(pw) + (1.0 - yw) * np.log(1.0 - pw)))
            br_w = float(np.mean((pw - yw) ** 2))
        else:
            ll_w, br_w = None, None
        return {
            "rows": int(m_u.sum()),
            "ll_unb": round(ll_u, 6),
            "brier_unb": round(br_u, 6),
            "ll_nopush": None if ll_w is None else round(ll_w, 6),
            "brier_nopush": None if br_w is None else round(br_w, 6),
        }

    dev_m = np.isin(seasons, dev_seasons)
    ref_m = seasons == REFERENCE_SEASON
    out = {
        "Dev": _calc(dev_m),
        "2026-27": _calc(ref_m),
        "by_season": {sc: _calc(seasons == sc) for sc in dev_seasons},
        "_p_unb_dev": p_unb,  # 仅内部配对检验使用，落盘前剔除
    }
    return out


def _block_bootstrap_paired_picks(
    picks_a: pd.DataFrame,
    picks_b: pd.DataFrame,
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """按销售周分块 bootstrap 计算两个 Top-K 或策略选单集合的配对差异 95% CI。"""
    weeks = sorted(set(picks_a["sales_week"].astype(str)).union(set(picks_b["sales_week"].astype(str))))
    if not weeks:
        return {"delta_unb_pp": 0.0, "delta_pure_u": 0.0, "ci95_unb_pp": [0.0, 0.0], "ci95_pure_u": [0.0, 0.0]}

    def _agg_by_week(p: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = pd.to_numeric(p["unit"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        w_s = p["sales_week"].astype(str)
        cnt = np.zeros(len(weeks), dtype=np.float64)
        unb = np.zeros(len(weeks), dtype=np.float64)
        pu = np.zeros(len(weeks), dtype=np.float64)
        w2i = {w: i for i, w in enumerate(weeks)}
        for idx_r, wv in enumerate(w_s):
            wi = w2i[wv]
            cnt[wi] += 1.0
            unb[wi] += 1.0 if u[idx_r] >= 0.0 else 0.0
            pu[wi] += u[idx_r]
        return cnt, unb, pu

    ca, ua, pa = _agg_by_week(picks_a)
    cb, ub, pb = _agg_by_week(picks_b)
    obs_unb_d = (ub.sum() / max(cb.sum(), 1.0) - ua.sum() / max(ca.sum(), 1.0)) * 100.0
    obs_pu_d = float(pb.sum() - pa.sum())

    rng = np.random.default_rng(seed)
    idx_draws = rng.integers(0, len(weeks), size=(n_boot, len(weeks)))
    ca_b = ca[idx_draws].sum(axis=1)
    ua_b = ua[idx_draws].sum(axis=1)
    pa_b = pa[idx_draws].sum(axis=1)
    cb_b = cb[idx_draws].sum(axis=1)
    ub_b = ub[idx_draws].sum(axis=1)
    pb_b = pb[idx_draws].sum(axis=1)

    d_unb = (ub_b / np.maximum(cb_b, 1.0) - ua_b / np.maximum(ca_b, 1.0)) * 100.0
    d_pu = pb_b - pa_b
    return {
        "n_weeks": len(weeks),
        "delta_unb_pp": round(float(obs_unb_d), 3),
        "ci95_unb_pp": [round(float(np.percentile(d_unb, 2.5)), 3), round(float(np.percentile(d_unb, 97.5)), 3)],
        "delta_pure_u": round(float(obs_pu_d), 2),
        "ci95_pure_u": [round(float(np.percentile(d_pu, 2.5)), 2), round(float(np.percentile(d_pu, 97.5)), 2)],
        "boot_p_two_sided_pu": round(float(2.0 * min(np.mean(d_pu >= 0.0), np.mean(d_pu <= 0.0))), 4),
    }


def _evaluate_topk_bare(
    pool_df: pd.DataFrame,
    arm_score_col: str,
    base_score_col: str,
    *,
    k_dev: int,
    k_ref: int,
    excluded: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """完全复用 model.core.selector.select_official_variants 执行严格等量裸选 Top-K 对照。"""
    policy = SelectorPolicy(
        pool="all_20",
        min_season_round=5,
        min_hk=0.76,
        regular_threshold=-1e9,
        watchlist=excluded,
        market_regular_thresholds=None,
        match_cap=1,
    )
    variants = [
        ("base", base_score_col, excluded),
        ("cand", arm_score_col, excluded),
    ]
    res = select_official_variants(
        pool_df,
        variants,
        policy=policy,
        prepared=True,
        topk_dev_ref={"dev": int(k_dev), "ref": int(k_ref)},
    )
    pa_all = res["base"]
    pb_all = res["cand"]
    pa_dev = pa_all.loc[pa_all["season"].astype(str).isin(DEV_SEASONS)].copy()
    pb_dev = pb_all.loc[pb_all["season"].astype(str).isin(DEV_SEASONS)].copy()
    pa_ref = pa_all.loc[pa_all["season"].astype(str).eq(REFERENCE_SEASON)].copy()
    pb_ref = pb_all.loc[pb_all["season"].astype(str).eq(REFERENCE_SEASON)].copy()

    ma_dev = summarize_picks_dual_ledger(pa_dev, season_order=DEV_SEASONS)
    mb_dev = summarize_picks_dual_ledger(pb_dev, season_order=DEV_SEASONS)
    mb_ref = summarize_picks_dual_ledger(pb_ref, season_order=(REFERENCE_SEASON,))

    # 相对基准新增与移除候选真实质量
    ka = set(bet_keys(pa_dev).tolist()) if not pa_dev.empty else set()
    kb = set(bet_keys(pb_dev).tolist()) if not pb_dev.empty else set()
    added_keys = kb - ka
    removed_keys = ka - kb
    add_df = pb_dev.loc[bet_keys(pb_dev).isin(added_keys)] if added_keys else pb_dev.iloc[:0]
    rem_df = pa_dev.loc[bet_keys(pa_dev).isin(removed_keys)] if removed_keys else pa_dev.iloc[:0]

    # 同场排序变化：两臂都选中了某场但换了玩法/方向
    a_match_key = dict(zip(pa_dev["match_id"].astype(np.int64), bet_keys(pa_dev)))
    b_match_key = dict(zip(pb_dev["match_id"].astype(np.int64), bet_keys(pb_dev)))
    common_m = set(a_match_key) & set(b_match_key)
    same_match_flipped = sum(1 for m in common_m if a_match_key[m] != b_match_key[m])

    # 逐季明细
    by_s = {}
    for sc in DEV_SEASONS:
        sub_b = pb_dev.loc[pb_dev["season"].astype(str).eq(sc)]
        sub_a = pa_dev.loc[pa_dev["season"].astype(str).eq(sc)]
        sb_m = summarize_picks_dual_ledger(sub_b)
        sa_m = summarize_picks_dual_ledger(sub_a)
        by_s[sc] = {
            "bets": sb_m["bets"],
            "unb": sb_m["unbeaten_rate"],
            "delta_unb_pp": round(sb_m["unbeaten_rate"] - sa_m["unbeaten_rate"], 2),
            "pure_unit": sb_m["pure_unit"],
            "delta_pure_u": round(sb_m["pure_unit"] - sa_m["pure_unit"], 2),
            "no_push_win": sb_m["no_push_win_rate"],
        }

    boot = _block_bootstrap_paired_picks(pa_dev, pb_dev)
    return {
        "k_dev": int(k_dev),
        "k_ref": int(k_ref),
        "dev": mb_dev,
        "base_dev": ma_dev,
        "ref_2627": mb_ref,
        "delta_unb_pp": round(mb_dev["unbeaten_rate"] - ma_dev["unbeaten_rate"], 2),
        "delta_nopush_pp": round(mb_dev["no_push_win_rate"] - ma_dev["no_push_win_rate"], 2),
        "delta_pure_unit": round(mb_dev["pure_unit"] - ma_dev["pure_unit"], 2),
        "delta_hk_roi_pp": round(mb_dev["hk_roi"] - ma_dev["hk_roi"], 2),
        "added_count": len(added_keys),
        "removed_count": len(removed_keys),
        "same_match_flipped": int(same_match_flipped),
        "added_summary": summarize_picks_dual_ledger(add_df),
        "removed_summary": summarize_picks_dual_ledger(rem_df),
        "diff_rbp_str": eb.diff_rbp(pa_dev, pb_dev),
        "by_season": by_s,
        "paired_bootstrap": boot,
    }


def _cross_time_attribution(
    live_oof: pd.DataFrame,
    early_oof: pd.DataFrame,
    ww_jc_df: pd.DataFrame,
) -> dict[str, Any]:
    """§4 辅助实验：跨时刻归因拆解（早盘预测 - 终盘盘口 = 早盘预测 - 早盘盘口 - 盘口移动）。"""
    # 提取早盘 19:00 与临盘 closing proxy 的主队让球线（home 侧，主让为负）
    ah_e = (
        early_oof.loc[early_oof["market_key"].eq("asian_handicap") & early_oof["side_tag"].isin(("home", "主"))][
            ["match_id", "line"]
        ]
        .drop_duplicates("match_id")
        .rename(columns={"line": "ah_line_1900"})
    )
    ah_l = (
        live_oof.loc[live_oof["market_key"].eq("asian_handicap") & live_oof["side_tag"].isin(("home", "主"))][
            ["match_id", "line"]
        ]
        .drop_duplicates("match_id")
        .rename(columns={"line": "ah_line_closing"})
    )
    m_df = ww_jc_df[["match_id", "season_short", "ww_valid", "mu_ww", "mu_jc", "mu_prior", "ww_w1", "jc_w1"]].merge(
        ah_e, on="match_id", how="inner"
    ).merge(ah_l, on="match_id", how="inner")
    m_df = m_df.loc[m_df["ww_valid"]].copy()

    # 统一主队净胜球优势方向：市场隐含主队净胜球 ≈ -ah_line
    # 因此：
    #   early_resid = mu_ww - (-ah_line_1900) = mu_ww + ah_line_1900
    #   cross_sig   = mu_ww - (-ah_line_closing) = mu_ww + ah_line_closing
    #   mkt_move    = (-ah_line_closing) - (-ah_line_1900) = ah_line_1900 - ah_line_closing
    #   恒等式：cross_sig == early_resid - mkt_move
    m_df["early_resid_ww"] = m_df["mu_ww"] + m_df["ah_line_1900"]
    m_df["cross_sig_ww"] = m_df["mu_ww"] + m_df["ah_line_closing"]
    m_df["mkt_move_home"] = m_df["ah_line_1900"] - m_df["ah_line_closing"]  # >0 表示临盘往主队方向加深
    identity_err = float(np.max(np.abs((m_df["early_resid_ww"] - m_df["mkt_move_home"]) - m_df["cross_sig_ww"])))
    if identity_err > 1e-12:
        raise AssertionError(f"跨时刻恒等式误差超标：{identity_err:.3e}")

    # 挂接到临场 live_j1 有方向角球池（R5+ & hk>=0.76）与早盘 early_1900 有方向角球池对比
    live_c = filter_eligible_candidates(live_oof, pool="all_20", min_season_round=5, min_hk=0.76)
    live_c = live_c.loc[live_c["market_key"].isin(W1_TARGET_MARKETS)].merge(
        m_df[["match_id", "early_resid_ww", "cross_sig_ww", "mkt_move_home", "ww_w1"]], on="match_id", how="inner"
    )
    mk_l = live_c["market_key"].astype(str)
    sd_l = live_c["side_tag"].astype(str)
    sgn = np.zeros(len(live_c), dtype=np.float64)
    sgn[mk_l.isin(("home_corner_ft", "home_corner_h1")) & sd_l.isin(("over", "大"))] = 1.0
    sgn[mk_l.isin(("home_corner_ft", "home_corner_h1")) & sd_l.isin(("under", "小"))] = -1.0
    sgn[mk_l.isin(("away_corner_ft", "away_corner_h1")) & sd_l.isin(("under", "小"))] = 1.0
    sgn[mk_l.isin(("away_corner_ft", "away_corner_h1")) & sd_l.isin(("over", "大"))] = -1.0
    sgn[mk_l.isin(W1_HCAP_CORNERS) & sd_l.isin(("home", "主"))] = 1.0
    sgn[mk_l.isin(W1_HCAP_CORNERS) & sd_l.isin(("away", "客"))] = -1.0

    for col in ("early_resid_ww", "cross_sig_ww", "mkt_move_home", "ww_w1"):
        live_c[f"d_{col}"] = live_c[col].to_numpy(dtype=np.float64) * sgn

    def _season_ic_table(df_in: pd.DataFrame, col: str) -> dict[str, Any]:
        res = {}
        dev_sub = df_in.loc[df_in["season"].astype(str).isin(DEV_SEASONS)]
        res["Dev"] = round(float(spearmanr(dev_sub[col], dev_sub["unit"]).statistic), 5)
        for s in (*DEV_SEASONS, REFERENCE_SEASON):
            sub_s = df_in.loc[df_in["season"].astype(str).eq(s)]
            res[s] = round(float(spearmanr(sub_s[col], sub_s["unit"]).statistic), 5) if len(sub_s) >= 20 else None
        return res

    # 同时检查跨时刻三个分量在临盘有方向角球上的方差占比与相关性
    dev_m = m_df.loc[m_df["season_short"].isin(("23/24", "24/25", "25/26"))]
    var_cross = float(np.var(dev_m["cross_sig_ww"]))
    var_early = float(np.var(dev_m["early_resid_ww"]))
    var_move = float(np.var(dev_m["mkt_move_home"]))

    return {
        "warning": "临盘侧使用的是 closing_proxy_j1 终盘让球线，并非真实 T-20 实时报价，不可直接用于生产早盘决策。",
        "matched_matches": int(len(m_df)),
        "identity_max_err": identity_err,
        "dev_fixture_corr": {
            "cross_vs_early_resid": round(float(pearsonr(dev_m["cross_sig_ww"], dev_m["early_resid_ww"]).statistic), 4),
            "cross_vs_neg_mkt_move": round(float(pearsonr(dev_m["cross_sig_ww"], -dev_m["mkt_move_home"]).statistic), 4),
            "early_resid_vs_mkt_move": round(float(pearsonr(dev_m["early_resid_ww"], dev_m["mkt_move_home"]).statistic), 4),
            "early_resid_vs_ww_w1_prior": round(float(pearsonr(dev_m["early_resid_ww"], dev_m["ww_w1"]).statistic), 4),
        },
        "dev_variance_decomposition": {
            "var_cross_sig": round(var_cross, 5),
            "var_early_resid": round(var_early, 5),
            "var_mkt_move": round(var_move, 5),
            "move_var_ratio_to_cross": round(var_move / max(var_cross, 1e-12), 4),
        },
        "live_corner_target_ic_raw": {
            "cross_sig_ww (19:00_mu + closing_ah)": _season_ic_table(live_c, "d_cross_sig_ww"),
            "early_resid_ww (19:00_mu + 19:00_ah)": _season_ic_table(live_c, "d_early_resid_ww"),
            "mkt_move_home (19:00_ah - closing_ah)": _season_ic_table(live_c, "d_mkt_move_home"),
            "ww_w1_prior (19:00_mu - 19:00_prior)": _season_ic_table(live_c, "d_ww_w1"),
        },
        "live_single_corner_ic_raw": {
            "cross_sig_ww": _season_ic_table(live_c.loc[live_c["market_key"].isin(W1_SINGLE_CORNERS)], "d_cross_sig_ww"),
            "early_resid_ww": _season_ic_table(live_c.loc[live_c["market_key"].isin(W1_SINGLE_CORNERS)], "d_early_resid_ww"),
            "mkt_move_home": _season_ic_table(live_c.loc[live_c["market_key"].isin(W1_SINGLE_CORNERS)], "d_mkt_move_home"),
            "ww_w1_prior": _season_ic_table(live_c.loc[live_c["market_key"].isin(W1_SINGLE_CORNERS)], "d_ww_w1"),
        },
    }


def _scale_and_zpen_diagnostics(
    elig_df: pd.DataFrame,
    *,
    early_excluded: frozenset[str],
    early_regular_thr: float = 1.85,
) -> dict[str, Any]:
    """§8 重点专项：分数尺度、分位、反对称误差、跨季稳定性、旧阈值通过率、等效阈值与 zpen 分布。"""
    dev = elig_df.loc[elig_df["season"].astype(str).isin(DEV_SEASONS)].copy()
    legal_dev = dev.loc[~dev["market"].astype(str).isin(early_excluded)].copy()

    # 基准在现役旧阈值 1.85 下的自然通过率与注数（分别看全 20 池和 Early 合法池）
    def _arm_stats(sub_df: pd.DataFrame, score_col: str, ref_col: str) -> dict[str, Any]:
        s = pd.to_numeric(sub_df[score_col], errors="coerce").to_numpy(dtype=np.float64)
        s_ref = pd.to_numeric(sub_df[ref_col], errors="coerce").to_numpy(dtype=np.float64)
        u = pd.to_numeric(sub_df["unit"], errors="coerce").to_numpy(dtype=np.float64)

        # 反对称最大误差
        pair_s = sub_df.groupby(["match_id", "market_key", "line"], sort=False)[score_col].agg(["count", "sum"])
        paired = pair_s.loc[pair_s["count"].eq(2), "sum"]
        max_asym = float(paired.abs().max()) if len(paired) else 0.0

        # 旧阈值通过率 & 等量覆盖等效阈值
        ref_pass_rate = float(np.mean(s_ref >= early_regular_thr))
        cur_pass_rate = float(np.mean(s >= early_regular_thr))
        eq_thr = float(np.quantile(s, max(0.0, 1.0 - ref_pass_rate))) if len(s) else np.nan

        # 尾部真实不败率与去走胜率（>=1.85, Top 5%, Top 2%）
        def _tail(mask: np.ndarray) -> dict[str, Any]:
            n = int(mask.sum())
            if n == 0:
                return {"rows": 0, "unb": 0.0, "no_push_win": 0.0}
            uu = u[mask]
            np_m = np.abs(uu) > 1e-9
            return {
                "rows": n,
                "unb": round(float(np.mean(uu >= 0.0) * 100.0), 2),
                "no_push_win": round(float(np.mean(uu[np_m] > 0.0) * 100.0), 2) if np_m.any() else 0.0,
            }

        q95 = float(np.quantile(s, 0.95))
        q98 = float(np.quantile(s, 0.98))

        by_mcat = {}
        for mc in ("goal", "corner", "card"):
            sm = sub_df["mcat"].astype(str).eq(mc).to_numpy()
            if sm.any():
                by_mcat[mc] = {
                    "mean": round(float(np.mean(s[sm])), 4),
                    "std": round(float(np.std(s[sm])), 4),
                    "p95": round(float(np.quantile(s[sm], 0.95)), 4),
                    "pass_185_pct": round(float(np.mean(s[sm] >= early_regular_thr) * 100.0), 2),
                }

        by_season_sd = {
            sc: round(float(np.std(s[sub_df["season"].astype(str).eq(sc).to_numpy()])), 4)
            for sc in DEV_SEASONS
        }

        return {
            "mean": round(float(np.mean(s)), 4),
            "std": round(float(np.std(s)), 4),
            "p50": round(float(np.quantile(s, 0.50)), 4),
            "p75": round(float(np.quantile(s, 0.75)), 4),
            "p90": round(float(np.quantile(s, 0.90)), 4),
            "p95": round(q95, 4),
            "p99": round(float(np.quantile(s, 0.99)), 4),
            "max_antisym_err": round(max_asym, 6),
            "pass_rate_at_185_pct": round(cur_pass_rate * 100.0, 3),
            "equal_coverage_threshold": round(eq_thr, 4),
            "tail_ge_185": _tail(s >= early_regular_thr),
            "tail_top5pct": _tail(s >= q95),
            "tail_top2pct": _tail(s >= q98),
            "by_mcat": by_mcat,
            "season_std": by_season_sd,
        }

    raw_all20 = {arm: _arm_stats(dev, f"raw_{arm}", "raw_A0") for arm in ("A0", "A1", "A2", "A3", "B1", "B2", "B3", "C0")}
    pol_legal = {arm: _arm_stats(legal_dev, f"pol_{arm}_z030", "pol_A0_z030") for arm in ("A0", "A1", "A2", "A3", "B1", "B2", "B3", "C0")}

    # zpen 语义诊断：对比原始 unit_zpen*0.30 与融合后重算的 zpen_recomp_A3 / zpen_recomp_C0
    z_orig = (dev["unit_zpen"].to_numpy(dtype=np.float64) * 0.30)
    z_a3 = dev["zpen_recomp_A3"].to_numpy(dtype=np.float64)
    z_c0 = dev["zpen_recomp_C0"].to_numpy(dtype=np.float64)
    zpen_diag = {
        "orig_zpen_030": {"mean": round(float(np.mean(z_orig)), 4), "p95": round(float(np.quantile(z_orig, 0.95)), 4), "nonzero_pct": round(float(np.mean(z_orig > 1e-6) * 100.0), 2)},
        "recomp_A3_zpen_030": {"mean": round(float(np.mean(z_a3)), 4), "p95": round(float(np.quantile(z_a3, 0.95)), 4), "corr_with_orig": round(float(pearsonr(z_orig, z_a3).statistic), 4), "max_abs_diff": round(float(np.max(np.abs(z_a3 - z_orig))), 4)},
        "recomp_C0_zpen_030": {"mean": round(float(np.mean(z_c0)), 4), "p95": round(float(np.quantile(z_c0, 0.95)), 4), "corr_with_orig": round(float(pearsonr(z_orig, z_c0).statistic), 4), "max_abs_diff": round(float(np.max(np.abs(z_c0 - z_orig))), 4)},
    }
    return {
        "raw_all20": raw_all20,
        "pol_early_legal_z030": pol_legal,
        "zpen_semantic_diag": zpen_diag,
    }


def _run_early_policy_adapt_and_loo(
    elig_df: pd.DataFrame,
    *,
    early_excluded: frozenset[str],
    watch6: frozenset[str],
    active: Mapping[str, Any],
) -> dict[str, Any]:
    """§7 阶段二：完全复用 model.core.selector 与 model.policy.auto_adapt 执行五列对决、嵌套前向适配与 LOO。"""
    # 1) 构造预注册 Early 安全验证网格（5 档 threshold，锁定 cap=1, min_hk=0.76, R5+, 停推算角）
    p0_early = PolicyCandidate("early_r1.85", regular_threshold=1.85, away_corner_floor=None, match_cap=1, use_watchlist=True, delta_axes=0)
    early_grid_5 = [
        PolicyCandidate(
            policy_id=f"early_r{reg:.2f}",
            regular_threshold=float(reg),
            away_corner_floor=None,
            match_cap=1,
            use_watchlist=True,
            delta_axes=int(abs(reg - 1.85) > 1e-9),
        )
        for reg in EARLY_THRESHOLD_GRID
    ]

    # A/A 硬锚点核验：A0 + 现役 P0（F1_tree75 + zpen=0.30 @ 1.85 + 停推算角）
    pol_anchor = SelectorPolicy(
        pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=1.85,
        watchlist=early_excluded, market_regular_thresholds=None, match_cap=1,
    )
    a0_full_picks = select_official_variants(
        elig_df, [("A0_P0", "pol_A0_z030", early_excluded)], policy=pol_anchor, prepared=True
    )["A0_P0"]
    a0_dev_picks = a0_full_picks.loc[a0_full_picks["season"].astype(str).isin(DEV_SEASONS)].copy()
    a0_ref_picks = a0_full_picks.loc[a0_full_picks["season"].astype(str).eq(REFERENCE_SEASON)].copy()
    a0_anchor_dev = summarize_picks_dual_ledger(a0_dev_picks, season_order=DEV_SEASONS)
    a0_anchor_ref = summarize_picks_dual_ledger(a0_ref_picks, season_order=(REFERENCE_SEASON,))

    # 2) 全 3 季 Dev（23/24+24/25+25/26）现役旧专武 P0 下的对比（仅作 POLICY_MISMATCH 诊断）
    legacy_p0_early_legal: dict[str, Any] = {}
    legacy_p0_all20_w6: dict[str, Any] = {}
    pol_w6 = SelectorPolicy(
        pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=1.85,
        watchlist=watch6, market_regular_thresholds=None, match_cap=1,
    )
    for arm in ALL_ARMS:
        p_leg = select_official_variants(elig_df, [(arm, f"pol_{arm}_z030", early_excluded)], policy=pol_anchor, prepared=True)[arm]
        p_leg_dev = p_leg.loc[p_leg["season"].astype(str).isin(DEV_SEASONS)]
        p_leg_ref = p_leg.loc[p_leg["season"].astype(str).eq(REFERENCE_SEASON)]
        legacy_p0_early_legal[arm] = {
            "dev": summarize_picks_dual_ledger(p_leg_dev, season_order=DEV_SEASONS),
            "ref_2627": summarize_picks_dual_ledger(p_leg_ref, season_order=(REFERENCE_SEASON,)),
            "diff_vs_A0": eb.diff_rbp(a0_dev_picks, p_leg_dev),
        }
        # 放开推算角（仅去 watchlist_6）的同预算对照，让 W1 单边角球有机会参与正式单竞争
        p_all = select_official_variants(elig_df, [(arm, f"pol_{arm}_z030", watch6)], policy=pol_w6, prepared=True)[arm]
        p_all_dev = p_all.loc[p_all["season"].astype(str).isin(DEV_SEASONS)]
        p_all_ref = p_all.loc[p_all["season"].astype(str).eq(REFERENCE_SEASON)]
        legacy_p0_all20_w6[arm] = {
            "dev": summarize_picks_dual_ledger(p_all_dev, season_order=DEV_SEASONS),
            "ref_2627": summarize_picks_dual_ledger(p_all_ref, season_order=(REFERENCE_SEASON,)),
        }

    # 3) 直接调用 model.policy.auto_adapt.run_nested_policy_adapt（5 档 threshold 等预算，Early 合法池 & 放开推算角研究池）
    nested_early_legal: dict[str, Any] = {}
    nested_all20_w6: dict[str, Any] = {}
    for arm in ("A1", "A2", "A3", "B1", "B2", "B3", "C0", "P0"):
        nested_early_legal[arm] = run_nested_policy_adapt(
            elig_df,
            score_a_col="pol_A0_z030",
            score_b_col=f"pol_{arm}_z030",
            grid=early_grid_5,
            p0=p0_early,
            watchlist_markets=early_excluded,
            dev_seasons=DEV_SEASONS,
            warmup_seasons=1,
        )
        nested_all20_w6[arm] = run_nested_policy_adapt(
            elig_df,
            score_a_col="pol_A0_z030",
            score_b_col=f"pol_{arm}_z030",
            grid=early_grid_5,
            p0=p0_early,
            watchlist_markets=watch6,
            dev_seasons=DEV_SEASONS,
            warmup_seasons=1,
        )

    # 4) 扩展等预算嵌套前向（threshold 5 档 × zpen 3 档 = 15 档，完全复用 selector 与 auto_adapt 目标函数）
    def _nested_zpen_thr_adapt(arm: str, excl: frozenset[str]) -> dict[str, Any]:
        dev_df = elig_df.loc[elig_df["season"].astype(str).isin(DEV_SEASONS)].copy()
        ref_df = elig_df.loc[elig_df["season"].astype(str).eq(REFERENCE_SEASON)].copy()
        ordered = list(DEV_SEASONS)

        def _pick_inner(inner_df: pd.DataFrame, arm_tag: str) -> tuple[float, float]:
            # 先算 P0 锚点（r=1.85, z=0.30）
            p0_c = PolicyCandidate("p0", 1.85, None, 1, True, 0)
            p0_pol = SelectorPolicy(pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=1.85, watchlist=excl, match_cap=1)
            p0_p = select_official_variants(inner_df, [("p0", f"pol_{arm_tag}_z030", excl)], policy=p0_pol, prepared=True)["p0"]
            p0_m = summarize_picks_dual_ledger(p0_p)
            best_pair = (1.85, 0.30)
            best_obj = -1e18
            for zg in EARLY_ZPEN_GRID:
                z_tag = f"z{int(round(zg * 100)):03d}"
                sc_col = f"pol_{arm_tag}_{z_tag}"
                for reg in EARLY_THRESHOLD_GRID:
                    d_ax = int(abs(reg - 1.85) > 1e-9) + int(abs(zg - 0.30) > 1e-9)
                    pol = SelectorPolicy(pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=reg, watchlist=excl, match_cap=1)
                    pk = select_official_variants(inner_df, [("c", sc_col, excl)], policy=pol, prepared=True)["c"]
                    m = summarize_picks_dual_ledger(pk)
                    if m["bets"] < 40 or m["hk_roi"] < 0.0:
                        continue
                    if p0_m["bets"] >= 40 and (m["pure_unit_max_dd"] - p0_m["pure_unit_max_dd"] > 1.0):
                        continue
                    if p0_m["bets"] >= 40 and (m["unbeaten_rate"] - p0_m["unbeaten_rate"] < -0.20):
                        continue
                    gain_unb = (m["unbeaten_rate"] - p0_m["unbeaten_rate"]) / 0.30
                    gain_u = (m["pure_unit"] - p0_m["pure_unit"]) / max(20.0, 0.05 * max(p0_m["bets"], 1))
                    obj = gain_unb + 0.35 * gain_u - 0.25 * float(d_ax)
                    if obj > best_obj + 1e-12:
                        best_obj = obj
                        best_pair = (reg, zg)
            return best_pair

        a_parts, b_parts, folds = [], [], []
        for idx in range(1, len(ordered)):
            inner = dev_df.loc[dev_df["season"].astype(str).isin(ordered[:idx])]
            cur = dev_df.loc[dev_df["season"].astype(str).eq(ordered[idx])]
            ra, za = _pick_inner(inner, "A0")
            rb, zb = _pick_inner(inner, arm)
            folds.append({"season": ordered[idx], "A_choice": f"r{ra:.2f}_z{za:.2f}", "B_choice": f"r{rb:.2f}_z{zb:.2f}"})
            pa = select_official_variants(cur, [("a", f"pol_A0_z{int(round(za*100)):03d}", excl)], policy=SelectorPolicy(pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=ra, watchlist=excl, match_cap=1), prepared=True)["a"]
            pb = select_official_variants(cur, [("b", f"pol_{arm}_z{int(round(zb*100)):03d}", excl)], policy=SelectorPolicy(pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=rb, watchlist=excl, match_cap=1), prepared=True)["b"]
            a_parts.append(pa)
            b_parts.append(pb)

        a_star = pd.concat(a_parts, ignore_index=True)
        b_star = pd.concat(b_parts, ignore_index=True)
        ra_f, za_f = _pick_inner(dev_df, "A0")
        rb_f, zb_f = _pick_inner(dev_df, arm)
        a_ref = select_official_variants(ref_df, [("a", f"pol_A0_z{int(round(za_f*100)):03d}", excl)], policy=SelectorPolicy(pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=ra_f, watchlist=excl, match_cap=1), prepared=True)["a"]
        b_ref = select_official_variants(ref_df, [("b", f"pol_{arm}_z{int(round(zb_f*100)):03d}", excl)], policy=SelectorPolicy(pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=rb_f, watchlist=excl, match_cap=1), prepared=True)["b"]

        return {
            "equal_budget_k": len(EARLY_THRESHOLD_GRID) * len(EARLY_ZPEN_GRID),
            "folds": folds,
            "final_dev_choice": {"A0": f"r{ra_f:.2f}_z{za_f:.2f}", arm: f"r{rb_f:.2f}_z{zb_f:.2f}"},
            "A_star": summarize_picks_dual_ledger(a_star, season_order=ordered[1:]),
            "B_star": summarize_picks_dual_ledger(b_star, season_order=ordered[1:]),
            "ref_2627": {
                "A_star": summarize_picks_dual_ledger(a_ref, season_order=(REFERENCE_SEASON,)),
                "B_star": summarize_picks_dual_ledger(b_ref, season_order=(REFERENCE_SEASON,)),
            },
            "diff_rbp_outer": eb.diff_rbp(a_star, b_star),
            "paired_bootstrap_outer": _block_bootstrap_paired_picks(a_star, b_star),
        }

    nested_15_legal = {arm: _nested_zpen_thr_adapt(arm, early_excluded) for arm in ("A2", "A3", "B2", "B3", "C0")}
    nested_15_all20 = {arm: _nested_zpen_thr_adapt(arm, watch6) for arm in ("A1", "A2", "A3", "B1", "B2", "B3", "C0")}

    # 5) 冻结最优组合 C0（因果标尺重校准版 WW-W1+W2）的逐插件 LOO 拆账（在放开推算角研究池与合法池均出账）
    loo_all20 = {
        "full_C0_z030_185": legacy_p0_all20_w6["C0"]["dev"],
        "LOO_drop_scale_recal (A3)": legacy_p0_all20_w6["A3"]["dev"],
        "LOO_drop_W2 (A1)": legacy_p0_all20_w6["A1"]["dev"],
        "LOO_drop_W1 (A2)": legacy_p0_all20_w6["A2"]["dev"],
        "LOO_drop_both (A0)": legacy_p0_all20_w6["A0"]["dev"],
        "LOO_recomp_zpen_C0": summarize_picks_dual_ledger(
            select_official_variants(elig_df.loc[elig_df["season"].astype(str).isin(DEV_SEASONS)], [("rc", "pol_C0_recomp_z030", watch6)], policy=pol_w6, prepared=True)["rc"],
            season_order=DEV_SEASONS,
        ),
    }

    return {
        "anchor_A0_P0_early_legal": {"dev": a0_anchor_dev, "ref_2627": a0_anchor_ref},
        "legacy_p0_early_legal": legacy_p0_early_legal,
        "legacy_p0_all20_watch6": legacy_p0_all20_w6,
        "nested_5grid_early_legal": nested_early_legal,
        "nested_5grid_all20_watch6": nested_all20_w6,
        "nested_15grid_early_legal": nested_15_legal,
        "nested_15grid_all20_watch6": nested_15_all20,
        "loo_all20_watch6": loo_all20,
    }


def _holm_adjust(p_map: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni 族内多重检验校正。"""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(items):
        adj = min(1.0, float(p) * (m - rank))
        running_max = max(running_max, adj)
        out[k] = round(running_max, 4)
    return out


def _render_report(summary: dict[str, Any]) -> str:
    """将完整结构化审计结果渲染为清晰、客观、无修饰的 Markdown 报告。"""
    meta = summary["meta"]
    qual = summary["data_qualification"]
    corrs = summary["signal_correlations"]
    s1 = summary["stage1_bare_model"]
    ct = summary["cross_time_attribution"]
    sc = summary["scale_and_zpen_diagnostics"]
    s2 = summary["stage2_policy_adapt"]
    verdicts = summary["verdicts"]

    lines: list[str] = [
        "# EXP-V35-W12-POLICY-AUDIT：W1 + W2 联合模型与专属策略适配终审报告",
        "",
        f"- 日期：2026-12-15｜分支：`{meta['git']['branch']}`｜Commit：`{meta['git']['short_sha']}`（`{meta['git']['sha']}`）",
        f"- 运行耗时：`{meta['elapsed_sec']:.1f}s`｜随机种子：`{meta['seed']}`｜零主模型重训、零生产代码/配置/库改动",
        f"- **历史可复现性声明**：原 `EXP-V34-CROSS-MARKET-L1` 未提交历史 W1/W2/J1 计算脚本与系数，本次系按严格 19:00 同刻口径重新定义后的候选审计，不宣称比特级复现历史临时脚本。",
        f"- **截尾桶声明**：{qual['ww_jc']['truncated_tail_note']}。",
        "",
        "## 一、数据资格门禁报告（§2）",
        "",
        f"- 资产指纹：`denoise_oof.parquet` SHA-256 `{meta['fingerprints']['denoise_oof'][:16]}...`｜`big5_jc_base_cache.parquet` `{meta['fingerprints']['base_cache'][:16]}...`｜Early OOF snapshot `{meta['early_oof']['data_snapshot_sha'][:16]}...`",
        f"- Early `CLEAN_EARLY_1900`（`F1_tree75` 36 窗）A/A 重放最大误差：`{meta['early_oof']['max_aa_err']:.2e}`（硬门禁 `<= 1e-12`，通过）；`live_j1`（`F0_eq6` 36 窗）A/A 最大误差：`{meta['live_oof']['max_aa_err']:.2e}`。",
        f"- `match_id` 类型：`{qual['ww_jc']['match_id_dtype']}`（唯一性={qual['ww_jc']['match_id_unique']}）；7 档编码 `gd.clip(-3,3)+3` 逐行精确匹配={qual['ww_jc']['label7_encoding_exact_clip_m3_p3']}（截尾场次：`gd<-3` {qual['ww_jc']['truncated_tail_matches_lt_neg3']} 场、`gd>+3` {qual['ww_jc']['truncated_tail_matches_gt_pos3']} 场）。",
        f"- 概率和最大误差：WW `{qual['ww_jc']['ww_prob_sum_max_err']:.2e}`、JC `{qual['ww_jc']['jc_prob_sum_max_err']:.2e}`、Prior_V2 `{qual['ww_jc']['prior_v2_prob_sum_max_err']:.2e}`；`close + blowout = 1` 误差 `{qual['ww_jc']['close_plus_blowout_err_ww']:.2e}`（确认二者严格互补，仅注 `close`）。",
        f"- 时点合法性：`cutoff_1900_utc < kickoff_utc`={qual['ww_jc']['cutoff_1900_strictly_before_ko']}、`ready_ns > ko_ns`={qual['ww_jc']['ready_ns_strictly_after_ko']}（最小完赛冲刷延迟 `{qual['ww_jc']['min_ready_delay_minutes']} min`）。",
        f"- 盘口方向校验：`Corr(mu_prior, -ah_line_1900_home) = {qual['ww_jc']['corr_mu_prior_vs_neg_ah_line_1900']:+.6f}`（确认主让为负，辅助残差为 `mu_model + ah_line_home`）。",
        f"- **19:00 同刻交集（R5+ & hk>=0.76）**：Early 合格池共 `{qual['overlap']['early_elig_matches']}` 场（Dev `{qual['overlap']['dev_matches']}` 场 / 26-27 `{qual['overlap']['ref_matches']}` 场），与 `denoise_oof` 有效交集 **`{qual['overlap']['matched_valid_matches']}` 场（覆盖率 `{qual['overlap']['coverage_pct']:.2f}%`）**；缺失 `{qual['overlap']['missing_matches']}` 场已按预设规则回退 `A0`（同时报告共同样本与全样本）。",
        f"- 真盘 / 推算盘分账（Early 合格池 Dev 行数）：`observed = {qual['overlap']['dev_observed_rows']}` 行、`model_derived = {qual['overlap']['dev_derived_rows']}` 行；现役 Early 合法产品池（去 `watchlist_6` + `early_drop_derived_corner`）**不含任何 W1 有方向角球玩法**（6 个有方向角球 100% 落在产品池外），故 W1 必须区分「研究池预测力」与「现役早盘产品适用性」。",
        "",
        "## 二、信号相关性与独立性体检（§3）",
        "",
        "| 指标对（Fixture 级 Dev 3 季） | Pearson r | Spearman ρ | 说明 |",
        "| :--- | ---: | ---: | :--- |",
        f"| `WW-W1` vs `JC-W1` | {corrs['ww_w1_vs_jc_w1']['pearson']:+.4f} | {corrs['ww_w1_vs_jc_w1']['spearman']:+.4f} | 非线性集成 vs 线性净胜球残差重合度 |",
        f"| `WW-W2` vs `JC-W2` | {corrs['ww_w2_vs_jc_w2']['pearson']:+.4f} | {corrs['ww_w2_vs_jc_w2']['spearman']:+.4f} | 非线性集成 vs 线性胶着度残差重合度 |",
        f"| `WW-W1` vs `WW-W2` | {corrs['ww_w1_vs_ww_w2']['pearson']:+.4f} | {corrs['ww_w1_vs_ww_w2']['spearman']:+.4f} | 两路信号在场次级是否独立 |",
        f"| `JC-W1` vs `JC-W2` | {corrs['jc_w1_vs_jc_w2']['pearson']:+.4f} | {corrs['jc_w1_vs_jc_w2']['spearman']:+.4f} | 线性版两路信号独立性 |",
        f"| `WW-W2` vs `WW-balance`（辅助） | {corrs['ww_w2_vs_ww_balance']['pearson']:+.4f} | {corrs['ww_w2_vs_ww_balance']['spearman']:+.4f} | `close` 与 `1-|ph-pa|` 同源性 |",
        f"| `score_raw_odd` vs `sig_ww_w1`（角球目标池） | {corrs['base_vs_ww_w1_corner']['pearson']:+.4f} | {corrs['base_vs_ww_w1_corner']['spearman']:+.4f} | 与现役原分条件相关性 |",
        f"| `score_raw_odd` vs `sig_ww_w2`（大小牌目标池） | {corrs['base_vs_ww_w2_card']['pearson']:+.4f} | {corrs['base_vs_ww_w2_card']['spearman']:+.4f} | 与现役原分条件相关性 |",
        "",
        "## 三、阶段一：纯模型独立增量检验（§6，零业务策略）",
        "",
        "### 3.1 目标池因果正交残差 IC 与比赛级块置换负控（控原分 / 盘口 / 港水 / 玩法方向 / 联赛×周 / 报价来源）",
        "",
        "| 信号与目标池 | Dev 样本(行/场) | 残差偏 IC | 23-24 | 24-25 | 25-26 | 26-27(只读) | 置换双侧 p | Holm 校正 p | 置换次数 |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for key, label in (
        ("ww_w1_corner_all", "WW-W1 → 全部6有方向角球"),
        ("ww_w1_corner_single", "WW-W1 → 4单边角球* (derived)"),
        ("ww_w1_corner_hcap", "WW-W1 → 全场让角 (observed)"),
        ("jc_w1_corner_all", "JC-W1 → 全部6有方向角球"),
        ("jc_w1_corner_single", "JC-W1 → 4单边角球* (derived)"),
        ("ww_w1_ah_aux_corner", "辅助：WW-W1(对19:00让球线) → 角球"),
        ("ww_w2_card_line", "WW-W2 → 全场大小牌 card_line (主)"),
        ("jc_w2_card_line", "JC-W2 → 全场大小牌 card_line (主)"),
        ("ww_w2_card_all", "辅助：WW-W2 → 全/半场大小牌"),
        ("ww_bal_card_line", "敏感性：WW-balance → card_line"),
        ("ww_w1_ctrl_w2_corner", "互控：WW-W1(控W2) → 角球"),
        ("ww_w2_ctrl_w1_card", "互控：WW-W2(控W1) → card_line"),
        ("ww_w12_joint_all20", "联合：WW-W1+W2 → 全20池"),
        ("jc_w12_joint_all20", "联合：JC-W1+W2 → 全20池"),
    ):
        r = s1["orthogonal_residual_tests"].get(key, {})
        if "resid_ic_dev" not in r:
            continue
        bs = r.get("by_season", {})
        s23 = bs.get("2023-24", {}).get("resid_ic", float("nan"))
        s24 = bs.get("2024-25", {}).get("resid_ic", float("nan"))
        s25 = bs.get("2025-26", {}).get("resid_ic", float("nan"))
        s26 = bs.get("2026-27", {}).get("resid_ic", float("nan"))
        hp = s1["holm_p_values"].get(key, "—")
        hp_s = f"{hp:.4f}" if isinstance(hp, (int, float)) else str(hp)
        lines.append(
            f"| {label} | {r['n_rows_dev']} / {r['n_matches_dev']} | {r['resid_ic_dev']:+.5f} | {s23:+.5f} | {s24:+.5f} | {s25:+.5f} | {s26:+.5f} | {r['perm_p_two_sided']:.4f} | {hp_s} | {r['n_perm']} |"
        )

    lines.extend([
        "",
        "### 3.2 全 20 研究池与 Early 合法池：因果校准 Proper Score 与严格等量裸选 Top-K",
        "",
        f"注：全 20 研究池锁定 `K = {s1['topk_all20']['A0']['k_dev']}`（ref `K = {s1['topk_all20']['A0']['k_ref']}`）；Early 合法池锁定 `K = {s1['topk_early_legal']['A0']['k_dev']}`（即现役 `A0` 自然出单数）。",
        "",
        "| 实验臂（全20研究池） | Dev IC | 因果LL(不败) | 因果Brier | Top-K不败率 | Δ不败 | 去走胜率 | 纯unit | Δ纯u (95% CI) | 同场翻转 | 26/27不败/纯u |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | :---: |",
    ])
    for arm in ALL_ARMS:
        ps = s1["proper_scores_all20"][arm]["Dev"]
        tk = s1["topk_all20"][arm]
        ic = s1["rank_ic_all20"][arm]["Dev"]
        ci = tk["paired_bootstrap"]["ci95_pure_u"]
        r26 = tk["ref_2627"]
        lines.append(
            f"| `{arm}` | {ic:+.5f} | {ps['ll_unb']:.6f} | {ps['brier_unb']:.6f} | {tk['dev']['unbeaten_rate']:.2f}% | {tk['delta_unb_pp']:+.2f}pp | {tk['dev']['no_push_win_rate']:.2f}% | {tk['dev']['pure_unit']:+.1f} | {tk['delta_pure_unit']:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}] | {tk['same_match_flipped']} | {r26['unbeaten_rate']:.1f}%/{r26['pure_unit']:+.1f} |"
        )

    lines.extend([
        "",
        "| 实验臂（Early合法产品池） | Dev IC | 因果LL(不败) | 因果Brier | Top-K不败率 | Δ不败 | 去走胜率 | 纯unit | Δ纯u (95% CI) | 新增/移除 | 26/27不败/纯u |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |",
    ])
    for arm in ALL_ARMS:
        ps = s1["proper_scores_early_legal"][arm]["Dev"]
        tk = s1["topk_early_legal"][arm]
        ic = s1["rank_ic_early_legal"][arm]["Dev"]
        ci = tk["paired_bootstrap"]["ci95_pure_u"]
        r26 = tk["ref_2627"]
        lines.append(
            f"| `{arm}` | {ic:+.5f} | {ps['ll_unb']:.6f} | {ps['brier_unb']:.6f} | {tk['dev']['unbeaten_rate']:.2f}% | {tk['delta_unb_pp']:+.2f}pp | {tk['dev']['no_push_win_rate']:.2f}% | {tk['dev']['pure_unit']:+.1f} | {tk['delta_pure_unit']:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}] | +{tk['added_count']}/-{tk['removed_count']} | {r26['unbeaten_rate']:.1f}%/{r26['pure_unit']:+.1f} |"
        )

    lines.extend([
        "",
        "### 3.3 细分 5 池等量裸选 Top-K 摘要（角球目标池 / 牌盘目标池 / 真报价 observed / 推算盘 derived / 4单边角球*）",
        "",
        "| 分池 (锁死K) | A0 不败/纯u | A1(WW-W1) Δ | A2(WW-W2) Δ | A3(WW-W1+2) Δ | B1(JC-W1) Δ | B2(JC-W2) Δ | B3(JC-W1+2) Δ | C0(校准) Δ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for pool_key, pool_name in (
        ("w1_corner_target", "角球目标池(6盘)"),
        ("w1_single_corner", "4单边角球*(derived)"),
        ("w2_card_target", "牌盘目标池(card_line)"),
        ("observed", "纯真报价 observed"),
        ("derived", "推算盘 derived"),
    ):
        pdict = s1["subpool_topk"][pool_key]
        a0m = pdict["A0"]["dev"]
        row = [f"{pool_name} (K={pdict['A0']['k_dev']})", f"{a0m['unbeaten_rate']:.2f}%/{a0m['pure_unit']:+.1f}"]
        for arm in ("A1", "A2", "A3", "B1", "B2", "B3", "C0"):
            d = pdict[arm]
            row.append(f"{d['delta_unb_pp']:+.2f}pp/{d['delta_pure_unit']:+.1f}")
        lines.append("| " + " | ".join(row) + " |")

    lines.extend([
        "",
        "## 四、跨时刻归因拆解：19:00 早盘残差 vs 19:00→终盘移盘（§4）",
        "",
        f"- 恒等式校验：`cross_sig = early_resid - mkt_move_home` 最大误差 `{ct['identity_max_err']:.2e}`（配对场次 `{ct['matched_matches']}` 场）。",
        f"- 方差拆解：`Var(cross_sig) = {ct['dev_variance_decomposition']['var_cross_sig']:.5f}`，`Var(early_resid) = {ct['dev_variance_decomposition']['var_early_resid']:.5f}`，`Var(mkt_move) = {ct['dev_variance_decomposition']['var_mkt_move']:.5f}`（移盘方差占混合信号方差 `{ct['dev_variance_decomposition']['move_var_ratio_to_cross']*100:.1f}%`）。",
        f"- 相关性：`Corr(cross, early_resid) = {ct['dev_fixture_corr']['cross_vs_early_resid']:+.4f}`，`Corr(cross, -mkt_move) = {ct['dev_fixture_corr']['cross_vs_neg_mkt_move']:+.4f}`，`Corr(early_resid, mkt_move) = {ct['dev_fixture_corr']['early_resid_vs_mkt_move']:+.4f}`。",
        "",
        "| 临盘有方向角球池信号分量（原始 IC，closing_proxy 仅作归因） | Dev | 23-24 | 24-25 | 25-26 | 26-27(只读) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for k, vals in ct["live_corner_target_ic_raw"].items():
        lines.append(
            f"| `{k}` | {vals['Dev']:+.5f} | {vals['2023-24']:+.5f} | {vals['2024-25']:+.5f} | {vals['2025-26']:+.5f} | {vals['2026-27']:+.5f} |"
        )

    lines.extend([
        "",
        "## 五、重点专项：分数尺度、协方差、zpen 与旧阈值不适配（§8）",
        "",
        "| 实验臂（全20原分 / Early合法池z030） | 原分 std | P95 | P99 | 反对称误差 | >=1.85 通过率 | 等量覆盖阈值 | Top 2% 不败 / 去走 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for arm in ("A0", "A1", "A2", "A3", "B1", "B2", "B3", "C0"):
        r = sc["raw_all20"][arm]
        t2 = r["tail_top2pct"]
        lines.append(
            f"| `{arm}` (all20 raw) | {r['std']:.4f} | {r['p95']:.4f} | {r['p99']:.4f} | {r['max_antisym_err']:.2e} | {r['pass_rate_at_185_pct']:.3f}% | {r['equal_coverage_threshold']:.4f} | {t2['unb']:.2f}% / {t2['no_push_win']:.2f}% |"
        )

    zd = sc["zpen_semantic_diag"]
    lines.extend([
        "",
        f"- **zpen 语义检查**：原始 `unit_zpen*0.30` 均值 `{zd['orig_zpen_030']['mean']:.4f}`（P95 `{zd['orig_zpen_030']['p95']:.4f}`）；若将 `W1/W2` 混入后再重算 `zpen`，`A3` 重算惩罚与原 `zpen` 相关 `{zd['recomp_A3_zpen_030']['corr_with_orig']:.4f}`、最大偏差 `{zd['recomp_A3_zpen_030']['max_abs_diff']:.4f}`；`C0` 相关 `{zd['recomp_C0_zpen_030']['corr_with_orig']:.4f}`、最大偏差 `{zd['recomp_C0_zpen_030']['max_abs_diff']:.4f}`。因 W1/W2 为全场比赛级信号而非半全场分歧信号，正统口径应保持原 `zpen` 不被外部信号稀释，同时在 LOO 中核验重算 `zpen` 的差异。",
        "",
        "## 六、阶段二：五列对决、等预算嵌套前向适配与 LOO（§7）",
        "",
        f"- **A/A 现役锚点核验（Early 合法池 `A0 + P0: z0.30 @ 1.85 + 停推算角`）**：Dev **`{s2['anchor_A0_P0_early_legal']['dev']['bets']}` 单**，不败率 **`{s2['anchor_A0_P0_early_legal']['dev']['unbeaten_rate']:.2f}%`**，去走胜率 `{s2['anchor_A0_P0_early_legal']['dev']['no_push_win_rate']:.2f}%`，纯 `unit` **`{s2['anchor_A0_P0_early_legal']['dev']['pure_unit']:+.1f}`**，纯回撤 `{s2['anchor_A0_P0_early_legal']['dev']['pure_unit_max_dd']:.1f}`，港水 ROI `{s2['anchor_A0_P0_early_legal']['dev']['hk_roi']:+.2f}%`；26/27 `{s2['anchor_A0_P0_early_legal']['ref_2627']['bets']}` 单 `{s2['anchor_A0_P0_early_legal']['ref_2627']['unbeaten_rate']:.2f}% / {s2['anchor_A0_P0_early_legal']['ref_2627']['pure_unit']:+.1f}u`（与 `EXP-V34-NORTHSTAR-VERIFY` 714 单 / 65.55% / +166.0u 逐位一致）。",
        "",
        "### 6.1 现役 Early 合法池（含 `early_drop_derived_corner`）：旧专武 P0 vs 5档/15档等预算嵌套前向（外层 24/25+25/26）",
        "",
        "| 臂 | 全Dev旧P0(注/不败/纯u/DD) | 5档A*外层 | 5档B*外层 | 5档Δ(B*-A*) | 15档(thr×zpen)B*外层 | 15档Δ(B*-A*) | 26/27只读(B* vs A*) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for arm in ("A1", "A2", "A3", "B1", "B2", "B3", "C0", "P0"):
        lp = s2["legacy_p0_early_legal"][arm]["dev"]
        n5 = s2["nested_5grid_early_legal"][arm]
        a5, b5 = n5["A_star"], n5["B_star"]
        r26a = n5["ref_2627"]["A_star"]
        r26b = n5["ref_2627"]["B_star"]
        if arm in s2["nested_15grid_early_legal"]:
            n15 = s2["nested_15grid_early_legal"][arm]
            a15, b15 = n15["A_star"], n15["B_star"]
            c15 = f"{b15['bets']}单/{b15['unbeaten_rate']:.2f}%/{b15['pure_unit']:+.1f}u/DD{b15['pure_unit_max_dd']:.1f}"
            d15 = f"{b15['unbeaten_rate']-a15['unbeaten_rate']:+.2f}pp/{b15['pure_unit']-a15['pure_unit']:+.1f}u"
        else:
            c15, d15 = "同A0", "0.00pp/0.0u"
        lines.append(
            f"| `{arm}` | {lp['bets']}/{lp['unbeaten_rate']:.2f}%/{lp['pure_unit']:+.1f}/DD{lp['pure_unit_max_dd']:.1f} | {a5['bets']}/{a5['unbeaten_rate']:.2f}%/{a5['pure_unit']:+.1f} | {b5['bets']}/{b5['unbeaten_rate']:.2f}%/{b5['pure_unit']:+.1f} | {b5['unbeaten_rate']-a5['unbeaten_rate']:+.2f}pp/{b5['pure_unit']-a5['pure_unit']:+.1f}u | {c15} | {d15} | {r26b['unbeaten_rate']:.1f}%({r26b['pure_unit']:+.1f}) vs {r26a['unbeaten_rate']:.1f}%({r26a['pure_unit']:+.1f}) |"
        )

    lines.extend([
        "",
        "### 6.2 放开推算角研究池（全20池仅去 `watchlist_6`，允许 W1 单边角球参与竞争）：旧P0 vs 嵌套前向（外层 24/25+25/26）",
        "",
        "| 臂 | 全Dev旧P0(注/不败/纯u/DD) | 5档A*外层 | 5档B*外层 | 5档Δ(B*-A*) | 15档B*外层 | 15档Δ(B*-A*) | 26/27只读(B* vs A*) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for arm in ("A1", "A2", "A3", "B1", "B2", "B3", "C0", "P0"):
        lp = s2["legacy_p0_all20_watch6"][arm]["dev"]
        n5 = s2["nested_5grid_all20_watch6"][arm]
        a5, b5 = n5["A_star"], n5["B_star"]
        r26a = n5["ref_2627"]["A_star"]
        r26b = n5["ref_2627"]["B_star"]
        if arm in s2["nested_15grid_all20_watch6"]:
            n15 = s2["nested_15grid_all20_watch6"][arm]
            a15, b15 = n15["A_star"], n15["B_star"]
            c15 = f"{b15['bets']}/{b15['unbeaten_rate']:.2f}%/{b15['pure_unit']:+.1f}/DD{b15['pure_unit_max_dd']:.1f}"
            d15 = f"{b15['unbeaten_rate']-a15['unbeaten_rate']:+.2f}pp/{b15['pure_unit']-a15['pure_unit']:+.1f}u"
        else:
            c15, d15 = "—", "—"
        lines.append(
            f"| `{arm}` | {lp['bets']}/{lp['unbeaten_rate']:.2f}%/{lp['pure_unit']:+.1f}/DD{lp['pure_unit_max_dd']:.1f} | {a5['bets']}/{a5['unbeaten_rate']:.2f}%/{a5['pure_unit']:+.1f} | {b5['bets']}/{b5['unbeaten_rate']:.2f}%/{b5['pure_unit']:+.1f} | {b5['unbeaten_rate']-a5['unbeaten_rate']:+.2f}pp/{b5['pure_unit']-a5['pure_unit']:+.1f}u | {c15} | {d15} | {r26b['unbeaten_rate']:.1f}%({r26b['pure_unit']:+.1f}) vs {r26a['unbeaten_rate']:.1f}%({r26a['pure_unit']:+.1f}) |"
        )

    lines.extend([
        "",
        "### 6.3 逐插件 LOO 拆账（放开推算角研究池 Dev 3 季）",
        "",
        "| LOO 节点 | 注数 | 不败率 | 去走胜率 | 纯 unit | 纯回撤 | 连黑 | 港水 ROI | 真盘 / 星盘纯 u |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for k, m in s2["loo_all20_watch6"].items():
        lines.append(
            f"| `{k}` | {m['bets']} | {m['unbeaten_rate']:.2f}% | {m['no_push_win_rate']:.2f}% | {m['pure_unit']:+.1f} | {m['pure_unit_max_dd']:.1f} | {m['max_loss_streak']} | {m['hk_roi']:+.2f}% | {m['observed_pure_unit']:+.1f} / {m['derived_pure_unit']:+.1f} |"
        )

    lines.extend([
        "",
        "## 七、最终裁决矩阵与架构合并判断（§10–§11）",
        "",
        f"- **阶段一裸模裁决**：`W1` = **`{verdicts['stage1_w1']}`**｜`W2` = **`{verdicts['stage1_w2']}`**｜`W1+W2 联合` = **`{verdicts['stage1_joint']}`**",
        f"- **最终总裁决**：**`{verdicts['final_verdict']}`**",
        f"- **核心依据**：{verdicts['rationale']}",
        "",
        "### 对未来模型合并及瘦身（§11）的客观回答",
        "",
    ])
    for item in verdicts["architecture_implications"]:
        lines.append(f"- {item}")

    lines.extend([
        "",
        "### 未完成或客观无法验证事项",
        "",
        "- 历史 `EXP-V34-CROSS-MARKET-L1` 的临时 W1/W2/J1 代码未入库，故无法比特级还原当时参数，本次结论针对严格 19:00 同刻重新定义的 W1/W2/W1+W2 候选。",
        "- `2026-27` 已在过往研究中多次查看，仅作只读压测参考而非首次盲测；若未来拟翻案必须在新成熟赛季或补库后扩充的历史独立窗验证。",
        "- 本次仅评估零重训后融合（基于已有 55 列 7 档概率残差），不等价于重新训练全新端到端共享网络或特征级重训；但不代表在无裸模信号时值得重训。",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    _set_below_normal_priority()
    t_start = time.perf_counter()
    print("[0/6] EXP-V35-W12-POLICY-AUDIT 启动：核查 Git 与数据指纹...", flush=True)
    git_info = _git_info()
    active = json.loads(eb.ACTIVE_PATH.read_text(encoding="utf-8-sig"))
    watch6 = frozenset(active.get("watchlist_only_markets") or [])

    fingerprints = {
        "denoise_oof": _file_sha256(DENOISE_OOF_PATH),
        "base_cache": _file_sha256(BASE_CACHE_PATH),
        "odds_cache": _file_sha256(ODDS_CACHE_PATH),
        "early_ds": _file_sha256(eb.EARLY_DS),
    }

    print("[1/6] 回放 Early 19:00 (F1_tree75) 与 Live J1 (F0_eq6) 36 窗 OOF...", flush=True)
    early_oof, early_info = _replay_oof_with_weights(
        eb.EARLY_OOF_DIR, eb.EARLY_NAME, eb.EARLY_DS,
        family_weights=V34_EARLY_CLEAN.family_weights,
        default_zpen=0.30,
        track_label="early_1900_v34",
    )
    live_oof, live_info = _replay_oof_with_weights(
        eb.J1_OOF_DIR, eb.J1_NAME, eb.J1_DS,
        family_weights=V34_LIVE_CLEAN.family_weights,
        default_zpen=0.15,
        track_label="live_j1_v34",
    )

    print("[2/6] 加载 WW/JC 55 列 7 档 OOF 并严格因果复原 19:00 Prior_V2...", flush=True)
    ww_jc_df, ww_qual = _load_ww_jc_and_prior()

    # 合并 Early OOF 与 WW/JC 19:00 预测，构建基础合格池（R5+ & hk>=0.76）
    early_merged = early_oof.merge(
        ww_jc_df.drop(columns=["cutoff_1900_utc"]),
        on="match_id", how="left", validate="many_to_one",
    )
    early_merged = _map_directional_signals(early_merged)

    # 精确识别早盘停推算角对应的 market 集合并做逐行等价断言（零平行副本）
    dc_mask_all = _is_derived_corner_mask(early_merged)
    derived_corner_markets = frozenset(early_merged.loc[dc_mask_all, "market"].astype(str).unique().tolist())
    assert early_merged["market"].astype(str).isin(derived_corner_markets).equals(dc_mask_all), "推算角中文名与掩码未精确等价"
    early_excluded = watch6 | derived_corner_markets

    # 严格因果构造全部实验臂分数（A0..C0, P0）
    early_scored, scale_info = _apply_causal_fusion_and_scales(early_merged, alpha=ALPHA_W1_STAGE1, beta=BETA_W2_STAGE1, seed=SEED)
    elig_all = filter_eligible_candidates(early_scored, pool="all_20", min_season_round=5, min_hk=0.76)

    # 核查交集与缺失原因
    dev_elig = elig_all.loc[elig_all["season"].astype(str).isin(DEV_SEASONS)]
    ref_elig = elig_all.loc[elig_all["season"].astype(str).eq(REFERENCE_SEASON)]
    uniq_elig_m = elig_all[["match_id", "season", "ww_valid"]].drop_duplicates("match_id")
    matched_valid_m = int(uniq_elig_m["ww_valid"].fillna(False).sum())
    total_elig_m = int(len(uniq_elig_m))
    missing_m = total_elig_m - matched_valid_m
    overlap_by_season = {}
    for s, g in uniq_elig_m.groupby("season", sort=True):
        overlap_by_season[str(s)] = {
            "early_elig_matches": int(len(g)),
            "ww_valid_matches": int(g["ww_valid"].fillna(False).sum()),
            "missing_matches": int((~g["ww_valid"].fillna(False)).sum()),
        }

    overlap_info = {
        "early_elig_matches": total_elig_m,
        "dev_matches": int(dev_elig["match_id"].nunique()),
        "ref_matches": int(ref_elig["match_id"].nunique()),
        "matched_valid_matches": matched_valid_m,
        "missing_matches": missing_m,
        "coverage_pct": round(matched_valid_m / max(total_elig_m, 1) * 100.0, 2),
        "dev_observed_rows": int(dev_elig["price_origin"].eq("observed").sum()),
        "dev_derived_rows": int(dev_elig["price_origin"].eq("model_derived").sum()),
        "derived_corner_markets_excluded_in_early_legal": sorted(derived_corner_markets),
        "by_season": overlap_by_season,
    }
    print(f"  数据资格通过：Early R5+ 场次 {total_elig_m}，WW/JC 有效交集 {matched_valid_m} ({overlap_info['coverage_pct']}%)，缺失 {missing_m} 场", flush=True)

    # Fixture 级与条件相关性分析（Dev 3 季）
    dev_fixtures = dev_elig.loc[dev_elig["ww_valid"].fillna(False)].drop_duplicates("match_id")
    def _corr_pair(x: pd.Series, y: pd.Series) -> dict[str, float]:
        xv = pd.to_numeric(x, errors="coerce").to_numpy(dtype=np.float64)
        yv = pd.to_numeric(y, errors="coerce").to_numpy(dtype=np.float64)
        m = np.isfinite(xv) & np.isfinite(yv)
        return {
            "pearson": round(float(pearsonr(xv[m], yv[m]).statistic), 4),
            "spearman": round(float(spearmanr(xv[m], yv[m]).statistic), 4),
        }

    dev_corner_t = dev_elig.loc[dev_elig["market_key"].isin(W1_TARGET_MARKETS) & dev_elig["ww_valid"].fillna(False)]
    dev_card_t = dev_elig.loc[dev_elig["market_key"].isin(W2_PRIMARY_MARKETS) & dev_elig["ww_valid"].fillna(False)]
    corrs = {
        "ww_w1_vs_jc_w1": _corr_pair(dev_fixtures["ww_w1"], dev_fixtures["jc_w1"]),
        "ww_w2_vs_jc_w2": _corr_pair(dev_fixtures["ww_w2"], dev_fixtures["jc_w2"]),
        "ww_w1_vs_ww_w2": _corr_pair(dev_fixtures["ww_w1"], dev_fixtures["ww_w2"]),
        "jc_w1_vs_jc_w2": _corr_pair(dev_fixtures["jc_w1"], dev_fixtures["jc_w2"]),
        "ww_w2_vs_ww_balance": _corr_pair(dev_fixtures["ww_w2"], dev_fixtures["ww_balance"]),
        "base_vs_ww_w1_corner": _corr_pair(dev_corner_t["score_raw_odd"], dev_corner_t["sig_ww_w1"]),
        "base_vs_ww_w2_card": _corr_pair(dev_card_t["score_raw_odd"], dev_card_t["sig_ww_w2"]),
        "base_vs_jc_w1_corner": _corr_pair(dev_corner_t["score_raw_odd"], dev_corner_t["sig_jc_w1"]),
        "base_vs_jc_w2_card": _corr_pair(dev_card_t["score_raw_odd"], dev_card_t["sig_jc_w2"]),
    }

    print("[3/6] 阶段一：执行 7 池纯模型独立增量检验与比赛级块置换负控...", flush=True)
    # 共同有效子集（同时保留全量回退 A0 对照）
    elig_common = elig_all.loc[elig_all["ww_valid"].fillna(False)].copy()
    elig_all["sig_ww_w12_joint"] = elig_all["z_ww_w1"] + elig_all["z_ww_w2"]
    elig_all["sig_jc_w12_joint"] = elig_all["z_jc_w1"] + elig_all["z_jc_w2"]

    # 3.1 正交残差 IC 与比赛级置换负控
    ortho_tests: dict[str, Any] = {
        "ww_w1_corner_all": _causal_residual_ic_and_perm(elig_all.loc[elig_all["market_key"].isin(W1_TARGET_MARKETS)], "sig_ww_w1"),
        "ww_w1_corner_single": _causal_residual_ic_and_perm(elig_all.loc[elig_all["market_key"].isin(W1_SINGLE_CORNERS)], "sig_ww_w1"),
        "ww_w1_corner_hcap": _causal_residual_ic_and_perm(elig_all.loc[elig_all["market_key"].eq("corner_asian")], "sig_ww_w1"),
        "jc_w1_corner_all": _causal_residual_ic_and_perm(elig_all.loc[elig_all["market_key"].isin(W1_TARGET_MARKETS)], "sig_jc_w1"),
        "jc_w1_corner_single": _causal_residual_ic_and_perm(elig_all.loc[elig_all["market_key"].isin(W1_SINGLE_CORNERS)], "sig_jc_w1"),
        "ww_w1_ah_aux_corner": _causal_residual_ic_and_perm(elig_all.loc[elig_all["market_key"].isin(W1_TARGET_MARKETS)], "sig_ww_w1_ah_aux"),
        "ww_w2_card_line": _causal_residual_ic_and_perm(elig_all.loc[elig_all["market_key"].isin(W2_PRIMARY_MARKETS)], "sig_ww_w2"),
        "jc_w2_card_line": _causal_residual_ic_and_perm(elig_all.loc[elig_all["market_key"].isin(W2_PRIMARY_MARKETS)], "sig_jc_w2"),
        "ww_w2_card_all": _causal_residual_ic_and_perm(elig_all.loc[elig_all["market_key"].isin(W2_ALL_CARD_TOTALS)], "sig_ww_w2_all"),
        "ww_bal_card_line": _causal_residual_ic_and_perm(elig_all.loc[elig_all["market_key"].isin(W2_PRIMARY_MARKETS)], "sig_ww_bal_w2"),
        # 互控检验（W1 控 W2，W2 控 W1）
        "ww_w1_ctrl_w2_corner": _causal_residual_ic_and_perm(elig_all.loc[elig_all["market_key"].isin(W1_TARGET_MARKETS)], "sig_ww_w1", extra_control_col="ww_w2"),
        "ww_w2_ctrl_w1_card": _causal_residual_ic_and_perm(elig_all.loc[elig_all["market_key"].isin(W2_PRIMARY_MARKETS)], "sig_ww_w2", extra_control_col="ww_w1"),
        # 全池条件联合信号
        "ww_w12_joint_all20": _causal_residual_ic_and_perm(elig_all, "sig_ww_w12_joint"),
        "jc_w12_joint_all20": _causal_residual_ic_and_perm(elig_all, "sig_jc_w12_joint"),
    }

    # 预注册 6 臂主族 Holm 校正
    primary_family_p = {
        k: ortho_tests[k]["perm_p_two_sided"]
        for k in ("ww_w1_corner_all", "ww_w2_card_line", "ww_w12_joint_all20", "jc_w1_corner_all", "jc_w2_card_line", "jc_w12_joint_all20")
        if "perm_p_two_sided" in ortho_tests[k]
    }
    holm_p = _holm_adjust(primary_family_p)

    # 3.2 确定事前锁死的 K（现役 A0 在对应池子自然 1.85 门槛下的 Dev / Ref 注数）
    def _natural_k(df_pool: pd.DataFrame, excl: frozenset[str], thr: float = 1.85) -> tuple[int, int]:
        pol = SelectorPolicy(pool="all_20", min_season_round=5, min_hk=0.76, regular_threshold=thr, watchlist=excl, match_cap=1)
        pk = select_official_variants(df_pool, [("a0", "pol_A0_z030", excl)], policy=pol, prepared=True)["a0"]
        kd = int(pk["season"].astype(str).isin(DEV_SEASONS).sum())
        kr = int(pk["season"].astype(str).eq(REFERENCE_SEASON).sum())
        return max(kd, 100), max(kr, 10)

    k_all20_dev, k_all20_ref = _natural_k(elig_all, frozenset())
    k_legal_dev, k_legal_ref = _natural_k(elig_all, early_excluded)

    # 3.3 全 20 池与 Early 合法池的 Rank IC、因果 Proper Score、Top-K（完整样本）及共同样本对照
    rank_ic_all20: dict[str, Any] = {}
    rank_ic_legal: dict[str, Any] = {}
    proper_all20: dict[str, Any] = {}
    proper_legal: dict[str, Any] = {}
    topk_all20: dict[str, Any] = {}
    topk_legal: dict[str, Any] = {}
    topk_all20_common: dict[str, Any] = {}

    legal_only_df = elig_all.loc[~elig_all["market"].astype(str).isin(early_excluded)].copy()
    for arm in ALL_ARMS:
        sc_col = f"raw_{arm}"
        # Rank IC
        def _ric(d: pd.DataFrame) -> dict[str, Any]:
            dv = d.loc[d["season"].astype(str).isin(DEV_SEASONS)]
            rf = d.loc[d["season"].astype(str).eq(REFERENCE_SEASON)]
            out_r = {
                "Dev": round(float(spearmanr(dv[sc_col], dv["unit"]).statistic), 5),
                "2026-27": round(float(spearmanr(rf[sc_col], rf["unit"]).statistic), 5),
            }
            for sc_s in DEV_SEASONS:
                ss = d.loc[d["season"].astype(str).eq(sc_s)]
                out_r[sc_s] = round(float(spearmanr(ss[sc_col], ss["unit"]).statistic), 5)
            return out_r

        rank_ic_all20[arm] = _ric(elig_all)
        rank_ic_legal[arm] = _ric(legal_only_df)

        ps_a = _causal_proper_scores(elig_all, sc_col)
        ps_a.pop("_p_unb_dev", None)
        proper_all20[arm] = ps_a

        ps_l = _causal_proper_scores(legal_only_df, sc_col)
        ps_l.pop("_p_unb_dev", None)
        proper_legal[arm] = ps_l

        topk_all20[arm] = _evaluate_topk_bare(elig_all, sc_col, "raw_A0", k_dev=k_all20_dev, k_ref=k_all20_ref)
        topk_legal[arm] = _evaluate_topk_bare(elig_all, sc_col, "raw_A0", k_dev=k_legal_dev, k_ref=k_legal_ref, excluded=early_excluded)
        if arm in ("A0", "A3", "B3", "C0"):
            topk_all20_common[arm] = _evaluate_topk_bare(elig_common, sc_col, "raw_A0", k_dev=k_all20_dev, k_ref=k_all20_ref)

    # 3.4 细分 5 池等量裸选 Top-K（固定覆盖率：角球/单边角/牌盘按 20% 场次覆盖，observed/derived 按自然锚点）
    subpool_defs = {
        "w1_corner_target": (elig_all.loc[elig_all["market_key"].isin(W1_TARGET_MARKETS)].copy(), 450, 45),
        "w1_single_corner": (elig_all.loc[elig_all["market_key"].isin(W1_SINGLE_CORNERS)].copy(), 400, 40),
        "w2_card_target": (elig_all.loc[elig_all["market_key"].isin(W2_PRIMARY_MARKETS)].copy(), 450, 45),
        "observed": (elig_all.loc[elig_all["price_origin"].eq("observed")].copy(), 500, 50),
        "derived": (elig_all.loc[elig_all["price_origin"].eq("model_derived")].copy(), 500, 50),
    }
    subpool_topk: dict[str, dict[str, Any]] = {}
    for pk_name, (sub_df, kd, kr) in subpool_defs.items():
        subpool_topk[pk_name] = {
            arm: _evaluate_topk_bare(sub_df, f"raw_{arm}", "raw_A0", k_dev=kd, k_ref=kr)
            for arm in ALL_ARMS
        }

    print("[4/6] 执行 §4 跨时刻移盘归因拆解与 §8 分数尺度 / zpen 专项诊断...", flush=True)
    cross_time = _cross_time_attribution(live_oof, early_oof, ww_jc_df)
    scale_diag = _scale_and_zpen_diagnostics(elig_all, early_excluded=early_excluded, early_regular_thr=1.85)

    print("[5/6] 阶段二：复用 selector + auto_adapt 执行五列对决、等预算嵌套前向适配与 LOO...", flush=True)
    stage2 = _run_early_policy_adapt_and_loo(elig_all, early_excluded=early_excluded, watch6=watch6, active=active)

    # 自动严格依据证据生成各阶段裁决（绝不偏袒任何一方）
    def _judge_signal(res_dict: Mapping[str, Any], topk_dict: Mapping[str, Any], *, is_product_excluded: bool = False) -> str:
        ic = float(res_dict.get("resid_ic_dev", 0.0))
        p2 = float(res_dict.get("perm_p_two_sided", 1.0))
        bs = res_dict.get("by_season", {})
        pos_seasons = sum(1 for s in DEV_SEASONS if bs.get(s, {}).get("resid_ic", 0.0) > 0.0)
        tk_du = float(topk_dict.get("delta_pure_unit", 0.0))
        tk_dunb = float(topk_dict.get("delta_unb_pp", 0.0))
        if p2 <= 0.05 and ic > 0.005 and pos_seasons >= 2 and tk_du > 0.0 and tk_dunb >= 0.0:
            return "RESEARCH_ONLY" if is_product_excluded else "PASS_TO_POLICY"
        if ic <= 0.003 and tk_du <= 0.0 and p2 > 0.15:
            return "REJECT"
        return "INCONCLUSIVE"

    v_w1 = _judge_signal(ortho_tests["ww_w1_corner_all"], subpool_topk["w1_corner_target"]["A1"], is_product_excluded=True)
    v_w2 = _judge_signal(ortho_tests["ww_w2_card_line"], subpool_topk["w2_card_target"]["A2"], is_product_excluded=False)
    v_joint = _judge_signal(ortho_tests["ww_w12_joint_all20"], topk_all20["A3"], is_product_excluded=False)

    # 综合总裁决矩阵（严格按 §10 表）
    # 看联合臂 A3/C0 与最优单臂在裸模、旧专武、新专武上的客观方向
    a3_bare_up = (topk_all20["A3"]["delta_pure_unit"] > 0.0 and topk_all20["A3"]["delta_unb_pp"] > 0.0 and ortho_tests["ww_w12_joint_all20"]["perm_p_two_sided"] <= 0.05)
    c0_leg_old_up = (stage2["legacy_p0_early_legal"]["C0"]["dev"]["unbeaten_rate"] > stage2["legacy_p0_early_legal"]["A0"]["dev"]["unbeaten_rate"] and stage2["legacy_p0_early_legal"]["C0"]["dev"]["pure_unit"] >= stage2["legacy_p0_early_legal"]["A0"]["dev"]["pure_unit"])
    c0_leg_new_up = (stage2["nested_5grid_early_legal"]["C0"]["B_star"]["unbeaten_rate"] > stage2["nested_5grid_early_legal"]["C0"]["A_star"]["unbeaten_rate"] + 0.30 and stage2["nested_5grid_early_legal"]["C0"]["B_star"]["pure_unit"] >= stage2["nested_5grid_early_legal"]["C0"]["A_star"]["pure_unit"])

    if a3_bare_up and (not c0_leg_old_up) and c0_leg_new_up:
        final_v = "POLICY_MISMATCH"
    elif a3_bare_up and c0_leg_old_up and c0_leg_new_up:
        final_v = "PASS_CANDIDATE"
    elif a3_bare_up and (not c0_leg_new_up):
        final_v = "PREDICTIVE_NO_PRODUCT_VALUE"
    elif v_w1 == "RESEARCH_ONLY" and v_w2 != "PASS_TO_POLICY":
        final_v = "RESEARCH_ONLY"
    elif (v_w1 == "REJECT" and v_w2 == "REJECT" and v_joint == "REJECT") or ((not a3_bare_up) and (not c0_leg_new_up)):
        final_v = "REJECT" if (v_joint == "REJECT" or (v_w1 == "REJECT" and v_w2 == "REJECT")) else "INCONCLUSIVE"
    else:
        final_v = "INCONCLUSIVE"

    rationale = (
        f"WW-W1 角球目标池残差偏 IC={ortho_tests['ww_w1_corner_all']['resid_ic_dev']:+.5f} (p={ortho_tests['ww_w1_corner_all']['perm_p_two_sided']:.4f}, Top-K Δ={subpool_topk['w1_corner_target']['A1']['delta_unb_pp']:+.2f}pp/{subpool_topk['w1_corner_target']['A1']['delta_pure_unit']:+.1f}u)；"
        f"WW-W2 card_line 残差偏 IC={ortho_tests['ww_w2_card_line']['resid_ic_dev']:+.5f} (p={ortho_tests['ww_w2_card_line']['perm_p_two_sided']:.4f}, Top-K Δ={subpool_topk['w2_card_target']['A2']['delta_unb_pp']:+.2f}pp/{subpool_topk['w2_card_target']['A2']['delta_pure_unit']:+.1f}u)；"
        f"WW-W1+W2 全20池联合残差偏 IC={ortho_tests['ww_w12_joint_all20']['resid_ic_dev']:+.5f} (p={ortho_tests['ww_w12_joint_all20']['perm_p_two_sided']:.4f}, Top-K Δ={topk_all20['A3']['delta_unb_pp']:+.2f}pp/{topk_all20['A3']['delta_pure_unit']:+.1f}u)；"
        f"Early 合法池 5档等预算嵌套前向 C0 B* vs A* 差值={stage2['nested_5grid_early_legal']['C0']['B_star']['unbeaten_rate'] - stage2['nested_5grid_early_legal']['C0']['A_star']['unbeaten_rate']:+.2f}pp / {stage2['nested_5grid_early_legal']['C0']['B_star']['pure_unit'] - stage2['nested_5grid_early_legal']['C0']['A_star']['pure_unit']:+.1f}u。"
    )

    arch_notes = [
        f"WW 与 JC 的 7 档净胜球信号相关性：W1 Pearson={corrs['ww_w1_vs_jc_w1']['pearson']:+.4f}，W2 Pearson={corrs['ww_w2_vs_jc_w2']['pearson']:+.4f}，两者底层高度同源还是互补以实测相关性与各自目标池残差 IC 为准。",
        f"W1 与 W2 场次级相关性：WW Pearson={corrs['ww_w1_vs_ww_w2']['pearson']:+.4f}，说明两路信号本身几乎正交，但在目标玩法上是否携带超越五大原分的独立信息需看上述条件残差 p 值。",
        "共享早盘特征管线（ADR-007 S1-A：合并 40 列重合特征预处理与统一打包入口、保留各自独立业务头）与『把 WW/JC 7 档输出直接作为跨玩法预测特征反补角球/牌盘』是两件独立的事；前者是无损工程瘦身，后者依赖跨玩法信息增量。",
    ]

    summary: dict[str, Any] = {
        "meta": {
            "experiment_id": "EXP-V35-W12-POLICY-AUDIT",
            "git": git_info,
            "seed": SEED,
            "fingerprints": fingerprints,
            "early_oof": early_info,
            "live_oof": live_info,
            "fusion_formula": {
                "W1": "mu_model - mu_prior, mu = sum(gd * p7), gd=[-3,-2,-1,0,1,2,3] (truncated tails)",
                "W2": "close_model - close_prior, close = p7[2]+p7[3]+p7[4] (gd in {-1,0,+1})",
                "stage1_weights": {"alpha_w1": ALPHA_W1_STAGE1, "beta_w2": BETA_W2_STAGE1},
                "C0_scale": "exact causal historical variance/covariance conservation: sd_S / sqrt(sd_S^2 + w^2*sd_Z^2 + 2*w*cov(S,Z))",
                "search_budget": {
                    "early_5grid": len(EARLY_THRESHOLD_GRID),
                    "early_15grid": len(EARLY_THRESHOLD_GRID) * len(EARLY_ZPEN_GRID),
                    "n_perm_fast": N_PERM_FAST,
                    "n_perm_deep": N_PERM_DEEP,
                    "n_boot": N_BOOT,
                },
            },
            "elapsed_sec": round(time.perf_counter() - t_start, 2),
        },
        "data_qualification": {
            "ww_jc": ww_qual,
            "overlap": overlap_info,
        },
        "signal_correlations": corrs,
        "causal_scale_history_tail": scale_info["window_scales"][-6:],
        "stage1_bare_model": {
            "orthogonal_residual_tests": ortho_tests,
            "holm_p_values": holm_p,
            "rank_ic_all20": rank_ic_all20,
            "rank_ic_early_legal": rank_ic_legal,
            "proper_scores_all20": proper_all20,
            "proper_scores_early_legal": proper_legal,
            "topk_all20": topk_all20,
            "topk_all20_common_sample": topk_all20_common,
            "topk_early_legal": topk_legal,
            "subpool_topk": subpool_topk,
        },
        "cross_time_attribution": cross_time,
        "scale_and_zpen_diagnostics": scale_diag,
        "stage2_policy_adapt": stage2,
        "verdicts": {
            "stage1_w1": v_w1,
            "stage1_w2": v_w2,
            "stage1_joint": v_joint,
            "final_verdict": final_v,
            "rationale": rationale,
            "architecture_implications": arch_notes,
        },
    }

    print("[6/6] 写入 summary.json 与 report.md...", flush=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8-sig")
    OUT_REPORT.write_text(_render_report(summary), encoding="utf-8")
    print(f"完成！总耗时 {summary['meta']['elapsed_sec']:.1f}s；最终裁决：{final_v}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

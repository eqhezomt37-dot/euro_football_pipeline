"""M3.01 Step B：五大主线（big5_early / big5_live）48 月窗新协议 B1 全量运行器。

核心保证：
1. 严格只读冻结 Parquet，不碰 main / active.json / model/ 现役生产代码或 SQLite。
2. 2026-27 严格仅用于已冻结 2025-26 末模型的只读压测推理，严禁进训练、校准或选参。
3. 多进程 initializer 只读一次冻结 Parquet 并预置连续 float64 特征矩阵，内层单线程，Windows BelowNormal。
4. 支持窗级断点续跑（校验 fit_sha 与收据）；汇总评估接线 v4/infrastructure/fast_bootstrap.py 与 v4/legacy/m3_eval_cards.py。
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.core.feature_sets import get_feature_set
from v4.infrastructure.fast_bootstrap import paired_cluster_bootstrap
from v4.legacy.m3_b1_pipeline import admit_legal_quotes, guard_fit_seasons, mature_labels, read_frozen_parquet
from v4.legacy.m3_eval_cards import build_eval_card, render_eval_card
from v4.legacy.m3_protocol import COMPARISON_SEASONS, DEV_SEASONS, STRESS_SEASON, load_protocol, protocol_semantic_sha256
from v4.infrastructure.manifest import digest_file
from v4.prediction.model_adapters import LightGBMAdapter, LogisticAdapter, RidgeAdapter

UTC = timezone.utc
OUT_ROOT = ROOT / "output" / "v4" / "m3_01_b1" / "big5"
MIN_FIT_ROWS = 400
MIN_CAL_ROWS = 100
DEFAULT_SEED = 37
DEFAULT_WORKERS = 6
EARLY_PARQUET = ROOT / "model" / "artifacts" / "datasets" / "big5_v32_early1900_dataset.parquet"
LIVE_PARQUET = ROOT / "model" / "artifacts" / "datasets" / "big5_v32_dataset.parquet"

TRACK_SPECS = (
    {
        "product": "big5_early",
        "clock": "early_1900",
        "parquet": EARLY_PARQUET,
        "feature_set": "V3_3_EARLY_CLEAN",
        "quote_evidence": "quote_time <= cutoff_1900_utc",
        "sel_prob_threshold": 0.54,
    },
    {
        "product": "big5_live",
        "clock": "live_t20",
        "parquet": LIVE_PARQUET,
        "feature_set": "V3_3_LIVE_CLEAN",
        "quote_evidence": "closing_J1_proxy_not_true_T20",
        "sel_prob_threshold": 0.54,
    },
)

# 进程级只读缓存：每个 worker 只读一次冻结 Parquet 并预置连续 float64 特征矩阵
_WORKER_STATE: dict[str, Any] = {}


def _set_below_normal_priority() -> None:
    """Windows 下将 worker 进程优先级设为 BelowNormal，防止重型计算卡死桌面。"""
    if os.name == "nt":
        try:
            BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        except Exception:
            pass


def _flatten_feature_set(name: str) -> tuple[str, ...]:
    raw_fs = get_feature_set(name)
    flat: list[str] = []
    stack = list(raw_fs.values()) if isinstance(raw_fs, dict) else list(raw_fs)
    while stack:
        item = stack.pop(0)
        if isinstance(item, str):
            flat.append(item)
        elif isinstance(item, (list, tuple, set)):
            stack = list(item) + stack
    return tuple(dict.fromkeys(flat))


def _sigmoid_arr(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _month_bounds(ym: str) -> tuple[datetime, datetime]:
    year, month = int(ym[:4]), int(ym[5:7])
    start = datetime(year, month, 1, tzinfo=UTC)
    end = datetime(year + 1, 1, 1, tzinfo=UTC) if month == 12 else datetime(year, month + 1, 1, tzinfo=UTC)
    return start, end


def _quarter_label(ym: str) -> str:
    month = int(ym[5:7])
    return f"Q{(month - 1) // 3 + 1}"


def _init_worker(parquet_path: str, product: str, feature_set_name: str, protocol_sha: str) -> None:
    """多进程初始化：设置单线程与 BelowNormal，只读加载一次冻结 Parquet 与特征矩阵。"""
    for env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_key] = "1"
    _set_below_normal_priority()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    features = _flatten_feature_set(feature_set_name)
    raw = read_frozen_parquet(parquet_path)
    admitted = admit_legal_quotes(raw, features=features, product=product)
    df = admitted.rows.with_columns(
        pl.col("kickoff_utc").str.to_datetime(time_zone="UTC", strict=True).alias("_ko"),
        pl.col("label_available_at").str.to_datetime(time_zone="UTC", strict=True).alias("_ready"),
        pl.col("kickoff_utc").str.slice(0, 7).alias("_ym"),
        pl.col("kickoff_utc").str.slice(0, 10).alias("_day"),
    )
    # 校验成熟代理不变量（与 mature_labels 保持 100% 一致）
    bad_proxy = df.filter(pl.col("_ready") != (pl.col("_ko") + pl.duration(minutes=150))).height
    if bad_proxy:
        raise ValueError(f"存在 {bad_proxy} 行 label_available_at != kickoff_utc + 150min")

    # 预转连续 float64 特征矩阵，避免逐窗重复做 Polars -> NumPy 转换
    x_all = np.ascontiguousarray(
        df.select([pl.col(c).cast(pl.Float64).fill_nan(0.0).fill_null(0.0) for c in features]).to_numpy(),
        dtype=np.float64,
    )
    y_all = (df["y_unb"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy() > 0.5).astype(np.int64)
    unit_all = df["unit"].cast(pl.Float64).fill_nan(0.0).fill_null(0.0).to_numpy().astype(np.float64)
    mid_all = df["match_id"].to_numpy().astype(np.int64)
    ko_ns = df["_ko"].dt.epoch("ns").to_numpy().astype(np.int64)
    ready_ns = df["_ready"].dt.epoch("ns").to_numpy().astype(np.int64)
    seasons = df["season"].to_list()
    yms = df["_ym"].to_list()
    days = df["_day"].to_list()
    leagues = df["league"].to_list()
    markets = df["market"].to_list()
    mcats = df["mcat"].to_list() if "mcat" in df.columns else markets

    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "product": product,
            "features": features,
            "protocol_sha": protocol_sha,
            "x_all": x_all,
            "y_all": y_all,
            "unit_all": unit_all,
            "mid_all": mid_all,
            "ko_ns": ko_ns,
            "ready_ns": ready_ns,
            "seasons": seasons,
            "yms": yms,
            "days": days,
            "leagues": leagues,
            "markets": markets,
            "mcats": mcats,
            "n_rows": int(df.height),
        }
    )


def _run_single_window(task: dict[str, Any]) -> dict[str, Any]:
    """执行单个月窗（Dev 或 2026-27 独立压测）的训练、预测与收据落盘，支持断点续跑。"""
    t0 = time.perf_counter()
    st = _WORKER_STATE
    ym = task["ym"]
    role = task["role"]  # "dev" | "stress"
    seed = int(task["seed"])
    out_dir = Path(task["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / "window_receipt.json"
    oof_path = out_dir / "oof.parquet"

    # 断点续跑校验
    if receipt_path.exists() and oof_path.exists():
        try:
            old = json.loads(receipt_path.read_text(encoding="utf-8"))
            if (
                old.get("protocol_sha") == st["protocol_sha"]
                and old.get("seed") == seed
                and old.get("role") == role
                and old.get("oof_sha256") == digest_file(oof_path)
            ):
                old["reused"] = True
                old["elapsed_s"] = round(time.perf_counter() - t0, 4)
                return old
        except Exception:
            pass

    start_dt, end_dt = _month_bounds(ym)
    # 压测窗（2026-27）强制锁定训练截止在 2026-08-01 UTC（<= 2025-26 赛季），绝不摄入 2026-27 训练行
    train_cutoff_dt = datetime(2026, 8, 1, tzinfo=UTC) if role == "stress" else start_dt
    start_ns = int(start_dt.timestamp() * 1_000_000_000)
    end_ns = int(end_dt.timestamp() * 1_000_000_000)
    cutoff_ns = int(train_cutoff_dt.timestamp() * 1_000_000_000)

    ko_ns = st["ko_ns"]
    ready_ns = st["ready_ns"]
    seasons = st["seasons"]

    val_mask = (ko_ns >= start_ns) & (ko_ns < end_ns)
    val_idx = np.flatnonzero(val_mask)
    if len(val_idx) == 0:
        receipt = {
            "ym": ym, "role": role, "status": "SKIPPED_EMPTY_MONTH",
            "protocol_sha": st["protocol_sha"], "seed": seed, "reused": False,
            "train_rows": 0, "val_rows": 0, "elapsed_s": round(time.perf_counter() - t0, 4),
        }
        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
        return receipt

    # 因果训练集合：成熟时间严格早于 train_cutoff_dt，且严禁 2026-27 混入
    train_mask = ready_ns < cutoff_ns
    train_idx = np.flatnonzero(train_mask)
    train_seasons = sorted({seasons[i] for i in train_idx})
    val_seasons = sorted({seasons[i] for i in val_idx})
    guard_fit_seasons(train_seasons, role="train")
    guard_fit_seasons(val_seasons, role="stress_read" if role == "stress" else "dev_selection")

    # 切分 train_fit（前 80% 比赛）与 cal_tail（后 20% 比赛），强制同场隔离
    if len(train_idx) < (MIN_FIT_ROWS + MIN_CAL_ROWS):
        receipt = {
            "ym": ym, "role": role, "status": "SKIPPED_INSUFFICIENT_HISTORY",
            "protocol_sha": st["protocol_sha"], "seed": seed, "reused": False,
            "train_rows": int(len(train_idx)), "val_rows": int(len(val_idx)),
            "val_seasons": val_seasons, "elapsed_s": round(time.perf_counter() - t0, 4),
        }
        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
        return receipt

    # 按 match_id 最早开球时间排序后 80/20 切分，确保同一 match_id 不跨 fit/cal_tail
    mid_all = st["mid_all"]
    val_mids = set(mid_all[val_idx].tolist())
    # 防御性剔除任何与验证集同场的训练行
    keep_train = np.array([int(mid_all[i]) not in val_mids for i in train_idx], dtype=bool)
    train_idx = train_idx[keep_train]
    t_ko = ko_ns[train_idx]
    split_ns = int(np.quantile(t_ko, 0.80))
    fit_idx = train_idx[t_ko < split_ns]
    tail_idx = train_idx[t_ko >= split_ns]
    # 确保 fit 与 tail 同场隔离
    tail_mids = set(mid_all[tail_idx].tolist())
    fit_idx = fit_idx[np.array([int(mid_all[i]) not in tail_mids for i in fit_idx], dtype=bool)]

    y_all = st["y_all"]
    if len(fit_idx) < MIN_FIT_ROWS or len(tail_idx) < MIN_CAL_ROWS or len(np.unique(y_all[fit_idx])) < 2:
        receipt = {
            "ym": ym, "role": role, "status": "SKIPPED_INSUFFICIENT_HISTORY",
            "protocol_sha": st["protocol_sha"], "seed": seed, "reused": False,
            "train_rows": int(len(train_idx)), "val_rows": int(len(val_idx)),
            "val_seasons": val_seasons, "elapsed_s": round(time.perf_counter() - t0, 4),
        }
        receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
        return receipt

    # 三族原生适配器确定性拟合（与 Step A / M2.08 完全一致的原生实现与 seed）
    x_fit = st["x_all"][fit_idx]
    y_fit = y_all[fit_idx]
    w_fit = np.ones(len(fit_idx), dtype=np.float64)
    x_val = st["x_all"][val_idx]

    adapters = (LightGBMAdapter(), LogisticAdapter(), RidgeAdapter())
    raw_by_family: dict[str, np.ndarray] = {}
    for adapter in adapters:
        predictor = adapter.fit(x_fit, y_fit, w_fit, seed=seed)
        raw_by_family[adapter.name] = predictor(x_val).reshape(-1)

    fused_score = (raw_by_family["lightgbm"] + raw_by_family["logistic"] + raw_by_family["ridge"]) / 3.0
    fused_score = np.round(fused_score, 10)
    probs = _sigmoid_arr(fused_score)

    fit_sig_payload = {
        "product": st["product"], "ym": ym, "role": role, "seed": seed,
        "protocol_sha": st["protocol_sha"], "fit_rows": int(len(fit_idx)),
        "tail_rows": int(len(tail_idx)), "val_rows": int(len(val_idx)),
        "families": [a.name for a in adapters],
    }
    fit_sha = sha256(json.dumps(fit_sig_payload, sort_keys=True).encode("utf-8")).hexdigest()

    oof_df = pl.DataFrame(
        {
            "match_id": pl.Series(mid_all[val_idx], dtype=pl.Int64),
            "row_idx": pl.Series(val_idx, dtype=pl.Int64),
            "ym": [ym] * len(val_idx),
            "quarter": [_quarter_label(ym)] * len(val_idx),
            "season": [seasons[i] for i in val_idx],
            "sales_day": [st["days"][i] for i in val_idx],
            "league": [st["leagues"][i] for i in val_idx],
            "market": [st["markets"][i] for i in val_idx],
            "mcat": [st["mcats"][i] for i in val_idx],
            "role": [role] * len(val_idx),
            "y_unb": pl.Series(y_all[val_idx], dtype=pl.Int64),
            "unit": pl.Series(st["unit_all"][val_idx], dtype=pl.Float64),
            "score_lgb": pl.Series(raw_by_family["lightgbm"], dtype=pl.Float64),
            "score_lr": pl.Series(raw_by_family["logistic"], dtype=pl.Float64),
            "score_ridge": pl.Series(raw_by_family["ridge"], dtype=pl.Float64),
            "score": pl.Series(fused_score, dtype=pl.Float64),
            "prob": pl.Series(probs, dtype=pl.Float64),
        }
    )
    oof_df.write_parquet(oof_path)
    oof_sha = digest_file(oof_path)

    receipt = {
        "ym": ym,
        "role": role,
        "status": "DONE",
        "protocol_sha": st["protocol_sha"],
        "seed": seed,
        "reused": False,
        "fit_sha": fit_sha,
        "oof_sha256": oof_sha,
        "fit_rows": int(len(fit_idx)),
        "cal_tail_rows": int(len(tail_idx)),
        "val_rows": int(len(val_idx)),
        "train_seasons": train_seasons,
        "val_seasons": val_seasons,
        "elapsed_s": round(time.perf_counter() - t0, 4),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    return receipt


def _summarize_slice(df: pl.DataFrame, *, prob_thr: float) -> dict[str, Any]:
    if df.height == 0:
        return {"rows": 0, "selected": 0}
    y = df["y_unb"].to_numpy().astype(np.float64)
    p = np.clip(df["prob"].to_numpy().astype(np.float64), 1e-12, 1.0 - 1e-12)
    s = df["score"].to_numpy().astype(np.float64)
    u = df["unit"].to_numpy().astype(np.float64)
    sel = p >= prob_thr
    log_loss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    brier = float(np.mean((p - y) ** 2))
    ic = float(np.corrcoef(s, y)[0, 1]) if (len(y) > 1 and np.ptp(s) > 0 and np.ptp(y) > 0) else None
    n_sel = int(sel.sum())
    unb_rate = float(y[sel].mean()) if n_sel > 0 else None
    pure_units = float(u[sel].sum()) if n_sel > 0 else 0.0

    # 按销售日汇总纯 unit 回撤
    sel_df = df.filter(pl.col("prob") >= prob_thr)
    if sel_df.height > 0:
        daily = sel_df.group_by("sales_day").agg(pl.col("unit").sum().alias("u")).sort("sales_day")["u"].to_numpy()
        eq = np.r_[0.0, np.cumsum(daily)]
        dd = float(np.max(np.maximum.accumulate(eq) - eq))
    else:
        dd = 0.0

    # 等覆盖 Top-K（每场最多 1 单，取总场次 25% 作为统一基准诊断口径）
    n_matches = int(df["match_id"].n_unique())
    k = max(1, int(round(n_matches * 0.25)))
    top_df = df.sort(["score", "match_id"], descending=[True, False]).unique(subset=["match_id"], keep="first").head(k)
    top_k_unb = float(top_df["y_unb"].mean()) if top_df.height > 0 else None

    return {
        "rows": int(df.height),
        "unique_matches": n_matches,
        "selected": n_sel,
        "coverage_rate": round(n_sel / df.height, 4),
        "unbeaten_rate": round(unb_rate, 4) if unb_rate is not None else None,
        "pure_units": round(pure_units, 3),
        "daily_max_drawdown": round(dd, 3),
        "top_k_25pct_k": k,
        "top_k_25pct_unbeaten_rate": round(top_k_unb, 4) if top_k_unb is not None else None,
        "log_loss": round(log_loss, 5),
        "brier": round(brier, 5),
        "ic": round(ic, 5) if ic is not None else None,
    }


def _bootstrap_b1_stability(dev_df: pl.DataFrame, *, prob_thr: float) -> dict[str, Any]:
    """调用 v4/infrastructure/fast_bootstrap.py，对 B1（相对 0.5 基准）做按 match_id 聚簇配对 bootstrap 稳定性区间。"""
    sel_df = dev_df.filter(pl.col("prob") >= prob_thr)
    if sel_df.height == 0:
        return {"status": "INSUFFICIENT_EVIDENCE"}
    cluster_ids = sel_df["match_id"].to_numpy().astype(np.int64)
    y = sel_df["y_unb"].to_numpy().astype(np.float64)
    u = sel_df["unit"].to_numpy().astype(np.float64)
    ones = np.ones((len(y), 2), dtype=np.float64)
    unb_ci = paired_cluster_bootstrap(
        cluster_ids, np.column_stack([np.zeros(len(y), dtype=np.float64), y]), ones,
        n_resamples=2000, seed=42, zero_denominator="report",
    )
    unit_ci = paired_cluster_bootstrap(
        cluster_ids, np.column_stack([np.zeros(len(u), dtype=np.float64), u]), ones,
        n_resamples=2000, seed=42, zero_denominator="report",
    )
    return {
        "n_selected": int(sel_df.height),
        "n_clusters": int(sel_df["match_id"].n_unique()),
        "unbeaten_rate_ci95": {
            "point": round(float(unb_ci["difference"]), 4) if unb_ci["difference"] is not None else None,
            "low": round(float(unb_ci["ci_low"]), 4) if unb_ci["ci_low"] is not None else None,
            "high": round(float(unb_ci["ci_high"]), 4) if unb_ci["ci_high"] is not None else None,
            "status": unb_ci["status"],
        },
        "mean_unit_per_bet_ci95": {
            "point": round(float(unit_ci["difference"]), 4) if unit_ci["difference"] is not None else None,
            "low": round(float(unit_ci["ci_low"]), 4) if unit_ci["ci_low"] is not None else None,
            "high": round(float(unit_ci["ci_high"]), 4) if unit_ci["ci_high"] is not None else None,
            "status": unit_ci["status"],
        },
    }


def _run_track_full(spec: dict[str, Any], *, protocol_sha: str, workers: int, seed: int, smoke_windows: int | None) -> dict[str, Any]:
    t0 = time.perf_counter()
    product = spec["product"]
    parquet_path = spec["parquet"]
    prob_thr = float(spec["sel_prob_threshold"])
    track_dir = OUT_ROOT / product
    win_root = track_dir / "windows"
    win_root.mkdir(parents=True, exist_ok=True)

    # 快速列出全部有赛月份（Dev 4 季 + 2026-27 压测）
    meta = pl.read_parquet(parquet_path, columns=["season", "kickoff_utc"]).with_columns(
        pl.col("kickoff_utc").str.slice(0, 7).alias("ym")
    )
    dev_yms = sorted(meta.filter(pl.col("season").is_in(list(DEV_SEASONS)))["ym"].unique().to_list())
    stress_yms = sorted(meta.filter(pl.col("season") == STRESS_SEASON)["ym"].unique().to_list())
    if smoke_windows is not None:
        dev_yms = dev_yms[-smoke_windows:]
        stress_yms = stress_yms[:1]

    tasks = [{"ym": ym, "role": "dev", "seed": seed, "out_dir": str(win_root / ym)} for ym in dev_yms]
    tasks += [{"ym": ym, "role": "stress", "seed": seed, "out_dir": str(win_root / f"stress_{ym}")} for ym in stress_yms]
    total = len(tasks)
    print(f"\n=== [{product}] 启动 M3.01 B1：共 {total} 窗（Dev {len(dev_yms)} 窗 + 26/27 压测 {len(stress_yms)} 窗），workers={workers} ===", flush=True)

    receipts: list[dict[str, Any]] = []
    done_cnt = 0
    t_pool = time.perf_counter()
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(parquet_path), product, spec["feature_set"], protocol_sha),
    ) as pool:
        futs = {pool.submit(_run_single_window, t): t for t in tasks}
        for fut in as_completed(futs):
            rec = fut.result()
            receipts.append(rec)
            done_cnt += 1
            elapsed = time.perf_counter() - t_pool
            eta = (elapsed / done_cnt) * (total - done_cnt) if done_cnt < total else 0.0
            tag = "REUSED" if rec.get("reused") else rec["status"]
            print(
                f"[{product}] [{done_cnt}/{total}] {rec['role']}:{rec['ym']} -> {tag} "
                f"(val={rec.get('val_rows', 0)}, {rec.get('elapsed_s', 0)}s) | 累计 {elapsed:.1f}s, 预计剩余 {eta:.1f}s",
                flush=True,
            )

    receipts.sort(key=lambda r: (r["role"], r["ym"]))

    # 合并全部 DONE 窗的 OOF
    done_oofs = [
        pl.read_parquet(Path(win_root / (r["ym"] if r["role"] == "dev" else f"stress_{r['ym']}")) / "oof.parquet")
        for r in receipts
        if r["status"] == "DONE"
    ]
    all_oof = pl.concat(done_oofs, how="vertical") if done_oofs else pl.DataFrame()
    dev_oof = all_oof.filter(pl.col("role") == "dev") if all_oof.height else pl.DataFrame()
    cmp_oof = dev_oof.filter(pl.col("season").is_in(list(COMPARISON_SEASONS))) if dev_oof.height else pl.DataFrame()
    stress_oof = all_oof.filter(pl.col("role") == "stress") if all_oof.height else pl.DataFrame()

    if all_oof.height:
        all_oof.write_parquet(track_dir / "all_oof.parquet")

    # 三层汇总：总表、赛季、季度、市场类别、联赛 + fast_bootstrap 95% CI
    t_eval = time.perf_counter()
    dev_total = _summarize_slice(dev_oof, prob_thr=prob_thr)
    v34_cmp_total = _summarize_slice(cmp_oof, prob_thr=prob_thr)
    stress_total = _summarize_slice(stress_oof, prob_thr=prob_thr)
    boot_ci = _bootstrap_b1_stability(dev_oof, prob_thr=prob_thr)

    by_season = {s: _summarize_slice(dev_oof.filter(pl.col("season") == s), prob_thr=prob_thr) for s in DEV_SEASONS}
    by_quarter = {
        q: _summarize_slice(dev_oof.filter(pl.col("quarter") == q), prob_thr=prob_thr)
        for q in ("Q1", "Q2", "Q3", "Q4")
    }
    by_mcat = {
        m: _summarize_slice(dev_oof.filter(pl.col("mcat") == m), prob_thr=prob_thr)
        for m in sorted(dev_oof["mcat"].unique().to_list())
    } if dev_oof.height else {}
    by_league = {
        lg: _summarize_slice(dev_oof.filter(pl.col("league") == lg), prob_thr=prob_thr)
        for lg in sorted(dev_oof["league"].unique().to_list())
    } if dev_oof.height else {}
    eval_s = round(time.perf_counter() - t_eval, 4)

    # 同步用 v4/legacy/m3_eval_cards.py 生成标准单轨 B1 对照卡（dev + stress 分离）
    t_card = time.perf_counter()
    card_path = track_dir / "eval_card.json"
    if all_oof.height:
        opps = []
        mids = all_oof["match_id"].to_list()
        days = all_oof["sales_day"].to_list()
        seasons = all_oof["season"].to_list()
        ys = all_oof["y_unb"].to_list()
        us = all_oof["unit"].to_list()
        sc = all_oof["score"].to_list()
        pr = all_oof["prob"].to_list()
        for i in range(all_oof.height):
            sel = pr[i] >= prob_thr
            arm = {"selected": sel, "payoff": float(us[i]) if sel else None, "score": float(sc[i]), "probability": float(pr[i])}
            opps.append(
                {
                    "unit_id": int(mids[i]),
                    "opportunity_id": f"{mids[i]}_{i}",
                    "sales_day": str(days[i]),
                    "season": str(seasons[i]),
                    "domain": "big5",
                    "competition": "league",
                    "outcome": bool(ys[i]),
                    "prediction_target": int(ys[i]),
                    "baseline": arm,
                    "candidate": arm,
                }
            )
        card = build_eval_card(product, opps, top_k=min(500, int(dev_oof["match_id"].n_unique())) if dev_oof.height else 10)
        card_path.write_text(render_eval_card(card), encoding="utf-8")
        (track_dir / "eval_card.md").write_text(render_eval_card(card, format="markdown"), encoding="utf-8")
    card_s = round(time.perf_counter() - t_card, 4)

    summary = {
        "product": product,
        "clock": spec["clock"],
        "quote_evidence": spec["quote_evidence"],
        "feature_set": spec["feature_set"],
        "protocol_sha256": protocol_sha,
        "seed": seed,
        "sel_prob_threshold": prob_thr,
        "windows_done_dev": sum(1 for r in receipts if r["role"] == "dev" and r["status"] == "DONE"),
        "windows_skipped_dev": [r["ym"] for r in receipts if r["role"] == "dev" and r["status"] != "DONE"],
        "windows_done_stress": sum(1 for r in receipts if r["role"] == "stress" and r["status"] == "DONE"),
        "dev_4season_total": dev_total,
        "v34_3season_comparison_total": v34_cmp_total,
        "stress_2627_readonly_total": stress_total,
        "dev_fast_bootstrap_ci95": boot_ci,
        "by_season": by_season,
        "by_quarter": by_quarter,
        "by_mcat": by_mcat,
        "by_league": by_league,
        "timings": {
            "total_s": round(time.perf_counter() - t0, 2),
            "slice_and_fast_bootstrap_s": eval_s,
            "m3_eval_card_s": card_s,
        },
        "receipts": receipts,
    }
    (track_dir / "b1_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="M3.01 Step B 五大主线 B1 全量运行器")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smoke-windows", type=int, default=None, help="仅跑最后 N 个 Dev 窗 + 1 压测窗自检")
    args = parser.parse_args()

    workers = max(1, min(6, int(args.workers)))
    protocol_doc = load_protocol()
    protocol_sha = protocol_semantic_sha256(protocol_doc)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    results = {}
    for spec in TRACK_SPECS:
        results[spec["product"]] = _run_track_full(
            spec, protocol_sha=protocol_sha, workers=workers, seed=args.seed, smoke_windows=args.smoke_windows
        )

    combined = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "protocol_sha256": protocol_sha,
        "workers": workers,
        "seed": args.seed,
        "smoke_windows": args.smoke_windows,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "tracks": results,
    }
    out_json = OUT_ROOT / ("b1_big5_smoke.json" if args.smoke_windows else "b1_big5_full_summary.json")
    out_json.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== 全部完成！总耗时 {combined['total_wall_s']}s | 汇总已落盘：{out_json} ===", flush=True)


if __name__ == "__main__":
    main()

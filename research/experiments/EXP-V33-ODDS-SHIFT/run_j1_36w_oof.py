"""V3.3 临盘 B 方案（J1 统一反对称水位抖动 σ=0.008）36 窗双 seed 极速 OOF 生产引擎。

设计要点：
  1. 将 36 窗 × 2 seeds (42, 2024) 拆分为 72 个独立任务，按训练样本数从大到小（LPT）调度，
     搭配 workers=6, inner_threads=1 与 BelowNormal 优先级，彻底消除长尾等待且不卡机。
  2. 每个 (wid, seed) 仅在训练集对 mkt_water_skew 施加严格反对称（同 pair_id 相反）N(0, 0.008) 扰动，
     验证集严格保持真实终盘零扰动；两 seed 各自独立扰动自带 2x 蒙特卡洛去噪。
  3. 每任务实时落盘轻量 npz 支持断点续跑；72 任务完成后自动合成为标准 RawOOFStore
     (`raw_oof_j1/J1_CLOSING_on_CLOSING`) 供生产 h0_f2_live_v33 概率头标定，并生成与纯终盘基线的对照报告。
"""
from __future__ import annotations

import os

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gc
import hashlib
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "code"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataclasses import replace
from model.configs import get_spec
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.feature_sets import get_feature_set
from model.core.raw_oof_store import RawOOFStore
from model.core.v2_engine import fit_v2_spec_bundle, predict_v2_spec_bundle_with_raw
import run_odds_shift_36w as base36

OUT_DIR = Path(__file__).resolve().parent
TMP_DIR = OUT_DIR / "raw_oof_j1_tmp"
RAW_J1_DIR = OUT_DIR / "raw_oof_j1"
REPORT_PATH = OUT_DIR / "j1_36w_report.md"

J1_ARM_NAME = "J1_CLOSING_on_CLOSING"
SIGMA = 0.008
SEEDS = (42, 2024)

_W_CTX: dict[str, Any] | None = None
_W_INNER_THREADS: int = 1


def apply_antisym_skew_jitter(df: pd.DataFrame, *, sigma: float, rng: np.random.Generator) -> pd.DataFrame:
    """对训练集 mkt_water_skew 按 pair_id 成对施加严格反对称正态抖动（总和不变、不改验证集）。"""
    out = df.copy()
    if sigma <= 0.0 or "mkt_water_skew" not in out.columns:
        return out
    skew = pd.to_numeric(out["mkt_water_skew"], errors="coerce").to_numpy(dtype=np.float64, copy=True)
    finite = np.isfinite(skew)
    if not finite.any():
        return out
    pair_ids = out["pair_id"].to_numpy()
    _, inv = np.unique(pair_ids, return_inverse=True)
    # 同 pair_id 首行加 +eps，次行加 -eps，保证两对偶侧严格反对称。
    order = np.argsort(inv, kind="mergesort")
    sorted_inv = inv[order]
    is_second = np.zeros(len(out), dtype=bool)
    is_second[order[1:]] = sorted_inv[1:] == sorted_inv[:-1]
    pair_eps = rng.normal(0.0, sigma, size=int(inv.max()) + 1)
    signed_eps = np.where(is_second, -pair_eps[inv], pair_eps[inv])
    skew[finite] = np.clip(skew[finite] + signed_eps[finite], -0.49, 0.49)
    out["mkt_water_skew"] = skew
    return out


def _self_test() -> None:
    """验证反对称抖动不变量：每组 pair_id 两行之和误差 < 1e-12 且标准差接近目标 sigma。"""
    n_pairs = 2000
    pids = np.repeat(np.arange(n_pairs), 2)
    base_val = np.random.default_rng(7).uniform(-0.05, 0.05, size=n_pairs)
    sk = np.empty(2 * n_pairs, dtype=np.float64)
    sk[0::2] = base_val
    sk[1::2] = -base_val
    df = pd.DataFrame({"pair_id": pids, "mkt_water_skew": sk})
    jdf = apply_antisym_skew_jitter(df, sigma=SIGMA, rng=np.random.default_rng(42))
    sums = jdf["mkt_water_skew"].to_numpy()[0::2] + jdf["mkt_water_skew"].to_numpy()[1::2]
    assert np.max(np.abs(sums)) < 1e-12, f"反对称和破坏: {np.max(np.abs(sums))}"
    diff = jdf["mkt_water_skew"].to_numpy()[0::2] - base_val
    assert 0.0065 < float(np.std(diff)) < 0.0095, f"抖动幅度异常: {np.std(diff)}"
    print("[SELF-TEST] J1 36 窗反对称抖动不变量 100% 通过！", flush=True)


def _worker_init(inner_threads: int) -> None:
    global _W_CTX, _W_INNER_THREADS
    base36._set_below_normal_priority()
    _W_INNER_THREADS = int(inner_threads)
    os.environ["OMP_NUM_THREADS"] = str(_W_INNER_THREADS)
    base_spec = get_spec(base36.SPEC_NAME)
    feature_cols, _ = get_feature_set(base_spec.feature_set)
    _W_CTX = {
        "closing": base36._load_clean_dataset(base36.CLOSING_DS_PATH, feature_cols, eval_seasons_only=False),
        "base_spec": base_spec,
    }


def _seed_for_task(wid: str, seed: int) -> int:
    h = hashlib.sha256(f"J1_s{seed}_{wid}".encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


def _npz_path(wid: str, seed: int) -> Path:
    return TMP_DIR / f"{wid}__s{seed}.npz"


def _worker_run_one(task: tuple[str, int]) -> tuple[str, int, int, int, float, bool]:
    wid, seed = task
    out_npz = _npz_path(wid, seed)
    if out_npz.is_file():
        return wid, seed, 0, 0, 0.0, True

    t0 = time.perf_counter()
    assert _W_CTX is not None
    c = _W_CTX["closing"]
    l0_store = RawOOFStore(base36.L0_RAW_DIR)
    l0_win = l0_store.load_window_raw(base36.L0_MODEL_NAME, wid)
    l0_meta = l0_win["metadata"]
    l0_valid = l0_win["valid_raw"]

    cutoff_ts = pd.Timestamp(l0_meta["train_cutoff_utc"])
    if cutoff_ts.tzinfo is None:
        cutoff_ts = cutoff_ts.tz_localize("UTC")
    cutoff_ns = int(cutoff_ts.value)
    va_mids = pd.to_numeric(l0_valid["match_id"], errors="raise").astype(np.int64).unique()

    tr_mask = c["label_ok"] & (c["ko_ns"] < cutoff_ns) & (c["ready_ns"] <= cutoff_ns)
    tr_df = c["df"].loc[tr_mask].reset_index(drop=True)
    va_mask = c["label_ok"] & c["df"]["match_id"].isin(va_mids).to_numpy()
    va_df = c["df"].loc[va_mask].reset_index(drop=True)

    # 仅训练集施加反对称水位抖动，验证集严格保持真实终盘。
    rng = np.random.default_rng(_seed_for_task(wid, seed))
    tr_j = apply_antisym_skew_jitter(tr_df, sigma=SIGMA, rng=rng)
    centerer = CanonicalPrefixCenterer().fit(tr_j)
    tr_fit = centerer.transform(tr_j)
    va_fit = centerer.transform(va_df)

    spec = replace(_W_CTX["base_spec"], seeds=(int(seed),))
    fit_res = fit_v2_spec_bundle(
        tr_fit, spec, fit_ref_scales=True,
        n_jobs=_W_INNER_THREADS, group_workers=1,
        tree_backend="native", matrix_cache=True, native_bin_cache=False,
        return_cal_artifacts=True,
    )
    _, va_comps = predict_v2_spec_bundle_with_raw(fit_res, va_fit, return_bundle=False)
    cal_art = fit_res["_cal_artifacts"][0]
    cal_rounds = list((fit_res["components"][0]["bundle"].get("ref_scales") or {}).get("cal_rounds") or [])
    views = tuple(spec.views)

    payload: dict[str, Any] = {
        "fit_count": np.array([len(tr_fit)], dtype=np.int64),
        "cal_rounds": np.array(cal_rounds, dtype=np.int64),
        "cal_rows": np.array([len(cal_art["df"])], dtype=np.int64),
    }
    for v in views:
        for fam in base36.EQUAL_6FAM:
            payload[f"va__{v}__{fam}"] = np.asarray(va_comps[0][(v, fam)], dtype=np.float32)
            payload[f"cal__{v}__{fam}"] = np.asarray(cal_art["raw_duals"][(v, fam)], dtype=np.float32)

    TMP_DIR.mkdir(parents=True, exist_ok=True)
    tmp_file = TMP_DIR / f".tmp_{wid}__s{seed}_{os.getpid()}.npz"
    np.savez(tmp_file, **payload)
    os.replace(tmp_file, out_npz)

    del fit_res, tr_j, tr_fit, va_fit
    gc.collect()
    return wid, seed, len(tr_df), len(va_df), round(time.perf_counter() - t0, 1), False


def _merge_to_raw_store(wids: list[str]) -> None:
    """将 72 个单 seed npz 等权合成为标准 36 窗双 seed RawOOFStore，并生成对照报告。"""
    base_spec = get_spec(base36.SPEC_NAME)
    feature_cols, _ = get_feature_set(base_spec.feature_set)
    closing_ctx = base36._load_clean_dataset(base36.CLOSING_DS_PATH, feature_cols, eval_seasons_only=False)
    l0_store = RawOOFStore(base36.L0_RAW_DIR)
    out_store = RawOOFStore(RAW_J1_DIR)
    views = tuple(base_spec.views)
    comp_meta = [{
        "name": f"{base_spec.name}_j1_2seed",
        "weight": 1.0,
        "views": list(views),
        "family_weights": dict(base36.EQUAL_6FAM),
        "zpen_gamma": float(base_spec.zpen_gamma),
        "mkt_zcal": False,
    }]

    for wid in wids:
        l0_win = l0_store.load_window_raw(base36.L0_MODEL_NAME, wid)
        l0_meta = l0_win["metadata"]
        l0_valid = l0_win["valid_raw"]
        cutoff_ts = pd.Timestamp(l0_meta["train_cutoff_utc"])
        if cutoff_ts.tzinfo is None:
            cutoff_ts = cutoff_ts.tz_localize("UTC")
        cutoff_ns = int(cutoff_ts.value)
        va_mids = pd.to_numeric(l0_valid["match_id"], errors="raise").astype(np.int64).unique()

        tr_mask = closing_ctx["label_ok"] & (closing_ctx["ko_ns"] < cutoff_ns) & (closing_ctx["ready_ns"] <= cutoff_ns)
        tr_df = closing_ctx["df"].loc[tr_mask].reset_index(drop=True)
        va_mask = closing_ctx["label_ok"] & closing_ctx["df"]["match_id"].isin(va_mids).to_numpy()
        va_df = closing_ctx["df"].loc[va_mask].reset_index(drop=True)

        d42 = np.load(_npz_path(wid, 42))
        d24 = np.load(_npz_path(wid, 2024))
        cal_rounds = [int(x) for x in d42["cal_rounds"].tolist()]
        cal_meta_df = tr_df.loc[tr_df["rel_round"].isin(cal_rounds)].reset_index(drop=True)
        assert len(cal_meta_df) == int(d42["cal_rows"][0]), f"{wid} cal_rows mismatch"

        va_merged: dict[tuple[str, str], np.ndarray] = {}
        cal_merged: dict[tuple[str, str], np.ndarray] = {}
        for v in views:
            for fam in base36.EQUAL_6FAM:
                va_merged[(v, fam)] = 0.5 * (
                    d42[f"va__{v}__{fam}"].astype(np.float64)
                    + d24[f"va__{v}__{fam}"].astype(np.float64)
                )
                cal_merged[(v, fam)] = 0.5 * (
                    d42[f"cal__{v}__{fam}"].astype(np.float64)
                    + d24[f"cal__{v}__{fam}"].astype(np.float64)
                )
        out_store.save_window_raw(
            J1_ARM_NAME, wid, va_df, [va_merged], cal_meta_df, [cal_merged],
            {
                "views": list(views),
                "cal_rounds": cal_rounds,
                "data_snapshot_sha": f"{J1_ARM_NAME}_sigma008_v1",
                "protocol_sha": l0_meta["protocol_sha"],
                "train_cutoff_utc": l0_meta["train_cutoff_utc"],
                "fit_count": int(d42["fit_count"][0]),
                "skew_jitter_sigma": SIGMA,
                "components": comp_meta,
            },
        )

    # 汇总 36 窗主指标并与纯终盘基线对照
    ds_meta = closing_ctx["df"][["match_id", "team_played_min"]].drop_duplicates("match_id")
    rep_j1 = base36._replay_arm(out_store, J1_ARM_NAME, wids, ds_meta)
    base_store = RawOOFStore(base36.RAW_DIR)
    rep_base = base36._replay_arm(base_store, "CLOSING_on_CLOSING", wids, ds_meta)

    def _summ(rep: pd.DataFrame, thr: float, drop_toxic: bool = False) -> str:
        sub = rep.loc[
            (pd.to_numeric(rep["round_no"], errors="coerce") >= 5)
            & (pd.to_numeric(rep["hk_odds"], errors="coerce") >= 0.76)
            & (~rep["market_key"].astype(str).isin(base36.WATCHLIST_MARKETS))
        ].copy()
        if drop_toxic:
            sub = sub.loc[~sub["market_key"].astype(str).isin({"corner_asian", "corner_line_half"})]
        sub = sub.sort_values("score", ascending=False).drop_duplicates("match_id")
        sub = sub.loc[sub["score"] >= thr].sort_values(["kickoff_utc", "match_id"])
        dev = sub.loc[sub["season"].isin(base36.DEV_SEASONS)]
        ref = sub.loc[sub["season"] == base36.REF_SEASON]

        def _fmt(df_s: pd.DataFrame) -> str:
            if len(df_s) == 0:
                return "0单"
            n = len(df_s)
            unb = df_s["y_unb"].mean() * 100
            np_mask = df_s["y_push"] == 0
            wr = df_s.loc[np_mask, "y_win"].mean() * 100 if np_mask.any() else 0.0
            pnl = np.where(df_s["y_win"] == 1, df_s["hk_odds"], np.where(df_s["y_push"] == 1, 0.0, -1.0))
            tot = float(pnl.sum())
            roi = tot / n * 100
            cum = np.cumsum(pnl)
            dd = float(np.max(np.maximum.accumulate(np.insert(cum, 0, 0.0)) - np.insert(cum, 0, 0.0)))
            return f"{n}单 / 不败{unb:.1f}% / 胜率{wr:.1f}% / {tot:+.1f}u / **{roi:+.2f}%** / DD {dd:.1f}u"

        return f"| Dev(3季): {_fmt(dev)} | 26-27(参考): {_fmt(ref)} |"

    lines = [
        "# V3.3 临盘 B 方案（J1 统一反对称水位抖动 σ=0.008）36 窗双 seed 完整验算报告",
        "",
        f"- 完工时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 窗口数：{len(wids)} 窗，双 seed `(42, 2024)`，训练集 `mkt_water_skew` 反对称抖动 `σ={SIGMA}`，验证集纯硬终盘。",
        "",
        "## 纯终盘基线 vs J1(σ=0.008) 硬终盘 36 窗对照",
        "",
        "| 池与阈值 | 方案 | Dev 3 季（23-24~25-26） | 26-27 参考季 |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for label, thr, dt in (
        (">=1.80 全主推池", 1.80, False),
        (">=1.80 线上实际主推（不含两观察角球盘）", 1.80, True),
        (">=2.10 高纯度重心档", 2.10, True),
    ):
        for name, r in (("纯终盘基线 (σ=0)", rep_base), ("J1 统一抖动 (σ=0.008)", rep_j1)):
            lines.append(f"| {label} | {name} {_summ(r, thr, dt)}")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[J1-36W] RawOOFStore 合成与报告生成完成 -> {REPORT_PATH}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--inner-threads", type=int, default=1)
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    _self_test()
    l0_store = RawOOFStore(base36.L0_RAW_DIR)
    wids = sorted(l0_store.list_windows(base36.L0_MODEL_NAME))
    if args.merge_only:
        _merge_to_raw_store(wids)
        return 0

    # LPT 排程：按 wid 降序（2026-27 最大训练窗先跑），彻底消除多进程尾部空转。
    tasks = [(wid, seed) for wid in reversed(wids) for seed in SEEDS]
    total = len(tasks)
    done = 0
    t_start = time.perf_counter()
    print(
        f"[J1-36W] 启动 36 窗双 seed 极速训练 | 总任务={total} | workers={args.workers} inner_threads={args.inner_threads} | σ={SIGMA}",
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_worker_init,
        initargs=(args.inner_threads,),
    ) as pool:
        futs = [pool.submit(_worker_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            wid, seed, n_tr, n_va, dt, skipped = fut.result()
            done += 1
            elapsed = time.perf_counter() - t_start
            eta = (elapsed / done) * (total - done) if done else 0.0
            tag = "缓存复用" if skipped else f"tr={n_tr:,} va={n_va:,} {dt:.1f}s"
            print(
                f"[{done}/{total}] {wid} s={seed} | {tag} | 累计 {elapsed:.1f}s | 预计剩余 {eta:.0f}s",
                flush=True,
            )

    _merge_to_raw_store(wids)
    print(f"[J1-36W] 全部完成，总耗时 {time.perf_counter() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

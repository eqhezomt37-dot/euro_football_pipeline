"""C1 早盘 decay=0.991 vs decay=1.0 36 窗双 seed (42 + 2024) 终审实验。

严格遵守：
1. 全程只读既有数据集与 RawOOFStore，零改动生产模型与数据库；
2. 复用 EXP-V33-C0-C1 已落盘的 C1_early(decay=1.0, 2-seed) 与 C1_live(2-seed) 36 窗结果；
3. 仅重算 C1_early_d991(decay=0.991, seeds=(42, 2024)) 36 窗并原子落盘（支持断点续跑）；
4. 多进程防线程爆炸（BLAS=1、Windows BelowNormal、8 进程 x 2 线程错峰启动、native_bin_cache=True）。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import ctypes
from dataclasses import replace
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parent
for _p in (ROOT, ROOT / "code", EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model.configs import get_spec
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.pools import filter_pool
from model.core.raw_oof_store import RawOOFStore
from model.core.settlement_probability_head import is_vip_signal
from model.core.v2_engine import fit_v2_spec_bundle, predict_v2_spec_bundle_with_raw
from model.pipelines.train import _DEFAULT_LIVE_F2_SIDECAR, _attach_live_f2

import run_c0_c1_experiment as c1exp

MODEL_NAME = "C1_early_d991_2seed"
TARGET_DECAY = 0.991
REPORT_PATH = EXP_DIR / "C1_early_d991_36w_2seed_validation.md"

_W_DF: pd.DataFrame | None = None
_W_KO_NS: np.ndarray | None = None
_W_READY_NS: np.ndarray | None = None
_W_LABEL_OK: np.ndarray | None = None
_W_SPEC: Any = None
_W_INNER_THREADS: int = 2


def _set_below_normal_priority() -> None:
    """Windows 下将进程优先级降为 BelowNormal，避免后台全量跑窗抢占前台响应。"""
    if os.name == "nt":
        try:
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, 0x00004000)
        except Exception:
            pass


def _worker_init(inner_threads: int) -> None:
    global _W_INNER_THREADS, _W_DF, _W_KO_NS, _W_READY_NS, _W_LABEL_OK, _W_SPEC
    _set_below_normal_priority()
    _W_INNER_THREADS = int(inner_threads)
    _W_DF = None
    _W_KO_NS = None
    _W_READY_NS = None
    _W_LABEL_OK = None
    _W_SPEC = None


def _ensure_loaded() -> None:
    global _W_DF, _W_KO_NS, _W_READY_NS, _W_LABEL_OK, _W_SPEC
    if _W_DF is not None:
        return
    base_spec = get_spec(c1exp.EARLY_SPEC_NAME)
    _W_SPEC = replace(base_spec, decay=TARGET_DECAY, seeds=(42, 2024))
    df = pd.read_parquet(c1exp.EARLY_DS, use_threads=False)
    df["match_id"] = pd.to_numeric(df["match_id"], errors="raise").astype(np.int64)
    # C1 规范：非进球 luck_overperf 置 0.0
    if "luck_overperf" in df.columns:
        df.loc[df["mcat"].astype(str).ne("goal"), "luck_overperf"] = 0.0
    ko = pd.to_datetime(df["kickoff_utc"], format="mixed", utc=True)
    ready = ko + pd.Timedelta(minutes=150)
    if "label_available_at" in df.columns:
        la = pd.to_datetime(df["label_available_at"], format="mixed", utc=True, errors="coerce")
        ready = pd.Series(np.where(la.notna() & (la > ready), la, ready), index=df.index)
        ready = pd.to_datetime(ready, utc=True)
    _W_DF = df
    _W_KO_NS = ko.astype("int64").to_numpy()
    _W_READY_NS = ready.astype("int64").to_numpy()
    _W_LABEL_OK = (
        pd.to_numeric(df["unit"], errors="coerce").notna()
        & pd.to_numeric(df["y_win"], errors="coerce").notna()
        & pd.to_numeric(df["y_unb"], errors="coerce").notna()
        & pd.to_numeric(df["y_push"], errors="coerce").notna()
    ).to_numpy()


def _worker_run_one(wid: str) -> tuple[str, int, int, float]:
    tw = time.perf_counter()
    _ensure_loaded()
    base_store = RawOOFStore(c1exp.EARLY_RAW)
    out_store = RawOOFStore(c1exp.EXP_RAW_DIR)
    l0_win = base_store.load_window_raw("B0_early", wid)
    l0_meta = l0_win["metadata"]
    l0_valid = l0_win["valid_raw"]

    cutoff_ts = pd.Timestamp(l0_meta["train_cutoff_utc"])
    if cutoff_ts.tzinfo is None:
        cutoff_ts = cutoff_ts.tz_localize("UTC")
    cutoff_ns = int(cutoff_ts.value)

    va_df = c1exp._match_valid_rows(_W_DF, l0_valid)
    tr_mask = _W_LABEL_OK & (_W_KO_NS < cutoff_ns) & (_W_READY_NS <= cutoff_ns)
    tr_df = _W_DF.loc[tr_mask].reset_index(drop=True)

    centerer = CanonicalPrefixCenterer().fit(tr_df)
    tr_fit = centerer.transform(tr_df)
    va_fit = centerer.transform(va_df)

    # 同窗一次构造树 bin 缓存并顺序拟合 seed=42 + seed=2024，零精度损失
    fitted = fit_v2_spec_bundle(
        tr_fit, _W_SPEC, fit_ref_scales=True,
        n_jobs=_W_INNER_THREADS, group_workers=1,
        tree_backend="native", matrix_cache=True, native_bin_cache=True,
        return_cal_artifacts=True,
    )
    _, valid_raw_components = predict_v2_spec_bundle_with_raw(fitted, va_fit, return_bundle=False)
    cal_artifacts = fitted.get("_cal_artifacts") or []
    cal_meta_df = cal_artifacts[0]["df"]
    cal_raw_components = [art["raw_duals"] for art in cal_artifacts]

    comp_meta = [
        {
            "name": comp["name"], "weight": float(comp["weight"]),
            "views": list(_W_SPEC.views), "family_weights": dict(c1exp.EQUAL_6FAM),
            "zpen_gamma": float(_W_SPEC.zpen_gamma), "mkt_zcal": False,
        }
        for comp in fitted["components"]
    ]
    cal_rounds = list((fitted["components"][0]["bundle"].get("ref_scales") or {}).get("cal_rounds") or [])
    out_store.save_window_raw(
        MODEL_NAME, wid, va_df, valid_raw_components, cal_meta_df, cal_raw_components,
        {
            "views": list(_W_SPEC.views),
            "cal_rounds": cal_rounds,
            "data_snapshot_sha": f"{MODEL_NAME}_v1",
            "protocol_sha": l0_meta["protocol_sha"],
            "train_cutoff_utc": l0_meta["train_cutoff_utc"],
            "fit_count": int(len(tr_fit)),
            "feature_set": _W_SPEC.feature_set,
            "decay": float(_W_SPEC.decay),
            "seeds": list(_W_SPEC.seeds),
            "family_weights": dict(c1exp.EQUAL_6FAM),
            "components": comp_meta,
        },
    )
    return wid, len(tr_df), len(va_df), time.perf_counter() - tw


def _season_pnl_str(df: pd.DataFrame, stake_col: str | None) -> str:
    parts = []
    for s in c1exp.DEV_SEASONS:
        sub = df.loc[df["season"].eq(s)]
        m = c1exp._metrics_full(sub, 1, stake_col)
        parts.append(f"{s[2:]}:{m['pnl']:+.1f}u({m['roi']:+.1f}%)")
    return " / ".join(parts)


def _evaluate_and_report(t0: float, early_wids: list[str], live_wids: list[str]) -> None:
    print(f"[阶段 2/2] 合成双 seed 并生成 36 窗终审对照报告... ({time.perf_counter() - t0:.1f}s)", flush=True)
    prob_lab = c1exp._load_prob_lab()
    active = json.loads(c1exp.ACTIVE_JSON.read_text(encoding="utf-8-sig"))
    watch_markets = set(active.get("watchlist_only_markets") or [])
    min_hk = float(active.get("min_hk", 0.76))

    exp_store = RawOOFStore(c1exp.EXP_RAW_DIR)
    eds_meta = pd.read_parquet(
        c1exp.EARLY_DS, columns=[*c1exp.KEY, "team_played_min", "league", "is_half", "label_available_at"],
        use_threads=False,
    )
    eds_meta["match_id"] = pd.to_numeric(eds_meta["match_id"], errors="raise").astype(np.int64)
    eds_meta = eds_meta.drop_duplicates(list(c1exp.KEY))

    lds_meta = pd.read_parquet(
        c1exp.LIVE_DS, columns=[*c1exp.KEY, "team_played_min", "league", "is_half", "label_available_at"],
        use_threads=False,
    )
    lds_meta["match_id"] = pd.to_numeric(lds_meta["match_id"], errors="raise").astype(np.int64)
    lds_meta = lds_meta.drop_duplicates(list(c1exp.KEY))

    # 1. 重放基线早盘 (decay=1.0, 2-seed)、候选早盘 (decay=0.991, 2-seed) 与现役临场 (C1_live, 2-seed)
    e_d10 = c1exp._add_sday_week(
        c1exp._replay_2seed_merged(exp_store, "C1_early_s42", "C1_early_s2024", eds_meta, window_ids=early_wids)
    )
    e_d991 = c1exp._add_sday_week(
        c1exp._replay_store_with_raw_odd(exp_store, MODEL_NAME, eds_meta, first_component_only=False, window_ids=early_wids)
    )
    live_c1 = c1exp._replay_2seed_merged(
        exp_store, "C1_live_s42", "C1_live_s2024", lds_meta, fallback_full_mname="C1_live", window_ids=live_wids,
    )

    # 2. 临场因果 H0+F2 概率头（与现役 C1_2seed 验收口径逐行一致）
    lp = filter_pool(live_c1, "excl_corner_hcap")
    lp = lp.loc[pd.to_numeric(lp["round_no"], errors="coerce").ge(5)].copy()
    lf2 = _attach_live_f2(lp, _DEFAULT_LIVE_F2_SIDECAR)
    prob_live = prob_lab.run_monthly_prob_head(lf2, extra_cols=("foul_supply_demand_edge",))
    prob_live["is_vip"] = [is_vip_signal(pu, ev, cs) for pu, ev, cs in zip(prob_live["p_unb"], prob_live["ev"], prob_live["cold_start"])]
    prob_live = c1exp._add_sday_week(prob_live)

    d_hk = prob_live.loc[pd.to_numeric(prob_live["hk_odds"], errors="coerce").ge(min_hk)].copy()
    d_nw = d_hk.loc[~d_hk["market"].isin(watch_markets)] if "market" in d_hk.columns else d_hk
    live_main = prob_lab._choose_simple(d_nw, 1.8, min_hk=min_hk)
    dev_weeks = sorted(prob_live.loc[prob_live["season"].isin(c1exp.DEV_SEASONS), "sales_week"].unique())
    n_dev_w = len(dev_weeks)

    def _pick_early(e_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        ep = filter_pool(e_df, "excl_corner_hcap")
        ep = ep.loc[pd.to_numeric(ep["round_no"], errors="coerce").ge(5)].copy()
        if "market" in ep.columns and watch_markets:
            ep = ep.loc[~ep["market"].isin(watch_markets)]
        epk = prob_lab._choose_simple(ep, 1.8, min_hk=min_hk)
        epk = c1exp._add_sday_week(epk)
        dev_pk = epk.loc[epk["season"].isin(c1exp.DEV_SEASONS)]
        ref_pk = epk.loc[epk["season"].eq(c1exp.REF_SEASON)]
        ref_r5 = int(ep.loc[ep["season"].eq(c1exp.REF_SEASON), "match_id"].nunique())
        em = dict(zip(epk["match_id"], epk["mcat"].astype(str)))

        # 构造路线 A (严S2) 与路线 B (现役分层)
        lm = live_main.copy()
        lm["is_s2_core"] = [em.get(mid) == str(mc) for mid, mc in zip(lm["match_id"], lm["mcat"])]
        ra = lm.loc[lm["is_s2_core"]].copy()
        ra["stake_prod"] = np.where(ra["is_vip"], 1.5, 1.0)
        rb = lm.copy()
        rb["stake_prod"] = np.where(rb["is_s2_core"] & rb["is_vip"], 1.5, 1.0)

        dev_lm = lm.loc[lm["season"].isin(c1exp.DEV_SEASONS)]
        ref_lm = lm.loc[lm["season"].eq(c1exp.REF_SEASON)]
        agree_dev = (int(dev_lm["is_s2_core"].sum()), int(len(dev_lm)))
        agree_ref = (int(ref_lm["is_s2_core"].sum()), int(len(ref_lm)))
        dev_ov = float(dev_pk["side_tag"].astype(str).eq("over").mean() * 100.0) if not dev_pk.empty else 0.0
        ref_ov = float(ref_pk["side_tag"].astype(str).eq("over").mean() * 100.0) if not ref_pk.empty else 0.0
        return epk, {
            "early_pk": epk, "route_a": ra, "route_b": rb,
            "dev_m": c1exp._metrics_full(dev_pk, n_dev_w, None),
            "ref_m": c1exp._metrics_full(ref_pk, 1, None),
            "ref_r5": ref_r5, "dev_ov": dev_ov, "ref_ov": ref_ov,
            "agree_dev": agree_dev, "agree_ref": agree_ref,
        }

    pk_10, r10 = _pick_early(e_d10)
    pk_991, r991 = _pick_early(e_d991)

    md: list[str] = [
        "# C1 早盘 decay=0.991 vs decay=1.0 36 窗双 seed (42 + 2024) 终审报告",
        "",
        f"- 完工时间：{time.strftime('%Y-%m-%d %H:%M:%S')}，总耗时 `{time.perf_counter() - t0:.1f}s`。",
        "- 评测协议：36 窗月滚严格因果（`ready_at <= cutoff`）、双 seed（`42 + 2024`）6 族等权 + `CanonicalPrefixCenterer`，与现役 `C1_live` + `H0+F2` 严格同口径。",
        "",
        "## 一、纯 19:00 早盘自身表现（>=1.80，R5+，1u 固定，Dev 113 活跃周）",
        "",
        "| 早盘版本 | Dev单数(周均) | 球/角/牌 | Dev不败率 | 去走胜率 | 1u PnL(ROI) | 实水DD | 连黑/连亏日 | Dev分季PnL(ROI) | 26-27单数/不败/PnL(ROI) | Dev/26-27买大% |",
        "| :--- | :---: | :---: | ---: | ---: | :--- | ---: | :---: | :--- | :--- | :---: |",
    ]
    for lbl, r in (("C1早盘 decay=1.0 (现役)", r10), ("C1早盘 decay=0.991 (候选)", r991)):
        dm, rm = r["dev_m"], r["ref_m"]
        md.append(
            f"| {lbl} | {dm['bets']}({dm['wpw']:.2f}) | {dm['mix']} | {dm['unb']:.2f}% | {dm['win_dec']:.2f}% "
            f"| {dm['pnl']:+.2f}u({dm['roi']:+.2f}%) | {dm['pnl_dd']:.2f}u | {dm['b_streak']}/{dm['d_streak']} "
            f"| {_season_pnl_str(r['early_pk'], None)} "
            f"| {rm['bets']}/{r['ref_r5']} / {rm['unb']:.1f}% / {rm['pnl']:+.2f}u({rm['roi']:+.1f}%) "
            f"| {r['dev_ov']:.1f}% / {r['ref_ov']:.1f}% |"
        )
    md.extend([
        "",
        f"- **113 周配对 Bootstrap（纯 19:00 早盘 `d=0.991` vs `d=1.0`）**：{c1exp._paired_week_boot(pk_10, pk_991, dev_weeks, None)}",
        "",
        "## 二、与现役 C1 临场配对（早临一致率、路线 A 严 S2 与现役路线 B 分层）",
        "",
        "| 早盘版本 | Dev早临一致 | 26-27早临一致 | 策略 | Dev单数 | 不败率 | 实盘PnL(ROI) | 实盘DD | 连黑/连亏日 | Dev分季PnL(ROI) | 26-27实盘PnL(ROI) |",
        "| :--- | :---: | :---: | :--- | ---: | ---: | :--- | ---: | :---: | :--- | :--- |",
    ])
    for lbl, r in (("C1早盘 decay=1.0 (现役)", r10), ("C1早盘 decay=0.991 (候选)", r991)):
        ad = f"{r['agree_dev'][0]}/{r['agree_dev'][1]} ({r['agree_dev'][0]/max(1,r['agree_dev'][1])*100:.1f}%)"
        ar = f"{r['agree_ref'][0]}/{r['agree_ref'][1]} ({r['agree_ref'][0]/max(1,r['agree_ref'][1])*100:.1f}%)"
        for rlbl, rkey in (("路线A(严S2)", "route_a"), ("路线B分层(现役)", "route_b")):
            df_r = r[rkey]
            dm = c1exp._metrics_full(df_r.loc[df_r["season"].isin(c1exp.DEV_SEASONS)], n_dev_w, "stake_prod")
            rm = c1exp._metrics_full(df_r.loc[df_r["season"].eq(c1exp.REF_SEASON)], 1, "stake_prod")
            md.append(
                f"| {lbl} | {ad} | {ar} | {rlbl} | {dm['bets']} | {dm['unb']:.2f}% "
                f"| {dm['pnl']:+.2f}u({dm['roi']:+.2f}%) | {dm['pnl_dd']:.2f}u | {dm['b_streak']}/{dm['d_streak']} "
                f"| {_season_pnl_str(df_r, 'stake_prod')} | {rm['bets']}单/{rm['pnl']:+.2f}u({rm['roi']:+.1f}%) |"
            )
    md.extend([
        "",
        f"- **113 周配对 Bootstrap（路线 A 严 S2，`d=0.991` vs `d=1.0`）**：{c1exp._paired_week_boot(r10['route_a'], r991['route_a'], dev_weeks, 'stake_prod')}",
        f"- **113 周配对 Bootstrap（路线 B 分层现役，`d=0.991` vs `d=1.0`）**：{c1exp._paired_week_boot(r10['route_b'], r991['route_b'], dev_weeks, 'stake_prod')}",
    ])
    REPORT_PATH.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"终审报告已落盘：{REPORT_PATH}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="C1 早盘 decay=0.991 36 窗双 seed 终审")
    parser.add_argument("--smoke", action="store_true", help="仅跑最轻单窗 2023-24_2023-08 验证链路与耗时")
    parser.add_argument("--workers", type=int, default=8, help="并发进程数（默认 8）")
    parser.add_argument("--inner-threads", type=int, default=2, help="每进程树线程数（默认 2）")
    args = parser.parse_args()

    _set_below_normal_priority()
    t0 = time.perf_counter()
    early_base = RawOOFStore(c1exp.EARLY_RAW)
    live_base = RawOOFStore(c1exp.L0_RAW)
    exp_store = RawOOFStore(c1exp.EXP_RAW_DIR)

    early_wids = early_base.list_windows("B0_early")
    live_wids = live_base.list_windows("V32_clean_base_live")
    done_set = set(exp_store.list_windows(MODEL_NAME))

    if args.smoke:
        target_wid = early_wids[0]
        print(f"[冒烟] 单窗试跑 {MODEL_NAME} / {target_wid}（inner_threads={args.inner_threads}）...", flush=True)
        _worker_init(args.inner_threads)
        wid, n_tr, n_va, dt = _worker_run_one(target_wid)
        eds_meta = pd.read_parquet(
            c1exp.EARLY_DS, columns=[*c1exp.KEY, "team_played_min", "league", "is_half", "label_available_at"],
            use_threads=False,
        )
        eds_meta["match_id"] = pd.to_numeric(eds_meta["match_id"], errors="raise").astype(np.int64)
        eds_meta = eds_meta.drop_duplicates(list(c1exp.KEY))
        rep_one = c1exp._replay_store_with_raw_odd(exp_store, MODEL_NAME, eds_meta, first_component_only=False, window_ids=[wid])
        print(f"[冒烟通过] {wid}: train={n_tr}, valid={n_va}, replay_rows={len(rep_one)}, 耗时={dt:.1f}s", flush=True)
        return 0

    # 从大窗到小窗倒序提交，避免尾部大窗拖长木桶耗时
    pending = [wid for wid in reversed(early_wids) if wid not in done_set]
    total = len(early_wids)
    completed = total - len(pending)
    print(
        f"[阶段 1/2] 启动 {MODEL_NAME} (decay={TARGET_DECAY}, seeds=(42,2024))："
        f"总 {total} 窗，已完成 {completed}，待跑 {len(pending)}（workers={args.workers}, inner_threads={args.inner_threads}）",
        flush=True,
    )
    if pending:
        run_started = time.perf_counter()
        newly_done = 0
        with ProcessPoolExecutor(
            max_workers=min(int(args.workers), len(pending)),
            initializer=_worker_init,
            initargs=(args.inner_threads,),
        ) as pool:
            futs = {}
            for idx, wid in enumerate(pending):
                if 0 < idx < int(args.workers):
                    time.sleep(1.0)
                futs[pool.submit(_worker_run_one, wid)] = wid
            for fut in as_completed(futs):
                wid, n_tr, n_va, dt = fut.result()
                completed += 1
                newly_done += 1
                elapsed = time.perf_counter() - run_started
                eta = elapsed / newly_done * (len(pending) - newly_done)
                print(
                    f"[{completed}/{total}] {wid} 完成（tr={n_tr}, va={n_va}, 本窗={dt:.1f}s, 累计={elapsed:.1f}s, ETA≈{eta:.0f}s）",
                    flush=True,
                )

    _evaluate_and_report(t0, early_wids, live_wids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

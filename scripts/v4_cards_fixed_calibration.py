"""六个预注册 Dev 窗：只为冻结的原名单比较概率误差，绝不重新选单、拟合或写回模型。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import pandas as pd

from infrastructure.eval_protocol import window_calendar_block_bootstrap
from scripts import v4_cards_decomp as cd

WINDOWS = ("2023-24_2023-09", "2023-24_2023-11", "2024-25_2025-02",
           "2024-25_2025-03", "2025-26_2025-10", "2025-26_2025-11")
KEY = cd.ev.KEY
SM = ["CardSmooth_" + p for p in cd.t.PROBS]
SHA = cd.t.sha_file
check = cd.check


def half_correction(probs, prior, legal):
    """原线性头的先验对数偏置不动，只将其余对数修正乘 0.5；不可达状态始终为 0。"""
    probs, prior, legal = np.asarray(probs), np.asarray(prior), np.asarray(legal)
    check(probs.ndim == 2 and probs.shape[1] == 5 and probs.shape == prior.shape == legal.shape
          and legal.dtype == bool, "five-state shape/mask")
    for v in (probs, prior):
        check(np.isfinite(v).all() and (v >= 0).all() and (v[~legal] == 0).all()
              and np.allclose(v.sum(1), 1, atol=1e-10, rtol=0), "illegal five-state mass")
    check((probs[legal] > 0).all() and (prior[legal] > 0).all(), "undefined legal log correction")
    h = np.sqrt(probs) * np.sqrt(prior)
    return h / h.sum(axis=1, keepdims=True)


def fixed_roster(frame):
    # 仅复原上轮原始名单；本函数不接收候选概率、结果或任何新阈值。
    scope = frame[KEY + ["line", "CardSmooth"]]
    chosen = []
    for _, v in scope.groupby(["window_id", "price_origin"], sort=True):
        k = int(np.ceil(v.match_id.nunique() * .10))
        chosen.extend(cd.ev.sorted_best(v, "CardSmooth").head(k).index)
    return scope.index.isin(chosen)


def score_rows(frame, probs, prior, legal):
    frame = frame.reset_index(drop=True)
    roster = fixed_roster(frame)
    candidate = half_correction(probs, prior, legal)
    labels = frame.pure_unit.to_numpy()[:, None] == cd.t.UNIT
    check(labels.any(1).all() and not (labels & ~legal).any(), "invalid/impossible settled label")
    r = frame[KEY + ["sales_day"]].copy()
    r["old_roster"] = roster
    for name, p in (("base", probs), ("half", candidate)):
        r["brier_" + name] = np.square(p - labels).sum(1)
        r["nll_" + name] = -np.log(p[labels])
    return r


def window_rows(w, v):
    # 先验证文件与同窗身份，再打开概率；旧专家仅提供独立保存的同期先验，不作新模型。
    s = cd.OUT / "agy_smooth_v1" / "smooth" / w
    z = cd.t.ROOT / "artifacts/m4_pred_arch/p6_s_31w_runs/big5_live" / w
    sr = cd.validated_result(s, w, "smooth")
    wr = cd.c.read(z / "window_manifest.json")
    meta = cd.c.read(z / "S_card_expert.meta.json")
    check(wr["state"] == "VERIFIED" and wr["window_id"] == w and meta["prior_source"] == "B04_B_theoretical"
          and sr["cohort"] == "strict_T20_Dev_card" and sr["exposure_rows"] == 0
          and sr["evidence"]["pack_sha256"] == meta["data_sha256"] == cd.PACK_SHA
          and sr["evidence"]["feature_order"] == meta["feature_cols"]
          and SHA(z / "S_card_expert.meta.json") == wr["meta_sha256"]
          and SHA(z / "S_replace.parquet") == wr["S_replace_sha256"], "mismatched prior or forecast identity")
    a = pd.read_parquet(s / "predictions.parquet")
    old = pd.read_parquet(z / "S_replace.parquet", filters=[("mcat", "==", "card")],
                          columns=["window_id", "match_id", "market", "side", "is_star", "legal_mask", *cd.b4.MP])
    check(w in WINDOWS and a.match_id.dtype == old.match_id.dtype == v.match_id.dtype == np.dtype("int64")
          and a.window_id.eq(w).all() and a.season.eq(w[:7]).all() and a.mcat.eq("card").all()
          and a.match_id.gt(0).all() and a.price_origin.isin(["observed", "model_derived"]).all()
          and set(a.price_origin) == {"observed", "model_derived"}
          and (a.decision_at == a.kickoff_utc - pd.Timedelta(minutes=20)).all()
          and a.kickoff_utc.dt.strftime("%Y-%m").eq(w[-7:]).all(), "window, clock, source or ID")
    v = cd.b4.enrich(cd.b4.contract_quotes(v), "B04_B_5state_init_score")
    v = v.assign(price_origin=np.where(v.is_star, "model_derived", "observed"))
    order = cd.align_candidate(v, a, w)   # 整窗精确核验行键、盘口、报价、赛果、时钟，再同序。
    v = v.iloc[order]
    old = old.rename(columns={"market": "market_key", "side": "side_tag"}).assign(
        price_origin=np.where(old.is_star, "model_derived", "observed")).set_index(KEY, verify_integrity=True)
    idx = pd.MultiIndex.from_frame(a[KEY])
    check(idx.is_unique and idx.symmetric_difference(old.index).empty, "prior does not cover frozen cohort")
    old = old.loc[idx]
    check(np.array_equal(v[cd.b4.MP], old[cd.b4.MP], equal_nan=True), "recomputed prior differs from archive")
    log_pi, legal, fallbacks = cd.log_prior(v)
    ticks = old.legal_mask.to_numpy(dtype=np.int64)
    check(np.array_equal(legal, (ticks[:, None] & (1 << np.arange(5))) > 0)
          and fallbacks == sr["evidence"]["solver"]["prior_fallback_valid"]
          and fallbacks == 0, "unsupported prior fallback or geometry mismatch")
    # 精确复用原模型合法位上的 1e-35 偏置下限，不给非法状态加 eps。
    pi = np.where(legal, np.exp(log_pi), 0.)
    pi /= pi.sum(1, keepdims=True)
    p = a[SM].to_numpy(dtype=np.float64)
    check(np.allclose(p @ cd.t.UNIT, a.CardSmooth, atol=2e-15, rtol=0), "archived score/probability mismatch")
    scored = score_rows(a, p, pi, legal)
    return scored, {"frozen_prediction_sha256": sr["outputs"]["predictions.parquet"],
                    "prior_archive_sha256": wr["S_replace_sha256"], "fallback_rows": fallbacks}


def run(windows):
    path = cd.PACK / "big5_live_dev_clean.parquet"
    cfg = cd.b4.base.load_config(cd.PACK / "research_base_v1.yaml")
    manifest = cd.c.read(cd.PACK / "manifest.json")
    check(manifest["clock_semantics"] == "strict_t20_rebuilt_4season" and
          set(manifest["tracks"]["big5_live"]["seasons"]) == set(cd.t.DEV)
          and manifest["tracks"]["big5_live"]["sha256"] == cd.PACK_SHA
          and cd.b4.base.semantic(cfg) == cd.CFG_SHA, "changed Dev-only pack or config")
    # _track_plan 在同一文件句柄验整表字节；不用任何训练行，不重新定义月窗。
    f, plan = cd.b4._track_plan(path, cd.PACK_SHA, "big5_live", json.dumps(cfg), True, 0, True)
    by_window = {w: vi for w, _, vi in plan}
    frames, proof, bounds = [], {}, {}
    start = time.perf_counter()
    for n, w in enumerate(windows, 1):
        v = f.loc[by_window[w]]
        scored, proof[w] = window_rows(w, v.loc[v.mcat.eq("card")])
        frames.append(scored)
        first = pd.Timestamp(w[-7:] + "-01", tz="UTC")
        last = first + pd.offsets.MonthBegin(1) - pd.Timedelta(microseconds=1)
        bounds[w] = tuple((d.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).date().isoformat()
                          for d in (first, last))
        elapsed = time.perf_counter() - start
        print(f"[{n}/{len(windows)}] {w} 固定名单 DONE | 已耗 {elapsed:.1f}s | 预计剩余 {elapsed*(len(windows)-n)/n:.1f}s",
              file=sys.stderr, flush=True)
    all_rows = pd.concat(frames, ignore_index=True)
    scores = ["brier_base", "brier_half", "nll_base", "nll_half"]
    primary = all_rows.loc[all_rows.old_roster & all_rows.price_origin.eq("observed")]
    # 7天为主，14天为同口径敏感性；不跨月抽块，零样本日保留。
    pair = primary[scores[:2]].to_numpy()
    cis = {str(d): window_calendar_block_bootstrap(primary.window_id, primary.sales_day, pair, np.ones_like(pair),
                  window_bounds=bounds, block_days=d, seed=42, n_boot=2000) for d in (7, 14)}
    status = "INCONCLUSIVE"
    if all(x["status"] == "OK" for x in cis.values()):
        if all(x["ci_high"] < 0 for x in cis.values()):
            status = "SUPPORT_IN_THESE_DEV_WINDOWS_ONLY"
        elif cis["7"]["ci_low"] > 0:
            status = "NEGATIVE"
    summaries = []
    for name, subset in (("full", all_rows), ("frozen_roster", all_rows.loc[all_rows.old_roster])):
        for origin, g in subset.groupby("price_origin"):
            summaries.append(dict(scope=name, price_origin=origin, rows=len(g), fixtures=int(g.match_id.nunique()),
                                  **g[scores].mean().to_dict()))
    fixed = primary[KEY].sort_values(KEY).to_csv(index=False, lineterminator="\n").encode()
    return {"status": status if tuple(windows) == WINDOWS else "SMOKE_ONLY", "pack_sha256": cd.PACK_SHA,
            "coefficient": .5, "fits": 0, "exposure_rows": 0, "windows": list(windows), "source_proof": proof,
            "observed_roster_sha256": hashlib.sha256(fixed).hexdigest(), "primary_n": len(primary),
            "per_window_primary_n": {w: int(n) for w, n in primary.window_id.value_counts().items()},
            "primary_delta_brier_candidate_minus_base": cis["7"]["point_estimate"],
            "intervals": cis, "scores_lower_is_better": summaries,
            "limitation": "Retrospective Dev subset; no new selections, profit evaluation or deployment."}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true", help="仅测首窗连通性；不能作科学裁决")
    ap.add_argument("--receipt", type=Path, help="只新建 JSON 诊断回执；不覆盖既有文件")
    args = ap.parse_args()
    result = run(WINDOWS[:1] if args.smoke else WINDOWS)
    body = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    if args.receipt:
        with args.receipt.open("x", encoding="utf-8") as out:
            out.write(body)
    print(body)

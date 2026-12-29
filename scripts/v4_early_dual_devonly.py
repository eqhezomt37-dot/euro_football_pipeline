"""Frozen Early V2 43F Dev dual-tree OOF; separate smoke and full31 artifacts."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
import psutil

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from scripts import kaggle_m3_batch4_runner as b4
from products import settlement

ROOT = Path("D:/euro_football_pipeline")
DATA = ROOT / "artifacts/v4_early_contract_v2/big5_early_dev_43f_v2.parquet"
DEST = DATA.parent / "dual_31w_43f_v2"
PIN = "4c13f4ca6871c604a354c113778c3aaaea5e716fb592bd7cf7971af297e663de"
DEV = ("2023-24", "2024-25", "2025-26")
WINDOWS = tuple(f"{y}-{str(y+1)[-2:]}_{k:04d}-{m:02d}" for y in (2023, 2024, 2025)
                for k, m in [(y, n) for n in range(8, 13)] + [(y+1, n) for n in range(1, 7 if y == 2023 else 6)])
SEEDS = (42, 2024, 7, 100, 2025)
MEMBERS = (("B04_B_5state_init_score", "lightgbm"), ("B04_C_hist_freq_prior_resid_xgb", "xgboost"))
P5, U = b4.b3.P5, b4.UNITS
META = ["match_id", "market_key", "side_tag", "line", "is_half", "is_star", "season", "kind",
        "mcat", "market", "price_origin", "hk_odds", "kickoff_utc", "decision_at", "label_available_at",
        "unit", "y_unb", "league", "team_played_min", "pool_tag"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def strict_early(f):
    check(f.match_id.dtype == np.dtype("int64") and f.match_id.gt(0).all(), "positive int64 ID required")
    check(f.season.isin(("2022-23", *DEV)).all(), "non-Dev season")
    kick, at, quote, ready, asof, six = (pd.to_datetime(f[c], utc=True, format="mixed")
        for c in ("kickoff_utc", "cutoff_1900_utc", "quote_time", "label_available_at",
                  "decision_as_of_utc", "six_feature_cutoff_utc"))
    planned = (kick - pd.Timedelta(hours=4)).dt.floor("D") + pd.Timedelta(hours=11)
    check(at.eq(planned).all() and at.eq(asof).all() and at.eq(six).all()
          and quote.le(at).all() and ready.ge(kick + pd.Timedelta(minutes=150)).all()
          and ready.lt(pd.Timestamp("2026-07-01", tz="UTC")).all(), "Early time or maturity contract")
    check(not (f.kind.isin(("total", "team_total")) & f.line.lt(0)).any(), "negative total lines")
    return f.loc[at.lt(kick)].copy(), int(at.ge(kick).sum()), f.loc[at.ge(kick), "match_id"].nunique()


def validate_fold(w, tr, va):
    cut = min(pd.Timestamp(w[-7:]+"-01", tz="UTC"), va._decision.min())
    check(len(tr)>0 and len(va)>0 and tr._ready.lt(cut).all() and tr._decision.lt(cut).all()
          and not set(tr.match_id) & set(va.match_id)
          and va._decision.lt(va.kickoff_utc).all() and tr._decision.lt(tr.kickoff_utc).all()
          and va.season.eq(w[:7]).all() and va.kickoff_utc.dt.strftime("%Y-%m").eq(w[-7:]).all(),
          "fold maturity, identity or calendar conflict")
    return cut


@lru_cache(maxsize=1)
def load():
    raw = DATA.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == PIN, "frozen asset SHA mismatch")
    f = pd.read_parquet(io.BytesIO(raw),use_threads=False)
    del raw
    check(f.shape == (250024, 144), "43F source shape changed")
    f, dropped, fixtures = strict_early(f)
    check((dropped, fixtures, len(f)) == (1268, 34, 248756), "boundary denominator changed")
    cfg = b4.base.load_config(CODE/"configs/research_base_v1.yaml")
    cols = cfg["tracks"]["big5_early"]["full_features"]
    check(len(set(cols)) == len(cols) == 43 and cfg["reference"]["history_months"] == 36, "43F contract changed")
    f = b4.base.prepare(f, "big5_early", cfg, allow_m008_floor_proxy=True)
    check(len(f) == 248756 and f._decision.eq(pd.to_datetime(f.cutoff_1900_utc, utc=True)).all(),
          "prepare changed Early coverage or cutoff")
    plan = {w: (t,v) for w,t,v in b4.base.windows(f,cfg,0)}
    check(tuple(plan) == WINDOWS and sum(len(v) for t,v in plan.values()) == 182056, "31-window denominator changed")
    f["decision_at"] = f._decision
    keep = list(dict.fromkeys(cols + META + ["side", "_decision", "_ready", "pair_id", "eff_line", "opp_hk_odds",
             "quote_bookmaker", "quote_timing", "source_bookmaker", "snapshot_id", "quote_time"]))
    f = f[keep]
    return f, plan, cols, cfg


@contextmanager
def tree_threads(n):
    import lightgbm as lgb
    import xgboost as xgb
    lt, xt, dm = lgb.train, xgb.train, xgb.DMatrix
    old = os.environ.get("OMP_NUM_THREADS", "1")
    os.environ["OMP_NUM_THREADS"] = str(n)
    try:
        with patch.object(lgb,"train",side_effect=lambda p,*a,**kw: lt(dict(p,num_threads=n),*a,**kw)), \
             patch.object(xgb,"train",side_effect=lambda p,*a,**kw: xt(dict(p,nthread=n),*a,**kw)), \
             patch.object(xgb,"DMatrix",side_effect=lambda *a,**kw: dm(*a,**dict(kw,nthread=n))):
            yield
    finally:
        os.environ["OMP_NUM_THREADS"] = old


def validate_probs(p, mask, unit):
    legal = (np.asarray(mask,dtype=np.int64)[:,None] & (1<<np.arange(5))) != 0
    check(p.shape == legal.shape and np.isfinite(p).all() and (p>=0).all()
          and len(unit)==len(legal) and np.isin(unit,U).all() and legal[np.arange(len(legal)),np.searchsorted(U,unit)].all()
          and np.allclose(p.sum(axis=1),1.,rtol=0,atol=1e-12) and not p[~legal].any(), "illegal five-state probabilities")


def fit_members(tr, va, cols, cfg, seeds, threads):
    train, valid = (b4.enrich(b4.contract_quotes(z),MEMBERS[0][0]) for z in (tr,va))
    mask = b4.geometry(valid)[2]
    preds, fits = [], 0
    with tree_threads(threads):
        for exp,family in MEMBERS:
            cache, ctx, scores = {}, b4._make_eval_ctx(valid,cols), {}
            for seed in seeds:
                pred,n = b4.fit_seed(tr,exp,cols,cfg,seed,family,"cpu",train,_train_cache=cache)
                scores[seed] = pred(valid,_ctx=ctx)
                validate_probs(scores[seed],mask,valid.unit.to_numpy())
                fits += n
            preds.append(b4.b3.score_frame(scores,seeds,"5STATE",valid.index)[P5].to_numpy())
    check(fits == 2*len(seeds), "physical fit count changed")
    return preds,mask,fits


def identity(cfg, cols, seeds):
    sources = [__file__, b4.__file__, b4.b3.__file__, b4.base.__file__, b4.batch.__file__, settlement.__file__]
    return dict(data_sha256=PIN, config=b4.base.semantic(cfg), features=cols, seeds=list(seeds),
                members=[list(m) for m in MEMBERS], windows=list(WINDOWS), history_months=36,
                boundary_dropped_rows=1268, boundary_dropped_fixtures=34, exposure_rows=0,
                maturity_evidence="frozen_M008_150m_floor_proxy", source_sha256={
                    Path(p).name:hashlib.sha256(Path(p).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in sources},
                versions={p:version(p) for p in ("numpy","pandas","scipy","lightgbm","xgboost","pyarrow")})


def verified(folder, expected):
    r = json.loads((folder/"receipt.json").read_bytes())
    check(all(r.get(k)==v for k,v in expected.items()) and r.get("illegal_mass")==0
          and r.get("physical_fits")==2*len(expected["identity"]["seeds"])
          and b4.base.file_sha(folder/"predictions.parquet")==r.get("prediction_sha256"), "partition identity/hash mismatch")
    return r


@contextmanager
def window_lock(folder):
    # A killed process releases the OS lock; committed windows never refit.
    folder.parent.mkdir(parents=True,exist_ok=True)
    with folder.with_suffix(".lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def run_window(w, smoke, threads):
    check(w in WINDOWS, "unknown window")
    folder = (DEST/"smoke_seed42" if smoke else DEST)/w
    with window_lock(folder):
        return _run_window(w,smoke,threads,folder)


def _run_window(w, smoke, threads, folder):
    t0 = time.monotonic()
    f,plan,cols,cfg = load()
    ti,vi = plan[w]
    tr,va = f.loc[ti],f.loc[vi]
    cut = validate_fold(w,tr,va)
    seeds = (42,) if smoke else SEEDS
    exp = dict(identity=identity(cfg,cols,seeds), window=w, diagnostic_only=smoke, rows=len(va),
               train_rows=len(tr), cutoff=cut.isoformat(), max_ready=tr._ready.max().isoformat())
    if folder.exists():
        return verified(folder,exp)
    preds,mask,fits = fit_members(tr,va,cols,cfg,seeds,threads)
    out = va[META].copy()
    out["window_id"],out["legal_mask"] = w,mask
    for suffix,p in zip(("lgbm","xgb"),preds):
        out[[c+"_"+suffix for c in P5]],out["ev_unit_"+suffix] = p,p@U
    both = (preds[0]+preds[1])*.5
    validate_probs(both,mask,va.unit.to_numpy())
    out[P5],out["ev_unit"] = both,both@U
    check(out.match_id.dtype==np.dtype("int64") and not out.duplicated(["match_id","market_key","side_tag","line"]).any(), "output key dtype or duplicate")
    proc = psutil.Process()
    rec = dict(exp, physical_fits=fits, illegal_mass=0., threads=threads, seconds=time.monotonic()-t0,
               peak_worker_mib=getattr(proc.memory_info(),"peak_wset",proc.memory_info().rss)/1024**2)
    folder.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent,prefix=".early-") as temp:
        stage = Path(temp)/"ready"; stage.mkdir()
        out.to_parquet(stage/"predictions.parquet",index=False)
        rec["prediction_sha256"] = b4.base.file_sha(stage/"predictions.parquet")
        (stage/"receipt.json").write_text(json.dumps(rec,ensure_ascii=False,indent=2),"utf-8")
        stage.rename(folder)
    return rec


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--mode",choices=("smoke","full31"),required=True)
    parser.add_argument("--workers",type=int,choices=range(1,7),default=1)
    parser.add_argument("--threads",type=int,choices=range(1,9),default=1)
    args = parser.parse_args()
    check(args.workers*args.threads <= max(1, int((os.cpu_count() or 1)*.75)), "CPU budget exceeded")
    smoke = args.mode=="smoke"
    windows = WINDOWS[:1] if smoke else WINDOWS
    start,records = time.monotonic(),{}
    def done(r):
        records[r["window"]] = r
        n = len(records)
        print(f"[{n}/{len(windows)}] {r['window']} | 本步 {r['seconds']:.1f}s | 预计剩余 {(time.monotonic()-start)*(len(windows)-n)/n:.0f}s",flush=True)
    if smoke or args.workers==1:
        for w in windows:
            done(run_window(w,smoke,args.threads))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(run_window,w,False,args.threads) for w in windows]):
                done(future.result())
    if not smoke:
        check(sum(x["rows"] for x in records.values())==182056 and sum(x["physical_fits"] for x in records.values())==310
              and all(x["identity"]==records[WINDOWS[0]]["identity"] for x in records.values()), "incomplete full31 ledger")
        summary = dict(identity=records[WINDOWS[0]]["identity"], rows=182056, physical_fits_total=310, illegal_mass=0.,
                       partitions={w:b4.base.file_sha(DEST/w/"receipt.json") for w in WINDOWS})
        p = DEST/"summary.json"
        if p.exists():
            check(json.loads(p.read_bytes())==summary,"summary identity mismatch")
        else:
            with tempfile.TemporaryDirectory(dir=DEST,prefix=".summary-") as temp:
                q = Path(temp)/"summary.json"
                q.write_text(json.dumps(summary,ensure_ascii=False,indent=2),"utf-8")
                q.rename(p)


if __name__=="__main__":
    main()

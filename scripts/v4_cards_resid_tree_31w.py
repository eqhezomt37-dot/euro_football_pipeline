"""冻结市场残差预测：两折前向线性先验；历史牌盘和角球分开验收。"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

from scripts import v4_cards_arch_ablation as aa
from scripts.v4_fullmarket_resid_archive import frozen_window

cd, fc, check = aa.cd, aa.fc, aa.check
RAW, REG = "C_resid_raw", "C_resid_reg"
XGB, DUAL = "C_resid_reg_xgb", "C_resid_dual"
CHOICES = {"raw":RAW, "reg":REG, "reg_xgb":XGB}
XGB_REG = dict(n_estimators=200,learning_rate=.015,max_depth=4,min_child_weight=200,
               reg_lambda=10.,subsample=.8,colsample_bytree=.8)
# Fewer trees, smaller steps/leaves and stronger regularization; no validation-based selection.
REGULARIZED = dict(n_estimators=200, learning_rate=.015, num_leaves=15, min_child_samples=200, reg_lambda=10.)
GOLD = dict(zip(fc.WINDOWS, [
    "3cea5da8237595f3dc2777ae21a6c61ed9b36ccb7a6403bdeb34e84930b21a4e",
    "a59c3fd8faa983145d729f9f30f20c9402a17cdceed49cc08660fe0eda53dc30",
    "d014370a18eee9e702143bce24244fad4c6c14dc5b86163a0bab7dc0c7706b72",
    "7ece88ef07a3471db304bd5182bf64ede27d79d6359707248e61f3c0bdcc018e",
    "41a6dca488b1980dfd698310cb7e904882c69052ef6b8bfe750b3dc1e503878f",
    "9fd610428644a427095e8c99a65cc4afa7155de5362443038dc7519b7c1a782a"]))
inputs = lru_cache(maxsize=1)(cd.checked_inputs)


def forward_pairs(tr):
    d = tr._decision.dt.floor("D")
    check(tr.index.is_unique and d.notna().all() and not d.groupby(tr.match_id).nunique().gt(1).any(),
          "ambiguous fixture or decision day")
    blocks = np.array_split(np.array(sorted(d.unique()), dtype=object), 3)
    check(all(len(b) for b in blocks), "insufficient dates")
    for b in blocks[1:]:
        hold = tr.loc[d.isin(b)]
        cut = hold._decision.min()
        learn = tr.loc[d.lt(b[0]) & tr._ready.lt(cut)]
        check(len(learn) and not set(learn.match_id) & set(hold.match_id)
              and learn._decision.max() < cut and learn._ready.ge(learn.kickoff_utc + pd.Timedelta(minutes=150)).all(),
              "invalid historical maturity/overlap")
        yield learn, hold


def recipe(cfg, arm):
    check(arm in (RAW, REG, XGB), "unknown recipe")
    if arm == RAW:
        return cfg
    result = deepcopy(cfg)
    if arm == XGB:
        result["models"]["xgboost"].update(XGB_REG)
    else:
        result["models"]["lightgbm"].update(REGULARIZED)
    return result


def raw_reference(w, a, p):
    keys = a[aa.KEY].reset_index(drop=True)
    order = keys.sort_values(aa.KEY).index
    h = hashlib.sha256(np.asarray(p[order], dtype="<f8").tobytes()).hexdigest()
    check(w not in GOLD or GOLD[w] == h, "exp04 raw probability mismatch: "+w+" "+h)
    return h


def predict_pair(tr, va, cols, cfg, val, arms=(RAW, REG)):
    parts, receipts = [], []
    for learn, hold in forward_pairs(tr):
        p, _ = cd.smooth(learn, hold, cols)
        parts.append(pd.DataFrame(p, index=hold.index))
        receipts.append(dict(rows=len(learn), held=len(hold), max_ready=str(learn._ready.max()),
                             first_held=str(hold._decision.min())))
    oo = pd.concat(parts, verify_integrity=True)
    meta = tr.loc[tr.index.isin(oo.index)]
    inner = oo.loc[meta.index].to_numpy(np.float64)
    geom = cd.b4.geometry(va)[2]
    for f, prior in ((meta, inner), (va, val)):
        aa.check_probs(prior, (cd.b4.geometry(f)[2][:, None] & (1 << np.arange(5))) > 0, f.unit.to_numpy())
    y = np.searchsorted(cd.t.UNIT, meta.unit.to_numpy())

    def prior(frame, mask=None):
        if frame is meta:
            return inner
        check(frame is va, "unexpected prior alignment")
        return val

    out = {}
    for arm in arms:
        family = "xgboost" if arm == XGB else "lightgbm"
        pred, count = cd.b4._fit(meta, y, cols, family, recipe(cfg, arm), 42, None,
                                  "cpu", "B04_B_5state_init_score", 5, prior=prior)
        check(count == 1, "unexpected fit count")
        out[arm] = cd.b4._restrict(pred(va), geom)
    if REG in out and XGB in out:
        out[DUAL] = .5 * out[REG] + .5 * out[XGB]
    return out, receipts


def corner_pack(pack,cfg,w):
    # 取同一个已验签全市场窗后再分域；绝不更改牌盘历史 runner（其源码在旧收据中验签）。
    frame,plan=cd.b4._track_plan(pack,cd.PACK_SHA,"big5_live",json.dumps(cfg),True,0,True)
    tr_i,va_i={name:(ti,vi) for name,ti,vi in plan}[w]
    tr,va=(frame.loc[idx].loc[lambda f:f.mcat.eq("corner")] for idx in (tr_i,va_i))
    cut=min(pd.Timestamp(w[-7:]+"-01",tz="UTC"),va._decision.min())
    for f in (tr,va):
        check(len(f) and f.match_id.dtype==np.dtype("int64") and f.match_id.gt(0).all()
              and f.season.isin(cd.t.DEV).all() and f._decision.eq(f.kickoff_utc-pd.Timedelta(minutes=20)).all(),
              "corner ID, market, season or strict clock")
    check(tr._ready.notna().all() and tr._ready.lt(cut).all()
          and tr._ready.ge(tr.kickoff_utc+pd.Timedelta(minutes=150)).all()
          and not set(tr.match_id)&set(va.match_id) and va.season.eq(w[:7]).all()
          and va.kickoff_utc.dt.strftime("%Y-%m").eq(w[-7:]).all(),"corner maturity/overlap/window")
    cols=list(cfg["tracks"]["big5_live"]["full_features"])
    check(len(cols)==len(set(cols))==54,"corner feature order")
    # 同期同场同市场配对报价，理论先验仍出自唯一 B04_B 算子。
    def prepare(f):
        return cd.b4.enrich(cd.b4.contract_quotes(f),"B04_B_5state_init_score")
    return prepare(tr),prepare(va),cols,cut


def run_window(w, dest, arms=(RAW, REG), market="card"):
    started = time.perf_counter()
    check(w in cd.c.WINDOWS, "unknown window")
    record, pack, cfg = inputs()
    check(market in ("card","corner"), "unsupported market")
    if market=="card":
        anchor = cd.OUT/"agy_smooth_v1"/"smooth"/w
        signed = cd.validated_result(anchor, w, "smooth")
        a = pd.read_parquet(anchor/"predictions.parquet")
        tr, va, cols, cut = cd.read_pack(pack, cfg, w)
        check(signed["evidence"]["pack_sha256"] == cd.PACK_SHA and signed["evidence"]["feature_order"] == cols
              and len(cols) == 54 and not signed["exposure_rows"] and a.season.isin(cd.t.DEV).all()
              and tr._ready.max() < cut and not set(tr.match_id) & set(va.match_id)
              and a.mcat.eq("card").all() and a.window_id.eq(w).all()
              and np.array_equal(a.price_origin.eq("observed"), a.is_star.eq(0)), "outer input mismatch")
        order = cd.align_candidate(va, a, w)
        s = a[fc.SM].to_numpy(dtype=np.float64)
        val = np.empty_like(s)
        val[order] = s
        x,prob,_=cd.frozen(w,record)
        aligned=aa.align_keys(x[aa.KEY+[cd.L]].assign(**dict(zip(aa.PROB,prob.T))),a)
        base_p=aligned[aa.PROB].to_numpy()
        check(np.array_equal(a[cd.L],aligned[cd.L]) and np.allclose(a[cd.D],base_p@cd.t.UNIT,atol=2e-15,rtol=0),
              "anchor scores")
        anchor_sha=signed["outputs"]["predictions.parquet"]
        smooth_name=cd.S
    else:
        tr,va,cols,cut=corner_pack(pack,cfg,w)
        x,anchor_sha=frozen_window(w,record)
        a=x.loc[x.mcat.eq("corner")].reset_index(drop=True).copy()
        order=cd.align_candidate(va,a,w)
        with threadpool_limits(limits=1):
            val,proof=cd.smooth(tr,va,cols)
        check(proof["physical_head_fits"]==1,"corner outer linear fit count")
        s=val[order]
        smooth_name="CornerSmooth"
        a[[smooth_name+"_"+k for k in aa.PROB]]=s
        base_p=a[aa.PROB].to_numpy()
    with threadpool_limits(limits=1):
        pair,folds=predict_pair(tr,va,cols,cfg,val,arms)
    ps={smooth_name:s,cd.D:base_p,**{k:v[order] for k,v in pair.items()}}
    mask = cd.log_prior(va)[1][order]
    for arm, p in ps.items():
        yy = aa.check_probs(p, mask, a.pure_unit.to_numpy())
        a[arm] = p @ cd.t.UNIT
        a[arm+"_brier"] = ((p-yy)**2).sum(1)
        a[arm+"_p0"] = (p[:, 2]-yy[:, 2])**2
        if arm in pair:
            a[[arm+"_"+k for k in aa.PROB]] = p
    h = raw_reference(w, a, ps[RAW]) if RAW in ps and market=="card" else None
    dest = Path(dest)
    path = dest/(w+".parquet")
    a.to_parquet(path, index=False)
    evidence = dict(window=w, key_sha256=aa.key_digest(a), prediction_sha256=cd.t.sha_file(path),
                    raw_sorted_f64_sha256=h, exp04_exact=(h is not None and w in GOLD), shared_prior_fits=len(folds), tree_fits=len(arms),
                    inner=folds, anchor_sha256=anchor_sha,
                    seconds=time.perf_counter()-started, worker_peak_mib=cd.t.strict_peak_mib(psutil.Process()))
    if market=="corner":
        ob=x.loc[x.mcat.eq("corner") & x.price_origin.eq("observed")]
        evidence.update(market=market,outer_prior_fits=1,observed_rows=len(ob),
                        monthly_top_n=int(np.ceil(ob.match_id.nunique()*.1)),
                        linear_prior=proof,packed_train_rows=len(tr),validated_features=cols,
                        max_outer_ready=str(tr._ready.max()),first_outer_cut=str(cut),
                        max_illegal_probability=float(max(p[~mask].max(initial=0) for p in ps.values())))
    cd.t.json_write(dest/(w+".json"), evidence)
    return evidence


def summarize(f, windows, market="card", records=None):
    g = f.loc[f.price_origin.eq("observed")].reset_index(drop=True)
    check(not g.duplicated(aa.KEY).any(), "duplicate keys")
    full = tuple(windows) == tuple(cd.c.WINDOWS)
    check(f.mcat.eq(market).all(),"written market mismatch")
    expected_n=519 if market=="card" else sum(rec["monthly_top_n"] for rec in records.values())
    if full:
        check(len(g)==(20230 if market=="card" else sum(rec["observed_rows"] for rec in records.values())),
              "observed row count changed")
    bounds = {}
    for w in windows:
        d = pd.Timestamp(w[-7:]+"-01", tz="UTC")
        bounds[w] = tuple((t.tz_convert("Asia/Shanghai")-pd.Timedelta(hours=12)).date().isoformat()
                          for t in (d, d+pd.offsets.MonthBegin(1)-pd.Timedelta(microseconds=1)))
    smooth_name=cd.S if market=="card" else "CornerSmooth"
    arms = [cd.L, cd.D, smooth_name] + [arm for arm in (RAW, REG, XGB, DUAL) if arm in f]
    rows, masks, intervals = {}, {}, {}
    integer = np.isclose(g.line, np.rint(g.line), rtol=0, atol=1e-9)
    for arm in arms:
        masks[arm] = aa.cohort(g, arm)
        c = g.loc[masks[arm]].sort_values(["kickoff_utc","match_id"], kind="stable")
        check(not full or len(c) == expected_n, "fixed coverage changed")
        hit, unbeaten, loss = c.pure_unit.gt(0), c.pure_unit.ge(0), c.pure_unit.lt(0)
        check(c.hk_odds.notna().all(), "missing historical price")
        metrics = cd.ev.metrics(c.assign(hit=hit, unbeaten=unbeaten))
        rows[arm] = dict(**metrics, wins=int(hit.sum()), pushes=int((c.pure_unit==0).sum()), losses=int(loss.sum()),
                         positive_w=bool(c.pnl_w.sum()>0), int_share=float(integer[masks[arm]].mean()),
                         low_hk_share=float(c.hk_odds.lt(.76).mean()), avg_hk=float(c.hk_odds.mean()),
                         longest_loss=int(loss.groupby((~loss).cumsum()).sum().max()),
                         season_U=c.groupby("season").pure_unit.sum().to_dict(),
                         brier=float(g[arm+"_brier"].mean()) if arm != cd.L else None,
                         integer_push_brier=float(g.loc[integer,arm+"_p0"].mean()) if arm != cd.L else None,
                         rank_IC=float(cd.fusion.grouped_rank_corr(g,arm,"pure_unit").mean()),
                         illegal_mass=0. if arm != cd.L else None)
    for arm in arms:
        for ref in (cd.L,smooth_name):
            if arm == ref:
                continue
            pair = np.column_stack([masks[ref],masks[arm]])
            result = {}
            for k, values in (("unbeaten_rate",g.pure_unit.ge(0)),("pure_U",g.pure_unit),("real_W",g.pnl_w)):
                b = aa.bootstrap(g.window_id,g.sales_day,pair*values.to_numpy()[:,None],
                                 pair.astype(float) if k=="unbeaten_rate" else None,
                                 window_bounds=bounds,block_days=7,n_boot=2000,seed=42)
                result[k] = {key:b[key] for key in ("status","point_estimate","ci_low","ci_high")}
            intervals[arm+" minus "+ref] = result
    return dict(observed_rows=len(g), arms=rows, paired_7day_95=intervals)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--market",choices=["card","corner"],default="card")
    parser.add_argument("--windows", required=True, choices=["smoke","full31"])
    parser.add_argument("--workers", type=int, choices=range(1,5), default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=CHOICES, default=["reg","reg_xgb"])
    args = parser.parse_args()
    arms = tuple(CHOICES[k] for k in args.arms)
    if len(set(arms)) != len(arms):
        parser.error("duplicate --arms")
    windows = list(cd.c.WINDOWS if args.windows=="full31" else fc.WINDOWS[:1])
    args.out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    records = {}
    def done(rec):
        records[rec["window"]] = rec
        n = len(records)
        elapsed = time.perf_counter()-start
        print(f"[{n}/{len(windows)}] {rec['window']} DONE | elapsed {elapsed:.1f}s | ETA {elapsed*(len(windows)-n)/n:.1f}s",flush=True)
    if args.workers == 1:
        for w in windows:
            done(run_window(w,args.out,arms,args.market))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            jobs = [ex.submit(run_window,w,args.out,arms,args.market) for w in windows]
            for j in as_completed(jobs):
                done(j.result())
    frames = []
    for w in windows:
        path = args.out/(w+".parquet")
        check(cd.t.sha_file(path)==records[w]["prediction_sha256"], "partition changed")
        frames.append(pd.read_parquet(path))
    summary = summarize(pd.concat(frames,ignore_index=True),windows,args.market,records)
    summary.update(windows=windows, evidence=records, regularization=REGULARIZED, xgb_regularization=XGB_REG,
                   requested_arms=args.arms, physical_fits=sum(r["shared_prior_fits"]+r.get("outer_prior_fits",0)+r["tree_fits"] for r in records.values()),
                   clock="historical +150m maturity floor proxy; actual first publication unknown",
                   pack_sha256=cd.PACK_SHA, script_sha256=cd.t.sha_file(Path(__file__)))
    if args.market=="corner":
        summary.update(market="corner",wall_seconds=time.perf_counter()-start,
                       peak_worker_mib=max(r["worker_peak_mib"] for r in records.values()))
    print(pd.DataFrame.from_dict(summary["arms"],orient="index").round(3).to_string(),flush=True)
    cd.t.json_write(args.out/"summary.json",summary)


if __name__ == "__main__":
    main()

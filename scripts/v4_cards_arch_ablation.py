"""牌盘固定机制 A/B：只比较历史概率，不更改策略、生产模型或旧收据。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
import pandas as pd
import psutil
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from infrastructure.eval_protocol import window_calendar_block_bootstrap as bootstrap
from scripts import v4_cards_decomp as cd, v4_cards_fixed_calibration as fc

check, KEY, PROB = cd.check, cd.ev.KEY, cd.t.PROBS
FIRST_A = "ed9a605269c24142173d7b221991bff15b63e7f9a24acbe6065a8170fe8ed93d"
FIRST_RECEIPT = "3188ca76b52edcebf508a90b265c9ee7064941d7113f0a09755f234a824b4daf"
FROZEN_106 = "d083b1505ac1d5ad0e63b4e69d3aeec4e4f0d6f125695214e812c1a4c5b3cb35"


class TanhScaler(StandardScaler):
    """只改变两个折内标准化后的输入；原训练器随后才追加截距。"""
    def transform(self, X, copy=None):
        return 3.0 * np.tanh(super().transform(X, copy=copy) / 3.0)


def signed_inputs(frame):
    x, c = (frame[k].to_numpy(dtype=np.float64) for k in ("ref_cards_bayes", "card_ref_inter"))
    ok = np.isfinite(x)
    check(not np.isinf(x).any() and not np.isinf(c).any() and np.array_equal(ok, np.isfinite(c)),
          "missingness/infinite referee entries")
    diff = (x - c)[ok]
    check(np.all(np.abs(np.abs(diff) - 4.) <= 1e-8), "referee direction identity")
    direction = np.sign(diff)
    r = x[ok] * direction
    check((r >= 0.).all(), "negative referee intensity")
    return ok, direction, r


def spline_frames(tr, va):
    """仅以训练折拟合一个有方向的曲率列；不使用结果。缺失对的新列取0。"""
    fit = signed_inputs(tr)
    r = fit[2]
    check(r.size >= 3, "insufficient referee observations")
    lo, hi = np.quantile(r, [.1, .9], method="linear")
    check(hi > lo, "identical training knots")

    def basis(v):
        u = np.clip((v - lo) / (hi - lo), 0., 1.)
        return u * u * (3. - 2. * u)

    design = np.column_stack([np.ones_like(r), r])
    ab, _, rank, _ = np.linalg.lstsq(design, basis(r), rcond=None)
    rms = float(np.sqrt(np.mean(np.square(basis(r) - design @ ab))))
    check(rank == 2 and np.isfinite(rms) and rms > 1e-10, "no independent curvature")

    def extra(frame, data):
        ok, s, v = data
        phi = np.zeros(len(frame), dtype=np.float64)
        phi[ok] = s * (basis(v) - ab[0] - ab[1]*v) / rms
        check(np.isfinite(phi).all() and "ref_spline1" not in frame, "invalid/duplicate spline")
        return frame.assign(ref_spline1=phi)
    return extra(tr, fit), extra(va, signed_inputs(va)), dict(k10=lo, k90=hi, alpha=ab[0], beta=ab[1], rms=rms)


def arm_fit(arm, tr, va, cols):
    if arm == "A":
        # 单线程研究进程，出此作用域即恢复原类；不改被旧收据验签的训练器文件。
        with patch.object(cd, "StandardScaler", TanhScaler):
            return cd.smooth(tr, va, cols)
    check(arm == "B", "unregistered mechanism")
    tr, va, shape = spline_frames(tr, va)
    p, info = cd.smooth(tr, va, [*cols, "ref_spline1"])
    return p, {**info, "train_only_shape": shape}


def align_keys(frame, ref):
    check(frame.match_id.dtype == ref.match_id.dtype == np.dtype("int64"), "ID must be int64")
    indexed = frame.set_index(KEY, verify_integrity=True)
    wanted = pd.MultiIndex.from_frame(ref[KEY])
    check(wanted.is_unique and wanted.symmetric_difference(indexed.index).empty, "frozen key mismatch")
    return indexed.loc[wanted]


def check_probs(p, legal, unit):
    y = unit[:, None] == cd.t.UNIT
    check(p.shape == legal.shape == y.shape and y.sum(1).min() == y.sum(1).max() == 1
          and np.isfinite(p).all() and (p >= 0).all() and (p[~legal] == 0.).all()
          and not np.any(y & ~legal) and (p[y] > 0).all()
          and np.allclose(p.sum(1), 1., atol=1e-12, rtol=0), "illegal probabilities/label")
    return y


def key_digest(frame):
    return hashlib.sha256(frame[KEY].sort_values(KEY).to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def cohort(frame, arm):
    # 仅回看历史、每月同体量的概率尾部，不产生面向下一场的名单。
    ii = []
    for _, sub in frame.groupby(["window_id", "price_origin"], sort=True):
        k = int(np.ceil(sub.match_id.nunique() * .1))
        ii.extend(cd.ev.sorted_best(sub, arm).head(k).index)
    return frame.index.isin(ii)


def aggregate(frame, names):
    units = frame.pure_unit.to_numpy()
    result = frame[KEY + ["sales_day", "line", "kickoff_utc", "pure_unit", "pnl_w"]].copy()
    result["integer"] = np.isclose(frame.line, np.rint(frame.line), atol=1e-9, rtol=0)
    for name in names:
        p = frame[[f"{name}_{k}" for k in PROB]].to_numpy()
        y = units[:, None] == cd.t.UNIT
        result["brier_"+name] = np.square(p-y).sum(1)
        result["nll_"+name] = -np.log(p[y])
        result["p0_"+name] = np.square(p[:, 2] - (units == 0.))
        result[name] = p @ cd.t.UNIT
        result["bias_"+name] = result[name] - units
        result["top_"+name] = cohort(result, name)
    return result


def family_interval(frame, bounds, base, arm, reference):
    """只补主终点三候选家族的98.33%界；默认95%必须数值复现仓内算子。"""
    values = np.zeros((2000, 3))
    rng = np.random.default_rng(42)
    for w, (first, last) in sorted(bounds.items()):
        g = frame[frame.window_id.eq(w)]
        days = pd.date_range(first, last)
        k = (pd.to_datetime(g.sales_day) - pd.Timestamp(first)).dt.days.to_numpy()
        d = np.zeros((len(days), 3))
        np.add.at(d, k, np.column_stack([g["brier_"+base], g["brier_"+arm], np.ones(len(g))]))
        pref = np.vstack([np.zeros(3), d.cumsum(axis=0)])
        full, rem = divmod(len(d), 7)
        for length, count in ((7, full), (rem, int(rem > 0))):
            if count:
                starts = rng.integers(0, len(d)-length+1, size=(2000, count))
                values += (pref[starts+length]-pref[starts]).sum(axis=1)
    check((values[:, 2] > 0).all(), "undefined primary resample")
    sample = (values[:, 1] - values[:, 0]) / values[:, 2]
    q = np.quantile(sample, [.025, .975, .025/3, 1-.025/3])
    check(np.allclose(q[:2], [reference["ci_low"], reference["ci_high"]], atol=1e-12, rtol=0),
          "family resampling differs from canonical bootstrap")
    return [float(q[2]), float(q[3])]


def summarize(f, windows, arms):
    bounds = {}
    for w in windows:
        month = pd.Timestamp(w[-7:]+"-01", tz="UTC")
        bounds[w] = tuple((d.tz_convert("Asia/Shanghai")-pd.Timedelta(hours=12)).date().isoformat()
                          for d in (month, month+pd.offsets.MonthBegin(1)-pd.Timedelta(microseconds=1)))
    listed = f.loc[f.price_origin.eq("observed") & f.top_S]
    fixed_sha = key_digest(listed)
    if tuple(windows) == fc.WINDOWS:
        check(len(listed) == 106 and fixed_sha == FROZEN_106, "frozen 106-row cohort mismatch")
    comparisons, ic, historical = [], [], []
    def compare(frame, v, mask, **meta):
        n = mask.sum(axis=0)
        result = dict(**meta, counts=n.astype("int64").tolist())
        if (n == 0).any():
            return dict(result, status="NO_DENOMINATOR")
        # 各自高分组按同一日历抽样，允许两组名单不同；固定名单不取变化后的交集。
        nums = np.where(mask, v, 0.)
        active = mask.any(axis=1)
        z = frame.loc[active]
        nums, mask = nums[active], mask[active]
        result["means"] = (nums.sum(0)/n).tolist()
        for d in (7, 14):
            b = bootstrap(z.window_id, z.sales_day, nums, mask.astype(float),
                          window_bounds=bounds, block_days=d, seed=42, n_boot=2000)
            result[str(d)] = {k:b[k] for k in ("status","point_estimate","ci_low","ci_high","draws_undefined")}
        return result
    for source, g in f.groupby("price_origin", sort=True):
        names = ["S","D",*arms]
        # 回顾名单的历史描述，不用于挑模型；每月历史名单取相同比例，再汇总。
        for name in names:
            for cohort_name, flag in (("frozen_S","top_S"),("own","top_"+name)):
                c = g.loc[g[flag]].sort_values(["kickoff_utc","match_id"], kind="stable")
                if c.empty: continue
                st = cd.ev.metrics(c.assign(hit=c.pure_unit.gt(0), unbeaten=c.pure_unit.ge(0)))
                losses = c.pure_unit.lt(0)
                historical.append(dict(source=source,arm=name,cohort=cohort_name,**st,
                    path_scope="six_or_31_observed_months_concatenated_only; gaps_unknown_not_a_continuous_product_curve",
                    longest_loss=int(losses.groupby((~losses).cumsum()).sum().max()),
                    worst_day_u=float(c.groupby("sales_day").pure_unit.sum().min()),
                    worst_day_w=float(c.groupby("sales_day").pnl_w.sum().min())))
        fixtures = g.drop_duplicates("match_id").set_index("match_id")[["window_id","sales_day"]].copy()
        for name in names:
            fixtures[name] = cd.fusion.grouped_rank_corr(g, name, "pure_unit")
        for arm in arms:
            for base in ("S","D"):
                roles = [base,arm]
                defined = fixtures[roles].notna().all(axis=1)
                gg = fixtures.loc[defined]
                x = compare(gg,gg[roles].to_numpy(),np.ones((len(gg),2),bool),source=source,
                            base=base,arm=arm,metric="IC",cohort="same_defined_match")
                x["all_fixtures"] = len(fixtures)
                ic.append(x)
                for pop in ("all","frozen_S","own_top"):
                    mask = (np.ones((len(g),2), bool) if pop=="all" else
                            np.column_stack([g.top_S,g.top_S]) if pop=="frozen_S" else
                            g[["top_"+k for k in roles]].to_numpy(dtype=bool))
                    for k in ("brier","nll","p0","bias"):
                        valid = mask & g.integer.to_numpy()[:,None] if k=="p0" else mask
                        v = g[[k+"_"+name for name in roles]].to_numpy()
                        z = compare(g,v,valid,source=source,base=base,arm=arm,metric=k,cohort=pop)
                        if k=="bias" and "means" in z:
                            z["abs_mean_bias_descriptive_only"] = [abs(vv) for vv in z["means"]]
                        if pop=="all" and k=="brier" and source=="observed" and base=="S":
                            z["family_98_33"] = family_interval(g,bounds,base,arm,z["7"])
                        comparisons.append(z)
    return dict(bounds=bounds, frozen_observed_key_sha256=fixed_sha, frozen_tail_count=len(listed), primary_count=int(f.price_origin.eq("observed").sum()),
                comparisons=comparisons, fixture_ic=ic, descriptive_only=historical)

def run(windows, arms, destination, reuse_a=None, prior_run=None, c_dir=None):
    destination.mkdir(parents=True,exist_ok=False)
    _, pack, cfg = cd.checked_inputs()
    source = cd.c.read(cd.c.OUT/cd.c.RECEIPT)
    prior = cd.c.read(prior_run/"receipt.json") if prior_run else {}
    script_sha = cd.t.sha_file(Path(__file__))
    if prior_run:
        check(prior["script_sha256"]==script_sha and bool(set(arms) & set(prior["arms"]))
              and prior["pack_sha256"]==cd.PACK_SHA, "old candidate provenance incompatible")
    start=time.perf_counter()
    frames, evidence = [], {}
    proc=psutil.Process()
    if os.name=="nt": proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for i,w in enumerate(windows,1):
        sub = cd.OUT/"agy_smooth_v1"/"smooth"/w
        signed = cd.validated_result(sub,w,"smooth")
        a = pd.read_parquet(sub/"predictions.parquet")
        tr,va,cols,cut = cd.read_pack(pack,cfg,w)
        check(cols == signed["evidence"]["feature_order"] and signed["evidence"]["pack_sha256"]==cd.PACK_SHA
              and signed["exposure_rows"]==0 and tr._ready.max()<cut and a.season.isin(cd.t.DEV).all()
              and a.window_id.eq(w).all() and a.mcat.eq("card").all()
              and np.array_equal(a.price_origin.eq("observed"),a.is_star.eq(0)), "archive/training fold mismatch")
        order=cd.align_candidate(va,a,w)
        legal=cd.log_prior(va)[1][order]
        x,d,anchor=cd.frozen(w,source)
        tmp=x[KEY].copy(); tmp[PROB]=d
        ps={"S":a[fc.SM].to_numpy(),"D":align_keys(tmp,a)[PROB].to_numpy()}
        check(np.allclose(ps["D"] @ cd.t.UNIT,a[cd.D],rtol=0,atol=2e-15), "frozen D mismatch")
        info={}
        pred=a[KEY].copy()
        earlier=None
        if w in prior.get("windows",[]):
            path=prior_run/(w+".parquet")
            check(cd.t.sha_file(path)==prior["evidence"][w]["candidate_sha256"],"older run changed")
            earlier=align_keys(pd.read_parquet(path),a)
        for arm in arms:
            if earlier is not None and arm in prior["arms"]:
                ps[arm]=earlier[[arm+"_"+k for k in PROB]].to_numpy()
                info[arm]=dict(physical_head_fits=0,reuse=str(prior_run),original=prior["evidence"][w]["arms"][arm])
            elif arm=="C":
                # C 的真正折外原型独立执行，此处仅验证同源收据并读回，不额外拟合。
                check(c_dir is not None,"C requires a signed forward-fold capture")
                cp=c_dir/("exp_04_C_"+w[-7:]+".parquet"); cj=cp.with_suffix(".json")
                rec=cd.c.read(cj)
                check(rec["window"]==w and rec["source_pack"]==cd.PACK_SHA and rec["config"]==cd.CFG_SHA
                      and rec["idx_sha256"]==key_digest(a) and rec["output_order"]==PROB
                      and rec["train_rows"]==len(tr) and rec["eval_rows"]==len(a)
                      and rec["prototype_sha256"]=="bf831f7ad394f998cd3db90ac6b3acc7064a98de6ca5841bb8af585b4c22041c"
                      and rec["prototype_sha256"]==cd.t.sha_file(c_dir/"exp_04_C_forward.py")
                      and rec["candidate_hash"]==cd.t.sha_file(cp)
                      and rec["outer_anchor_pred_sha256"]==signed["outputs"]["predictions.parquet"]
                      and rec["seed"]==42 and rec["illegal_max"]==0 and rec["box_validated"]
                      and rec["zero_tree_baseline_max"]<1e-12 and rec["column_major_verified"]
                      and rec["log_prior_add_once"] and rec["fits"]==dict(prefix_smooth=2,tree=1,
                      outer_anchor_reused=1,outer_anchor_new=0) and len(rec["inner"])==2
                      and all(q["id_overlap"]==0 and pd.Timestamp(q["max_ready"])<pd.Timestamp(q["cut"])
                              for q in rec["inner"]), "C identity/OOF maturity contract")
                ps[arm]=align_keys(pd.read_parquet(cp),a)[PROB].to_numpy()
                info[arm]=dict(physical_head_fits=0,external_physical_fits=3,framework=rec["framework"],
                               source=cp.name,sha256=rec["candidate_hash"],receipt_sha256=cd.t.sha_file(cj))
            elif arm=="A" and w==fc.WINDOWS[0] and reuse_a:
                recpath=reuse_a.with_suffix(".json")
                check(cd.t.sha_file(reuse_a)==FIRST_A and cd.t.sha_file(recpath)==FIRST_RECEIPT,
                      "changed registered first-window A files")
                rec=cd.c.read(recpath)
                check(rec["identity_bit_equal"] and rec["pack_sha256"]==cd.PACK_SHA
                      and rec["keys_sha256"]==key_digest(a) and rec["features"]==cols
                      and rec["archive_prediction_sha256"]==signed["outputs"]["predictions.parquet"],
                      "first-window A is not same cohort/estimator")
                ps[arm]=align_keys(pd.read_parquet(reuse_a),a)[PROB].to_numpy()
                info[arm]=dict(physical_head_fits=0,reused_candidate_sha256=FIRST_A,
                               smoke_receipt_sha256=FIRST_RECEIPT,original=rec["candidate_solver"])
            else:
                with threadpool_limits(limits=1):
                    p,info[arm]=arm_fit(arm,tr,va,cols)
                ps[arm]=p[order]
            pred[[arm+"_"+k for k in PROB]]=ps[arm]
        for name,p in ps.items():
            check_probs(p,legal,a.pure_unit.to_numpy())
            a[[name+"_"+k for k in PROB]]=p
        path=destination/(w+".parquet");pred.to_parquet(path,index=False)
        frames.append(aggregate(a,list(ps)))
        evidence[w]=dict(train_rows=len(tr),valid_rows=len(a),features=cols,cut=cut.isoformat(),
                         ready_max=tr._ready.max().isoformat(),key_sha256=key_digest(a),
                         candidate_sha256=cd.t.sha_file(path),all_candidates_illegal_mass=0,
                         smooth_sha256=signed["outputs"]["predictions.parquet"],anchor=anchor,arms=info)
        secs=time.perf_counter()-start
        print(f"[{i}/{len(windows)}] {w} 共同比较完成 | {secs:.1f}s | 预计剩余{secs*(len(windows)-i)/i:.1f}s",flush=True)
    estimates=summarize(pd.concat(frames,ignore_index=True),windows,arms)
    report=dict(status="PREDICTION_RESEARCH_ONLY",windows=list(windows),arms=list(arms),
                primary="observed all rows five-category Brier candidate minus frozen S, 7 calendar days",
                pack_sha256=cd.PACK_SHA,script_sha256=script_sha,exposure_rows=0,
                six_overlap_phase1a=sorted(set(fc.WINDOWS)&set(cd.t.WINDOWS)),evidence=evidence,
                physical_head_fits_this_command=sum(i["physical_head_fits"] for w in evidence.values() for i in w["arms"].values()),
                **estimates,wall_seconds=time.perf_counter()-start,peak_rss_mib=cd.t.strict_peak_mib(proc))
    cd.t.json_write(destination/"receipt.json",report)
    print(f"完成 | {report['wall_seconds']:.2f}s | {report['peak_rss_mib']:.1f} MiB | {destination}",flush=True)
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--windows",required=True,choices=("first","six","31"))
    ap.add_argument("--arms",nargs="+",choices=("A","B","C"),required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--reuse-first-a",type=Path)
    ap.add_argument("--c-dir",type=Path,help="独立、经前置审签的C历史折外实验产物")
    ap.add_argument("--reuse-run",type=Path,help="严格验签复用先前同版短跑的历史验证预测")
    opt=ap.parse_args()
    check(len(set(opt.arms))==len(opt.arms),"duplicate research arm")
    windows=dict(first=fc.WINDOWS[:1],six=fc.WINDOWS,**{"31":cd.c.WINDOWS})[opt.windows]
    run(windows,opt.arms,opt.out,opt.reuse_first_a,opt.reuse_run,opt.c_dir)

"""历史 OOF 的六层评价；不拟合基础模型、不出票。运行 --help 查看融合配置格式。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, roc_curve
from infrastructure.eval_protocol import paired_common_fixture_day_bootstrap, probability_diagnostics
from infrastructure.manifest import verify_oof_receipt_bytes_and_scope
from products.settlement import five_state_geometry
from scripts import eval_m3_batch3 as b3
from scripts import eval_m3_batch_contract as ev
from scripts.kaggle_m3_batch4_runner import load_clean_manifest

STATES = ("FL", "HL", "P", "HW", "FW")
MKT = [f"p{s}_mkt" for s in STATES]
SCOPE = ("data_sha256", "config_sha256", "track", "clock", "maturity_evidence", "windows", "verify_sha256")
TABLES = ("reliability", "ev_deciles", "lift_gains", "legal_mass", "legal_comparison",
          "market_model", "pareto", "comparisons", "season", "concentration", "perturbation")
SELECTION = "retrospective within-window TopK, one pick per fixture; not a causal product policy"


def ordered_rps(prob, units):
    """五态累积分布前四个阈值的平均平方误差，范围 [0,1]。"""
    p, u = np.asarray(prob, dtype=float), np.asarray(units)
    if not len(u) or p.shape != (len(u), 5) or not np.isin(u, ev.STATES).all():
        raise ValueError("ordered RPS needs aligned five-state mass and settled units")
    b3.validate_mass(p)
    return float(np.square(np.cumsum(p, axis=1)[:, :-1] - (u[:, None] <= ev.STATES[:-1])).mean())


def quantity_quality(n0, u0, n1, u1):
    if any(type(n) not in (int, np.int64) or n < 0 for n in (n0, n1)) or not np.isfinite([u0, u1]).all():
        raise ValueError("invalid coverage/units")
    if (not n0 and u0 != 0) or (not n1 and u1 != 0):
        raise ValueError("nonzero units without picks")
    delta = float(u1-u0)
    if not n0:
        return {"delta_u": delta, "quantity": None, "quality": None, "reason": "baseline q0 undefined"}
    q0 = u0/n0
    return {"delta_u": delta, "quantity": float((n1-n0)*q0), "quality": float(u1-n1*q0)}


def adjust_pvalues(values, method):
    p = np.asarray(values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("invalid p-values")
    order = np.argsort(p, kind="stable")
    k = np.arange(1, len(p)+1)
    if method == "holm":
        adjusted = np.maximum.accumulate(p[order] * (len(p)+1-k))
    elif method == "bh":
        adjusted = np.minimum.accumulate((p[order]*len(p)/k)[::-1])[::-1]
    else:
        raise ValueError("unknown multiplicity method")
    return np.minimum(1, adjusted[np.argsort(order)]).tolist()


def pareto_flags(vectors):
    """输入各维均是越大越好；证据缺失的候选不参与。"""
    a = np.asarray(vectors, dtype=float)
    if a.ndim != 2:
        raise ValueError("expected rectangular objectives")
    valid = np.isfinite(a).all(axis=1)
    return [bool(not ((a[valid] >= row).all(1) & (a[valid] > row).any(1)).any()) if ok else None
            for row, ok in zip(a, valid)]


def calibration(p, y):
    """事后校准诊断而非用验证折拟合预测器。完全/准分离时 MLE 不存在。"""
    x = logit(np.clip(np.asarray(p), 1e-15, 1-1e-15))
    y = np.asarray(y, dtype=bool)
    if (len(set(y)) != 2 or x[y].min() >= x[~y].max() or x[~y].min() >= x[y].max()):
        return {"intercept": None, "slope": None, "reason": "constant or separated sample"}
    design = np.column_stack((np.ones(len(x)), x))
    def loss(beta):
        z = design @ beta
        return (np.mean(np.logaddexp(0, z)-y*z), design.T @ (expit(z)-y)/len(x))
    fit = minimize(loss, [0., 1.], jac=True, method="BFGS", options={"gtol": 1e-8})
    if not fit.success:
        return {"intercept": None, "slope": None, "reason": "calibration MLE did not converge"}
    return {"intercept": float(fit.x[0]), "slope": float(fit.x[1])}


def _is_lexsorted(frame: pd.DataFrame, cols: list[str]) -> bool:
    """O(N) 字典序单调非减检查；若含缺失值则保守返回 False 交由 sort_values 处理。"""
    if len(frame) <= 1:
        return True
    tied = np.ones(len(frame) - 1, dtype=bool)
    for col in cols:
        arr = frame[col].to_numpy()
        if pd.isna(arr).any():
            return False
        prev, nxt = arr[:-1][tied], arr[1:][tied]
        if np.any(prev > nxt):
            return False
        eq = prev == nxt
        if not np.any(eq):
            return True
        tied[tied] = eq
    return True


def _ensure_sorted_by_key(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """若已按 cols 升序且索引为连续 RangeIndex 则直接复用，跳过冗余全表排序。"""
    if _is_lexsorted(frame, cols):
        return frame if isinstance(frame.index, pd.RangeIndex) and frame.index.start == 0 and frame.index.step == 1 else frame.reset_index(drop=True)
    return frame.sort_values(cols).reset_index(drop=True)


def _top(f, fraction):
    groups = []
    for _, part in f.groupby("window_id", sort=True):
        best = part.sort_values(["score", *ev.KEY], ascending=[False, True, True, True, True],
                                kind="stable").drop_duplicates("match_id")
        groups.append(best.head(int(np.ceil(len(best)*fraction))))
    return pd.concat(groups) if groups else f.iloc[:0]


def book(f, legal_days):
    # 同时结算的单子按明确键排序；同日盈亏先相加，逐手回撤与日回撤分账。
    s = f.sort_values(["kickoff_utc", *ev.KEY], kind="stable")
    by = s.groupby("sales_day", sort=True)[["unit", "_pnl"]].sum()
    total, wins, settled = len(s), int(s.unit.gt(0).sum()), int(s.unit.ne(0).sum())
    def dd(seq):
        c = np.r_[0., np.cumsum(np.asarray(seq), dtype=float)]
        return float((np.maximum.accumulate(c)-c).max())
    out = dict(n=total, wins=wins, non_push=settled, win_rate_all=wins/total if total else None,
               win_rate_non_push=wins/settled if settled else None, unit_sum=float(s.unit.sum()),
               water_sum=float(s._pnl.sum()), unit_per_pick=float(s.unit.mean()) if total else None,
               unbeaten_rate=float(s.y_unb.mean()) if total else None,
               legal_days=len(legal_days), active_days=len(by))
    for name, field in [("unit", "unit"), ("water", "_pnl")]:
        wins_day = int(by[field].gt(0).sum())
        out[name] = dict(drawdown_daily=dd(by[field]), drawdown_pick=dd(s[field]),
                         profitable_days_all=wins_day/len(legal_days) if len(legal_days) else None,
                         profitable_days_active=wins_day/len(by) if len(by) else None)
    return out


def _load(path, cfg=None, clean_manifest=None, *, clean_snapshot=None):
    f, meta = verify_oof_receipt_bytes_and_scope(path, path.with_suffix(".receipt.json"))
    ident = meta["identity"]; lane, exp, target = (ident.get(k) for k in ("track","exp_id","target_type"))
    if (lane not in ev.LANES or target not in b3.SCORE or path.name != f"{lane}_{exp}.parquet"):
        raise ValueError(f"incorrect OOF identity: {path.name}")
    seeds = ident["seeds"]
    if (not all(ident.get(k) for k in ("clock", "maturity_evidence"))
            or any(not re.fullmatch(r"[0-9a-f]{64}", str(ident.get(k, ""))) for k in ("data_sha256","config_sha256","feature_order_sha256"))
            or ident.get("verify_sha256") is not True):
        raise ValueError(f"incomplete receipt scope: {path.name}")
    cfg = cfg if cfg is not None else ev.frozen.load_config(ev.CONFIG)
    lc = cfg["tracks"][lane]
    if (ident["clock"] != lc.get("historical_proxy_note", lc["clock"])
            or ident["maturity_evidence"] not in {"explicit_publication", "m008_floor_proxy_150m"}
            or ident["config_sha256"] != ev.frozen.semantic(cfg)):
        raise ValueError("signed config/clock differs from frozen lane")
    if clean_manifest is None:
        if ident.get("clean_manifest") is not None or ident["data_sha256"] != lc["data_sha256"]:
            raise ValueError("signed dataset differs from frozen lane; clean OOF requires --clean-manifest")
    else:
        if clean_snapshot is None:
            _, clean_identity = load_clean_manifest(clean_manifest, lane, lc)
        else:
            clean_identity = clean_snapshot(lane)
        if ident.get("clean_manifest") != clean_identity or ident["data_sha256"] != clean_identity["clean_sha256"]:
            raise ValueError("clean manifest SHA-256 or lane identity disagrees with receipt")
    required = {"price_origin", "is_star", "pool_tag", "mcat", "kickoff_utc", "window_cutoff_utc", "ready_at"}
    if not required <= set(f) or f[list(required)].isna().any().any():
        raise ValueError("missing source, scope or temporal evidence")
    if "fixture_id" in f and (f.fixture_id.dtype != np.dtype("int64") or not f.fixture_id.eq(f.match_id).all()):
        raise ValueError("invalid int64 fixture identity")
    # 任意原生种子集合（包括单种子）先验真；共享时钟/键校验所用的双列仅是本地校验视图。
    raw, std = b3.seed_stats(f, target, seeds, raw=True)
    b3.close_scores(f.raw_score, raw, "raw_score")
    b3.close_scores(f.seed_std, std, "seed_std")
    if target == "5STATE":
        p = f[ev.MASS].to_numpy(dtype=float); b3.validate_mass(p)
        mean, sd = b3.seed_stats(f, target, seeds)
        b3.close_scores(f.ev_unit, p @ ev.STATES, "ev_unit")
        b3.close_scores(f.ev_unit, mean, "seed EV")
        b3.close_scores(f.ev_unit_seed_std, sd, "EV std")
    else:
        b3.close_scores(f[b3.SCORE[target]], raw, "native score")
    normalized = ev.normalize(f.assign(**dict.fromkeys(ev.SEEDS, raw), seed_std=0.), lane, target)
    normalized["window_cutoff_utc"] = ev._utc(normalized.window_cutoff_utc)
    if normalized.window_cutoff_utc.gt(normalized.decision_at).any() or (normalized.window_cutoff_utc.groupby(normalized.window_id).nunique() != 1).any():
        raise ValueError("OOF cutoff after decision or not fixed within window")
    for window, group in normalized.groupby("window_id"):
        expected = min(pd.Timestamp(window.split("_")[-1]+"-01",tz="UTC"),group.decision_at.min())
        if not group.window_cutoff_utc.eq(expected).all():
            raise ValueError("noncanonical evaluation window cutoff")
    # 池标签、派生标记与报价来源是三个独立维度，例如半场角球原生盘也可采用理论派生报价。
    # 旧 Batch3 没有 bitset，但已签几何与现有结算合同足以重建，不猜盘口。
    if target == "5STATE" or "legal_mask" in normalized:
        _, _, exact = five_state_geometry(normalized)
        if "legal_mask" in normalized:
            given = normalized.legal_mask.to_numpy()
            if not np.issubdtype(given.dtype, np.integer) or not np.array_equal(given, exact):
                raise ValueError("legal_mask disagrees with signed geometry")
            normalized["legal_mask_source"] = "verified_stored_mask"
        else:
            normalized["legal_mask"] = exact
            normalized["legal_mask_source"] = "derived_from_signed_geometry"
    normalized["score"] = normalized[b3.SCORE[target]]
    frame = normalized.drop(columns=[k for k in normalized if "_seed_" in k or k == "seed_std"])
    return frame.sort_values(b3.KEY).reset_index(drop=True), meta


def _reliability(tables, prefix, outcome, p, y):
    bins = np.minimum((p*10).astype(np.int64), 9)
    for b in np.unique(bins):
        m = bins == b
        tables["reliability"].append(dict(**prefix, outcome=outcome, bin=int(b), n=int(m.sum()),
                                          pred=float(p[m].mean()), observed=float(y[m].mean())))


def describe(f, lane, name, target, complexity, tables, *, universe=None):
    prefix = dict(track=lane, exp_id=name)
    y = f.y_unb.to_numpy(dtype=np.int8); u = f.unit.to_numpy(dtype=float)
    prob, order = {}, {"rank_ic_unit":ev.rank_ic(f.score, f.unit), "rank_ic_unb":ev.rank_ic(f.score, f.y_unb)}
    if "prob_unb" in f:
        p = f.prob_unb.to_numpy(dtype=float)
        prob = probability_diagnostics(p,y)
        prob["calibration"] = calibration(p,y)
        auc = float(roc_auc_score(y,p)) if len(np.unique(y)) == 2 else None
        prob["auc"], prob["gini"] = auc, None if auc is None else 2*auc-1
        prob["ks"] = None
        if auc is not None:
            fpr,tpr,_ = roc_curve(y,p)
            prob["ks"] = float(np.max(np.abs(tpr-fpr)))
        _reliability(tables,prefix,"UNB",p,y)
    if set(ev.MASS) <= set(f):
        p = f[ev.MASS].to_numpy(dtype=float)
        truth = np.searchsorted(ev.STATES,u)
        prob.update(rps=ordered_rps(p,u), multiclass_log_loss=float(-np.log(np.clip(p[np.arange(len(p)),truth],1e-15,1)).mean()))
        prior = f[MKT].to_numpy(dtype=float) if set(MKT) <= set(f) else None
        prior_valid = None
        if prior is not None:
            # Plan 1 允许缺同场总盘的合法行将理论先验整体置 NaN；半缺失或 Inf 仍报错。
            row_all_nan = np.isnan(prior).all(axis=1)
            row_any_nan = np.isnan(prior).any(axis=1)
            if (row_any_nan & ~row_all_nan).any():
                raise ValueError("理论先验五态概率出现部分 NaN 行")
            prior_valid = ~row_all_nan
            if prior_valid.any():
                b3.validate_mass(prior[prior_valid])
        for j, state in enumerate(STATES):
            hit = truth == j
            _reliability(tables,prefix,state,p[:,j],hit)
            if prior is not None and prior_valid.any():
                pv = prior_valid
                tables["market_model"].append(dict(**prefix,outcome=state,n=int(pv.sum()),n_total=len(f),
                    prior_coverage=float(pv.mean()),market_prob=float(prior[pv,j].mean()),
                    model_prob=float(p[pv,j].mean()),market_brier=float(((prior[pv,j]-hit[pv])**2).mean()),
                    model_brier=float(((p[pv,j]-hit[pv])**2).mean())))
        if "legal_mask" in f:
            bits = f.legal_mask.to_numpy()
            if not np.issubdtype(bits.dtype,np.integer) or not ((bits > 0) & (bits < 32)).all():
                raise ValueError("invalid legal five-state bitset")
            admissible = (bits[:,None] & (1<<np.arange(5))) != 0
            if not admissible[np.arange(len(f)),truth].all():
                raise ValueError("settled label outside declared legal states")
            legal = np.where(admissible,p,0); mass = legal.sum(1)
            grid = (f.line.abs() % 1).map({0.:"integer",.5:"half",.25:"quarter",.75:"quarter"}).fillna("derived_nonquarter")
            for (mcat,line), g in f.groupby(["mcat",grid],sort=True):
                ix=f.index.get_indexer(g.index)
                vals = mass[ix]
                illegal=np.where(~admissible[ix],p[ix],0.).sum(1)
                upper = np.array([0.,.001,.01,.05,.1,.25,.5,1.])
                hist = np.bincount(np.searchsorted(upper,illegal),minlength=len(upper))
                tables["legal_mass"].append(dict(**prefix,market=mcat,line_grid=line,n=len(vals),
                         legal_mask_source=g.legal_mask_source.iloc[0],
                         illegal_mass_histogram=[{"upper":float(k),"count":int(v)} for k,v in zip(upper,hist)],
                         legal_mass=float(vals.mean()),illegal_mass=float(illegal.mean())))
            if (mass > 0).all():
                tables["legal_comparison"].append(dict(**prefix,metric="ordered_rps",original=prob["rps"],
                                       legal=ordered_rps(legal/mass[:,None],u),n=len(f),legal_mask_source=f.legal_mask_source.iloc[0]))
            else:
                prob["masked_comparison"] = ev.blocked("zero legal mass; denominator not silently reduced")
    pred_col = "ev_unit" if "ev_unit" in f else "pred_unit" if "pred_unit" in f else None
    if pred_col:
        x = f[pred_col].to_numpy(dtype=float)
        prob.update(rmse=float(np.sqrt(np.mean((x-u)**2))),mae=float(np.mean(np.abs(x-u))))
        # 一样的预测不拆到不同分位；常数退化为一个桶。
        cuts = np.quantile(x,np.arange(1,10)/10)
        bucket = np.searchsorted(cuts,x,side="left")+1
        for q in np.unique(bucket):
            m = bucket==q
            tables["ev_deciles"].append(dict(**prefix,decile=int(q),n=int(m.sum()),predicted_ev=float(x[m].mean()),realized_unit=float(u[m].mean())))
    daily = [v for _,g in f.groupby("sales_day") if (v:=ev.rank_ic(g.score,g.unit)) is not None]
    order.update(daily_ic_days=len(daily), daily_icir=float(np.mean(daily)/np.std(daily,ddof=1))
                 if len(daily)>1 and np.std(daily,ddof=1)>0 else None)
    # 同场最优 1 单后的候选是 Lift/Gains 的固定全集，不用整张多盘口表作分母。
    if universe is None:
        universe = _top(f,1.)
    total_pos = int(universe.y_unb.sum())
    days = set(f.sales_day)
    ladder = {}
    bywin=universe.groupby("window_id",sort=False); pos=bywin.cumcount(); size=bywin.match_id.transform("size")
    top=universe.loc[pos < np.ceil(.25*size)]
    for frac in (.1,.25,.5,.75,1.):
        picks=universe.loc[pos < np.ceil(frac*size)]; n=len(picks); positives=int(picks.y_unb.sum())
        tables["lift_gains"].append(dict(**prefix,fraction=frac,actual_fraction=n/len(universe),n=n,
                  gain=positives/total_pos if total_pos else None,
                  lift=(positives/n)/(total_pos/len(universe)) if total_pos else None))
        if frac in (.1,.25): ladder[f"top{round(frac*100)}"] = book(picks, days)
    slices={}
    for key in ("season","mcat","price_origin","pool_tag","is_star"):
        slices[key]={}
        for label,g in f.groupby(key):
            s=top.loc[top[key].eq(label)]; rec=book(s,set(g.sales_day))
            slices[key][str(label)]={**rec,"eligible_rows":len(g)}
            if key=="season":
                tables["season"].append(dict(**prefix,season=label,n=len(s),unit_sum=rec["unit_sum"],water_sum=rec["water_sum"]))
            if key=="mcat":
                tables["concentration"].append(dict(**prefix,market=label,n=len(g),selected=len(s)))
    key_frame = f if _is_lexsorted(f, b3.KEY) else f.sort_values(b3.KEY)
    key_csv=key_frame[b3.KEY].to_csv(index=False,lineterminator="\n",float_format="%.17g")
    denominator_sha=hashlib.sha256(key_csv.encode("utf-8")).hexdigest()
    return {"L0_scope":{"denominator_sha256":denominator_sha,"n":len(f),"fixtures":len(universe),"all_legal_days":len(days),"windows":sorted(f.window_id.unique()),"source_counts":f.price_origin.value_counts().to_dict()},
            "L1_prediction":prob or {"status":"NOT_APPLICABLE","reason":"ranking scores only"},
            "L2_ranking":order, "L3_selection":ladder, "L4_stability":slices,
            "L5_complexity":complexity,"selection_scope":SELECTION,"native_target":target}


def complexity(meta):
    ident = meta["identity"]
    nseeds, nwin = len(ident["seeds"]), len(ident["windows"])
    fit, feat = meta.get("model_count"), meta.get("feature_count")
    if (fit is not None and (type(fit)!=int or fit<0)) or (feat is not None and (type(feat)!=int or feat<1)):
        raise ValueError("invalid complexity receipt")
    # model_count 已含所有窗、所有种子，不能再乘种子数。
    return dict(model_count=fit, seed_count=nseeds, feature_count=feat, window_count=nwin,
                model_fits_x_features=fit*feat if fit is not None and feat else None,
                fits_per_window_per_seed=fit/(nwin*nseeds) if fit is not None else None)


def _paired(a,b, *, full_picks=None):
    """差值是每个共同比赛的净贡献，不是每手变化，也不是总和的区间。"""
    _, b = ev._aligned(a,b); a=_ensure_sorted_by_key(a, b3.KEY)
    ap = _top(a,.25)
    bp = _top(b,.25) if full_picks is None else full_picks
    days, pairs = paired_common_fixture_day_bootstrap(a, ap, bp, ("unit",))
    old, new, ci = pairs["unit"]
    # 两侧配对日级符号翻转检验：整日保留相关性；粒度过低时不宣称显著。
    sums = (new - old).groupby(days.to_numpy()).sum().to_numpy()
    pval=None
    if len(sums)>=2:
        rng=np.random.default_rng(42); hits=0
        for _ in range(20):
            signs=2*rng.integers(0,2,size=(100,len(sums)))-1
            hits+=int((np.abs(signs@sums)>=abs(sums.sum())-1e-14).sum())
        pval=(hits+1)/2001
    else:
        # 一个日块没有可辨识的跨日抽样不确定性。
        ci["ci_low"]=ci["ci_high"]=None
    return {**ci,"p_raw":pval,"n":len(days),"days":len(sums),"scope":"top25_pure_units_per_common_fixture",
            "quantity_quality":quantity_quality(len(ap),ap.unit.sum(),len(bp),bp.unit.sum()),
            "source_delta_fixed_rosters":{s:float(bp.loc[bp.price_origin.eq(s),"unit"].sum()-ap.loc[ap.price_origin.eq(s),"unit"].sum())
                                           for s in sorted(a.price_origin.unique())}}


def fuse(cells, spec, *, return_ranking=False):
    names = spec["components"]
    if isinstance(names,dict): weights=np.asarray(list(names.values()),dtype=float); names=list(names)
    elif isinstance(names,list): weights=np.ones(len(names))
    else: raise ValueError("components must be an equal-weight list or weight mapping")
    if not names or len(set(names))!=len(names) or not np.isfinite(weights).all() or not (weights>0).all():
        raise ValueError("invalid or duplicate fusion components/weights")
    receipts=[cells[k][1] for k in names]
    identities=[r["identity"] for r in receipts]
    if any(any(ids[k]!=identities[0][k] for k in (*SCOPE,"seeds")) for ids in identities[1:]):
        raise ValueError("different signed scope, maturity, windows, clocks or seeds")
    # validate exact opportunity keys + settlement/meta; then arrange matrices in that order.
    frames=[_ensure_sorted_by_key(cells[k][0], b3.KEY) for k in names]
    for idx in range(1,len(frames)): frames[idx]=b3.aligned_scores(frames[0],frames[idx])
    mode=spec.get("scale","ev_unit")
    def values(frame,ident):
        if mode=="prob_unb" and "prob_unb" in frame: return frame.prob_unb
        if mode=="ev_unit":
            for col in ("ev_unit","pred_unit"):
                if col in frame: return frame[col]
        if mode=="past_z":
            kind="UNB" if ident["target_type"]=="UNB" else "UNIT"
            return ev.standardized_scores(frame.assign(raw_score=frame.score),kind)[0]
        raise ValueError("incompatible native score units; choose signed probabilities, EV or past_z")
    x=np.column_stack([values(f,i) for f,i in zip(frames,identities)])
    good=np.isfinite(x).all(1)
    # 整场退回暖机，不可从同场剩余市场偷偷选一个机会。
    keep=~frames[0].match_id.isin(frames[0].loc[~good,"match_id"])
    if not keep.any(): raise ValueError("no mature common scoring history")
    clean=frames[0].loc[keep].drop(columns=[*ev.MASS,*MKT,"ev_unit","pred_unit","prob_unb","raw_score","legal_mask","legal_mask_source"],errors="ignore")
    def build(ix):
        result=clean.assign(score=np.average(x[keep][:,ix],axis=1,weights=weights[ix]))
        if mode=="prob_unb": result["prob_unb"]=result.score
        if mode=="ev_unit": result["ev_unit"]=result.score
        return result.reset_index(drop=True)
    full=build(np.arange(len(names)))
    # 此顺序只属于本次融合：候选键、共同分母、预测、切窗在 build 后均已固定。
    ranking = _top(full, 1.)
    cuts={}
    if len(names)>1:
        windows = ranking.groupby("window_id", sort=False)
        full_picks = ranking.loc[windows.cumcount() < np.ceil(.25 * windows.match_id.transform("size"))]
        for j,name in enumerate(names):
            without=build(np.flatnonzero(np.arange(len(names))!=j))
            cuts[name]=_paired(without,full,full_picks=full_picks)
    info=[complexity(r) for r in receipts]
    count=[i["model_count"] for i in info]; feats=[i["feature_count"] for i in info]
    cplx={"model_count":sum(count) if None not in count else None,"seed_count":len(identities[0]["seeds"]),
          "feature_count":feats[0] if len({i["feature_order_sha256"] for i in identities})==1 and len(set(feats))==1 else None,
          "component_feature_counts":dict(zip(names,feats)),"model_fits_x_features":sum(n*f for n,f in zip(count,feats)) if None not in count and all(feats) else None}
    result = (full, cuts, cplx, int((~keep).sum()))
    return (*result, ranking) if return_ranking else result


def _perturb(path,cells,tables):
    raw=ev.read_json(path);lane=raw["track"];name=raw["exp_id"]
    f,r=cells[lane][name]
    if (raw.get("scope")!="offline_window_top25" or raw.get("oof_sha256")!=r["oof_sha256"]
            or r.get("perturb_sha256")!=ev.frozen.file_sha(path)):
        raise ValueError(f"unbound perturbation scope/digest: {path.name}")
    counts=f.window_id.value_counts().to_dict(); seen=set()
    for row in raw["rows"]:
        k=(row["window_id"],row["mode"],row["delta"])
        if (k in seen or k[0] not in counts or counts[k[0]]!=row["n"] or k[1] not in
                {"one_side","both_same","both_opposite","realistic_random"} or not np.isfinite(k[2])):
            raise ValueError("unknown, duplicate or misaligned perturbation row")
        for col in ("prob_mad","prob_p95","prob_p99","ev_unit_drift","spearman","top25_overlap","candidate_jaccard","selection_flip_rate","pure_unit_delta","water_net_delta"):
            v=row[col]
            if v is not None and (type(v) not in (int,float) or not np.isfinite(v)):
                raise ValueError("invalid perturbation metric")
        seen.add(k)
        tables["perturbation"].append({**row,"track":lane,"exp_id":name,"scope":raw["scope"]})
    expected={(window,mode,delta) for window in counts for mode in ("one_side","both_same","both_opposite","realistic_random")
              for delta in (0.,.005,-.005,.01,-.01,.02,-.02,.03,-.03,.05,-.05,.10,-.10)}
    if seen!=expected: raise ValueError("incomplete or unexpected signed perturbation grid")
    return {"sha256":r["perturb_sha256"],"n":len(seen)}


def evaluate(oof_dirs, specs=None, perturb_dirs=(), zero_path=None, config=ev.CONFIG, *, clean_manifest=None):
    cfg=ev.frozen.load_config(config)
    cells={lane:{} for lane in ev.LANES}; report={"schema_version":1,"tracks":{},"chart_rows":{k:[] for k in TABLES},
          "scope":SELECTION,"inference":"fixed-roster sales-day paired percentile CI; 2000 draws, seed 42. Two-sided day sign flip p; Holm confirmatory or BH exploratory, separate by lane and declared family.",
          "unavailable":[]}
    tables=report["chart_rows"];specs=specs or {}
    if set(specs)-set(ev.LANES): raise ValueError("unknown lane in candidate configuration")
    # 每次调用只认一份内容验签快照；不按目录或 mtime 跨次复用。每个 OOF 仍单独验签。
    snapshots = {}
    def clean_snapshot(lane):
        if lane not in snapshots:
            _, identity = load_clean_manifest(clean_manifest, lane, cfg["tracks"][lane])
            if any(s["manifest_sha256"] != identity["manifest_sha256"] for s in snapshots.values()):
                raise ValueError("clean manifest changed between lane snapshots")
            snapshots[lane] = identity
        return snapshots[lane]

    for folder in map(Path,oof_dirs):
        if not folder.is_dir(): raise FileNotFoundError(folder)
        for path in sorted(folder.rglob("*.parquet")):
            if not any(path.name.startswith(lane+"_") for lane in ev.LANES): continue
            f,r = _load(path, cfg, clean_manifest, clean_snapshot=clean_snapshot)
            i = r["identity"]; lane,name = i["track"],i["exp_id"]
            if name in cells[lane]: raise ValueError(f"duplicate experiment: {lane}/{name}")
            cells[lane][name]=f,r
    if not any(cells.values()): raise ValueError("no signed Batch3/4 OOF")
    for lane,exps in cells.items():
        if not exps and lane not in specs: continue
        rec={"cells":{},"candidates":{}};report["tracks"][lane]=rec
        for name,(f,r) in exps.items():
            rec["cells"][name]=describe(f,lane,name,r["identity"]["target_type"],complexity(r),tables)
            rec["cells"][name]["receipt"]={**ev._scope(r["identity"]),"oof_sha256":r["oof_sha256"],"feature_order_sha256":r["identity"]["feature_order_sha256"]}
            if clean_manifest is not None:
                rec["cells"][name]["receipt"]["clean_manifest"] = r["identity"]["clean_manifest"]
        families={}; comparison_rows=[]; candidate_scopes={}
        for name,spec in specs.get(lane,{}).items():
            if not re.fullmatch("E[0-5]",name) or name in exps: raise ValueError("expected distinct E0..E5 names")
            group=spec.get("family","exploratory")
            if group not in {"confirmatory","exploratory"}: raise ValueError("invalid inference family")
            family=families.setdefault(group,{"complete":True,"rows":[]})
            try:
                f,cuts,c,warm,ranking=fuse(exps,spec,return_ranking=True)
            except (KeyError,ValueError) as exc:
                rec["candidates"][name]=ev.blocked(exc); family["complete"]=False; continue
            card=describe(f,lane,name,spec.get("scale","ev_unit"),c,tables,universe=ranking)
            card.update(components=spec["components"],warmup_excluded_rows=warm,ablations=cuts)
            rec["candidates"][name]=card
            first=exps[next(iter(spec["components"]))][1]["identity"]
            scope=(json.dumps([first[k] for k in SCOPE],sort_keys=True), tuple(f.groupby("window_id").size().items()),
                   card["L0_scope"]["denominator_sha256"])
            candidate_scopes[name]=scope
            for removed,row in cuts.items():
                family["rows"].append(row)
                comparison_rows.append((name,removed,row))
                if row["p_raw"] is None: family["complete"]=False
        for group,family in families.items():
            rows=family["rows"]; method="holm" if group=="confirmatory" else "bh"
            adj=(adjust_pvalues([r["p_raw"] for r in rows],method) if family["complete"] and rows else [None]*len(rows))
            for row,p in zip(rows,adj): row.update(family=group,p_adjusted=p,correction=method,family_complete=family["complete"])
        for name,removed,row in comparison_rows:
            tables["comparisons"].append({**row,"track":lane,"candidate":name,"removed":removed,"delta":row["difference_mean"]})
        # 只有同一分母、钟表、数据版本之间可谈支配；缺复杂度不假装 Pareto。
        for scope in set(candidate_scopes.values()):
            names=[n for n,k in candidate_scopes.items() if k==scope]
            results=[]
            for n in names:
                doc=rec["candidates"][n]; c=doc["L5_complexity"]
                results.append(dict(track=lane,exp_id=n,rank_ic=doc["L2_ranking"]["rank_ic_unit"],
                         top25_unit=doc["L3_selection"]["top25"]["unit_sum"],**c))
            objectives=[[r["rank_ic"],r["top25_unit"],-r["model_fits_x_features"] if r["model_fits_x_features"] is not None else None] for r in results]
            for row,flag in zip(results,pareto_flags(objectives)):
                row["comparison_scope"]=ev.frozen.semantic(scope); row["pareto"]=flag; tables["pareto"].append(row);rec["candidates"][row["exp_id"]]["pareto"]=flag
    for folder in map(Path,perturb_dirs):
        if not folder.is_dir(): raise FileNotFoundError(folder)
        for path in sorted(folder.rglob("*_perturb.json")):
            report.setdefault("perturb_inputs",[]).append(_perturb(path,cells,tables))
    if zero_path:
        # 零重训 JSON 是附属报告，不凭名称推断同一底表，更不把其策略数字塞入模型的配对 CI。
        raw=ev.read_json(Path(zero_path))
        if not isinstance(raw,dict): raise ValueError("zero retrain summary must be a JSON object")
        report["zero_retrain"]={"sha256":ev.frozen.file_sha(Path(zero_path)),"scope":"external_summary_not_pooled","summary":raw}
    else: report["unavailable"].append("zero-retrain summary not supplied")
    if not tables["perturbation"]: report["unavailable"].append("no hash-bound perturbation results supplied")
    if not specs: report["unavailable"].append("no prespecified E0–E5 fusion recipes supplied; no weights selected from outcomes")
    return report


def markdown(result):
    lines=["# Batch 4 六层评价","",SELECTION,"","|轨道|实验|机会|Rank IC|Top25 单数|Top25 纯 unit|Top25 实水（含派生价）|","|---|---|---:|---:|---:|---:|---:|"]
    for lane,row in result["tracks"].items():
        for key,doc in {**row["cells"],**row["candidates"]}.items():
            if doc.get("status")=="BLOCKED":
                lines.append(f"|{lane}|{key} BLOCKED: {doc['reason']}| — | — | — | — | — |");continue
            book=doc["L3_selection"]["top25"]; ic=doc["L2_ranking"]["rank_ic_unit"]
            lines.append(f"|{lane}|{key}|{doc['L0_scope']['n']}|{ic if ic is None else round(ic,5)}|{book['n']}|{book['unit_sum']:.3f}|{book['water_sum']:.3f}|")
    if result["chart_rows"]["comparisons"]:
        lines += ["", "## 反向消融：全候选 − 移除一项（纯 unit / 共同场，固定离线名单）",
                  "|轨道|候选|移除项|边际|95% 日块 CI|校正 p|", "|---|---|---|---:|---|---:|"]
        for row in result["chart_rows"]["comparisons"]:
            def fmt(v): return "—" if v is None else f"{v:.5g}"
            lines.append(f"|{row['track']}|{row['candidate']}|{row['removed']}|{fmt(row['delta'])}|[{fmt(row['ci_low'])}, {fmt(row['ci_high'])}]|{fmt(row['p_adjusted'])}|")
        lines.append("区间未经多重校正；含零不等于等价。Pareto 只在同一机会分母内比较预测排序、纯 unit 和复杂度，不自动晋级。")
    lines+=["","按报价来源的账本、两种胜率与盈利日分母均见 JSON。仅历史诊断，未验证实盘可执行性。"]
    return "\n".join(lines+["",*result["unavailable"],""])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__,epilog='预注册 JSON 示例: {"big5_early":{"E0":{"scale":"ev_unit","components":["A"]},"E1":{"scale":"ev_unit","components":{"A":2,"B":1},"family":"confirmatory"}}}。支持 prob_unb / ev_unit / past_z。')
    p.add_argument("--oof-dir",action="append",type=Path,required=True,help="Batch 3/4 OOF 根目录，可重复")
    g=p.add_mutually_exclusive_group();g.add_argument("--candidates",type=Path);g.add_argument("--candidates-json")
    p.add_argument("--perturb-dir",action="append",type=Path,default=[])
    p.add_argument("--config",type=Path,default=ev.CONFIG,help="Frozen research-base YAML used by the input receipts")
    p.add_argument("--clean-manifest", type=Path, help="M3-D0 manifest beside its verified clean Parquets")
    p.add_argument("--zero-retrain-json",type=Path);p.add_argument("--out-dir",type=Path,required=True)
    a=p.parse_args(argv); config=(ev.read_json(a.candidates) if a.candidates else json.loads(a.candidates_json) if a.candidates_json else {})
    report=evaluate(a.oof_dir,config,a.perturb_dir,a.zero_retrain_json,a.config,clean_manifest=a.clean_manifest)
    text=json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2)
    a.out_dir.mkdir(parents=True,exist_ok=True)
    (a.out_dir/"batch4_eval_summary.json").write_text(text+"\n",encoding="utf-8-sig")
    (a.out_dir/"batch4_eval_summary.md").write_text(markdown(report),encoding="utf-8")
    print("Batch 4 历史评价：",", ".join(f"{k} {len(v['cells'])} cells" for k,v in report["tracks"].items()))
    return report


if __name__=="__main__":
    main()

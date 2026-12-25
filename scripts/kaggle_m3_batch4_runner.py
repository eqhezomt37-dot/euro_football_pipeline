"""Batch 4 离线研究：同一冻结窗口训练一次，再在内存中比较双边报价扰动。"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit, logit, softmax
from scipy.stats import poisson, skellam

ROOT = Path(__file__).resolve().parents[1]
from products.settlement import SCORE_UNIT, settle, settle_theoretical, settlement_pnl
from scripts import kaggle_m3_batch3_runner as b3
from scripts import kaggle_m3_batch_runner as batch
from scripts import kaggle_m3_six_cell_map as base

P5, UNITS = batch.P5, batch.UNITS
MP = ["pFL_mkt", "pHL_mkt", "pP_mkt", "pHW_mkt", "pFW_mkt"]
B, C, D = ["market_lambda"], ["fair_line", "fair_residual", "switch_distance"], [*MP, "EV_unit_mkt", "water_bias"]
GROUPS = {
    "b02_legal5": tuple(f"B02_{arm}_{model}" for arm in ("C_grid_split", "D_hier") for model in ("lgbm", "xgb")),
    "b03_cont": ("B03_B_cont_lambda", "B03_C_fair_line_res", "B03_D_theo_5state", "B03_E_replace_skew",
                 "B03_F_combo_lgbm", "B03_F_combo_xgb"),
    "b04_prior": ("B04_A_unb_logit_resid", "B04_B_5state_init_score",
                  "B04_C_hist_freq_prior_resid_lgbm", "B04_C_hist_freq_prior_resid_xgb"),
    "c08_robust": ("C08_reg_strong", "C08_odds_noise_aug", "C08_feat_dropout_aug"),
}
MODES = ("one_side", "both_same", "both_opposite", "realistic_random")
DELTAS = (0., *[s*d for d in (.005, .01, .02, .03, .05, .10) for s in (-1, 1)])


@lru_cache(maxsize=4096)
def pivot_states(kind, side, line, star):
    """三段整数支持域：球队让盘 line 已按本侧定向，不能再把客让盘取反。"""
    hcap = kind in ("hcap", "handicap")
    if (not np.isfinite(line) or abs(line) > 10000 or
            (hcap and side not in ("home", "away")) or
            (not hcap and (kind not in ("team_total", "total") or side not in ("over", "under") or line < 0))):
        raise ValueError(f"invalid kind/side/line {kind}/{side}/{line}")
    t = -line if hcap else line
    k = int(np.floor(t + .5))
    fn = settle_theoretical if star else settle
    return k, tuple(int(2 * SCORE_UNIT[fn(k+j, t, "under" if side == "under" else "over")] + 2)
                    for j in (-1, 0, 1))


def geometry(df):
    vals = [pivot_states(k,s,float(l),bool(z)) for k,s,l,z in
            df[["kind","side","line","is_star"]].itertuples(index=False,name=None)]
    k = np.array([x[0] for x in vals], dtype=np.int64)
    states = np.array([x[1] for x in vals], dtype=np.int64)
    bits = (1 << states)
    # 总数下界为 0；k==0 时没有左尾。整数零盘可无全输或全赢。
    bits[(~df.kind.isin(["hcap","handicap"]).to_numpy()) & (k == 0), 0] = 0
    return k, states, np.bitwise_or.reduce(bits, axis=1)


def with_opposites(df):
    """优先原始双边列；只允许同一来源、时钟、庄家、盘口的真实反侧行补齐。"""
    f = df.copy()
    selected = f.hk_odds.to_numpy(dtype=float)
    if not np.all(np.isfinite(selected) & (selected > 0)):
        raise ValueError("invalid selected HK quote")
    opp = f.get("opp_hk_odds", pd.Series(np.nan, index=f.index)).to_numpy(dtype=float, copy=True)
    if np.any(~np.isnan(opp) & (~np.isfinite(opp) | (opp <= 0))):
        raise ValueError("invalid opposite HK quote")
    h = f.kind.isin(["hcap","handicap"])
    key = f[["match_id","market","price_origin","_decision"]].copy()
    key["signed_home_or_total_line"] = np.where(h & f.side.eq("away"), -f.line, f.line)
    for c in ("quote_bookmaker","quote_timing","quote_timestamp","source_bookmaker","snapshot_id"):
        if c in f:
            vals = f[c]
            # 冻结包部分元数据列可能含 ndarray/list，仅标量列或字符串化后用于配对哈希。
            if vals.dtype == object and vals.map(lambda v: isinstance(v, (np.ndarray, list, dict))).any():
                continue
            key[c] = vals
    first = f.side.isin(["over","home"])
    f["_pairhash"] = pd.util.hash_pandas_object(key, index=False).to_numpy()
    # _decision 是按赛程派生的门槛，单凭它和 observed 标签并不能证明两行同一庄同一快照。
    signed_pair = (any(c in key for c in ("source_bookmaker","quote_bookmaker"))
                   and any(c in key for c in ("quote_timestamp","quote_timing","snapshot_id")))
    available = key.notna().all(axis=1) & signed_pair
    key["first"] = first
    resolved = pd.Series(selected[available], index=pd.MultiIndex.from_frame(key.loc[available]))
    if not resolved.index.is_unique:
        raise ValueError("ambiguous opposite price key")
    key["first"] = ~first
    peer = resolved.reindex(pd.MultiIndex.from_frame(key)).to_numpy()
    if np.any(np.isfinite(opp) & np.isfinite(peer) & ~np.isclose(opp, peer, atol=1e-8, rtol=0)):
        raise ValueError("explicit opposite quote disagrees with paired source")
    opp = np.where(np.isnan(opp), peer, opp)
    if np.isnan(opp).any() and "pair_id" in f.columns:
        # 冻结开发包内同 (match_id, pair_id) 恰好 2 行时为原生双边盘口对。
        pair_sum = f.groupby(["match_id", "pair_id"], sort=False)["hk_odds"].transform("sum").to_numpy(dtype=float)
        pair_cnt = f.groupby(["match_id", "pair_id"], sort=False)["hk_odds"].transform("count").to_numpy(dtype=np.int64)
        peer_pair = np.where(pair_cnt == 2, pair_sum - selected, np.nan)
        opp = np.where(np.isnan(opp) & np.isfinite(peer_pair) & (peer_pair > 0), peer_pair, opp)
    if not np.isfinite(opp).all():
        raise ValueError("BLOCKED: missing same-key opposite HK quote (no fabricated opposite)")
    f["opp_hk_odds"] = opp
    return f


def _three_mass(k, mean, total=None):
    if total is None:
        return np.column_stack([poisson.cdf(k-1,mean), poisson.pmf(k,mean), poisson.sf(k,mean)])
    a, b = (total+mean)*.5, (total-mean)*.5
    return np.column_stack([skellam.cdf(k-1,a,b), skellam.pmf(k,a,b), skellam.sf(k,a,b)])


def _invert(group, total=None):
    """Asian 的盘口概率是决胜本金占比，不是简单 P(win)；无根时拒绝伪造均值。"""
    k, st, legal = geometry(group)
    if np.any((legal & 3)==0) or np.any((legal & 24)==0):
        raise ValueError("BLOCKED: odds cannot identify a mean on a one-sided payoff grid")
    selected = group.hk_odds.to_numpy(float)
    opposite = group.opp_hk_odds.to_numpy(float)
    p = (1+opposite)/(2+selected+opposite)
    # 同一盘口、方向、去水概率与总均值对应同一个根；不因比赛数重复求解。
    key = np.column_stack([k,*st.T,p,group.side.eq("under")])
    if total is not None:
        key = np.column_stack([key,total])
    _, keep, inverse = np.unique(key,axis=0,return_index=True,return_inverse=True)
    k, st, p = k[keep], st[keep], p[keep]
    if total is not None:
        total = total[keep]
    units = UNITS[st]
    if total is None:
        lo, hi = np.full(len(k), 1e-8), np.maximum(40., k+20*np.sqrt(1+k))
    else:
        if not np.all(np.isfinite(total) & (total > 1e-5)):
            raise ValueError("BLOCKED: handicap requires a same-period total mean")
        lo, hi = -total+1e-7, total-1e-7
    sign = np.where(group.side.eq("under").to_numpy()[keep], -1., 1.)
    def residual(mu):
        m = _three_mass(k,mu,total)
        return sign*np.sum(m*(np.maximum(units,0)-p[:,None]*np.abs(units)),axis=1)
    lr, hr = residual(lo), residual(hi)
    if np.any(~np.isfinite(lr+hr) | (lr > 1e-9) | (hr < -1e-9)):
        raise ValueError("BLOCKED: Asian quote outside identifiable Poisson support")
    for _ in range(35):
        mid = (lo+hi)*.5
        right = residual(mid) < 0
        lo, hi = np.where(right,mid,lo), np.where(right,hi,mid)
    mu = (lo+hi)*.5
    m = _three_mass(k,mu,total)
    probs = np.zeros((len(k),5))
    for j in range(3):
        probs[np.arange(len(k)),st[:,j]] += m[:,j]
    probs /= probs.sum(axis=1)[:,None]
    b3.check_states(probs)
    return mu[inverse], probs[inverse]


def quote_sidecar(directory, digest, lane, data_sha, clock):
    """外部锁定 manifest SHA，不能仅靠与数据一起被改写的同目录回执。"""
    if directory is None and digest is None:
        return None,None
    if not directory or not digest:
        raise ValueError("BLOCKED: --quote-dir requires --quote-manifest-sha256")
    root = Path(directory)
    manifest = root/"quotes_manifest.json"
    if base.file_sha(manifest) != digest:
        raise ValueError("quote manifest SHA-256 mismatch")
    rec = b3.read_json(manifest)["tracks"][lane]
    if rec["data_sha256"] != data_sha or rec["clock"] != clock:
        raise ValueError("quote sidecar base SHA or clock mismatch")
    path = root/f"{lane}_quotes.parquet"
    sha = base.file_sha(path)
    if sha != rec["quotes_sha256"]:
        raise ValueError("quote sidecar SHA-256 mismatch")
    return path,dict(manifest_sha256=digest,quotes_sha256=sha)


def attach_quotes(f, path, sha, clock):
    # 必须与真实合格池双向逐键一致；不准补赛果、覆盖冻结特征或重新解释历史时钟。
    if base.file_sha(path)!=sha:
        raise ValueError("quote file changed after preflight")
    q = pd.read_parquet(path)
    keys = base.KEY
    meta = ["hk_odds","price_origin","decision_at","quote_at_utc","quote_bookmaker","snapshot_id","opp_hk_odds"]
    if set(q) != set(keys+meta) or not q.columns.is_unique or q.match_id.dtype!=np.dtype("int64") or q.isna().any().any():
        raise ValueError("invalid quote sidecar schema, nulls or int64 identity")
    if not all(np.isfinite(q[c]).all() and q[c].gt(0).all() for c in ("hk_odds","opp_hk_odds")):
        raise ValueError("nonpositive/nonfinite sidecar HK")
    if not all(q[c].map(lambda v:isinstance(v,str) and bool(v.strip())).all() for c in ("quote_bookmaker","snapshot_id")):
        raise ValueError("empty quote provenance")
    idx = pd.MultiIndex.from_frame(f[keys])
    q = q.set_index(keys,verify_integrity=True)
    if not idx.is_unique or len(q)!=len(idx) or len(idx.difference(q.index)):
        raise ValueError("quote sidecar and Dev do not cover the exact same key set")
    q = q.loc[idx].set_axis(f.index)
    if not np.array_equal(q.hk_odds,f.hk_odds) or not q.price_origin.eq(f.price_origin).all():
        raise ValueError("quote sidecar conflicts with frozen selected price/source")
    for c in ("decision_at","quote_at_utc"):
        if not q[c].map(lambda v:pd.Timestamp(v).tzinfo is not None).all():
            raise ValueError(f"explicit UTC offset required: {c}")
        q[c] = pd.to_datetime(q[c],utc=True,format="mixed",errors="raise")
    limit = f.kickoff_utc if clock=="closing_J1_proxy_not_true_T20" else f._decision
    if not q.decision_at.eq(f._decision).all() or not q.quote_at_utc.le(limit).all():
        raise ValueError("sidecar quote after authorized clock or wrong decision_at")
    enriched = f.copy()
    for c in ("opp_hk_odds","quote_bookmaker","snapshot_id","quote_at_utc"):
        if c in f:
            known = f[c].notna()
            if not q.loc[known,c].eq(f.loc[known,c]).all():
                raise ValueError(f"sidecar conflicts with frozen {c}")
        enriched[c] = q[c]
    return enriched


def contract_quotes(df):
    f = with_opposites(df)
    h = f.kind.isin(["hcap","handicap"])
    # 一条让盘只识别一个差值，不能凭空反推两个强度；配套总均值也必须同快照。
    if h.any():
        # 不信任外部同名均值（可能使用赛后或另一来源）；总均值从签名表中的同期总盘反解。
        f["market_total_mean"] = np.nan
        missing = h
        if missing.any():
            src = f.loc[f.kind.eq("total") & ~f.is_star.astype(bool) & f.side.eq("over")].copy()
            if len(src):
                src["mu"], _ = _invert(src)
                # 优先同场同品类同时段精准匹配，缺失时按全场总盘×0.5或品类先验中位兜底。
                base_keys = ["match_id", "mcat", "is_half"]
                lookup = src.groupby(base_keys, sort=False)["mu"].mean()
                f.loc[missing, "market_total_mean"] = lookup.reindex(
                    pd.MultiIndex.from_frame(f.loc[missing, base_keys])
                ).to_numpy()
                still = missing & ~np.isfinite(f["market_total_mean"])
                if still.any():
                    ft_lookup = src.loc[src["is_half"].eq(0)].groupby(["match_id", "mcat"], sort=False)["mu"].mean()
                    ft_vals = ft_lookup.reindex(pd.MultiIndex.from_frame(f.loc[still, ["match_id", "mcat"]])).to_numpy()
                    scale = np.where(f.loc[still, "is_half"].eq(1), 0.5, 1.0)
                    f.loc[still, "market_total_mean"] = ft_vals * scale
                still2 = missing & ~np.isfinite(f["market_total_mean"])
                if still2.any():
                    cat_med = src.groupby(["mcat", "is_half"], sort=False)["mu"].median()
                    f.loc[still2, "market_total_mean"] = cat_med.reindex(
                        pd.MultiIndex.from_frame(f.loc[still2, ["mcat", "is_half"]])
                    ).fillna(2.5).to_numpy()
        if not np.all(np.isfinite(f.loc[h,"market_total_mean"]) & f.loc[h,"market_total_mean"].gt(0)):
            raise ValueError("BLOCKED: missing identified same-fixture total for handicap")
    return f


def market_features(f, *, preserve_eff=True):
    h = f.kind.isin(["hcap","handicap"]).to_numpy()
    mu, prior = np.empty(len(f)), np.empty((len(f),5))
    for flags, is_h in ((~h,False),(h,True)):
        if flags.any():
            g = f.iloc[np.flatnonzero(flags)]
            mu[flags], prior[flags] = _invert(g,g.market_total_mean.to_numpy(float) if is_h else None)
    fair = np.where(h,-mu,mu)
    observed = f.get("eff_line", pd.Series(np.nan,index=f.index)).to_numpy(float)
    if np.isinf(observed).any():
        raise ValueError("invalid effective quote line")
    use = np.where(np.isfinite(observed),observed,fair) if preserve_eff else fair
    dif = use - f.line.to_numpy(float)
    # 四分之一盘口取整的相邻切换点位于 n/4 ± 1/8。
    dist = np.maximum(0.,.125-np.abs(use*4.-np.rint(use*4.))*.25)
    res = pd.DataFrame(prior,columns=MP,index=f.index)
    for c, v in zip(B+C,[mu,use,dif,dist]):
        res[c] = v
    res["EV_unit_mkt"] = prior @ UNITS
    pos, neg = prior @ UNITS.clip(0), prior @ (-UNITS).clip(0)
    if np.any(pos <= 0):
        raise ValueError("unidentifiable fair HK price")
    res["water_bias"] = f.hk_odds - neg/pos
    if not np.isfinite(res.to_numpy()).all():
        raise ValueError("nonfinite market features")
    return res


def extra(exp):
    if exp.startswith("B03_"):
        return {"B":B,"C":C,"D":D,"E":[],"F":B+C+D}[exp.split("_")[1]]
    return []


def enrich(f, exp, calculated=None):
    if not exp.startswith(("B03_","B04_")):
        return f
    calc = market_features(f) if calculated is None else calculated
    r = f.assign(**{c:calc[c] for c in calc})
    if exp.startswith("B03_E"):
        r["mkt_water_skew"] = r.mkt_water_skew.where(r.is_star.eq(0),r.fair_residual)
    return r


def shock(f, mode, delta, seed, *, original_theory=None, return_features=False):
    if mode not in MODES or not np.isfinite(delta):
        raise ValueError("unknown perturbation")
    if delta == 0:
        return (f.copy(),market_features(f)) if return_features else f.copy()
    first = f.side.isin(["home","over"]).to_numpy()
    a, b = np.full(len(f),delta), np.zeros(len(f))
    if mode == "both_same":
        b = a
    elif mode == "both_opposite":
        b = -a
    elif mode == "realistic_random":
        # 同一合同两个方向使用同一对噪声；情景均匀噪声不是实测 tick 分布。
        keys,inv = np.unique(f["_pairhash"],return_inverse=True)
        draws = np.random.default_rng(seed).uniform(-1,1,(len(keys),2))[inv]*delta
        a,b = draws.T
    before = market_features(f,preserve_eff=False) if original_theory is None else original_theory
    r = f.copy()
    r["hk_odds"] = f.hk_odds + np.where(first,a,b)
    r["opp_hk_odds"] = f.opp_hk_odds + np.where(first,b,a)
    if r[["hk_odds","opp_hk_odds"]].le(0).any().any():
        raise ValueError("BLOCKED: perturbation crosses zero HK; cannot price full matched pool")
    after = market_features(r,preserve_eff=False)
    change = after.fair_line - before.fair_line
    eff = f.get("eff_line",before.fair_line).fillna(before.fair_line)
    r["eff_line"] = eff + change
    edge_change = np.where(f.kind.isin(["hcap","handicap"]) | f.side.eq("under"),change,-change)
    r["water_edge_eff"] = f.water_edge_eff + edge_change
    def skew(frame):
        return (1+frame.opp_hk_odds)/(2+frame.hk_odds+frame.opp_hk_odds) - .5
    # 增量重算保留历史导出的舍入差异；其余跨盘、历史特征固定。
    r["mkt_water_skew"] = f.mkt_water_skew + skew(r) - skew(f)
    if return_features:
        # 复用刚算出的先验，仅按原始公开 eff_line 锚定残差，不再执行一次反解。
        fair = r["eff_line"].to_numpy()
        after["fair_line"] = fair
        after["fair_residual"] = fair-r.line.to_numpy()
        after["switch_distance"] = np.maximum(0.,.125-np.abs(4*fair-np.rint(4*fair))*.25)
        return r,after
    return r


def augment(train, cols, exp, seed):
    w = np.ones(len(train))
    if not exp.startswith(("C08_odds","C08_feat")):
        return train, w
    if exp.startswith("C08_odds"):
        aug = shock(train,"realistic_random",.02,seed)
    else:
        aug = train.copy()
        safe = [c for c in cols if c not in ("water_edge_eff","mkt_water_skew")]
        if safe:
            aug[safe] = aug[safe].mask(np.random.default_rng(seed).random((len(aug),len(safe))) < .10)
    return pd.concat([train,aug],ignore_index=True), np.tile(w*.5,2)


@lru_cache(maxsize=2)
def xgb_device(request):
    if request == "gpu":
        import xgboost as xgb
        try:
            found = subprocess.run(["nvidia-smi","-L"],capture_output=True,text=True,timeout=5,check=True)
            if "GPU " in found.stdout and xgb.build_info().get("USE_CUDA"):
                return "cuda"
        except (OSError, subprocess.SubprocessError):
            pass
    return "cpu"


def causal_hist_freq_prior_fn(y_train, mask_train):
    """严格按当前 fold 已成熟训练集构建合法格点历史五态频率先验（零前视、非法状态恒为 0）。"""
    table = {}
    for m in np.unique(mask_train):
        bits = np.array([(int(m) >> s) & 1 for s in range(5)], dtype=float)
        cnt = np.bincount(y_train[mask_train == m], minlength=5).astype(float)
        cnt = np.where(bits > 0, cnt + 1.0, 0.0)
        table[int(m)] = cnt / max(1.0, cnt.sum())

    def lookup(f):
        mv = geometry(f)[2]
        out = np.zeros((len(f), 5), dtype=float)
        for m in np.unique(mv):
            rows = mv == m
            if int(m) in table:
                out[rows] = table[int(m)]
            else:
                bits = np.array([(int(m) >> s) & 1 for s in range(5)], dtype=float)
                out[rows] = bits / max(1.0, bits.sum())
        b3.check_states(out)
        return out

    return lookup


def _fit(tr, y, cols, family, cfg, seed, weights, device, exp, nclass, prior=None):
    """返回概率函数。不带先验时压紧未见标签；带先验时保留完整状态坐标。"""
    present, compact = np.unique(y,return_inverse=True)
    if not len(present):
        raise ValueError("no training support for requested legal branch")
    if prior is None and len(present) == 1:
        return lambda f: np.tile(np.eye(nclass)[present[0]],(len(f),1)), 0
    if prior is not None:
        present, compact = np.arange(nclass),y
    n = len(present)
    pars = dict(cfg["models"][family])
    rounds = pars.pop("n_estimators")
    pars.update(seed=seed)
    if exp == "C08_reg_strong":
        pars.update(reg_lambda=10.,max_depth=5,min_child_samples=200)
    def margin(f):
        if prior is None:
            return None
        prob = prior(f) if callable(prior) else f[MP].to_numpy(dtype=float)
        return logit(prob[:,2:].sum(axis=1).clip(1e-12,1-1e-12)) if n == 2 else np.log(np.maximum(prob,1e-35))
    if family == "lightgbm":
        import lightgbm as lgb
        pars.update(num_threads=1,verbosity=-1,force_col_wise=True,objective="binary" if n==2 else "multiclass")
        if n>2:
            pars["num_class"] = n
        fit = lgb.train(pars,lgb.Dataset(tr[cols],label=compact,weight=weights,init_score=margin(tr)),num_boost_round=rounds)
        def infer(f):
            raw = fit.predict(f[cols],raw_score=True,num_threads=1)
            return raw if prior is None else raw+margin(f)  # Booster 导出值不含 Dataset.init_score。
    else:
        import xgboost as xgb
        pars.update(nthread=1,tree_method="hist",device=xgb_device(device),objective="binary:logistic" if n==2 else "multi:softprob")
        if n>2:
            pars["num_class"] = n
        def matrix(f, **kwargs):
            return xgb.DMatrix(f[cols],base_margin=margin(f),nthread=1,**kwargs)
        fit = xgb.train(pars,matrix(tr,label=compact,weight=weights),num_boost_round=rounds)
        def infer(f):
            return fit.predict(matrix(f),output_margin=True)  # 已包含验证行的 base_margin，不再加。
    def predict(f):
        raw = np.asarray(infer(f),dtype=float)
        if n == 2:
            p = expit(raw)
            probs = np.column_stack([1-p,p])
        else:
            probs = softmax(raw,axis=1)
        out = np.zeros((len(f),nclass))
        out[:,present] = probs
        return out
    return predict, 1


def _restrict(p, mask):
    p = np.where(mask[:,None] & (1 << np.arange(5)),p,0.)
    sums = p.sum(axis=1)
    if not np.all(np.isfinite(sums) & (sums > 0)):
        raise ValueError("model gives no mass to legal support")
    p /= sums[:,None]
    b3.check_states(p)
    return p


def target(exp):
    return "5STATE" if exp.startswith(("B02_", "B03_F", "B04_B", "B04_C")) else "UNB"


def fit_seed(train, exp, cols, cfg, seed, family, device, prepared_train=None):
    tr, w = augment(train,cols,exp,seed)
    tr = enrich(tr,exp) if prepared_train is None else prepared_train
    mask = geometry(tr)[2]
    y = np.searchsorted(UNITS,tr.unit)
    if np.any(~np.isin(tr.unit,UNITS)) or not np.all(mask & (1 << y)):
        raise ValueError("training settlement conflicts with signed legal grid")
    count = 0
    def fit(rows, labels, n, prior=None):
        nonlocal count
        fn, k = _fit(tr.iloc[np.flatnonzero(rows)], labels[rows], cols,family,cfg,seed,w[rows],device,exp,n,prior)
        count += k
        return fn
    all_ = np.ones(len(tr),dtype=bool)
    if exp.startswith("B02_C"):
        models = {m:fit(mask==m,y,5) for m in np.unique(mask)}
        def pred(f):
            mv = geometry(f)[2]
            out = np.zeros((len(f),5))
            for m in np.unique(mv):
                if m not in models:
                    raise ValueError("unseen legal grid in validation")
                rows = mv==m
                out[rows] = models[m](f.iloc[np.flatnonzero(rows)])
            return _restrict(out,mv)
    elif exp.startswith("B02_D"):
        coarse = np.where(y<2,0,np.where(y==2,1,2))
        main = fit(all_,coarse,3)
        branches = {}
        for c, half in ((0,1),(2,3)):
            rows = ((mask & (1<<half))>0) & (coarse==c)
            if rows.any():
                branches[c] = fit(rows,(y==half).astype(np.int64),2)
        def pred(f):
            mv = geometry(f)[2]
            coarse_p = main(f)
            out = np.zeros((len(f),5))
            out[:,[0,2,4]] = coarse_p
            for c, half, full in ((0,1,0),(2,3,4)):
                rows = (mv & (1<<half))>0
                if rows.any():
                    if c not in branches:
                        raise ValueError("no mature training support for conditional boundary")
                    p = branches[c](f.iloc[np.flatnonzero(rows)])[:,1]
                    out[rows,half] = coarse_p[rows,c]*p
                    out[rows,full] = coarse_p[rows,c]*(1-p)
            return _restrict(out,mv)
    else:
        five = target(exp) == "5STATE"
        if exp.startswith("B04_C"):
            prior_spec = causal_hist_freq_prior_fn(y, mask)
        elif exp.startswith("B04_"):
            prior_spec = True
        else:
            prior_spec = None
        model = fit(all_,y if five else tr.y_unb.to_numpy(np.int64),5 if five else 2, prior_spec)
        def pred(f):
            p = model(f)
            # B03-F 是未经掩码的基线模型，供独立评估非法质量；B04-B/C 为合法先验残差。
            return (_restrict(p,geometry(f)[2]) if exp.startswith(("B04_B", "B04_C")) else p) if five else p[:,1]
    return pred, count


def perturb_metrics(f, changed, old, new):
    five = old.ndim == 2
    raw0, raw = (old[:,2:].sum(axis=1),new[:,2:].sum(axis=1)) if five else (old,new)
    diff = np.abs(new-old)
    # 五态排名按纯单位期望，二态按 UNB。每场最多 1 单，固定键破同分，赛后诊断不作因果策略。
    s0, s = (old@UNITS,new@UNITS) if five else (raw0,raw)
    def pick(row, score, gated):
        rank = row.assign(_rank=score)
        if gated:
            rank = rank.loc[rank.hk_odds.ge(.76)]
        return rank.sort_values(["_rank",*base.KEY],ascending=[False,True,True,True,True],kind="stable").drop_duplicates("match_id").head((f.match_id.nunique()+3)//4)
    t0, t = pick(f,s0,False),pick(changed,s,False)
    u, v = pick(f,s0,True),pick(changed,s,True)
    a,b = set(u.index),set(v.index)
    p,q = pd.Series(s0).rank().to_numpy(), pd.Series(s).rank().to_numpy()
    rho = float(np.corrcoef(p,q)[0,1]) if np.ptp(p) and np.ptp(q) else None
    return dict(n=len(f),prob_mad=float(diff.mean()),prob_p95=float(np.quantile(diff,.95)),
                prob_p99=float(np.quantile(diff,.99)),ev_unit_drift=float(np.abs(s-s0).mean()) if five else None,
                spearman=rho,top25_overlap=len(set(t0.index)&set(t.index))/len(t0),
                candidate_jaccard=len(a&b)/len(a|b) if a|b else None,
                selection_retention=len(a&b)/len(a) if a else None,selection_flip_rate=len(a^b)/len(f),
                selected0=len(a),selected=len(b),pure_unit_delta=float(v.unit.sum()-u.unit.sum()),
                water_net_delta=float(settlement_pnl(v.unit,v.hk_odds).sum()-settlement_pnl(u.unit,u.hk_odds).sum()))


# 进程内只读缓存：同一干净/冻结底表在多臂间复用 contract_quotes / market_features / shock，数值逐位等价。
_PREP_CACHE = {}
_SHOCK_CACHE = {}


def _cached_contract_and_features(key, f, need_features):
    entry = _PREP_CACHE.get(key)
    if entry is None:
        quoted = contract_quotes(f)
        entry = {"quoted": quoted, "features": None}
        _PREP_CACHE[key] = entry
    if need_features and entry["features"] is None:
        entry["features"] = market_features(entry["quoted"])
    return entry["quoted"], entry["features"]


def _cached_shock(shock_key, va, mode, delta, original_theory):
    hit = _SHOCK_CACHE.get(shock_key)
    if hit is None:
        hit = shock(va, mode, delta, 42, original_theory=original_theory, return_features=True)
        _SHOCK_CACHE[shock_key] = hit
    return hit


def execute(job):
    exp,lane,cfg,ident,path,outdir,resume,quote_path = job
    name = f"{lane}_{exp}"
    out,receipt,per = [outdir/(name+suffix) for suffix in (".parquet",".receipt.json","_perturb.json")]
    try:
        f, plan = b3.track_plan(path,ident["data_sha256"],lane,json.dumps(cfg),ident["maturity_evidence"]=="m008_floor_proxy_150m",ident["smoke_windows"])
        bits = geometry(f)[2]
        if not np.all(bits & (1 << np.searchsorted(UNITS, f.unit))):
            raise ValueError("frozen unit inconsistent with signed market/side/line settlement grid")
        cols = list(cfg["tracks"][lane]["full_features"])+extra(exp)
        ident.update(windows=[k for k,_,_ in plan],feature_order_sha256=base.semantic(cols))
        if any(p.exists() for p in (out,receipt,per)):
            if resume and out.is_file() and receipt.is_file():
                r = b3.read_json(receipt)
                if (r.get("status")=="DONE" and r.get("identity")==ident and r.get("oof_sha256")==base.file_sha(out)
                        and (base.file_sha(per) if per.is_file() else None)==r.get("perturb_sha256")
                        and per.is_file()==ident["eval_perturb"]):
                    return dict(exp_id=exp,track=lane,status="SKIPPED_REUSE",oof_file=out.name)
            raise ValueError("stale/incomplete/conflicting artifact; use matching --resume or new output directory")
        need_quote = ident["eval_perturb"] or exp.startswith(("B03_","B04_","C08_odds"))
        need_mkt = exp.startswith(("B03_","B04_"))
        cache_key = (ident["data_sha256"], lane, ident["quote_sidecar"]["quotes_sha256"] if ident["quote_sidecar"] else None, ident["smoke_windows"])
        cached_calc = None
        if need_quote:
            if quote_path is not None:
                f = attach_quotes(f,quote_path,ident["quote_sidecar"]["quotes_sha256"],ident["clock"])
            f, cached_calc = _cached_contract_and_features(cache_key, f, need_mkt)
        # 解析不读标签，仅依赖本行/同一快照配套报价，跨窗可复用；增强仍仅在训练切片内。
        enriched_all = enrich(f,exp,cached_calc) if need_mkt else f
        frames,rows,fit_count = [],[],0
        for window,ti,vi in plan:
            tr,va = f.loc[ti],f.loc[vi]
            enriched = enriched_all.loc[vi]
            prepared_train = enriched_all.loc[ti] if exp.startswith(("B03_","B04_")) else None
            fitted = {}
            for seed in ident["seeds"]:
                fn,n = fit_seed(tr,exp,cols,cfg,seed,ident["model"],ident["requested_device"],prepared_train)
                fitted[seed] = fn
                fit_count += n
            predictions = {s:fn(enriched) for s,fn in fitted.items()}
            scores = b3.score_frame(predictions,ident["seeds"],target(exp),va.index)
            if target(exp)=="5STATE":
                for s,p in predictions.items():
                    for j,col in enumerate(P5):
                        scores[f"{col}_seed_{s}"] = p[:,j]
            scores["legal_mask"] = geometry(va)[2]
            if set(MP)<=set(enriched):
                scores[MP] = enriched[MP]
            meta = batch.meta_frame(va,window,batch.cutoff_for(window,va))
            frames.append(meta.join(scores,validate="1:1"))
            if ident["eval_perturb"]:
                orig = np.mean(list(predictions.values()),axis=0)
                th_key = (*cache_key, window, "orig_theory")
                original_theory = _SHOCK_CACHE.get(th_key)
                if original_theory is None:
                    original_theory = market_features(va,preserve_eff=False)
                    _SHOCK_CACHE[th_key] = original_theory
                for mode in MODES:
                    for delta in DELTAS:
                        changed = va
                        if delta:
                            changed, calc = _cached_shock((*cache_key, window, mode, delta), va, mode, delta, original_theory)
                            pert = enrich(changed,exp,calc)
                            new = np.mean([fn(pert) for fn in fitted.values()],axis=0)
                        else:
                            new = orig
                        rows.append(dict(window_id=window,mode=mode,delta=delta,**perturb_metrics(va,changed,orig,new)))
            print(f"{name} {window} n={len(va)}",flush=True)
        oof = pd.concat(frames,ignore_index=True)
        if oof.match_id.dtype != np.dtype("int64") or oof.duplicated(b3.ROW_KEY).any():
            raise ValueError("invalid OOF identity")
        with TemporaryDirectory(dir=outdir) as tmp:
            tmp = Path(tmp)
            oof.to_parquet(tmp/out.name,index=False)
            report = dict(status="DONE",exp_id=exp,track=lane,target_type=target(exp),identity=ident,rows=len(oof),
                          feature_count=len(cols),model_count=fit_count,oof_file=out.name,oof_sha256=base.file_sha(tmp/out.name))
            if ident["eval_perturb"]:
                batch.save_json(tmp/per.name,dict(track=lane,exp_id=exp,scope="offline_window_top25",
                    score="ev_unit" if target(exp)=="5STATE" else "prob_unb",water_gate=.76,
                    recomputed_features=["hk_odds","opp_hk_odds","eff_line","water_edge_eff","mkt_water_skew",
                                         *([*B,*C,*D] if exp.startswith(("B03_","B04_")) else [])],
                    held_fixed_features=[c for c in cols if c not in ({"water_edge_eff","mkt_water_skew"}|set(B+C+D))],
                    empirical_tick_distribution=False, probability_change_measure="absolute per-row per-state (UNB for binary)",
                    assumptions="Local-market intervention. Companion total, cross-market and historical features held fixed. Uniform simulated noise, not real ticks. Source ledger includes theoretical prices.",
                    oof_sha256=report["oof_sha256"],rows=rows))
                report["perturb_sha256"] = base.file_sha(tmp/per.name)
            batch.save_json(tmp/receipt.name,report)
            for target_path in ([out,per,receipt] if ident["eval_perturb"] else [out,receipt]):
                (tmp/target_path.name).replace(target_path)
        return report
    except Exception as err:
        return dict(status="BLOCKED" if str(err).startswith("BLOCKED:") else "FAILED",track=lane,exp_id=exp,
                    error=f"{type(err).__name__}: {err}")


def load_clean_manifest(clean_manifest, lane, frozen_sha):
    """校验 M3-D0 独立清洗清单源自冻结 RB v1，返回 (clean_file, clean_sha256, identity_meta)。"""
    mp = Path(clean_manifest)
    manifest = json.loads(mp.read_text(encoding="utf-8-sig"))
    orig_shas = set(manifest.get("original_sha256", {}).values())
    if frozen_sha not in orig_shas:
        raise ValueError(f"{lane}: clean manifest original_sha256 does not match frozen research_base_v1")
    track_meta = manifest.get("tracks", {}).get(lane)
    if not isinstance(track_meta, dict) or "file" not in track_meta or "sha256" not in track_meta:
        raise ValueError(f"{lane}: clean manifest missing track entry")
    return track_meta["file"], track_meta["sha256"], {
        "manifest_sha256": base.file_sha(mp),
        "source_frozen_sha256": frozen_sha,
        "clean_file": track_meta["file"],
    }


def run(data_dir,out_dir,cfg,*,track="all",group="all",exps=None,workers=1,seeds=b3.B1_SEEDS,device="cpu",
        smoke=False,resume=False,eval_perturb=False,prior_model="lightgbm",allow_m008_floor_proxy=False,
        quote_dir=None,quote_manifest_sha256=None,clean_manifest=None):
    allowed = sum(GROUPS.values(),()) if group=="all" else GROUPS[group]
    exps = allowed if exps is None else tuple(exps)
    if (not exps or len(set(exps))!=len(exps) or set(exps)-set(allowed) or not seeds or len(set(seeds))!=len(seeds)
            or any(type(s)!=int or not 0<=s<2**31 for s in seeds) or workers<1 or device not in ("cpu","gpu")
            or prior_model not in ("lightgbm","xgboost") or cfg["reference"]["history_months"]!=36):
        raise ValueError("invalid experiment selection/seeds/device/workers or 36M contract")
    tracks = list(cfg["tracks"]) if track=="all" else [track]
    out = Path(out_dir)
    out.mkdir(parents=True,exist_ok=True)
    jobs = []
    for lane in tracks:
        lc = cfg["tracks"][lane]
        frozen_sha = lc["data_sha256"]
        if clean_manifest is not None:
            data_file, expected_sha, clean_meta = load_clean_manifest(clean_manifest, lane, frozen_sha)
        else:
            data_file, expected_sha, clean_meta = lc["data_file"], frozen_sha, None
        path = Path(data_dir)/data_file
        sha = base.file_sha(path)
        if sha!=expected_sha:
            raise ValueError(f"{lane}: {'clean' if clean_manifest is not None else 'frozen'} input SHA-256 mismatch")
        clock = lc.get("historical_proxy_note",lc["clock"])
        quote_path, quote_identity = quote_sidecar(quote_dir,quote_manifest_sha256,lane,sha,clock)
        for exp in exps:
            model = "xgboost" if exp.endswith("_xgb") else ("lightgbm" if exp.endswith("_lgbm") else (prior_model if exp.startswith("B04_") else "lightgbm"))
            identity = dict(version=cfg["version"],exp_id=exp,track=lane,model=model,target_type=target(exp),
                            requested_device=device,device=(xgb_device(device) if model=="xgboost" else "cpu"),
                            config_sha256=base.semantic(cfg),data_sha256=sha,clean_manifest=clean_meta,
                            history_months=36,seeds=list(seeds),
                            smoke_windows=int(smoke),verify_sha256=True,eval_perturb=eval_perturb,
                            clock=clock,quote_sidecar=quote_identity,
                            maturity_evidence="m008_floor_proxy_150m" if allow_m008_floor_proxy else "explicit_publication",
                            script_sha256=base.file_sha(Path(__file__)),
                            code_inputs={str(Path(p).relative_to(ROOT)):base.file_sha(Path(p)) for p in
                                         (b3.__file__,batch.__file__,base.__file__,ROOT/"products/settlement.py",ROOT/"prediction/sample_recipe.py")},
                            environment={pkg:version(pkg) for pkg in (*b3.PACKAGES,"scipy",model)})
            jobs.append((exp,lane,cfg,identity,path,out,resume,quote_path))
    if workers==1:
        records = list(map(execute,jobs))
    else:
        with ProcessPoolExecutor(max_workers=min(workers,len(jobs)),mp_context=multiprocessing.get_context("spawn"),
                                 initializer=b3.worker_init) as pool:
            records = list(pool.map(execute,jobs))
    summary = {f"{r['track']}_{r['exp_id']}":r for r in records}
    batch.save_json(out/f"batch4_summary_{track}_{group}.json",summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,required=True)
    p.add_argument("--out-dir",type=Path,required=True)
    p.add_argument("--config",type=Path,default=ROOT/"configs/research_base_v1.yaml")
    p.add_argument("--clean-manifest",type=Path,default=None,help="optional M3-D0 clean dataset manifest.json")
    p.add_argument("--quote-dir",type=Path,help="optional frozen opposite-price sidecar directory")
    p.add_argument("--quote-manifest-sha256",help="independently pinned SHA of quotes_manifest.json")
    p.add_argument("--track",choices=["big5_early","big5_live","all"],default="all")
    p.add_argument("--group",choices=[*GROUPS,"all"],default="all")
    p.add_argument("--exps",nargs="+",help="comma-separated or space-separated experiment IDs")
    p.add_argument("--seeds",nargs="+",help="comma-separated or space-separated seeds")
    p.add_argument("--device",choices=["cpu","gpu"],default="cpu",help="GPU only for CUDA-enabled XGBoost")
    p.add_argument("--prior-model",choices=["lightgbm","xgboost"],default="lightgbm")
    p.add_argument("--workers",type=int,default=1)
    for name in ("smoke","resume","eval-perturb","allow-m008-floor-proxy"):
        p.add_argument("--"+name,action="store_true")
    args=vars(p.parse_args())
    for key in ("exps","seeds"):
        if args[key] is not None:
            args[key] = [part for item in args[key] for part in item.split(",")]
    args["seeds"] = b3.B1_SEEDS if args["seeds"] is None else [int(i) for i in args["seeds"]]
    result=run(cfg=base.load_config(args.pop("config")),**args)
    for row in result.values():
        print(row["track"],row["exp_id"],row["status"],row.get("error",""),flush=True)
    if any(r["status"] not in ("DONE","SKIPPED_REUSE") for r in result.values()):
        raise SystemExit(1)


if __name__=="__main__":
    main()

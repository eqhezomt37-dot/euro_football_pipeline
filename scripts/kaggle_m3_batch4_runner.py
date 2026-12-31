"""Batch 4 离线研究：同一冻结窗口训练一次，再在内存中比较双边报价扰动。"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import islice
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from tempfile import TemporaryDirectory
import uuid

import numpy as np
import pandas as pd
from scipy.special import expit, logit, softmax
from scipy.stats import poisson, skellam

ROOT = Path(__file__).resolve().parents[1]
from products.settlement import five_state_geometry as geometry
from products.settlement import settlement_pnl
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
    bad = ~np.isfinite(lr+hr) | (lr > 1e-9) | (hr < -1e-9)
    if np.any(bad):
        if total is None:
            raise ValueError("BLOCKED: Asian quote outside identifiable Poisson support")
        # 极少数上游脏半场总盘导致让盘超出 Skellam 支撑域时，与缺同场总盘同口径置 NaN，不伪造盘口。
        ok = ~bad
        mu = np.full(len(k), np.nan)
        probs = np.full((len(k), 5), np.nan)
        if np.any(ok):
            lo_o, hi_o, k_o, st_o, p_o, s_o, t_o = lo[ok], hi[ok], k[ok], st[ok], p[ok], sign[ok], total[ok]
            u_o = units[ok]
            for _ in range(35):
                mid = (lo_o+hi_o)*.5
                m_o = _three_mass(k_o, mid, t_o)
                right = s_o*np.sum(m_o*(np.maximum(u_o,0)-p_o[:,None]*np.abs(u_o)),axis=1) < 0
                lo_o, hi_o = np.where(right, mid, lo_o), np.where(right, hi_o, mid)
            mu_o = (lo_o+hi_o)*.5
            m_o = _three_mass(k_o, mu_o, t_o)
            pr_o = np.zeros((len(k_o), 5))
            for j in range(3):
                pr_o[np.arange(len(k_o)), st_o[:, j]] += m_o[:, j]
            pr_o /= pr_o.sum(axis=1)[:, None]
            b3.check_states(pr_o)
            mu[ok] = mu_o
            probs[ok] = pr_o
        return mu[inverse], probs[inverse]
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
        src = f.loc[f.kind.eq("total") & ~f.is_star.astype(bool) & f.side.eq("over")].copy()
        keys = ["match_id", "_decision", "mcat", "is_half"]
        if len(src):
            src["mu"], _ = _invert(src)
            same_period = src.groupby(keys, sort=False)["mu"].mean()
            f.loc[h, "market_total_mean"] = same_period.reindex(
                pd.MultiIndex.from_frame(f.loc[h, keys])
            ).to_numpy()
            # 半场进球是唯一获准的跨时段代理：同场全场 goal_line 的均值折半。
            half_goal = h & f.is_half.eq(1) & f.mcat.eq("goal") & f.market_total_mean.isna()
            # 真实底表 market 是展示名；仅旧合成输入没有 market_key 时才借用 market。
            market_key = src["market_key"] if "market_key" in src else src["market"]
            full_goal = src.loc[market_key.eq("goal_line") & src.is_half.eq(0)].groupby(keys[:2], sort=False)["mu"].mean()
            f.loc[half_goal, "market_total_mean"] = 0.5 * full_goal.reindex(
                pd.MultiIndex.from_frame(f.loc[half_goal, keys[:2]])
            ).to_numpy()
        unresolved = h & (~np.isfinite(f.market_total_mean) | f.market_total_mean.le(0))
        if unresolved.any():
            # 方案 1：保留全部合法样本，绝不用历史均值伪造当前比赛盘口；仅缺失同场同期总盘的让球行置 NaN。
            f.loc[unresolved, "market_total_mean"] = np.nan
    return f


def market_features(f, *, preserve_eff=True):
    h = f.kind.isin(["hcap","handicap"]).to_numpy()
    mtm = f["market_total_mean"].to_numpy(float) if "market_total_mean" in f else np.full(len(f), np.nan)
    h_valid = h & np.isfinite(mtm) & (mtm > 0)
    h_missing = h & ~h_valid
    mu, prior = np.full(len(f), np.nan), np.full((len(f), 5), np.nan)
    for flags, is_h in ((~h, False), (h_valid, True)):
        if flags.any():
            g = f.iloc[np.flatnonzero(flags)]
            mu[flags], prior[flags] = _invert(g, mtm[flags] if is_h else None)
    h_missing = h_missing | (h & ~np.isfinite(prior).all(axis=1))
    fair = np.where(h, -mu, mu)
    observed = f.get("eff_line", pd.Series(np.nan, index=f.index)).to_numpy(float)
    if np.isinf(observed).any():
        raise ValueError("invalid effective quote line")
    use = np.where(np.isfinite(observed), observed, fair) if preserve_eff else fair
    dif = use - f.line.to_numpy(float)
    # 四分之一盘口取整的相邻切换点位于 n/4 ± 1/8。
    dist = np.maximum(0., .125 - np.abs(use * 4. - np.rint(use * 4.)) * .25)
    res = pd.DataFrame(prior, columns=MP, index=f.index)
    for c, v in zip(B + C, [mu, use, dif, dist]):
        res[c] = v
    res["EV_unit_mkt"] = np.where(h_missing, np.nan, np.where(np.isfinite(prior).all(axis=1), prior @ UNITS, np.nan))
    pos = np.where(h_missing, np.nan, prior @ UNITS.clip(0))
    neg = np.where(h_missing, np.nan, prior @ (-UNITS).clip(0))
    if np.any((~h_missing) & (~np.isfinite(pos) | (pos <= 0))):
        raise ValueError("unidentifiable fair HK price")
    res["water_bias"] = np.where(h_missing, np.nan, f.hk_odds.to_numpy(float) - neg / np.where(h_missing, 1.0, pos))
    if (~h_missing).any() and not np.isfinite(res.loc[~h_missing].to_numpy()).all():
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
    raw_change = after.fair_line - before.fair_line
    # 缺失同场同期总盘的让球行无法做 Skellam 理论反解：保持原 eff_line / water_edge_eff 不变，仅扰动双边水位与 skew。
    change = raw_change.where(np.isfinite(raw_change), 0.0)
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

    def lookup(f, mask=None):
        mv = geometry(f)[2] if mask is None else mask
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


def _extract_f64(df, cols):
    """提取连续 float64 特征矩阵，供多 seed 与 48 路扰动无损复用。"""
    return np.ascontiguousarray(df[cols].to_numpy(dtype=np.float64))


def _make_eval_ctx(df, cols):
    """单次提取验证/扰动批次的连续矩阵、合法掩码与分支 DMatrix 缓存。"""
    return {"df": df, "X": _extract_f64(df, cols), "cols": list(cols), "mv": None, "dmatrix": {}}


def _ctx_mask(f, ctx):
    if ctx is not None:
        if ctx["mv"] is None:
            ctx["mv"] = geometry(f)[2]
            ctx["mv"].setflags(write=False)
        return ctx["mv"]
    return geometry(f)[2]


def _branch_indices(mask, hierarchical, ctx):
    # 位置只随本批次几何与行序变化，不随模型种子变化。
    key = ("branches", hierarchical)
    if ctx is None or key not in ctx:
        groups = ({c: np.flatnonzero(mask & (1 << h)) for c, h in ((0, 1), (2, 3))}
                  if hierarchical else {m: np.flatnonzero(mask == m) for m in np.unique(mask)})
        if ctx is not None:
            ctx[key] = groups
        return groups
    return ctx[key]


def _lgb_reusable(nrows, params):
    # 采样建箱时 seed 可以改变分箱，因此按冻结参数及两个合法别名取保守上界。
    return nrows <= min(200_000, *(int(params.get(k, 200_000)) for k in
                                  ("bin_construct_sample_cnt", "subsample_for_bin")))


def _fit(tr, y, cols, family, cfg, seed, weights, device, exp, nclass, prior=None,
         *, _X_tr=None, _train_cache=None, _branch_key=None):
    """返回概率函数。不带先验时压紧未见标签；带先验时保留完整状态坐标。"""
    present, compact = np.unique(y,return_inverse=True)
    if not len(present):
        raise ValueError("no training support for requested legal branch")
    if prior is None and len(present) == 1:
        return lambda f, _ctx=None, _sub_rows=None: np.tile(np.eye(nclass)[present[0]],(len(f),1)), 0
    if prior is not None:
        present, compact = np.arange(nclass),y
    n = len(present)
    pars = dict(cfg["models"][family])
    rounds = pars.pop("n_estimators")
    pars.update(seed=seed)
    if exp == "C08_reg_strong":
        pars.update(reg_lambda=10.,max_depth=5,min_child_samples=200)
    def margin(f, mask=None):
        if prior is None:
            return None
        if callable(prior):
            prob = prior(f, mask)
        else:
            prob = f[MP].to_numpy(dtype=float, copy=True)
            missing = ~np.isfinite(prob).all(axis=1)
            if missing.any():
                # 缺失同场总盘的极少数让球行绝不编造比赛盘口：仅在合法格点上退回无偏均匀先验。
                mv = geometry(f)[2] if mask is None else mask
                bits = ((mv[missing, None] & (1 << np.arange(5))) > 0).astype(float)
                prob[missing] = bits / bits.sum(axis=1, keepdims=True)
        return logit(prob[:,2:].sum(axis=1).clip(1e-12,1-1e-12)) if n == 2 else np.log(np.maximum(prob,1e-35))
    feat_names = list(cols)
    if family == "lightgbm":
        import lightgbm as lgb
        pars.update(num_threads=1,verbosity=-1,force_col_wise=True,objective="binary" if n==2 else "multiclass")
        if n>2:
            pars["num_class"] = n
        X_tr = _extract_f64(tr, cols) if _X_tr is None else _X_tr
        # 此缓存仅由 execute 为同臂同折创建；增强臂不传缓存。同一分支的 X、列序、
        # y、权重与先验都来自同一冻结切片。每次 train 仍使用原 seed 与预筛设置。
        cache = _train_cache if _lgb_reusable(len(tr), pars) else None
        key = ("lgb_dataset", _branch_key)
        ds = None if cache is None else cache.get(key)
        if ds is None:
            ds = lgb.Dataset(X_tr, label=compact, weight=weights, init_score=margin(tr), feature_name=feat_names)
            if cache is not None:
                cache[key] = ds
        fit = lgb.train(pars, ds, num_boost_round=rounds)
        def infer(f, _ctx=None, _sub_rows=None):
            if _ctx is not None:
                X_ev = _ctx["X"] if _sub_rows is None else np.ascontiguousarray(_ctx["X"][_sub_rows])
            else:
                X_ev = _extract_f64(f, cols)
            raw = fit.predict(X_ev,raw_score=True,num_threads=1)
            return raw if prior is None else raw+margin(f, _ctx_mask(f, _ctx) if callable(prior) else None)  # Booster 导出值不含 Dataset.init_score。
    else:
        import xgboost as xgb
        pars.update(nthread=1,tree_method="hist",device=xgb_device(device),objective="binary:logistic" if n==2 else "multi:softprob")
        if n>2:
            pars["num_class"] = n
        def build_dmatrix(X_mat, f_frame, mask=None, **kwargs):
            return xgb.DMatrix(X_mat,base_margin=margin(f_frame, mask),nthread=1,feature_names=feat_names,**kwargs)
        dtrain = None
        if _train_cache is not None and _branch_key is not None:
            dtrain = _train_cache.get(("xgb_dtrain", _branch_key))
        if dtrain is None:
            X_tr = _extract_f64(tr, cols) if _X_tr is None else _X_tr
            dtrain = build_dmatrix(X_tr, tr, label=compact, weight=weights)
            if _train_cache is not None and _branch_key is not None:
                _train_cache[("xgb_dtrain", _branch_key)] = dtrain
        fit = xgb.train(pars,dtrain,num_boost_round=rounds)
        def infer(f, _ctx=None, _sub_rows=None):
            if _ctx is not None:
                dm_key = (_branch_key, n, prior is not None)
                dtest = _ctx["dmatrix"].get(dm_key)
                if dtest is None:
                    X_ev = _ctx["X"] if _sub_rows is None else np.ascontiguousarray(_ctx["X"][_sub_rows])
                    dtest = build_dmatrix(X_ev, f, _ctx_mask(f, _ctx) if callable(prior) else None)
                    _ctx["dmatrix"][dm_key] = dtest
                return fit.predict(dtest,output_margin=True)  # 已包含验证行的 base_margin，不再加。
            return fit.predict(build_dmatrix(_extract_f64(f, cols), f),output_margin=True)
    def predict(f, _ctx=None, _sub_rows=None):
        raw = np.asarray(infer(f, _ctx=_ctx, _sub_rows=_sub_rows),dtype=float)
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


def fit_seed(train, exp, cols, cfg, seed, family, device, prepared_train=None, *, _train_cache=None):
    tr, w = augment(train,cols,exp,seed)
    tr = enrich(tr,exp) if prepared_train is None else prepared_train
    # 数据增强臂每个 seed 的训练表不同，禁止跨 seed 复用训练矩阵缓存。
    tcache = None if exp.startswith(("C08_odds", "C08_feat")) else _train_cache
    if tcache is not None:
        mask = tcache.get("mask")
        if mask is None:
            mask = geometry(tr)[2]
            tcache["mask"] = mask
        y = tcache.get("y")
        if y is None:
            y = np.searchsorted(UNITS,tr.unit)
            if np.any(~np.isin(tr.unit,UNITS)) or not np.all(mask & (1 << y)):
                raise ValueError("training settlement conflicts with signed legal grid")
            tcache["y"] = y
        X_all = tcache.get("X_all")
        if X_all is None:
            X_all = _extract_f64(tr, cols)
            tcache["X_all"] = X_all
    else:
        mask = geometry(tr)[2]
        y = np.searchsorted(UNITS,tr.unit)
        if np.any(~np.isin(tr.unit,UNITS)) or not np.all(mask & (1 << y)):
            raise ValueError("training settlement conflicts with signed legal grid")
        X_all = _extract_f64(tr, cols)
    count = 0
    def fit(rows, labels, n, prior=None, branch_key=None, is_all=False):
        nonlocal count
        if is_all:
            tr_sub = tr
            X_sub = X_all
            y_sub = labels
            w_sub = w
        else:
            idx = np.flatnonzero(rows)
            tr_sub = tr.iloc[idx]
            X_sub = tcache.get(("X_sub", branch_key)) if (tcache is not None and branch_key is not None) else None
            if X_sub is None:
                X_sub = np.ascontiguousarray(X_all[idx])
                if tcache is not None and branch_key is not None:
                    tcache[("X_sub", branch_key)] = X_sub
            y_sub = labels[rows]
            w_sub = w[rows]
        fn, k = _fit(tr_sub, y_sub, cols,family,cfg,seed,w_sub,device,exp,n,prior,
                     _X_tr=X_sub, _train_cache=tcache, _branch_key=branch_key)
        count += k
        return fn
    all_ = np.ones(len(tr),dtype=bool)
    if exp.startswith("B02_C"):
        models = {m:fit(mask==m,y,5,branch_key=("B02_C", int(m))) for m in np.unique(mask)}
        def pred(f, _ctx=None):
            mv = _ctx_mask(f, _ctx)
            out = np.zeros((len(f),5))
            for m, idx in _branch_indices(mv, False, _ctx).items():
                if m not in models:
                    raise ValueError("unseen legal grid in validation")
                out[idx] = models[m](f.iloc[idx], _ctx=_ctx, _sub_rows=idx)
            return _restrict(out,mv)
    elif exp.startswith("B02_D"):
        coarse = np.where(y<2,0,np.where(y==2,1,2))
        main = fit(all_,coarse,3,branch_key=("B02_D", "main"),is_all=True)
        branches = {}
        for c, half in ((0,1),(2,3)):
            rows = ((mask & (1<<half))>0) & (coarse==c)
            if rows.any():
                branches[c] = fit(rows,(y==half).astype(np.int64),2,branch_key=("B02_D", c))
        def pred(f, _ctx=None):
            mv = _ctx_mask(f, _ctx)
            coarse_p = main(f, _ctx=_ctx)
            out = np.zeros((len(f),5))
            out[:,[0,2,4]] = coarse_p
            indices = _branch_indices(mv, True, _ctx)
            for c, half, full in ((0,1,0),(2,3,4)):
                idx = indices[c]
                if len(idx):
                    if c not in branches:
                        raise ValueError("no mature training support for conditional boundary")
                    p = branches[c](f.iloc[idx], _ctx=_ctx, _sub_rows=idx)[:,1]
                    out[idx,half] = coarse_p[idx,c]*p
                    out[idx,full] = coarse_p[idx,c]*(1-p)
            return _restrict(out,mv)
    else:
        five = target(exp) == "5STATE"
        if exp.startswith("B04_C"):
            prior_spec = tcache.get("prior_B04_C") if tcache is not None else None
            if prior_spec is None:
                prior_spec = causal_hist_freq_prior_fn(y, mask)
                if tcache is not None:
                    tcache["prior_B04_C"] = prior_spec
        elif exp.startswith("B04_"):
            prior_spec = True
        else:
            prior_spec = None
        model = fit(all_,y if five else tr.y_unb.to_numpy(np.int64),5 if five else 2, prior_spec,
                    branch_key=("single", exp), is_all=True)
        def pred(f, _ctx=None):
            p = model(f, _ctx=_ctx)
            # B03-F 是未经掩码的基线模型，供独立评估非法质量；B04-B/C 为合法先验残差。
            return (_restrict(p,_ctx_mask(f, _ctx)) if exp.startswith(("B04_B", "B04_C")) else p) if five else p[:,1]
    return pred, count


def _pick_top_k(row, score, gated, top_k):
    rank = row.assign(_rank=score)
    if gated:
        rank = rank.loc[rank.hk_odds.ge(.76)]
    return rank.sort_values(["_rank",*base.KEY],ascending=[False,True,True,True,True],kind="stable").drop_duplicates("match_id").head(top_k)


def _perturb_baseline(f, old):
    """预计算原基准排序、门控入选与秩次，避免 52 路扰动循环重复排序 orig/s0。"""
    five = old.ndim == 2
    s0 = (old @ UNITS) if five else old
    top_k = (f.match_id.nunique() + 3) // 4
    t0 = _pick_top_k(f, s0, False, top_k)
    u = _pick_top_k(f, s0, True, top_k)
    p = pd.Series(s0).rank().to_numpy()
    return {
        "five": five,
        "s0": s0,
        "top_k": top_k,
        "t0_idx": set(t0.index),
        "t0_len": len(t0),
        "a": set(u.index),
        "u_unit_sum": float(u.unit.sum()),
        "u_water_sum": float(settlement_pnl(u.unit, u.hk_odds).sum()),
        "p_rank": p,
        "p_ptp": bool(np.ptp(p)),
    }


def _uninvertible_handicap_count(f):
    h = f.kind.isin(["hcap", "handicap"]).to_numpy()
    if not h.any():
        return 0
    if "market_total_mean" not in f:
        return int(h.sum())
    mtm = f["market_total_mean"].to_numpy(float)
    return int(np.sum(h & (~np.isfinite(mtm) | (mtm <= 0))))


def perturb_metrics(f, changed, old, new, *, _baseline=None):
    base_state = _perturb_baseline(f, old) if _baseline is None else _baseline
    five = base_state["five"]
    s0 = base_state["s0"]
    top_k = base_state["top_k"]
    t0_idx = base_state["t0_idx"]
    t0_len = base_state["t0_len"]
    a = base_state["a"]
    p = base_state["p_rank"]
    p_ptp = base_state["p_ptp"]
    uninv = _uninvertible_handicap_count(f)
    cov = float((len(f) - uninv) / len(f)) if len(f) else 1.0
    uninv_meta = dict(
        uninvertible_handicap_rows=uninv,
        uninvertible_skip_reason="missing_same_fixture_total_for_handicap" if uninv else None,
        perturb_theoretical_coverage=cov,
    )
    if changed is f and new is old:
        rho = 1.0 if p_ptp else None
        return dict(n=len(f),prob_mad=0.0,prob_p95=0.0,prob_p99=0.0,
                    ev_unit_drift=0.0 if five else None,spearman=rho,
                    top25_overlap=1.0,candidate_jaccard=1.0 if a else None,
                    selection_retention=1.0 if a else None,selection_flip_rate=0.0,
                    selected0=len(a),selected=len(a),pure_unit_delta=0.0,water_net_delta=0.0,
                    **uninv_meta)
    diff = np.abs(new-old)
    # 五态排名按纯单位期望，二态按 UNB。每场最多 1 单，固定键破同分，赛后诊断不作因果策略。
    s = (new@UNITS) if five else new
    t = _pick_top_k(changed,s,False,top_k)
    v = _pick_top_k(changed,s,True,top_k)
    b = set(v.index)
    q = pd.Series(s).rank().to_numpy()
    rho = float(np.corrcoef(p,q)[0,1]) if p_ptp and np.ptp(q) else None
    return dict(n=len(f),prob_mad=float(diff.mean()),prob_p95=float(np.quantile(diff,.95)),
                prob_p99=float(np.quantile(diff,.99)),ev_unit_drift=float(np.abs(s-s0).mean()) if five else None,
                spearman=rho,top25_overlap=len(t0_idx&set(t.index))/t0_len,
                candidate_jaccard=len(a&b)/len(a|b) if a|b else None,
                selection_retention=len(a&b)/len(a) if a else None,selection_flip_rate=len(a^b)/len(f),
                selected0=len(a),selected=len(b),pure_unit_delta=float(v.unit.sum())-base_state["u_unit_sum"],
                water_net_delta=float(settlement_pnl(v.unit,v.hk_odds).sum())-base_state["u_water_sum"],
                **uninv_meta)


# 进程内 + 内容寻址磁盘缓存：多臂/多进程间复用 contract_quotes / market_features / shock，数值逐位等价。
_PREP_CACHE = {}
_SHOCK_CACHE = {}
_DISK_CACHE_SCHEMA_VERSION = "b4cache-v1"
_DISK_CACHE_MAGIC = b"M3B4C1\x00\x00"


@lru_cache(maxsize=1)
def _code_version_sha256():
    """绑定当前脚本与结算几何源码哈希，任何代码变更自动隔离磁盘缓存。"""
    h = sha256()
    for p in (Path(__file__), ROOT / "products/settlement.py"):
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def _disk_cache_dir():
    override = os.environ.get("M3_BATCH4_CACHE_DIR")
    return Path(override) if override else Path(tempfile.gettempdir()) / "m3_batch4_cache_v1"


def _cache_digest(payload):
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return sha256(raw).hexdigest()


def _disk_cache_path(digest):
    return _disk_cache_dir() / f"{digest}.cache"


def _disk_cache_get(digest, validator=None):
    """读取并强校验内容寻址缓存：魔数、键哈希、载荷哈希与结构校验任一失败即拒绝。"""
    path = _disk_cache_path(digest)
    if not path.is_file():
        return None
    try:
        blob = path.read_bytes()
        if len(blob) < 72 or blob[:8] != _DISK_CACHE_MAGIC:
            raise ValueError("invalid cache header")
        expected_key = bytes.fromhex(digest)
        if blob[8:40] != expected_key:
            raise ValueError("cache key digest mismatch")
        payload_bytes = blob[72:]
        if sha256(payload_bytes).digest() != blob[40:72]:
            raise ValueError("cache payload checksum mismatch")
        obj = pickle.loads(payload_bytes)
        if (not isinstance(obj, dict)
                or obj.get("_schema") != _DISK_CACHE_SCHEMA_VERSION
                or obj.get("_digest") != digest
                or "value" not in obj):
            raise ValueError("cache schema/version mismatch")
        value = obj["value"]
        if validator is not None and not validator(value):
            raise ValueError("cache value failed structural validation")
        return value
    except Exception:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def _disk_cache_put(digest, value):
    """原子落盘（临时文件 + os.replace），并发写入同键安全。"""
    cache_dir = _disk_cache_dir()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return
    final_path = cache_dir / f"{digest}.cache"
    tmp_path = cache_dir / f".tmp_{digest}_{os.getpid()}_{uuid.uuid4().hex}"
    try:
        payload = pickle.dumps({"_schema": _DISK_CACHE_SCHEMA_VERSION, "_digest": digest, "value": value},
                               protocol=pickle.HIGHEST_PROTOCOL)
        envelope = _DISK_CACHE_MAGIC + bytes.fromhex(digest) + sha256(payload).digest() + payload
        with open(tmp_path, "wb") as fh:
            fh.write(envelope)
            fh.flush()
        os.replace(tmp_path, final_path)
    except OSError:
        pass
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass


def _prep_cache_payload(ident, lane, f_len, idx_sha):
    return {
        "schema": _DISK_CACHE_SCHEMA_VERSION,
        "code_sha256": _code_version_sha256(),
        "data_sha256": ident["data_sha256"],
        "config_sha256": ident["config_sha256"],
        "maturity_evidence": ident["maturity_evidence"],
        "lane": lane,
        "quotes_sha256": ident["quote_sidecar"]["quotes_sha256"] if ident["quote_sidecar"] else None,
        "smoke_windows": ident["smoke_windows"],
        "rows": int(f_len),
        "idx_sha256": idx_sha,
    }


def _cached_contract_and_features(key, f, need_features, *, disk_identity=None):
    entry = _PREP_CACHE.get(key)
    if entry is None and disk_identity is not None:
        idx_arr = f.index.to_numpy()
        digest = _cache_digest({"kind": "prep", **disk_identity, "need_features": bool(need_features)})
        def _valid_prep(val):
            if not isinstance(val, dict) or not isinstance(val.get("quoted"), pd.DataFrame):
                return False
            if len(val["quoted"]) != len(f) or not np.array_equal(val["quoted"].index.to_numpy(), idx_arr):
                return False
            if need_features:
                feats = val.get("features")
                if not isinstance(feats, pd.DataFrame) or len(feats) != len(f):
                    return False
            return True
        hit = _disk_cache_get(digest, _valid_prep)
        if hit is not None:
            entry = hit
            _PREP_CACHE[key] = entry
    if entry is None:
        quoted = contract_quotes(f)
        entry = {"quoted": quoted, "features": None}
        _PREP_CACHE[key] = entry
        if disk_identity is not None and not need_features:
            digest = _cache_digest({"kind": "prep", **disk_identity, "need_features": False})
            _disk_cache_put(digest, entry)
    if need_features and entry["features"] is None:
        if disk_identity is not None:
            idx_arr = f.index.to_numpy()
            digest_feat = _cache_digest({"kind": "prep", **disk_identity, "need_features": True})
            hit = _disk_cache_get(
                digest_feat,
                lambda val: (isinstance(val, dict) and isinstance(val.get("quoted"), pd.DataFrame)
                             and isinstance(val.get("features"), pd.DataFrame)
                             and len(val["quoted"]) == len(f) and len(val["features"]) == len(f)
                             and np.array_equal(val["quoted"].index.to_numpy(), idx_arr)),
            )
            if hit is not None:
                entry["features"] = hit["features"]
        if entry["features"] is None:
            entry["features"] = market_features(entry["quoted"])
            if disk_identity is not None:
                digest_feat = _cache_digest({"kind": "prep", **disk_identity, "need_features": True})
                _disk_cache_put(digest_feat, entry)
    return entry["quoted"], entry["features"]


def _remember_shock(key, value):
    # 跨臂可重读带哈希的磁盘缓存，不在 RAM 中累积 48 份整表 × 窗数。
    if len(_SHOCK_CACHE) >= 2:
        _SHOCK_CACHE.pop(next(iter(_SHOCK_CACHE)))
    _SHOCK_CACHE[key] = value
    return value


def _cached_orig_theory(th_key, va, *, disk_identity=None, window=None):
    hit = _SHOCK_CACHE.get(th_key)
    if hit is not None:
        return hit
    digest = None
    if disk_identity is not None and window is not None:
        digest = _cache_digest({"kind": "orig_theory", **disk_identity, "window": window, "va_rows": len(va)})
        hit = _disk_cache_get(digest, lambda val: isinstance(val, pd.DataFrame) and len(val) == len(va))
    if hit is None:
        hit = market_features(va, preserve_eff=False)
        if digest is not None:
            _disk_cache_put(digest, hit)
    return _remember_shock(th_key, hit)


def _cached_shock(shock_key, va, mode, delta, original_theory, *, disk_identity=None, window=None):
    hit = _SHOCK_CACHE.get(shock_key)
    if hit is not None:
        return hit
    digest = None
    if disk_identity is not None and window is not None:
        digest = _cache_digest({
            "kind": "shock", **disk_identity, "window": window,
            "mode": mode, "delta_hex": float(delta).hex(), "seed": 42, "va_rows": len(va),
        })
        hit = _disk_cache_get(
            digest,
            lambda val: (isinstance(val, tuple) and len(val) == 2
                         and isinstance(val[0], pd.DataFrame) and isinstance(val[1], pd.DataFrame)
                         and len(val[0]) == len(va) and len(val[1]) == len(va)),
        )
    if hit is None:
        hit = shock(va, mode, delta, 42, original_theory=original_theory, return_features=True)
        if digest is not None:
            _disk_cache_put(digest, hit)
    return _remember_shock(shock_key, hit)


@lru_cache(maxsize=1)
def _track_plan(path, data_sha, lane, cfg_json, proxy, smoke, need_quote):
    """仅投影本臂消费的列；用同一文件描述符先验全包字节，再解析 Parquet。"""
    from pyarrow.parquet import read_schema

    cfg = json.loads(cfg_json)
    track = cfg["tracks"][lane]
    required = {*track["full_features"], *base.KEY, *batch.META, *MP, "unit", "y_unb", "season",
                "is_star", "label_ready_source", "match_date"}
    if track["filter_opening_covered"]:
        required.add("opening_covered")
    if need_quote:
        required.update(("opp_hk_odds", "quote_bookmaker", "quote_timing", "quote_timestamp",
                         "source_bookmaker", "snapshot_id", "quote_at_utc", "pair_id", "eff_line",
                         "water_edge_eff", "mkt_water_skew"))
    with path.open("rb") as src:
        h = sha256()
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
        if h.hexdigest() != data_sha:
            raise ValueError("Dev Parquet SHA-256 mismatch before column projection")
        src.seek(0)
        names = read_schema(src).names
        if len(set(names)) != len(names):
            raise ValueError("duplicate input columns")
        src.seek(0)
        raw = pd.read_parquet(src, engine="pyarrow", columns=[c for c in names if c in required])
    raw["market_name"] = raw["market"]
    df = base.prepare(raw, lane, cfg, allow_m008_floor_proxy=proxy)
    # 与 batch.prepared 的验收相同，投影不放松资格、元数据或原水位校验。
    for col, allowed in batch.VALUES.items():
        if not df[col].isin(allowed).all():
            raise ValueError(f"invalid {col} after eligibility")
    if df[batch.META].isna().any().any() or not np.isfinite(df.hk_odds).all() or df.hk_odds.le(0).any():
        raise ValueError("missing evaluation metadata / invalid HK odds after eligibility")
    return df, base.windows(df, cfg, smoke)


def _predict_shocks(cases, exp, cols, fitted, nrows, *, max_rows=400_000, geometry_frame=None, legal_mask=None):
    """先按原顺序逐情景 enrich，再拼预测矩阵。计分仍使用原验证索引和本情景实水。"""
    scenarios = iter(cases)
    step = max(1, min(48, max_rows // nrows))
    pred_cols = list(dict.fromkeys([*cols, "kind", "side", "line", "is_star",
                                    *(MP if exp.startswith("B04_") else ())]))
    while True:
        frames, meta = [], []
        for mode, delta, changed, calc in islice(scenarios, step):
            if legal_mask is None:
                geometry_frame = changed[[*base.KEY, "kind", "is_star"]]
                legal_mask = geometry(changed)[2]
            elif not changed[[*base.KEY, "kind", "is_star"]].equals(geometry_frame):
                raise ValueError("shock changed geometry or row order")
            frames.append(enrich(changed, exp, calc)[pred_cols])
            meta.append((mode, delta, changed[[*base.KEY, "hk_odds", "unit"]]))
        if not frames:
            return
        joined = pd.concat(frames, ignore_index=True)
        del frames
        ctx = _make_eval_ctx(joined, cols)
        ctx["mv"] = np.tile(legal_mask, len(meta))
        ctx["mv"].setflags(write=False)
        avg = np.mean([fn(joined, _ctx=ctx) for fn in fitted.values()], axis=0)
        del ctx, joined  # 释放 DMatrix 后才构造下一块
        for j, (mode, delta, ledger) in enumerate(meta):
            yield mode, delta, ledger, avg[j*nrows:(j+1)*nrows]


def _save_window(dest, identity, frame, rows, model_count):
    # 临时目录与目标同一文件系统，整窗只发布一次。receipt 摘要也覆盖模型数等元数据。
    with TemporaryDirectory(dir=dest.parent, prefix=".staging-") as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        frame.to_parquet(stage/"oof.parquet", index=False)
        batch.save_json(stage/"metrics.json", rows)
        rec = dict(identity=identity, model_count=model_count, rows=len(frame),
                   oof_sha256=base.file_sha(stage/"oof.parquet"), perturb_sha256=base.file_sha(stage/"metrics.json"))
        batch.save_json(stage/"receipt.json", rec)
        (stage/"receipt.sha256").write_text(base.file_sha(stage/"receipt.json"), encoding="ascii")
        stage.rename(dest)


def _window_record(dest, identity, expected_rows):
    receipt = dest/"receipt.json"
    if base.file_sha(receipt) != (dest/"receipt.sha256").read_text("ascii"):
        raise ValueError("window receipt SHA-256 mismatch")
    rec = b3.read_json(receipt)
    if (rec["identity"] != identity or rec["rows"] != expected_rows or
            type(rec["model_count"]) is not int or rec["model_count"] < 0 or
            rec["oof_sha256"] != base.file_sha(dest/"oof.parquet") or
            rec["perturb_sha256"] != base.file_sha(dest/"metrics.json")):
        raise ValueError("window checkpoint identity or SHA-256 mismatch")
    return rec


def execute(job):
    exp,lane,cfg,ident,path,outdir,resume,quote_path = job
    name = f"{lane}_{exp}"
    out,receipt,per = [outdir/(name+suffix) for suffix in (".parquet",".receipt.json","_perturb.json")]
    try:
        need_quote = ident["eval_perturb"] or exp.startswith(("B03_","B04_","C08_odds"))
        f, plan = _track_plan(path, ident["data_sha256"], lane, json.dumps(cfg),
                              ident["maturity_evidence"]=="m008_floor_proxy_150m", ident["smoke_windows"], need_quote)
        bits = geometry(f)[2]
        if not np.all(bits & (1 << np.searchsorted(UNITS, f.unit))):
            raise ValueError("frozen unit inconsistent with signed market/side/line settlement grid")
        cols = list(cfg["tracks"][lane]["full_features"])+extra(exp)
        ident.update(windows=[k for k,_,_ in plan],feature_order_sha256=base.semantic(cols))
        winroot = outdir/(name+".windows")
        winroot.mkdir(exist_ok=True)
        if any(p.name not in ident["windows"] and not p.name.startswith(".staging-") for p in winroot.iterdir()):
            raise ValueError("stale checkpoint window plan; choose a new output directory")
        cached = {}
        for window,ti,vi in plan:
            dest = winroot/window
            if dest.exists():
                if not resume:
                    raise ValueError("existing window checkpoint; use matching --resume or a new output directory")
                cached[window] = _window_record(dest, dict(arm=ident, window=window), len(vi))
        if receipt.exists():
            if resume and out.is_file() and receipt.is_file():
                r = b3.read_json(receipt)
                if (len(cached)==len(plan) and r.get("status")=="DONE" and r.get("identity")==ident and r.get("oof_sha256")==base.file_sha(out)
                        and (base.file_sha(per) if per.is_file() else None)==r.get("perturb_sha256")
                        and per.is_file()==ident["eval_perturb"]):
                    return dict(exp_id=exp,track=lane,status="SKIPPED_REUSE",oof_file=out.name)
            raise ValueError("stale/incomplete/conflicting artifact; use matching --resume or new output directory")
        partial_final = out.exists() or per.exists()
        if partial_final and (not resume or len(cached) != len(plan) or (per.exists() and not ident["eval_perturb"])):
            raise ValueError("incomplete arm artifacts without matching window checkpoints")
        need_mkt = exp.startswith(("B03_","B04_"))
        cache_key = (ident["data_sha256"], lane, ident["quote_sidecar"]["quotes_sha256"] if ident["quote_sidecar"] else None, ident["smoke_windows"])
        disk_identity = None
        cached_calc = None
        if need_quote:
            # 只准备本次计划实际读到的行。先验和扰动均依赖同场、同决策点的配套盘口。
            if quote_path is not None:
                f = attach_quotes(f,quote_path,ident["quote_sidecar"]["quotes_sha256"],ident["clock"])
            needed = np.unique(np.concatenate([idx for _, ti, vi in plan for idx in (ti, vi)]))
            f_needed = f.loc[needed]
            idx_sha = sha256(np.ascontiguousarray(f_needed.index.to_numpy()).tobytes()).hexdigest()
            disk_identity = _prep_cache_payload(ident, lane, len(f_needed), idx_sha)
            f, cached_calc = _cached_contract_and_features(cache_key, f_needed, need_mkt, disk_identity=disk_identity)
        # 解析不读标签，仅依赖本行/同一快照配套报价，跨窗可复用；增强仍仅在训练切片内。
        enriched_all = enrich(f,exp,cached_calc) if need_mkt else f
        frames,rows,fit_count = [],[],0
        for window,ti,vi in plan:
            va = f.loc[vi]
            dest = winroot/window
            if window in cached:
                frame = pd.read_parquet(dest/"oof.parquet")
                expected = batch.meta_frame(va, window, batch.cutoff_for(window, va)).reset_index(drop=True)
                if any(not frame[c].eq(expected[c]).fillna(False).all() for c in expected):
                    raise ValueError("checkpoint candidate keys, order or metadata mismatch")
                saved_rows = b3.read_json(dest/"metrics.json")
                grid = [(window, m, d) for m in MODES for d in DELTAS] if ident["eval_perturb"] else []
                if [(r["window_id"], r["mode"], r["delta"]) for r in saved_rows] != grid:
                    raise ValueError("checkpoint perturb grid mismatch")
                # Arrow 将 timestamp[s] 提升到 ms；逐值核对后恢复原合同 dtype，避免整臂字节漂移。
                frames.append(expected.join(frame.drop(columns=expected.columns), validate="1:1"))
                rows.extend(saved_rows)
                fit_count += cached[window]["model_count"]
                print(f"{name} {window} SKIPPED_REUSE", flush=True)
                continue
            tr = f.loc[ti]
            before_fit, before_rows = fit_count, len(rows)
            enriched = enriched_all.loc[vi]
            prepared_train = enriched_all.loc[ti] if exp.startswith(("B03_","B04_")) else None
            fold_train_cache = None if exp.startswith(("C08_odds", "C08_feat")) else {}
            fitted = {}
            for seed in ident["seeds"]:
                fn,n = fit_seed(tr,exp,cols,cfg,seed,ident["model"],ident["requested_device"],prepared_train,
                                _train_cache=fold_train_cache)
                fitted[seed] = fn
                fit_count += n
            eval_ctx = _make_eval_ctx(enriched, cols)
            predictions = {s:fn(enriched, _ctx=eval_ctx) for s,fn in fitted.items()}
            scores = b3.score_frame(predictions,ident["seeds"],target(exp),va.index)
            if target(exp)=="5STATE":
                for s,p in predictions.items():
                    for j,col in enumerate(P5):
                        scores[f"{col}_seed_{s}"] = p[:,j]
            scores["legal_mask"] = _ctx_mask(va, eval_ctx)
            if set(MP)<=set(enriched):
                scores[MP] = enriched[MP]
            meta = batch.meta_frame(va,window,batch.cutoff_for(window,va))
            frames.append(meta.join(scores,validate="1:1"))
            if ident["eval_perturb"]:
                orig = np.mean(list(predictions.values()),axis=0)
                base_state = _perturb_baseline(va, orig)
                th_key = (*cache_key, window, "orig_theory")
                original_theory = _cached_orig_theory(th_key, va, disk_identity=disk_identity, window=window)
                cases = ((mode, delta, *_cached_shock(
                    (*cache_key, window, mode, delta), va, mode, delta, original_theory,
                    disk_identity=disk_identity, window=window))
                    for mode in MODES for delta in DELTAS if delta)
                metrics = {(m, d): perturb_metrics(va, changed, orig, new, _baseline=base_state)
                           for m, d, changed, new in _predict_shocks(cases, exp, cols, fitted, len(va),
                               geometry_frame=va[[*base.KEY, "kind", "is_star"]], legal_mask=eval_ctx["mv"])}
                zero = perturb_metrics(va, va, orig, orig, _baseline=base_state)
                rows.extend(dict(window_id=window, mode=m, delta=d, **(metrics[m,d] if d else zero))
                            for m in MODES for d in DELTAS)
            _save_window(dest, dict(arm=ident, window=window), frames[-1], rows[before_rows:], fit_count-before_fit)
            print(f"{name} {window} n={len(va)}",flush=True)
        oof = pd.concat(frames,ignore_index=True)
        if oof.match_id.dtype != np.dtype("int64") or oof.duplicated(b3.ROW_KEY).any():
            raise ValueError("invalid OOF identity")
        with TemporaryDirectory(dir=outdir) as tmp:
            tmp = Path(tmp)
            oof.to_parquet(tmp/out.name,index=False)
            uninv_oof = sum(_uninvertible_handicap_count(f.loc[vi]) for _, _, vi in plan) if need_quote else 0
            cov_oof = float((len(oof) - uninv_oof) / len(oof)) if len(oof) else 1.0
            report = dict(status="DONE",exp_id=exp,track=lane,target_type=target(exp),identity=ident,rows=len(oof),
                          feature_count=len(cols),model_count=fit_count,oof_file=out.name,oof_sha256=base.file_sha(tmp/out.name),
                          missing_total_handicap_rows=uninv_oof,
                          missing_total_skip_reason="missing_same_fixture_total_for_handicap" if uninv_oof else None,
                          perturb_theoretical_coverage=cov_oof if ident["eval_perturb"] else None,
                          missing_prior_fallback_rows=(uninv_oof if exp.startswith(("B04_A", "B04_B")) else 0))
            if ident["eval_perturb"]:
                batch.save_json(tmp/per.name,dict(track=lane,exp_id=exp,scope="offline_window_top25",
                    score="ev_unit" if target(exp)=="5STATE" else "prob_unb",water_gate=.76,
                    recomputed_features=["hk_odds","opp_hk_odds","eff_line","water_edge_eff","mkt_water_skew",
                                         *([*B,*C,*D] if exp.startswith(("B03_","B04_")) else [])],
                    held_fixed_features=[c for c in cols if c not in ({"water_edge_eff","mkt_water_skew"}|set(B+C+D))],
                    empirical_tick_distribution=False, probability_change_measure="absolute per-row per-state (UNB for binary)",
                    missing_total_handicap_rows=uninv_oof,
                    missing_total_skip_reason="missing_same_fixture_total_for_handicap" if uninv_oof else None,
                    perturb_theoretical_coverage=cov_oof,
                    assumptions="Local-market intervention. Companion total, cross-market and historical features held fixed. Uniform simulated noise, not real ticks. Source ledger includes theoretical prices. Handicap rows without same-fixture companion total keep NaN theory features and 0.0 theoretical fair_line shift (explicitly counted in missing_total_handicap_rows).",
                    oof_sha256=report["oof_sha256"],rows=rows))
                report["perturb_sha256"] = base.file_sha(tmp/per.name)
            batch.save_json(tmp/receipt.name,report)
            # 若上次在整臂发布中断，仅补齐已经验证、且现存残片逐字节吻合的输出。
            if partial_final and any(p.exists() and base.file_sha(p) != base.file_sha(tmp/p.name) for p in (out, per)):
                raise ValueError("partial arm artifact SHA-256 mismatch")
            for target_path in ([out,per,receipt] if ident["eval_perturb"] else [out,receipt]):
                (tmp/target_path.name).replace(target_path)
        return report
    except Exception as err:
        return dict(status="BLOCKED" if str(err).startswith("BLOCKED:") else "FAILED",track=lane,exp_id=exp,
                    error=f"{type(err).__name__}: {err}")


def load_clean_manifest(clean_manifest, lane, lane_config):
    """绑定指定轨的冻结原包与清洗包，并核验清洗包的实际字节。"""
    mp = Path(clean_manifest)
    raw = mp.read_bytes()
    manifest = json.loads(raw.decode("utf-8-sig"))
    frozen_file = lane_config["data_file"]
    frozen_sha = lane_config["data_sha256"]
    orig_key = f"output/v4/kaggle_research_pack/{frozen_file}"
    originals = [digest for key, digest in manifest.get("original_sha256", {}).items()
                 if key.replace("\\", "/") == orig_key]
    if originals != [frozen_sha]:
        raise ValueError(f"{lane}: clean manifest original_sha256 does not match frozen lane")
    track_meta = manifest.get("tracks", {}).get(lane)
    clean_file = f"{Path(frozen_file).stem}_clean.parquet"
    if not isinstance(track_meta, dict) or track_meta.get("file") != clean_file:
        raise ValueError(f"{lane}: clean manifest track file does not match lane")
    path = mp.parent / clean_file
    clean_sha = base.file_sha(path)
    if clean_sha != track_meta.get("sha256"):
        raise ValueError(f"{lane}: clean input SHA-256 mismatch")
    return path, {
        "lane": lane,
        "original_sha256": frozen_sha,
        "clean_sha256": clean_sha,
        "manifest_sha256": sha256(raw).hexdigest(),
        "clean_file": clean_file,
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
        if clean_manifest is not None:
            path, clean_meta = load_clean_manifest(clean_manifest, lane, lc)
            if path.parent.resolve() != Path(data_dir).resolve():
                raise ValueError(f"{lane}: --data-dir must contain the clean manifest and its Parquet")
            sha = clean_meta["clean_sha256"]
        else:
            clean_meta = None
            path = Path(data_dir) / lc["data_file"]
            sha = base.file_sha(path)
            if sha != lc["data_sha256"]:
                raise ValueError(f"{lane}: frozen input SHA-256 mismatch")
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

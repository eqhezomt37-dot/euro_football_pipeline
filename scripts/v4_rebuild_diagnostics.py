"""V4 七季底表：来源富集、同场竞争、约束排序及独立对照臂（历史研究入口）。"""
from __future__ import annotations

import argparse
from multiprocessing import get_context
from importlib.metadata import version
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

_saved_omp = os.environ.get("OMP_NUM_THREADS")
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from products.settlement import settlement_pnl
from scripts import v4_t20_card_window_and_51f as base
from scripts import v4_51f_cardsmooth_and_gate_31w as gate
from scripts import v4_clean_rebuild_6w as clean
from scripts.v4_rebuild_sale_eligibility import prepare_sale_pool

from scripts import kaggle_m3_batch4_runner as b4, kaggle_m3_batch3_runner as b3
from scripts import kaggle_m3_six_cell_map as tree_config
from scripts import v4_live_dual_devonly as dual, v4_cards_decomp as cd
from scripts import v4_push65_guard as guard, v4_cards_stress_2627 as stress_cards
from scripts import v4_live_policy_deepdive as deep, v4_live_policy_tighten as policy
from scripts import v4_true_t20_eval as report, v4_recipes as recipes
from products.policy import _FIVE_P
from scripts.v4_recipes import V4_DIAGNOSTICS, MARKET_X, MARKETS, KEY, BASEGATE
if _saved_omp is None:
    os.environ.pop("OMP_NUM_THREADS", None)
else:
    os.environ["OMP_NUM_THREADS"] = _saved_omp

P = list(_FIVE_P)
UNIT = np.array([-1., -.5, 0., .5, 1.])
ARMS = tuple(V4_DIAGNOSTICS)
STRICT = "v4_t20_replay_v3_strict7"
PROXY = "v4_t20_replay_v3_titan_backfill"
WEIGHTS = tuple(V4_DIAGNOSTICS["W_crown_weight"]["weights"])
FLOORS = (.06, .08, .10)
CAPS = (11, 8, 6)
SIX = tuple(base.SIX)
ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("V4_RESEARCH_ROOT", "D:/euro_football_pipeline")) / "artifacts"
ST = {}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def truth(s):
    # 不允许字符串 "False" 被 Python 当真值，或把缺失来源当作普通报价。
    a = s.astype("string").str.lower()
    require(a.isin(("0", "1", "true", "false")).all(), "来源/资格标记缺失或非法")
    return a.isin(("1", "true"))


def crown(f):
    require(f.quote_bookmaker.notna().all(), "缺源")
    return f.quote_bookmaker.eq("Titan_Crown") | truth(f.has_crown_parent)


def probs(f):
    p = f[P].to_numpy(np.float64)
    require(np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, rtol=0, atol=1e-12),
            "非法五态概率")
    if "legal_mask" in f:
        legal = (f.legal_mask.to_numpy(np.int64)[:, None] & (1 << np.arange(5))) != 0
        require(not np.any(p[~legal]), "非法格点质量")
    return p


def scores(f):
    require(f.match_id.dtype == np.int64 and not f.duplicated(KEY).any(), "比赛 ID/强键错误")
    p = probs(f)
    return f.assign(ev_unit=p @ UNIT, p_nb=p[:, 2:].sum(1))


def rank(f, col):
    return f.sort_values([col] + KEY, ascending=[False] + [True]*len(KEY), kind="stable")


def top_decile(f):
    return rank(f, "ev_unit").head(int(np.ceil(.1 * len(f))))


def measure(f):
    require(f.unit.isin(UNIT).all() and np.isfinite(f.hk_odds).all() and f.hk_odds.gt(0).all(), "结算或原报价缺失")
    w = settlement_pnl(f.unit, f.hk_odds)
    return dict(rows=len(f), fixtures=int(f.match_id.nunique()), unbeaten=float(f.unit.ge(0).mean()) if len(f) else None,
                pure_u=float(f.unit.sum()), water_w=float(w.sum()), roi=float(w.mean()) if len(f) else None)


def _selected(pool, selected):
    require(not selected.duplicated(KEY).any() and not selected.match_id.duplicated().any(), "正式单重复")
    got = pool.merge(selected[KEY], on=KEY, how="inner", validate="one_to_one")
    require(len(got) == len(selected), "入选记录不在同一母池")
    # 同强键的旧报价/不同时钟不能悄悄复用；正式单若附带这些字段，逐项核对。
    for c in ("decision_at","quote_time","hk_odds","unit"):
        if c in selected and c in pool:
            chk=got[KEY+[c]].merge(selected[KEY+[c]],on=KEY,suffixes=("_pool","_sel"),validate="one_to_one")
            a,b=chk[c+"_pool"],chk[c+"_sel"]
            require((a.eq(b)|(a.isna()&b.isna())).all(),"正式单与母池的时钟/报价/标签不一致："+c)
    return got


def audit_crown_tail(pred_df, selected_df):
    """并集不双计；删已选单是会计分解，不声称重新入池、补位或因果增益。"""
    f = scores(pred_df)
    s = _selected(f, selected_df)
    layers = []
    for layer, z in (("all_rows", f), ("top10_rows", top_decile(f)), ("selected", s)):
        direct = z.quote_bookmaker.eq("Titan_Crown")
        parent = truth(z.has_crown_parent)
        both = direct | parent
        layers.append(dict(layer=layer, rows=len(z), direct=int(direct.sum()), with_parent=int(parent.sum()),
                           direct_or_parent=int(both.sum()), share=float(both.mean()) if len(z) else None))
    comp = []
    for market in ("all", *MARKETS):
        z = s if market == "all" else s[s.mcat.eq(market)]
        before, after = measure(z), measure(z[~crown(z)])
        delta = {k: after[k]-before[k] if before[k] is not None and after[k] is not None else None for k in before}
        comp.append(dict(market=market, before=before, excluding=after, delta=delta))
    sources=[]
    for (origin,maker,parent),v in s.groupby(["price_origin","quote_bookmaker","has_crown_parent"],dropna=False,sort=True):
        sources.append(dict(origin=origin,bookmaker=maker,crown_parent=bool(truth(pd.Series([parent])).iloc[0]),**measure(v)))
    return dict(layers=layers, selected_by_source=sources, selected_deletion_only=comp)


def diagnose_cross_market_competition(pred_df, selected_df=None):
    """分位只描述当前 OOF，不把事后分位拿来选单；同分用合约强键确定性破平。"""
    f = scores(pred_df)
    def layers(pool):
        q=rank(pool,"ev_unit").copy()
        q["order"]=q.groupby("match_id",sort=False).cumcount()+1
        rows=[];by_market=[]
        for i in (1,2,3):
            stage=q[q.order.eq(i)]
            rows.append(dict(rank=i,**measure(stage)))
            for market in MARKETS:
                part=stage[stage.mcat.eq(market)]
                by_market.append(dict(rank=i,market=market,share=len(part)/len(stage) if len(stage) else None,
                                      **measure(part)))
        return q,dict(rows=len(q),fixtures=int(q.match_id.nunique()),ranks=rows,by_market=by_market)
    q,all_pool=layers(f)
    # 重排而非删除全池已排出的前三名；缺裁判/低水的预测可以解释全池，但不能挤占可售竞争位。
    _,saleable=layers(f.loc[truth(f.eligible)&f.hk_odds.ge(recipes.POLICY["hk_min"])])
    if selected_df is None:
        require("is_selected" in f, "正式入选层需要真实选择或显式 is_selected，不能默认为空")
        selected_df = f[truth(f.is_selected)]
    s = _selected(f, selected_df)
    cal = []
    for market in MARKETS:
        x = f.loc[f.mcat.eq(market)]
        for layer, z in (("within_market_top10_rows", top_decile(x)), ("selected", s[s.mcat.eq(market)])):
            m = measure(z); pred = float(z.p_nb.mean()) if len(z) else None
            cal.append(dict(market=market, layer=layer, **m, predicted_unbeaten=pred,
                            predicted_minus_actual=None if pred is None else pred - m["unbeaten"]))
    best = q[q.order.eq(1)].set_index("match_id", drop=False)
    second = q[q.order.eq(2)].set_index("match_id")
    best = best.loc[best.index.isin(second.index)].copy()
    gap = best.ev_unit - second.ev_unit.reindex(best.index)
    cuts = gap.quantile([1/3, 2/3]).to_numpy() if len(gap) else [np.nan, np.nan]
    bins = np.where(gap.le(cuts[0]), "low", np.where(gap.le(cuts[1]), "mid", "high"))
    return dict(ranks=all_pool["ranks"], all_predictions=all_pool, saleable=saleable, calibration=cal, gap_thresholds=[float(x) if np.isfinite(x) else None for x in cuts],
                gap_slices=[dict(bin=b, **measure(best[bins == b])) for b in ("low","mid","high")])


def _constrained(pred_df, e_min, weekly_target, ranking):
    """每周为因果上限而非收入保证；同波可见候选内按不败概率排，不看本周以后的机会。"""
    require(e_min in FLOORS and weekly_target in CAPS, "未注册的约束")
    f = scores(pred_df)
    require(isinstance(f.decision_at.dtype, pd.DatetimeTZDtype) and f.decision_at.notna().all(),
            "缺少可排序的 UTC 决策时点")
    require(f.groupby("match_id").decision_at.nunique().eq(1).all(), "同场混用多个决策钟")
    f = f.loc[truth(f.eligible) & f.ev_unit.ge(e_min) & f.hk_odds.ge(recipes.POLICY["hk_min"])]
    by=["p_nb","ev_unit"] if ranking=="p_nb" else ["ev_unit","p_nb"]
    f = f.sort_values(["decision_at",*by,*KEY], ascending=[True,False,False]+[True]*len(KEY), kind="stable").drop_duplicates("match_id")
    # 以权威销售日而非 UTC 零点定义一周。未来一单不能挤掉已选场次。
    day = pd.to_datetime(f.sales_day, errors="raise")
    require(not day.isna().any(), "销售日缺失")
    wk = day.dt.to_period("W-SUN")
    return f.loc[f.groupby(wk,sort=False).cumcount().lt(weekly_target)].copy()


def select_constrained_pnb(pred_df, e_min=.06, weekly_target=11):
    return _constrained(pred_df, e_min, weekly_target, "p_nb")


def training_weights(f, weight, normalize):
    require(weight in WEIGHTS and f.price_origin.isin(("observed","model_derived")).all(), "来源或权重非法")
    is_crown = crown(f).to_numpy()
    w = np.where(is_crown, weight, 1.).astype(np.float64)
    derived = f.price_origin.eq("model_derived")
    if normalize:
        # 同场同一父来源的全部派生行（含双侧）合计一份；原生行原权重不变。
        parent = truth(f.has_crown_parent)
        denom = f.loc[derived].groupby(["match_id",parent[derived]],sort=False).match_id.transform("size")
        w[derived.to_numpy()] /= denom.to_numpy()
    return w


def market_features(f):
    # 显式白名单；盘型来源及双方方向作为固定 one-hot，不学习验证集类别字典。
    x = f[list(MARKET_X)].astype(np.float64).copy()
    for col, values in recipes.ONE_HOT:
        require(f[col].isin(values).all(), "未知市场结构："+col)
        for val in values:
            x[col+"_"+val] = f[col].eq(val).astype(np.float64)
    return x


def validate_source(rec, role, ledger, smoke):
    require(rec["role"] == role and not rec["probe"] and rec["science_fits"] == 0 and rec["market_count"] == 20
            and rec["feature_missing_contract"] == recipes.COMMON["missing"] and rec["features"] == base.features(), "底表/缺失合同错误")
    if smoke and rec["schema"] == PROXY and rec.get("clock_provenance_version") != 2:
        require(ledger == "proxy", "旧表仅允许显式代理 smoke，不可冒充严格表")
        return "legacy_proxy_smoke"
    require(rec["schema"] == (STRICT if ledger=="strict" else PROXY)
            and rec.get("clock_provenance_version") == 2, "BLOCKED：仅接收新一代已纠正价格与来源的严格/代理分账；旧表不能正式拟合")
    return ledger


def load_role(source, role, ledger, smoke):
    import pyarrow.parquet as pq
    path = Path(source)/role/"rows.parquet"
    rec = json.loads(path.with_name("receipt.json").read_bytes())
    mode = validate_source(rec, role, ledger, smoke)
    if not smoke:clean.validate_builder(rec,role)
    require(base.sha(path) == rec["files"]["rows.parquet"], "底表 SHA 不符")
    fields = list(dict.fromkeys(recipes.META + recipes.PROVENANCE_COLS + base.features() + list(MARKET_X) +
        ["season_round","pair_id","bookmaker","side","snapshot_id","legal_mask","_decision","_ready",
         "_when","has_live_xi_mask","confirmed_xi_at_cutoff"]))
    names = pq.ParquetFile(path).schema.names
    f = pd.read_parquet(path, columns=[c for c in fields if c in names])
    require(len(f)==rec["rows"] and f.match_id.dtype==np.int64 and f.match_id.gt(0).all()
            and set(f.season)==({"2026-27"} if role=="stress" else {"2019-20","2020-21","2021-22",*base.COHORT}), "季别或行身份错误")
    require(f._decision.eq(f.decision_at).all() and f._ready.eq(f.label_available_at).all()
            and f.decision_at.eq(f.kickoff_utc-pd.Timedelta(minutes=20)).all()
            and f._ready.ge(f.kickoff_utc+pd.Timedelta(minutes=150)).all(), "决策/成熟时钟错误")
    if mode != "legacy_proxy_smoke":
        affected = truth(f.has_titan_close_parent)
        if mode == "strict":
            require(not (truth(f.fixture_uses_close_proxy)|affected|crown(f)|f.quote_price_kind.eq("titan_close_backfill")|
                         f.quote_bookmaker.astype(str).str.startswith("Titan_")).any()
                    and f.quote_time.notna().all() and f.quote_time.le(f.decision_at).all(), "严格账混入代理或未来报价")
        else:
            require(f.loc[affected,"quote_time"].isna().all() and not ((crown(f)|f.quote_price_kind.eq("titan_close_backfill")) & ~affected).any(),
                    "收盘代理伪装为真实报价时间或丢失父盘标记")
    if smoke:
        games=f[["match_id","kickoff_utc"]].drop_duplicates().sort_values(["kickoff_utc","match_id"])
        ids=games.groupby(games.kickoff_utc.dt.strftime("%Y-%m")).head(4).match_id
        f=f[f.match_id.isin(ids)].copy()
    f=base.eligible(f).reset_index(drop=True)
    # 全市场同场配对计算理论先验，再分别切训练头；单市场训练不自行猜另一个盘口。
    f=b4.enrich(b4.contract_quotes(f),recipes.THEORY)
    if mode=="legacy_proxy_smoke" and "fixture_uses_close_proxy" not in f:
        f["fixture_uses_close_proxy"]=pd.NA  # 旧烟测未知，纯真盘护栏不得默认放行。
    f=prepare_sale_pool(f)
    return f, rec

def valid_window(f, win):
    if win == "freeze":
        require(f.season.eq("2026-27").all(), "冻结集混季")
        return base.END, f
    require(win in SIX, "窗口不是共同六窗")
    z = f[f.season.eq(win[:7]) & f.kickoff_utc.dt.strftime("%Y-%m").eq(win[-7:])]
    require(len(z)>0 and z.kickoff_utc.lt(base.END).all(), "开发验证窗缺失")
    return min(pd.Timestamp(win[-7:]+"-01",tz="UTC"),z.decision_at.min()), z


def split_rows(dev, bound, months, sectors):
    require(dev.season.ne("2026-27").all() and dev.kickoff_utc.lt(base.END).all(), "禁止使用压力季训练")
    f = dev[dev._ready.between(bound-pd.DateOffset(months=months),bound,inclusive="both")
            & dev._decision.lt(bound) & dev.mcat.isin(sectors)]
    require(len(f)>0, "成熟训练数据不足")
    return f


def identity(arm, weight, normalize, win, rec, ledger, smoke):
    return dict(version=2,arm=arm,crown_weight=weight,normalize_derived=normalize,window=win,ledger=ledger,
                heads=[list(x) for x in config_arm(arm)],recipe=V4_DIAGNOSTICS[arm],
                priors=V4_DIAGNOSTICS[arm]["priors"],
                source=rec["files"]["rows.parquet"],source_schema=rec["schema"],smoke=smoke,
                seeds=[42] if smoke else list(V4_DIAGNOSTICS[arm]["seeds"]),config=cd.CFG_SHA,
                code={Path(p).name:dual.code_sha(p) for p in (__file__,clean.__file__,base.__file__,dual.__file__,recipes.__file__,gate.__file__,
                      b4.__file__,tree_config.__file__,b3.__file__,stress_cards.__file__,guard.__file__,deep.__file__,policy.__file__,cd.__file__,report.__file__,
                      ROOT/"scripts/v4_rebuild_sale_eligibility.py",ROOT/"verification/live_cutover.py",
                      ROOT/"products/policy.py",ROOT/"products/settlement.py",ROOT/"infrastructure/settlement_leaves.py")})


def config_arm(arm):
    # R0与M1a使用相同的三市场拆头和年月，唯一差异是特征；M1a/M1在同配方、同来源下只比较历史长度。
    require(arm in ARMS,"未知实验臂")
    return tuple((markets[0],months) for markets,months in V4_DIAGNOSTICS[arm]["heads"])


def worker(source, ledger, smoke, threads, device):
    global ST
    dev, rec = load_role(source, "dev", ledger, smoke)
    cfg = tree_config.load_config(ROOT/"configs/research_base_v1.yaml")
    require(tree_config.semantic(cfg)==cd.CFG_SHA, "冻结树配方已变")
    ST = dict(dev=dev,receipt=rec,source=source,ledger=ledger,smoke=smoke,threads=threads,
              device=base.resolve_xgb_device(device),cfg=cfg)


def train_predict(tr, va, arm, weight, normalize, progress, asset_dir):
    import lightgbm as lgb
    import xgboost as xgb
    spec=V4_DIAGNOSTICS[arm]
    threads=ST["threads"];seeds=(42,) if ST["smoke"] else spec["seeds"]
    cols=spec["features"]
    recipes.check_train_features(cols)
    priors=spec["priors"]
    require(len(recipes.FEATURES_51)==51,"冻结 51F 清单不符")
    xx = market_features if arm==ARMS[0] else lambda f:f[cols].astype(np.float64)
    xt,xv=xx(tr),xx(va)
    recipes.check_train_features(xt.columns)
    mask=b4.geometry(tr)[2];vm=b4.geometry(va)[2]
    y = np.searchsorted(UNIT,tr.unit.to_numpy())
    require(np.isin(tr.unit,UNIT).all() and ((mask & (1<<y))>0).all(), "训练标签非法")
    w=training_weights(tr,weight,normalize) if arm==ARMS[2] else np.ones(len(tr))
    # 权重为零的行完全移除，避免仍参与直方图切点，且不改验证集/统计权重。
    ok=w>0;require(ok.any(),"权重后无训练样本")
    pos=np.flatnonzero(ok);xt,y,w=xt.iloc[pos],y[ok],w[ok]
    kept,mask=tr.iloc[pos],mask[ok]
    hist=clean.history_table(y,mask,w)
    mv=clean.prior(priors["lightgbm"],va,vm,hist)
    train_l=lgb.Dataset(xt,label=y,weight=w,init_score=clean.prior(priors["lightgbm"],kept,mask,hist),free_raw_data=False)
    train_x=xgb.DMatrix(xt,label=y,weight=w,base_margin=clean.prior(priors["xgboost"],kept,mask,hist),nthread=threads)
    valid_x=xgb.DMatrix(xv,base_margin=clean.prior(priors["xgboost"],va,vm,hist),nthread=threads)
    accum=np.zeros((len(va),5)); physical=0
    for family in ("lightgbm","xgboost"):
        par=dict(ST["cfg"]["models"][family]); rounds=par.pop("n_estimators")
        for i,seed in enumerate(seeds):
            if family=="lightgbm":
                par.update(seed=seed,num_threads=threads,objective="multiclass",num_class=5,verbosity=-1,force_col_wise=True)
                model=lgb.train(par,train_l,num_boost_round=2 if ST["smoke"] else rounds)
                raw=model.predict(xv,raw_score=True,num_threads=threads)+mv
                model.save_model(str(asset_dir/f"lgb-{seed}.txt"))
            else:
                par.update(seed=seed,nthread=threads,objective="multi:softprob",num_class=5,device=ST["device"],tree_method="hist")
                model=xgb.train(par,train_x,num_boost_round=2 if ST["smoke"] else rounds)
                raw=model.predict(valid_x,output_margin=True)
                model.save_model(asset_dir/f"xgb-{seed}.ubj")
            accum+=b4._restrict(softmax(np.asarray(raw,dtype=np.float64),axis=1),vm);physical+=1
            progress(("LGBM" if family=="lightgbm" else "XGB")+f"第{i+1}/{len(seeds)}轮完")
    p=accum/physical
    require(np.isfinite(p).all() and np.allclose(p.sum(1),1,rtol=0,atol=1e-12),"推理概率错误")
    # 经验先验是权重之外必需的推理资产，随分片验签，不能用验证集重新估计。
    return p, dict(cols=list(xt.columns),priors=priors,hist=hist,
                   fits=physical,train_rows=len(tr),positive_weight_rows=int(ok.sum()),
                   crown_rows=int(crown(tr).sum()),effective_weight=float(w.sum()),train_seasons=sorted(tr.season.unique()),
                   latest_mature=tr._ready.max().isoformat())


def configs(arms, weights, normalize):
    return [(a,w,n) for a in arms for w in (weights if a==ARMS[2] else (1.,))
            for n in ((False,True) if normalize and a==ARMS[2] else (False,))]


def tag(spec):
    a,w,n=spec
    return a+(f"_w{w:g}_dn{int(n)}" if a==ARMS[2] else "")


def signed_cell(dest, expected):
    rec=json.loads((dest/"receipt.json").read_bytes())
    require(rec["identity"]==expected and all((dest/k).is_file() and base.sha(dest/k)==v for k,v in rec["files"].items()),
            "分片身份/内容不匹配，禁止混用："+str(dest))
    return rec


def _write(path, data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding="utf-8-sig")


def packet_meta(z):
    # 旧烟测允许缺可选来源列，正式选单依赖的字段仍须存在。
    required=deep._input_fields(z)+KEY+["mcat","season","unit","pnl_w","hit","unbeaten",
        "sales_day","quote_bookmaker","has_crown_parent","quote_price_kind","fixture_uses_close_proxy",
        "referee_valid","pure_unit","team_played_min"]
    meta=list(dict.fromkeys(required+[c for c in recipes.PROVENANCE_COLS if c in z]))
    return z[meta].reset_index(drop=True).copy()


def fit_cell(out, win, spec):
    import psutil
    t=time.monotonic(); arm,w,norm=spec; dev=ST["dev"];smoke=ST["smoke"]
    ident=identity(*spec,win,ST["receipt"],ST["ledger"],smoke)
    eval_pool=dev
    if win=="freeze":
        if "stress" not in ST:
            ST["stress"],ST["pressure"]=load_role(ST["source"],"stress",ST["ledger"],smoke)
        eval_pool=ST["stress"];ident["pressure"]=ST["pressure"]["files"]["rows.parquet"]
    dest=Path(out)/tag(spec)/win
    if dest.exists():
        return signed_cell(dest,ident)
    # 只要减权臂在严格账里没有皇冠就不浪费拟合；不伪造为模型间无差异的证据。
    if arm==ARMS[2] and w!=1 and not crown(dev).any():
        raise ValueError("NOT_IDENTIFIABLE：开发账没有皇冠，跳过重复权重拟合。请改用有明确时钟标签的代理账。")
    end,va=valid_window(eval_pool,win);hstart=end-pd.Timedelta(days=61)
    warm=dev[dev.decision_at.ge(hstart)&dev.decision_at.lt(end)]
    require(not warm.empty,"缺独立前置历史，不能冒充现役策略对照")
    parts=(("history",hstart,warm),("evaluation",end,va))
    dest.parent.mkdir(parents=True,exist_ok=True)
    num=0; total=2*3*2*(1 if smoke else len(recipes.SEEDS));fs=[];folds=[]
    def progress(label):
        nonlocal num
        num+=1; eta=(time.monotonic()-t)*(total-num)/num
        short=win[2:7]+"/"+win[-2:] if win!="freeze" else "26-27/冻"
        print(f"[{time.strftime('%H:%M:%S')}] [{num}/{total}] {short} · {label} | 预计剩余 {eta:.0f}s",flush=True)
    with TemporaryDirectory(dir=dest.parent,prefix=".tmp-") as td, threadpool_limits(limits=1,user_api="blas"), threadpool_limits(limits=ST["threads"],user_api="openmp"):
        stage=Path(td)/"sealed";stage.mkdir()
        for part,cutoff,z in parts:
            pri=np.full((len(z),5),np.nan)
            for sector,months in config_arm(arm):
                mask=z.mcat.eq(sector).to_numpy();tr=split_rows(dev,cutoff,months,(sector,))
                require(not set(tr.match_id)&set(z.match_id) and mask.any(),"验证泄漏或市场空池")
                if arm==ARMS[2] and w!=1 and not crown(tr).any() and sector=="corner" and not smoke:
                    raise ValueError("NOT_IDENTIFIABLE：本窗角球训练无皇冠样本，权重无法辨识。")
                folder=stage/(part+"_"+sector);folder.mkdir()
                pri[mask],proof=train_predict(tr,z.iloc[np.flatnonzero(mask)],arm,w,norm,progress,folder)
                folds.append(dict(part=part,market=sector,months=months,cutoff=cutoff.isoformat(),**proof))
            pkt=packet_meta(z)
            pkt[P]=pri;probs(pkt);pkt["partition"]=part;pkt["window_id"]=win;fs.append(pkt)
        path=stage/"predictions.parquet";pd.concat(fs,ignore_index=True).to_parquet(path,index=False)
        require(num==total,"物理拟合计数不符")
        info=psutil.Process().memory_info()
        rec=dict(identity=ident,folds=folds,fits=num,phase="smoke" if smoke else "formal",seconds=round(time.monotonic()-t,2),
                 peak_rss_mib=round(getattr(info,"peak_wset",info.rss)/2**20), device=ST["device"],
                 training_on_pressure=False, illegal_mass=0, eval_rows=len(va),warm_rows=len(warm),
                 files={p.relative_to(stage).as_posix():base.sha(p) for p in sorted(stage.rglob("*")) if p.is_file()},
                 audit_env={k:version(k) for k in ("numpy","pandas","lightgbm","xgboost","pyarrow")})
        _write(stage/"receipt.json",rec); stage.rename(dest)
    return rec


def replay(packet,scope="all"):
    z=packet.reset_index(drop=True)
    mir=gate.replay_frame(z,probs(z))
    z[P]=mir[P].to_numpy(); z=scores(z)
    # 镜像后按原包的整场来源独立建真实报价池，不能把代理原生行当成真 tick。
    if scope=="observed_only":
        keep=clean.is_true_observed(z);mir=mir.loc[keep];z=z.loc[keep]
    selected=gate.pick_gates(mir,[BASEGATE])[BASEGATE] if len(mir) else []
    return z,z.loc[selected].copy()


def results(out, specs, wins, source, ledger, smoke, with_grid=False):
    # 交付包含全部分片哈希；非同源样本、烟测、压力和开发绝不叠加。
    rec0=json.loads((source/"dev/receipt.json").read_bytes())
    validate_source(rec0,"dev",ledger,smoke)
    if not smoke:clean.validate_builder(rec0,"dev")
    diagnostics=[]; all15=[]; observed=[]; pressure=[]; files={}; summary=[]; picked=[]
    grid_all=[];grid_obs=[];grid_start=time.monotonic();n_grid=len(specs)*len(wins)
    if with_grid:clean.grid_progress("启动",0,n_grid,grid_start)
    for spec in specs:
        grid={}
        refs={sc:{} for sc in ("all","observed_only")};days={sc:[] for sc in refs}
        for win in wins:
            path=out/tag(spec)/win;ident=identity(*spec,win,rec0,ledger,smoke)
            if win=="freeze":
                rec_s=json.loads((source/"stress/receipt.json").read_bytes())
                validate_source(rec_s,"stress",ledger,smoke)
                if not smoke:clean.validate_builder(rec_s,"stress")
                ident["pressure"]=rec_s["files"]["rows.parquet"]
            signed_cell(path,ident); files[tag(spec)+"/"+win]=base.sha(path/"receipt.json")
            packet=pd.read_parquet(path/"predictions.parquet")
            if with_grid:
                clean.collect_grid(packet,probs(packet),grid)
                clean.grid_progress(f"{win} · {tag(spec)}",len(files),n_grid,grid_start)
            # 互补双边先投影；真报价与全市场分别运行因果选择，不事后删已选手。
            for sc in refs:
                z,s=replay(packet,sc)
                ev=z[z.partition.eq("evaluation")]; s=s[s.partition.eq("evaluation")]
                require(ev.season.eq("2026-27").all() if win=="freeze" else ev.season.ne("2026-27").all(), "开发/压力混用")
                diag=dict(arm=tag(spec),window=win,pool=sc,ledger=ledger,
                          crown=audit_crown_tail(ev,s),competition=diagnose_cross_market_competition(ev,s))
                diagnostics.append(diag)
                if win!="freeze":
                    days[sc].extend(ev.sales_day.drop_duplicates().tolist())
                options={"现役期望>0.10":s}
                for e in FLOORS:
                    for cap in CAPS:
                        # 先处理历史的最后一周，保留进入验证首日时真实已占的周名额。
                        cand=select_constrained_pnb(z,e,cap)
                        options[f"不败排序·期望≥{e:g}·每周至多{cap}"]=cand[cand.partition.eq("evaluation")]
                        twin=_constrained(z,e,cap,"ev_unit")
                        options[f"同约束期望排序·期望≥{e:g}·每周至多{cap}"]=twin[twin.partition.eq("evaluation")]
                for label,picks in options.items():
                    refs[sc].setdefault(label,[]).append(picks)
                    if len(picks):
                        fields=KEY+["decision_at","hk_odds","unit","pnl_w"]
                        fields+=[c for c in recipes.PROVENANCE_COLS if c in picks and c not in KEY]
                        picked.append(picks[fields].assign(arm=tag(spec),window=win,pool=sc,strategy=label))
        for sc,opts in refs.items():
            weeks=max(1,pd.Series(pd.to_datetime(days[sc])).dt.to_period("W-SUN").nunique())
            for label,parts in opts.items():
                pooled=pd.concat(parts,ignore_index=True)
                require(not pooled.match_id.duplicated().any(),"同场被多个评价窗重复统计")
                dev=pooled[pooled.season.ne("2026-27")]; st=pooled[pooled.season.eq("2026-27")]
                st_m=measure(st)
                title=f"{tag(spec)} · {label} · {ledger}"+(" · 仅烟测" if smoke else "")
                ptxt=f"只读 {len(st)}单 / {st_m['pure_u']:+g}纯U / {st_m['water_w']:+.2f}W" if "freeze" in wins else "未运行；不得当作零"
                row=guard.row15(title,dev,weeks,ptxt)
                if sc=="all":
                    all15.append(row)
                else:
                    observed.append(dict(zip(report.OBS,[title,len(dev),row["不败率"],row["纯 unit"],row["实水 PnL"],row["实际 ROI"]])))
                pressure.append(dict(arm=tag(spec),ranking=label,pool=sc,evaluated="freeze" in wins,**st_m))
                m=policy.stats(dev)
                summary.append(dict(arm=tag(spec),ranking=label,pool=sc,weeks=weeks,picks_per_week=len(dev)/weeks,
                                    pure_dd=m["dd"],water_dd=m["wdd"],longest_losing_run=m["loss"],
                                    losing_days=m["days"],**measure(dev)))
        if grid:
            n_weeks={sc:pd.Series(pd.to_datetime(d)).dt.to_period("W-SUN").nunique() for sc,d in days.items()}
            rows=clean.grid_rows(grid,tag(spec)+" · "+ledger+(" · 仅烟测" if smoke else ""),n_weeks,"freeze" in wins)
            grid_all.extend(rows["all"]);grid_obs.extend(rows["observed_only"])
    refstatus="分片/烟测未加现役跨代参照"
    if not smoke and set(wins)==set((*SIX,"freeze")):
        # 现役只读：六窗相同但旧报价母池不同，不参加新底表机制的因果归因。
        rp=DATA/"v34_true_t20_baseline_6w_v1/formal/evaluation"
        active=ROOT/"model/registry/deployments/active.json"
        require(base.text_signed(active,"9fa28881b2d6a3cca3cf278d06808ce19d682d0039589adfcf60977c87bdc2ac"),"现役锚点变化")
        require({p.name for p in rp.parent.iterdir() if p.is_dir() and p.name not in ("freeze","evaluation")}==set(SIX),"跨代参照非同六窗")
        reference=json.loads((rp/"receipt.json").read_bytes())
        for filename,target in (("all15.csv",all15),("observed6.csv",observed)):
            p=rp/filename;require(base.sha(p)==reference["files"][filename],"现役参照 SHA 错误")
            f=pd.read_csv(p);z=f[f.iloc[:,0].str.startswith("V3.4")];require(len(z)==1,"现役参照不唯一")
            d=z.iloc[0].to_dict();d[f.columns[0]]+="〔同六窗·旧报价母池〕";target.append(d)
            if with_grid and filename=="all15.csv":grid_all.append(d)
        files["v34_anchor"]=base.sha(rp/"receipt.json");files["active"]=base.sha(active)
        refstatus="已读现役签名；仅六窗同钟参照，非同底表 A/A"
    dest=out/("evaluation_grid" if with_grid else "evaluation")
    if dest.exists():
        rec=json.loads((dest/"receipt.json").read_bytes())
        require(rec["cells"]==files and all(base.sha(dest/k)==v for k,v in rec["files"].items()), "已有不同评估；请用独立输出目录")
        return
    with TemporaryDirectory(dir=out,prefix=".diag-") as td:
        stage=Path(td)/"sealed";stage.mkdir()
        _write(stage/"diagnostics.json",diagnostics)
        if with_grid:
            for name,rows in (("grid_all15",grid_all),("grid_observed15",grid_obs)):
                pd.DataFrame(rows,columns=stress_cards.NEW).to_csv(stage/(name+".csv"),encoding="utf-8-sig",index=False)
        for name,rows in (("all15",all15),("observed6",observed),("policies",summary),("pressure",pressure)):
            pd.DataFrame(rows).to_csv(stage/(name+".csv"),encoding="utf-8-sig",index=False)
        (pd.concat(picked,ignore_index=True) if picked else pd.DataFrame(columns=list(dict.fromkeys(KEY+recipes.PROVENANCE_COLS)))).to_parquet(stage/"selected.parquet",index=False)
        _write(stage/"receipt.json",dict(cells=files,policy_grid=with_grid,ledger=ledger,smoke=smoke,source=rec0["files"]["rows.parquet"],
               recipes={a:V4_DIAGNOSTICS[a] for a,_,_ in specs},
               pressure_used_for_selection=False, weekly_target="causal weekly upper limit, not guaranteed realized count",
               reference=refstatus, source_note="provider timestamp reconstruction, not independent first-seen" if ledger=="strict" else "close proxy; no evidence of tradability at T-20",
               payoff_note="observed rows use quoted HK; derived rows use modeled HK; all-pool water is simulated, not observed execution",
               files={p.name:base.sha(p) for p in stage.iterdir()}))
        stage.rename(dest)


def _fit_job(spec):
    job,args=spec
    if not ST:
        worker(*args)  # 初始化错误也经任务异常上报，不让进程池无限重启坏 worker。
    return fit_cell(*job)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms",default=",".join(ARMS[:2]))
    ap.add_argument("--windows",default=",".join((*SIX,"freeze")))
    ap.add_argument("--source",type=Path,default=DATA/"v4_true_t20_native_strict7_v4")
    ap.add_argument("--out-root",type=Path,required=True)
    ap.add_argument("--ledger",choices=("strict","proxy"),default="strict")
    ap.add_argument("--xgb-device",choices=("auto","cuda","cpu"),default="auto")
    ap.add_argument("--workers",type=int,default=2);ap.add_argument("--threads",type=int,default=6)
    ap.add_argument("--crown-weight",default="1,0.5,0.25,0")
    ap.add_argument("--normalize-derived-weight",action="store_true")
    ap.add_argument("--smoke",action="store_true");ap.add_argument("--eval-only",action="store_true")
    ap.add_argument("--policy-grid",action="store_true",help="零拟合，基于已封存预测独立重放四门槛×五排名")
    a=ap.parse_args(argv)
    require(not a.policy_grid or a.eval_only,"--policy-grid 仅允许 --eval-only")
    def options(s,allowed):
        v=s.split(",");require(len(set(v))==len(v) and set(v)<=set(allowed),"未知或重复的臂/窗口");return v
    arms=options(a.arms,ARMS);wins=options(a.windows,(*SIX,"freeze"))
    weights=[float(x) for x in a.crown_weight.split(",")]
    require(set(weights)<=set(WEIGHTS) and len(set(weights))==len(weights) and weights,"未注册的皇冠权重")
    require(a.workers>=1 and a.threads>=1 and a.workers*a.threads<=12, "并发超出预算")
    specs=configs(arms,weights,a.normalize_derived_weight)
    if a.ledger=="strict":
        require(not any(x==ARMS[2] and w!=1 for x,w,_ in specs),"严格账无皇冠权重对照；请选择1或独立代理账")
    src=a.source.resolve(); out=a.out_root.resolve()
    protected=[(DATA/p).resolve() for p in ("v4_t20_card_window_and_51f_v1","v4_true_t20_native_v1","v4_true_t20_native_v3_7s")]
    require(out!=src and src not in out.parents and not any(out==p or p in out.parents for p in protected), "输出禁止写入来源/旧v1")
    require(base.END==pd.Timestamp("2026-07-01",tz="UTC"), "冻结日错误")
    validate_source(json.loads((src/"dev/receipt.json").read_bytes()),"dev",a.ledger,a.smoke)
    for w in wins:
        if w!="freeze":
            rp=DATA/"v4_t20_card_window_and_51f_v1/formal"/w/"receipt.json"
            sr=json.loads(rp.read_bytes());require(sr["window"]==w and not sr["smoke"] and sr["illegal_mass"]==0,"六窗参照身份不符")
    if not a.eval_only:
        out.mkdir(exist_ok=True,parents=True)
        args=(src,a.ledger,a.smoke,a.threads,a.xgb_device)
        jobs=[(out,win,spec) for spec in specs for win in wins]
        if a.workers==1:
            worker(*args)
            for j in jobs:
                fit_cell(*j)
        else:
            # Pool 的上下文在异常时 terminate 正在运行的子进程，不在失败后继续数小时训练。
            start=time.monotonic()
            with get_context("spawn").Pool(a.workers) as pool:
                for done,rec in enumerate(pool.imap_unordered(_fit_job,((job,args) for job in jobs),chunksize=1),1):
                    elapsed=time.monotonic()-start;win=rec["identity"]["window"]
                    short=win[2:7]+"/"+win[-2:] if win!="freeze" else "26-27/冻"
                    print(f"[{time.strftime('%H:%M:%S')}] [{done}/{len(jobs)}] {short} · 整个分片完成 | 预计剩余 {elapsed*(len(jobs)-done)/done:.0f}s",flush=True)
    results(out,specs,wins,src,a.ledger,a.smoke,a.policy_grid)
    print(f"已发布 {out/('evaluation_grid' if a.policy_grid else 'evaluation')}",flush=True)


if __name__=="__main__":
    main()

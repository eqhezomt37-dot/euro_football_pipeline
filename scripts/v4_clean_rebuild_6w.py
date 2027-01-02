"""七季价格输入、同六窗八臂。只生成离线证据；执行 python -m scripts.v4_clean_rebuild_6w。"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

# 仓内旧研究脚本在 import 时会写 OMP；恢复用户原值，树线程由 --threads 控制。
_saved_omp = os.environ.get("OMP_NUM_THREADS")
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
import pandas as pd
import psutil
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from scripts import v4_t20_card_window_and_51f as old
from scripts import v4_51f_cardsmooth_and_gate_31w as gates
from scripts import v4_true_t20_rebuild as builder
from scripts.v4_true_t20_rebuild import F14_SHA
from scripts.v4_rebuild_sale_eligibility import prepare_sale_pool
from prediction.feature_transforms import matrix, kind_sides, valid_card_refs
from products.settlement import settlement_pnl
from scripts import kaggle_m3_batch4_runner as b4, kaggle_m3_batch3_runner as b3
from scripts import kaggle_m3_six_cell_map as tree_config
from scripts import v4_live_dual_devonly as dual, v4_cards_decomp as cd
from scripts import v4_push65_guard as guard, v4_cards_stress_2627 as stress_cards
from scripts import v4_live_policy_deepdive as deep, v4_live_policy_tighten as policy
from scripts import v4_true_t20_eval as report, v4_recipes as recipes
from scripts import v4_phase2b_sidecar as phase2b
from products.policy import _FIVE_P, _LiveReplay, _fast_pick
from scripts.v4_recipes import V4_REBUILD_6W, WATER, DYNAMIC, DORMANT, THEORY, EMPIRICAL, KEY, BASEGATE
if _saved_omp is None:
    os.environ.pop("OMP_NUM_THREADS", None)
else:
    os.environ["OMP_NUM_THREADS"] = _saved_omp

need, sha = old.need, old.sha
P, U = list(_FIVE_P), np.array([-1., -.5, 0., .5, 1.])

ARMS = tuple(V4_REBUILD_6W)  # 历史默认八臂；新增消融必须显式 opt-in。
V4_REBUILD_6W = {**V4_REBUILD_6W, **recipes.EXTRA_REBUILD}
SHOCK = {ARMS[i] for i in (0, 1, 2, 5, 6)} | {
    *recipes.SLIM39_ARMS, "Slim38F", "Slim38F_dyn3", "Slim38F_D1_bin05", "Slim38F_D2_zero_water", "M1a_split3_48m",
}
SIX = tuple(old.SIX)
FREEZE = old.END
STRICT, PROXY = "v4_t20_replay_v3_strict7", "v4_t20_replay_v3_titan_backfill"
ROOT = Path(__file__).resolve().parents[1]
MAIN = Path(os.environ.get("V4_RESEARCH_ROOT", "D:/euro_football_pipeline"))
DATA = MAIN/"artifacts"
DEV_SEASONS = frozenset(("2019-20", "2020-21", "2021-22", *old.COHORT))
STATE = {}
SCEN = {"base":0.,"plus":.03,"minus":-.03}
SECTORS = recipes.MARKETS
LIVE = list(old.features())
META = recipes.PACKET_META
LOAD_ROLE_COLS = tuple(dict.fromkeys(
    META + LIVE + list(DORMANT + DYNAMIC) + list(recipes.MARKET_X)
    + ["season_round", "market", "eff_line", "opp_hk_odds", "side", "bookmaker", "_when", "feature_missing_contract"]
))


def source_rows_sha(rec):
    """云端瘦身表用 slim_from_rows_sha256 对齐本地原表身份，原表直接取 rows.parquet 哈希。"""
    raw = rec.get("slim_from_rows_sha256")
    if raw is not None:
        need(isinstance(raw, str) and len(raw) == 64 and all(c in "0123456789abcdef" for c in raw.lower()),
             "瘦身溯源签名 slim_from_rows_sha256 非法")
        return raw
    return rec["files"]["rows.parquet"]


def now():
    return time.strftime("%H:%M:%S")

def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=str),encoding="utf-8")

def parse_subset(text,allowed,label="窗口/臂"):
    names=text.split(",")
    need(names and len(names)==len(set(names)) and set(names)<=set(allowed), "未知或重复"+label+": "+text)
    return names

def parse_windows(text, source):
    """Resolve the authoritative 31-month calendar; never silently discard an eligible August."""
    names = text.split(",")
    named=parse_subset(text,(*dual.WINDOWS,"freeze","all31"),"窗口")
    august=[w for w in dual.WINDOWS if w.endswith("-08")]
    if "all31" not in named and not set(named).intersection(august):
        return named
    need(len(dual.WINDOWS)==31 and len(august)==3, "31窗日历身份变更")
    fields=["match_id","season","kickoff_utc","team_played_min","kind","line"]
    raw=pd.read_parquet(Path(source)/"dev/rows.parquet",columns=fields)
    month=raw.kickoff_utc.dt.strftime("%Y-%m")
    empty=set()
    for win in august:
        if "all31" not in named and win not in named:
            continue
        part=raw[raw.season.eq(win[:7]) & month.eq(win[-7:])]
        need(not part.empty, "8月原始数据缺失，不是0合格行 "+win)
        if old.eligible(part).empty:
            empty.add(win)
    if "all31" in named:
        need(empty==set(august),"8月存在合格行，不能跳窗")
    expanded=[w for name in named for w in (dual.WINDOWS if name=="all31" else (name,))]
    parse_subset(",".join(expanded),(*dual.WINDOWS,"freeze"),"窗口")
    return [w for w in expanded if w not in empty]


def parse_seeds(text):
    parts=text.split(",")
    need(all(x.isascii() and x.isdecimal() and len(x)<=10 for x in parts),"种子须为逗号分隔的非负整数")
    values=[int(x) for x in parts]
    need(max(values)<=2147483647 and len(set(values))==len(values),"种子越界或重复")
    return values

def run_seeds(arm,smoke,override=None):
    return list(override if override is not None else (42,) if smoke else V4_REBUILD_6W[arm]["seeds"])

def plan(arm):
    need(arm in V4_REBUILD_6W, "未知实验臂")
    return tuple((tuple(markets), months) for markets, months in V4_REBUILD_6W[arm]["heads"])

def columns(arm,available):
    spec=V4_REBUILD_6W[arm]
    cols=list(spec["features"])
    raw=set(cols)
    if spec.get("one_hot"):
        raw=set(recipes.MARKET_X)|{c for c,_ in recipes.ONE_HOT}
    if "is_over" in cols:
        raw=(raw-{"is_over"})|{"kind","side_tag"}
    if spec.get("ref_relative"):
        raw |= {"mcat","league","kind","side_tag","referee_valid","ref_cards_bayes"}
    need(len(cols)==len(set(cols)) and raw<=set(available),"注册特征缺列或重复")
    if "dynamic" in spec:
        need(set(spec["dynamic"])<=set(available),"缺少三项动态特征")
        cols+= [c for c in spec["optional"]+spec["dynamic"] if c in available and c not in cols]
    recipes.check_train_features(cols)
    return cols

def fit_center_means(tr,arm,cutoff):
    # Same fold as the model; never estimate means on the prediction batch.
    need(cutoff is not None and len(tr)>0 and tr.season.ne("2026-27").all()
         and tr._decision.lt(cutoff).all() and tr._ready.le(cutoff).all(),"中心化训练折未成熟或包含压力季")
    kind_sides(tr)
    result={}
    for kind,cols in V4_REBUILD_6W[arm]["center_by_kind"].items():
        positive="home" if kind=="hcap" else "over"
        bucket=tr.loc[tr.kind.eq(kind)&tr.side_tag.eq(positive),cols]
        means=bucket.mean(skipna=True)
        need(not np.isinf(means.to_numpy(dtype=np.float64)).any(),"中心化训练均值无穷")
        result[kind]=means.fillna(0.).astype("float64").to_dict()
    return result

def model_x(f,cols,arm,center_means=None,ref_means=None):
    recipes.check_train_features(cols)
    spec=V4_REBUILD_6W[arm]
    return matrix(f, cols, spec, center_means, recipes.ONE_HOT if spec.get("one_hot") else None, ref_means)


def reprice_dynamic_water(original, changed):
    """The feature is half a *decimal implied-probability* spread change, not an HK-price difference."""
    def half_spread(q):
        return (1/(1+q.hk_odds) - 1/(1+q.opp_hk_odds))/2
    return original.early_to_t20_water_delta + half_spread(changed) - half_spread(original)


def bits(mask):
    return (np.asarray(mask,dtype=np.int64)[:,None] & (1<<np.arange(5)))!=0

def legality(p,mask):
    legal=bits(mask)
    need(p.shape==legal.shape and np.isfinite(p).all() and (p>=0).all()
         and not p[~legal].any() and np.allclose(p.sum(1),1,rtol=0,atol=1e-12),"五态概率不合法")
    return p

# 默认两族直接对照冻结双树；P1 的唯一干预是全经验，P2 明确删除各家先验。
def prior_recipe(arm):
    need(arm in V4_REBUILD_6W,"未知先验实验臂")
    return V4_REBUILD_6W[arm]["priors"].copy()

def history_table(y,mask,weights=None):
    # 合法格点 +1 平滑。只吃本折成熟训练标签；减权臂须同时改变经验先验的有效样本数。
    table={}
    for m in np.unique(mask):
        rows=mask==m
        count=np.bincount(y[rows],weights=None if weights is None else weights[rows],minlength=5)
        if count.sum()==0:continue
        freq=np.where(bits([m])[0],count+1.,0.)
        table[str(m)]=(freq/freq.sum()).tolist()
    return table

def _bucket_rows(frame,mask):
    keys=frame[["mcat","is_half"]].assign(legal_mask=mask)
    need(keys.mcat.isin(SECTORS).all() and keys.is_half.isin((0,1)).all(),"细分先验市场或时段非法")
    return {f"{m}:{int(h)}:{int(k)}":(idx,int(k))
            for (m,h,k),idx in keys.groupby(list(keys),sort=False,observed=True).indices.items()}

def train_hist(tr,y,mask,weights,priors,cutoff=None):
    if recipes.BUCKET_PRIOR not in priors:
        return history_table(y,mask,weights) if EMPIRICAL in priors else {}
    # cutoff 必须来自该折的真实边界，不能用 max(_ready) 自证成熟；仅新臂改变经验先验。
    need(cutoff is not None and tr.season.ne("2026-27").all() and tr._decision.lt(cutoff).all()
         and tr._ready.le(cutoff).all(),"细分先验拒绝未成熟/压力训练标签")
    hist=history_table(y,mask,weights);children={}
    for key,(idx,m) in _bucket_rows(tr,mask).items():
        count=np.bincount(y[idx],weights=None if weights is None else weights[idx],minlength=5)
        if count.sum():
            mass=count+recipes.PRIOR_STRENGTH*np.asarray(hist[str(m)])
            children[key]=(mass/mass.sum()).tolist()
    hist["by_market_half"]=children
    return hist

def fit_weights(tr,mode,cutoff=None):
    # 两臂每折/训练头内每场均只有一份；W2 先按本场出现的市场平分，再在各市场内按行平分。
    if mode is None:return None
    need(mode in ("match","match_market","match_norm","time_decay") and len(tr)>0
         and tr.match_id.dtype==np.int64 and tr.match_id.notna().all(),
         "未知训练权重模式或比赛ID非法")
    if mode=="time_decay":
        mk=set(tr.mcat)
        need(cutoff is not None and (mk=={"card"} or mk and mk<={"goal","corner"})
             and tr._decision.lt(cutoff).all() and tr._ready.le(cutoff).all(),"衰减头或训练时钟非法")
        age=(cutoff-tr._decision).dt.total_seconds().to_numpy()/86400/(365.2425/12.)
        raw=np.exp2(-age/(18. if mk=={"card"} else 24.))
        return raw/raw.mean()
    keys=["match_id","mcat"] if mode=="match_market" else ["match_id"]
    need(tr[keys].notna().all().all(),"权重分组缺失")
    count=tr.groupby(keys,sort=False,observed=True).match_id.transform("size")
    if mode=="match_market":
        count=count*tr.groupby("match_id",sort=False).mcat.transform("nunique")
    raw=1./count.to_numpy(np.float64)
    return raw/raw.mean() if mode=="match_norm" else raw

def fold_hist(tr,y,mask,weights,arm,cutoff):
    # Historical W1/W2 also weight their priors. New arms only weight tree gradients.
    if V4_REBUILD_6W[arm].get("train_weight") in ("match_norm","time_decay"):
        return train_hist(tr,y,mask,weights=None,priors=prior_recipe(arm).values(),cutoff=cutoff)
    return train_hist(tr,y,mask,weights,prior_recipe(arm).values(),cutoff)

def ref_fold_means(tr,counts,cutoff):
    if not tr.mcat.eq("card").any():
        return None  # structural zero, no statistics used by ball/corner models
    need(counts is not None and cutoff is not None,"牌头需要签名的开发季实发有效牌 sidecar")
    valid=tr.loc[tr.mcat.eq("card")&valid_card_refs(tr.referee_valid)&tr._ready.le(cutoff)&tr._decision.lt(cutoff),
                 ["match_id","league","season","kickoff_utc"]].drop_duplicates()
    need(not valid.match_id.duplicated().any() and valid.match_id.dtype==np.int64,"同场身份冲突")
    need(valid.season.isin(DEV_SEASONS).all(),"训练裁判均值须仅含开发季")
    eligible=counts.loc[counts.actual_ready_at.le(cutoff)]
    v=valid.merge(eligible,on=["match_id","league","season","kickoff_utc"],validate="1:1")
    need(len(v)==int(valid.match_id.isin(eligible.match_id).sum()),"sidecar 同场身份或开球时钟不符")
    need(len(v)>0,"训练截止前没有真实、成熟、已匹配的有效牌数")
    return dict(league=v.groupby("league",observed=True).effective_cards.mean().astype(float).to_dict(),
                **{"global":float(v.effective_cards.mean())},matched=len(v),eligible_fixtures=len(valid))

def load_ref_counts(path,expected):
    cols=["match_id","league","season","kickoff_utc","actual_ready_at","effective_cards"]
    path=Path(path)
    need(bool(expected) and len(expected)==64 and sha(path)==expected,"开发季真实有效牌 sidecar SHA 不符")
    seasons=pd.read_parquet(path,columns=["season"])
    need(len(seasons)>0 and seasons.season.isin(DEV_SEASONS).all(),"拒绝非开发季实际标签")
    f=pd.read_parquet(path,columns=cols)
    need(f.match_id.dtype==np.int64 and f.match_id.gt(0).all() and not f.match_id.duplicated().any()
         and f[cols].notna().all().all(),"sidecar 必须逐场唯一且无缺失")
    for c in ("kickoff_utc","actual_ready_at"):
        need(isinstance(f[c].dtype,pd.DatetimeTZDtype),"sidecar 时钟须带时区")
        f[c]=f[c].dt.tz_convert("UTC")
    need(f.actual_ready_at.ge(f.kickoff_utc+pd.Timedelta(minutes=150)).all()
         and np.isfinite(f.effective_cards).all() and f.effective_cards.ge(0).all(),"sidecar 成熟时钟或有效牌数非法")
    return f

def prior(kind,f,mask,hist):
    legal=bits(mask); uniform=legal/legal.sum(1)[:,None]
    if kind=="none":return None
    if kind in (EMPIRICAL,recipes.BUCKET_PRIOR):
        # 每个格点仅一次查表；未见格点退回本格合法均匀，不看预测行标签。
        p=uniform.copy()
        for m in np.unique(mask):
            if str(m) in hist:p[mask==m]=hist[str(m)]
        if kind==recipes.BUCKET_PRIOR:
            # 未见子桶先退父桶；未见父桶仍为该格点合法均匀。完全不读取推理行标签。
            for key,(idx,_) in _bucket_rows(f,mask).items():
                if key in hist["by_market_half"]:p[idx]=hist["by_market_half"][key]
    else:
        need(kind==THEORY,"未知先验合同")
        p=f[b4.MP].to_numpy(float,copy=True)
        missing=~np.isfinite(p).all(1)
        p[missing]=uniform[missing]
    p=np.where(legal,p,0.); need(np.isfinite(p).all() and (p>=0.).all() and (p.sum(1)>0).all(),"先验无合法概率")
    return np.log(np.maximum(p/p.sum(1)[:,None],1e-35))

def split_history(f,cut,months,market):
    # 可见性以标签成熟时间判断；滚动训练宽度以同一时钟起算。
    z=f.loc[f.season.ne("2026-27")&f._ready.le(cut)&f._decision.lt(cut)
            &f._ready.ge(cut-pd.DateOffset(months=months))&f.mcat.isin(market)]
    need(len(z)>0 and z.kickoff_utc.lt(FREEZE).all() and z._ready.max()<=cut,"训练混入未来或无样本")
    return z

def flags(f,role):
    need(f.match_id.dtype==np.dtype("int64") and f.match_id.gt(0).all(),"ID 非正 int64")
    need(f.season.eq("2026-27").all() if role=="stress" else
         set(f.season)==DEV_SEASONS,"季别混用/七季不完整")
    need((f._decision==f.decision_at).all() and (f._ready==f.label_available_at).all()
         and f.decision_at.eq(f.kickoff_utc-pd.Timedelta(minutes=20)).all()
         and f.label_available_at.ge(f.kickoff_utc+pd.Timedelta(minutes=150)).all(),"时钟/成熟合同变更")
    if role=="stress": need(f._decision.ge(FREEZE).all(),"冻结边界非法")
    else: need(f.kickoff_utc.lt(FREEZE).all(),"开发季越界")

def validate_builder(rec,role):
    """正式训练和只评估入口同验当前构表源码；旧代自签数据不能替当前重建代。"""
    sources=rec.get("code_sha256",{})
    required={*builder.BUILDER_FEATURE_SOURCES,"model/features/v4_missing_contract.py"}
    need(rec.get("role")==role and rec.get("schema") in (STRICT,PROXY)
         and rec.get("clock_provenance_version")==2 and rec.get("wrong_1900_lock_count")==0,
         "底表角色或时钟合同不匹配")
    # 只接受仓内相对文件，验证新增构建依赖而非仅验证固定子集。
    need(required<=sources.keys() and all((ROOT/n).resolve().is_relative_to(ROOT)
         and (ROOT/n).is_file() and old.text_signed(ROOT/n,h) for n,h in sources.items()),"底表构建源码签名不匹配")
    if role=="stress":need(rec.get("f14_frozen_sha256")==F14_SHA,"压力冻结F14签名缺失")

def load_role(source,role,smoke,sidecar=None):
    import pyarrow.parquet as pq
    folder=Path(source)/role; path=folder/"rows.parquet"
    rec=json.loads((folder/"receipt.json").read_bytes())
    need(rec["role"]==role and not rec["probe"] and rec["science_fits"]==0 and rec["market_count"]==20
         and rec["feature_missing_contract"]==recipes.COMMON["missing"] and rec["features"]==LIVE
         and sha(path)==rec["files"]["rows.parquet"],"底表签名或范围不符")
    if not smoke:
        validate_builder(rec,role)
    schema=pq.ParquetFile(path).schema.names
    cols=[c for c in LOAD_ROLE_COLS if c in schema]
    f=pd.read_parquet(path,columns=cols);need(len(f)==rec["rows"],"行数不符")
    flags(f,role)
    if sidecar is not None:
        f, sig = phase2b.attach(f,sidecar,role,rec["files"]["rows.parquet"])
        rec["phase2b_sha256"] = sig
    if not smoke:
        need({"quote_price_kind","fixture_uses_close_proxy"}<=set(f),"时钟审计缺失")
        if rec["schema"]==STRICT:
            need(not f.fixture_uses_close_proxy.any() and f.quote_time.notna().all() and f.quote_time.le(f.decision_at).all(),"严格表混入代理")
        else:
            need(f.loc[f.has_titan_close_parent,"quote_time"].isna().all(),"未定时收盘被赋予真实时点")
    if smoke:
        # 整场抽样，保留每个自然月并杜绝拆散双边；原始老表只走管路，不报正式指标。
        matches=f[["match_id","kickoff_utc"]].drop_duplicates().sort_values(["kickoff_utc","match_id"])
        months=matches.kickoff_utc.dt.strftime("%Y-%m")
        take=matches.groupby(months,sort=False).head(4).match_id
        f=f.loc[f.match_id.isin(take)].copy()
    return prepare_training_rows(f),rec


def prepare_training_rows(f):
    f=old.eligible(f).reset_index(drop=True)
    need(not f.duplicated(KEY).any(),"重复报价强键")
    # 全市场先计算成对报价和同期盘口先验，分市场后不能再补缺失盘。
    f=b4.enrich(b4.contract_quotes(f),recipes.THEORY)
    f=prepare_sale_pool(f)
    f["_ready"]=f.label_available_at;f["_decision"]=f.decision_at
    return f


EXTRA_KEY = ["match_id", "market_key", "side"]
EXTRA_MARKETS = {"corner_asian_half", "away_corner_ft", "away_corner_h1", "home_corner_ft", "home_corner_h1"}
EXTRA_PROVENANCE = ["season", "kickoff_utc", "_ready", "_decision", "decision_at", "label_available_at", "side_tag",
    "price_origin", "quote_price_kind", "quote_bookmaker", "source_bookmaker", "quote_time", "has_crown_parent",
    "has_titan_close_parent", "fixture_uses_close_proxy", "provider_parents"]


def check_extra_key(f):
    need(set(EXTRA_KEY)<=set(f) and f.match_id.dtype==np.int64 and f.match_id.gt(0).all()
         and not f[EXTRA_KEY].isna().any().any() and not f.duplicated(EXTRA_KEY).any(), "额外训练源键非法或重复")


def check_extra_rows(f):
    # 这里只接受净新增的纯 365 临盘及其可追溯派生；整份 proxy 原表尚包含另行隔离的皇冠行。
    check_extra_key(f)
    for c in ("has_crown_parent","has_titan_close_parent","fixture_uses_close_proxy"):
        need(f[c].dtype==bool and f[c].notna().all(),"额外训练缺显式来源掩码")
    need(f[["season","kickoff_utc","_decision","_ready","decision_at","label_available_at","side_tag",
            "price_origin","quote_price_kind","quote_bookmaker","source_bookmaker"]].notna().all().all(),"额外训练缺来源/时钟")
    need(f.has_crown_parent.eq(False).all() and not f.quote_bookmaker.eq("Titan_Crown").any()
         and not f.source_bookmaker.eq("Titan_Crown").any(), "额外训练池出现皇冠")
    native=f.market_key.eq("corner_asian")
    need((native | f.market_key.isin(EXTRA_MARKETS)).all() and f.has_titan_close_parent.eq(True).all()
         and f.fixture_uses_close_proxy.eq(True).all() and f.quote_time.isna().all()
         and f.quote_bookmaker.eq(f.source_bookmaker).all()
         and (f.loc[native,"price_origin"].eq("observed") & f.loc[native,"quote_bookmaker"].eq("Titan_365")
              & f.loc[native,"quote_price_kind"].eq("titan_close_backfill")).all()
         and (f.loc[~native,"price_origin"].eq("model_derived") & f.loc[~native,"quote_bookmaker"].eq("model_derived")
              & f.loc[~native,"quote_price_kind"].eq("model_derived")).all(), "额外训练池来源/市场或时间标识非法")
    need(set(f.season)<=DEV_SEASONS and f.kickoff_utc.lt(FREEZE).all()
         and f._ready.eq(f.label_available_at).all() and f._decision.eq(f.decision_at).all()
         and f._ready.ge(f.kickoff_utc+pd.Timedelta(minutes=150)).all()
         and f._decision.eq(f.kickoff_utc-pd.Timedelta(minutes=20)).all()
         and f.side.eq(f.side_tag).all(), "额外训练池包含压力、时钟或方向错误")
    need(f.loc[native].groupby("match_id").side.agg(lambda x:set(x)=={"home","away"}).all()
         and set(f.loc[native,"match_id"])==set(f.match_id), "派生补行缺少本场纯365双边让角父盘")


def extract_extra_keys(strict,proxy):
    # 全源身份唯一，禁止悄悄去重；原表皇冠先显式隔离，最终新增池再以硬门禁断言。
    check_extra_key(strict);check_extra_key(proxy)
    for c in ("has_crown_parent","has_titan_close_parent","fixture_uses_close_proxy"):
        need(proxy[c].dtype==bool and proxy[c].notna().all(),"额外训练源缺显式来源掩码")
    need(proxy.quote_bookmaker.isin(("Bet365","Titan_365","Titan_Crown","model_derived")).all()
         and proxy.source_bookmaker.eq(proxy.quote_bookmaker).all()
         and not (proxy.quote_bookmaker.eq("Titan_Crown") & ~proxy.has_crown_parent).any()
         and not (proxy.quote_bookmaker.eq("Titan_365") & proxy.has_crown_parent).any(), "额外训练原表来源未知或皇冠标识矛盾")
    flags(proxy,"dev")
    base=pd.MultiIndex.from_frame(strict[EXTRA_KEY])
    added=proxy.loc[~pd.MultiIndex.from_frame(proxy[EXTRA_KEY]).isin(base)]
    crown=added.has_crown_parent
    clean=added.loc[~crown].copy()
    check_extra_rows(clean)
    native=clean.market_key.eq("corner_asian")
    # 父盘 null 表明代理时钟未知；其他父报价仍必须早于同场截止。
    for r in clean[["market_key","provider_parents","_decision"]].itertuples(index=False,name=None):
        market,parents,cut=r
        p=json.loads(parents)
        need(isinstance(p,dict) and "corner_asian" in p and p["corner_asian"] is None
             and all(k in ("corner_asian","corner_line","corner_line_half") for k in p)
             and all(k=="corner_asian" or (v is not None and pd.Timestamp(v).tzinfo is not None and pd.Timestamp(v)<=cut)
                     for k,v in p.items()), "补行父报价缺 on-clock 证据")
        expected={"corner_asian"} if market in ("corner_asian","corner_asian_half") else {"corner_asian","corner_line"}
        if market=="corner_asian_half":
            # 半场让角允许仅从全场让角反解，也允许附加同刻总盘。
            optional={"corner_line","corner_line_half"}
            need(expected<=p.keys() and p.keys()<=expected|optional and
                 ("corner_line_half" not in p or "corner_line" in p),"半场让角父盘身份不符")
        else:
            if market.endswith("_h1"):expected.add("corner_line_half")
            need(set(p)==expected,"补行父盘身份不符")
    need(not proxy.loc[proxy.match_id.isin(clean.match_id),"has_crown_parent"].any(),"补行同场混有皇冠父盘")
    proof=dict(source_rows=len(proxy),strict_rows=len(strict),existing_rows=len(proxy)-len(added),
        excluded_crown_rows=int(crown.sum()),excluded_crown_fixtures=int(added.loc[crown,"match_id"].nunique()),
        added_rows=len(clean),added_fixtures=int(clean.match_id.nunique()),
        native_rows=int(native.sum()),derived_rows=int((~native).sum()),
        by_season={k:dict(rows=len(g),fixtures=int(g.match_id.nunique())) for k,g in clean.groupby("season")})
    return clean[EXTRA_KEY],proof


def extra_source_receipt(path):
    path=Path(path).resolve()
    need(path.name=="rows.parquet" and path.parent.name=="dev","额外训练路径只能是开发季签名 rows.parquet")
    rec=json.loads((path.parent/"receipt.json").read_bytes())
    validate_builder(rec,"dev")
    need(rec["schema"]==PROXY and not rec["probe"] and rec["science_fits"]==0 and rec["market_count"]==20
         and rec["feature_missing_contract"]==recipes.COMMON["missing"] and rec["features"]==LIVE
         and sha(path)==rec["files"]["rows.parquet"],"额外训练源签名/范围不符")
    return rec


def load_extra_train(source,path,dev,rec,smoke=False):
    need(rec["schema"]==STRICT,"额外训练必须配严格 T20 主底表")
    extra_rec=extra_source_receipt(path)
    clocks=["match_id","season","kickoff_utc","_decision","_ready"]
    strict=pd.read_parquet(Path(source)/"dev/rows.parquet",columns=EXTRA_KEY+clocks[1:])
    proxy=pd.read_parquet(path,columns=EXTRA_KEY+EXTRA_PROVENANCE)
    need(len(proxy)==extra_rec["rows"],"额外训练源行数不符")
    sc=strict[clocks].drop_duplicates();pc=proxy[clocks].drop_duplicates()
    common=pc[pc.match_id.isin(sc.match_id)]
    need(not sc.match_id.duplicated().any() and not pc.match_id.duplicated().any()
         and pd.MultiIndex.from_frame(common).isin(pd.MultiIndex.from_frame(sc)).all(),"补行与主表同场时钟身份不符")
    keys,proof=extract_extra_keys(strict,proxy)
    # 完全缺少 strict 报价的比赛可被签名 proxy 单独佐证；仍必须通过来源/成熟门禁。
    proof["proxy_only_fixtures"]=int((~pc.match_id.isin(sc.match_id)).sum())
    proof["added_proxy_only_fixtures"]=int(keys.loc[~keys.match_id.isin(sc.match_id),"match_id"].nunique())
    # 635 场原始新增证据在资格过滤之前；按原训练入口过滤，不强凑原始场数。
    fixtures=list(map(int,keys.match_id.unique()))
    if smoke:fixtures=list(set(fixtures)&set(map(int,dev.match_id.unique())))
    import pyarrow.parquet as pq
    cols=[c for c in LOAD_ROLE_COLS if c in pq.ParquetFile(path).schema.names]
    del strict,proxy
    if fixtures:
        # 同场完整盘口先构造双边报价及理论先验，再截取新增行；不能以派生行反补严格表。
        full=pd.read_parquet(path,columns=cols,filters=[("match_id","in",fixtures)])
        need(not full.has_crown_parent.any() and full.season.isin(DEV_SEASONS).all(),"合格补行物料含皇冠/压力")
        full=prepare_training_rows(full)
        extra=full.loc[pd.MultiIndex.from_frame(full[EXTRA_KEY]).isin(pd.MultiIndex.from_frame(keys))].copy()
    else:
        extra=dev.iloc[:0].copy()
    check_extra_rows(extra)
    need(not pd.MultiIndex.from_frame(extra[EXTRA_KEY]).isin(pd.MultiIndex.from_frame(dev[EXTRA_KEY])).any(),"额外训练与严格表重键")
    proof.update(eligible_rows=len(extra),eligible_fixtures=int(extra.match_id.nunique()),
                 eligible_by_season={k:dict(rows=len(g),fixtures=int(g.match_id.nunique())) for k,g in extra.groupby("season")})
    print("只追加训练："+json.dumps(proof,ensure_ascii=False),flush=True)
    return extra,proof,sha(path)


def append_extra_train(tr,extra,z,cut,months,markets,arm):
    # 同训练合同、同成熟边界；保留原验证对象。额外源尚未成熟/本折验证的整场绝不进入。
    check_extra_rows(extra)
    weight=V4_REBUILD_6W[arm]["extra_train_weight"]
    need(weight in (1.,.5) and "_extra_training" not in tr and "_extra_training" not in z,"额外训练权重/验证标记非法")
    ext=extra.loc[extra._ready.le(cut)&extra._decision.lt(cut)
                  &extra._ready.ge(cut-pd.DateOffset(months=months))&extra.mcat.isin(markets)
                  &~extra.match_id.isin(z.match_id)]
    need(ext.season.isin(DEV_SEASONS).all() and ext.kickoff_utc.lt(FREEZE).all()
         and not pd.MultiIndex.from_frame(ext[EXTRA_KEY]).isin(pd.MultiIndex.from_frame(tr[EXTRA_KEY])).any(),
         "额外训练折混入压力或重复身份")
    base=tr.assign(_extra_training=False)
    return pd.concat([base,ext.assign(_extra_training=True)],ignore_index=True) if len(ext) else base


def head_weights_hist(tr,y,mask,arm,cutoff):
    spec=V4_REBUILD_6W[arm]
    if spec.get("extra_train_weight",0)>0:
        # 单变量 = 额外临盘样本进入树梯度；经验先验只使用同折原 strict 样本，不随补行/权重改。
        need("_extra_training" in tr and tr._extra_training.dtype==bool,"额外训练缺显式来源标记")
        strict=~tr._extra_training.to_numpy()
        need(strict.any() and spec.get("train_weight") is None,"补行不能叠加其他权重")
        weights=np.where(strict,1.,spec["extra_train_weight"]) if not strict.all() else None
        return weights,fold_hist(tr.loc[strict],y[strict],mask[strict],None,arm,cutoff)
    weights=fit_weights(tr,spec.get("train_weight"),cutoff)
    return weights,fold_hist(tr,y,mask,weights,arm,cutoff)


# Only an independently verified feature replay can feed the experiment.
# The new quote/settlement audit deliberately cannot satisfy this contract.
CLOSE_NATIVE = ("corner_asian","corner_line","corner_line_half")


def corner_close_receipt(path,source_receipt):
    path=Path(path).resolve()
    need(path.name=="corner_close_dev.parquet","Close仅接受正式签名的研究训练特征表，不接受报价审计")
    need(path.is_file() and (path.parent/"receipt.json").is_file(),"BLOCKED: 尚无完整Close特征资产及验收回执")
    rec=json.loads((path.parent/"receipt.json").read_bytes())
    aa=rec.get("t20_feature_aa",{})
    need(source_receipt["schema"]==STRICT and rec.get("schema")=="v4_corner_close_training_features_v1"
         and rec.get("training_ready") is True and rec.get("role")=="dev"
         and rec.get("strict_dev_sha256")==source_rows_sha(source_receipt)
         and rec.get("feature_missing_contract")==recipes.COMMON["missing"] and rec.get("features")==LIVE
         and rec.get("quote_clock")=="untimed_close_training_only"
         and rec.get("history_pass")=="dev_scoped_canonical_replay"
         and aa.get("rows")==source_receipt["rows"] and aa.get("all_features_exact") is True
         and aa.get("all_contracts_exact") is True and aa.get("source_sha256")==source_rows_sha(source_receipt)
         and rec.get("settlement_verified_rows")==rec.get("rows") and rec.get("rows",0)>0
         and rec.get("fits")==0 and rec.get("pressure_labels_read")==0
         and rec.get("files",{}).get(path.name)==sha(path),
         "BLOCKED: Close未完成仅开发季的权威全特征重放/A/A/新盘口结算；禁止把报价审计输入训练")
    return rec


def check_corner_close_rows(close,strict):
    check_extra_key(close);check_extra_key(strict)
    need(close.has_crown_parent.dtype==bool and not close.has_crown_parent.any()
         and close.mcat.eq("corner").all() and close.market_key.isin(recipes.CORNER_CLOSE_ALL).all()
         and close.quote_time.isna().all() and close.quote_timing.eq("untimed_close_training_only").all()
         and close.fixture_uses_close_proxy.eq(True).all() and close.side.eq(close.side_tag).all()
         and close.season.isin(DEV_SEASONS).all() and close.kickoff_utc.lt(FREEZE).all()
         and close._decision.eq(close.decision_at).all() and close._decision.eq(close.kickoff_utc-pd.Timedelta(minutes=20)).all()
         and close._ready.eq(close.label_available_at).all() and close._ready.ge(close.kickoff_utc+pd.Timedelta(minutes=150)).all(),
         "Close训练源含皇冠、压力、非角球或非法时钟")
    n=close.market_key.isin(CLOSE_NATIVE)
    need(close.source_bookmaker.eq(close.quote_bookmaker).all()
         and close.loc[n,"source_bookmaker"].isin(("Bet365_closing","Titan_365_closing")).all()
         and close.loc[n,"price_origin"].eq("observed").all()
         and close.loc[~n,"source_bookmaker"].eq("model_derived").all()
         and close.loc[~n,"price_origin"].eq("model_derived").all()
         and close.groupby(["match_id","market_key"]).size().eq(2).all()
         and close.groupby(["match_id","market_key"]).unit.sum().eq(0).all(),"Close来源或双边结果非法")
    root={(i,k):book for i,k,book in close.loc[n,["match_id","market_key","source_bookmaker"]].itertuples(index=False,name=None)}
    from scripts.v4_t20_quote_source import parents as quote_parents
    for fid,k,src in close[["match_id","market_key","parent_sources"]].itertuples(index=False,name=None):
        p=json.loads(src)
        expected=set(quote_parents(k,{q:None for q in CLOSE_NATIVE if (fid,q) in root}))
        need(isinstance(p,dict) and set(p)==expected and bool(p) and
             all(root.get((fid,q))==book and book in ("Bet365_closing","Titan_365_closing") for q,book in p.items()),
             "Close派生含未知/皇冠或缺失实际父盘")
    keys=["match_id","season","kickoff_utc","_decision","_ready"]
    sc=strict[keys].drop_duplicates();cc=close[keys].drop_duplicates()
    need(not sc.match_id.duplicated().any() and not cc.match_id.duplicated().any()
         and pd.MultiIndex.from_frame(cc).isin(pd.MultiIndex.from_frame(sc)).all(),"Close训练源场次/成熟时钟不匹配")
    mask=b4.geometry(close)[2];y=np.searchsorted(U,close.unit.to_numpy())
    need(np.isin(close.unit,U).all() and ((mask&(1<<y))!=0).all() and np.array_equal(mask,close.legal_mask),
         "Close新盘口五态标签非法")


def replace_corner_train(tr,close,z,cut,months,markets,arm):
    scope=set(V4_REBUILD_6W[arm]["corner_close_markets"])
    need(scope in (set(recipes.CORNER_CLOSE_AH),set(recipes.CORNER_CLOSE_ALL)),"无效替换范围")
    # 先选同一成熟折，然后替换：不保留旧角球目标键，不改变 validation 或非替换行。
    if "corner" not in markets:return tr
    remain=tr.loc[~tr.market_key.isin(scope)].copy()
    ext=close.loc[close.market_key.isin(scope)&close._ready.le(cut)&close._decision.lt(cut)
                  &close._ready.ge(cut-pd.DateOffset(months=months))&~close.match_id.isin(z.match_id)]
    need(len(ext)>0 and ext.kickoff_utc.lt(FREEZE).all() and ext.season.isin(DEV_SEASONS).all()
         and ext.has_crown_parent.eq(False).all(),"无合法成熟Close替换折")
    need(set(ext)==set(tr) and ext[tr.columns].dtypes.equals(tr.dtypes),"Close训练源缺列或dtype漂移")
    out=pd.concat([remain,ext[tr.columns]],ignore_index=True)
    check_extra_key(out)
    need(out.loc[~out.market_key.isin(scope)].reset_index(drop=True).equals(remain.reset_index(drop=True)),
         "Close替换改变了冻结非目标行")
    return out


def load_corner_close(path,dev,source_receipt,smoke):
    rec=corner_close_receipt(path,source_receipt)
    import pyarrow.parquet as pq
    schema=pq.ParquetFile(path).schema.names
    cols=[c for c in LOAD_ROLE_COLS if c in schema]
    ss=pd.read_parquet(path,columns=["season"])
    need(len(ss)==rec["rows"] and ss.season.isin(DEV_SEASONS).all(),"Close资产包含非开发季，拒读标签")
    f=pd.read_parquet(path,columns=[*cols,"parent_sources"])
    need(len(f)==rec["rows"] and set(LIVE)<=set(f),"Close全特征表不完整")
    # Actual full source strict clock identity, then the original row-eligibility/feature recipe.
    strict=pd.read_parquet(Path(STATE["source"])/"dev/rows.parquet",
        columns=[*EXTRA_KEY,"season","kickoff_utc","_decision","_ready"])
    check_corner_close_rows(f,strict)
    f=prepare_training_rows(f.drop(columns="parent_sources"))
    if smoke:f=f.loc[f.match_id.isin(dev.match_id)].copy()
    need(set(f)==set(dev) and f[dev.columns].dtypes.equals(dev.dtypes),"Close准备后与原训练列契约不一致")
    return f,sha(path)


def worker(source,smoke,threads,device,ref_path=None,ref_sha=None,extra_path=None,expected_extra_sha=None,
           close_path=None,expected_close_sha=None,sidecar=None,expected_sidecar_sha=None,expected_pressure_sidecar_sha=None):
    global STATE
    STATE=dict(source=source,smoke=smoke,threads=threads,device=old.resolve_xgb_device(device),sidecar=sidecar)
    if ref_path is not None:
        STATE["ref_counts"]=load_ref_counts(ref_path,ref_sha)
        STATE["ref_sha"]=ref_sha
    STATE["dev"],STATE["receipt"]=load_role(source,"dev",smoke,sidecar)
    if sidecar is not None:
        need(STATE["receipt"]["phase2b_sha256"]==expected_sidecar_sha,"旁表在父/子进程间变更")
        STATE["pressure_sidecar_sha"]=expected_pressure_sidecar_sha
    if extra_path is not None:
        STATE["extra"],STATE["extra_proof"],STATE["extra_sha"]=load_extra_train(source,extra_path,STATE["dev"],STATE["receipt"],smoke)
        need(STATE["extra_sha"]==expected_extra_sha,"额外训练源在父/子进程间变更")
    if close_path is not None:
        STATE["close"],STATE["close_sha"]=load_corner_close(close_path,STATE["dev"],STATE["receipt"],smoke)
        need(STATE["close_sha"]==expected_close_sha,"Close源在父/子进程间变更")
    cfg=tree_config.load_config(ROOT/"configs/research_base_v1.yaml")
    need(tree_config.semantic(cfg)==cd.CFG_SHA,"基准树配方偏移")
    STATE["cfg"]=cfg

def train_head(tr,cols,arm,seeds,where,smoke,threads,device,announce,cutoff=None,*,only_family=None,strict_prior=None):
    recipes.check_train_features(cols)
    cfg=STATE["cfg"]["models"]
    center_means=fit_center_means(tr,arm,cutoff) if "center_by_kind" in V4_REBUILD_6W[arm] else None
    ref_means=ref_fold_means(tr,STATE.get("ref_counts"),cutoff) if V4_REBUILD_6W[arm].get("ref_relative") else None
    x=model_x(tr,cols,arm,center_means,ref_means); mask=b4.geometry(tr)[2]
    y=np.searchsorted(U,tr.unit.to_numpy())
    need(np.isin(tr.unit,U).all() and bits(mask)[np.arange(len(y)),y].all(),"训练标签违反格点")
    recipe=prior_recipe(arm)
    if V4_REBUILD_6W[arm].get("corner_close_markets"):
        # Keep the empirical prior on strict-only matured rows, isolating Close tree training.
        weights=None
        need(strict_prior is not None,"Close实验必须提供原严格经验先验折")
        py=np.searchsorted(U,strict_prior.unit.to_numpy())
        pm=b4.geometry(strict_prior)[2]
        hist=fold_hist(strict_prior,py,pm,None,arm,cutoff)
    else:weights,hist=head_weights_hist(tr,y,mask,arm,cutoff)
    if ref_means is not None:hist["ref_league_means"]=ref_means
    models=[]
    for family,kind in recipe.items():
        if only_family is not None and family!=only_family:continue
        margin=prior(kind,tr,mask,hist)
        if family=="lightgbm":
            import lightgbm as lgb
            pars=dict(cfg[family]);n=pars.pop("n_estimators");n=2 if smoke else n
            pars.update(num_threads=threads,objective="multiclass",num_class=5,verbosity=-1,force_col_wise=True)
            # 超过抽样上限时旧配方随 seed 生成不同的分箱；此时共享会改变结果。
            bin_limit=pars.get("bin_construct_sample_cnt",pars.get("subsample_for_bin",200000))
            share_bins=len(y)<=bin_limit or any(k in pars for k in ("data_random_seed","data_seed"))
            def make_dataset():
                return lgb.Dataset(x,label=y,weight=weights,init_score=margin,feature_name=cols,
                                   params=pars,free_raw_data=not share_bins)
            if share_bins:
                pars["seed"]=seeds[0]
                ds=make_dataset().construct()
        elif family=="xgboost":
            import xgboost as xgb
            dm=xgb.DMatrix(x,label=y,weight=weights,base_margin=margin,nthread=threads,feature_names=cols)
        else:
            from catboost import CatBoostClassifier,Pool
            pool=Pool(x,label=y,weight=weights,baseline=margin)
        for i,seed in enumerate(seeds):
            if family=="lightgbm":
                pars["seed"]=seed
                model=lgb.train(pars,ds if share_bins else make_dataset(),num_boost_round=n)
                model.save_model(str(where/f"lgb-{seed}.txt"))
            elif family=="xgboost":
                pars=dict(cfg[family]);n=pars.pop("n_estimators");n=2 if smoke else n
                pars.update(seed=seed,nthread=threads,objective="multi:softprob",num_class=5,device=device,tree_method="hist")
                with old.xgb_device_ctx(device):
                    model=xgb.train(pars,dm,num_boost_round=n)
                model.save_model(where/f"xgb-{seed}.ubj")
            else:
                # 对称树族原生处理 NaN；验证时另加先验，不将验证标签交给 CatBoost。
                model=CatBoostClassifier(iterations=2 if smoke else 400,depth=6,learning_rate=.03,l2_leaf_reg=5.,
                    classes_count=5,loss_function="MultiClass",grow_policy="SymmetricTree",nan_mode="Min",
                    thread_count=threads,random_seed=seed,verbose=False,allow_writing_files=False)
                model.fit(pool);model.save_model(str(where/f"cat-{seed}.cbm"))
            models.append((family,model))
            announce(f"{family}第{i+1}/{len(seeds)}轮完")
        # 不让上一族的训练容器占着内存等下一族完成。
        if family=="lightgbm" and share_bins:del ds
        elif family=="xgboost":del dm
        elif family=="catboost":del pool
    meta=dict(arm=arm,cols=cols,hist=hist,seeds=seeds,families=list(recipe),priors=recipe,
        train_weight=V4_REBUILD_6W[arm].get("train_weight","row"),effective_weight=float(len(tr) if weights is None else weights.sum()))
    if center_means is not None:
        meta["center_means"]=center_means
    head_path=where/(f"head_{only_family}.json" if only_family else "head.json")
    write(head_path,meta)
    if center_means is not None:
        hist={**hist,"center_means":json.loads(head_path.read_bytes())["center_means"]}
    return models,hist

def infer(models,hist,f,arm,cols,threads):
    import xgboost as xgb
    x=model_x(f,cols,arm,hist.get("center_means"),hist.get("ref_league_means"));mask=b4.geometry(f)[2];recipe=prior_recipe(arm)
    # 同家族训练/推理同一种 margin；重复种子不重复计算格点先验。
    margins={kind:prior(kind,f,mask,hist) for kind in set(recipe.values())}
    got=[]
    for family,model in models:
        margin=margins[recipe[family]]
        if family=="xgboost":
            dm=xgb.DMatrix(x,base_margin=margin,nthread=threads,feature_names=cols)
            raw=model.predict(dm,output_margin=True)
        elif family=="lightgbm":
            raw=model.predict(x,raw_score=True,num_threads=threads)
            if margin is not None:raw+=margin
        else:
            raw=model.predict(x,prediction_type="RawFormulaVal",thread_count=threads)
            if margin is not None:raw+=margin
        got.append(b4._restrict(softmax(np.asarray(raw,dtype=np.float64),axis=1),mask))
    return legality(np.mean(got,axis=0),mask)


def identity(arm,win,smoke,warm,rec,available,seeds=None,ref_sha=None,extra_sha=None,close_sha=None):
    extras={}
    if V4_REBUILD_6W[arm].get("corner_close_markets"):
        need(rec["schema"]==STRICT and isinstance(close_sha,str) and len(close_sha)==64
             and all(c in "0123456789abcdef" for c in close_sha),"Close训练需要严格主表和全特征源SHA")
        extras["corner_close_dev_sha256"]=close_sha
    if V4_REBUILD_6W[arm].get("extra_train_weight",0)>0:
        need(rec["schema"]==STRICT and isinstance(extra_sha,str) and len(extra_sha)==64
             and all(c in "0123456789abcdef" for c in extra_sha),"额外训练需要严格主表和有效源 SHA")
        extras.update(extra_train_dev_sha256=extra_sha,extra_train_weight=V4_REBUILD_6W[arm]["extra_train_weight"])
    if set(recipes.PHASE2B_ADDS) & set(V4_REBUILD_6W[arm]["features"]):
        sig=rec.get("phase2b_sha256")
        need(rec["schema"]==STRICT and isinstance(sig,str) and len(sig)==64
             and all(c in "0123456789abcdef" for c in sig),"新增列臂需严格开发表和有效签名旁表 SHA")
        extras["phase2b_sha256"]=rec["phase2b_sha256"]
        extras["phase2b_code_sha256"]=phase2b.sha(phase2b.__file__)
    if V4_REBUILD_6W[arm].get("ref_relative"):
        need(isinstance(ref_sha,str) and len(ref_sha)==64,"裁判相对均值臂需要固定来源 SHA")
        extras["actual_card_counts_sha256"]=ref_sha
    return dict(**extras,version=2,arm=arm,window=win,smoke=smoke,policy_memory=warm,dev=source_rows_sha(rec),
        recipe=V4_REBUILD_6W[arm],priors=prior_recipe(arm),heads=[[list(markets),months] for markets,months in plan(arm)],
        source_schema=rec["schema"],code=dual.code_sha(__file__),cfg=cd.CFG_SHA,columns=columns(arm,available),
        seeds=run_seeds(arm,smoke,seeds),freeze=FREEZE.isoformat(),
        dependencies={Path(p).name:dual.code_sha(p) for p in (old.__file__,dual.__file__,recipes.__file__,b4.__file__,
            tree_config.__file__,b3.__file__,guard.__file__,stress_cards.__file__,deep.__file__,policy.__file__,cd.__file__,report.__file__,
            gates.__file__,ROOT/"prediction/feature_transforms.py",ROOT/"scripts/v4_rebuild_sale_eligibility.py",ROOT/"verification/live_cutover.py",
            ROOT/"products/policy.py",ROOT/"products/settlement.py",ROOT/"infrastructure/settlement_leaves.py")})

def verify_cell(dest,ident):
    rec=json.loads((dest/"receipt.json").read_bytes())
    need(rec["identity"]==ident and rec["illegal_mass"]==0 and
         all(sha(dest/k)==v for k,v in rec["files"].items()),"分片签名冲突，不能重用 "+str(dest))
    return rec

def target_window(dev,win,stress):
    if win=="freeze":
        need(stress is not None and stress.season.eq("2026-27").all(),"freeze 仅为冻结预测")
        return FREEZE,stress.copy()
    need(win in dual.WINDOWS,"不是已登记的开发窗")
    cut=pd.Timestamp(win[-7:]+"-01",tz="UTC")
    va=dev[dev.season.eq(win[:7])&dev.kickoff_utc.dt.strftime("%Y-%m").eq(win[-7:])].copy()
    need(len(va)>0,"无验证样本 "+win)
    return min(cut,va._decision.min()),va

MODEL_FILE={"lightgbm":"lgb-{}.txt","xgboost":"xgb-{}.ubj","catboost":"cat-{}.cbm"}


def family_files(ident,family):
    names=[f"head_{family}.json",*(MODEL_FILE[family].format(s) for s in ident["seeds"])]
    parts=("history","evaluation") if ident["policy_memory"] is True else ("evaluation",)
    return {f"{part}_{'-'.join(markets)}/{name}" for part in parts
            for markets,_ in ident["heads"] for name in names}


def verify_family(dest,ident,family):
    path=dest/f"family_{family}.receipt.json"
    need(path.is_file(),f"缺少 {family} 分族回执: {path}")
    rec=json.loads(path.read_bytes())
    files=rec.get("files",{})
    expected=family_files(ident,family)
    expected_fits=len(ident["heads"])*len(ident["seeds"])*(2 if ident["policy_memory"] is True else 1)
    need(rec.get("identity")==ident and rec.get("family")==family and rec.get("physical_fits")==expected_fits and set(files)==expected and
         all((dest/k).is_file() and sha(dest/k)==files[k] for k in expected),
         f"{family} 分族身份、文件清单或 SHA 不匹配")
    return rec


def publish_shard(stage,dest,name,rec):
    # 平台间只拷贝各自文件；同文件系统暂存，原子发布回执最后一步。
    dest.mkdir(parents=True,exist_ok=True)
    for p in sorted(stage.rglob("*")):
        if p.is_file():
            target=dest/p.relative_to(stage);target.parent.mkdir(exist_ok=True)
            p.replace(target)
    write(stage/name,rec);(stage/name).replace(dest/name)


def _same_head_metadata(a, b):
    # JSON discrete types/structure are exact; only computed float scalars may round across hosts.
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_head_metadata(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(_same_head_metadata(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    return a == b


def load_families(folder,ident,threads):
    import lightgbm as lgb
    import xgboost as xgb
    metas=[json.loads((folder/f"head_{f}.json").read_bytes()) for f in ident["priors"]]
    meta=metas[0]
    expected = {"arm": ident["arm"], "cols": ident["columns"], "seeds": ident["seeds"],
                "families": list(ident["priors"]), "priors": ident["priors"]}
    need(all(_same_head_metadata(m, meta) for m in metas) and
         all(k in meta and _same_head_metadata(meta[k], v) for k, v in expected.items()),
         "分族训练头元数据不一致")
    models=[]
    for family in ident["priors"]:  # 顺序严格与单机 train_head 相同
        for seed in ident["seeds"]:
            path=folder/MODEL_FILE[family].format(seed)
            if family=="lightgbm":model=lgb.Booster(model_file=str(path))
            elif family=="xgboost":
                model=xgb.Booster(params={"nthread":threads});model.load_model(path)
            else:
                from catboost import CatBoostClassifier
                model=CatBoostClassifier();model.load_model(str(path))
            models.append((family,model))
    hist=meta["hist"].copy()
    if "center_means" in meta:hist["center_means"]=meta["center_means"]
    return models,hist,meta


def fit_cell(arm,win,out,smoke,warm,seeds=None,family=None,merge=False):
    t=time.monotonic();out=Path(out);dest=out/arm/win; dest.parent.mkdir(exist_ok=True,parents=True)
    ident=identity(arm,win,smoke,warm,STATE["receipt"],STATE["dev"].columns,seeds,STATE.get("ref_sha"),STATE.get("extra_sha"),STATE.get("close_sha"))
    if win=="freeze":
        if "stress" not in STATE:
            STATE["stress"],STATE["pressure"]=load_role(STATE["source"],"stress",smoke,STATE.get("sidecar"))
        need(STATE["pressure"]["schema"]==STATE["receipt"]["schema"],"开发与压力来源口径不一")
        ident["pressure"]=source_rows_sha(STATE["pressure"])
        if "phase2b_sha256" in ident:
            need(STATE["pressure"]["phase2b_sha256"]==STATE["pressure_sidecar_sha"],"冻结旁表在父/子进程间变更")
            ident["pressure_phase2b_sha256"]=STATE["pressure"]["phase2b_sha256"]
    families=ident["priors"]
    split=family is not None
    need(not split or (family in families and not merge),"未知或冲突的分族模式")
    shard_name=f"family_{family}.receipt.json"
    if split and (dest/shard_name).exists():return verify_family(dest,ident,family)
    # 即便正式 OOF 已存在，显式合并仍先确认各族完整且与本次口径一致。
    shards={f:verify_family(dest,ident,f) for f in families} if merge else {}
    if (dest/"receipt.json").exists() or (dest.exists() and not (merge or split)):
        need(not split,"已有正式分片，拒绝覆盖模型")
        rec=verify_cell(dest,ident)
        need(not merge or rec.get("merge_fits")==0,"不可用已有单机产物覆盖分族合并")
        return rec
    dev=STATE["dev"];cut,valid=target_window(dev,win,STATE.get("stress"))
    ctx_start=cut-pd.Timedelta(days=61)
    parts=[("evaluation",cut,valid)]
    if warm is True:
        ctx=dev[dev._decision.ge(ctx_start)&dev._decision.lt(cut)]
        need(len(ctx)>0,"所需 60 天前置历史缺失")
        parts.insert(0,("history",ctx_start,ctx))
    cols=ident["columns"]; threads=STATE["threads"];seeds=ident["seeds"]
    proofs=[];out_parts=[];physical=0
    total=len(parts)*len(plan(arm))*len(seeds)*(1 if split else len(families))
    def progress(label):
        nonlocal physical
        physical+=1; secs=time.monotonic()-t
        print(f"[{now()}] [{physical}/{total}] {win} · {arm} · {label} | {secs:.0f}s | 预计剩余 {secs*(total-physical)/physical:.0f}s",flush=True)
    with TemporaryDirectory(dir=dest.parent,prefix=".cell-") as tmp,threadpool_limits(limits=1,user_api="blas"),threadpool_limits(limits=threads,user_api="openmp"):
        stage=Path(tmp)/"sealed";stage.mkdir()
        for part,bound,z in parts:
            z=z.copy();z["partition"]=part; z["window_id"]=win
            meta=z[[c for c in META if c in z]].copy()
            shocks={k:z for k in ("base",)}
            if arm in SHOCK and not split:
                # 用同一原始双边、同场、同一模型重推，绝非重排旧分。原报价、实水账保持独立。
                for k,delta in list(SCEN.items())[1:]:
                    # Standalone/family callers can supply the original matched two-sided quote without a precomputed opposite.
                    quoted = z if "opp_hk_odds" in z else b4.contract_quotes(z)
                    raw,calc=b4.shock(quoted,"both_opposite",delta,42,return_features=True)
                    if "early_to_t20_water_delta" in raw:
                        raw["early_to_t20_water_delta"] = reprice_dynamic_water(quoted,raw)
                    # shock 内的同场总均值是基准值；让球 prior 也须看到本次变价后的同期总盘。
                    alt=b4.enrich(b4.contract_quotes(raw),recipes.THEORY)
                    need(alt.index.equals(z.index),"扰动行键漂移")
                    shocks[k]=alt
            for k,g in shocks.items():
                meta[k+"_hk"]=g.hk_odds.to_numpy()
                for c in P:meta[k+"_"+c]=np.nan
            for mk,months in plan(arm):
                tr=split_history(dev,bound,months,mk); keep=z.mcat.isin(mk)
                extra_fold={}
                strict_prior=None
                if "corner_close_dev_sha256" in ident:
                    strict_prior=tr
                    tr=replace_corner_train(tr,STATE["close"],z,bound,months,mk,arm)
                    selected=ident["recipe"]["corner_close_markets"]
                    extra_fold=dict(strict_replaced_rows=int(strict_prior.market_key.isin(selected).sum()),
                                    close_training_rows=int(tr.market_key.isin(selected).sum()))
                if "extra_train_weight" in ident:
                    tr=append_extra_train(tr,STATE["extra"],z,bound,months,mk,arm)
                    e=tr.loc[tr._extra_training]
                    extra_fold=dict(extra_rows=len(e),extra_fixtures=int(e.match_id.nunique()),
                                    extra_effective_weight=len(e)*ident["extra_train_weight"])
                need(keep.any() and not set(tr.match_id)&set(z.loc[keep,"match_id"]),"同场跨训练/测试或市场为空")
                key=part+"_"+"-".join(mk); sub=stage/key;sub.mkdir()
                if merge:
                    models,hist,spec=load_families(dest/key,ident,threads)
                    write(sub/"head.json",spec)
                else:
                    models,hist=train_head(tr,cols,arm,seeds,sub,smoke,threads,STATE["device"],progress,bound,
                                            only_family=family,**({"strict_prior":strict_prior} if strict_prior is not None else {}))
                if not split:
                    for k,g in shocks.items():
                        pred=infer(models,hist,g.loc[keep],arm,cols,threads)
                        meta.loc[keep,[k+"_"+c for c in P]]=pred
                proofs.append(dict(**extra_fold,part=part,markets=mk,months=months,rows=len(tr),cut=bound.isoformat(),
                    earliest=tr._ready.min().isoformat(),latest=tr._ready.max().isoformat(),
                    train_seasons=sorted(tr.season.unique()),eval_rows=int(keep.sum())))
                del models
            if not split:
                for k in shocks:legality(meta[[k+"_"+c for c in P]].to_numpy(),meta.legal_mask)
                out_parts.append(meta)
                if merge:
                    meta.to_parquet(stage/("history_oof.parquet" if part=="history" else "oof.parquet"),index=False)
        if split:
            files={k:sha(stage/k) for k in sorted(family_files(ident,family))}
            need(physical==total,"单族训练次数偏离计划")
            rec=dict(identity=ident,family=family,physical_fits=physical,files=files,
                     audit_env={"library":version(family),"requested_device":STATE["device"] if family=="xgboost" else "cpu"})
            if "extra_train_weight" in ident:rec.update(extra_source=STATE["extra_proof"],folds=proofs)
            publish_shard(stage,dest,shard_name,rec)
            return rec
        if merge:physical=sum(r["physical_fits"] for r in shards.values())
        pd.concat(out_parts,ignore_index=True).to_parquet(stage/"predictions.parquet",index=False)
        info=psutil.Process().memory_info()
        rec=dict(identity=ident,physical_fits=physical,folds=proofs,water_sensitive=arm in SHOCK,
            price_perturbation="paired +/-0.03HK opposite sides; fixed historical covariates",valid_rows=len(valid),
            policy_history=("continuous Dev OOF; freeze separate" if warm=="continuous_oof" else
                            "independent prior 61d forward packet" if warm else "cold diagnostic only"),
            training_on_stress=False,illegal_mass=0,seconds=round(time.monotonic()-t,2),
            peak_rss_mib=round(getattr(info,"peak_wset",info.rss)/2**20),
            audit_env={k:version(k) for k in ("lightgbm","xgboost","numpy","pandas","pyarrow",*(("catboost",) if arm in (ARMS[2],ARMS[4]) else ()))},
            files={p.relative_to(stage).as_posix():sha(p) for p in sorted(stage.rglob("*")) if p.is_file()})
        if "extra_train_weight" in ident:rec["extra_source"]=STATE["extra_proof"]
        need(physical==total,"训练物理次数偏离计划")
        if merge:
            for f,shard in shards.items():
                rec["files"].update(shard["files"])
                name=f"family_{f}.receipt.json";rec["files"][name]=sha(dest/name)
            rec["merge_fits"]=0
            publish_shard(stage,dest,"receipt.json",rec)
        else:
            write(stage/"receipt.json",rec);stage.rename(dest)
    return rec

def keyset(f):
    return set(f[KEY].itertuples(index=False,name=None))

def paired_overlap(a,b):
    x,y=keyset(a),keyset(b);n=min(len(x),len(y))
    return dict(n_base=len(x),n_shock=len(y),common=len(x&y),
                jaccard=len(x&y)/len(x|y) if x|y else None,
                turnover=1-len(x&y)/n if n else None,added=len(y-x),lost=len(x-y))

def top(z,score):
    # 同场只留第一名；固定覆盖用 ceil，按键确定性破平，不根据赛果破平。
    if not len(z):return z
    q=z.assign(__score=np.asarray(score)).sort_values(["__score",*KEY],ascending=[False]+[True]*len(KEY),kind="stable")
    q=q.drop_duplicates("match_id");return q.head(max(1,int(np.ceil(.10*len(q)))))

def diagnostics(z):
    if not len(z):return dict(rows=0,fixtures=0,spearman_ic=None,brier=None,logloss=None,top10_pure_u=None,top10_unbeaten=None,max_illegal_mass=None)
    p=z[["base_"+c for c in P]].to_numpy(); mask=z.legal_mask.to_numpy(np.int64)
    p=legality(p,mask); y=np.searchsorted(U,z.unit);ev=p@U; upper=top(z,ev)
    ic=pd.Series(ev).rank().corr(pd.Series(z.unit.to_numpy()).rank()) if np.unique(ev).size>1 and z.unit.nunique()>1 else np.nan
    return dict(rows=len(z),fixtures=z.match_id.nunique(),spearman_ic=float(ic) if pd.notna(ic) else None,
        brier=float(((p-np.eye(5)[y])**2).sum(1).mean()),logloss=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-15)).mean()),
        top10_n=len(upper),top10_pure_u=float(upper.unit.sum()),top10_unbeaten=float(upper.unit.ge(0).mean()),
        max_illegal_mass=float(np.where(~bits(mask),p,0).sum(1).max()),crown_parent_rows=int(z.has_crown_parent.sum()))

def add_forecast(rows,z,arm,win,tag):
    for market in ("all",*SECTORS):
        part=z if market=="all" else z[z.mcat.eq(market)]
        for book in ("all","Bet365","Titan_365","Titan_Crown","model_derived",
                     "model_derived_crown","model_derived_no_crown"):
            if book.startswith("model_derived_"):
                group=part[part.quote_bookmaker.eq("model_derived")&part.has_crown_parent.eq(book=="model_derived_crown")]
            else:group=part if book=="all" else part[part.quote_bookmaker.eq(book)]
            rows.append(dict(arm=arm,window=win,ledger=tag,market=market,source=book,**diagnostics(group)))


def daycap(picks,weekly):
    # 不看后续赛果或未来候选；按真实波次先到先出，每周上限，不强凑固定单量。
    if picks.empty:return picks
    a=picks.sort_values(["decision_at","risk_or_ev",*KEY],ascending=[True,False]+[True]*len(KEY),kind="stable")
    week=pd.to_datetime(a.sales_day,utc=True).dt.tz_localize(None).dt.to_period("W-SUN")
    return a.loc[a.groupby(week).cumcount().lt(weekly)]

def is_true_observed(df):
    """纯真盘池严格排除无时间戳收盘代理行，仅保留原生观测 tick。"""
    if not {"fixture_uses_close_proxy","quote_price_kind"}<=set(df):
        return pd.Series(False,index=df.index)  # 旧烟测没有证据，不声称真盘。
    return (df.price_origin.eq("observed") & df.fixture_uses_close_proxy.eq(False)
            & df.quote_price_kind.eq("observed_tick")).fillna(False)


def rank_values(pool,mode):
    ev=pool.ev_unit.to_numpy(np.float64)
    p=pool[P].to_numpy(np.float64)
    if mode=="risk":
        return ev/np.sqrt(np.maximum(p@(U**2)-ev**2,1e-12))
    nb=p[:,2:].sum(1)
    if mode=="p_nb":return nb
    need(mode in recipes.GRID_RANKINGS and mode!="ev","未知混合排序")
    return ev+float(mode)*nb

def ranked_gates(frame,floors,modes):
    """资格、原 EV 成熟历史分位、可见场数走权威合同；只有同波通过门槛后的优先顺序可变。"""
    days,q,cap=recipes.POLICY["days"],BASEGATE[1],BASEGATE[2]
    for floor in floors:
        replay=_LiveReplay(frame,ev_floor=floor,water_min=recipes.POLICY["hk_min"])
        thresholds=replay.thresholds(days,None,(q,))[q] if len(replay.pool) else ()
        for mode in modes:
            pool=replay.pool
            if pool.empty:
                yield (floor,mode),np.empty(0,dtype=np.int64)
                continue
            if mode!="ev":
                pool=pool.assign(_rank=rank_values(pool,mode)).sort_values(
                    ["decision_at","_rank","ev_unit","match_id","opportunity_key"],
                    ascending=[True,False,False,True,True],kind="stable")
            # 波次边界不动，逐行 EV/ID 同步随排名移动；绝不以排名分数替换门槛或成熟历史分数。
            waves=(*replay.waves[:3],pool.ev_unit.to_numpy(np.float64),pool.match_id.to_numpy(np.int64))
            pos=_fast_pick(waves,thresholds,np.inf,floor,">=",True,"ev_only",replay.visible,cap,None)
            yield (floor,mode),pool.rowid.to_numpy(np.int64)[pos]

def grid_progress(label,n,total,start):
    elapsed=time.monotonic()-start
    eta=f"{elapsed*(total-n)/n:.0f}s" if n else "待首窗"
    print(f"[{now()}] [{n}/{total}] {label} · 零拟合策略网格 | 预计剩余 {eta}",flush=True)

def collect_grid(packet,probs,bag):
    q=packet.reset_index(drop=True)
    mirrored=gates.replay_frame(q,probs)
    for scope,sub in (("all",mirrored),("observed_only",mirrored.loc[is_true_observed(q)])):
        for (floor,mode),ids in ranked_gates(sub,recipes.EV_FLOORS,recipes.GRID_RANKINGS):
            pick=q.loc[ids]
            pick=pick.loc[pick.partition.eq("evaluation")].copy()
            pick["pnl_w"]=settlement_pnl(pick.unit,pick.hk_odds)
            bag.setdefault((scope,floor,mode),[]).append(pick)

def grid_rows(bag,title,weeks,pressure):
    rows={"all":[],"observed_only":[]}
    for (scope,floor,mode),parts in bag.items():
        picks=pd.concat(parts,ignore_index=True)
        need(not picks.match_id.duplicated().any(),"网格跨窗口重复计数")
        dev=picks[picks.season.ne("2026-27")];st=policy.stats(picks[picks.season.eq("2026-27")])
        exposure=(f"{st['n']}单 · {st['pure']:+g}纯U / {st['w']:+.2f}实水" if pressure else "未运行 freeze")
        name="纯单位期望" if mode=="ev" else "不败概率" if mode=="p_nb" else f"期望+{mode:g}×不败概率"
        rows[scope].append(guard.row15(f"{title} · EV>{floor:g} · {name}",dev,max(1,weeks[scope]),exposure))
    return rows

def policy_packet(q,variant="base",risk=False,*,include_history=False):
    q=q.copy().reset_index(drop=True)
    probs=q[[variant+"_"+c for c in P]].to_numpy()
    q["hk_odds"]=q[variant+"_hk"].to_numpy()
    # 镜像前处理完整双边，纯真盘再独立建池，绝不对已选全池事后删行。
    f=gates.replay_frame(q,probs)
    q["risk_or_ev"]=rank_values(f,"risk") if risk else f.ev_unit.to_numpy(copy=True)
    out={}
    for scope in ("all","observed_only"):
        # 用原包按 rowid 确认真假，保持同一波次和候选行。
        sub=f if scope=="all" else f.loc[is_true_observed(q).reindex(f.index)]
        if risk:ids=next(ranked_gates(sub,[BASEGATE[0]],["risk"]))[1]
        else:ids=gates.pick_gates(sub,[BASEGATE])[BASEGATE] if len(sub) else []
        pp=q.loc[ids]
        pp=(pp if include_history else pp[pp.partition.eq("evaluation")]).copy()
        pp["pnl_w"]=settlement_pnl(pp.unit,pp.hk_odds)
        out[scope]=pp
    return out

def markdown(table):
    # 不依赖 tabulate；保留完整列序。
    if table.empty:return "无"
    def fmt(x):
        if pd.isna(x):return "—"
        return (f"{x:.2f}".rstrip("0").rstrip(".") if isinstance(x,(float,np.floating)) else str(x)).replace("|","／").replace("\n"," ")
    return "\n".join(["| "+" | ".join(map(str,table.columns))+" |","|"+"|".join(["---"]*len(table.columns))+"|",
                      *["| "+" | ".join(fmt(x) for x in r)+" |" for r in table.itertuples(index=False,name=None)]])

def jsonrows(f):
    return json.loads(f.to_json(orient="records",force_ascii=False,double_precision=9))

def baselines():
    root=DATA/"v34_true_t20_baseline_6w_v1/formal"
    rec=json.loads((root/"evaluation/receipt.json").read_bytes())
    need(set(p.name for p in root.iterdir() if p.is_dir() and p.name not in ("evaluation","freeze"))==set(SIX),"V34 六窗不同")
    need(tuple(rec["identity"]["windows"])==SIX,"已保存V3.4窗口身份不符")
    active=ROOT/"model/registry/deployments/active.json"
    need(old.text_signed(active,"9fa28881b2d6a3cca3cf278d06808ce19d682d0039589adfcf60977c87bdc2ac"),"现役签名变更")
    rows=[]
    for name in ("all15.csv","observed6.csv"):
        p=root/"evaluation"/name;need(sha(p)==rec["files"][name],"V3.4 基准改动")
        f=pd.read_csv(p); one=f[f.iloc[:,0].str.startswith("V3.4")]
        need(len(one)==1,"V3.4 参照不唯一");r=one.iloc[0].to_dict();r[f.columns[0]]+="〔旧V1同六窗；非同盘口 A/A〕";rows.append(r)
    v1_out = DATA / gates.OUT.name
    v1_extra = DATA / gates.EXTRA.parent.name / gates.EXTRA.name
    old_out, old_extra = gates.OUT, gates.EXTRA
    gates.OUT, gates.EXTRA = v1_out, v1_extra
    try:
        v1_path=v1_out/"all15.csv";v1rec=json.loads((v1_out/"receipt.json").read_bytes())
        need(sha(v1_path)==v1rec["files"]["all15.csv"],"旧V1压力汇总签名错误")
        v1=pd.read_csv(v1_path);v1row=v1[v1.iloc[:,0].eq("Part 2 · α=0 · EV>0.10 / q70 / Cap30%")]
        need(len(v1row)==1,"V1冻结压力档缺失")
        inputs={};dev,recs,manifest=gates.load_predictions(inputs)
    finally:
        gates.OUT, gates.EXTRA = old_out, old_extra
    # 复用完整31窗 V1 OOF 的成熟历史，然后只统计共同6窗；不能从31窗汇总倒推。
    p=dev[old.NARROW_PROBS].to_numpy(); f=gates.replay_frame(dev,p); vrows=[]
    for scope in ("all","observed_only"):
        # 封存 V1 没有新代来源列，其已验签的原生池只在独立旧代参照上使用。
        v=f if scope=="all" else f.loc[dev.price_origin.eq("observed")]
        ids=gates.pick_gates(v,[BASEGATE])[BASEGATE]
        picks=dev.loc[ids];picks=picks[picks.window_id.isin(SIX)]
        subset=dev[dev.window_id.isin(SIX)]
        den=policy.source_denoms(subset)[scope]["weeks"]
        label="旧V1 51列，期望>0.10〔同六窗；旧底表〕"
        row=guard.row15(label,picks,den,v1row.iloc[0,-1])
        vrows.append(row if scope=="all" else dict(zip(report.OBS,[label,len(picks),row["不败率"],row["纯 unit"],row["实水 PnL"],row["实际 ROI"]])))
    return rows,vrows,dict(active_sha256=sha(active),v34_evaluation_receipt_sha256=sha(root/"evaluation/receipt.json"),
            v1_files_verified=len(inputs),v1_partition_manifest=sha(v1_extra/"evaluation/receipt.json"))


# Historical V1 reference receipt, pinned separately from its neighbouring CSV files.
REFERENCE_31_SHA = "383dce255f6b6a8df93fb663aa4715243e7be2e93560c36a9a0257b094f3fd0d"


def reference_31(folder, wins):
    path=folder/"receipt.json"
    if not path.is_file():
        return None
    need(sha(path)==REFERENCE_31_SHA, "31窗51F历史参照回执签名不符")
    rec=json.loads(path.read_bytes())
    need(rec["planned_windows"]==31 and set(rec["active_windows"])==set(wins)-{"freeze"}
         and rec["anchor"]=="PASS" and rec["illegal_mass"]==0 and not rec["pressure_for_selection"],
         "31窗51F历史参照口径不符")
    result=[]
    for name in ("all15.csv","observed6.csv"):
        if not (folder/name).is_file():
            return None
        need(sha(folder/name)==rec["files"][name], "31窗51F历史参照文件不符")
        table=pd.read_csv(folder/name)
        rows=table.loc[table.iloc[:,0].eq("Part 2 · α=0 · EV>0.10 / q70 / Cap30%")]
        need(len(rows)==1, "31窗51F固定参照缺失或重复")
        row=rows.iloc[0].to_dict()
        row[table.columns[0]]="历史51F · 旧底表/同28个有效月，非同母表对照"
        result.append(row)
    return result


def replay_batches(packets, continuous):
    if not continuous:
        for w,q in packets:
            yield (w,),q
        return
    dev=[]; frozen=None
    for w,q in packets:
        need(len(q)>0 and q.partition.eq("evaluation").all() and q.window_id.eq(w).all(),
             "连续OOF只收当前验证折")
        if w=="freeze":
            need(frozen is None and q.season.eq("2026-27").all(),"重复freeze或压力混季")
            frozen=q
        else:
            need(w in dual.WINDOWS and q.season.eq(w[:7]).all() and
                 q.kickoff_utc.dt.strftime("%Y-%m").eq(w[-7:]).all(), "验证月与签名不符")
            dev.append((w,q))
    if dev:
        windows=tuple(sorted(w for w,_ in dev))
        q=pd.concat([part for _,part in dev],ignore_index=True).sort_values("decision_at",kind="stable").reset_index(drop=True)
        need(not q.duplicated(KEY).any() and not q[["match_id","window_id"]].drop_duplicates().match_id.duplicated().any(),
             "跨窗口重复机会或比赛")
        yield windows,q
    if frozen is not None:
        yield ("freeze",),frozen


def selected_window(picks, win, weekly=None):
    # Charge previous picks from this sales week first, even if their evaluation month/year differs.
    if weekly is not None:
        picks=daycap(picks,weekly)
    mask=picks.partition.eq("evaluation")
    if "window_id" in picks:
        mask&=picks.window_id.eq(win)
    return picks.loc[mask]


def evaluation(args,arms,wins):
    out=args.out_root; tables={k:[] for k in ("all15","observed6","forecast","perturbation","frontier","quarter","pressure")}
    with_grid=getattr(args,"policy_grid",False)
    grid_start=time.monotonic();n_grid=len(arms)*len(wins)
    if with_grid:
        tables.update(grid_all15=[],grid_observed15=[],grid_observed6=[])
        grid_progress("启动",0,n_grid,grid_start)
    continuous=not_cold(args)=="continuous_oof"
    full=not args.smoke and not continuous and set(wins)==set(SIX)|{"freeze"}
    full31=not args.smoke and continuous and set(wins)=={w for w in dual.WINDOWS if not w.endswith("-08")}|{"freeze"}
    cells={}
    ref_status="未加载：分片/冒烟不引用正式六窗成绩"; refs={}
    import pyarrow.parquet as pq
    source_sig=json.loads((args.source/"dev/receipt.json").read_bytes())
    available=pq.ParquetFile(args.source/"dev/rows.parquet").schema.names
    if getattr(args,"phase2b_sidecar",None):
        source_sig["phase2b_sha256"]=phase2b.receipt(args.phase2b_sidecar,"dev",source_sig["files"]["rows.parquet"])["parquet_sha256"]
        need(source_sig["phase2b_sha256"]==args.phase2b_sha,"评估旁表签名已变更")
        available+=list(recipes.PHASE2B_ADDS)
    if not args.smoke:
        validate_builder(source_sig,"dev")
        if continuous:
            need(sha(args.source/"dev/rows.parquet")==source_sig["files"]["rows.parquet"],"连续开发底表签名不符")
    pressure_sig=None
    if continuous and "freeze" in wins:
        pressure_sig=json.loads((args.source/"stress/receipt.json").read_bytes())
        if not args.smoke:
            validate_builder(pressure_sig,"stress")
            need(sha(args.source/"stress/rows.parquet")==pressure_sig["files"]["rows.parquet"],"冻结底表签名不符")
    for arm in arms:
        by_scope={"all":[],"observed_only":[]};dens={"all":[],"observed_only":[]}
        aggregate=[];grid={}
        sec=source_sig["schema"]
        def packets():
            for win in wins:
                path=out/arm/win;ident=identity(arm,win,args.smoke,not_cold(args),source_sig,available,getattr(args,"seeds",None),getattr(args,"ref_card_sha256",None),getattr(args,"extra_sha",None),getattr(args,"close_sha",None))
                if win=="freeze":
                    msg=pressure_sig or json.loads((args.source/"stress/receipt.json").read_bytes())
                    if not args.smoke and pressure_sig is None:validate_builder(msg,"stress")
                    need(msg["schema"]==source_sig["schema"],"开发与压力来源口径不一")
                    ident["pressure"]=source_rows_sha(msg)
                    if "phase2b_sha256" in ident:
                        ident["pressure_phase2b_sha256"]=phase2b.receipt(args.phase2b_sidecar,"stress",msg["files"]["rows.parquet"])["parquet_sha256"]
                        need(ident["pressure_phase2b_sha256"]==args.pressure_phase2b_sha,"评估冻结旁表签名已变更")
                rec=verify_cell(path,ident);cells[f"{arm}/{win}"]=sha(path/"receipt.json")
                q=pd.read_parquet(path/"predictions.parquet"); z=q[q.partition.eq("evaluation")].copy()
                need(len(z)==rec["valid_rows"] and z.match_id.dtype==np.int64,"分片行数或 ID 错误")
                if win=="freeze":need(z.season.eq("2026-27").all(),"压力混季")
                else:need(z.season.ne("2026-27").all(),"开发混入压力")
                yield win,q
        for batch_windows,q in replay_batches(packets(),continuous):
            regular=policy_packet(q,include_history=True)
            risk=policy_packet(q,risk=True,include_history=True)
            alt={v:policy_packet(q,v,include_history=True) for v in ("plus","minus")} if arm in SHOCK else {}
            if with_grid:
                collect_grid(q.assign(hk_odds=q.base_hk),q[["base_"+c for c in P]].to_numpy(),grid)
                grid_progress(f"{batch_windows[-1]} · {arm}",len(cells),n_grid,grid_start)
            # Charge every cap on the complete authoritative stream once, then report monthly rows.
            capped={(sc,name,cap):daycap(picks,cap) if cap is not None else picks
                    for name,stream in (("标准期望>0.10",regular),("按期望/波动比排序",risk))
                    for sc,picks in stream.items() for cap in (None,11,8,6)}
            for win in batch_windows:
                tag="只读压力" if win=="freeze" else "开发验证"
                z=selected_window(q,win)
                if win!="freeze":aggregate.append(z)
                add_forecast(tables["forecast"],z,arm,win,tag)
                pp={sc:selected_window(sel,win) for sc,sel in regular.items()}
                for scope,base in pp.items():
                    if win!="freeze":
                        den=z if scope=="all" else z[is_true_observed(z)]
                        dens[scope].append(den.sales_day)
                    by_scope[scope].append(base)
                    for strategy in ("标准期望>0.10","按期望/波动比排序"):
                        for cap in (None,11,8,6):
                            b=selected_window(capped[scope,strategy,cap],win)
                            m=policy.stats(b)
                            tables["frontier"].append(dict(arm=arm,window=win,ledger=tag,pool=scope,ranking=strategy,
                                weekly_max=cap,n=len(b),unbeaten=m["unb"],pure_u=m["pure"],water_w=m["w"],pure_dd=m["dd"],water_dd=m["wdd"]))
                    # 同已选注的理论退四分之一档：客队让球原线按客队视角存储，先与主队视角的 shift_line 统一方向再核差。
                    is_away_hcap = base.kind.eq("hcap") & base.side_tag.eq("away") if ("kind" in base and "side_tag" in base) else False
                    eff_shift = base.shift_line.where(~is_away_hcap, -base.shift_line)
                    h=eff_shift.sub(base.line).abs().sub(.25).abs().lt(1e-8)&base.shift_unit.isin(U)
                    tables["quarter"].append(dict(arm=arm,window=win,ledger=tag,pool=scope,n=len(base),eligible=int(h.sum()),
                        mean_original_hk=float(base.hk_odds.mean()) if len(base) else None,
                        estimated_mean_shifted_hk=float(base.loc[h,"shift_hk"].mean()) if h.any() else None,
                        base_pure_u=float(base.unit.sum()),projected_pure_u=float(base.unit.where(~h,base.shift_unit).sum()),
                        note="同选单退0.25档的纯单位投影；不虚构成交水位、报价或实水"))
                if arm in SHOCK:
                    for name in ("plus","minus"):
                        for sc in pp:
                            part=z if sc=="all" else z[is_true_observed(z)]
                            a=top(part,part[["base_"+c for c in P]].to_numpy()@U)
                            b=top(part,part[[name+"_"+c for c in P]].to_numpy()@U)
                            tables["perturbation"].append(dict(arm=arm,window=win,ledger=tag,pool=sc,scenario=name,
                                selection=paired_overlap(pp[sc],selected_window(alt[name][sc],win)),equal_top_k=paired_overlap(a,b)))
        if aggregate:add_forecast(tables["forecast"],pd.concat(aggregate,ignore_index=True),arm,"selected_dev_total","所选开发窗汇总")
        for sc,parts in by_scope.items():
            bets=pd.concat(parts,ignore_index=True)
            st=policy.stats(bets[bets.season.eq("2026-27")])
            exposure=(f"{st['n']}单 · {100*st['unb']:.2f}% · {st['pure']:+g}U / {st['w']:+.2f}W"
                if st["n"] else ("0单" if "freeze" in wins else "未运行 freeze"))
            tables["pressure"].append(dict(arm=arm,pool=sc,evaluated="freeze" in wins,description=exposure))
            d=bets[bets.season.ne("2026-27")]
            if not dens[sc]:continue
            weeks=pd.to_datetime(pd.concat(dens[sc])).dt.to_period("W-SUN").nunique()
            label=arm+(" · 旧源仅烟测" if args.smoke else " · 无时戳收盘代理诊断" if sec==PROXY else " · 供应商T−20七季")
            if arm==ARMS[0]:label+="〔研究锚：球角48月、牌36月双树；非冻结牌专头复刻〕"
            if not not_cold(args):label+="〔冷启动，不是正式策略对照〕"
            row=guard.row15(label,d,max(1,weeks),exposure)
            tables["all15" if sc=="all" else "observed6"].append(row if sc=="all" else dict(zip(report.OBS,[label,len(d),row["不败率"],row["纯 unit"],row["实水 PnL"],row["实际 ROI"]])))
        if grid:
            # 绝不把压力周加入开发分母，或以没跑压力代替零出单。
            weeks={sc:(pd.to_datetime(pd.concat(days)).dt.to_period("W-SUN").nunique() if days else 0)
                   for sc,days in dens.items()}
            rows=grid_rows(grid,arm+" · "+sec+(" · 仅烟测" if args.smoke else "")+
                           ("" if not_cold(args) else " · 冷启动诊断"),weeks,"freeze" in wins)
            tables["grid_all15"].extend(rows["all"]);tables["grid_observed15"].extend(rows["observed_only"])
            tables["grid_observed6"].extend(dict(zip(report.OBS,[row[k] for k in (
                "方案 / 版本","注数","不败率","纯 unit","实水 PnL","实际 ROI")])) for row in rows["observed_only"])
    if full:
        v34,v1,refs=baselines()
        tables["all15"].extend([v34[0],v1[0]]);tables["observed6"].extend([v34[1],v1[1]])
        if with_grid:tables["grid_all15"].extend([v34[0],v1[0]])
        ref_status="已验签：V3.4 现役、V1 EV>0.10，全为相同六窗；旧代盘口，不冒充同母表"
    if full31:
        comparator=reference_31(DATA/gates.OUT.name,wins)
        if comparator is not None:
            tables["all15"].append(comparator[0]); tables["observed6"].append(comparator[1])
            if with_grid:tables["grid_all15"].append(comparator[0])
            refs={"historical_51f_receipt_sha256":REFERENCE_31_SHA}
            ref_status="已验签51F历史参照，同月、旧底表，不是同母表A/A"
        else:
            ref_status="未加载：本机没有完整51F历史参照；不影响本次连续OOF"
    out.mkdir(exist_ok=True,parents=True)
    dest=out/("evaluation_grid" if with_grid else "evaluation"); facts=dict(policy_grid=with_grid,cells=cells,recipes={a:V4_REBUILD_6W[a] for a in arms},baselines=refs,baseline_status=ref_status,
        partial=not (full or full31),history=("连续开发OOF；freeze独立只读" if continuous else
            "隔离的61天前置模型出样本分数" if not_cold(args) else "冷启动，不与正式历史混用"),
        pressure_for_selection=False,source_schema=source_sig["schema"],smoke=args.smoke)
    if dest.exists():
        oldrec=json.loads((dest/"receipt.json").read_bytes())
        need(oldrec["identity"]==facts and all(sha(dest/k)==v for k,v in oldrec["files"].items()),
             "评估已存在但合同不同；先收齐分片再使用新的评估路径")
        return
    with TemporaryDirectory(dir=out,prefix=".eval-") as tmp:
        stage=Path(tmp)/"sealed";stage.mkdir();result={}
        for name,rows in tables.items():
            f=pd.DataFrame(rows,columns=stress_cards.NEW if name in ("all15","grid_all15","grid_observed15") else report.OBS if name in ("observed6","grid_observed6") else None)
            result[name]=jsonrows(f);f.to_csv(stage/(name+".csv"),index=False,encoding="utf-8-sig")
        write(stage/"report.json",dict(**facts,tables=result))
        (stage/"report.md").write_text(("# 连续OOF独立验证" if continuous else "# 六窗独立验证")+"\n\n"+ref_status+"。压力季只读。\n\n"+
            "全池与真实来源池分别重新选单。小数为比例，正式15列的百分率按原模板。\n\n"+
            "\n\n".join("## "+n+"\n\n"+markdown(pd.DataFrame(items)) for n,items in result.items()),encoding="utf-8")
        write(stage/"receipt.json",dict(identity=facts,files={p.name:sha(p) for p in stage.iterdir()}));stage.rename(dest)
    print(f"[{now()}] [1/1] 已发布评估：{dest}",flush=True)

def not_cold(args):
    return "continuous_oof" if getattr(args,"continuous_oof",False) else not args.cold_diagnostic

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arms",default=",".join(ARMS));ap.add_argument("--windows",default=",".join([*SIX,"freeze"]))
    ap.add_argument("--source",type=Path,default=DATA/"v4_true_t20_native_strict7_v4")
    ap.add_argument("--train-corner-close-dev",type=Path,help="仅全特征权威Close重放完成后供两训练替换臂使用")
    ap.add_argument("--train-extra-dev",type=Path,help="仅补行实验臂消费固定签名 proxy Dev，不参与验证")
    ap.add_argument("--ref-card-counts",type=Path,help="训练专用每场成熟实发有效牌 Parquet，仅 RefRelative")
    ap.add_argument("--ref-card-sha256",help="独立预先登记的 sidecar SHA-256")
    ap.add_argument("--phase2b-sidecar",type=Path,help="独立签名的新特征旁表根目录")
    ap.add_argument("--out-root",type=Path,required=True);ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--threads",type=int,default=6);ap.add_argument("--xgb-device",choices=("auto","cuda","cpu"),default="auto")
    modes=ap.add_mutually_exclusive_group()
    modes.add_argument("--families",help="仅训练指定树族（逗号分隔），不生成正式 OOF")
    modes.add_argument("--merge-families",action="store_true",help="原地验签并用全族权重合并推理；不训练")
    ap.add_argument("--seeds",type=parse_seeds,help="覆盖配方种子列表，例如 42,2024；使用独立输出目录")
    ap.add_argument("--smoke",action="store_true");ap.add_argument("--eval-only",action="store_true")
    ap.add_argument("--policy-grid",action="store_true",help="相同已验签 OOF 重放四个 EV 门槛×五种排序；使用 --eval-only 即零拟合")
    memory=ap.add_mutually_exclusive_group()
    memory.add_argument("--continuous-oof",action="store_true",help="每窗仅拟合验证折；跨月按 OOF 时轴重放，压力隔离")
    memory.add_argument("--cold-diagnostic",action="store_true",help="跳过独立前置61日记忆；只可作诊断，不作为标准60日历史")
    ap.add_argument("--accept-history-fits",action="store_true",
                    help="确认独立前置样本外评分另需与正式模型相同数量的拟合；不读未来、不静默使用预算")
    args=ap.parse_args(argv);arms=parse_subset(args.arms,V4_REBUILD_6W);wins=parse_windows(args.windows,args.source)
    require_ref=any(V4_REBUILD_6W[a].get("ref_relative") for a in arms)
    require_extra=any(V4_REBUILD_6W[a].get("extra_train_weight",0)>0 for a in arms)
    require_close=any(V4_REBUILD_6W[a].get("corner_close_markets") for a in arms)
    require_phase2b=any(set(recipes.PHASE2B_ADDS)&set(V4_REBUILD_6W[a]["features"]) for a in arms)
    # 三路都是单变量干预，不能静默忽略不匹配参数或拼接不同合同。
    need(sum((require_extra,require_close,require_phase2b))<=1,"补行、Close、Phase2B 实验互斥，请分别运行")
    need(require_extra==(args.train_extra_dev is not None),"补行臂与 --train-extra-dev 必须匹配")
    need(require_close==(args.train_corner_close_dev is not None),"Close臂与 --train-corner-close-dev 必须匹配")
    need(require_phase2b==(args.phase2b_sidecar is not None),"新增列臂与 --phase2b-sidecar 必须匹配")
    if require_extra or require_close or require_phase2b:
        base=json.loads((args.source/"dev/receipt.json").read_bytes())
        need(base["schema"]==STRICT and base["role"]=="dev","实验输入须配严格开发季主表")
        if require_extra:
            args.extra_sha=extra_source_receipt(args.train_extra_dev)["files"]["rows.parquet"]
        if require_close:
            args.close_sha=corner_close_receipt(args.train_corner_close_dev,base)["files"]["corner_close_dev.parquet"]
        if require_phase2b:
            args.phase2b_sha=phase2b.receipt(args.phase2b_sidecar,"dev",base["files"]["rows.parquet"])["parquet_sha256"]
            if "freeze" in wins:
                pressure=json.loads((args.source/"stress/receipt.json").read_bytes())
                need(pressure["schema"]==STRICT and pressure["role"]=="stress","冻结表角色或口径错误")
                args.pressure_phase2b_sha=phase2b.receipt(args.phase2b_sidecar,"stress",pressure["files"]["rows.parquet"])["parquet_sha256"]
    need(require_ref==(args.ref_card_sha256 is not None) and
         (args.ref_card_counts is not None)==(require_ref and not args.eval_only),
         "RefRelative 需明确提供签名训练 sidecar；仅验签复评只需 SHA；其他实验臂无需额外输入")
    need(args.workers>=1 and args.threads>=1,"线程数非法")
    need(not args.policy_grid or args.eval_only,"--policy-grid 仅允许 --eval-only，以免意外开启正式训练")
    args.source=args.source.resolve();args.out_root=args.out_root.resolve()
    extra_protected=(args.train_extra_dev.resolve().parent.parent,) if require_extra else ()
    if require_close:extra_protected+=(args.train_corner_close_dev.resolve().parent,)
    if require_phase2b:extra_protected+=(args.phase2b_sidecar.resolve(),)
    for protected in (DATA/"v4_true_t20_native_v1",DATA/"v4_t20_card_window_and_51f_v1",args.source,ROOT,MAIN/"model",*extra_protected):
        need(not args.out_root.is_relative_to(protected.resolve()),"输出目录不能覆盖签名资产或仓库源码")
    if not wins:
        print("所选月份均已核实为0合格行，0拟合、无分片",flush=True)
        return
    if args.smoke:need(len(arms)<=2 and len(wins)==1,"短烟测仅允许1窗 / 至多2臂")
    selected={a:parse_subset(args.families,prior_recipe(a),"家族") if args.families is not None else [None] for a in arms}
    need(not args.eval_only or (args.families is None and not args.merge_families),"仅评估不与分族训练或合并混用")
    count=len(wins)*sum(len(plan(a))*(len(selected[a]) if args.families is not None else len(prior_recipe(a)))
                        *len(run_seeds(a,args.smoke,args.seeds)) for a in arms)
    if not (args.eval_only or args.merge_families):
        print(f"物理拟合：验证模型 {count} + 前置样本外历史 {count if not_cold(args) is True else 0}",flush=True)
        need(args.smoke or args.cold_diagnostic or args.continuous_oof or args.accept_history_fits,"额外前置拟合未获预算；如同意请显式 --accept-history-fits")
    if args.eval_only:evaluation(args,arms,wins);return
    jobs=[(arm,w,str(args.out_root),args.smoke,not_cold(args),args.seeds,f,args.merge_families)
          for w in wins for arm in arms for f in selected[arm]]
    start=time.monotonic();init=(str(args.source),args.smoke,args.threads,args.xgb_device)
    # 父/子进程统一按 worker 签名传参；所有可选位置始终明确占位。
    init+=(args.ref_card_counts,args.ref_card_sha256,
           args.train_extra_dev,getattr(args,"extra_sha",None),
           args.train_corner_close_dev,getattr(args,"close_sha",None),
           args.phase2b_sidecar,getattr(args,"phase2b_sha",None),getattr(args,"pressure_phase2b_sha",None))
    def done(i,rec):
        wall=time.monotonic()-start
        print(f"[{now()}] [{i}/{len(jobs)}] {rec['identity']['window']} · {rec['identity']['arm']} 完成 | {wall:.0f}s | 预计剩余 {wall*(len(jobs)-i)/i:.0f}s",flush=True)
    if args.workers==1:
        worker(*init)
        for i,j in enumerate(jobs,1):done(i,fit_cell(*j))
    else:
        pool=ProcessPoolExecutor(args.workers,initializer=worker,initargs=init)
        try:
            futures=[pool.submit(fit_cell,*j) for j in jobs]
            for i,future in enumerate(as_completed(futures),1):done(i,future.result())
        except BaseException:
            # 新版 Python 有公开 terminate_workers；旧解释器先终止存活子进程再退出。
            if hasattr(pool,"terminate_workers"):pool.terminate_workers()
            else:
                for proc in list(pool._processes.values()):proc.terminate()
                pool.shutdown(wait=True,cancel_futures=True)
            raise
        else:pool.shutdown(wait=True)

if __name__=="__main__":
    main()

"""六窗四臂：成熟历史收盘训练是否改善同一 T-20 验证。仅研究，禁止生产发布。"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

os.environ.setdefault("V4_RESEARCH_ROOT", "D:/euro_football_pipeline")
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits
from scripts import v4_t20_card_window_and_51f as baseline
from scripts import v4_true_t20_rebuild as replay
from scripts.v4_t20_quote_source import read_quotes, quote_map, universe, COHORT
from model.features.v4_missing_contract import finish_rows, NATIVE_NULLS
from model.features.history_buffer import HistoryEventBuffer
from model.features.v32_new_features import EVENT_EDGE_COLUMNS, compute_event_edge_features
from core.settlement import load_finished_fixtures, settle_contract_unit

MAIN = replay.MAIN
ROOT = replay.ROOT
OUT = MAIN / "artifacts/v4_t20_jitter_close_6w_v1"
SIX = tuple(baseline.SIX)
KEY = ["match_id", "market_key", "side_tag", "price_origin"]
PAIR = ["match_id", "market_key", "price_origin"]
ARMS = {"A": (False, 0.), "B": (False, .008), "C": (True, 0.), "D": (True, .008)}
UNIT = np.array([-1., -.5, 0., .5, 1.])
PROBS = list(baseline._FIVE_P)
EXP = "B04_B_5state_init_score"
b4 = baseline.b4
need = replay.need
sha = replay.sha
write = replay.write
# 非盘口状态必须逐值一致。盘口相关特征（含 F09 依赖当前场 1x2 隐含概率的比分状态偏移）在共享历史前缀上重新计算。
PRICE_FEATURES = {"tgt_margin_sharpe", "line_adv", "tgt_unit_mean", "water_edge_eff",
                  "mkt_water_skew", "imp_1x2_h_prob", "imp_1x2_d_prob", "imp_1x2_gap",
                  "xm_hcap_cor_dir", "xm_cor_to_goal", "xm_half_cor_ratio", "ev11_rate_edge",
                  "ev11_r5_edge", "sos_edge_all", "state_adj_event_edge",
                  "state_adj_corner_shift", "ad_event_edge"}
START = time.monotonic()
STATE = None


def log(done, total, msg):
    t = time.monotonic() - START
    eta = (total-done)*t/done if done else 0.
    print(f"[{time.strftime('%H:%M:%S')}] [{done}/{total}] {msg} | 已用 {t:.1f}s | ETA {eta:.0f}s", flush=True)


def dates(f):
    return pd.to_datetime(f, utc=True, format="mixed")


def keys_sha(f, cols):
    return hashlib.sha256(pd.util.hash_pandas_object(f[cols], index=False).values.tobytes()).hexdigest()


def frame_check(f, close=False):
    need(f.match_id.dtype == np.int64 and f.season.isin(COHORT).all() and not f.duplicated(KEY).any(), "Dev / ID / key")
    need(f.feature_missing_contract.eq(NATIVE_NULLS).all(), "wrong missing generation")
    ko, qt, de, rd = (dates(f[c]) for c in ("kickoff_utc", "quote_time", "_decision", "_ready"))
    need(de.eq(ko-pd.Timedelta(minutes=20)).all() and rd.ge(ko+pd.Timedelta(minutes=150)).all(), "decision/maturity")
    need(qt.notna().all() and (qt.lt(ko) if close else qt.le(de)).all(), "future/unknown quote")
    need(f.unit.isin(UNIT).all() and f.groupby(PAIR,sort=False).size().eq(2).all(), "unpaired/invalid settlement")
    need(f.hk_odds.gt(0).all(), "invalid HK")
    mask=b4.geometry(f)[2]
    need(np.array_equal(f.legal_mask.to_numpy(np.int64),mask) and (mask & (1<<np.searchsorted(UNIT,f.unit.to_numpy()))!=0).all(), "wrong legal geometry or label")
    need(f[replay.features()].equals(finish_rows(f,"live")[replay.features()]), "native-null mask differs")


class CloseReplay(replay.Replay):
    """同一 T−20 决策的非价格上下文；当前场历史训练报价仅取赛前末笔。"""
    def load(self, db, spine):
        super().load(db, spine)  # 仅沿用官方首发、主裁、赛程匹配；绝不复用 T−20 报价当作收盘。
        cut={int(fid): (pd.Timestamp(t)-pd.Timedelta(microseconds=1)).to_pydatetime()
             for fid,t in zip(spine.fixture_id,spine.kickoff_utc)}
        q, stats, self.stamps=read_quotes(db,cut)
        self.conflicts=Counter(stats)
        seas=dict(zip(spine.fixture_id,spine.season.map(replay.normalize_season)))
        self.priced=[]
        for i,(fid,v) in enumerate(q.items(),1):
            self.priced.extend(dict(r,season=seas[fid],confirmed_xi_at_cutoff=fid in self.xi,
                                    capture_price_match=False,independent_capture_at=None)
                               for r in universe(fid,v))
            if i%1000==0: log(i,len(q),"赛前末笔报价重放")
        return {fid:quote_map(v) for fid,v in q.items()}

    def finalize(self, f, db):
        # 不调用会将 close 时间强制拒为 T−20 晚价的旧 finalizer；保留两条真实时钟。
        f=f.loc[f.market_key.isin(replay.EXPECTED)].copy()
        f["match_id"]=f.match_id.astype(np.int64)
        p=pd.DataFrame(self.priced)
        p["match_id"]=p.match_id.astype(np.int64)
        p["line"]=np.round(p.line.to_numpy(float)*4)/4
        k=KEY+["line","season"]
        need(not f.duplicated(KEY).any() and not p.duplicated(KEY).any(),"ambiguous close keys")
        j=f.merge(p,on=k,how="left",validate="one_to_one",indicator=True,suffixes=("","_source"))
        need(j._merge.eq("both").all() and np.allclose(j.hk_odds,j.hk_odds_source,atol=1e-6,rtol=0),
             "close price not traceable to independent source")
        j=j.drop(columns=["_merge","hk_odds_source"])
        j["kickoff_utc"]=dates(j.kickoff_utc);j["quote_time"]=dates(j.quote_time)
        j["label_available_at"]=dates(j.label_available_at)
        j["decision_at"]=j.kickoff_utc-pd.Timedelta(minutes=20)
        for c in ("decision_as_of_utc","live_cutoff_utc","_decision","_when"):
            j[c]=j.decision_at
        j["_ready"]=j.label_available_at
        need(j.quote_time.lt(j.kickoff_utc).all() and j._ready.ge(j.kickoff_utc+pd.Timedelta(minutes=150)).all(),"close clock")
        j["quote_timing"]="historical_pre_kickoff_close_training_only"
        j["side"]=j.side_tag;j["bookmaker"]=np.where(j.price_origin.eq("observed"),"Bet365","model_derived")
        j["quote_bookmaker"]=j.bookmaker;j["source_bookmaker"]=j.bookmaker
        j["quote_timestamp"]=j.quote_time;j["snapshot_id"]=None
        raw=j.copy();raw["eff_line"]=raw["_s_tier_eff_line_raw"].fillna(raw.eff_line)
        edges=compute_event_edge_features(raw,db_path=db,as_of_utc=dict(zip(j.match_id,j.decision_at)),s_tier_dtype="float64")
        for c in EVENT_EDGE_COLUMNS:j[c]=edges[c].to_numpy(np.float64)
        j["open_bm_spread"]=np.nan;j["open_line_shift_abs"]=np.nan
        j=finish_rows(j,"live")
        with closing(replay.b.open_readonly_db(db)) as con:
            actual={}
            ids=j.match_id.unique().tolist()
            for ix in range(0,len(ids),350):actual.update(load_finished_fixtures(con,ids[ix:ix+350]))
        unit=np.array([settle_contract_unit(actual[str(r.match_id)],{"exec_line":r.line},
                            {c:getattr(r,c) for c in ("market_key","mcat","kind","side_tag","is_half")})[0]
                       for r in j.itertuples()],dtype=float)
        ok=np.isfinite(unit)
        j=j.loc[ok].copy();unit=unit[ok]
        need(len(j)>0 and np.array_equal(unit,j.unit.to_numpy()),"close line settlement disagrees")
        j=j.loc[j.groupby(PAIR,sort=False).match_id.transform("size").eq(2)].copy()
        j["opp_hk_odds"]=j.groupby(PAIR,sort=False).hk_odds.transform("sum")-j.hk_odds
        j["legal_mask"]=b4.geometry(j)[2];j["evidence_scope"]="historical_close_training_only"
        j=j.drop(columns="_s_tier_eff_line_raw").sort_values(KEY,kind="stable").reset_index(drop=True)
        frame_check(j,True)
        return j


def paired(t, c):
    """只训练共同方向/庄家/父盘口，绝不以收盘生存决定验证池。"""
    keys=KEY+["quote_bookmaker"]
    a=t.set_index(keys,verify_integrity=True).sort_index()
    b=c.set_index(keys,verify_integrity=True).sort_index()
    ix=a.index.intersection(b.index,sort=False)
    a=a.loc[ix].reset_index();b=b.loc[ix].reset_index()
    # 来源父盘必须是同一套来源名；时间值本来就允许变化。
    parents=lambda f:f.provider_parents.map(lambda x: tuple(sorted(json.loads(x))))
    keep=parents(a).eq(parents(b))
    shared=a[PAIR].assign(keep=keep)
    keep=shared.groupby(PAIR,sort=False).keep.transform("all") & shared.groupby(PAIR,sort=False).keep.transform("size").eq(2)
    a,b=a.loc[keep].reset_index(drop=True),b.loc[keep].reset_index(drop=True)
    need(len(a)>0 and a[keys].equals(b[keys]),"empty/mismatched source intersection")
    invariants=[c for c in replay.features() if c not in PRICE_FEATURES] + ["season","kickoff_utc","_decision","_ready","team_played_min"]
    for name in invariants:
        need(a[name].equals(b[name]),"shared state mismatch: "+name)
    need(a.loc[a.line.eq(b.line),"unit"].equals(b.loc[a.line.eq(b.line),"unit"]),"same-line settlement changed")
    return a,b


def identity(t, src):
    code=[Path(__file__),Path(replay.__file__),Path(b4.__file__),Path(b4.base.__file__),
          Path(baseline.__file__),ROOT/"model/features/build_big5_v2.py",ROOT/"model/features/v32_new_features.py",
          ROOT/"code/core/unified_quotes.py",ROOT/"model/features/v4_missing_contract.py"]
    return dict(schema="t20-jitter-close-six-v1",source=src,features=replay.features(),seed=42,windows=list(SIX),
                active_sha=sha(ROOT/"model/registry/deployments/active.json"),cfg_sha=sha(ROOT/"configs/research_base_v1.yaml"),
                source_code={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in code},
                scope="Dev historical replay; outside validation current-match closing excluded")


def make_pair_source(t, ident):
    """两遍复用一个权威构表器。第二遍只替换当前场价格，历史入队仍为第一遍 T−20 的已成熟更新。"""
    dst=OUT/"paired_source"
    if dst.exists():
        r=json.loads((dst/"receipt.json").read_bytes())
        need(r["identity"]==ident and all(sha(dst/k)==v for k,v in r["files"].items()),"paired source changed")
        close=pd.read_parquet(dst/"close.parquet");frame_check(close,True)
        return paired(t,close)
    db=replay.DB;fingerprint=replay.b._db_stat_fingerprint(db)
    stored={};used=set();push=HistoryEventBuffer.push
    price_state=("mkt_updates","ref_mkt_updates","kappa_updates")
    class Capture(HistoryEventBuffer):
        def push(self,event_id,kickoff_utc,payload,**kw):
            need(event_id not in stored,"duplicate reference historical event")
            stored[event_id]=(str(kickoff_utc),{k:payload[k] for k in price_state})
            return push(self,event_id,kickoff_utc,payload,**kw)
    class Restore(HistoryEventBuffer):
        def push(self,event_id,kickoff_utc,payload,**kw):
            need(event_id in stored and stored[event_id][0]==str(kickoff_utc) and event_id not in used,"history identity mismatch")
            used.add(event_id)
            return push(self,event_id,kickoff_utc,{**payload,**stored[event_id][1]},**kw)
    OUT.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=OUT,prefix=".pair-") as td:
        stage=Path(td)/"sealed";stage.mkdir()
        def build(rep):
            return replay.b.build_big5_v2_dataset(db_path=db,out_path=stage/"unused.parquet",checkpoint_dir=stage,
                         feature_version="v3",water_kappas="poisson",t20_replay=rep)
        log(0,2,"重建 T−20 历史状态，零训练")
        with patch.object(replay.b,"HistoryEventBuffer",Capture):
            original=build(replay.Replay("dev",feature_missing_contract=NATIVE_NULLS))
        # 不允许实时库变化使第一遍与正式签名 T−20 不一致。原底表须全键、全54F逐值同源。
        fields=KEY+["line","hk_odds","unit","quote_time","_ready"]+replay.features()
        pd.testing.assert_frame_equal(original[fields].sort_values(KEY).reset_index(drop=True),
                                      t[fields].sort_values(KEY).reset_index(drop=True),check_dtype=True,check_exact=True)
        del original
        need(replay.b._db_stat_fingerprint(db)==fingerprint,"SQLite changed since paired replay began")
        log(1,2,"同一历史状态，重建赛前收盘训练表")
        with patch.object(replay.b,"HistoryEventBuffer",Restore):
            c=build(CloseReplay("dev",feature_missing_contract=NATIVE_NULLS))
        need(used==set(stored) and replay.b._db_stat_fingerprint(db)==fingerprint,"history/SQLite changed")
        a,b=paired(t,c)
        c.to_parquet(stage/"close.parquet",index=False)
        rec=dict(identity=ident,science_fits=0,history_events=len(used),matched_rows=len(a),
                 same_line=int(a.line.eq(b.line).sum()),close_rows=len(c),files={"close.parquet":sha(stage/"close.parquet")})
        write(stage/"receipt.json",rec);stage.rename(dst)
    return a,b


def jitter(f,sigma,seed):
    if not sigma:return f.copy()
    out=f.sort_values(PAIR+["side_tag"],kind="stable").copy()
    need(out.groupby(PAIR,sort=False).size().eq(2).all(),"jitter incomplete pairs")
    v=out.mkt_water_skew.to_numpy(float,copy=True).reshape(-1,2)
    good=np.isfinite(v).all(axis=1)
    need(np.isfinite(v).any(axis=1).sum()==good.sum() and np.allclose(v[good].sum(1),0,atol=1e-10,rtol=0),"skew is not paired antisymmetric")
    e=np.random.default_rng(seed).normal(0,sigma,len(v))
    v[good]=np.clip(v[good]+e[good,None]*[1.,-1.],-.49,.49)
    out["mkt_water_skew"]=v.ravel()
    return out.reindex(f.index)


def split(train,valid,w):
    v=valid.loc[valid.season.eq(w[:7]) & valid.kickoff_utc.dt.strftime("%Y-%m").eq(w[-7:])].copy()
    need(len(v)>0,"empty held-out T−20")
    cut=min(pd.Timestamp(w[-7:]+"-01",tz="UTC"),v._decision.min())
    tr=train.loc[train._ready.lt(cut)&train._decision.lt(cut)&train._ready.ge(cut-pd.DateOffset(months=36))].copy()
    need(len(tr)>0 and not tr.match_id.isin(v.match_id).any() and tr.season.isin(COHORT).all(),"split contamination")
    return tr,v,cut


def top(f,pr,k=None):
    q=f.assign(score=pr@UNIT).sort_values(["score",*KEY],ascending=[False,*([True]*len(KEY))],kind="stable")
    q=q[q.hk_odds.ge(.70)].drop_duplicates("match_id")
    if k is not None:q=q.head(k)
    return q


def overlap(a,b):
    x=set(a[KEY].itertuples(index=False,name=None));y=set(b[KEY].itertuples(index=False,name=None))
    return dict(base=len(x),shock=len(y),shared=len(x&y),retention=len(x&y)/max(1,len(x)),jaccard=len(x&y)/max(1,len(x|y)))


def fit_arm(w,arm,smoke=False):
    t,a,c,ident,cfg,threads=STATE
    flag,sigma=ARMS[arm]
    tr,va,cut=split(c if flag else a,t,w)
    if smoke:
        tr=tr.loc[tr.match_id.isin(tr.match_id.drop_duplicates().iloc[::8].head(80))]
        va=va.loc[va.match_id.isin(va.match_id.drop_duplicates().head(16))]
    dest=OUT/("smoke" if smoke else "formal")/w/arm
    rec_id=dict(identity=ident,arm=arm,window=w,smoke=smoke,training_keys=keys_sha(tr,KEY),valid_keys=keys_sha(va,KEY),cutoff=cut.isoformat())
    if dest.exists():
        rec=json.loads((dest/"receipt.json").read_bytes())
        need(rec["contract"]==rec_id and all(sha(dest/k)==v for k,v in rec["files"].items()),"resume signature mismatch")
        return rec
    t0=time.monotonic();dest.parent.mkdir(exist_ok=True,parents=True)
    tr=jitter(tr,sigma,42);cols=ident["features"]
    tt=b4.enrich(b4.contract_quotes(tr),EXP);vv=b4.enrich(b4.contract_quotes(va),EXP)
    import lightgbm as lgb
    # 若进程在拟合后而归档前异常退出，保留尝试标记；恢复不得无授权再次拟合消耗预算。
    with (dest.parent/(arm+".attempt.json")).open("x",encoding="utf8") as marker:
        json.dump(rec_id,marker,ensure_ascii=False)
    boosters=[];original=lgb.train
    def capture(params,*a,**kw):
        model=original(dict(params,num_threads=threads),*a,**kw);boosters.append(model);return model
    with threadpool_limits(limits=1,user_api="blas"),patch.object(lgb,"train",capture):
        pred,n=b4.fit_seed(tr,EXP,cols,cfg,42,"lightgbm","cpu",tt)
    need(n==1 and len(boosters)==1,"physical fit count")
    def infer(f):
        p=pred(f)
        legal=(b4.geometry(f)[2][:,None]&(1<<np.arange(5)))!=0
        need(np.isfinite(p).all() and (p>=0).all() and (p[~legal]==0).all() and np.allclose(p.sum(1),1,atol=1e-12,rtol=0),"illegal probabilities")
        return p
    pr=infer(vv)
    out=va.assign(**dict(zip(PROBS,pr.T)),window_id=w)
    # 四个方向共用原生安全双边子池；低水导致非正报价不能静默裁剪。
    obs_all=vv.price_origin.eq("observed")
    obs=obs_all & vv.hk_odds.gt(.05) & vv.opp_hk_odds.gt(.05)
    obs_v=vv.loc[obs].copy();obs_p=pr[obs.to_numpy()]
    need(len(obs_v)>0,"no safe shock quotes")
    k=max(1,int(np.ceil(top(obs_v,obs_p).match_id.nunique()*.10)))
    ref=top(obs_v,obs_p,k);diag=[]
    for delta in (-.05,-.02,.02,.05):
        # 局部双边报价冲击，仅对原生盘口；固定配套总盘与跨盘状态（不是实盘交易）。
        shock,feat=b4.shock(obs_v,"both_opposite",delta,42,return_features=True)
        shock=b4.enrich(shock,EXP,calculated=feat)
        now=infer(shock)
        for mode,f,p in (("fixed_score_gate",shock,obs_p),("full_local",shock,now)):
            diag.append(dict(delta=delta,mode=mode,excluded_native_rows=int((obs_all&~obs).sum()),**overlap(ref,top(f,p,k))))
        fixed=shock.copy();fixed["hk_odds"]=obs_v.hk_odds
        diag.append(dict(delta=delta,mode="fixed_eligibility",excluded_native_rows=int((obs_all&~obs).sum()),**overlap(ref,top(fixed,now,k))))
    with TemporaryDirectory(dir=dest.parent,prefix=".arm-") as td:
        p=Path(td)/"sealed";p.mkdir()
        out.to_parquet(p/"oof.parquet",index=False);(p/"model.txt").write_text(boosters[0].model_to_string(),encoding="utf8")
        write(p/"shock.json",diag)
        rec=dict(contract=rec_id,physical_fits=1,science_fits=1,scope="smoke_unpaired_T20_mechanics" if smoke else "paired_common_training",
                 train_rows=len(tr),valid_rows=len(va),seconds=time.monotonic()-t0,peak_mib=getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss)/2**20,
                 files={x.name:sha(x) for x in p.iterdir()})
        write(p/"receipt.json",rec);p.rename(dest)
    return rec


def rate_effect(tot):
    # tot[:,arm,0] nonloss; tot[:,arm,1] count.
    r=tot[...,0]/tot[...,1]
    return np.column_stack(((r[:,1]-r[:,0]+r[:,3]-r[:,2])/2,(r[:,2]-r[:,0]+r[:,3]-r[:,1])/2))


def bootstrap(daily,B=2000,seed=42):
    """窗内日历移动块，两种块长共用各臂索引；缺少的销售日保零但不跨窗拼块。"""
    point=rate_effect(sum(v.sum(0) for v in daily.values())[None])[0]
    rng=np.random.default_rng(seed);out=[]
    for L in (7,28):
        need(all(len(v)>=L for v in daily.values()),"too few calendar days")
        values=[]
        for _ in range(B):
            totals=np.zeros((4,2))
            for v in daily.values():
                starts=rng.integers(0,len(v)-L+1,size=int(np.ceil(len(v)/L)))
                take=(starts[:,None]+np.arange(L)).ravel()[:len(v)];totals+=v[take].sum(0)
            if (totals[:,1]>0).all():values.append(totals)
        need(len(values)==B,"bootstrap undefined outcome")
        v=rate_effect(np.stack(values))
        # 两主效应 Holm 检验；CI 采用 Bonferroni 保守共同 95% 覆盖。
        p=np.minimum(1,2*np.minimum((1+(v<=0).sum(0))/(B+1),(1+(v>=0).sum(0))/(B+1)))
        order=np.argsort(p);adj=np.empty(2);adj[order]=np.minimum(1,np.maximum.accumulate(p[order]*[2,1]))
        for i,name in enumerate(("jitter","close")):
            lo,hi=np.quantile(v[:,i],[.0125,.9875])
            out.append(dict(effect=name,days=L,point_pp=100*point[i],lower_pp=100*lo,upper_pp=100*hi,p_holm=float(adj[i]),B=B))
    return out


def report(ident):
    guard=baseline.guard
    daily={};picked={"all":{a:[] for a in ARMS},"observed_only":{a:[] for a in ARMS}}
    shocks=[];denoms={k:0 for k in picked};part={}
    for w in SIX:
        frames={}
        for a in ARMS:
            d=OUT/"formal"/w/a
            r=json.loads((d/"receipt.json").read_bytes())
            need(r["contract"]["identity"]==ident and r["contract"]["window"]==w and r["contract"]["arm"]==a and not r["contract"]["smoke"] and r["physical_fits"]==1,"wrong partition")
            need(all(sha(d/k)==v for k,v in r["files"].items()),"partition corrupted")
            f=pd.read_parquet(d/"oof.parquet")
            frames[a]=f
            part[w+"/"+a]=sha(d/"receipt.json")
            shocks.extend(dict(row,window=w,arm=a) for row in json.loads((d/"shock.json").read_bytes()))
        f=frames["A"];frame_check(f)
        dates_=pd.Period(w[-7:],freq="M")
        sales_all=(f.decision_at.dt.tz_convert("Asia/Shanghai")-pd.Timedelta(hours=12)).dt.tz_localize(None).dt.normalize()
        calendar=pd.date_range(min(dates_.start_time,sales_all.min()),max(dates_.end_time.floor("D"),sales_all.max()),freq="D")
        daily[w]=np.zeros((len(calendar),4,2))
        for pool in picked:
            base_mask=f.price_origin.eq("observed") if pool=="observed_only" else np.ones(len(f),dtype=bool)
            q=f.loc[base_mask];K=max(1,int(np.ceil(q.loc[q.hk_odds.ge(.7),"match_id"].nunique()*.10)))
            sales=(q.decision_at.dt.tz_convert("Asia/Shanghai")-pd.Timedelta(hours=12)).dt.tz_localize(None).dt.normalize()
            denoms[pool]+=sales.dt.to_period("W-SUN").nunique()
            for j,(a,z) in enumerate(frames.items()):
                need(f[KEY+["unit","hk_odds","decision_at"]].equals(z[KEY+["unit","hk_odds","decision_at"]]),"held-out universe changed")
                z=z.loc[base_mask];k=top(z,z[PROBS].to_numpy(),K)
                k["sales_day"]=(k.decision_at.dt.tz_convert("Asia/Shanghai")-pd.Timedelta(hours=12)).dt.tz_localize(None).dt.normalize()
                k["pnl_w"]=np.where(k.unit>=0,k.unit*k.hk_odds,k.unit)
                k["pure_unit"]=k.unit;k["hit"]=k.unit.gt(0);k["unbeaten"]=k.unit.ge(0)
                picked[pool][a].append(k)
                if pool=="observed_only":
                    z=k.groupby("sales_day").unit.agg(win=lambda v:v.ge(0).sum(),n="size")
                    daily[w][:,j,:]=z.reindex(calendar,fill_value=0).to_numpy()
    effects=bootstrap(daily)
    window_effects={w:dict(zip(("jitter_pp","close_pp"),(100*rate_effect(v.sum(0)[None])[0]).tolist())) for w,v in daily.items()}
    rows=[];obs=[];risk=[]
    label="26-27 未拟合（24 fits仅Dev六窗，禁止压力选型）"
    for pool,aa in picked.items():
        for a,x in aa.items():
            z=pd.concat(x,ignore_index=True)
            row=guard.row15(a+" 固定覆盖Top10%〔非正式逐波策略〕",z,denoms[pool],label)
            z=z.sort_values(["decision_at","match_id"],kind="stable")
            for name in ("unit","pnl_w"):
                path=np.r_[0.,z[name].cumsum().to_numpy()]
                risk.append(dict(arm=a,pool=pool,metric=name,cumulative_dd=float((np.maximum.accumulate(path)-path).max())))
            if pool=="all":rows.append(row)
            else:obs.append(dict(zip(baseline.ev.OBS,[row[guard.s.NEW[0]],len(z),row["不败率"],row["纯 unit"],row["实水 PnL"],row["实际 ROI"]])))
    ref=baseline.reference();rows.append(ref[0]);obs.append(ref[1])
    dst=OUT/"evaluation"
    if dst.exists():
        r=json.loads((dst/"receipt.json").read_bytes())
        need(r["identity"]==ident and r["partitions"]==part and all(sha(dst/k)==v for k,v in r["files"].items()),"evaluation changed")
        return
    with TemporaryDirectory(dir=OUT,prefix=".eval-") as td:
        p=Path(td)/"sealed";p.mkdir()
        pd.DataFrame(rows,columns=guard.s.NEW).to_csv(p/"all15.csv",index=False,encoding="utf-8-sig",float_format="%.2f")
        pd.DataFrame(obs,columns=baseline.ev.OBS).to_csv(p/"observed6.csv",index=False,encoding="utf-8-sig",float_format="%.2f")
        pd.DataFrame(shocks).to_csv(p/"shock.csv",index=False,encoding="utf-8-sig")
        write(p/"effects.json",dict(paired_block=effects,per_window=window_effects))
        pd.DataFrame(risk).to_csv(p/"cumulative_dd.csv",index=False,encoding="utf-8-sig")
        write(p/"receipt.json",dict(status="MECHANISM_ONLY",identity=ident,partitions=part,physical_fits=24,pressure="not fitted",online_policy="BLOCKED six discontinuous months lack arm-specific mature 60d history",files={x.name:sha(x) for x in p.iterdir()}))
        p.rename(dst)


def init(threads,smoke):
    global STATE
    t,src=baseline.source("dev");frame_check(t)
    ident=identity(t,src)
    cfg=b4.base.load_config(ROOT/"configs/research_base_v1.yaml")
    a,c=(t,t) if smoke else make_pair_source(t,ident)
    # 先配对后同一份第5轮+，校验两臂窗选择一致。
    t=baseline.eligible(t);a=baseline.eligible(a);c=baseline.eligible(c)
    need(a[KEY].equals(c[KEY]),"round gate diverged")
    STATE=(t,a,c,ident,cfg,threads)


def use_existing(threads):
    global STATE
    t,src=baseline.source("dev");frame_check(t);ident=identity(t,src)
    need((OUT/"paired_source"/"receipt.json").is_file(),"missing prepared source")
    a,c=make_pair_source(t,ident);t,a,c=(baseline.eligible(x) for x in (t,a,c))
    need(a[KEY].equals(c[KEY]),"round gate diverged")
    STATE=(t,a,c,ident,b4.base.load_config(ROOT/"configs/research_base_v1.yaml"),threads)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode",choices=["preflight","smoke","full"],required=True)
    ap.add_argument("--windows",nargs="+",choices=SIX,default=list(SIX))
    ap.add_argument("--workers",type=int,default=2);ap.add_argument("--threads",type=int,default=6)
    args=ap.parse_args()
    need(args.workers>=1 and args.threads>=1 and args.workers*args.threads<=12 and len(set(args.windows))==len(args.windows),"resource/windows")
    if args.mode=="preflight":
        t,src=baseline.source("dev");frame_check(t);e=baseline.eligible(t)
        checks={w:len(split(e,e,w)[1]) for w in args.windows}
        # 预检只验 T−20 签名、split 与收盘原始来源连接；未重建配对 native 状态不得声称整链 PASS。
        with closing(replay.b.open_readonly_db(replay.DB)) as db:
            sample=t.drop_duplicates("match_id").groupby("season").head(2)
            q,_,_=read_quotes(db,{int(r.match_id):r.kickoff_utc.to_pydatetime()-timedelta(microseconds=1) for r in sample.itertuples()})
        need(sum(len(v) for v in q.values())>0,"close provider unavailable")
        ident=identity(t,src)
        if (OUT/"paired_source"/"receipt.json").exists():
            a,c=make_pair_source(t,ident)
            print(json.dumps(dict(status="PASS",paired_rows=len(a),valid_rows=checks,science_fits=0)),flush=True)
        else:
            print(json.dumps(dict(status="SOURCE_PREP_REQUIRED",readiness="T20_SIGNATURE_AND_RAW_CLOSE_PASS",valid_rows=checks,raw_pairs=sum(len(v) for v in q.values()),science_fits=0)),flush=True)
        return
    if args.mode=="smoke":
        need(len(args.windows)==1 and args.workers==1,"smoke exactly 1 window 1 arm")
        init(args.threads,True);log(0,1,"A 短烟测；无 close 配对证明")
        fit_arm(args.windows[0],"A",True);log(1,1,"A 烟测完成")
        return
    init(args.threads,False)  # 重建 source 只一次；内部只读 SQL，shared state 不合格即停止。
    ident=STATE[3]
    jobs=[(w,a) for w in args.windows for a in ARMS]
    if args.workers==1:
        for i,(w,a) in enumerate(jobs,1):
            fit_arm(w,a);log(i,len(jobs),w+"/"+a)
    else:
        # 只传短任务参数，子进程加载已验签的共享表一次。
        pool=ProcessPoolExecutor(max_workers=args.workers,initializer=use_existing,initargs=(args.threads,))
        try:
            futures={pool.submit(fit_arm,w,a):(w,a) for w,a in jobs}
            for i,f in enumerate(as_completed(futures),1):
                f.result();log(i,len(jobs),"/".join(futures[f]))
        except BaseException:
            pool.shutdown(wait=False,cancel_futures=True)
            raise
        else:pool.shutdown()
    if all((OUT/"formal"/w/a/"receipt.json").exists() for w in SIX for a in ARMS):
        report(ident)
    else:print("SHARD_DONE: missing registered partitions; no comparative report",flush=True)


if __name__=="__main__":
    main()

"""同源盘口重建下的 V3.4 Live 自然策略；压力季预测和结算与所有学习分离。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from functools import lru_cache
import hashlib
from importlib import import_module
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits
from model.features.v4_missing_contract import NATIVE_NULLS, finish_rows
from products.policy import Big5LivePolicy, run_big5_live_policy
from products.settlement import settlement_pnl
from scripts import v34_phase1a_train as old

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path("D:/euro_football_pipeline")
SOURCE = MAIN / "artifacts/v4_true_t20_native_v1"
OUT = MAIN / "artifacts/v34_true_t20_baseline_6w_v1"
REF = MAIN / "artifacts/v4_t20_card_window_and_51f_v1/formal/evaluation"
ACTIVE = ROOT / "model/registry/deployments/active.json"
SIX = tuple(old.WINDOWS)
END = pd.Timestamp("2026-07-01", tz="UTC")
EXPOSED = "2026-27"
FREEZE = "freeze"
KEY = ["match_id", "market_key", "side_tag", "price_origin", "line"]
LAB = ["unit", "y_win", "y_unb", "y_push", "label_available_at", "_ready"]
META = [*old.vr._REQUIRED_META, "market_key", "market", "line", "price_origin", "is_star"]
STATIC = list(dict.fromkeys([*META, *KEY, "quote_time", "quote_timestamp", "team_played_min",
    "kickoff_utc", "decision_at", "_decision", "_when", "decision_as_of_utc", "live_cutoff_utc",
    "legal_mask", "pool_tag", "hk_odds", "opp_hk_odds", "quote_timing", "evidence_scope",
    "confirmed_xi_at_cutoff", "has_pitch_mask", "has_live_xi_mask", "has_ev11_mask",
    "referee_valid", "feature_missing_contract", *old.F]))
EXPECTED = "v4_t20_replay_v2_native_missing_v1"
MODE = "provider_last_tick_reconstruction"
SPEC = old.SPEC
sha = old.sha_file
need = old.check
now = time.perf_counter
OBS = ["方案", "真盘单数", "不败率", "纯U", "实水W", "实水ROI%"]


def write_json(path, obj):
    tmp = path.with_name("." + path.name + "-" + uuid4().hex)
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
                   encoding="utf-8-sig")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def input_identity(role):
    base = SOURCE / role
    rec = read_json(base / "receipt.json")
    need(role in ("dev", "stress") and rec["role"] == role and rec["schema"] == EXPECTED
         and rec["feature_missing_contract"] == NATIVE_NULLS and rec["probe"] is False
         and rec["science_fits"] == rec["wrong_1900_lock_count"] == 0
         and rec["market_count"] == 20, "native generation/role/clock")
    need(len(old.F) == len(rec["features"]) == len(set(old.F)) == 54
         and set(old.F) == set(rec["features"]), "V34 requires the registered 54 named columns")
    if role == "stress":
        need(rec["f14_frozen_sha256"] == "8a7434eb4d5a816716a669d283f33cdaf14e3b49366850930b7abdee7e526f57",
             "unregistered frozen F14")
    files = {"rows.parquet","all_candidates_before_labels.parquet","source_endpoints.parquet","roster.parquet"}
    code = {"scripts/v4_true_t20_rebuild.py", "scripts/v4_t20_quote_source.py",
            "model/features/build_big5_v2.py", "model/features/v4_missing_contract.py"}
    need(set(rec["files"]) == files and set(rec["code_sha256"]) == code and
         all(sha(base/n) == rec["files"][n] for n in files) and
         all(sha(ROOT/n) == rec["code_sha256"][n] for n in code), "native source hash changed")
    return {"rows":rec["files"]["rows.parquet"], "receipt":sha(base/"receipt.json"), "schema":EXPECTED}


def validate_pairs(f, *, labels):
    need(not f.empty and f.match_id.dtype == np.int64 and f.match_id.gt(0).all()
         and f[KEY+["pair_id","kind","mcat","is_half","_when"]].notna().all().all(),
         "positive int64 identity required")
    need(not f.duplicated(KEY).any() and not f.duplicated(["pair_id","side_tag"]).any(), "duplicate side")
    a = f[f.side_tag.isin(["home","over"])].set_index("pair_id", verify_integrity=True)
    b = f[f.side_tag.isin(["away","under"])].set_index("pair_id", verify_integrity=True)
    need(len(a)*2 == len(f) and a.index.symmetric_difference(b.index).empty, "missing mirror pair")
    b = b.loc[a.index]
    same = ["match_id","market_key","mcat","kind","is_half","price_origin","_when"]
    need(a[same].equals(b[same]) and (a.side_tag.eq("home") == b.side_tag.eq("away")).all()
         and (a.side_tag.eq("home") == a.kind.eq("hcap")).all(), "incompatible mirror identity")
    need(np.allclose(a.line.where(a.kind.ne("hcap"), -a.line), b.line, atol=1e-12, rtol=0)
         and np.allclose(a.hk_odds,b.opp_hk_odds,atol=1e-10,rtol=0)
         and np.allclose(b.hk_odds,a.opp_hk_odds,atol=1e-10,rtol=0), "mirror line/price mismatch")
    if labels:
        need((a.unit.to_numpy() == -b.unit.to_numpy()).all(), "mirror settlement mismatch")


def fit_domain(f, role):
    need(role in ("dev","stress") and (f.season.isin(old.DEV).all() if role=="dev" else f.season.eq(EXPOSED).all()),
         "wrong data role/season")
    clock = f.kickoff_utc - pd.Timedelta(minutes=20)
    need(clock.notna().all() and all(f[k].eq(clock).all() for k in
         ("_when","decision_at","_decision","decision_as_of_utc","live_cutoff_utc"))
         and f.quote_time.notna().all() and f.quote_time.le(clock).all()
         and f.quote_timestamp.eq(f.quote_time).all(), "future or ambiguous T-20 clock")
    need((clock.lt(END) if role=="dev" else clock.ge(END)).all(), "cross-season calendar")
    need(f.price_origin.isin(["observed","model_derived"]).all()
         and f.pool_tag.isin(["Real_Asian","Derived_Star"]).all() and f.quote_timing.eq(MODE).all()
         and f.evidence_scope.eq(MODE).all() and f.legal_mask.gt(0).all()
         and np.isfinite(f.hk_odds).all() and f.hk_odds.gt(0).all(), "invalid source/contract")
    if role=="dev":
        need(f.unit.isin(old.UNIT).all() and f.y_win.eq(f.unit.gt(0)).all()
             and f.y_unb.eq(f.unit.ge(0)).all() and f.y_push.eq(f.unit.eq(0)).all(),
             "native five-state labels disagree")
        ready = pd.concat([f.kickoff_utc + pd.Timedelta(minutes=150), f.label_available_at], axis=1).max(axis=1)
        need(f.label_available_at.notna().all() and f._ready.eq(ready).all(), "maturity mismatch")
    else:
        need(not set(LAB).intersection(f.columns), "stress prediction cannot see outcomes")
    validate_pairs(f, labels=role=="dev")


def load_rows(role, identity):
    path = SOURCE / role / "rows.parquet"
    need(sha(path)==identity["rows"], "source bytes changed after validation")
    f = pd.read_parquet(path,columns=STATIC + (LAB if role=="dev" else []))
    need(len(f) == read_json(path.parent/"receipt.json")["rows"] and f.feature_missing_contract.eq(NATIVE_NULLS).all(),
         "row count/mixed native generation")
    fit_domain(f,role)
    # 先验原生空值合同，再投影 V3.4：非进球 luck 是“不适用”，其余缺失不靠额外填补制造信息。
    same = finish_rows(f,"live")
    need(f[old.F].equals(same[old.F]), "offline vs shared online native masks")
    stat = {"non_goal_luck_nan_before":int(f.loc[f.mcat.ne("goal"),"luck_overperf"].isna().sum()),
            "non_goal_luck_nonzero_before":int(f.loc[f.mcat.ne("goal"),"luck_overperf"].fillna(0).ne(0).sum()),
            "nan_by_feature":{k:int(v) for k,v in f[old.F].isna().sum().items()}}
    f.loc[f.mcat.ne("goal"),"luck_overperf"] = 0.
    return f, stat


def split(dev, win, stress=None):
    need(dev.season.isin(old.DEV).all() and dev._when.lt(END).all(), "pressure in training input")
    if win==FREEZE:
        need(stress is not None and stress.season.eq(EXPOSED).all() and stress._when.ge(END).all()
             and not set(LAB).intersection(stress), "pressure input must be frozen and label-free")
        va, end = stress, END
    else:
        need(win in SIX and stress is None, "unregistered window")
        start = pd.Timestamp(win[-7:]+"-01",tz="UTC")
        va = dev.loc[dev.season.eq(win[:7]) & dev.kickoff_utc.ge(start)
                     & dev.kickoff_utc.lt(start+pd.offsets.MonthBegin(1))]
        need(len(va)>0,"empty evaluation month")
        end = min(start, va._when.min())
    tr = dev.loc[dev._ready.lt(end) & dev._when.lt(end)].reset_index(drop=True)
    need(len(tr)>0 and not tr.match_id.isin(va.match_id).any(),"train/valid overlap or empty")
    return tr, va.reset_index(drop=True), end


def heads(tr):
    head,tail,_,_=old.v2_engine._ref_scale_split(tr)
    need(len(head)>0 and len(tail)>0 and not head.match_id.isin(tail.match_id).any()
         and head._ready.max() <= tail._when.min(), "calibration prefix maturity")
    return head.index,tail.index


def sample_fixtures(f, limit):
    ids = f[["match_id","_when"]].drop_duplicates().sort_values(["_when","match_id"])
    use = ids.iloc[np.linspace(0,len(ids)-1,min(len(ids),limit),dtype=np.int64)].match_id
    return f.loc[f.match_id.isin(use)].reset_index(drop=True)

def native_scores(tr, va, win, threads, *, progress=None):
    """与 Phase1A TT-S 同序：每 seed 抖动 -> 仅成熟 head 拟合 C1 -> 分组原生族 -> tail 标尺。"""
    hi, ti = heads(tr)
    legacy = import_module("research.experiments.EXP-V33-ODDS-SHIFT.run_j1_36w_oof")
    columns, domain = old.get_feature_set(SPEC.feature_set)
    need(columns==list(old.F) and tuple(SPEC.seeds)==(42,2024) and SPEC.zpen_gamma==.15,
         "registered native recipe changed")
    # 预测器的参数中根本没有目标期标签。所有标签在预测结束后才用于评估。
    need(not set(LAB).intersection(va.columns), "target labels cannot enter prediction")
    raw = {"tail":{}, "out":{}}
    counts = []
    train_meta = [*META,"unit","y_win","y_unb","y_push"]
    def design(f, training):
        m = f[train_meta if training else META].reset_index(drop=True)
        x = pd.DataFrame(old.make_pair_diff(f, columns), columns=columns)
        return pd.concat([m,x],axis=1)
    for seed in SPEC.seeds:
        rng = np.random.default_rng(legacy._seed_for_task(win,seed))
        noisy = legacy.apply_antisym_skew_jitter(tr,sigma=SPEC.skew_jitter_sigma,rng=rng)
        center = old.CanonicalPrefixCenterer().fit(noisy.loc[hi])
        data = center.transform(noisy)
        valid = center.transform(va)
        for key, fit_rows, pred_rows in (("tail",data.loc[hi],data.loc[ti]),
                                          ("out",data,valid)):
            # 缓存只复用本进程、同 seed、同训练行序与列的相同节点；不改族的训练数学。
            model = old.v2_engine.fit_v2_bundle(design(fit_rows,True),columns,dom_dict=domain,
                views=SPEC.views,family_weights=SPEC.family_weights,ref_round=float(fit_rows.rel_round.max())+1,
                decay=SPEC.decay,si_pow=SPEC.si_pow,use_tanh=SPEC.use_tanh,zpen_gamma=SPEC.zpen_gamma,
                seed=seed,n_jobs=threads,group_workers=1,resource_mode="max",tree_backend="native",
                include_fallback=True,fit_ref_scales=False,matrix_cache=True)
            _,pred = old.v2_engine._predict_view_family_duals(model,design(pred_rows,False))
            for k,a in pred.items():
                # 和签名的参考训练实现一样，分量先过 float32，再对两个种子等权。
                z=a.astype(np.float32).astype(np.float64)[:,None]
                need(len(z)==len(pred_rows) and np.isfinite(z).all(),"nonfinite native component")
                raw[key][k]=raw[key].get(k,0.)+z/len(SPEC.seeds)
            counts.append(int(model["_exec_stats"]["nodes_fitted"]))
            if progress: progress(len(counts),4,f"{win} seed={seed} {key}")
            del model
    stage=old.vr.make_v34_score_stages(SPEC.views,SPEC.family_weights,zpen_gamma=SPEC.zpen_gamma)
    scale=stage.fit_scale(raw["tail"],stage.fuse(raw["tail"]),row_meta=tr.loc[ti,META].to_dict("list"))
    score=scale.bundle(raw["out"],va[META].to_dict("list"))
    info=dict(seed_ids=list(SPEC.seeds),native_family_nodes_fitted=sum(counts),head_rows=len(hi),tail_rows=len(ti),
              train_rows=len(tr),train_matches=int(tr.match_id.nunique()),train_seasons=sorted(tr.season.unique()),
              largest_train_ready=tr._ready.max().isoformat(),latest_head_ready=tr.loc[hi,"_ready"].max().isoformat(),
              first_cal_decision=tr.loc[ti,"_when"].min().isoformat(),calibration_scope="Dev head/tail only")
    return score["score_policy"],score["score_raw_odd"],info


def active_policy():
    active=read_json(ACTIVE)
    need(active["prod_live"]==SPEC.canonical_id and active["pool"]=="all_20"
         and active["min_season_round"]==5 and active["max_picks_per_match"]==1
         and active["live_steam_veto_threshold"] is None,"active V34 policy changed")
    floors=active["live_market_regular_thresholds"]
    need(set(floors)=={"全场客队角球*","半场客队角球*"} and len(set(floors.values()))==1,"asymmetric corner floors")
    return Big5LivePolicy(threshold=active["track_thresholds"]["live"]["regular"],
        min_hk=active["min_hk"],zpen_gamma=SPEC.zpen_gamma,away_corner_floor=next(iter(floors.values())),
        watchlist_markets=frozenset(active["watchlist_only_markets"]))


def select_native(f):
    from scripts.v4_push65_guard import rounds,verify_scope
    f=f.assign(round_no=rounds(f))
    obs=verify_scope(f)
    picks=[]
    for name,pool in (("all",f),("observed_only",f.loc[obs])):
        # 先分池再同场选单；严禁用全池选中结果事后删星号盘。score_policy 已扣一次 Zpen。
        z=run_big5_live_policy(pool,score_col="score_policy",config=active_policy())["official"]
        need(not z.match_id.duplicated().any(),"duplicate official fixture")
        picks.append(z.assign(scope=name))
    return pd.concat(picks,ignore_index=True)


def settle(scored, labels):
    need(not set(LAB).intersection(scored) and not labels.duplicated(KEY).any() and
         len(scored)==len(labels),"invalid settlement join")
    q = scored.merge(labels[KEY+["unit","label_available_at"]],on=KEY,how="left",validate="one_to_one",sort=False)
    need(q.unit.isin(old.UNIT).all() and q.label_available_at.notna().all(),"missing settlement")
    q["pure_unit"]=q.unit
    q["pnl_w"]=settlement_pnl(q.unit,q.hk_odds)
    q["unbeaten"]=q.unit.ge(0)
    q["hit"]=q.unit.gt(0)
    q["sales_day"]=(q.decision_at-pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
    need(np.isfinite(q[["score_policy","score_raw","pnl_w"]]).all().all(),"invalid score or water")
    need(q.groupby("pair_id",sort=False).unit.sum().eq(0).all(),"settlement pair mismatch")
    return q


def progress_clock():
    start=last=now()
    def log(n,total,msg):
        nonlocal last
        t=now();eta=f"{(t-start)*(total-n)/n:.0f}s" if n else "待实测"
        print(f"[{time.strftime('%H:%M:%S')}] [{n}/{total}] {msg} | 本步 {t-last:.1f}s | 预计剩余 {eta}",flush=True)
        last=t
    return log


def identity(threads):
    code=("scripts/v34_true_t20_baseline_6w.py","scripts/v34_phase1a_train.py","prediction/v34_recipe.py",
          "prediction/model_adapters.py","model/core/v2_engine.py","model/core/antisym.py",
          "model/core/canonical_center.py","model/core/feature_sets.py","model/core/raw_oof_store.py",
          "model/core/selector.py","products/policy.py","products/settlement.py",
          "scripts/v4_push65_guard.py","scripts/v4_live_policy_tighten.py","scripts/v4_fullmarket_resid_archive.py",
          "research/experiments/EXP-V33-ODDS-SHIFT/run_j1_36w_oof.py")
    return dict(dev=input_identity("dev"),stress=input_identity("stress"),recipe=repr(SPEC),
                ordered_features=list(old.F),active_sha=sha(ACTIVE),code_sha={k:sha(ROOT/k) for k in code},
                threads=threads,freeze_exclusive=END.isoformat(),windows=list(SIX),market_pool="ALL20")


def env_audit():
    return {k:version(k) for k in ("numpy","pandas","scipy","scikit-learn","xgboost","lightgbm","pyarrow")}


@contextmanager
def staging(dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent,prefix=".unpublished-") as td:
        stage=Path(td)/"generation";stage.mkdir()
        yield stage
        stage.rename(dest)


def verify(dest,ident):
    doc=read_json(dest/"receipt.json")
    need(doc["identity"]==ident and doc["files"]
         and all((dest/k).is_file() and sha(dest/k)==h for k,h in doc["files"].items()),
         f"stale or corrupt checkpoint, no overwrite: {dest}")
    return doc


@lru_cache(maxsize=1)
def worker_dev(row_sha):
    return load_rows("dev",{"rows":row_sha})[0]


def run_window(win, ident, *, smoke=False):
    start=now();log=progress_clock();dest=OUT/("smoke" if smoke else "formal")/win
    key=dict(ident,window_id=win,smoke=smoke)
    if dest.exists(): return verify(dest,key)
    dev=worker_dev(ident["dev"]["rows"])
    stress=None if win!=FREEZE else load_rows("stress",ident["stress"])[0]
    tr,va,end=split(dev,win,stress)
    if smoke:
        need(win in SIX and stress is None,"smoke cannot open a frozen pressure fit")
        # 选样只看比赛身份/时点。用全部视角、家族、两种子；不冒充整窗的正式业务成绩。
        tr,va=sample_fixtures(tr,16),sample_fixtures(va,4)
    log(0,4,f"{win} train={len(tr)}, predict={len(va)}")
    xv=va.drop(columns=LAB,errors="ignore")
    with threadpool_limits(limits=1,user_api="blas"),threadpool_limits(limits=ident["threads"],user_api="openmp"):
        score,raw,info=native_scores(tr,xv,win,ident["threads"],progress=log)
    keep=list(dict.fromkeys([*KEY,*META,"pool_tag","hk_odds","opp_hk_odds","team_played_min",
         "season","kickoff_utc","decision_at","quote_time","evidence_scope","legal_mask","confirmed_xi_at_cutoff"]))
    pred=xv[keep].assign(score_policy=score,score_raw=raw,window_id=win)
    # 压力季结果仅在冻结训练、标尺、本季预测全部完成后读取并按强键对齐。
    lab=va if win!=FREEZE else pd.read_parquet(SOURCE/"stress/rows.parquet",columns=KEY+["unit","label_available_at"])
    pred=settle(pred,lab)
    picked=select_native(pred)
    with staging(dest) as stage:
        for name,frame in (("predictions",pred),("selected",picked)):
            frame.to_parquet(stage/f"{name}.parquet",index=False)
        doc=dict(identity=key,scope="smoke sampled; not business metrics" if smoke else "historical reconstruction",
            windows_fitted=1,pressure_training_rows=0,cutoff=end.isoformat(),target_rows=len(pred),
            target_fixtures=int(pred.match_id.nunique()),seconds=round(now()-start,2),
            peak_mib=round(old.strict_peak_mib(psutil.Process()),1),audit_env=env_audit(),**info,
            files={p.name:sha(p) for p in stage.iterdir()})
        write_json(stage/"receipt.json",doc)
    return verify(dest,key)

def reference(ident):
    rec=read_json(REF/"receipt.json")
    need(rec["identity"]["source"]==ident["dev"] and rec["stress_source"]==ident["stress"]
         and rec["pressure_for_selection"] is False, "V4 reference not from identical signed data")
    rows=[]
    for fn in ("all15.csv","observed6.csv"):
        need(sha(REF/fn)==rec["files"][fn],"V4 reference metrics hash mismatch")
        frame=pd.read_csv(REF/fn)
        row=frame.loc[frame.iloc[:,0].eq("54F · 牌36个月 · 共同6窗")]
        need(len(row)==1,"wrong V4 comparison window/model")
        rows.append(row.iloc[0].to_dict())
    return rows,sha(REF/"receipt.json")


def preflight(ident):
    from scripts.v4_t20_card_window_and_51f import coverage
    log=progress_clock(); log(0,3,"读取签名母表")
    cover={}; missing={}; dev=None; stress=None
    for i,role in enumerate(("dev","stress"),1):
        f,missing[role]=load_rows(role,ident[role])
        cover[role]=coverage(f)
        if role=="dev":dev=f
        else:stress=f
        log(i,3,role+" 时钟、双边及缺失通过")
    cohorts={}
    for win in (*SIX,FREEZE):
        tr,va,stop=split(dev,win,stress if win==FREEZE else None)
        h,t=heads(tr)
        cohorts[win]=dict(train_rows=len(tr),head_rows=len(h),tail_rows=len(t),valid_rows=len(va),
            last_train_ready=tr._ready.max().isoformat(),cutoff=stop.isoformat(),valid_fixtures=int(va.match_id.nunique()))
    _,ref=reference(ident)
    doc=dict(status="PASS",identity=ident,training_calls=0,coverage=cover,missing=missing,
             common_v4_reference_sha=ref,windows=cohorts,ordered_feature_match=read_json(SOURCE/"dev/receipt.json")["features"]==list(old.F),
             evidence="provider_last_tick_reconstruction; not proof of online executable timing",
             peak_mib=round(old.strict_peak_mib(psutil.Process()),1),audit_env=env_audit())
    OUT.mkdir(parents=True,exist_ok=True)
    write_json(OUT/"preflight.json",doc);log(3,3,"六窗及冻结截点通过")
    return doc


def evaluate(ident):
    from scripts import v4_push65_guard as guard
    ref,refsha=reference(ident)
    docs={}
    base=OUT/"formal"
    for win in (*SIX,FREEZE):
        docs[win]=verify(base/win,dict(ident,window_id=win,smoke=False))
    gen=dict(ident,reference=refsha,partitions={w:sha(base/w/"receipt.json") for w in docs})
    dest=base/"evaluation"
    if dest.exists():return verify(dest,gen)
    pred=pd.concat([pd.read_parquet(base/w/"predictions.parquet") for w in docs],ignore_index=True)
    pick=pd.concat([pd.read_parquet(base/w/"selected.parquet") for w in docs],ignore_index=True)
    need(not pred.duplicated(KEY).any() and not pick.duplicated(["scope","match_id"]).any(),"checkpoint overlap")
    q=pred[pred.window_id.isin(SIX)]
    den=guard.p.source_denoms(q)
    name="V3.4 临场原生 · 同源T-20共同6窗"
    arows=[ref[0]];orows=[ref[1]];pressure={}
    for scope in ("all","observed_only"):
        z=pick[pick.scope.eq(scope)]
        stress=z[z.window_id.eq(FREEZE)]; dev=z[z.window_id.isin(SIX)]
        st=guard.p.stats(stress)
        pressure[scope]=st
        txt=(f"{len(stress)}单 · {st['unb']:.2%} · {st['pure']:+g}U / {st['w']:+.2f}W" if len(stress) else "0单")
        row=guard.row15(name,dev,den[scope]["weeks"],txt)
        if scope=="all":arows.append(row)
        else:orows.append(dict(zip(OBS,[name,len(dev),row["不败率"],row["纯 unit"],row["实水 PnL"],row["实际 ROI"]])))
    with staging(dest) as stage:
        pd.DataFrame(arows,columns=guard.s.NEW).to_csv(stage/"all15.csv",encoding="utf-8-sig",index=False,float_format="%.2f")
        pd.DataFrame(orows,columns=OBS).to_csv(stage/"observed6.csv",encoding="utf-8-sig",index=False,float_format="%.2f")
        pred.to_parquet(stage/"predictions.parquet",index=False);pick.to_parquet(stage/"selected.parquet",index=False)
        doc=dict(identity=gen,pressure=pressure,evidence_scope=MODE,native_score_not_probability=True,
                 production_change=False,training_on_pressure=False,official_policy_only=True,
                 files={p.name:sha(p) for p in stage.iterdir()})
        write_json(stage/"receipt.json",doc)
    return verify(dest,gen)


def parse_windows(value):
    wins=value.split(",") if value else [*SIX,FREEZE]
    need(len(wins)==len(set(wins)) and set(wins)<=set((*SIX,FREEZE)),"invalid or repeated window")
    return wins


def run_jobs(wins,ident,workers,runner=run_window):
    log=progress_clock()
    if workers==1:
        for i,w in enumerate(wins,1):
            runner(w,ident); log(i,len(wins),w)
    else:
        # Windows spawn；每个进程最多持一份共享 Dev 投影，不 pickle 大表。
        pool=ProcessPoolExecutor(max_workers=min(workers,len(wins)),mp_context=multiprocessing.get_context("spawn"))
        jobs={pool.submit(runner,w,ident):w for w in wins}
        try:
            for i,f in enumerate(as_completed(jobs),1):
                f.result();log(i,len(wins),jobs[f])
        except BaseException:
            for job in jobs:job.cancel()
            # Python 3.14 有公开终止接口；低版本只终止本池进程。
            if hasattr(pool,"terminate_workers"):pool.terminate_workers()
            else:
                for p in tuple(getattr(pool,"_processes",{}).values()):
                    if p.is_alive():p.terminate()
                pool.shutdown(wait=True,cancel_futures=True)
            raise
        else:pool.shutdown(wait=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",required=True,choices=("preflight","smoke","full","eval"))
    parser.add_argument("--workers",type=int,default=1);parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--windows",help="逗号分隔；freeze 表示仅截至六月的开发数据训练与压力季推理")
    args=parser.parse_args()
    need(args.workers>0 and args.threads>0 and args.workers*args.threads<=12,"CPU budget exceeds 12")
    wins=parse_windows(args.windows)
    need(not args.windows or args.mode in ("smoke","full"),"unexpected --windows")
    if args.mode=="smoke":
        wins=[SIX[0]] if not args.windows else wins
        need(len(wins)==1 and wins[0] in SIX and args.workers==1,"smoke requires one Dev window")
    os.environ["OMP_NUM_THREADS"]=str(args.threads)
    ident=identity(args.threads);active_policy()
    if args.mode=="preflight":
        preflight(ident)
    elif args.mode=="smoke":
        result=run_window(wins[0],ident,smoke=True)
        print(f"SMOKE sampled {result['train_rows']} / {result['target_rows']} rows; "
              f"{result['seconds']:.1f}s, peak {result['peak_mib']:.0f} MiB",flush=True)
    elif args.mode=="eval":evaluate(ident)
    else:
        # 建议先零训练预检；正式路径一律复核相同母表/模型配置、已签输出与截点。
        proof=read_json(OUT/"preflight.json")
        need(proof["status"]=="PASS" and all(proof["identity"][k]==v for k,v in ident.items() if k!="threads"),
             "missing current scientific preflight")
        run_jobs(wins,ident,args.workers)
        if set(wins)==set((*SIX,FREEZE)):evaluate(ident)


if __name__=="__main__":main()


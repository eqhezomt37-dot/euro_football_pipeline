"""Early E1：先 E0，再 precheck、canary、run-all；不接受历史 OOF、替代种子或追加 fit。"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import ctypes
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
from joblib.externals import cloudpickle
from scripts import kaggle_m3_batch4_runner as b4
from products.settlement import settlement_pnl

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "artifacts/m4_pred_arch/e1_early_v2_runs"
DATA = ROOT / "artifacts/v4_early_contract_v2/big5_early_dev_43f_v2.parquet"
PIN = "4c13f4ca6871c604a354c113778c3aaaea5e716fb592bd7cf7971af297e663de"
RECIPES = {"B04_B": ("B04_B_5state_init_score", "lightgbm"),
           "B04_C_xgb": ("B04_C_hist_freq_prior_resid_xgb", "xgboost")}
STATES = ("PRECHECKED", "FIT_STARTED", "MODEL_SAVED", "OOF_SAVED", "EVALUATED", "VERIFIED")
P = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
SIX = ("fifa_callups_dir", "fifa_starters_dir", "fifa_longhaul_dir", "fifa_mins_dir",
       "new_coach_w5_dir", "continuity_w_dir")
KEY = ["match_id", "market", "side", "line"]
U = b4.UNITS


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode("utf-8-sig")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def signed(path, digest):
    payload = path.read_bytes()
    if sha(payload) != digest:
        raise ValueError(f"SHA mismatch: {path.name}")
    return payload


def atomic(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_stats():
    spec = importlib.util.spec_from_file_location("e1_unified_stats", HERE/"eval_stats_unified.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def config():
    return b4.base.load_config(ROOT/"configs/research_base_v1.yaml")


def spaces(cfg):
    cols = list(cfg["tracks"]["big5_early"]["full_features"])
    if len(set(cols)) != 43 or len(cols) != 43 or not set(SIX) <= set(cols):
        raise ValueError("expected ordered canonical Early 43F")
    return {"new43F": cols, "new37F": [c for c in cols if c not in SIX]}


def validate_gate(g, cfg):
    fs = spaces(cfg)
    wins = g.get("selected_windows", [])
    if (g.get("rows") != 250024 or g.get("stress_rows") != 0 or g.get("fits") != 0
            or g.get("fifa_maturity_bound_violations") != 0 or g.get("legal_mask_zero") != 0
            or g.get("old_oof_reusable_as_new") is not False
            or g.get("reusable") != {"calendar_31":True,"same_key_labels":True,"quarantine_128":True}
            or len(g.get("all_windows", [])) != 31 or len(g.get("window_selection", [])) != 6
            or sorted(row["window_id"] for row in g["window_selection"]) != wins
            or g.get("status") != "PASS" or g.get("schema_version") != "early_v2_e0_v1"
            or g.get("data_sha256") != PIN or g.get("feature_spaces") != fs
            or g.get("feature_sha256") != {k:b4.base.semantic(v) for k,v in fs.items()}
            or len(wins) != 6 or len(set(wins)) != 6
            or sorted(w.split("_")[0] for w in wins) != sorted(cfg["windowing"]["eval_seasons"]*2)):
        raise ValueError("invalid E0 PASS receipt, spaces or six Dev windows")


def geometry(frame):
    if frame.match_id.dtype != np.dtype("int64") or not frame.season.isin(
            ["2022-23","2023-24","2024-25","2025-26"]).all():
        raise ValueError("invalid int64 ID or non-Dev season/2026-27")
    m = np.asarray(b4.geometry(frame)[2], dtype=np.int64)
    if not np.isin(frame.unit, U).all() or not (m & (1 << np.searchsorted(U, frame.unit))).all():
        raise ValueError("observed outcome is not legal")
    return m


def check_p(p, mask):
    legal = (mask[:, None] & (1 << np.arange(5))) != 0
    if (p.shape != legal.shape or not np.isfinite(p).all() or (p < 0).any()
            or not np.allclose(p.sum(axis=1), 1., rtol=0, atol=1e-12)
            or np.any(p[~legal] != 0)):
        raise ValueError("invalid five-state probability or nonzero illegal mass")


def inputs(path, g, cfg):
    # 一次读取原字节，先验 SHA 后解码；不按窗/臂重复读全表。
    raw = pd.read_parquet(io.BytesIO(signed(path, PIN)))
    if raw.shape != (250024,144) or raw.match_id.dtype != np.dtype("int64"):
        raise ValueError("not Early V2 Dev")
    raw["market_name"] = raw.market
    f = b4.base.prepare(raw, "big5_early", cfg, allow_m008_floor_proxy=True)
    del raw
    if len(f) != 250024 or cfg["reference"]["history_months"] != 36:
        raise ValueError("unexpected coverage or lookback")
    folds = {w:(t,v) for w,t,v in b4.base.windows(f,cfg,0) if w in g["selected_windows"]}
    if set(folds) != set(g["selected_windows"]):
        raise ValueError("E0 window not in canonical 31-window plan")
    ix = np.unique(np.concatenate([np.asarray(idx) for t,v in folds.values() for idx in (t,v)]))
    f = b4.enrich(b4.contract_quotes(f.loc[ix]), "B04_B")
    f["fifa_active"] = f.match_id.isin(g["fifa_active_fixture_ids"])
    cols = list(dict.fromkeys([*spaces(cfg)["new43F"],*KEY,*b4.MP,"unit","y_unb","season",
                               "is_star","kind","hk_odds","mcat","kickoff_utc","_decision","fifa_active"]))
    f = f[cols]
    evidence = {r["window_id"]:r for r in g["all_windows"]}
    for w,(t,v) in folds.items():
        row = evidence[w]
        if (len(t)!=row["train_rows"] or len(v)!=row["validation_rows"] or
                int(f.loc[v].loc[lambda z:z.fifa_active,"match_id"].nunique())!=row["fifa_fixtures"]):
            raise ValueError(f"{w}: E0/E1 fold denominator or FIFA slice mismatch")
        for idx in (t,v):
            d = f.loc[idx]
            m = geometry(d)
            z = d[b4.MP].to_numpy(dtype=float)
            missing = np.isnan(z).all(axis=1)
            if np.any(missing & ~d.kind.isin(["handicap","hcap"]).to_numpy()):
                raise ValueError("unexpected missing market prior")
            check_p(z[~missing], m[~missing])
            bits = (m[missing,None] & (1 << np.arange(5))) != 0
            check_p(bits / bits.sum(axis=1,keepdims=True), m[missing])
        mt = geometry(f.loc[t])
        freq = b4.causal_hist_freq_prior_fn(np.searchsorted(U, f.loc[t,"unit"]), mt)
        for idx in (t,v):
            mv = geometry(f.loc[idx])
            check_p(freq(f.loc[idx], mv),mv)
    return f, folds


def low_priority():
    if os.name == "nt":
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass.restype = ctypes.c_int
        if not k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000):
            raise OSError("cannot set BELOW_NORMAL_PRIORITY_CLASS")


@contextmanager
def exclusive(folder):
    """OS 锁在父进程退出后释放。子任务另有独立 arm 锁，防父进程崩溃后重复拟合。"""
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/".lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def init_state(folder, ident):
    folder.mkdir(parents=True,exist_ok=True)
    p = folder/"state.json"
    if p.exists():
        st = json.loads(p.read_bytes())
        if st["identity"] != ident or st["history"] != list(STATES[:STATES.index(st["state"])+1]):
            raise ValueError("stale checkpoint identity or history")
        return st
    if any(x.name != ".lock" for x in folder.iterdir()):
        raise ValueError("orphaned artifacts without checkpoint")
    st = dict(identity=ident,state=STATES[0],history=[STATES[0]])
    atomic(p,json_bytes(st))
    return st


def advance(folder, st, state, **fields):
    if STATES.index(st["state"])+1 != STATES.index(state):
        raise ValueError("invalid state transition")
    st.update(fields,state=state,history=[*st["history"],state])
    atomic(folder/"state.json",json_bytes(st))


def fit_once(tr,va,cols,cfg,recipe):
    exp,family = RECIPES[recipe]
    fn,n = b4.fit_seed(tr, exp, cols, cfg, 42, family, "cpu", prepared_train=tr, _train_cache={})
    if n != 1:
        raise ValueError("expected exactly one native booster")
    return fn


def run_arm(folder, ident, train, valid, cols, cfg, recipe, *, fit=fit_once, after_model=None):
    with exclusive(folder):
        st = init_state(folder,ident)
        mask = geometry(valid)
        if st["state"] == "PRECHECKED":
            advance(folder,st,"FIT_STARTED")
            try:
                pred = fit(train,valid,cols,cfg,recipe)
            except Exception as exc:
                st["fit_error"] = type(exc).__name__
                atomic(folder/"state.json",json_bytes(st))
                raise
            st["fit_returned"] = True
            atomic(folder/"state.json",json_bytes(st))
            warm = pred(valid)
            check_p(warm,mask)
            # 本机受信目录；先签字节再反序列化。保留先验及有序列，无需从训练行重建。
            payload = cloudpickle.dumps((pred, warm),protocol=5)
            atomic(folder/"model.pkl",payload)
            advance(folder,st,"MODEL_SAVED",model_sha256=sha(payload))
            if after_model:
                after_model()
        if st["state"] == "FIT_STARTED":
            raise ValueError("started fit without committed model; charged, no automatic retry")
        fn,warm = cloudpickle.loads(signed(folder/"model.pkl",st["model_sha256"]))
        cold = fn(valid)
        check_p(cold,mask)
        if not np.array_equal(warm,cold):
            raise ValueError("cold predictions differ from in-memory P5")
        out = valid[[*KEY,"season","mcat","fifa_active","kickoff_utc","_decision","hk_odds","unit"]].reset_index(drop=True)
        out["window_id"] = ident["window"]
        out["legal_mask"] = mask
        out[P] = cold
        if st["state"] == "MODEL_SAVED":
            data = out.to_parquet(index=False)
            atomic(folder/"oof.parquet",data)
            advance(folder,st,"OOF_SAVED",oof_sha256=sha(data))
        saved = pd.read_parquet(io.BytesIO(signed(folder/"oof.parquet",st["oof_sha256"])))
        pd.testing.assert_frame_equal(out,saved,check_exact=True,check_dtype=False)
        if saved.match_id.dtype != np.dtype("int64") or not np.array_equal(saved[P].to_numpy(),cold):
            raise ValueError("OOF keys or predictions differ from cold model")
        if st["state"] == "OOF_SAVED":
            advance(folder,st,"EVALUATED",rows=len(saved),max_illegal_mass=0.0,
                    max_warm_cold=0.0,max_cold_oof=0.0,full_pool=metrics(saved))
        if st["state"] == "EVALUATED":
            advance(folder,st,"VERIFIED")


def window_task(out,w,tr,va,fs,cfg,common):
    low_priority()
    for space,cols in fs.items():
        for recipe in RECIPES:
            ident = dict(common,window=w,space=space,recipe=recipe,seed=42)
            run_arm(out/w/(space+"_"+recipe),ident,tr,va,cols,cfg,recipe)


def ic(x,y):
    r = x.rank().corr(y.rank()) if len(x)>1 and x.nunique()>1 and y.nunique()>1 else np.nan
    return float(r) if np.isfinite(r) else None


def metrics(f):
    if f.empty:
        return dict(rows=0)
    p = f[P].to_numpy()
    yi = np.searchsorted(U,f.unit)
    bins = np.minimum(np.floor(p.max(axis=1)*10).astype(np.int64),9)
    err = p.max(axis=1) - (yi==p.argmax(axis=1))
    ev = pd.Series(p @ U,index=f.index)
    return dict(rows=len(f),fixtures=f.match_id.nunique(),
                LL=float(-np.log(p[np.arange(len(p)),yi].clip(1e-15,1)).mean()),
                RPS=float(np.square((p-np.eye(5)[yi]).cumsum(axis=1)[:,:4]).mean()),
                ECE=float(np.abs(np.bincount(bins,weights=err,minlength=10)).sum()/len(f)),
                rank_ic={c:ic(ev.loc[i],f.unit.loc[i]) for c,i in
                         {"all":f.index,**f.groupby("mcat").groups}.items()})


def selections(f):
    order=["ev_unit","match_id","market","side","line"]
    ordered = f.sort_values(order,ascending=[False,True,True,True,True],kind="stable")
    best = ordered.drop_duplicates("match_id")
    # 同量 K=各窗 fixture 数的 25% 向上取整；仅为离线诊断。
    top = pd.concat([g.head((len(g)+3)//4) for _,g in best.groupby("window_id")])
    # 每日 Early 单批，只在本次可见候选中 EV>0、每场至多一手、最多8，不造稀疏窗 q 历史。
    batch = best.loc[best.ev_unit.gt(0)].groupby("_decision",sort=False).head(8)
    def report(g):
        return dict(picks=len(g),unit=float(g.unit.sum()),water=float(settlement_pnl(g.unit,g.hk_odds).sum()))
    return {"per_window_top25":report(top),"early_batch_positive_ev_cap8":report(batch)}


def collect(out,wins):
    stats = load_stats()
    arms = {}
    for space in ("new43F","new37F"):
        for recipe in RECIPES:
            frames = []
            for w in wins:
                folder = out/w/(space+"_"+recipe)
                state = json.loads((folder/"state.json").read_bytes())
                if state["state"] != "VERIFIED":
                    raise ValueError("incomplete fit cell")
                frames.append(pd.read_parquet(io.BytesIO(signed(folder/"oof.parquet",state["oof_sha256"]))))
            arms[space+"_"+recipe]=pd.concat(frames,ignore_index=True)
        a,b = [arms[space+"_"+r] for r in RECIPES]
        meta = a.drop(columns=P)
        pd.testing.assert_frame_equal(meta,b.drop(columns=P),check_exact=True)
        dual = a.copy()
        dual[P] = (a[P]+b[P])*.5
        check_p(dual[P].to_numpy(),dual.legal_mask.to_numpy())
        arms[space+"_DUAL"]=dual
    scores = {}
    for arm,f in arms.items():
        f["ev_unit"] = f[P].to_numpy() @ U
        scores[arm] = dict(full=metrics(f),fifa_active=metrics(f[f.fifa_active]),
                           seasons={s:metrics(g) for s,g in f.groupby("season")},
                           selection_diagnostics=selections(f))
    contrasts = []
    for recipe in [*RECIPES,"DUAL"]:
        a,b = [arms[space+"_"+recipe] for space in ("new37F","new43F")]
        pd.testing.assert_frame_equal(a.drop(columns=[*P,"ev_unit"]),b.drop(columns=[*P,"ev_unit"]),check_exact=True)
        for metric in ("five_state_ll","five_state_rps"):
            # 配对行差为可加终点。显式补足 UTC 开球月映射到 BJT 销售日的完整轴，
            # 包括首尾双空日；非连续代表窗之间不拼接。点估计按实际机会数加权。
            days = pd.DataFrame({"window":a.window_id,"day":stats.sales_day(a),
                                 "delta":stats._row_values(b,metric)-stats._row_values(a,metric)})
            daily = []
            for w,group in days.groupby("window",sort=True):
                month = pd.Timestamp(w.split("_")[1]+"-01")
                axis = pd.date_range(month-pd.Timedelta(days=1),month+pd.offsets.MonthEnd(),
                                     freq="D").strftime("%Y-%m-%d")
                g = group.groupby("day").delta.agg(value="mean",weight="count")
                if not g.index.isin(axis).all():
                    raise ValueError("sales day outside prespecified UTC month")
                daily.append(g.reindex(axis,fill_value=0.).rename_axis("day").reset_index().assign(window=w))
            contrasts.append(dict(recipe=recipe,metric=metric,**stats.daily_mean_bootstrap(
                pd.concat(daily,ignore_index=True),B=2000,seed=42,block_days=7)))
    stats.adjust_pvalues(contrasts,"holm")
    atomic(out/"e1_early_v2_eval_summary.json",json_bytes({
        "arms":scores,"paired_new43_minus_new37":contrasts,"windows":wins,
        "notes":"同一新表；DUAL 为等权合法五态（0 fit）；ECE=top-label 10 bins。单批固定阈值不是有历史 q25 的产品收益。"
    }))


def ledger(out,wins):
    counts=dict(actual_executed_fits=0,failed_fits=0,successful_model_assets_saved=0,
                budget_deducted_fits=0,unknown_interrupted_starts=0)
    for p in out.glob("*/*/state.json"):
        st=json.loads(p.read_bytes())
        if st["identity"]["window"] not in wins:
            raise ValueError("unexpected window in run root")
        if "FIT_STARTED" in st["history"]:
            counts["budget_deducted_fits"]+=1
            if st.get("fit_returned") or "fit_error" in st:
                counts["actual_executed_fits"]+=1
            else:
                counts["unknown_interrupted_starts"]+=1
            if "fit_error" in st:
                counts["failed_fits"]+=1
        counts["successful_model_assets_saved"]+=int("MODEL_SAVED" in st["history"])
    if counts["budget_deducted_fits"]>24:
        raise ValueError("budget exceeded")
    atomic(out/"e1_24fit_ledger.json",json_bytes(counts))
    return counts


def execute(args):
    if not 1<=args.workers<=6:
        raise ValueError("workers must be 1..6")
    low_priority()
    cfg = config()
    g = json.loads(signed(args.gate,args.gate_sha256))
    validate_gate(g,cfg)
    wins = g["selected_windows"]
    f,folds = inputs(args.data,g,cfg)
    fs = spaces(cfg)
    common=dict(maturity_evidence="m008_floor_proxy_150m; not first-publication evidence",
                gate_sha256=args.gate_sha256,data_sha256=PIN,spaces=fs,config=b4.base.semantic(cfg),
                code={Path(p).name:b4.base.file_sha(Path(p)) for p in
                      [__file__,b4.__file__,b4.base.__file__,b4.b3.__file__,b4.batch.__file__,
                       sys.modules[b4.geometry.__module__].__file__,HERE/"eval_stats_unified.py"]},
                versions={p:importlib.metadata.version(p) for p in
                          ["numpy","pandas","scipy","joblib","lightgbm","xgboost","pyarrow"]},
                python=sys.version)
    # 同一物理 run root 只允许一个协调者；identity 不匹配不覆盖旧资产。
    with exclusive(OUT):
        for w in wins:
            for space in fs:
                for recipe in RECIPES:
                    d=OUT/w/(space+"_"+recipe)
                    with exclusive(d):
                        init_state(d,dict(common,window=w,space=space,recipe=recipe,seed=42))
        ledger(OUT,wins)
        if args.precheck:
            print("PRECHECKED: 6 windows, 24 cells, 0 new fits")
            return
        if args.run_all:
            for s in fs:
                for r in RECIPES:
                    state=json.loads((OUT/wins[0]/(s+"_"+r)/"state.json").read_bytes())
                    if state["state"]!="VERIFIED":
                        raise ValueError("canary incomplete")
            # 重读首窗所有签名与预测，不依赖状态字符串。
        try:
            def task(w):
                ti,vi=folds[w]
                return (OUT,w,f.loc[ti],f.loc[vi],fs,cfg,common)
            window_task(*task(wins[0]))
            if args.run_all:
                with ProcessPoolExecutor(max_workers=args.workers,initializer=low_priority,
                                         mp_context=multiprocessing.get_context("spawn")) as pool:
                    todo=iter(wins[1:]); pending=set()
                    while True:
                        while len(pending)<args.workers:
                            w=next(todo,None)
                            if w is None:
                                break
                            pending.add(pool.submit(window_task,*task(w)))
                        if not pending:
                            break
                        done,pending=wait(pending,return_when=FIRST_COMPLETED)
                        for future in done:
                            future.result()
                collect(OUT,wins)
        finally:
            ledger(OUT,wins)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    for flag in ("precheck","canary","run-all"):
        mode.add_argument("--"+flag,action="store_true")
    p.add_argument("--gate",type=Path,default=HERE/"receipts/e0_early_v2_gate_receipt.json")
    p.add_argument("--gate-sha256",required=True,help="独立保存的 E0 PASS 回执原字节 SHA-256")
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--workers",type=int,default=2)
    execute(p.parse_args())


if __name__ == "__main__":
    main()

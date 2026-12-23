"""历史记忆专项。原 v1 配方不变；--stage bridge/history/all 可分批使用同一输出目录。
例：python -B scripts/kaggle_m3_history_runner.py --data-dir PACK --out-dir RUN --reuse-c1-dir NIGHT
全窗与冒烟必须使用不同 RUN。历史地板代理仅在显式 --allow-m008-floor-proxy 时可用。
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataprep.clock import history_ready_at, planned_cutoff
from scripts import kaggle_m3_batch_runner as batch
from scripts import kaggle_m3_six_cell_map as base
from scripts import eval_m3_batch_contract as ev

B0, B1, B2 = "B0_C1_ALL20_Full_36M", "B1_GC16_Full_36M", "B2_GC16_CommonFeat_36M"
MONTHS = {B0: 36, B1: 36, B2: 36, **{f"H{n}_GC16_CommonFeat_{n}M": n for n in (48, 60, 72)},
          "HALL_GC16_CommonFeat_All": 240}
TARGET = {"UNB": "C1", "UNIT": "T02_UNIT", "5STATE": "T03_5STATE"}
SEASONS = [f"{i}-{str(i+1)[2:]}" for i in range(2019, 2026)]
GC = sorted(m for m in base.ALL20 if "card" not in m)


def choices(raw, allowed):
    items = raw.split(",")
    if len(set(items)) != len(items) or not set(items) <= set(allowed):
        raise ValueError(f"invalid or duplicate selection: {raw}")
    return items


def manifest_seasons(manifest, lane):
    raw = manifest.get("seasons")
    if raw is None:
        raw = ((manifest.get("files") or {}).get(f"{lane}_hist1926.parquet") or {}).get("seasons")
    if isinstance(raw, dict):
        return sorted(raw.keys())
    return sorted(raw) if isinstance(raw, list) else []


def manifest_sha(manifest, lane):
    top = manifest.get("data_sha256")
    if isinstance(top, dict) and lane in top:
        return top[lane]
    return ((manifest.get("files") or {}).get(f"{lane}_hist1926.parquet") or {}).get("data_sha256")


def common_features(manifest, cfg, lane):
    cols = manifest["common_legal_features"][lane]
    if (not isinstance(cols, list) or not cols or len(set(cols)) != len(cols)
            or not set(cols) <= set(cfg["tracks"][lane]["full_features"])
            or sorted(manifest["common_markets_mcat"]) != ["corner", "goal"]
            or manifest_seasons(manifest, lane) != SEASONS):
        raise ValueError("invalid historical manifest: features/markets/seasons")
    return cols


def prepare(raw, lane, cfg, allow_proxy):
    """19/20 历史包可以只有 GC16；旧 prepare 专用于四季 ALL20，不改其准入合同。"""
    full = cfg["tracks"][lane]["full_features"]
    df = raw.copy()
    if df.empty or not df.columns.is_unique or str(df.match_id.dtype) not in {"int64","Int64"} or df.match_id.isna().any() or df.match_id.min() < 1:
        raise ValueError("empty/duplicate columns or expected positive int64 match_id")
    df["match_id"] = df.match_id.astype(np.int64)
    if "side" not in df.columns and "side_tag" in df.columns:
        df["side"] = df["side_tag"]
    if "market_name" not in df.columns and "market" in df.columns:
        df["market_name"] = df["market"]
    if (not df.season.isin(SEASONS).all() or not df.market_key.isin(base.ALL20).all()
            or (df.market.isin(base.ALL20) & df.market.ne(df.market_key)).any()
            or df.market.astype(str).str.casefold().isin(["btts", "双方进球"]).any()
            or not df.side.eq(df.side_tag).all() or not df.side.isin(["home","away","over","under"]).all()):
        raise ValueError("invalid market/side/season, stress season forbidden")
    df["market"] = df.market_key
    kick = pd.to_datetime(df.kickoff_utc, format="mixed", utc=True, errors="raise")
    year = df.season.str[:4].astype(np.int64)
    # 19/20 延长赛季允许次年夏天真实补赛；Dev 月窗仍采用原 v1 时间身份。
    normal = kick.dt.year.sub(kick.dt.month.lt(7).astype(np.int64)).eq(year)
    covid = df.season.eq("2019-20") & kick.between("2020-07-01", "2020-09-01", inclusive="left")
    if not (normal | covid).all() or kick.isna().any() or (kick >= pd.Timestamp("2026-07-01",tz="UTC")).any():
        raise ValueError("actual kickoff/season mismatch")
    df["kickoff_utc"] = kick
    if lane == "big5_early":
        if not df.opening_covered.isin([False, True]).all():
            raise ValueError("invalid opening_covered")
        df = df.loc[df.opening_covered.eq(True)].copy()
    want_cat = np.where(df.market.str.contains("corner"), "corner", np.where(df.market.str.contains("card"), "card","goal"))
    if not df.mcat.eq(want_cat).all():
        raise ValueError("market_key vs mcat conflict")
    df = df[df.market.isin(GC)].copy()
    if (df.empty or set(df.market) != set(GC) or df[base.KEY+batch.META].isna().any().any()
            or df.duplicated(base.KEY).any() or not np.isfinite(df.line).all()
            or df.groupby("match_id").kickoff_utc.nunique().gt(1).any()
            or not df.unit.isin(batch.UNITS).all() or not df.y_unb.eq(df.unit.ge(0)).all()
            or not np.isfinite(df.hk_odds).all() or df.hk_odds.le(0).any()
            or any(not df[k].isin(vals).all() for k, vals in batch.VALUES.items())):
        raise ValueError("incomplete/invalid GC16 opportunities, metadata or settlement")
    for col in full:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if np.isinf(df[col].to_numpy(dtype=np.float64, na_value=np.nan)).any():
            raise ValueError(f"infinite feature: {col}")
    kick = df.kickoff_utc
    pub = pd.to_datetime(df.label_available_at, format="mixed", utc=True, errors="raise")
    if pub.isna().any() or pub.lt(kick).any():
        raise ValueError("missing/impossible publication")
    source = df.get("label_ready_source", pd.Series("", index=df.index)).fillna("")
    if not allow_proxy and (source.str.contains("proxy|unknown",case=False).any()
            or (pub.eq(kick + pd.Timedelta(minutes=150)) & ~source.isin(["explicit_end_ts","label_available_at","official"])).any()):
        raise ValueError("floor proxy requires explicit historical opt-in")
    df["label_available_at"] = pub
    pairs = list(zip(kick, pub))
    ready = {key: history_ready_at(*key) for key in set(pairs)}
    df["_ready"] = [ready[key] for key in pairs]
    anchors = {k: planned_cutoff(cfg["tracks"][lane]["clock"], kickoff_at=k,
                                sales_day=(k.tz_convert("Asia/Shanghai")-pd.Timedelta(hours=12)).date()) for k in kick.unique()}
    df["_decision"] = kick.map(anchors)
    if df._decision.gt(kick).any():
        raise ValueError("decision after kickoff")
    return df.sort_values(["kickoff_utc", *base.KEY], kind="stable").reset_index(drop=True)


def row_hash(idx):
    # 行号只在同一 SHA 的底表、同一排序及资格合同内有意义；不混用跨包裸行号。
    return sha256(np.asarray(idx, dtype="<i8").tobytes()).hexdigest()


def fingerprint(data_sha, tr_hash, va_hash, cols, target, weight_mode, params, seeds):
    return base.semantic([data_sha, tr_hash, va_hash, list(cols), target, weight_mode, params, list(seeds)])


# 进程池共享只读底表；每进程启动时按需加载一次，避免跨进程序列化大表。
_WORKER_STATE = {}


def _init_worker(parquet_path, lane, cfg, allow_proxy):
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[_k] = "1"
    raw = pd.read_parquet(parquet_path)
    _WORKER_STATE["df"] = prepare(raw, lane, cfg, allow_proxy)
    _WORKER_STATE["cfg"] = cfg


def _run_fold_task(task):
    key, t_idx, v_idx, cols, target, cutoff, part_str, sign_str, owner = task
    t0 = time.time()
    df = _WORKER_STATE["df"]
    va = df.loc[v_idx]
    preds = batch.fit_fold(df.loc[t_idx], va, cols, _WORKER_STATE["cfg"], TARGET[target], cutoff)
    if not preds.index.equals(va.index):
        raise ValueError("prediction rows differ from valid fold")
    part, sign = Path(part_str), Path(sign_str)
    tmp = part.with_suffix(f".tmp.{os.getpid()}.parquet")
    preds.to_parquet(tmp, index=True)
    tmp.replace(part)
    batch.save_json(sign, dict(key=key, sha=base.file_sha(part), owner=owner))
    return key, owner, time.time() - t0


def load_c1(directory, lane, cfg, expected, proxy):
    if directory is None:
        raise ValueError("B0 requires --reuse-c1-dir; never fit a substitute")
    path = Path(directory)/f"{lane}_C1.receipt.json"
    pred, ident, _ = ev.load_cell(path, lane, "C1", cfg, None)
    clock = cfg["tracks"][lane].get("historical_proxy_note", cfg["tracks"][lane]["clock"])
    expected_id = dict(model="lightgbm", exp_id="C1", history_months=36, target_type="UNB",
                       data_sha256=cfg["tracks"][lane]["data_sha256"], verify_sha256=True, clock=clock,
                       feature_order_sha256=base.semantic(cfg["tracks"][lane]["full_features"]),
                       maturity_evidence="m008_floor_proxy_150m" if proxy else "explicit_publication")
    if any(ident.get(k) != v for k,v in expected_id.items()):
        raise ValueError("B0 requires original signed frozen C1")
    pred = pred.loc[pred.window_id.isin(expected.window_id) & pred.market.isin(GC)]
    keys = ["window_id", *base.KEY]
    p = pred.set_index(keys,verify_integrity=True).sort_index()
    e = expected.set_index(keys,verify_integrity=True).sort_index()
    if not p.index.equals(e.index):
        raise ValueError("B0 common evaluation keys differ (no intersection fallback)")
    for col in e.columns:
        if col in ["ready_at","decision_at","kickoff_utc","window_cutoff_utc","label_available_at"]:
            ok = pd.to_datetime(p[col],utc=True,format="mixed").eq(e[col])
        else:
            ok = p[col].eq(e[col])
        if not ok.all():
            raise ValueError("B0 common metadata differs: "+col)
    return p.reset_index()[[*keys,"raw_score","seed_std","prob_unb",*ev.SEEDS]], base.file_sha(path)


def run(data_dir, out_dir, lane, exps, targets, smoke=0, resume=False, c1_dir=None, proxy=False, workers=1, *, cfg=None):
    cfg = cfg or base.load_config()
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if set(exps)-MONTHS.keys() or set(targets)-TARGET.keys() or not exps or not targets:
        raise ValueError("unknown experiments/targets")
    if exps == [B0] and "UNB" not in targets:
        raise ValueError("frozen B0 only provides UNB")
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    manifest_path = data_dir/"manifest.json"
    manifest = ev.read_json(manifest_path)
    common = common_features(manifest, cfg, lane)
    path = data_dir/f"{lane}_hist1926.parquet"
    sha = base.file_sha(path)
    if sha != manifest_sha(manifest, lane):
        raise ValueError(f"{lane}: history pack SHA mismatch")
    cache = out_dir/"fold_cache"
    cache.mkdir(parents=True,exist_ok=True)
    signature = dict(config=base.semantic(cfg), manifest=base.file_sha(manifest_path), smoke_windows=smoke,
                     allow_floor_proxy=proxy, code=[base.file_sha(Path(f)) for f in (__file__,batch.__file__,base.__file__,ev.__file__, ROOT/"products/settlement.py",ROOT/"dataprep/clock.py")],
                     env={pkg:version(pkg) for pkg in ["lightgbm","numpy","pandas","pyarrow","scikit-learn"]})
    stamp = out_dir/"scope.json"
    if stamp.exists() and ev.read_json(stamp) != signature:
        raise ValueError("output scope changed; choose a fresh directory")
    batch.save_json(stamp,signature)
    raw = pd.read_parquet(path)
    if set(raw.season) != set(manifest_seasons(manifest, lane)):
        raise ValueError("manifest seasons disagree with history pack")
    df = prepare(raw,lane,cfg,proxy)
    del raw
    params = dict(lightgbm=cfg["models"]["lightgbm"], threads=1, force_col_wise=True,
                  runtime=signature["env"], code=signature["code"], lane=lane)
    plans = {}
    owners = {}
    precomputed = set()
    if workers > 1:
        # 预先去重收集所有待训唯一折，由多进程池并行落盘到 fold_cache；每进程内部仍严格单线程。
        pending, planned_keys = [], set()
        for exp in exps:
            months = MONTHS[exp]
            if months not in plans:
                plans[months] = base.windows(df, dict(cfg, reference=dict(cfg["reference"], history_months=months)), smoke)
            if exp == B0:
                continue
            cols = cfg["tracks"][lane]["full_features"] if exp == B1 else common
            for target in targets:
                name = f"{lane}_{exp}_{target}"
                rc = out_dir / (name + ".receipt.json")
                if rc.exists() and resume:
                    continue
                for w, t, v in plans[months]:
                    th, vh = row_hash(t), row_hash(v)
                    key = fingerprint(sha, th, vh, cols, target, "equal", params, cfg["seeds"])
                    if key in planned_keys:
                        continue
                    part, sign = cache / (key + ".parquet"), cache / (key + ".json")
                    if resume and sign.exists() and part.exists():
                        planned_keys.add(key)
                        continue
                    planned_keys.add(key)
                    cutoff = batch.cutoff_for(w, df.loc[v])
                    pending.append((key, np.asarray(t), np.asarray(v), list(cols), target, cutoff,
                                    str(part), str(sign), name + "/" + w))
        if pending:
            t_pool = time.time()
            print(f"[{lane}] parallel fit: {len(pending)} unique folds with workers={workers}", flush=True)
            done = 0
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                     initargs=(str(path), lane, cfg, proxy)) as ex:
                futs = [ex.submit(_run_fold_task, task) for task in pending]
                for fut in as_completed(futs):
                    k_done, own_done, dt = fut.result()
                    precomputed.add(k_done)
                    done += 1
                    elapsed = time.time() - t_pool
                    eta_min = (elapsed / done) * (len(pending) - done) / 60.0
                    print(f"[{lane}] [{done}/{len(pending)}] {own_done} ({dt:.1f}s, ETA {eta_min:.1f}m)", flush=True)
    for exp in exps:
        months = MONTHS[exp]
        if months not in plans:
            plans[months] = base.windows(df,dict(cfg,reference=dict(cfg["reference"],history_months=months)),smoke)
        plan = plans[months]
        cols = cfg["tracks"][lane]["full_features"] if exp in [B0,B1] else common
        for target in targets:
            if exp == B0 and target != "UNB":
                continue
            name = f"{lane}_{exp}_{target}"
            rc = out_dir/(name+".receipt.json")
            pq = out_dir/(name+".parquet")
            if rc.exists() and not resume:
                raise FileExistsError(f"existing {name}; use --resume or separate output")
            if rc.exists():
                prior = ev.read_json(rc)
                if (prior["scope"] != signature or prior["data_sha256"] != sha
                        or not pq.exists() or base.file_sha(pq) != prior["oof_sha256"]):
                    raise ValueError("corrupt or stale completed history experiment")
            frames, logs = [], []
            c1 = None
            c1_sha = None
            if exp == B0:
                wanted = pd.concat([batch.meta_frame(df.loc[v],w,batch.cutoff_for(w,df.loc[v])) for w,_,v in plan])
                c1,c1_sha = load_c1(c1_dir,lane,cfg,wanted,proxy)
            for w,t,v in plan:
                tr,va = df.loc[t],df.loc[v]
                cutoff = batch.cutoff_for(w,va)
                frame = batch.meta_frame(va,w,cutoff)
                th,vh = row_hash(t),row_hash(v)
                key = fingerprint(sha,th,vh,cols,target,"equal",params,cfg["seeds"])
                owner = None
                if exp == B0:
                    frame = frame.merge(c1.loc[c1.window_id.eq(w)],on=["window_id",*base.KEY],validate="one_to_one")
                    owner = "original_night_C1"
                else:
                    part, sign = cache/(key+".parquet"), cache/(key+".json")
                    if key in owners or key in precomputed or (resume and sign.exists()):
                        signed = ev.read_json(sign)
                        if signed["key"] != key or signed["sha"] != base.file_sha(part):
                            raise ValueError("corrupt fold cache: "+key)
                        preds = pd.read_parquet(part)
                        # 首次写入该折的归属者不算复用；与单进程 dedup_reused_from 口径保持一致。
                        owner = None if signed["owner"] == name+"/"+w else signed["owner"]
                    else:
                        preds = batch.fit_fold(tr,va,cols,cfg,TARGET[target],cutoff)
                        tmp = part.with_suffix(".tmp.parquet")
                        preds.to_parquet(tmp,index=True)
                        tmp.replace(part)
                        batch.save_json(sign,dict(key=key,sha=base.file_sha(part),owner=name+"/"+w))
                    if not preds.index.equals(va.index):
                        raise ValueError("prediction rows differ from valid fold")
                    owners[key] = name+"/"+w
                    frame = frame.join(preds)
                start = tr.kickoff_utc.min()
                log = dict(track=lane,exp_id=exp,target=target,window_id=w,requested_hist_months=months,
                           actual_hist_months=(cutoff-start).total_seconds()/(86400*30.4375),
                           train_min_kickoff=start.isoformat(), train_max_ready=tr._ready.max().isoformat(),
                           train_rows=len(tr),valid_rows=len(va),effective_markets=sorted(tr.market.unique()),
                           feature_nonnull_min_rate=float(tr[cols].notna().mean().min()),train_row_ids_hash=th,
                           valid_row_ids_hash=vh,dedup_fingerprint=key,dedup_reused_from=owner)
                if exp == B0:  # C1 的真实训练明细不能由新包反推。
                    for col in ("actual_hist_months","train_min_kickoff","train_max_ready","train_rows",
                                "effective_markets","feature_nonnull_min_rate","train_row_ids_hash","dedup_fingerprint"):
                        log[col] = None
                logs.append(log)
                frames.append(frame)
            tmp = pq.with_suffix(".tmp.parquet")
            pd.concat(frames,ignore_index=True).to_parquet(tmp,index=False)
            tmp.replace(pq)
            batch.save_json(rc,dict(status="DONE",track=lane,exp_id=exp,target=target,scope=signature,
                                   clock=cfg["tracks"][lane].get("historical_proxy_note",cfg["tracks"][lane]["clock"]),
                                   data_sha256=sha,c1_receipt_sha256=c1_sha,oof_sha256=base.file_sha(pq),folds=logs))
    logs = [l for r in sorted(out_dir.glob("*.receipt.json")) for l in ev.read_json(r)["folds"]]
    batch.save_json(out_dir/"fold_ledger.json",logs)
    pd.DataFrame(logs).to_csv(out_dir/"fold_ledger.csv",index=False,encoding="utf-8-sig")
    return logs


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("data-dir","out-dir"):
        p.add_argument("--"+opt,type=Path,required=True)
    p.add_argument("--reuse-c1-dir",type=Path)
    p.add_argument("--tracks",default="big5_early,big5_live")
    p.add_argument("--targets",default="UNB")
    p.add_argument("--stage",choices=["bridge","history","all"],default="all")
    p.add_argument("--experiments",help="逗号分隔；显式指定优先于 stage。")
    p.add_argument("--smoke-windows",type=int,default=0)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--allow-m008-floor-proxy",action="store_true")
    p.add_argument("--workers",type=int,default=1)
    a = p.parse_args()
    exps = choices(a.experiments,MONTHS) if a.experiments else list(MONTHS)[{"all":slice(None),"bridge":slice(3),"history":slice(2,None)}[a.stage]]
    for track in choices(a.tracks,ev.LANES):
        run(a.data_dir,a.out_dir,track,exps,choices(a.targets,TARGET),a.smoke_windows,a.resume,a.reuse_c1_dir,a.allow_m008_floor_proxy,a.workers)

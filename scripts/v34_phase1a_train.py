"""Phase 1A: one preregistered Live window, three training budgets, five OOF arms."""
from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import os
import time
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
             "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from model.configs import V34_LIVE_CLEAN as SPEC
from model.core import v2_engine
from model.core.antisym import make_pair_diff
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.feature_sets import get_feature_set
from model.core.raw_oof_store import RawOOFStore, _raw_frame
from prediction import v34_recipe as vr
from products.settlement import settlement_pnl

ROOT = Path(os.environ.get("V4_RESEARCH_ROOT", Path(__file__).resolve().parents[1])).resolve()
OUT = ROOT / "artifacts/v4_phase1a_live6w"
SMOKE = "2024-25_2024-11"
LEGACY_SPENT = 3
TOTAL_BUDGET = 21
TRAIN_GROUPS = ("J", "TT-H", "TT-S")
WINDOWS = ("2023-24_2023-11", "2023-24_2024-03", SMOKE, "2024-25_2025-03", "2025-26_2025-11", "2025-26_2026-03")
DEV = ("2022-23", "2023-24", "2024-25", "2025-26")
J1 = "closing_j1_proxy"
T20 = "strict_t20"
D_FILES = ("artifacts/m3_final_val/local_t20_lgbm/big5_live_B04_B_5state_init_score.parquet",
           "artifacts/m3_final_val/cloud_out/t20_xgb/big5_live_B04_C_hist_freq_prior_resid_xgb.parquet")
PROBS = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
UNIT = np.array([-1., -.5, 0., .5, 1.])
D_KEY = ["match_id", "market_key", "side_tag"]
F, _ = get_feature_set(SPEC.feature_set)
META = list(vr._REQUIRED_META) + list(vr._OPTIONAL_META)
KEEP = list(dict.fromkeys([*META, "kickoff_utc", "team_played_min", "pool_tag", "hk_odds", "y_win",
                           "y_unb", "y_push", "unit", "label_available_at", "luck_overperf", "eff_line", *F]))


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def utc(vals):
    return pd.to_datetime(vals, utc=True, format="mixed")


def json_write(dest, data):
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8-sig")
    tmp.replace(dest)


def restrict_dev(path, columns):
    # Mixed J1 row group: read only season index first; never materialize exposure rows/labels.
    pf = pq.ParquetFile(path)
    seasons = pf.read(columns=["season"], use_threads=False).column(0).to_pandas()
    dev = seasons.isin(DEV).to_numpy()
    n = int(dev.sum())
    check(n > 0 and dev[:n].all() and (~dev[n:]).all() and seasons.iloc[n:].eq("2026-27").all(),
          "Dev is not a contiguous physical prefix; do not read payload")
    chunks = pf.iter_batches(batch_size=n, columns=columns, use_threads=False)
    table = next(chunks)
    check(table.num_rows == n, "unexpected Parquet batch boundary")
    df = table.to_pandas(use_threads=False)
    check(df.season.isin(DEV).all(), "not Dev")
    return df


def assert_window(w, root):
    pre = json.loads((root / "artifacts/m3_t2_poc/poc_manifest.json").read_text(encoding="utf-8-sig"))["pre_registration"]
    check(pre["stage1"] == [SMOKE] and tuple(pre["stage2"]) == WINDOWS and w in WINDOWS,
          "window differs from preregistration")
    check(ROOT.resolve() != root.resolve(), "refuse shared worktree writes")


def read_pool(path, clock):
    actual = pq.ParquetFile(path).schema_arrow.names
    c = list(dict.fromkeys([k for k in KEEP if k in actual]
                           + (["_decision", "strict_quote_time", "quote_timestamp"] if clock == T20 else [])))
    check(set(F) <= set(c) and len(F) == 54, "Live 54F contract")
    df = restrict_dev(path, c)
    df = df.loc[df.pool_tag.isin(["Real_Asian", "Derived_Star"]) &
                df[["unit", "y_win", "y_unb", "y_push", "hk_odds"]].notna().all(axis=1)].copy()
    check(df.match_id.dtype == np.dtype("int64") and df.unit.isin(UNIT).all(), "ID/label contract")
    df.loc[df.mcat.ne("goal"), "luck_overperf"] = 0.
    ko = utc(df.kickoff_utc)
    available = utc(df.label_available_at)
    ready = ko + pd.Timedelta(minutes=150)
    df["_ready"] = ready.where(available.isna() | (available <= ready), available)
    df["_when"] = ko if clock == J1 else utc(df["_decision"])
    if clock == T20:
        check(df["_when"].eq(ko - pd.Timedelta(minutes=20)).all() and
              all((utc(df[k]) <= df["_when"]).all() for k in ("strict_quote_time", "quote_timestamp")),
              "strict quote time absent/late or T-20 anchor drift")
        df["decision_as_of_utc"] = df["_when"]
    return df


def load_source(path, clock, meta, w, frozen=None):
    df = read_pool(path, clock)
    ko = utc(df.kickoff_utc)
    stop = pd.Timestamp(meta["train_cutoff_utc"])
    tr = df.loc[(ko < stop) & (df["_ready"] <= stop)].reset_index(drop=True)
    month = pd.Timestamp(w.split("_")[1] + "-01", tz="UTC")
    mask = (ko >= month) & (ko < month + pd.offsets.MonthBegin(1)) & df.season.eq(w.split("_")[0])
    # 历史 J1 工具以冻结 L0 验证赛事实体名单定义候选，不等同于今日整月库存。
    # L0 名单独立逐窗验签记录见 six_j1_historical_l0_contract.json；仅 J1 路径，T20 不裁剪。
    if frozen is not None:
        check(clock==J1,"frozen validation list only for J1")
        allowed=frozen["valid_raw"].match_id.unique()
        check(set(allowed)<=set(df.loc[mask,"match_id"]),"frozen J1 fixture outside declared legal month")
        mask &= df.match_id.isin(allowed)
    valid = df.loc[mask].reset_index(drop=True)
    head, tail, rounds, cut = v2_engine._ref_scale_split(tr)
    check(len(valid) and len(head) and len(tail), "empty window or prefix")
    check(not set(tr.match_id).intersection(valid.match_id) and not set(head.match_id).intersection(tail.match_id),
          "overlapping train/eval fixtures")
    check(head["_ready"].max() < tail["_when"].min() and tr["_ready"].max() < stop <= valid["_when"].min(),
          "maturity or cutoff leakage")
    if frozen is not None:
        check(len(tr) == meta["fit_count"] and meta["cal_rounds"] == rounds[rounds > cut].tolist(), "J1 frozen prefix")
        for f, key in [(tail, "cal_tail_raw"), (valid, "valid_raw")]:
            ref = frozen[key].filter(regex="^(?!comp__)").reset_index(drop=True)
            pd.testing.assert_frame_equal(f[list(ref)].reset_index(drop=True), ref, check_exact=True)
    for subset in (tr, valid):
        check(subset[list(vr._REQUIRED_META)].notna().all().all(), "missing model identity")
        g = subset.groupby("pair_id", sort=False)
        side_type = subset.side_tag.map({"home":1, "away":1, "over":2, "under":2, "yes":3, "no":3})
        check(not subset.duplicated(["pair_id","side_tag"]).any() and g.size().max() <= 2 and
              side_type.notna().all() and side_type.groupby(subset.pair_id).nunique().max()==1 and
              g[["match_id","_when","mcat","kind","is_half"]].nunique().le(1).all().all(), "ambiguous physical pair")
    return tr, valid, head.index, tail.index, stop


def d_pred(valid, w, root):
    pool = valid.set_index(D_KEY, verify_integrity=True)
    pvecs = []
    for path in D_FILES:
        cols = list(dict.fromkeys(["season", "window_id", *D_KEY, "line", "hk_odds", "unit", "price_origin",
                                   "decision_at", "legal_mask", *PROBS]))
        rows = restrict_dev(root / path, cols)
        f = rows.loc[rows.window_id.eq(w)].set_index(D_KEY, verify_integrity=True)
        check(f.index.symmetric_difference(pool.index).empty, f"D-Live keys differ: {path}")
        f = f.reindex(pool.index)
        for k in ("line", "hk_odds", "unit", "price_origin", "season"):
            check(np.array_equal(pool[k].to_numpy(), f[k].to_numpy()), f"D-Live {k} mismatch: {path}")
        check(np.array_equal(utc(f.decision_at).to_numpy(), pool["_when"].to_numpy()), "D-Live decision time mismatch")
        p = f[PROBS].to_numpy(dtype="float64")
        check(np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(axis=1), 1, rtol=0, atol=1e-6),
              "bad 5-state probabilities")
        legal = np.asarray(f.legal_mask.to_list())
        if legal.ndim == 1:
            if legal.dtype.kind in "iu":
                legal = (legal[:,None] & (1 << np.arange(5))) != 0
            else:
                legal = np.asarray([[int(v) for v in str(m)] for m in legal])
        check(legal.shape == p.shape and np.isin(legal, [0,1]).all() and (p[~legal.astype(bool)] == 0).all(),
              "illegal five-state mass")
        pvecs.append(p)
    probs = (pvecs[0] + pvecs[1]) * .5
    score = probs @ UNIT
    return make_rows(w, "D-Live", T20, valid, score, score, probs)


# 仅输出归一化；独立重训仍使用原始底表 dtype 与物理行序。
STR_COLS = ("pair_id","market","market_key","side_tag","price_origin","season","league","mcat","kind",
            "pool_tag","window_id","arm","clock","decision_time_semantics","sales_day")
INT_COLS = ("match_id","is_half","is_star","y_win","y_unb","y_push")
FLOAT_COLS = ("line","team_played_min","hk_odds","rel_round","pure_unit","pnl_w","score","score_raw")
PRED_COLS = (*STR_COLS,*INT_COLS,*FLOAT_COLS,"kickoff_utc","decision_at",*PROBS)
META_OUTPUT = [k for k in PRED_COLS if k not in ("score","score_raw",*PROBS)]


def normalize_rows(x):
    """固定输出 schema；L 臂没有概率，保留 NaN 而非伪造概率。"""
    check(set(x.columns)==set(PRED_COLS),"unexpected prediction column set")
    x=x.loc[:,list(PRED_COLS)].copy()
    check(x.match_id.dtype==np.dtype("int64") and x.match_id.gt(0).all(),"positive int64 IDs required")
    check(x[list(STR_COLS)].notna().all().all(),"missing output identity")
    for k in STR_COLS:
        x[k]=x[k].astype(str)
    for k in INT_COLS:
        n=pd.to_numeric(x[k],errors="raise")
        check(n.notna().all() and np.isfinite(n).all() and (n%1==0).all(),"non-integer output field "+k)
        x[k]=n.astype("int64")
    for k in FLOAT_COLS+tuple(PROBS):
        x[k]=pd.to_numeric(x[k],errors="raise").astype("float64")
    for k in ("kickoff_utc","decision_at"):
        x[k]=utc(x[k]).astype("datetime64[ns, UTC]")
    check(x[["kickoff_utc","decision_at"]].notna().all().all() and np.isfinite(x[list(FLOAT_COLS)]).all().all(),
          "invalid output time or numeric field")
    check(x.season.isin(DEV).all() and not x.duplicated(["window_id","arm","match_id","market_key","side_tag","price_origin"]).any(),
          "out-of-scope season or duplicate opportunity")
    check(x.pure_unit.isin(UNIT).all() and x.hk_odds.gt(0).all() and
          np.array_equal(x.pnl_w,settlement_pnl(x.pure_unit,x.hk_odds)),"output settlement mismatch")
    d=x.arm.eq("D-Live")
    p=x.loc[d,PROBS].to_numpy()
    check(x.loc[~d,PROBS].isna().all().all() and np.isfinite(p).all() and
          (p>=0).all() and np.allclose(p.sum(axis=1),1,rtol=0,atol=1e-6),
          "missing D probabilities or forged V34 probabilities")
    return x.reset_index(drop=True)


def make_rows(w, arm, clock, frame, score, raw, probs=None):
    columns = ["match_id", "pair_id", "market", "market_key", "side_tag", "line", "is_half", "is_star",
               "price_origin", "kickoff_utc", "season", "league", "team_played_min", "hk_odds", "mcat", "kind",
               "rel_round", "pool_tag", "y_win", "y_unb", "y_push"]
    x = frame[columns].copy().reset_index(drop=True)
    x["window_id"], x["arm"], x["clock"] = w, arm, clock
    x["kickoff_utc"] = utc(x.kickoff_utc).astype("datetime64[ns, UTC]")
    x["decision_at"] = utc(frame["_when"]).astype("datetime64[ns, UTC]").array
    x["decision_time_semantics"] = "closing proxy; time anchor is kickoff, not an observed quote" if clock==J1 else "strict kickoff minus 20m"
    x["sales_day"] = (utc(x.kickoff_utc).dt.tz_convert("Asia/Shanghai")-pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")
    x["pure_unit"] = frame.unit.to_numpy()
    x["pnl_w"] = settlement_pnl(x.pure_unit, x.hk_odds)
    x["score"], x["score_raw"] = score, raw
    check(np.isfinite(x[["score", "score_raw", "pnl_w"]]).all().all(), "nonfinite prediction or settlement")
    x[PROBS] = np.nan if probs is None else probs
    return normalize_rows(x)


def train(w, label, source, targets, frozen, progress):
    # Same registered V4 grouped family and pair-difference matrices as B0's Engine.fit / Family.fit.
    # Fit C1 before head/tail for historical mode, on head only for strict mode; hold it fixed for prediction.
    # J1 model and held-out calibration scores are each fitted ONCE and consumed by both clocks.
    legacy = import_module("research.experiments.EXP-V33-ODDS-SHIFT.run_j1_36w_oof")
    tr, _, hi, ti, stop = source
    check(tuple(SPEC.seeds) == (42,2024) and SPEC.zpen_gamma == .15 and SPEC.use_canonical_centerer,
          "changed deployed recipe")
    raw = {key:{} for key in ["tail", *targets]}
    for seed in SPEC.seeds:
        derived = legacy._seed_for_task(w, seed)
        noisy = legacy.apply_antisym_skew_jitter(tr, sigma=SPEC.skew_jitter_sigma, rng=np.random.default_rng(derived))
        center = CanonicalPrefixCenterer().fit(noisy.loc[hi] if label=="TT-S" else noisy)
        data = center.transform(noisy)
        del noisy
        vals = {k:center.transform(v[1]) for k,v in targets.items()}
        def arrays(rows):
            meta = {k:rows[k].reset_index(drop=True).array for k in META if k in rows}
            return make_pair_diff(rows,list(F)), meta
        for phase, fit_rows, pred_frames in [("tail",data.loc[hi],{"tail":data.loc[ti]}),("valid",data,vals)]:
            eng, recipe = vr.make_v34_recipe(SPEC, product="big5_live", clock=(J1 if label=="J" else T20),
                window_id=w, seed=seed, train_cutoff=(tr.loc[ti,"_when"].min() if phase=="tail" else
                    min(stop, min(v[1]["_when"].min() for v in targets.values()) - pd.Timedelta(microseconds=1))),
                predict_from=min(v[1]["_when"].min() for v in targets.values()),
                ref_round=float(fit_rows.rel_round.max())+1, tree_backend="native")
            x, meta = arrays(fit_rows)
            y, weights = fit_rows.unit.to_numpy(dtype=float), np.ones(len(fit_rows))
            pred_args = {k:arrays(f) for k,f in pred_frames.items()}
            real = vr.fit_v34_family
            def counted(*args, **kwargs):
                result = real(*args, **kwargs)
                progress["physical_group_fits"] += 1
                return result
            for i, (v,f) in enumerate(recipe.components,1):
                with patch.object(vr,"fit_v34_family",counted):
                    model = eng._families[f].fit(x,y,weights,seed=seed,row_meta=meta,view=eng._views[v])
                for arm,(xx,mm) in pred_args.items():
                    vec = model(xx,row_meta=mm)[:,0].astype(np.float32).astype(np.float64)
                    check(len(vec)==len(xx) and np.isfinite(vec).all(),"bad component output")
                    raw[arm][v,f] = vec *.5 + raw[arm].get((v,f),0.)
                del model
                print(f"{w} {label} seed={seed} {phase} {i}/{len(recipe.components)} {v}/{f}"
                      f" rss={psutil.Process().memory_info().rss/2**20:.0f} MiB", flush=True)
            del x, meta, pred_args
        del data, vals
        gc.collect()
    tail = tr.loc[ti]
    if label=="J":
        scoring={"components":[dict(name=SPEC.name,weight=1.,views=list(SPEC.views),family_weights=dict(SPEC.family_weights),
                                     zpen_gamma=SPEC.zpen_gamma,mkt_zcal=False)]}
        layers=vr.b0_zero_aa(frozen["cal_tail_raw"],frozen["valid_raw"], scoring,
            candidate_cal_tail_raw=_raw_frame(tail,[raw["tail"]]),
            candidate_valid_raw=_raw_frame(targets["L-JJ"][1],[raw["L-JJ"]]))
        progress["J1_layers"]=layers
        check(all(v["max_abs_diff"] is not None and v["max_abs_diff"]<=1e-6 for v in layers.values()),
              f"STOP: independent J1 raw/scale/score parity failed: {layers}")
    stage = vr.make_v34_score_stages(SPEC.views, SPEC.family_weights, zpen_gamma=SPEC.zpen_gamma)
    raw2 = {arm:{k:v[:,None] for k,v in r.items()} for arm,r in raw.items()}
    scale = stage.fit_scale(raw2["tail"],stage.fuse(raw2["tail"]),row_meta=tail[META_KEYS(tail)].to_dict("list"))
    frames=[]
    for arm,(clock,valid) in targets.items():
        bundle=scale.bundle(raw2[arm],valid[META_KEYS(valid)].to_dict("list"))
        frames.append(make_rows(w, arm, clock, valid, bundle["score_policy"],bundle["score_raw_odd"]))
    return frames


def META_KEYS(frame):
    return [k for k in META if k in frame]



def sha_file(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def dev_frames_sha(*frames):
    digest=hashlib.sha256()
    for frame in frames:
        digest.update(repr(tuple((k,str(v)) for k,v in frame.dtypes.items())).encode())
        digest.update(pd.util.hash_pandas_object(frame,index=True).to_numpy(dtype="uint64").tobytes())
    return digest.hexdigest()


def arm_paths(wd,label):
    return wd/(label+".parquet"),wd/(label+".receipt.json"),wd/(label+".started.json")


def verify_rows(actual,expected):
    # 校验全字段 dtype 和候选逐行键/标签/时钟/赔率；D 的现成分数也必须精确一致。
    restored=normalize_rows(actual)
    pd.testing.assert_frame_equal(actual,restored,check_exact=True)
    pd.testing.assert_frame_equal(restored[META_OUTPUT],expected[META_OUTPUT],check_exact=True)
    if expected.arm.eq("D-Live").all():
        pd.testing.assert_frame_equal(restored,expected,check_exact=True)


def write_parquet_roundtrip(path,frame):
    tmp=path.with_suffix(".tmp")
    check(not path.exists() and not tmp.exists(),"output exists or interrupted temporary file: "+str(path))
    frame.to_parquet(tmp,index=False,compression="zstd")
    pd.testing.assert_frame_equal(pd.read_parquet(tmp),frame,check_exact=True)
    before=sha_file(tmp)
    tmp.replace(path)
    check(sha_file(path)==before,"post-rename SHA mismatch")
    pd.testing.assert_frame_equal(pd.read_parquet(path),frame,check_exact=True)
    return before


def store_arm(wd,label,frame,expected,identity,evidence):
    path,receipt,started=arm_paths(wd,label)
    check(not receipt.exists() and (started.exists()==(label in TRAIN_GROUPS)), "invalid new arm transaction")
    verify_rows(frame,expected)
    digest=write_parquet_roundtrip(path,frame)
    doc=dict(status="PASS",label=label,identity=identity,sha256=digest,row_count=len(frame),
             rows_by_arm=frame.arm.value_counts(sort=False).to_dict(),physical_group_fits=evidence.get("physical_group_fits",0))
    if label=="J":
        doc["J1_layers"]=evidence["J1_layers"]
    json_write(receipt,doc)
    return load_arm(wd,label,expected,identity)


def load_arm(wd,label,expected,identity):
    path,receipt,started=arm_paths(wd,label)
    if not any(p.exists() for p in (path,receipt,started,path.with_suffix(".tmp"),receipt.with_suffix(".tmp"))):
        return None
    check(path.exists() and receipt.exists() and started.exists()==(label in TRAIN_GROUPS)
          and not path.with_suffix(".tmp").exists() and not receipt.with_suffix(".tmp").exists(),
          "partial/unverified arm; do not repeat spent fit: "+label)
    doc=json.loads(receipt.read_text(encoding="utf-8-sig"))
    check(doc.get("status")=="PASS" and doc.get("label")==label and doc.get("identity")==identity
          and doc.get("sha256")==sha_file(path),"arm receipt/SHA/source identity mismatch: "+label)
    if label in TRAIN_GROUPS:
        claim=json.loads(started.read_text(encoding="utf-8-sig"))
        check(claim.get("identity")==identity and claim.get("budget_cost")==1 and claim.get("label")==label,
              "spent arm claim identity mismatch: "+label)
        check(type(doc.get("physical_group_fits")) is int and doc["physical_group_fits"]>0,
              "missing actual group-fit receipt: "+label)
    else:
        check(doc.get("physical_group_fits")==0,"D-Live fit not authorized")
    frame=pd.read_parquet(path)
    check(sha_file(path)==doc["sha256"],"arm changed during readback")
    verify_rows(frame,expected)
    check(len(frame)==doc["row_count"] and frame.arm.value_counts(sort=False).to_dict()==doc["rows_by_arm"],
          "arm receipt rows mismatch")
    if label=="J":
        layers=doc.get("J1_layers",{})
        check(set(layers)=={f"L{i}" for i in range(1,7)} and
              all(v["basis"]=="independent_raw" and np.isfinite(v["max_abs_diff"]) and
                  0<=v["max_abs_diff"]<=1e-6 for v in layers.values()), "invalid saved independent J1 parity")
    return frame,doc


@contextmanager
def window_lock(path):
    # OS lock releases at process exit; persistent started markers (not PIDs) prevent refits.
    with path.open("a+b") as f:
        if f.tell()==0:
            f.write(b"\0"); f.flush()
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            yield
        finally:
            f.seek(0)
            if os.name=="nt":
                msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(f,fcntl.LOCK_UN)


def plan_a_legacy_gate():
    archived=OUT/SMOKE/"train_receipt_attempt1_blocked.json"
    check(archived.exists(),"Plan A requires preserved first failed receipt")
    prior=json.loads(archived.read_text(encoding="utf-8-sig"))
    check(prior.get("status")=="BLOCKED" and prior.get("logical_train_windows_started")==LEGACY_SPENT
          and prior.get("logical_train_windows_done")==LEGACY_SPENT
          and "Conversion failed for column kickoff_utc" in prior.get("error",""),
          "legacy attempted budget not established")
    check(not (OUT/SMOKE/"predictions.parquet").exists() or
          all(arm_paths(OUT/SMOKE,g)[1].exists() for g in TRAIN_GROUPS),"unverified legacy aggregate output")
    return sha_file(archived)


def make_expected(w,js,ts,d):
    out={}
    def placeholder(arm,clock,data):
        # Test-only scores: schema/identity proof; D retains real frozen score.
        score=(np.arange(len(data),dtype="float64")%13)/10.
        return make_rows(w,arm,clock,data,score,score)
    out["D"]=d
    out["J"]=pd.concat([placeholder("L-JJ",J1,js[1]),placeholder("L-JT",T20,ts[1])],ignore_index=True)
    for label in ("TT-H","TT-S"):
        out[label]=placeholder("L-"+label,T20,ts[1])
    return out


def schema_probe(w,expected):
    frame=pd.concat(list(expected.values()),ignore_index=True)
    check(len(frame)==sum(map(len,expected.values())),"missing probe rows")
    pd.testing.assert_frame_equal(pd.read_parquet(io.BytesIO(frame.to_parquet(index=False,compression="zstd"))),
                                  frame,check_exact=True)
    wd=OUT/"schema_probe"/w
    wd.mkdir(parents=True,exist_ok=True)
    dest=wd/"predictions.parquet"
    if dest.exists():
        pd.testing.assert_frame_equal(pd.read_parquet(dest),frame,check_exact=True)
        digest=sha_file(dest)
    else:
        digest=write_parquet_roundtrip(dest,frame)
    json_write(wd/"schema_probe_receipt.json",dict(status="PASS",window_id=w,new_fits=0,
        semantics="SCHEMA_PROBE_ONLY; L-arm scores are non-model placeholders; D-Live frozen probabilities",
        rows_by_arm=frame.arm.value_counts(sort=False).to_dict(),sha256=digest,
        dtypes={k:str(v) for k,v in frame.dtypes.items()}))
    return digest


def main(w,root,preflight=False,probe=False,*,phase1b=None):
    start=time.perf_counter()
    proc=psutil.Process()
    if os.name=="nt":
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        check(proc.nice()==psutil.BELOW_NORMAL_PRIORITY_CLASS,"priority is not BelowNormal")
    if phase1b is None:
        assert_window(w,root)
    else:
        check(not preflight and not probe and w in phase1b["pending_windows"] and w not in WINDOWS,
              "unregistered or accepted window: no Phase 1B fit")
    store=RawOOFStore(root/"research/experiments/EXP-V33-ODDS-SHIFT/raw_oof_j1")
    j=store.load_window_raw("J1_CLOSING_on_CLOSING", w)
    jpath=root/"model/artifacts/datasets/big5_v32_dataset.parquet"
    tpath=root/"artifacts/m3_t2_poc/live_t20_strict_rebuilt_4season.parquet"
    meta=j["metadata"]
    if phase1b is not None:
        proof=phase1b["records"][w]
        check(pd.Timestamp(proof["j1_cutoff"])==pd.Timestamp(meta["train_cutoff_utc"]) and
              all(meta[k+"_sha256"]==v for k,v in proof["j1_frozen_hashes"].items()), "stale J1 cutoff/frozen reference")
        stat=jpath.stat()
        check(phase1b["j_source_stat"]==[stat.st_size,stat.st_mtime_ns], "changed J1 source; rerun preflight")
        meta={**meta, "train_cutoff_utc":proof["effective_fit_cutoff"]}
    js=load_source(jpath,J1,meta,w,j)
    ts=load_source(tpath,T20,meta,w)
    d=d_pred(ts[1],w,root)
    expected=make_expected(w,js,ts,d)
    print(json.dumps({"window":w,"J":[len(a) for a in js[:4]],"T":[len(a) for a in ts[:4]],"D":len(d),
                      "preflight":"PASS"}),flush=True)
    if preflight or probe:
        if probe:
            print("SCHEMA_PROBE_ONLY SHA256 "+schema_probe(w,expected),flush=True)
        return
    archive_sha=plan_a_legacy_gate() if phase1b is None else phase1b["contract_sha256"]
    if phase1b is None and w!=SMOKE:
        gate=json.loads((OUT/"smoke_gate.json").read_text(encoding="utf-8-sig"))
        check(gate["window_id"]==SMOKE and gate["status"]=="PASS","supervisor smoke gate missing")
    wd=(OUT if phase1b is None else ROOT/'artifacts/v4_phase1b_live31w')/w
    wd.mkdir(parents=True,exist_ok=True)
    # Hash only materialized Dev J1 prefix/validation data, never exposure-containing source bytes.
    source_sha={str(jpath.relative_to(root))+"#DevProjected":dev_frames_sha(*js[:2])}
    source_sha.update({str(p.relative_to(root)):sha_file(p) for p in (tpath,*(root/p for p in D_FILES))})
    if phase1b is not None:
        for p,h in {**phase1b["d_sources"],str(tpath.relative_to(root)):phase1b["t_source_sha256"]}.items():
            check(source_sha[str(Path(p))]==h, "changed T20/D input; rerun preflight")
    frozen_sha={k:j["metadata"][k] for k in ("generation_id","data_snapshot_sha","protocol_sha","valid_raw_sha256","cal_tail_raw_sha256")}
    identity=dict(window_id=w,source_sha=source_sha,frozen_j1_identity=frozen_sha,
        runner_sha=sha_file(Path(__file__)),recipe_sha=hashlib.sha256(repr(SPEC).encode()).hexdigest(),
        **({"first_attempt_receipt_sha":archive_sha,"logical_budget_total":TOTAL_BUDGET} if phase1b is None else
           {"phase1b_contract":archive_sha,"logical_budget_total":len(phase1b["pending_windows"])*len(TRAIN_GROUPS)}))
    rec=wd/"train_receipt.json"
    with window_lock(wd/"window.claim"):
        progress=dict(window_id=w,status="RUNNING",logical_train_windows_started=0,logical_train_windows_done=0,
                      physical_group_fits=0,seed_count=2,threads=1,window_workers=1,reused_groups=[],
                      source_contract="J1 closing proxy; T-20 quote-verified, archived live_xi is not proven timestamped")
        # Every known group has one dedicated budget token; no retries within approved 18 remaining slots.
        progress["logical_train_windows_started"]=sum(arm_paths(wd,g)[2].exists() for g in TRAIN_GROUPS)
        frames=[]
        try:
            groups=[("D",None,None),("J",js,{"L-JJ":(J1,js[1]),"L-JT":(T20,ts[1])}),
                    ("TT-H",ts,{"L-TT-H":(T20,ts[1])}),("TT-S",ts,{"L-TT-S":(T20,ts[1])})]
            # Fail before spending an additional fit if any existing arm is unverified/corrupt.
            reused={label:load_arm(wd,label,expected[label],identity) for label,_,_ in groups}
            for label,src,targets in groups:
                progress["current"]=label
                found=reused[label]
                if found:
                    result,doc=found
                    progress["reused_groups"].append(label)
                    progress["physical_group_fits"]+=doc["physical_group_fits"]
                else:
                    delta=0
                    if label=="D":
                        result=d
                    else:
                        check(progress["logical_train_windows_started"]<len(TRAIN_GROUPS),"window fit cap reached")
                        _,_,started=arm_paths(wd,label)
                        with started.open("x",encoding="utf-8-sig") as claim:
                            json.dump(dict(label=label,identity=identity,budget_cost=1,pid=proc.pid),claim)
                            claim.flush(); os.fsync(claim.fileno())
                        progress["logical_train_windows_started"]+=1
                        json_write(rec,progress)
                        before=progress["physical_group_fits"]
                        with threadpool_limits(limits=1):
                            result=pd.concat(train(w,label,src,targets,j,progress),ignore_index=True)
                        delta=progress["physical_group_fits"]-before
                    evidence={"physical_group_fits":delta}
                    if label=="J": evidence["J1_layers"]=progress["J1_layers"]
                    result,doc=store_arm(wd,label,result,expected[label],identity,evidence)
                if label=="J":
                    progress["J1_layers"]=doc["J1_layers"]
                if label in TRAIN_GROUPS:
                    progress["logical_train_windows_done"]+=1
                frames.append(result)
                json_write(rec,progress)
                gc.collect()
            frame=pd.concat(frames,ignore_index=True)
            path=wd/"predictions.parquet"
            if path.exists():
                pd.testing.assert_frame_equal(pd.read_parquet(path),frame,check_exact=True)
                digest=sha_file(path)
            else:
                digest=write_parquet_roundtrip(path,frame)
            progress.update(status="PASS",prediction_sha256=digest,rows_by_arm=frame.arm.value_counts(sort=False).to_dict())
        except BaseException as exc:
            progress.update(status="BLOCKED",error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            mi=proc.memory_info()
            progress.update(wall_seconds=round(time.perf_counter()-start,3),peak_rss_mib=getattr(mi,"peak_wset",0)/2**20,
                            pid=proc.pid,priority=str(proc.nice()))
            json_write(rec,progress)


def strict_source(root, w, contract):
    """TT-S 单臂：冻结训练集合与截点不变，无需加载 J1 或 D-Live 大表。"""
    proof=contract["records"][w]
    path=root/"artifacts/m3_t2_poc/live_t20_strict_rebuilt_4season.parquet"
    check(sha_file(path)==contract["t_source_sha256"],"strict Dev source digest differs")
    src=load_source(path,T20,{"train_cutoff_utc":proof["effective_fit_cutoff"]},w)
    check(len(src[0])==proof["maturity"]["T"]["j_cut_rows"] and len(src[1])==proof["t20_rows"],
          "strict train/validation cohort mismatch")
    return src


def strict_expected(w,src):
    valid=src[1]
    return make_rows(w,"L-TT-S",T20,valid,np.zeros(len(valid)),np.zeros(len(valid)))


def strict_peak_mib(proc):
    if os.name=="nt": return proc.memory_info().peak_wset/2**20
    import resource,sys
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak/(2**20 if sys.platform=="darwin" else 1024)


def strict_worker(w,root,out,contract,*,parity_anchor=None):
    """只复用原 TT-S 学习实现。每个新逻辑组只消费一个不可逆启动记录。"""
    check(w in contract["windows"] and (w in contract["pending_windows"] or parity_anchor is not None),
          "not an admitted window")
    start=time.perf_counter(); proc=psutil.Process()
    if os.name=="nt": proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    wd=out/w;wd.mkdir(parents=True,exist_ok=True)
    path,rec,claim=arm_paths(wd,"TT-S")
    with window_lock(wd/"window.claim"):
        src=strict_source(root,w,contract)
        expected=strict_expected(w,src)
        identity=dict(window_id=w,phase1b_contract=contract["contract_sha256"],mode="TT-S",
                      model_recipe_sha=hashlib.sha256(repr(SPEC).encode()).hexdigest(),
                      runner_sha=sha_file(Path(__file__)),strict_sha=contract["t_source_sha256"])
        prev=load_arm(wd,"TT-S",expected,identity)
        if prev is not None: return
        progress=dict(window_id=w,status="RUNNING",current="TT-S",physical_group_fits=0,source_identity=identity,
                      environment={k:import_module(k).__version__ for k in ("numpy","pandas","scipy","sklearn","lightgbm","xgboost","pyarrow")})
        # 父进程每个窗可能崩溃。留下 claim，不能自动重花不可确认的预算。
        with claim.open("x",encoding="utf-8-sig") as h:
            json.dump(dict(identity=identity,budget_cost=1,label="TT-S",pid=proc.pid),h)
            h.flush();os.fsync(h.fileno())
        json_write(wd/"train_receipt.json",progress)
        try:
            with threadpool_limits(limits=1):
                result=pd.concat(train(w,"TT-S",src,{"L-TT-S":(T20,src[1])},None,progress),ignore_index=True)
            result,doc=store_arm(wd,"TT-S",result,expected,identity,progress)
            progress.update(status="PASS",prediction_sha256=doc["sha256"],rows_by_arm=doc["rows_by_arm"])
            if parity_anchor is not None:
                baseline=pd.read_parquet(parity_anchor)
                pd.testing.assert_frame_equal(result[META_OUTPUT],baseline[META_OUTPUT],check_exact=True)
                pd.testing.assert_frame_equal(result[list(PROBS)],baseline[list(PROBS)],check_exact=True)
                diffs={k:float(np.max(abs(result[k]-baseline[k]))) for k in ("score","score_raw")}
                progress["old_window_parity_max_abs"]=diffs
                progress["parity_anchor_sha"]=sha_file(parity_anchor)
                check(all(v==0. for v in diffs.values()),"TT-S same-clock independent parity failed; do not expand")
                progress["parity_status"]="EXACT"
        except BaseException as exc:
            progress.update(status="BLOCKED",error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            progress.update(wall_seconds=time.perf_counter()-start,
                            peak_rss_mib=strict_peak_mib(proc),
                            threads=1,priority=str(proc.nice()))
            json_write(wd/"train_receipt.json",progress)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window",required=True,choices=WINDOWS)
    ap.add_argument("--data-root",required=True,type=Path)
    ap.add_argument("--preflight",action="store_true",help="verify inputs only; no writes, no fits")
    ap.add_argument("--schema-preflight",action="store_true",help="write separate test-only real-input schema probe; no fits")
    args=ap.parse_args()
    main(args.window,args.data_root,args.preflight,args.schema_preflight)

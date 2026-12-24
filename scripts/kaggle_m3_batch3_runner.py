"""在 Kaggle 运行 M3 Batch 3 的 36M、ALL20 Full 月度 OOF 实验。"""
import os

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from errno import EXDEV
from functools import lru_cache
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from products.settlement import settlement_pnl
from scripts import kaggle_m3_batch_runner as batch
from scripts import kaggle_m3_six_cell_map as base
from scripts.kaggle_m3_batch_runner import P5, UNITS, VALUES, cutoff_for, meta_frame, prepared, save_json


B1_SEEDS = (42, 2024, 7, 100, 2025)
LEGACY_SEEDS = (42, 2024)
ROW_KEY = [*base.KEY, "window_id"]
PACKAGES = ("numpy", "pandas", "scikit-learn", "pyarrow")
GROUPS = {
    "b1_targets": (
        "B1_01_lgbm_UNB", "B1_02_lgbm_UNIT", "B1_03_lgbm_5STATE",
        "B1_04_xgb_UNB", "B1_05_xgb_UNIT", "B1_06_xgb_5STATE",
    ),
    "b2_split_mcat": ("B2_01_mcat_UNB", "B2_02_mcat_UNIT", "B2_03_mcat_5STATE"),
    "b3_balance": (
        "B3_01_bal_mkt_a025_UNB", "B3_02_bal_mkt_a050_UNB", "B3_03_bal_mkt_a100_UNB",
        "B3_04_bal_mcat_a050_UNB", "B3_05_bal_mkt_a050_UNIT", "B3_06_bal_mcat_a050_UNIT",
    ),
}
BALANCE = dict(zip(GROUPS["b3_balance"], (
    ("market_key", .25), ("market_key", .5), ("market_key", 1.),
    ("mcat", .5), ("market_key", .5), ("mcat", .5),
)))
OBJECTIVES = {
    "lightgbm": {"UNB": "binary", "UNIT": "regression", "5STATE": "multiclass"},
    "xgboost": {"UNB": "binary:logistic", "UNIT": "reg:squarederror", "5STATE": "multi:softprob"},
}
SCORE_5STATE = {
    "raw_score": "prob_unb = p_push + p_half_win + p_win",
    "seed_std": "population std of per-seed prob_unb",
    "ev_unit": "mean state probabilities @ UNITS",
    "ev_unit_seed_std": "population std of per-seed ev_unit",
}


def balance_weights(train, cutoff, group, alpha):
    # 市场频数只读本折成熟训练集。市场逆频复用 Batch 1，保留浮点运算顺序。
    if group == "market_key" and alpha == 1.:
        return batch.weights(train, cutoff, "W02_weight_market")
    if not train["_ready"].lt(cutoff).all():
        raise ValueError("weight computed from immature/out-of-fold label")
    groups = train[group]
    if groups.isna().any():
        raise ValueError(f"missing weight group: {group}")
    weights = groups.map(groups.value_counts()).to_numpy(dtype=np.float64) ** (-alpha)
    return weights / weights.mean()


def check_states(prob):
    if (not np.isfinite(prob).all() or (prob < 0).any()
            or not np.allclose(prob.sum(axis=-1), 1., atol=1e-10, rtol=0)):
        raise ValueError("invalid five-state probabilities")


def fit_seeds(train, valid, cols, cfg, model, target, seeds, weight, split):
    if model == "lightgbm":
        from lightgbm import LGBMClassifier as Classifier, LGBMRegressor as Regressor
    else:
        from xgboost import XGBClassifier as Classifier, XGBRegressor as Regressor

    params = dict(cfg["models"][model], objective=OBJECTIVES[model][target], n_jobs=1)
    if model == "lightgbm":
        params.update(verbosity=-1, force_col_wise=True)
    missing = []
    y = train.y_unb if target == "UNB" else train.unit
    if target == "UNB" and y.nunique() != 2:
        raise ValueError("UNB requires two training classes")
    if target == "5STATE":
        labels = y.map(dict(zip(UNITS, range(len(P5))))).to_numpy(dtype=np.int64)
        # 子市场按实际出现的类别紧凑编码，预测后再散回固定五态顺序。
        present, y = np.unique(labels, return_inverse=True)
        missing = sorted(set(range(len(P5))) - set(present.tolist()))
        if missing and not split:
            raise ValueError("5STATE requires five training classes outside B2")
        if len(present) == 1:
            # 单类的分类分布固定，multiclass 估计器要求至少两类。
            prob = np.zeros((len(valid), len(P5)), dtype=np.float64)
            prob[:, present] = 1.
            return {seed: prob for seed in seeds}, missing
        params["num_class"] = len(present)

    estimator = Regressor if target == "UNIT" else Classifier
    x, xv = train[cols], valid[cols]
    predictions = {}
    for seed in seeds:
        fitted = estimator(random_state=seed, **params).fit(x, y, sample_weight=weight)
        if target == "UNIT":
            pred = np.asarray(fitted.predict(xv), dtype=np.float64)
        else:
            pred = np.asarray(fitted.predict_proba(xv), dtype=np.float64)
            if target == "UNB":
                pred = pred[:, 1]
            else:
                # XGB 的 softprob 是 float32，只校正其舍入量级的行和偏差。
                if model == "xgboost":
                    total = pred.sum(axis=1, keepdims=True)
                    if (pred < 0).any() or not np.allclose(total, 1., atol=5e-7, rtol=0):
                        raise ValueError("invalid XGBoost softprob")
                    pred = pred / total
                full = np.zeros((len(valid), len(P5)), dtype=np.float64)
                full[:, present] = pred
                pred = full
                check_states(pred)
        predictions[seed] = pred
    return predictions, missing


def seed_columns(target, seed):
    if target == "5STATE":
        return [f"{col}_seed_{seed}" for col in P5]
    return [f"raw_score_seed_{seed}"]


def score_frame(predictions, seeds, target, index):
    stack = np.stack([predictions[s] for s in seeds])
    if not np.isfinite(stack).all():
        raise ValueError("nonfinite predictions")
    fields = {}
    if target == "5STATE":
        check_states(stack)
        avg = stack.mean(axis=0)
        check_states(avg)
        fields.update(zip(P5, avg.T))
        scores, ev = stack[:, :, 2:].sum(axis=2), stack @ UNITS
        for i, seed in enumerate(seeds):
            fields[f"ev_unit_seed_{seed}"] = ev[i]
            fields[f"prob_unb_seed_{seed}"] = scores[i]
        fields.update(ev_unit=avg @ UNITS, ev_unit_seed_std=ev.std(axis=0))
        # 延续 Batch 1 T03：排名分和种子离散度均用不败概率；纯单位 EV 单列。
        raw, native = avg[:, 2:].sum(axis=1), "prob_unb"
    else:
        scores = stack
        for seed, pred in zip(seeds, scores):
            fields[f"raw_score_seed_{seed}"] = pred
        raw, native = scores.mean(axis=0), "prob_unb" if target == "UNB" else "pred_unit"
    fields.update(raw_score=raw, seed_std=scores.std(axis=0))
    fields[native] = raw
    return pd.DataFrame(fields, index=index)


@lru_cache(maxsize=1)
def track_plan(path, data_sha, lane, cfg_json, proxy, smoke):
    # 每个进程只缓存一条轨。进程间仅传路径、配置和实验标识。
    df = prepared(path, data_sha, lane, cfg_json, proxy)
    return df, base.windows(df, json.loads(cfg_json), smoke)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def reuse_seeds(directory, identity, meta):
    """验证旧签名和候选键；不匹配时返回可写入回执的原因。"""
    lane, model, target = (identity[k] for k in ("track", "model", "target_type"))
    names = []
    if model == "lightgbm":
        old_exp = {"UNB": "C1", "UNIT": "T02_UNIT", "5STATE": "T03_5STATE"}[target]
        names.append((f"{lane}_{old_exp}", old_exp, False))
    if target == "UNB":
        names.append((f"{lane}_{model}_Full", "C1" if model == "lightgbm" else "C5", True))
    reasons = []
    for name, old_exp, six_cell in names:
        path = directory / f"{name}.parquet"
        receipt = path.with_suffix(".receipt.json")
        if not (path.is_file() and receipt.is_file()):
            continue
        try:
            signed = read_json(receipt)
            old_id = signed["identity"]
            keys = ("data_sha256", "feature_order_sha256", "windows", "maturity_evidence", "model",
                    "track", "clock", "config_sha256", "smoke_windows", "verify_sha256")
            mismatches = [k for k in keys if old_id.get(k) != identity[k]]
            if any(old_id.get("environment", {}).get(k) != v for k, v in identity["environment"].items()):
                mismatches.append("environment")
            if six_cell:
                # 六格回执用 cell + Full 编码 UNB；该格式没有独立 target_type 字段。
                if old_id.get("cell") != old_exp or old_id.get("features") != "Full":
                    mismatches.append("cell/features")
                old_target = old_id.get("target_type", "UNB")
            else:
                if (signed.get("status") != "DONE" or old_id.get("exp_id") != old_exp
                        or old_id.get("history_months") != 36
                        or any(old_id.get(k) is not None for k in ("split", "balance", "decay_months"))):
                    mismatches.append("Batch 1 experiment")
                old_target = old_id.get("target_type")
            if old_target != target:
                mismatches.append("target_type")
            if old_id.get("seeds") != list(LEGACY_SEEDS):
                mismatches.append("seeds")
            if mismatches:
                raise ValueError("identity mismatch: " + ", ".join(mismatches))
            if signed["oof_sha256"] != base.file_sha(path):
                raise ValueError("OOF hash mismatch")
            old = pd.read_parquet(path)
            columns = {s: [f"prob_unb_seed_{s}"] if six_cell else seed_columns(target, s)
                       for s in LEGACY_SEEDS}
            if any(col not in old for cols in columns.values() for col in cols):
                raise ValueError("missing per-seed five-state matrices; retrain all seeds" if target == "5STATE"
                                 else "missing per-seed predictions")
            if old.match_id.dtype != np.dtype("int64") or len(old) != len(meta):
                raise ValueError("candidate count or int64 mismatch")
            indexed = meta.set_index(ROW_KEY, verify_integrity=True)
            old = old.set_index(ROW_KEY, verify_integrity=True).loc[indexed.index]
            for col in ("season", "is_star", "y_unb", "unit", "hk_odds", "kickoff_utc"):
                if not old[col].eq(indexed[col]).all():
                    raise ValueError(f"candidate metadata mismatch: {col}")
            preds = {s: old[cols].to_numpy(dtype=np.float64).reshape(len(old), -1)
                     for s, cols in columns.items()}
            if target != "5STATE":
                preds = {s: matrix[:, 0] for s, matrix in preds.items()}
            if target == "UNB" and any(((p < 0.) | (p > 1.)).any() for p in preds.values()):
                raise ValueError("invalid source UNB probability")
            agg = score_frame(preds, LEGACY_SEEDS, target, old.index)
            checks = [*P5, "ev_unit", "prob_unb"] if target == "5STATE" else [
                "prob_unb" if target == "UNB" else "pred_unit"]
            for col in [*checks, "seed_std"]:
                if not np.allclose(agg[col], old[col], atol=1e-10, rtol=0):
                    raise ValueError(f"source seed aggregate mismatch: {col}")
            return preds, {"file": path.name, "oof_sha256": signed["oof_sha256"], "rejected": reasons}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
            reasons.append(f"{name}: {err}")
    return {}, {"rejected": reasons or ["no matching signed source"]}


def publish(staged, dest):
    try:
        staged.replace(dest)
    except OSError as err:
        if err.errno != EXDEV:
            raise
        # Kaggle 的缓存和输出可能跨挂载点。先写 Parquet，再发布含哈希的回执。
        shutil.copyfile(staged, dest)


def publish_json(cache, path, value):
    staged = cache / path.name
    save_json(staged, value)
    publish(staged, path)


def execute(job):
    exp, lane, cfg_json, common, path, out_dir, cache_dir, reuse_dir, resume = job
    start = time.monotonic()
    name = f"{lane}_{exp}"
    out, receipt = out_dir / f"{name}.parquet", out_dir / f"{name}.receipt.json"
    identity = dict(common)
    target = identity["target_type"]
    record = dict(track=lane, exp_id=exp, target_type=target)
    try:
        cfg = json.loads(cfg_json)
        df, plan = track_plan(path, identity["data_sha256"], lane, cfg_json,
                              identity["maturity_evidence"] == "m008_floor_proxy_150m", identity["smoke_windows"])
        cols = cfg["tracks"][lane]["full_features"]
        identity["windows"] = [key for key, _, _ in plan]
        if out.exists() or receipt.exists():
            if (out.is_file() and receipt.is_file() and resume
                    and (prior := read_json(receipt)).get("status") == "DONE"
                    and prior.get("identity") == identity and prior.get("oof_sha256") == base.file_sha(out)):
                return dict(record, status="SKIPPED_REUSE", elapsed_sec=time.monotonic()-start, oof_file=out.name)
            raise ValueError("existing, stale or corrupt checkpoint; use --resume for a matching signed output")

        seeds = identity["seeds"]
        metas = [meta_frame(df.loc[vi], key, cutoff_for(key, df.loc[vi])) for key, _, vi in plan]
        reused, source = {}, None
        if reuse_dir and exp.startswith("B1_") and set(LEGACY_SEEDS).issubset(seeds):
            reused, source = reuse_seeds(reuse_dir, identity, pd.concat(metas, ignore_index=True))
        train_seeds = [s for s in seeds if s not in reused]
        frames, events, offset = [], [], 0
        for (window, ti, vi), meta in zip(plan, metas):
            train, valid = df.loc[ti], df.loc[vi]
            split = identity["split"]
            pred = {s: p[offset:offset+len(valid)] for s, p in reused.items()}
            if train_seeds:
                weight = balance_weights(train, cutoff_for(window, valid), *BALANCE[exp]) if exp in BALANCE else None
                parts, indices = [], []
                for part in (VALUES["mcat"] if split else [None]):
                    tr = train.loc[train.mcat.eq(part)] if split else train
                    va = valid.loc[valid.mcat.eq(part)] if split else valid
                    if va.empty:
                        continue
                    if tr.empty:
                        raise ValueError(f"{window}/{part}: no mature training rows")
                    fitted, missing = fit_seeds(tr, va, cols, cfg, identity["model"], target, train_seeds, weight, split)
                    if missing:
                        events.append(dict(window_id=window, mcat=part, missing_classes=missing,
                                           missing_units=UNITS[missing].tolist(), train_rows=len(tr)))
                    parts.append(fitted)
                    indices.append(va.index)
                if split:
                    merged = indices[0].append(indices[1:]) if indices else pd.Index([])
                    if not merged.is_unique or not merged.sort_values().equals(valid.index):
                        raise ValueError(f"{window}: incomplete or duplicated OOF partition")
                    order = merged.get_indexer(valid.index)
                    for seed in train_seeds:
                        pred[seed] = np.concatenate([p[seed] for p in parts])[order]
                else:
                    pred.update(parts[0])
            frames.append(meta.join(score_frame(pred, seeds, target, valid.index), validate="1:1"))
            offset += len(valid)
            elapsed = time.monotonic() - start
            finished = len(frames)
            print(f"[{finished}/{len(plan)}] {name} {window} 耗时 {elapsed:.1f}s "
                  f"预计剩余 {elapsed / finished * (len(plan) - finished):.1f}s", flush=True)

        oof = pd.concat(frames, ignore_index=True)
        if oof.match_id.dtype != np.dtype("int64") or oof.duplicated(ROW_KEY).any():
            raise ValueError("invalid int64 match_id or duplicate OOF key")
        with TemporaryDirectory(dir=cache_dir) as temp:
            cache = Path(temp)
            staged = cache / out.name
            oof.to_parquet(staged, index=False)
            done = dict(record, status="DONE", elapsed_sec=time.monotonic()-start, oof_file=out.name,
                        oof_sha256=base.file_sha(staged), rows=len(oof))
            report = dict(done, identity=identity, missing_class_events=events, reuse_source=source,
                          reused_seeds=[s for s in seeds if s in reused], trained_seeds=train_seeds,
                          realized_water_total=float(settlement_pnl(oof.unit, oof.hk_odds).sum()))
            if target == "5STATE":
                report["score_semantics"] = SCORE_5STATE
            # 预先序列化，避免无效 JSON 导致产出没有可用回执。
            staged_receipt = cache / receipt.name
            save_json(staged_receipt, report)
            publish(staged, out)
            publish(staged_receipt, receipt)
        return done
    except Exception as err:
        return dict(record, status="FAILED", elapsed_sec=time.monotonic()-start,
                    error=f"{type(err).__name__}: {err}")


def worker_init():
    if os.name == "nt":
        from ctypes import windll

        # Windows BELOW_NORMAL_PRIORITY_CLASS，只降低池中训练进程的优先级。
        kernel = windll.kernel32
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x4000)


def run(data_dir, out_dir, cfg, group="all", tracks=("big5_early", "big5_live"), workers=1, smoke_windows=0,
        *, experiments=None, seeds=None, reuse_dir=None, cache_dir="/tmp/m3_batch3_cache", resume=False,
        allow_m008_floor_proxy=False, verify_sha256=True):
    allowed = sum(GROUPS.values(), ()) if group == "all" else GROUPS[group]
    selected = allowed if experiments is None else tuple(experiments)
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(allowed):
        raise ValueError("invalid or duplicate --experiments for --group")
    if (not tracks or len(set(tracks)) != len(tracks) or set(tracks) - cfg["tracks"].keys()
            or not 1 <= workers <= 6 or smoke_windows < 0 or cfg["reference"]["history_months"] != 36):
        raise ValueError("invalid tracks/workers/windows or non-36M history")
    if seeds is not None and (not seeds or len(set(seeds)) != len(seeds)
                              or any(not isinstance(s, int) or not 0 <= s <= 2**31-1 for s in seeds)):
        raise ValueError("invalid or duplicate --seeds")
    if not verify_sha256 and not smoke_windows:
        raise ValueError("--skip-sha256 only permitted for smoke")
    data_dir, out_dir, cache_dir = Path(data_dir), Path(out_dir).resolve(), Path(cache_dir).resolve()
    if cache_dir == out_dir or out_dir in cache_dir.parents:
        raise ValueError("--cache-dir must be outside --out-dir")
    reuse_dir = Path(reuse_dir) if reuse_dir else None
    start = time.monotonic()
    total = len(tracks) * len(selected)
    print(f"[0/{total}] {group} workers={workers} tracks={','.join(tracks)} 耗时 0.0s 预计剩余待首项完成", flush=True)
    common = dict(version=cfg["version"], config_sha256=base.semantic(cfg), history_months=36,
                  script_sha256=base.file_sha(Path(__file__)), six_cell_sha256=base.file_sha(Path(base.__file__)),
                  batch1_sha256=base.file_sha(Path(batch.__file__)),
                  settlement_sha256=base.file_sha(ROOT / "products" / "settlement.py"),
                  smoke_windows=smoke_windows, verify_sha256=verify_sha256,
                  maturity_evidence="m008_floor_proxy_150m" if allow_m008_floor_proxy else "explicit_publication")
    cfg_json = json.dumps(cfg, allow_nan=False)
    package_versions = {n: version(n) for n in PACKAGES}
    jobs = []
    for lane in tracks:
        track = cfg["tracks"][lane]
        path = data_dir / track["data_file"]
        sha = base.file_sha(path)
        if verify_sha256 and sha != track["data_sha256"]:
            raise ValueError(f"{lane}: SHA-256 mismatch before training")
        for exp in selected:
            model = "xgboost" if exp.startswith(("B1_04_", "B1_05_", "B1_06_")) else "lightgbm"
            if model not in package_versions:
                package_versions[model] = version(model)
            group_key, alpha = BALANCE.get(exp, (None, None))
            identity = dict(common, track=lane, exp_id=exp, data_sha256=sha, model=model,
                            environment={n: package_versions[n] for n in (*PACKAGES, model)},
                            target_type=exp.rsplit("_", 1)[1], split="mcat" if exp.startswith("B2_") else None,
                            balance=group_key, alpha=alpha, clock=track.get("historical_proxy_note", track["clock"]),
                            feature_order_sha256=base.semantic(track["full_features"]),
                            seeds=list(seeds or (B1_SEEDS if exp.startswith("B1_") else LEGACY_SEEDS)))
            jobs.append((exp, lane, cfg_json, identity, path, out_dir, cache_dir, reuse_dir, resume))

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    summary = dict(group=group, total=total, experiments={})
    with TemporaryDirectory(dir=cache_dir) as temp:
        def record(row):
            summary["experiments"][f"{row['track']}_{row['exp_id']}"] = row
            finished, elapsed = len(summary["experiments"]), time.monotonic()-start
            print(f"[{finished}/{total}] {row['track']} {row['exp_id']} {row['status']} 耗时 {elapsed:.1f}s "
                  f"预计剩余 {elapsed / finished * (total - finished):.1f}s {row.get('error', '')}", flush=True)
            publish_json(Path(temp), out_dir / f"batch_summary_{group}.json", summary)

        if workers == 1:
            for job in jobs:
                record(execute(job))
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=worker_init) as pool:
                pending = {pool.submit(execute, job): job for job in jobs}
                for future in as_completed(pending):
                    try:
                        row = future.result()
                    except Exception as err:
                        exp, lane, _, identity, *_ = pending[future]
                        row = dict(track=lane, exp_id=exp, target_type=identity["target_type"], status="FAILED",
                                   elapsed_sec=None, error=f"worker failure: {type(err).__name__}: {err}")
                    record(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "research_base_v1.yaml")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/m3_batch3_cache"))
    parser.add_argument("--group", choices=[*GROUPS, "all"], default="all")
    parser.add_argument("--experiments", type=lambda value: value.split(","))
    parser.add_argument("--tracks", type=lambda value: value.split(","), default="big5_early,big5_live")
    parser.add_argument("--seeds", type=lambda value: [int(s) for s in value.split(",")])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke-windows", type=int, default=0)
    parser.add_argument("--reuse-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-m008-floor-proxy", action="store_true")
    parser.add_argument("--skip-sha256", dest="verify_sha256", action="store_false")
    args = vars(parser.parse_args())
    summary = run(cfg=base.load_config(args.pop("config")), **args)
    if any(row["status"] == "FAILED" for row in summary["experiments"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

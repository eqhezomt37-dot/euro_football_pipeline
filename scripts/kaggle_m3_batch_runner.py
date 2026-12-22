"""M3 夜间批量预测。四个 Kaggle Kernel 各选一个 --group、各用独立 --out-dir。
C1 由 p0_targets（或单独运行 all）产出；--reuse-c1-dir 须指向原六格 C1 收据及其 Parquet。
从项目根目录运行，保留 scripts/ 同级冻结入口、products/ 结算实现和 configs/ 冻结配方。
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from products.settlement import settlement_pnl
from scripts import kaggle_m3_six_cell_map as base

GROUPS = ("p0_targets", "p0_ablation", "p0_markets", "p1_history_decay_weight")
TARGETS = {"C1": "UNB", "T01_WIN": "WIN", "T02_UNIT": "UNIT", "T03_5STATE": "5STATE", "T04_WATER": "WATER"}
SPLITS = dict(M01_split_mcat="mcat", M02_split_pool_tag="pool_tag", M03_split_is_star="is_star", M04_split_is_half="is_half")
HISTORY = dict(H01_hist_12m=12, H02_hist_18m=18, H03_hist_24m=24, H04_hist_all=240)
DECAY = dict(D01_decay_6m=6, D02_decay_12m=12, D03_decay_18m=18)
BALANCE = dict(W01_weight_match="match_id", W02_weight_market="market_key", W03_weight_league="league",
               W04_weight_season="season", W05_weight_price_origin="price_origin")
FAMILIES = {
    "F1_hist_margin": "margin_mean margin_sharpe margin_r3 tgt_margin_mean tgt_margin_sharpe line_adv tgt_unit_mean tgt_vs_hist_gap is_max100 r3_unit_min",
    "F2_market_odds": "water_edge_eff mkt_water_skew imp_1x2_h_prob imp_1x2_d_prob imp_1x2_gap xm_hcap_cor_dir xm_cor_to_goal xm_half_cor_ratio",
    "F3_team_strength": "ev11_rate_edge ev11_r5_edge sos_edge_all xg_edge_all luck_overperf",
    "F4_table_context": "pts_gap_dir rank_diff_dir relegation_pressure_dir euro_race_dir",
    "F5_schedule_fifa": "rest_days_dir games_7d_dir games_14d_dir fifa_callups_dir fifa_starters_dir fifa_longhaul_dir fifa_mins_dir",
    "F6_referee_cards": "ref_cards_bayes ref_cards_r5 ref_home_bias_dir ref_fouls_bayes card_ref_inter card_clash_edge ref_mkt_unit",
    "F7_coach_continuity": "new_coach_w5_dir continuity_w_dir",
    "F8_live_lineup": "live_xi_overlap_dir live_unexpected_out_dir live_unexpected_in_dir live_gk_chg_dir live_form_chg_dir live_form_att_dir live_form_def_dir live_xi_foul_dir live_xi_cards_dir live_xi_mins_share_dir",
    "F9_live_state_event": "state_adj_event_edge state_adj_corner_shift ad_event_edge",
}
P5 = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
UNITS = np.array([-1., -.5, 0., .5, 1.])
META = ["pool_tag", "price_origin", "league", "kind", "mcat", "is_half", "market_key", "side_tag",
        "season_round", "market_name", "hk_odds", "kickoff_utc", "label_available_at"]
VALUES = dict(pool_tag=["Real_Asian", "Derived_Star"], mcat=["goal", "corner", "card"], is_half=[0, 1],
              is_star=[0, 1], price_origin=["observed", "model_derived"])


def families(cfg, lane):
    result = {k: v.split() for k, v in FAMILIES.items() if lane == "big5_live" or k[0:2] not in ("F8", "F9")}
    if lane == "big5_live":
        result["F1_hist_margin"] = [v for v in result["F1_hist_margin"] if v not in ("tgt_margin_mean", "tgt_vs_hist_gap")]
    all_features = sum(result.values(), [])
    if sorted(all_features) != sorted(cfg["tracks"][lane]["full_features"]) or len(all_features) != len(set(all_features)):
        raise ValueError(f"{lane}: feature families are not a partition of Full")
    return result


def experiments(cfg, lane, group):
    groups = dict(zip(GROUPS, [list(TARGETS), list(families(cfg, lane)), list(SPLITS),
                               [*HISTORY, *DECAY, *BALANCE]]))
    return sum(groups.values(), []) if group == "all" else groups[group]


def weights(train, cutoff, exp):
    if not train["_ready"].lt(cutoff).all():
        raise ValueError("weight computed from immature/out-of-fold label")
    if exp in DECAY:
        age = (cutoff - train["_ready"]).dt.total_seconds().to_numpy() / 86400.
        w = np.exp2(-age / (DECAY[exp] * 30.4375))
    elif exp in BALANCE:
        col = train[BALANCE[exp]]
        if col.isna().any():
            raise ValueError(f"missing weight group: {BALANCE[exp]}")
        counts = col.value_counts()
        w = len(col) / (len(counts) * col.map(counts).to_numpy(dtype=np.float64))
    else:
        return None
    return w / w.mean()


def fit_fold(train, valid, cols, cfg, exp, cutoff):
    from lightgbm import LGBMClassifier, LGBMRegressor
    target = TARGETS.get(exp, "UNB")
    params = dict(cfg["models"]["lightgbm"], n_jobs=1, verbosity=-1, force_col_wise=True)
    if target in ("UNIT", "WATER"):
        cls = LGBMRegressor
        y = train.unit if target == "UNIT" else settlement_pnl(train.unit, train.hk_odds)
        if not np.isfinite(y).all():
            raise ValueError("nonfinite regression target")
        params["objective"] = "regression"
    else:
        cls = LGBMClassifier
        y = train.y_unb if target == "UNB" else train.unit.gt(0).astype(np.int64)
        expected = 2
        if target == "5STATE":
            y = train.unit.map(dict(zip(UNITS, range(5)))).astype(np.int64)
            params.update(objective="multiclass", num_class=5)
            expected = 5
        if np.unique(y).size != expected:
            raise ValueError(f"{exp}: missing training class (need {expected})")
    w = weights(train, cutoff, exp)
    x, xv = train[cols], valid[cols]
    preds = []
    for seed in cfg["seeds"]:
        model = cls(random_state=seed, **params).fit(x, y, sample_weight=w)
        preds.append(model.predict(xv) if cls is LGBMRegressor else model.predict_proba(xv))
    p = np.stack(preds).astype(np.float64)
    if not np.isfinite(p).all():
        raise ValueError("nonfinite predictions")
    out = pd.DataFrame(index=valid.index)
    if target == "5STATE":
        if (p < 0).any() or not np.allclose(p.sum(axis=2), 1., atol=1e-12, rtol=0):
            raise ValueError("invalid state probabilities")
        avg = p.mean(axis=0)
        out[P5] = avg
        out["ev_unit"] = avg @ UNITS
        scores = p[:, :, 2:].sum(axis=2)
    else:
        scores = p if cls is LGBMRegressor else p[:, :, 1]
    for seed, raw in zip(cfg["seeds"], scores):
        out[f"raw_score_seed_{seed}"] = raw
    out["raw_score"], out["seed_std"] = scores.mean(axis=0), scores.std(axis=0)
    native = {"UNB":"prob_unb", "5STATE":"prob_unb", "WIN":"prob_win", "UNIT":"pred_unit", "WATER":"pred_pnl"}
    out[native[target]] = out.raw_score
    return out


def cutoff_for(window, valid):
    return min(pd.Timestamp(window.split("_")[1] + "-01", tz="UTC"), valid["_decision"].min())


def meta_frame(valid, window, cutoff):
    frame = valid[[*base.OUTPUT[:2], *base.KEY[1:], "is_star", "y_unb", "unit", *META]].copy()
    frame["window_id"], frame["window_cutoff_utc"] = window, cutoff
    frame["ready_at"], frame["decision_at"] = valid["_ready"], valid["_decision"]
    # 与首轮账本一致：按开球北京时间正午切销售日，不用 UTC 日期或自然日。
    frame["sales_day"] = (valid.kickoff_utc - pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
    return frame


def fit_experiment(df, plan, cfg, lane, exp, cols):
    frames = []
    for window, train_idx, valid_idx in plan:
        train, valid = df.loc[train_idx], df.loc[valid_idx]
        cutoff = cutoff_for(window, valid)
        split = SPLITS.get(exp)
        preds = []
        for part in (VALUES[split] if split else [None]):
            tr = train if not split else train.loc[train[split].eq(part)]
            va = valid if not split else valid.loc[valid[split].eq(part)]
            if split and (len(tr) < 200 or tr.y_unb.nunique() < 2):
                raise ValueError(f"{window}/{split}={part}: {len(tr)} train rows; need >=200 and two classes")
            if len(va):
                preds.append(fit_fold(tr, va, cols, cfg, exp, cutoff))
        pred = pd.concat(preds).sort_index()
        if not pred.index.equals(valid.index):
            raise ValueError(f"{window}: incomplete or duplicated OOF partition")
        frames.append(meta_frame(valid, window, cutoff).join(pred))
    return pd.concat(frames, ignore_index=True)


def reuse_c1(directory, df, plan, identity):
    path = Path(directory) / (identity["track"] + "_lightgbm_Full.parquet")
    signed = json.loads(path.with_suffix(".receipt.json").read_text(encoding="utf-8-sig"))
    # 旧六格的完整身份、环境、键和真双种子必须一致；绝不从均值/标准差反推种子。
    keys = ("version", "config_sha256", "data_sha256", "environment", "track", "clock", "maturity_evidence",
            "feature_order_sha256", "seeds", "smoke_windows", "windows", "verify_sha256")
    expected = {k: identity[k] for k in keys}
    expected.update(script_sha256=identity["six_cell_sha256"], cell="C1", model="lightgbm", features="Full")
    if signed["identity"] != expected or signed["oof_sha256"] != base.file_sha(path):
        raise ValueError("C1 source identity/hash mismatch")
    old = pd.read_parquet(path)
    rowkey = [*base.KEY, "window_id"]
    meta = pd.concat([meta_frame(df.loc[v], key, cutoff_for(key, df.loc[v])) for key, _, v in plan],
                     ignore_index=True).set_index(rowkey)
    if old.match_id.dtype != np.dtype("int64") or len(meta) != len(old):
        raise ValueError("C1 source candidate size or int64 mismatch")
    old = old.set_index(rowkey, verify_integrity=True).loc[meta.index]
    for col in ("season", "is_star", "hk_odds", "y_unb", "unit", "kickoff_utc"):
        if not old[col].eq(meta[col]).all():
            raise ValueError(f"C1 metadata mismatch: {col}")
    seed_cols = [f"prob_unb_seed_{s}" for s in identity["seeds"]]
    p = old[seed_cols].to_numpy(dtype=np.float64)
    if (not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.mean(1), old.prob_unb, rtol=0, atol=1e-12)
            or not np.allclose(p.std(1), old.seed_std, rtol=0, atol=1e-12)):
        raise ValueError("C1 source seed mismatch")
    meta["raw_score"], meta["prob_unb"], meta["seed_std"] = old.prob_unb, old.prob_unb, old.seed_std
    for seed, col in zip(identity["seeds"], seed_cols):
        meta[f"raw_score_seed_{seed}"] = old[col]
    return meta.reset_index(), signed["oof_sha256"]


def save_json(path, value):
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8-sig")
    tmp.replace(path)


# 每个工作进程最多驻留一条轨的数据；不把整张表按每个实验 pickle 传入进程池。
@lru_cache(maxsize=1)
def prepared(path, data_sha, lane, cfg_json, proxy):
    # data_sha 是缓存键的一部分，同路径换包不能复用旧表。
    raw = pd.read_parquet(path)
    raw["market_name"] = raw["market"]
    df = base.prepare(raw, lane, json.loads(cfg_json), allow_m008_floor_proxy=proxy)
    for col, allowed in VALUES.items():
        if not df[col].isin(allowed).all():
            raise ValueError(f"invalid {col} after eligibility")
    if df[META].isna().any().any() or not np.isfinite(df.hk_odds).all() or df.hk_odds.le(0).any():
        raise ValueError("missing evaluation metadata / invalid HK odds after eligibility")
    return df


def execute(exp, lane, cfg, common, path, out_dir, c1_dir):
    start = time.monotonic()
    name = f"{lane}_{exp}"
    out, receipt = out_dir / (name+".parquet"), out_dir / (name+".receipt.json")
    target = TARGETS.get(exp, "UNB")
    record = dict(track=lane, exp_id=exp, target_type=target)
    identity = dict(common, exp_id=exp, target_type=target)
    try:
        df = prepared(path, common["data_sha256"], lane, json.dumps(cfg), common["maturity_evidence"] == "m008_floor_proxy_150m")
        history = HISTORY.get(exp, cfg["reference"]["history_months"])
        plan = base.windows(df, dict(cfg, reference=dict(cfg["reference"], history_months=history)), common["smoke_windows"])
        drop = families(cfg, lane).get(exp, [])
        cols = [c for c in cfg["tracks"][lane]["full_features"] if c not in drop]
        identity.update(windows=[key for key, _, _ in plan], history_months=history, feature_order_sha256=base.semantic(cols),
                        split=SPLITS.get(exp), decay_months=DECAY.get(exp), balance=BALANCE.get(exp))
        # 独立旧 C1 禁止“换来源沿用旧收据”；已完成产物不覆盖、不以 FAILED 冲掉原签名。
        source_sha = None
        if exp == "C1" and c1_dir:
            source, source_sha = reuse_c1(c1_dir, df, plan, identity)
        identity["c1_source_sha256"] = source_sha
        prior = json.loads(receipt.read_text(encoding="utf-8-sig")) if receipt.exists() else {}
        if prior.get("status") == "DONE":
            if prior.get("identity") != identity or not out.exists() or prior.get("oof_sha256") != base.file_sha(out):
                raise ValueError("stale/corrupt checkpoint; use a clean output directory")
            return dict(record, status="SKIPPED_REUSE", elapsed_sec=time.monotonic()-start, oof_file=out.name)
        oof = source if source_sha else fit_experiment(df, plan, cfg, lane, exp, cols)
        tmp = out.with_suffix(".tmp.parquet")
        oof.to_parquet(tmp, index=False)
        sha = base.file_sha(tmp)
        tmp.replace(out)
        done = dict(record, status="DONE", elapsed_sec=time.monotonic()-start, oof_sha256=sha, oof_file=out.name)
        save_json(receipt, dict(done, identity=identity))
        return done
    except Exception as err:
        failed = dict(record, status="FAILED", elapsed_sec=time.monotonic()-start, error=f"{type(err).__name__}: {err}")
        if not out.exists():
            save_json(receipt, dict(failed, identity=identity, oof_sha256=None))
        return failed


def run(data_dir, out_dir, cfg, group="all", tracks=("big5_early", "big5_live"), workers=3, smoke_windows=0,
        reuse_c1_dir=None, allow_m008_floor_proxy=False, verify_sha256=True):
    if (not tracks or len(set(tracks)) != len(tracks) or set(tracks)-cfg["tracks"].keys()
            or workers < 1 or smoke_windows < 0 or cfg["seeds"] != [42, 2024]):
        raise ValueError("invalid tracks/workers/windows/seeds")
    if not verify_sha256 and not smoke_windows:
        raise ValueError("--skip-sha256 only permitted for synthetic smoke")
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    common = dict(version=cfg["version"], config_sha256=base.semantic(cfg), model="lightgbm",
                  script_sha256=base.file_sha(Path(__file__)), six_cell_sha256=base.file_sha(Path(base.__file__)),
                  settlement_sha256=base.file_sha(ROOT/"products"/"settlement.py"),
                  seeds=cfg["seeds"], smoke_windows=smoke_windows, verify_sha256=verify_sha256,
                  maturity_evidence="m008_floor_proxy_150m" if allow_m008_floor_proxy else "explicit_publication",
                  environment={n: version(n) for n in ("numpy","pandas","scikit-learn","pyarrow","lightgbm")})
    jobs = []
    for lane in tracks:
        track = cfg["tracks"][lane]
        path = data_dir / track["data_file"]
        sha = base.file_sha(path)
        if verify_sha256 and sha != track["data_sha256"]:
            raise ValueError(f"{lane}: SHA-256 mismatch before training")
        ident = dict(common, track=lane, data_sha256=sha, clock=track.get("historical_proxy_note", track["clock"]))
        for exp in experiments(cfg, lane, group):
            jobs.append((exp, lane, cfg, ident, path, out_dir, reuse_c1_dir))
    summary = {"group": group, "total": len(jobs), "experiments": {}}
    print(f"[0/{len(jobs)}] {group} workers={workers} tracks={','.join(tracks)}", flush=True)
    def record(row):
        summary["experiments"][row["track"]+"_"+row["exp_id"]] = row
        print(f"[{len(summary['experiments'])}/{len(jobs)}] {row['track']} {row['exp_id']} "
              f"{row['status']} {row['elapsed_sec']}s {row.get('error','')}", flush=True)
        save_json(out_dir / f"batch_summary_{group}.json", summary)
    if workers == 1:
        for job in jobs:
            record(execute(*job))
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(execute, *j): j for j in jobs}
            for future in as_completed(futures):
                try:
                    row = future.result()
                except Exception as err:
                    exp, lane = futures[future][:2]
                    row = dict(track=lane, exp_id=exp, target_type=TARGETS.get(exp, "UNB"), status="FAILED",
                               elapsed_sec=None, error=f"worker failure: {type(err).__name__}: {err}")
                record(row)
    failed = sum(r["status"] == "FAILED" for r in summary["experiments"].values())
    print(f"{group}: {len(jobs)-failed} 完成或复用 / {failed} 失败", flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT/"configs"/"research_base_v1.yaml")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--group", choices=[*GROUPS, "all"], required=True)
    p.add_argument("--tracks", default="big5_early,big5_live")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--smoke-windows", type=int, default=0)
    p.add_argument("--reuse-c1-dir", type=Path)
    p.add_argument("--allow-m008-floor-proxy", action="store_true")
    sha = p.add_mutually_exclusive_group()
    sha.add_argument("--verify-sha256", dest="verify", action="store_true", default=True)
    sha.add_argument("--skip-sha256", dest="verify", action="store_false")
    args = p.parse_args()
    result = run(args.data_dir, args.out_dir, base.load_config(args.config), args.group, args.tracks.split(","),
                 args.workers, args.smoke_windows, args.reuse_c1_dir, args.allow_m008_floor_proxy, args.verify)
    if any(v["status"] == "FAILED" for v in result["experiments"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

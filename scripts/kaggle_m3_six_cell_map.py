"""Kaggle 单文件入口：冻结双轨 3×2 预测地图，不读取生产库、不做选参或推广。

python -B kaggle_m3_six_cell_map.py --data-dir /kaggle/input/PACK --out-dir /kaggle/working/smoke --smoke-windows 1
全窗另用一个输出目录。只依赖常规科学计算环境（含 PyYAML、pyarrow 和所选模型）。
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

# 固定数值库及估计器单线程，避免一格占满全部 CPU。
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
import pandas as pd
import yaml


# 来自 configs/research_base_v1.yaml；不带仓库运行时也用同一份冻结合同。
FROZEN_YAML = '''
status: frozen_v1
version: research_base_v1
reference:
  domain: big5
  market_pool: ALL_20
  target: TGT_UNB
  feature_set: Full
  legal_features_only: true
  history_months: 36
  retrain_months: 1
  time_decay: none
  sample_weight: equal
matrix:
  models: [lightgbm, logistic, xgboost]  # 主参考、异质参考、挑战者
  feature_sets: [Full, Slim]
independent_bases:
  ww_win_dd: independent_pending
  jc_big5_2x1: independent_pending
  zc_leadgen: independent_pending
stress:
  season: "2026-27"
  read_only_stress_only: true
windowing:
  cold_start_season: "2022-23"
  eval_seasons: ["2023-24", "2024-25", "2025-26"]
  dev_window_count: 31
  min_train_rows: 10000
  maturity_floor_minutes: 150
  strict_cutoff_rule: "max(kickoff_utc + 150m, label_available_at) < cutoff_utc"
tracks:
  big5_early:
    clock: early_1900
    filter_opening_covered: true
    data_file: big5_early_dev.parquet
    data_sha256: "ac7ed96b241aefeb72542be85aa2429a32fbfc1599b4bb81ca85ebb78042a144"
    full_features: [
      margin_mean, margin_sharpe, margin_r3, tgt_margin_mean, tgt_margin_sharpe, line_adv,
      tgt_unit_mean, tgt_vs_hist_gap, is_max100, r3_unit_min, water_edge_eff, mkt_water_skew,
      imp_1x2_h_prob, imp_1x2_d_prob, imp_1x2_gap, xm_hcap_cor_dir, xm_cor_to_goal, xm_half_cor_ratio,
      ev11_rate_edge, ev11_r5_edge, sos_edge_all, xg_edge_all, luck_overperf, pts_gap_dir,
      rank_diff_dir, relegation_pressure_dir, euro_race_dir, rest_days_dir, games_7d_dir, games_14d_dir,
      fifa_callups_dir, fifa_starters_dir, fifa_longhaul_dir, fifa_mins_dir, ref_cards_bayes, ref_cards_r5,
      ref_home_bias_dir, ref_fouls_bayes, card_ref_inter, card_clash_edge, ref_mkt_unit, new_coach_w5_dir,
      continuity_w_dir
    ]
    slim_features: [
      water_edge_eff, mkt_water_skew, imp_1x2_h_prob, imp_1x2_d_prob, imp_1x2_gap, xm_hcap_cor_dir,
      xm_cor_to_goal, xm_half_cor_ratio, ev11_rate_edge, ev11_r5_edge, sos_edge_all, xg_edge_all,
      luck_overperf, pts_gap_dir, rank_diff_dir, relegation_pressure_dir, euro_race_dir
    ]
  big5_live:
    clock: live_t20
    historical_proxy_note: closing_J1_proxy_not_true_T20
    filter_opening_covered: false
    data_file: big5_live_dev.parquet
    data_sha256: "e602d186067c40ece5d4d7912f35fb8c7c8dd1b55931025ba9fbfa620cb8a3e8"
    full_features: [
      margin_mean, margin_sharpe, margin_r3, tgt_margin_sharpe, line_adv, tgt_unit_mean,
      is_max100, r3_unit_min, water_edge_eff, mkt_water_skew, imp_1x2_h_prob, imp_1x2_d_prob,
      imp_1x2_gap, xm_hcap_cor_dir, xm_cor_to_goal, xm_half_cor_ratio, ev11_rate_edge, ev11_r5_edge,
      sos_edge_all, xg_edge_all, luck_overperf, pts_gap_dir, rank_diff_dir, relegation_pressure_dir,
      euro_race_dir, rest_days_dir, games_7d_dir, games_14d_dir, fifa_callups_dir, fifa_starters_dir,
      fifa_longhaul_dir, fifa_mins_dir, ref_cards_bayes, ref_cards_r5, ref_home_bias_dir, ref_fouls_bayes,
      card_ref_inter, card_clash_edge, ref_mkt_unit, new_coach_w5_dir, continuity_w_dir, live_xi_overlap_dir,
      live_unexpected_out_dir, live_unexpected_in_dir, live_gk_chg_dir, live_form_chg_dir, live_form_att_dir, live_form_def_dir,
      live_xi_foul_dir, live_xi_cards_dir, live_xi_mins_share_dir, state_adj_event_edge, state_adj_corner_shift, ad_event_edge
    ]
    slim_features: [
      water_edge_eff, mkt_water_skew, imp_1x2_h_prob, imp_1x2_d_prob, imp_1x2_gap, xm_hcap_cor_dir,
      xm_cor_to_goal, xm_half_cor_ratio, ev11_rate_edge, ev11_r5_edge, sos_edge_all, xg_edge_all,
      luck_overperf, pts_gap_dir, rank_diff_dir, relegation_pressure_dir, euro_race_dir, live_xi_overlap_dir,
      live_unexpected_out_dir, live_unexpected_in_dir, live_gk_chg_dir, live_form_chg_dir, live_form_att_dir, live_form_def_dir,
      live_xi_foul_dir, live_xi_cards_dir, live_xi_mins_share_dir, state_adj_event_edge, state_adj_corner_shift, ad_event_edge
    ]
models:
  lightgbm:
    objective: binary
    n_estimators: 400
    learning_rate: 0.03
    num_leaves: 31
    max_depth: 6
    min_child_samples: 100
    subsample: 0.8
    subsample_freq: 1
    colsample_bytree: 0.8
    reg_alpha: 1.0
    reg_lambda: 5.0
    deterministic: true
  logistic:
    penalty: l2
    C: 0.1
    solver: lbfgs
    max_iter: 1000
    tol: 0.0001
    clip_z: 5.0
  xgboost:
    objective: "binary:logistic"
    tree_method: hist
    n_estimators: 400
    learning_rate: 0.03
    max_depth: 5
    min_child_weight: 100
    subsample: 0.8
    colsample_bytree: 0.8
    reg_alpha: 1.0
    reg_lambda: 5.0
seeds: [42, 2024]
'''

ALL20 = frozenset(("asian_handicap", "asian_handicap_half", "goal_line", "goal_line_half",
                   "corner_asian", "corner_asian_half", "corner_line", "corner_line_half",
                   "card_asian", "card_line")) | {
    f"{team}_{kind}_{period}" for team in ("home", "away")
    for kind, period in (("goal", "ft"), ("goal", "h1"), ("corner", "ft"), ("corner", "h1"), ("card", "ft"))
}
KEY = ["match_id", "market", "side", "line"]
OUTPUT = ["match_id", "season", "window_id", "market", "side", "line", "is_star", "y_unb", "unit"]
MIB = 1024 * 1024


def semantic(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(MIB), b""):
            h.update(block)
    return h.hexdigest()


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError("duplicate YAML key")
        return mapping


def load_config(path=None):
    frozen = yaml.safe_load(FROZEN_YAML)
    explicit = path is not None
    path = Path(path) if explicit else Path(__file__).with_name("research_base_v1.yaml")
    if not path.is_file():
        if explicit:
            raise FileNotFoundError(path)
        return frozen
    cfg = yaml.load(path.read_text(encoding="utf-8-sig"), Loader=UniqueLoader)
    if semantic(cfg) != semantic(frozen):
        raise ValueError("version or recipe differs from frozen research_base_v1")
    return cfg


def prepare(df, lane, cfg, allow_m008_floor_proxy=False):
    """在 Early 过滤前校验整包域/赛季；过滤后才校验可能在未覆盖行为空的盘口和标签。"""
    if df.empty or not df.columns.is_unique:
        raise ValueError("empty input or duplicate columns")
    track = cfg["tracks"][lane]
    df = df.copy()
    # 旧底表的 market 是中文显示名，market_key 才是规范键；eff_line 不是原盘口 line。
    if "market_key" in df:
        if "market" in df:
            conflicts = df.market.isin(ALL20 | {"btts"}) & df.market.ne(df.market_key)
            if conflicts.any() or df.market.astype(str).str.casefold().isin({"btts", "双方进球"}).any():
                raise ValueError("market alias conflict/BTTS")
        df["market"] = df.market_key
    if "side_tag" in df:
        if "side" in df and not df.side.eq(df.side_tag).all():
            raise ValueError("side alias conflict")
        df["side"] = df.side_tag
    for col in ("season", "match_id", "market", "side", "line", "y_unb", "unit", "is_star", "label_available_at",
                *track["full_features"]):
        if col not in df:
            raise ValueError(f"missing required field: {col}")
    if set(df.market.unique()) != ALL20:
        raise ValueError("expected exact ALL_20 markets; no BTTS or unknown substitutes")
    # 不接受已转成浮点的 ID，避免 Windows int32 溢出或大整数精度损失。
    ids = df.match_id
    if (not pd.api.types.is_integer_dtype(ids.dtype) or ids.isna().any()
            or ids.min() < 1 or int(ids.max()) > np.iinfo(np.int64).max):
        raise ValueError("match_id must be lossless positive int64")
    df["match_id"] = ids.astype(np.int64)
    win = cfg["windowing"]
    if not df.season.isin([win["cold_start_season"], *win["eval_seasons"]]).all():
        raise ValueError("invalid season / 2026-27 stress-only")
    if "kickoff_utc" not in df:
        # 只有带时刻的 match_date 才能判断 +150 分钟；纯日期绝不能补作午夜开球。
        if ("match_date" not in df or not df.match_date.astype(str).str.contains(
                r"[T ]\d{2}:\d{2}.*(?:Z|[+-]\d{2}:?\d{2})$", case=False).all()):
            raise ValueError("missing exact kickoff_utc; date-only match_date cannot prove maturity")
        df["kickoff_utc"] = df.match_date
    kick = pd.to_datetime(df.kickoff_utc, utc=True, format="mixed", errors="raise")
    expected_year = kick.dt.year - kick.dt.month.lt(7)
    if (kick.isna().any() or (kick >= pd.Timestamp("2026-07-01", tz="UTC")).any()
            or not (expected_year == df.season.str[:4].astype(np.int64)).all()):
        raise ValueError("kickoff/season mismatch or 2026-27 stress-only")
    df["kickoff_utc"] = kick
    if track["filter_opening_covered"]:
        if "opening_covered" not in df or not df.opening_covered.isin([False, True]).all():
            raise ValueError("invalid opening_covered")
        df = df.loc[df.opening_covered.eq(True)].copy()
    if df.empty:
        raise ValueError("empty track after eligibility filter")
    kick = df.kickoff_utc
    if df.groupby("match_id")["kickoff_utc"].nunique().gt(1).any():
        raise ValueError("one fixture has conflicting kickoff")
    floor = kick + pd.Timedelta(minutes=win["maturity_floor_minutes"])
    published = pd.to_datetime(df.label_available_at, utc=True, format="mixed", errors="raise")
    if published.isna().any() or (published < kick).any():
        raise ValueError("missing or impossible label_available_at")
    # 部分旧导出将地板直接写进 label_available_at。默认严格拦截；历史包须显式开启 M0.08 代理开关并单独记账。
    proven = df.get("label_ready_source", pd.Series("", index=df.index)).fillna("")
    has_floor_proxy = (proven.str.contains("proxy|unknown", case=False).any()
                       or (published.eq(floor) & ~proven.isin(["explicit_end_ts", "label_available_at", "official"])).any())
    if has_floor_proxy and not allow_m008_floor_proxy:
        raise ValueError("label_available_at may be a floor proxy; require actual publication evidence")
    df["_ready"] = published.where(published >= floor, floor)
    if (not df.is_star.isin([0, 1]).all() or not df.y_unb.isin([0, 1]).all()
            or not df.unit.isin([-1, -.5, 0, .5, 1]).all()
            or not df.y_unb.eq(df.unit.ge(0)).all()):
        raise ValueError("invalid is_star or TGT_UNB/unit")
    if (df[KEY].isna().any().any() or not np.isfinite(df.line.to_numpy(dtype=np.float64)).all()
            or not df.side.isin(["home", "away", "over", "under"]).all() or df.duplicated(KEY).any()):
        raise ValueError("invalid or duplicate opportunity key")
    for col in track["full_features"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if np.isinf(df[col].to_numpy(dtype=np.float64, na_value=np.nan)).any():
            raise ValueError(f"infinite feature: {col}")
    # 销售日按北京正午切换，19:00 = UTC 11:00；月初第一场的预测时刻可落在上个月。
    if lane == "big5_early":
        df["_decision"] = (kick - pd.Timedelta(hours=4)).dt.floor("D") + pd.Timedelta(hours=11)
        if (df._decision > kick).any():
            raise ValueError("covered early quote after kickoff")
    else:
        df["_decision"] = kick - pd.Timedelta(minutes=20)  # 仅保守限制拟合时钟，不将 J1 行冒充真 T-20
    return df.sort_values(["kickoff_utc", *KEY], kind="stable").reset_index(drop=True)


def windows(df, cfg, smoke):
    if smoke < 0:
        raise ValueError("negative --smoke-windows")
    w = cfg["windowing"]
    dev = df.loc[df.season.isin(w["eval_seasons"])]
    groups = dev.groupby(dev.kickoff_utc.dt.strftime("%Y-%m"), sort=True)
    if not len(groups) or (not smoke and len(groups) != w["dev_window_count"]) or smoke > len(groups):
        raise ValueError(f"expected {w['dev_window_count']} Dev windows (or requested smoke prefix), got {len(groups)}")
    result = []
    for month, val in groups:
        cutoff = min(pd.Timestamp(month + "-01", tz="UTC"), val._decision.min())
        start = cutoff - pd.DateOffset(months=cfg["reference"]["history_months"])
        train = df.index[(df._ready >= start) & (df._ready < cutoff)]
        if len(train) < w["min_train_rows"] or df.loc[train, "y_unb"].nunique() != 2:
            raise ValueError(f"{month}: insufficient mature two-class fit rows: {len(train)}")
        if df.loc[train, "match_id"].isin(val.match_id).any():
            raise ValueError(f"{month}: fixture crosses fit/validation")
        result.append((f"{val.season.iloc[0]}_{month}", train, val.index))
        if smoke and len(result) == smoke:
            break
    return result


def estimator_params(cfg, model):
    """复制冻结参数和公共运行设置，目标专属参数由各训练配方决定。"""
    params = dict(cfg["models"][model], n_jobs=1)
    if model == "lightgbm":
        params.update(verbosity=-1, force_col_wise=True)
    return params


def fit_probs(model, x, y, v, cfg):
    pars = estimator_params(cfg, model)
    if model == "logistic":
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression as Estimator
        from sklearn.preprocessing import StandardScaler

        # imputer/scaler 只在本窗训练集拟合；全空列保留为 0，常量列不除零。
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        scaler = StandardScaler()
        bound = pars.pop("clip_z")
        x = np.clip(scaler.fit_transform(imputer.fit_transform(x)), -bound, bound)
        v = np.clip(scaler.transform(imputer.transform(v)), -bound, bound)
        # lbfgs 通常同解，仍按合同分别拟合两次，不把同解解释成额外独立证据。
    elif model == "lightgbm":
        from lightgbm import LGBMClassifier as Estimator
    else:
        from xgboost import XGBClassifier as Estimator
    predictions = {}
    for seed in cfg["seeds"]:
        clf = Estimator(**pars, random_state=seed)
        predictions[seed] = clf.fit(x, y).predict_proba(v)[:, 1].astype(np.float64)
    stacked = np.vstack([predictions[seed] for seed in cfg["seeds"]])
    return np.mean(stacked, axis=0), np.std(stacked, axis=0), predictions


def best_per_fixture(rows, score_col, tie_keys):
    """分数降序，调用方的同分键依次升序；保留每场首行及原索引。"""
    return rows.sort_values([score_col, *tie_keys], ascending=[False] + [True] * len(tie_keys),
                            kind="stable").drop_duplicates("match_id")


def metrics(rows):
    """同场最多一单；先做每场最优，再对独立比赛取前 25%（上取整）。拆账的分母各自独立。"""
    if rows.empty:
        return {"rows": 0, "fixtures": 0, "rank_ic": None, "log_loss": None, "brier": None,
                "ece": None, "top25_picks": 0, "top25_unbeaten": None, "top25_pure_units": None}
    y, p = rows.y_unb.to_numpy(dtype=np.float64), rows.prob_unb.to_numpy(dtype=np.float64)
    q = np.clip(p, 1e-15, 1 - 1e-15)
    err = np.bincount(np.minimum((p*10).astype(np.int64), 9), weights=p-y, minlength=10)
    best = best_per_fixture(rows, "prob_unb", KEY)
    top = best.iloc[:(len(best) + 3) // 4]
    ic = rows.prob_unb.rank().corr(rows.y_unb.rank()) if len(set(y)) > 1 and p.min() != p.max() else None
    return {"rows": len(rows), "fixtures": len(best), "rank_ic": ic,
            "log_loss": float(-np.mean(y*np.log(q) + (1-y)*np.log1p(-q))),
            "brier": float(np.mean((p-y)**2)), "ece": float(np.abs(err).sum()/len(y)),
            "top25_picks": len(top), "top25_unbeaten": float(top.y_unb.mean()),
            "top25_pure_units": float(top.unit.sum())}


def save_json(path, obj, *, encoding="utf-8"):
    """在目标目录原子替换 JSON，保留各批次既有的 BOM 约定。"""
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding=encoding)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def run(data_dir, out_dir, cfg, tracks, cells, smoke_windows=0, verify_sha256=True,
        allow_m008_floor_proxy=False):
    """只有完全相同的数据、配方、代码、环境与窗范围才能复用已完成的一格。"""
    if not isinstance(smoke_windows, int) or smoke_windows < 0:
        raise ValueError("invalid --smoke-windows")
    if not verify_sha256 and not smoke_windows:
        raise ValueError("--skip-sha256 is restricted to synthetic smoke windows")
    grid = {f"C{i+1}": cell for i, cell in enumerate(
        (m, f) for m in cfg["matrix"]["models"] for f in cfg["matrix"]["feature_sets"])}
    if (not tracks or not cells or len(set(tracks)) != len(tracks) or len(set(cells)) != len(cells)
            or set(tracks)-cfg["tracks"].keys() or set(cells)-grid.keys()):
        raise ValueError("invalid or duplicate --tracks / --cells (C1..C6)")
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    script_sha = file_sha(Path(__file__))
    packages = {n: importlib.metadata.version(n) for n in ("numpy", "pandas", "scikit-learn", "pyarrow",
                *sorted({grid[c][0] for c in cells} - {"logistic"}))}
    maturity_evidence = "m008_floor_proxy_150m" if allow_m008_floor_proxy else "explicit_publication"
    summary = {"version": cfg["version"], "config_sha256": semantic(cfg), "script_sha256": script_sha,
               "package_versions": packages, "smoke_windows": smoke_windows, "verify_sha256": verify_sha256,
               "maturity_evidence": maturity_evidence,
               "status": ("SYNTHETIC_SMOKE" if not verify_sha256 else "SMOKE") if smoke_windows else "DEV", "cells": {}}
    then, done, total = time.monotonic(), 0, len(tracks)*len(cells)
    # 先验证全部所选文件的 SHA，拒绝两条轨之一已变更还开始拟合另一条。
    data_shas = {}
    for lane in tracks:
        track = cfg["tracks"][lane]
        data_shas[lane] = file_sha(data_dir / track["data_file"])
        if verify_sha256 and data_shas[lane] != track["data_sha256"]:
            raise ValueError(f"{lane}: SHA-256 mismatch; stop before training")
    for lane in tracks:
        track = cfg["tracks"][lane]
        df = prepare(pd.read_parquet(data_dir / track["data_file"]), lane, cfg,
                     allow_m008_floor_proxy=allow_m008_floor_proxy)
        plan = windows(df, cfg, smoke_windows)
        for cid in cells:
            step = time.monotonic()
            model, width = grid[cid]
            cols = track[width.lower()+"_features"]
            clock = track.get("historical_proxy_note", track["clock"])
            identity = {"version": cfg["version"], "config_sha256": summary["config_sha256"],
                        "script_sha256": script_sha, "data_sha256": data_shas[lane],
                        "environment": {n: v for n,v in packages.items() if n not in {"lightgbm","xgboost"} or n == model},
                        "track": lane, "clock": clock, "maturity_evidence": maturity_evidence,
                        "cell": cid, "model": model, "features": width,
                        "feature_order_sha256": semantic(cols), "seeds": cfg["seeds"],
                        "smoke_windows": smoke_windows, "windows": [k for k,_,_ in plan],
                        "verify_sha256": verify_sha256}
            name = f"{lane}_{model}_{width}"
            output, receipt = out_dir / (name+".parquet"), out_dir / (name+".receipt.json")
            reuse = output.exists() and receipt.exists()
            if reuse:
                signed = json.loads(receipt.read_text(encoding="utf-8"))
                if signed["identity"] != identity or signed["oof_sha256"] != file_sha(output):
                    raise ValueError(f"{name}: stale/corrupt OOF checkpoint; choose a clean output directory")
                oof = pd.read_parquet(output)
            else:
                frames = []
                for window, train, valid in plan:
                    # 不读验证标签拟合任何预处理或模型。未经过开盘覆盖门禁的早盘候选从未进入 df。
                    prob, spread, per_seed = fit_probs(model, df.loc[train, cols], df.loc[train, "y_unb"],
                                                       df.loc[valid, cols], cfg)
                    frame = df.loc[valid].assign(window_id=window)
                    frame = frame[[*OUTPUT, *(c for c in ("hk_odds", "kickoff_utc", "match_date") if c in frame)]].copy()
                    frame["prob_unb"], frame["seed_std"] = prob, spread
                    # 保留各随机种子独立 RawOOF，避免仅留均值和标准差时丢失单种子方向与可追溯性。
                    for seed, pred in per_seed.items():
                        frame[f"prob_unb_seed_{seed}"] = pred
                    frames.append(frame)
                    print(f"[{done}/{total}] {name} {window}: fit={len(train)} val={len(valid)}", flush=True)
                oof = pd.concat(frames, ignore_index=True)
            seed_cols = [f"prob_unb_seed_{seed}" for seed in cfg["seeds"]]
            if (len(oof) != sum(len(v) for _,_,v in plan) or oof.duplicated(KEY).any()
                    or not set(seed_cols) <= set(oof.columns)
                    or not oof.prob_unb.between(0, 1).all() or not oof.seed_std.between(0, .5).all()
                    or any(not oof[col].between(0, 1).all() for col in seed_cols)):
                raise ValueError(f"{name}: incomplete/invalid OOF")
            seed_mat = oof[seed_cols].to_numpy(dtype=np.float64)
            if (not np.allclose(seed_mat.mean(axis=1), oof.prob_unb.to_numpy(dtype=np.float64), atol=1e-12, rtol=0)
                    or not np.allclose(seed_mat.std(axis=1, ddof=0), oof.seed_std.to_numpy(dtype=np.float64), atol=1e-12, rtol=0)):
                raise ValueError(f"{name}: seed OOF inconsistent with prob_unb/seed_std")
            if not reuse:
                tmp = output.with_suffix(".tmp.parquet")
                oof.to_parquet(tmp, index=False)
                os.replace(tmp, output)
                save_json(receipt, {"identity": identity, "status": "DONE", "rows": len(oof),
                                    "oof_sha256": file_sha(output)})
            seed_stability = {
                "mean_seed_std": float(oof.seed_std.mean()),
                "max_seed_std": float(oof.seed_std.max()),
                "p95_seed_std": float(np.quantile(oof.seed_std, 0.95)),
                "mean_abs_diff": float(np.mean(seed_mat.max(axis=1) - seed_mat.min(axis=1))),
                "max_abs_diff": float(np.max(seed_mat.max(axis=1) - seed_mat.min(axis=1))),
                "seed_pearson_r": None,
                "seed_spearman_r": None,
            }
            if len(seed_cols) == 2 and seed_mat[:, 0].min() != seed_mat[:, 0].max() and seed_mat[:, 1].min() != seed_mat[:, 1].max():
                seed_stability["seed_pearson_r"] = float(np.corrcoef(seed_mat[:, 0], seed_mat[:, 1])[0, 1])
                seed_stability["seed_spearman_r"] = float(pd.Series(seed_mat[:, 0]).rank().corr(pd.Series(seed_mat[:, 1]).rank()))
            summary["cells"][name] = {"identity": identity, "oof_file": output.name, "all": metrics(oof),
                "by_seed": {str(seed): metrics(oof.assign(prob_unb=oof[f"prob_unb_seed_{seed}"])) for seed in cfg["seeds"]},
                "seed_stability": seed_stability,
                # 此处按输入的 is_star 分账，不声称 Real_Asian 每一笔都有真实成交。
                "by_is_star": {tag: metrics(oof[oof.is_star == i]) for i,tag in enumerate(("Real_Asian","Derived_Star"))},
                "by_window": {key: metrics(group) for key,group in oof.groupby("window_id", sort=True)}}
            done += 1
            eta = (time.monotonic()-then)/done*(total-done)
            print(f"[{done}/{total}] {name} {'复用' if reuse else '完成'} 用时 {time.monotonic()-step:.1f}s，剩余约 {eta:.1f}s", flush=True)
    save_json(out_dir / "kaggle_m3_6cell_summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, help="冻结 YAML；默认找脚本同目录，否则用内置同源配方")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tracks", default="big5_early,big5_live", help="用逗号分隔")
    p.add_argument("--cells", default="C1,C2,C3,C4,C5,C6", help="各模型依次 Full/Slim：C1/2 LGBM，C3/4 Logistic，C5/6 XGB")
    p.add_argument("--smoke-windows", type=int, default=0)
    p.add_argument("--allow-m008-floor-proxy", action="store_true", default=False,
                   help="仅用于已登记 M0.08 例外的历史脱敏包；开启后在回执显式记账 m008_floor_proxy_150m")
    check = p.add_mutually_exclusive_group()
    check.add_argument("--verify-sha256", action="store_true", dest="verify", default=True)
    check.add_argument("--skip-sha256", action="store_false", dest="verify", help="仅合成单测；真实包严禁跳过")
    args = p.parse_args()
    run(args.data_dir, args.out_dir, load_config(args.config), args.tracks.split(","),
        args.cells.split(","), args.smoke_windows, args.verify, args.allow_m008_floor_proxy)


if __name__ == "__main__":
    main()

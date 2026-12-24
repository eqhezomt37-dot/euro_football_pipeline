"""只读评估 M3 Batch 3；不训练。JSON/Markdown 记录共同分母、策略账本与诊断对照。"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import eval_m3_batch_contract as ev
from scripts.kaggle_m3_batch3_runner import B1_SEEDS, BALANCE, GROUPS, LEGACY_SEEDS
from model.core.evaluation import drawdown_curve
from products.policy import Big5EarlyPolicy, Big5LivePolicy, apply_zpen, run_big5_early_policy, run_big5_live_policy
from products.settlement import settlement_pnl

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


B1, B2, B3 = GROUPS.values()
KEY = ["window_id", *ev.KEY]
MARKETS = ("goal", "corner", "card")
SCORE = {"UNB": "prob_unb", "UNIT": "pred_unit", "5STATE": "ev_unit"}
TOP_MODES = ("top25", "top25_water")
CAUSAL_MODES = ("causal", "causal_no_water")
WATER = .76
ATOL = 1e-12
ARTIFACTS = ROOT / "artifacts"
DEFAULT_B3 = ARTIFACTS / "m3_batch3_v1/kaggle_run/m3_batch3_p0"
DEFAULT_BATCH1 = ARTIFACTS / "m3_night_batch_v1"
DEFAULT_SIX = ARTIFACTS / "m3_six_cell_v1"
DEFAULT_PACK = ROOT / "output/v4/kaggle_research_pack"
ENSEMBLES = {
    "ENS_LGBM_XGB_UNB": (B1[0], B1[3]),
    "ENS_LGBM_XGB_UNIT": (B1[1], B1[4]),
    "ENS_LGBM_XGB_5STATE_EV": (B1[2], B1[5]),
    "ENS_LGBM_UNIT_5STATE": (B1[1], B1[2]),
    "ENS_XGB_UNIT_5STATE": (B1[4], B1[5]),
    "ENS_QUAD_PURE_UNIT": (B1[1], B1[4], B1[2], B1[5]),
    "ENS_CROSS_CAUSAL_Z": (B1[0], B1[2]),
}


def seed_stats(frame, target, seeds, *, raw=False):
    stem = ("prob_unb" if raw else "ev_unit") if target == "5STATE" else "raw_score"
    values = frame[[f"{stem}_seed_{seed}" for seed in seeds]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{stem} 种子分数含非有限值")
    if (target == "UNB" or raw and target == "5STATE") and ((values < 0) | (values > 1)).any():
        raise ValueError("种子概率越界")
    return values.mean(axis=1), values.std(axis=1)


def close_scores(actual, expected, name):
    if not np.allclose(actual, expected, atol=ATOL, rtol=0):
        raise ValueError(f"{name} 与聚合合同不一致")


def normalize_oof(frame, lane, target, seeds):
    f = frame.copy()
    if target == "UNB" and "raw_score" not in f:
        # 旧六格保留的是真实逐种子不败概率，直接转列名以通过共享校验。
        f["raw_score"] = f.prob_unb
        for seed in seeds:
            f[f"raw_score_seed_{seed}"] = f[f"prob_unb_seed_{seed}"]
    if "fixture_id" in f and f.fixture_id.dtype != np.dtype("int64"):
        raise ValueError("fixture_id 必须是 int64")
    raw, std = seed_stats(f, target, seeds, raw=True)
    close_scores(f.raw_score, raw, "raw_score")
    close_scores(f.seed_std, std, "seed_std")
    expected = raw
    if target == "5STATE":
        p = f[ev.MASS].to_numpy(dtype=np.float64)
        validate_mass(p)
        expected = p @ ev.STATES
        close_scores(p[:, 2:].sum(axis=1), f.prob_unb, "五态不败概率")
        ev_mean, ev_std = seed_stats(f, target, seeds)
        close_scores(ev_mean, expected, "五态逐种子 EV")
        close_scores(f.ev_unit_seed_std, ev_std, "ev_unit_seed_std")
    close_scores(f[SCORE[target]], expected, SCORE[target])

    # 真逐种子聚合已校验。共享合同在临时视图内以两个相同的聚合值
    # 校验时钟、候选和五态分布，随后恢复真种子列，临时值不参与评估。
    result = ev.normalize(f.assign(**dict.fromkeys(ev.SEEDS, f.raw_score), seed_std=0.), lane, target)
    result["seed_std"] = f.seed_std.to_numpy()
    if target == "5STATE":
        result = result.drop(columns=ev.SEEDS)
    else:
        result[ev.SEEDS] = f[ev.SEEDS].to_numpy()
    if "window_cutoff_utc" in result:
        result["window_cutoff_utc"] = ev._utc(result.window_cutoff_utc)
    return result


def validate_mass(p):
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("五态概率含非有限值或超出 [0, 1]")
    error = float(np.abs(p.sum(axis=1) - 1).max(initial=0))
    if error > 1e-10:
        raise ValueError(f"五态概率行和与 1 的最大偏差 {error:.6g} 超标")
    return error


def find_oof(folder, name):
    path = folder / f"{name}.parquet"
    if path.is_file():
        return path
    matches = sorted(folder.rglob(path.name))
    if len(matches) > 1:
        raise ValueError(f"{name} 在 {folder} 有多个 OOF")
    return matches[0] if matches else None


def read_oof(path, lane, exp, target, seeds, *, data_dir=None):
    if path is None:
        raise FileNotFoundError(f"缺少 {lane} {exp} OOF")
    receipt = path.with_suffix(".receipt.json")
    identity, digest, record = {}, None, {}
    if receipt.is_file():
        record = ev.read_json(receipt)
        identity = record["identity"]
        digest = record["oof_sha256"]
        if (record.get("status", "DONE") not in {"DONE", "SKIPPED_REUSE"}
                or identity["track"] != lane or tuple(identity["seeds"]) != seeds
                or identity.get("exp_id", identity.get("cell")) != exp
                or identity.get("target_type", record.get("target_type", target)) != target
                or digest != ev.frozen.file_sha(path)):
            raise ValueError(f"{path.name} 回执与 OOF 不匹配")
    frame = pd.read_parquet(path)
    if identity and (sorted(frame.window_id.unique()) != identity["windows"]
                     or record.get("rows", len(frame)) != len(frame)):
        raise ValueError(f"{path.name} 的窗口或行数与回执不匹配")
    policy_meta = {"kickoff_utc", "hk_odds", "mcat", "kind", "is_half", "season_round",
                   "market_name", "price_origin", "pool_tag", "is_star"}
    needs_hydration = not policy_meta <= set(frame) or not {"label_available_at", "ready_at"} & set(frame)
    if exp == "C1" and identity and data_dir is not None and needs_hydration:
        cfg = ev.frozen.load_config(ev.CONFIG)
        if (data_dir / cfg["tracks"][lane]["data_file"]).is_file():
            frame = ev.hydrate(frame, data_dir, lane, identity, cfg)
    frame = normalize_oof(frame, lane, target, seeds)
    return frame, {"path": str(path), "oof_sha256": digest, **ev._scope(identity),
                   "smoke_windows": identity.get("smoke_windows")}


def aligned_scores(base, other):
    a, b = ev._aligned(base, other)
    for name in ("decision_at", "ready_at", "window_cutoff_utc", "market_name", "season_round"):
        if name in a and name in b and not a[name].eq(b[name]).all():
            raise ValueError(f"同键 {name} 不同")
    return b


def prediction_metrics(frame, score_col):
    if frame.empty:
        return ev.blocked("机会池为空")
    result = {"rows": len(frame), "fixtures": int(frame.match_id.nunique()),
              "rank_ic_unit": ev.rank_ic(frame[score_col], frame.unit)}
    if "prob_unb" in frame:
        result.update(ev.probability_diagnostics(frame.prob_unb, frame.y_unb))
        result["auc"] = (float(roc_auc_score(frame.y_unb, frame.prob_unb))
                         if frame.y_unb.nunique() == 2 else None)
    return result


def pick_metrics(picks, seasons):
    # 回撤按销售日的纯 Unit 组合，连黑按开球及大整数 ID 排序，走盘截断连黑。
    ordered = picks.sort_values(["kickoff_utc", "match_id"], kind="stable")
    breaks = np.flatnonzero(np.r_[True, ordered.unit.ge(0), True])
    by_day = picks.groupby("sales_day", sort=True).unit.sum()
    by_season = picks.groupby("season", observed=True).unit.sum().reindex(seasons, fill_value=0)
    observed = picks.loc[picks.price_origin.eq("observed")] if "price_origin" in picks else picks.iloc[:0]
    return {**ev.ledger(picks), "unit_per_pick": float(picks.unit.mean()) if len(picks) else None,
            "win_rate": float(picks.unit.gt(0).mean()) if len(picks) else None,
            "unit_max_daily_drawdown": float(drawdown_curve(by_day.to_numpy()).max(initial=0.)),
            "max_losing_streak": int(np.diff(breaks).max() - 1),
            "season_units": {s: float(u) for s, u in by_season.items()},
            "observed_picks": len(observed),
            "observed_water_pnl": float(settlement_pnl(observed.unit, observed.hk_odds).sum())}


def top25(frame, score_col):
    # 两套在同一分母上取整。水门达不到预算时，两边同步缩量，不补造机会。
    ranked = ev.picks(frame, score_col, 1.)
    gated = ev.picks(frame.loc[frame.hk_odds.ge(WATER)], score_col, 1.)
    budget = (len(ranked) + 3) // 4
    n = min(budget, len(gated))
    return {"top25": ranked.head(n), "top25_water": gated.head(n)}, budget


def causal_picks(frame, lane, score_col, watch, *, standardized=False):
    missing = [c for c in (*ev.GROUP, "decision_at", "ready_at", "season_round", "market_name",
                          "price_origin", "pool_tag", "is_star") if c not in frame or frame[c].isna().any()]
    if missing:
        return {}, ev.blocked("缺少 " + ", ".join(missing))
    if frame.market_name.str.strip().eq("").any() or frame.market_name.isin(ev.frozen.ALL20).any():
        return {}, ev.blocked("缺少原始显示玩法名 market_name")
    if standardized:
        score, warmup = frame[score_col], sorted(frame.loc[frame[score_col].isna(), "window_id"].unique())
    else:
        # 5STATE 选单使用 EV，和 UNIT 一起走回归尺度；仅不败概率走 logit 桥。
        target = "UNB" if score_col == "prob_unb" else "UNIT"
        score, warmup = ev.standardized_scores(frame.assign(raw_score=frame[score_col]), target)
    usable = score.notna().groupby(frame.match_id).transform("all")
    status = {"warmup_windows": warmup, "excluded_rows": int((~usable).sum())}
    if not usable.any():
        return {}, {**status, **ev.blocked("无先前完整成熟窗口或可用分组")}
    cls, run = ((Big5EarlyPolicy, run_big5_early_policy) if lane == "big5_early"
                else (Big5LivePolicy, run_big5_live_policy))
    cfg = cls(watchlist_markets=watch)
    work = frame.loc[usable].assign(score=score.loc[usable], market=frame.loc[usable, "market_name"],
                                    round_no=pd.to_numeric(frame.loc[usable, "season_round"]))
    # 完整决策批次上扣罚一次，水门前后复用同一分数。
    batched = work.assign(mcat=list(zip(work.decision_at, work.mcat)))
    work["score_policy"] = apply_zpen(batched, "score", cfg.zpen_gamma).score
    books = {mode: run(work, config=replace(cfg, min_hk=floor), score_col="score_policy")["official"]
             for mode, floor in zip(CAUSAL_MODES, (WATER, 0.))}
    return books, {**status, "status": "OK"}


def score_books(frame, lane, score_col, watch, *, standardized=False):
    scored = frame[score_col].notna().groupby(frame.match_id).transform("all")
    pool = frame.loc[scored]
    books, budget = top25(pool, score_col)
    causal, status = causal_picks(frame, lane, score_col, watch, standardized=standardized)
    books.update(causal)
    seasons = sorted(frame.season.unique())
    metrics = {k: pick_metrics(v, seasons) for k, v in books.items()}
    metrics.update({k: status for k in CAUSAL_MODES if k not in metrics})
    return {"prediction": prediction_metrics(pool, score_col), "selection": metrics,
            "top25_budget": budget, "causal_scope": status}, books


def pick_ci(frame, reference, candidate, n_boot):
    day = frame.drop_duplicates("match_id").set_index("match_id").sales_day
    if day.empty:
        return ev.blocked("共同机会池为空")
    if day.index.dtype != np.dtype("int64"):
        raise ValueError("Bootstrap 比赛 ID 必须是 int64")
    ref, cand = (x.set_index("match_id", verify_integrity=True) for x in (reference, candidate))
    if not ref.index.isin(day.index).all() or not cand.index.isin(day.index).all():
        raise ValueError("配对选单包含共同机会池之外的比赛")
    output = {}
    # 未选中场次只记零贡献。重抽相同销售日时保留该日的全部共同场次。
    for col, name in (("unit", "units"), ("_pnl", "water_pnl"), ("y_unb", "unbeaten_picks")):
        a, b = (book[col].reindex(day.index, fill_value=0) for book in (ref, cand))
        output[name] = {"delta_total": float(b.sum() - a.sum()),
                        **ev.paired_block_bootstrap(day, a, b, n_resamples=n_boot, seed=42)}
    return {"common_fixtures": len(day), "sales_days": int(day.nunique()), "delta_per_common_fixture": output}


def paired_books(frame, reference, candidate, n_boot):
    return {mode: pick_ci(frame, reference[mode], candidate[mode], n_boot)
            if mode in reference and mode in candidate else ev.blocked("至少一侧没有可回放选单")
            for mode in (*TOP_MODES, *CAUSAL_MODES)}


def probability_ci(frame, reference, candidate, n_boot):
    y = frame.y_unb.to_numpy(dtype=np.float64)
    p, q = (np.clip(x, 1e-15, 1 - 1e-15) for x in (reference, candidate))

    def log_loss(score):
        return -y * np.log(score) - (1 - y) * np.log1p(-score)

    return {name: ev.paired_block_bootstrap(frame.sales_day, a, b, n_resamples=n_boot, seed=42)
            for name, a, b in (("log_loss", log_loss(p), log_loss(q)),
                               ("brier", (reference - y)**2, (candidate - y)**2))}


def seed_prefixes(frame, target, n_boot):
    analyses, selections = {}, {}
    full = frame[SCORE[target]]
    seasons = sorted(frame.season.unique())
    full_books, _ = top25(frame, SCORE[target])
    full_keys = {mode: pd.MultiIndex.from_frame(book[KEY]) for mode, book in full_books.items()}
    for count in (1, 2, 3, 5):
        seeds = B1_SEEDS[:count]
        mean, std = seed_stats(frame, target, seeds)
        raw, raw_std = seed_stats(frame, target, seeds, raw=True)
        score = pd.Series(mean, index=frame.index)
        books, _ = top25(frame.assign(prefix_score=score), "prefix_score")
        row = {"seeds": list(seeds), "spearman": ev.rank_ic(score, full),
               "pearson": float(score.corr(full)) if score.nunique() > 1 and full.nunique() > 1 else None,
               "mean_seed_std": float(raw_std.mean()), "mean_rank_score_seed_std": float(std.mean()),
               "top25": {}}
        if target == "5STATE":
            probability = pd.Series(raw, index=frame.index)
            row["probability_spearman"] = ev.rank_ic(probability, frame.prob_unb)
            row["probability_pearson"] = (float(probability.corr(frame.prob_unb))
                                          if probability.nunique() > 1 and frame.prob_unb.nunique() > 1 else None)
        for mode, chosen in books.items():
            keys = pd.MultiIndex.from_frame(chosen[KEY])
            shared = len(keys.intersection(full_keys[mode]))
            union = len(keys) + len(full_keys[mode]) - shared
            metrics = pick_metrics(chosen, seasons)
            row["top25"][mode] = {
                **metrics, "jaccard": shared / union if union else None,
                "overlap": shared / len(keys) if len(keys) else None,
                "worst_season_units": min(metrics["season_units"].values()),
            }
        analyses[str(count)] = row
        selections[count] = books
    return {"prefixes": analyses, "paired_5_minus_prefix": {
        str(n): {mode: pick_ci(frame, selections[n][mode], full_books[mode], n_boot)
                 for mode in TOP_MODES} for n in (1, 2)}}


def mask_states(probabilities, lines):
    p = np.asarray(probabilities, dtype=np.float64)
    line_class = np.rint(np.abs(lines) * 4).astype(np.int64) % 4
    half = line_class == 2
    whole = line_class == 0
    impossible = np.zeros(p.shape, dtype=bool)
    impossible[:, 1] = impossible[:, 3] = whole | half
    impossible[:, 2] = ~whole
    masked = np.where(impossible, 0., p)
    legal = masked.sum(axis=1, keepdims=True)
    normalized = np.divide(masked, legal, out=np.full_like(masked, np.nan), where=legal > 0)
    return normalized, np.where(impossible, p, 0.).sum(axis=1), line_class


def audit_states(frame, n_boot):
    p = frame[ev.MASS].to_numpy(dtype=np.float64)
    error = validate_mass(p)
    masked, mass, classes = mask_states(p, frame.line.to_numpy(dtype=np.float64))
    result = {"nonnegative": True, "max_row_sum_error": error, "by_line": {}}
    for name, match in (("integer", classes == 0), ("half", classes == 2), ("quarter", classes % 2 == 1)):
        v = mass[match]
        result["by_line"][name] = {"rows": len(v), "mean": float(v.mean()) if len(v) else None,
                                   "p95": float(np.quantile(v, .95)) if len(v) else None,
                                   "max": float(v.max()) if len(v) else None,
                                   "share_gt_0_01": float((v > .01).mean()) if len(v) else None}
    # 合法状态总质量为 0 时无法归一化。该场从原版和掩码对照同时退出。
    no_mass = np.isnan(masked[:, 0])
    usable = ~frame.match_id.isin(frame.loc[no_mass, "match_id"])
    work = frame.loc[usable].assign(ev_unit_masked=masked[usable] @ ev.STATES)
    result.update(zero_legal_mass_rows=int(no_mass.sum()),
                  excluded_fixtures=int(frame.loc[~usable, "match_id"].nunique()), masked_comparison={})
    old, _ = top25(work, "ev_unit")
    new, _ = top25(work, "ev_unit_masked")
    seasons = sorted(frame.season.unique())
    for mode in TOP_MODES:
        result["masked_comparison"][mode] = {
            "original": pick_metrics(old[mode], seasons), "masked": pick_metrics(new[mode], seasons),
            "paired": pick_ci(work, old[mode], new[mode], n_boot)}
    return result


def cross_causal_z(frame, probability, unit):
    # 使用原始概率和 EV 分别做全池 z-score。把分组设为常量以复用共享成熟窗
    # 算子：严格按早于当前窗、已结束且全部标签在截点前成熟的整窗拟合。
    scope = frame[[c for c in ("window_id", "decision_at", "ready_at", "window_cutoff_utc") if c in frame]]
    scope = scope.assign(mcat="all", kind="all", is_half=0)
    p, warmup = ev.standardized_scores(scope.assign(raw_score=probability), "UNIT")
    u, _ = ev.standardized_scores(scope.assign(raw_score=unit), "UNIT")
    return (p + u) / 2., warmup


def market_breakdown(chosen):
    return {market: {"rows": len(part), "share": len(part) / len(chosen) if len(chosen) else None,
                     "units": float(part.unit.sum())}
            for market in MARKETS for part in [chosen.loc[chosen.mcat.eq(market)]]}


def market_evaluation(frame, score_col, pooled, reference=None, n_boot=2000, *, full_reference=None):
    independent = {}
    for market in MARKETS:
        part = frame.loc[frame.mcat.eq(market)]
        books, budget = top25(part, score_col)
        seasons = sorted(part.season.unique())
        row = {"prediction": prediction_metrics(part, score_col), "top25_budget": budget,
               "selection": {k: pick_metrics(v, seasons) for k, v in books.items()}}
        for label, control in (("uniform_model", reference), ("uniform_model_5_seeds", full_reference)):
            if control is None:
                continue
            ref_frame, ref_score = control
            ref_part = ref_frame.loc[ref_frame.mcat.eq(market)]
            ref, _ = top25(ref_part, ref_score)
            row[label] = {"prediction": prediction_metrics(ref_part, ref_score),
                          "selection": {k: pick_metrics(v, seasons) for k, v in ref.items()},
                          "paired": {mode: pick_ci(part, ref[mode], books[mode], n_boot) for mode in TOP_MODES}}
        independent[market] = row
    return {"independent_reselection": independent,
            "pooled_selection_breakdown": {mode: market_breakdown(book) for mode, book in pooled.items()}}


def w02_consistency(candidate, reference):
    # α=1 复用同一加权函数。逐键比较两个实际种子、聚合概率和离散度。
    columns = [*ev.SEEDS, "prob_unb", "seed_std"]
    delta = np.abs(candidate[columns].to_numpy() - reference[columns].to_numpy())
    return {"status": "MATCH" if (delta <= ATOL).all() else "DIFFERENT",
            "rows": len(candidate), "atol": ATOL,
            "max_abs_error": dict(zip(columns, delta.max(axis=0).tolist())),
            "different_rows": int((delta > ATOL).any(axis=1).sum())}


def score_columns(frame, target, seeds):
    names = [SCORE[target], "seed_std"]
    if target == "5STATE":
        names += [*ev.MASS, "prob_unb", "ev_unit_seed_std"]
        names += [f"{stem}_seed_{seed}" for seed in seeds for stem in ("prob_unb", "ev_unit")]
    else:
        names += [f"raw_score_seed_{seed}" for seed in seeds]
    return frame[names]


def prefix_frame(base, scores, target):
    rank, _ = seed_stats(scores, target, LEGACY_SEEDS)
    cols = {SCORE[target]: rank}
    if target == "5STATE":
        cols["prob_unb"], _ = seed_stats(scores, target, LEGACY_SEEDS, raw=True)
    return base.assign(**cols)


def thin_books(books):
    # 每轨全量 OOF 只保留一张公共元数据，配对阶段只重用选单贡献和市场列。
    return {mode: book[["match_id", "mcat", "unit", "_pnl", "y_unb"]] for mode, book in books.items()}


def best_single(metrics):
    # 冻结事后参考顺序：准确性、稳定性、纯单位及实水。每个融合按同机会池选参考。
    def order(name):
        row = metrics[name]
        return (-row["unbeaten"], -row["win_rate"], row["unit_max_daily_drawdown"],
                row["max_losing_streak"], -row["units"], -row["water_pnl"], name)

    return min((name for name, row in metrics.items() if row["rows"]), key=order, default=None)


def ensembles(base, scores, books, metrics, lane, watch, n_boot, export_dir):
    result = {}
    for name, members in ENSEMBLES.items():
        missing = sorted(set(members) - scores.keys())
        if missing:
            result[name] = ev.blocked("缺融合输入 " + ", ".join(missing))
            continue
        cross = name == "ENS_CROSS_CAUSAL_Z"
        columns = [scores[m][SCORE[m.rsplit("_", 1)[1]]] for m in members]
        if cross:
            if "ready_at" not in base:
                result[name] = ev.blocked("缺少窗口成熟证据 ready_at")
                continue
            combined, warmup = cross_causal_z(base, *columns)
            score_col = "causal_z"
        else:
            combined, warmup = np.mean(columns, axis=0), []
            score_col = ("prob_unb" if name == "ENS_LGBM_XGB_UNB" else
                         "ev_unit" if name == "ENS_LGBM_XGB_5STATE_EV" else "pred_unit")
        f = base.assign(**{score_col: combined})
        if name == "ENS_LGBM_XGB_5STATE_EV":
            # 同一对五态模型亦有同量纲概率，可独立报告校准；EV 仍用于排名。
            f["prob_unb"] = (scores[members[0]].prob_unb + scores[members[1]].prob_unb) / 2.
        row, chosen = score_books(f, lane, score_col, watch, standardized=cross)
        row.update(members=list(members), weights=[1 / len(members)] * len(members),
                   rank_score=score_col, warmup_windows=warmup,
                   unscored_rows=int(f[score_col].isna().sum()))
        eligible = f.loc[f[score_col].notna()]
        ref_books = {m: books[m] for m in B1 if m in books}
        ref_metrics = {m: metrics[m]["selection"]["top25_water"] for m in ref_books}
        if cross and not eligible.empty:
            ref_books, ref_metrics = {}, {}
            for m in B1:
                if m not in scores:
                    continue
                col = SCORE[m.rsplit("_", 1)[1]]
                # 完整历史仍用于因果标尺，正式选单仅在融合已预热的相同机会中。
                single = base.assign(**{col: scores[m][col]})
                top, _ = top25(single.loc[eligible.index], col)
                causal, _ = causal_picks(single, lane, col, watch)
                ref_books[m] = {**top, **{k: v.loc[v.match_id.isin(eligible.match_id)] for k, v in causal.items()}}
                ref_metrics[m] = pick_metrics(top["top25_water"], sorted(eligible.season.unique()))
        ref = best_single(ref_metrics) if not eligible.empty else None
        row["best_single_reference"] = ref
        row["paired_vs_best_single"] = (paired_books(eligible, ref_books[ref], chosen, n_boot)
                                        if ref else ev.blocked("无共同机会内有选单的 B1 单模型"))
        row["status"] = "OK" if not eligible.empty else "BLOCKED"
        if eligible.empty:
            row["reason"] = "无已成熟历史可建立跨量纲标尺"
        if export_dir is not None:
            dest = export_dir / f"{lane}_{name}.parquet"
            # 首窗保留缺分和可用标记，消费者可按 score_available 过滤。
            f.drop(columns="_pnl").assign(ranking_score=f[score_col], score_available=f[score_col].notna(),
                                          ensemble_id=name).to_parquet(dest, index=False)
            row["oof_file"] = dest.name
        result[name] = row
    return result


def load_experiment(b3_dir, batch1_dir, six_dir, lane, name):
    target = name.rsplit("_", 1)[1] if name in (*B1, *B2, *B3) else "UNB"
    seeds = B1_SEEDS if name in B1 else LEGACY_SEEDS
    folder, exp = b3_dir, name
    if name in (B2[0], "W02_weight_market"):
        folder = batch1_dir
        exp = "M01_split_mcat" if name == B2[0] else name
    if name == "C1":
        # 独立六格有时只有键与标签，用同指纹冻结包补元数据；无包时可用
        # Batch 1 已富化的 C1，结果中保留实际读取的路径和回执指纹。
        path = find_oof(six_dir, f"{lane}_lightgbm_Full") or find_oof(six_dir, f"{lane}_C1")
        if path is not None:
            try:
                return read_oof(path, lane, name, target, seeds, data_dir=DEFAULT_PACK)
            except KeyError:
                if find_oof(batch1_dir, f"{lane}_C1") is None:
                    raise
        folder = batch1_dir
    return read_oof(find_oof(folder, f"{lane}_{exp}"), lane, exp, target, seeds)


def evaluate_track(lane, b3_dir, batch1_dir, six_dir, watch, n_boot, export_dir, progress):
    base = None
    scores, books, metrics = {}, {}, {}
    stability, audits = {}, {}
    for name in (*B1, *B2, *B3, "C1", "W02_weight_market"):
        start = perf_counter()
        target = name.rsplit("_", 1)[1] if name in (*B1, *B2, *B3) else "UNB"
        try:
            f, source = load_experiment(b3_dir, batch1_dir, six_dir, lane, name)
            # 统一到完整机会键。共享比对拒绝窗口或候选交集截取。
            if base is None:
                f = f.sort_values(KEY, kind="stable").reset_index(drop=True)
            else:
                f = aligned_scores(base, f)
            values = score_columns(f, target, B1_SEEDS if name in B1 else LEGACY_SEEDS)
            if base is None:
                base = f.drop(columns=[*values.columns, "raw_score"])
            metrics[name], chosen = score_books(f, lane, SCORE[target], watch)
            metrics[name].update(status="OK", target=target, rank_score=SCORE[target], source=source)
            books[name] = thin_books(chosen)
            scores[name] = values
            if name in B1:
                stability[name] = seed_prefixes(f, target, n_boot)
            if target == "5STATE":
                audits[name] = audit_states(f, n_boot)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            metrics[name] = ev.blocked(exc)
            scores.pop(name, None)
            books.pop(name, None)
            stability.pop(name, None)
            audits.pop(name, None)
        progress(lane, name, metrics[name]["status"], start)
    start = perf_counter()
    report = {"main": metrics, "seed_stability": stability, "five_state_audit": audits,
              "ensembles": {}, "b2_markets": {}, "b3_trends": [],
              "w02_consistency": ev.blocked("缺少 B3_03 或 W02")}
    if not scores:
        progress(lane, "专项对比", "BLOCKED", start)
        return report

    for name, values in scores.items():
        same_model = {B2[1]: B2[0], B2[2]: B2[0], B3[4]: B3[1], B3[5]: B3[3]}.get(name, B1[0])
        if name in B1[3:]:
            same_model = B1[3]
        refs = {"B1_01_lgbm_UNB": B1[0], "same_model_UNB": same_model, "C1": "C1"}
        cache = {}
        for label, ref in refs.items():
            if ref not in scores:
                cache[ref] = ev.blocked(f"缺少同轨基线 {ref}")
            if ref not in cache:
                cache[ref] = {"reference": ref, "selection": paired_books(base, books[ref], books[name], n_boot)}
                if "prob_unb" in values and "prob_unb" in scores[ref]:
                    cache[ref]["probability"] = probability_ci(base, scores[ref].prob_unb, values.prob_unb, n_boot)
            metrics[name].setdefault("paired", {})[label] = cache[ref]
    progress(lane, "主表配对", "OK", start, advance=False)

    uniform = {}
    for target, name in zip(("UNB", "UNIT", "5STATE"), B1):
        if name in scores:
            f = prefix_frame(base, scores[name], target)
            meta, chosen = score_books(f, lane, SCORE[target], watch)
            uniform[target] = (f, chosen, meta)
    for name, target, uniform_name in zip(B2, ("UNB", "UNIT", "5STATE"), B1):
        if name not in scores:
            report["b2_markets"][name] = metrics[name]
            continue
        f = base.assign(**dict(scores[name]))
        col = SCORE[target]
        ref = uniform.get(target)
        full = (base.assign(**dict(scores[uniform_name])), col) if uniform_name in scores else None
        row = market_evaluation(f, col, books[name], (ref[0], col) if ref else None, n_boot, full_reference=full)
        row["uniform_reference"] = {"experiment": uniform_name, "seed_counts": [2, 5]}
        if ref:
            row["uniform_pooled_breakdown"] = {mode: market_breakdown(p) for mode, p in ref[1].items()}
            row["paired_pooled_vs_uniform"] = paired_books(base, ref[1], books[name], n_boot)
            row["uniform_5_seed_pooled_breakdown"] = {
                mode: market_breakdown(p) for mode, p in books[uniform_name].items()}
            row["paired_pooled_vs_uniform_5_seeds"] = paired_books(base, books[uniform_name], books[name], n_boot)
        else:
            row["paired_pooled_vs_uniform"] = ev.blocked("缺少同目标 B1 双种子前缀")
        report["b2_markets"][name] = row

    report["b3_unavailable"] = [{"group": "market_key", "target": "UNIT", "alpha": alpha,
                                  "status": "NO_EXPERIMENT"} for alpha in (.25, 1.)]
    for name in (B1[0], B1[1], *B3):
        group, alpha = BALANCE.get(name, ("market_key", 0.))
        target = name.rsplit("_", 1)[1]
        row = {"experiment": name, "group": group, "alpha": alpha, "target": target}
        if name not in scores:
            row.update(metrics[name])
        else:
            # α=0 的趋势基线使用同样双种子。UNIT 只列实际有 OOF 的权重格。
            ref = uniform.get(target)
            meta, chosen = (ref[2], ref[1]) if alpha == 0. else (metrics[name], books[name])
            row.update(status="OK", seeds=list(LEGACY_SEEDS), prediction=meta["prediction"],
                       selection=meta["selection"],
                       market_share={mode: market_breakdown(p) for mode, p in chosen.items()})
            if alpha != 0. and ref:
                row["paired_vs_alpha_zero"] = paired_books(base, ref[1], chosen, n_boot)
                by_mode = {mode: market_breakdown(p) for mode, p in ref[1].items()}
                row["share_delta_vs_alpha_zero"] = {
                    mode: {m: part[m]["share"] - by_mode[mode][m]["share"]
                           if part[m]["share"] is not None and by_mode[mode][m]["share"] is not None else None
                           for m in MARKETS}
                    for mode, part in row["market_share"].items() if mode in by_mode}
        report["b3_trends"].append(row)
    if B3[2] in scores and "W02_weight_market" in scores:
        report["w02_consistency"] = w02_consistency(scores[B3[2]], scores["W02_weight_market"])
    progress(lane, "B2 / B3 专项", "OK", start, advance=False)
    report["ensembles"] = ensembles(base, scores, books, metrics, lane, watch, n_boot, export_dir)
    progress(lane, "专项对比", "OK", start)
    return report


def evaluate(b3_dir, batch1_dir, six_dir, tracks, n_boot, export_dir=None):
    watch = frozenset(ev.read_json(ev.ACTIVE)["watchlist_only_markets"])
    if not watch or not all(isinstance(name, str) and name.strip() for name in watch):
        raise ValueError("现役观察名单缺失")
    if n_boot < 1 or not tracks or len(tracks) != len(set(tracks)) or set(tracks) - set(ev.LANES):
        raise ValueError("重抽次数或轨道参数无效")
    total = len(tracks) * (len(B1) + len(B2) + len(B3) + 3)
    done, started = 0, perf_counter()
    print(f"[0/{total}] 开始评估 | 本步 0.0s | 预计剩余待首项完成", flush=True)

    def progress(lane, item, status, start, *, advance=True):
        nonlocal done
        done += advance
        now = perf_counter()
        eta = (now - started) * (total - done) / done
        print(f"[{done}/{total}] {lane} {item} {status} | 本步 {now - start:.1f}s | 预计剩余 {eta:.1f}s",
              flush=True)

    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
    return {"scope": ev.BOUNDARY, "n_boot": n_boot, "bootstrap_seed": 42,
            "top25": "共同有水/无水预算=min(ceil(候选比赛数/4), 可过水门比赛数)，每场最多 1 手",
            "causal": "仅因果已成熟历史；与无水门对照共享标尺、扣罚和其他产品门禁",
            "win_rate": "unit > 0 的比例，含半赢，分母含走盘",
            "water_pnl": "按 OOF 港水结算的总账，包含推算盘口；真实报价另列 observed_water_pnl",
            "risk": "销售日纯 Unit 回撤；逐注按开球、match_id 排序，半输计黑，走盘截断",
            "ci": "候选减参考；选单 CI 为每共同候选比赛贡献差，未出单贡献为 0，销售日成对重抽",
            "best_single": "同机会池的有水 Top25 按不败率、赢盘率、回撤、连黑、纯 Unit、实水依次比较；事后参考",
            "active_watchlist_sha256": ev.frozen.file_sha(ev.ACTIVE),
            "tracks": {lane: evaluate_track(lane, b3_dir, batch1_dir, six_dir, watch, n_boot, export_dir, progress)
                       for lane in tracks}}


def fmt(value):
    return "—" if value is None else f"{value:.4g}"


def table(lines, columns, rows):
    lines += ["", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines.extend("| " + " | ".join(str(v).replace("|", "/").replace("\n", " ") for v in row) + " |" for row in rows)


def summary_cell(row):
    if "rows" not in row:
        return row.get("status", "—")
    return " / ".join(fmt(row.get(k)) for k in ("rows", "units", "unit_per_pick", "unbeaten", "win_rate",
                                               "water_pnl", "unit_max_daily_drawdown", "max_losing_streak"))


def prediction_cell(row):
    return " / ".join(fmt(row.get(k)) for k in ("log_loss", "brier", "auc", "rank_ic_unit"))


def ci_cell(row):
    data = row.get("delta_per_common_fixture", {})
    if not data:
        return row.get("status", "—")
    return " / ".join(f"[{fmt(data[k]['ci_low'])}, {fmt(data[k]['ci_high'])}]" for k in ("units", "water_pnl"))


def season_cell(row):
    return ", ".join(f"{k} {fmt(v)}" for k, v in row.get("season_units", {}).items()) or "—"


def md_report(report):
    lines = ["# M3 Batch 3 统一评估", "", report["scope"], "",
             *[f"- {report[key]}" for key in ("top25", "causal", "win_rate", "water_pnl", "risk", "ci", "best_single")],
             f"- Bootstrap 重抽 {report['n_boot']} 次，随机种子 {report['bootstrap_seed']}。",
             "- 每个选单格依次显示手数、累计纯 Unit、每手纯 Unit、不败率、赢盘率、实水收益、回撤、连黑。",
             "- 每个预测格依次显示 LogLoss、Brier、AUC、Rank IC。区间格依次显示纯 Unit、实水贡献差的 95% CI。"]
    for lane, track in report["tracks"].items():
        lines += ["", f"## {lane}", "", "### B1.1 / B2 / B3 主比较"]
        rows, ci_rows = [], []
        for name, row in track["main"].items():
            if row["status"] != "OK":
                rows.append([name, row["reason"], *["—"] * 4])
                continue
            rows.append([name, prediction_cell(row["prediction"]),
                         *[summary_cell(row["selection"][mode]) for mode in (*TOP_MODES, *CAUSAL_MODES)]])
            for label, info in row["paired"].items():
                ci_rows.append([name, label, info.get("reference", info.get("reason", "—")),
                                *[ci_cell(info.get("selection", {}).get(mode, {}))
                                  for mode in (*TOP_MODES, *CAUSAL_MODES)]])
        table(lines, ["实验", "预测", "Top25", "Top25 ≥0.76", "因果", "因果无水门"], rows)
        table(lines, ["实验", "基线类型", "实际基线", "Top25", "Top25 ≥0.76", "因果", "因果无水门"], ci_rows)
        table(lines, ["实验", "Top25 分季纯 Unit", "Top25 ≥0.76", "因果", "因果无水门"],
              ([name, *[season_cell(row["selection"][mode]) for mode in (*TOP_MODES, *CAUSAL_MODES)]]
               for name, row in track["main"].items() if row["status"] == "OK"))

        lines += ["", "### B1.2 多种子稳定性"]
        rows = []
        for name, row in track["seed_stability"].items():
            for n, prefix in row["prefixes"].items():
                for mode, top in prefix["top25"].items():
                    rows.append([name, n, mode, fmt(prefix["spearman"]), fmt(prefix["pearson"]),
                                 fmt(prefix["mean_seed_std"]), fmt(prefix["mean_rank_score_seed_std"]),
                                 fmt(top["jaccard"]), fmt(top["overlap"]), summary_cell(top),
                                 fmt(top["worst_season_units"]),
                                 ci_cell(row["paired_5_minus_prefix"].get(n, {}).get(mode, {}))])
        table(lines, ["实验", "种子数", "选单", "Spearman", "Pearson", "原分标准差均值", "排名分标准差均值",
                      "Jaccard", "Overlap", "Top25", "最差季纯 Unit", "五种子减该前缀 CI"], rows)

        lines += ["", "### B1.3 五态盘口审计"]
        rows, masked = [], []
        for name, row in track["five_state_audit"].items():
            for group, band in row["by_line"].items():
                rows.append([name, row["nonnegative"], fmt(row["max_row_sum_error"]), group, band["rows"],
                             *[fmt(band[k]) for k in ("mean", "p95", "max", "share_gt_0_01")]])
            for mode, comp in row["masked_comparison"].items():
                masked.append([name, mode, row["excluded_fixtures"], summary_cell(comp["original"]),
                               summary_cell(comp["masked"]), ci_cell(comp["paired"])])
        table(lines, ["实验", "非负", "最大行和偏差", "盘口", "样本", "均值", "P95", "最大", "超过 0.01 占比"], rows)
        table(lines, ["实验", "选单", "无合法质量剔除场数", "原始 EV", "掩码 EV", "CI"], masked)

        lines += ["", "### B1.4 零重训融合"]
        rows, ci_rows = [], []
        for name, row in track["ensembles"].items():
            if row["status"] != "OK":
                rows.append([name, row["reason"], *["—"] * 6])
                continue
            rows.append([name, ", ".join(row["members"]), row["unscored_rows"], prediction_cell(row["prediction"]),
                         *[summary_cell(row["selection"][mode]) for mode in (*TOP_MODES, *CAUSAL_MODES)]])
            ci_rows.append([name, row["best_single_reference"] or "—",
                            *[ci_cell(row["paired_vs_best_single"].get(mode, {}))
                              for mode in (*TOP_MODES, *CAUSAL_MODES)]])
        table(lines, ["融合", "成员", "缺分行", "预测", "Top25", "Top25 ≥0.76", "因果", "因果无水门"], rows)
        table(lines, ["融合", "最优单模型参考", "Top25 CI", "Top25 ≥0.76 CI", "因果 CI", "因果无水门 CI"], ci_rows)

        lines += ["", "### B2 分市场独立重选与全池拆账"]
        rows, pooled = [], []
        for name, row in track["b2_markets"].items():
            for market, part in row.get("independent_reselection", {}).items():
                for mode in TOP_MODES:
                    for count, key in ((2, "uniform_model"), (5, "uniform_model_5_seeds")):
                        ref = part.get(key, {})
                        rows.append([name, market, mode, count, prediction_cell(part["prediction"]),
                                     prediction_cell(ref.get("prediction", {})), summary_cell(part["selection"][mode]),
                                     summary_cell(ref.get("selection", {}).get(mode, {})),
                                     ci_cell(ref.get("paired", {}).get(mode, {}))])
            for label, entry in (("专业化", "pooled_selection_breakdown"), ("统一双种子", "uniform_pooled_breakdown"),
                                 ("统一五种子", "uniform_5_seed_pooled_breakdown")):
                for mode, split in row.get(entry, {}).items():
                    pooled.append([name, label, mode, *[f"{fmt(split[m]['share'])} / {fmt(split[m]['units'])}" for m in MARKETS]])
        table(lines, ["实验", "市场", "选单", "统一模型种子数", "专业模型预测", "统一模型预测",
                      "专业模型", "统一模型", "CI"], rows)
        table(lines, ["实验", "模型", "全池选单", *[m + " 占比 / 纯 Unit" for m in MARKETS]], pooled)

        lines += ["", "### B3 市场权重趋势"]
        if track.get("b3_unavailable"):
            lines += ["", "UNIT 的 market_key α=0.25 和 α=1.00 在本批次没有对应 OOF。"]
        rows = []
        for row in track["b3_trends"]:
            for mode, split in row.get("market_share", {}).items():
                change = row.get("share_delta_vs_alpha_zero", {}).get(mode, {})
                rows.append([row["experiment"], row["group"], row["alpha"], row["target"], mode,
                             prediction_cell(row["prediction"]), summary_cell(row["selection"][mode]),
                             *[f"{fmt(split[m]['share'])} / {fmt(change.get(m))}" for m in MARKETS],
                             ci_cell(row.get("paired_vs_alpha_zero", {}).get(mode, {}))])
        table(lines, ["实验", "权重组", "α", "目标", "选单", "预测", "选单指标",
                      *[m + " 占比 / 增减" for m in MARKETS], "较 α=0 CI"], rows)
        w02 = track["w02_consistency"]
        details = w02.get("reason") or (f"差异行 {w02['different_rows']}/{w02['rows']}，逐列最大绝对偏差 "
                                        + ", ".join(f"{k}={fmt(v)}" for k, v in w02["max_abs_error"].items()))
        lines += ["", f"B3_03 与 W02 核对结果为 {w02['status']}。{details}。"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b3-dir", type=Path, default=DEFAULT_B3)
    parser.add_argument("--batch1-dir", type=Path, default=DEFAULT_BATCH1)
    parser.add_argument("--six-cell-dir", type=Path, default=DEFAULT_SIX)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_B3.parent.parent / "eval_out")
    parser.add_argument("--tracks", nargs="+", choices=ev.LANES, default=list(ev.LANES))
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--save-ensemble-oof", action="store_true")
    args = parser.parse_args(argv)
    inputs = [p.resolve() for p in (args.b3_dir, args.batch1_dir, args.six_cell_dir)]
    dest = args.out_dir.resolve()
    report = evaluate(*inputs, args.tracks, args.n_boot, dest if args.save_ensemble_oof else None)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "eval_m3_batch3_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8-sig")
    (dest / "eval_m3_batch3_report.md").write_text(md_report(report), encoding="utf-8")
    return int(any(row["status"] != "OK" for track in report["tracks"].values() for row in track["main"].values()))


if __name__ == "__main__":
    raise SystemExit(main())

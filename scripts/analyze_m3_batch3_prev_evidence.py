"""M3 Batch 3 A03/A04/A05：只读冻结底表与历史 OOF，补齐上轮证据。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from infrastructure.eval_protocol import binary_log_loss_rows
from products.settlement import settlement_pnl
from scripts import analyze_m3_batch3_water_audit as water
from scripts import analyze_m3_zero_retrain_b2 as b2
from scripts import eval_m3_batch_contract as ev
from scripts import eval_m3_history_memory as history

ART = ROOT / "artifacts"
LENGTHS = dict(zip(("36M", "48M", "60M", "72M", "All"),
                   (history.hist.B2, "H48_GC16_CommonFeat_48M", "H60_GC16_CommonFeat_60M",
                    "H72_GC16_CommonFeat_72M", "HALL_GC16_CommonFeat_All")))
TARGETS = ("UNB", "UNIT", "5STATE")
MCATS = ("goal", "corner", "card")
LINE_TYPES = ("integer", "half", "quarter", "other")
SKEW_EDGES = (-np.inf, -.05, -.02, 0., .02, .05, np.inf)
SKEW_BINS = ("<−0.05", "[−0.05,−0.02)", "[−0.02,0)", "[0,0.02)", "[0.02,0.05)", "≥0.05")
WATER_FLOOR = .76
KEY = water.KEY
FOLD_KEY = ("track", "exp_id", "target", "window_id")
FOLD_FIELDS = ("requested_hist_months", "actual_hist_months", "train_min_kickoff", "train_max_ready",
               "train_rows", "valid_rows", "train_row_ids_hash", "valid_row_ids_hash")


def load_folds(folder):
    # Batch 2 下载包只含 JSON；Batch 3 导出同时保留 CSV 和 JSON。
    csv = folder / "fold_ledger.csv"
    rows = (pd.read_csv(csv, encoding="utf-8-sig", float_precision="round_trip").to_dict("records")
            if csv.is_file() else ev.read_json(folder / "fold_ledger.json"))
    indexed = {tuple(row[k] for k in FOLD_KEY): water.json_ready(row) for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"{folder}: 重复折账键")
    return indexed


def effective_windows(before, after):
    # 同数据指纹下训练行指纹能区分同样本数、同首尾时间但成员变化的折。
    for row in (*before, *after):
        if not row["train_row_ids_hash"] or not row["valid_row_ids_hash"]:
            raise ValueError("缺少训练或验证成员指纹")
    return history.changed_windows(before, after)


def loss_rows(rows, col):
    if col == "unb_log_loss":
        # 原分支按标签真值选择损失项，保留其布尔转换。
        return binary_log_loss_rows(rows.prob_unb.to_numpy(dtype=float), rows.y_unb.to_numpy(dtype=bool))
    cls = np.searchsorted(ev.STATES, rows.unit)
    p = rows[ev.MASS].to_numpy()[np.arange(len(rows)), cls]
    return -np.log(np.clip(p, 1e-15, 1))


def daily_rank_ic(rows):
    # 销售日内计算 Spearman，再对有效日期等权；日期重抽时整块秩保持不变。
    ranks = rows.groupby("sales_day", sort=True)[["_rank_score", "unit"]].rank()
    day = rows.sales_day
    centered = ranks - ranks.groupby(day).transform("mean")
    cross = centered._rank_score.mul(centered.unit).groupby(day).sum()
    squares = centered.pow(2).groupby(day).sum()
    scale = np.sqrt(squares._rank_score * squares.unit)
    return cross.div(scale.where(scale.gt(0)))


def bootstrap(day, before, after, n_boot):
    return ev.paired_block_bootstrap(day, before, after, n_resamples=n_boot, seed=42)


def pick_ci(pool, before, after, n_boot):
    days = pd.Index(sorted(pool.sales_day.unique()), name="sales_day")
    if days.empty:
        return {}
    # 同一抽样日数下，按日汇总再乘日数，得到总纯 Unit / 总实水的差及区间。
    daily = [r.groupby("sales_day")[["unit", "_pnl"]].sum().reindex(days, fill_value=0)
             for r in (before, after)]
    return {label: bootstrap(days, daily[0][col] * len(days), daily[1][col] * len(days), n_boot)
            for col, label in (("unit", "units"), ("_pnl", "water_pnl"))}


def prediction_pair(before, after, n_boot, *, auc=False):
    result = {"before": {}, "after": {}, "paired_ci": {}}
    for rows, side in ((before, "before"), (after, "after")):
        result[side]["pooled_rank_ic_unit"] = ev.rank_ic(rows._rank_score, rows.unit)
        if auc:
            result[side]["auc_unb"] = (roc_auc_score(rows.y_unb, rows.prob_unb)
                                       if rows.y_unb.nunique() > 1 else None)
    a, b = daily_rank_ic(before).align(daily_rank_ic(after))
    valid = a.notna() & b.notna()
    for series, side in ((a, "before"), (b, "after")):
        result[side]["mean_daily_rank_ic_unit"] = series[valid].mean() if valid.any() else None
    result["paired_rank_ic_days"] = int(valid.sum())
    if valid.any():
        result["paired_ci"]["mean_daily_rank_ic_unit"] = bootstrap(a.index[valid], a[valid], b[valid], n_boot)
    for label, needed in (("unb_log_loss", ["prob_unb"]), ("multiclass_log_loss", ev.MASS)):
        losses = [loss_rows(rows, label) if all(c in rows for c in needed) else None
                  for rows in (before, after)]
        for values, side in zip(losses, ("before", "after")):
            result[side][label] = float(values.mean()) if values is not None else None
        if all(values is not None for values in losses):
            result["paired_ci"][label] = bootstrap(before.sales_day, *losses, n_boot)
    return result


def history_view(before, after, windows, n_boot):
    if not windows:
        return {"status": "NO_DIFFERENT_TRAINING_WINDOWS", "windows": []}
    a, b = (x.loc[x.window_id.isin(windows)] for x in (before, after))
    ta, tb = (ev.picks(x, "_rank_score") for x in (a, b))
    return {"status": "OK", "windows": windows, "candidates": len(a),
            "prediction": prediction_pair(a, b, n_boot),
            "top25": {"before": ev.ledger(ta), "after": ev.ledger(tb), "sales_days": a.sales_day.nunique(),
                      "paired_ci": pick_ci(a, ta, tb, n_boot)}}


def history_reports(hist_dir, a03_dir, cfg, n_boot, tick):
    folders = (hist_dir, a03_dir) if a03_dir.is_dir() else (hist_dir,)
    scopes = {folder: ev.read_json(folder / "scope.json") for folder in folders}
    scope = scopes[hist_dir]
    if scope["config"] != ev.frozen.semantic(cfg) or any(
            (s["config"], s["manifest"], s["smoke_windows"], s["allow_floor_proxy"]) !=
            (scope["config"], scope["manifest"], 0, scope["allow_floor_proxy"]) for s in scopes.values()):
        raise ValueError("历史 OOF 配置、底包、完整窗口或成熟口径不同")
    folds = {folder: load_folds(folder) for folder in folders}
    tracks = {}
    for lane in ev.LANES:
        frames, ledgers, cells, identities = {}, {}, {}, set()
        for folder in folders:
            for path in sorted(folder.glob(f"{lane}_*.parquet")):
                receipt = ev.read_json(path.with_suffix(".receipt.json"))
                exp, target = receipt["exp_id"], receipt["target"]
                key = (exp, target)
                cell = f"{exp}/{target}"
                if key in cells or receipt["track"] != lane or path.stem != f"{lane}_{exp}_{target}":
                    raise ValueError(f"历史 OOF 重复或身份不符: {path}")
                rows = history.load(folder, receipt, scopes[folder])
                identities.add((receipt["data_sha256"], receipt["clock"]))
                actual = [folds[folder][(lane, exp, target, w)] for w in sorted(rows.window_id.unique())]
                for fold, signed in zip(actual, sorted(receipt["folds"], key=lambda f: f["window_id"])):
                    if any(fold[c] != signed[c] for c in FOLD_FIELDS):
                        raise ValueError(f"折账与签名回执不符: {path} / {fold['window_id']}")
                rows["_rank_score"] = b2.five_state_scores(rows)[0] if target == "5STATE" else rows.raw_score
                cells[key] = {"cell": cell, "source": str(path), "oof_sha256": receipt["oof_sha256"],
                              "native": ev.native_metrics(rows, target),
                              "top25": ev.ledger(ev.picks(rows, "_rank_score"))}
                if exp in LENGTHS.values():
                    # 只保留对齐与配对所需字段，避免同时驻留多份宽 OOF。
                    cols = ["window_id", *ev.KEY, "kickoff_utc", "season", "sales_day", "unit", "hk_odds",
                            "y_unb", "mcat", "_pnl", "_rank_score", "market_key", "side_tag"]
                    frames[key] = rows[cols + [c for c in ("prob_unb", *ev.MASS) if c in rows]]
                    cutoffs = rows.groupby("window_id").window_cutoff_utc.first()
                    ledgers[key] = [{"window_id": f["window_id"], **{c: f[c] for c in FOLD_FIELDS},
                                     "window_cutoff_utc": cutoffs[f["window_id"]]} for f in actual]
        if len(identities) != 1:
            raise ValueError(f"{lane}: 历史 OOF 缺失或底表/时钟身份不同")
        out = {"cells": list(cells.values()), "training_spans": {}, "adjacent": {}, "target_matrix": {}}
        for length, exp in LENGTHS.items():
            out["training_spans"][length] = {t: ledgers[(exp, t)] for t in TARGETS if (exp, t) in ledgers}
        for shorter, longer in zip(LENGTHS, list(LENGTHS)[1:]):
            block = out["adjacent"][f"{shorter}→{longer}"] = {}
            for target in TARGETS:
                left, right = (LENGTHS[shorter], target), (LENGTHS[longer], target)
                if left not in frames or right not in frames:
                    block[target] = ev.blocked("缺少相邻历史长度的 OOF 或折账")
                    continue
                a, b = ev._aligned(frames[left], frames[right])
                changed = effective_windows(ledgers[left], ledgers[right])
                block[target] = {"all": history_view(a, b, sorted(a.window_id.unique()), n_boot),
                                 "effective": history_view(a, b, changed, n_boot)}
        for unit_len, unit_exp in LENGTHS.items():
            matrix_row = out["target_matrix"][unit_len] = {}
            for state_len, state_exp in LENGTHS.items():
                left, right = (unit_exp, "UNIT"), (state_exp, "5STATE")
                if left not in frames or right not in frames:
                    matrix_row[state_len] = ev.blocked("缺少 UNIT 或 5STATE OOF")
                    continue
                a, b = ev._aligned(frames[left], frames[right])
                matrix_row[state_len] = history_view(a, b, sorted(a.window_id.unique()), n_boot)
        tracks[lane] = out
        tick(f"A03 {lane}")
    return tracks


def load_night(args, lane, cfg):
    names = ("C1", "T02_UNIT", "T03_5STATE", "F6_referee_cards", "F8_live_lineup")
    frames, sources = {}, {}
    for exp in names:
        if exp == "F8_live_lineup" and lane == "big5_early":
            continue
        candidates = sorted(args.batch1_dir.rglob(f"{lane}_{exp}.receipt.json"))
        if exp.startswith("F"):
            alias = exp.replace("F", "F0", 1)
            candidates += sorted(args.batch1_dir.rglob(f"{lane}_{alias}.receipt.json"))
        if exp == "C1" and not candidates:
            candidates = sorted(args.six_cell_dir.rglob(f"{lane}_lightgbm_Full.receipt.json"))
        if len(candidates) != 1:
            raise ValueError(f"{lane}/{exp}: 预期唯一回执，找到 {len(candidates)} 份")
        (path,) = candidates
        rows, ident, _ = ev.load_cell(path, lane, exp, cfg, args.dev_dir)
        if ident.get("verify_sha256") is not True or ident.get("smoke_windows") != 0:
            raise ValueError(f"{path}: 需要已验证的全窗 OOF")
        if exp == "C1":
            scope = ev._scope(ident)
            rows = rows.sort_values(["window_id", *ev.KEY]).reset_index(drop=True)
        else:
            if ev._scope(ident) != scope:
                raise ValueError(f"{path}: 夜间 OOF 与 C1 的输入范围不同")
            base, rows = ev._aligned(frames["C1"], rows)
            for col in ("decision_at", "ready_at", "season_round", "market_name"):
                if not base[col].eq(rows[col]).all():
                    raise ValueError(f"{path}: 同键 {col} 不同")
        frames[exp] = rows
        sources[exp] = {"receipt": str(path), "oof_sha256": ev.read_json(path)["oof_sha256"]}
    return frames, sources, scope


def selection_diff(before, after):
    ai, bi = (water.key_index(r) for r in (before, after))
    keep_a, keep_b = ai.isin(bi), bi.isin(ai)
    shared_a = before.loc[keep_a].set_index(KEY).sort_index()
    shared_b = after.loc[keep_b].set_index(KEY).sort_index()
    if not shared_a[["mcat", "unit", "_pnl"]].equals(shared_b[["mcat", "unit", "_pnl"]]):
        raise ValueError("同键选单结算冲突")
    only_a, only_b = before.loc[~keep_a], after.loc[~keep_b]
    common = len(shared_a)
    detail_cols = [*KEY, "sales_day", "mcat", "hk_odds", "unit", "_pnl"]
    parts = {"common": before.loc[keep_a], "only_baseline": only_a, "only_ablation": only_b}
    summaries = {name: {**ev.ledger(r), "by_mcat": {cat: ev.ledger(r.loc[r.mcat.eq(cat)]) for cat in MCATS}}
                 for name, r in parts.items()}
    for name, r in (("only_baseline", only_a), ("only_ablation", only_b)):
        summaries[name]["picks"] = r[detail_cols].to_dict("records")
    return {"baseline": ev.ledger(before), "ablation": ev.ledger(after), **summaries,
            "overlap_rate": water.ratio(common, len(before) + len(after) - common),
            "baseline_retained_rate": water.ratio(common, len(before)),
            "delta_units": float(only_b.unit.sum() - only_a.unit.sum()),
            "delta_water_pnl": float(only_b._pnl.sum() - only_a._pnl.sum())}


def ablation_report(frames, lane, watch, n_boot):
    base = frames["C1"]
    out = {}
    for exp, candidate in frames.items():
        if not exp.startswith("F"):
            continue
        a, b = (r.assign(_rank_score=r.prob_unb) for r in (base, candidate))
        official, usable = [], []
        for r in (a, b):
            z, warmup = ev.standardized_scores(r, "UNB")
            mask = z.notna().groupby(r.match_id).transform("all")
            usable.append(mask)
            official.append(b2.selections(r, lane, z, watch, WATER_FLOOR)[1])
        official_a, official_b = official
        matched = water.equal_count(official_a, official_b, "score_policy")
        scopes = {"top25": (ev.picks(a), ev.picks(b)),
                  "equal_product": matched, "natural_causal": (official_a, official_b)}
        out[exp] = {"all_pool": {"rows": len(a), **prediction_pair(a, b, n_boot, auc=True)},
                    "warmup_windows": warmup, "selections": {}}
        for mode, (before, after) in scopes.items():
            # 产品口径保留任一侧可评估销售日，未推荐的日贡献为零。
            pool = a if mode == "top25" else a.loc[usable[0] | usable[1]]
            out[exp]["selections"][mode] = {**selection_diff(before, after), "sales_days": pool.sales_day.nunique(),
                                             "paired_ci": pick_ci(pool, before, after, n_boot)}
    if lane == "big5_early":
        out["F8_live_lineup"] = {"status": "NOT_APPLICABLE", "reason": "F8 仅在 Live 轨消融"}
    return out


def settlement_rates(rows):
    if not rows.unit.isin(ev.STATES).all():
        raise ValueError("非法五态结算")
    return {label: water.ratio(int(rows.unit.eq(state).sum()), len(rows)) for state, label in water.STATES.items()}


def skew_bins(values):
    # 保留缺失水位倾斜，避免将其归入中性区间。
    valid = np.isfinite(values)
    bins = pd.cut(values.where(valid), SKEW_EDGES, labels=SKEW_BINS, right=False)
    return bins.cat.add_categories(["missing"]).fillna("missing")


def mechanism_rows(rows, pool):
    def summary(part, denom):
        valid = part.mkt_water_skew[np.isfinite(part.mkt_water_skew)]
        return {**ev.ledger(part), "share": water.ratio(len(part), len(rows)),
                "pool_share": water.ratio(len(denom), len(pool)),
                "selection_rate": water.ratio(len(part), len(denom)),
                "mean_hk": part.hk_odds.mean(), "unit_per_pick": part.unit.mean(),
                "settlement_rates": settlement_rates(part),
                "skew_missing": len(part) - len(valid), "mean_skew": valid.mean(),
                "skew_quantiles": {str(k): v for k, v in valid.quantile([.1, .5, .9]).items()}}
    return {"total": summary(rows, pool), **{
        dim: {k: summary(rows.loc[rows[dim].eq(k)], pool.loc[pool[dim].eq(k)]) for k in bins}
        for dim, bins in (("line_type", LINE_TYPES), ("skew_bin", (*SKEW_BINS, "missing")))},
        "skew_by_line_type": {line: {k: summary(
            rows.loc[rows.line_type.eq(line) & rows.skew_bin.eq(k)],
            pool.loc[pool.line_type.eq(line) & pool.skew_bin.eq(k)])
            for k in (*SKEW_BINS, "missing")} for line in LINE_TYPES}}


def line_report(frames, lane, dev_dir, cfg):
    track = cfg["tracks"][lane]
    path = dev_dir / track["data_file"]
    if ev.frozen.file_sha(path) != track["data_sha256"]:
        raise ValueError(f"{path}: Dev 数据指纹不符")
    check = ["season", "unit", "hk_odds", "mcat", "price_origin"]
    early = ["opening_covered"] if track["filter_opening_covered"] else []
    dev = pd.read_parquet(path, columns=[*KEY, *check, "mkt_water_skew", *early])
    if early:
        dev = dev.loc[dev.opening_covered.eq(True)]
    if dev.match_id.dtype != np.dtype("int64") or dev[KEY].isna().any().any() or dev.duplicated(KEY).any():
        raise ValueError("Dev 候选键无效、重复或比赛 ID 不是 int64")
    if dev.season.isna().any() or dev.season.ge("2026-27").any():
        raise ValueError("Dev 底包含未知赛季或封存压测季")
    if not np.isfinite(dev.hk_odds).all() or not dev.hk_odds.gt(0).all():
        raise ValueError("Dev 底包含无效水位")
    dev = dev.assign(line_type=b2.line_bins(dev.line), skew_bin=skew_bins(dev.mkt_water_skew),
                     y_unb=dev.unit.ge(0), _pnl=settlement_pnl(dev.unit, dev.hk_odds))
    base = frames["C1"]
    cols = ["mkt_water_skew", "line_type", "skew_bin"]
    pool = base.merge(dev[[*KEY, *check, *cols]], on=KEY, how="left", validate="one_to_one",
                      indicator=True, suffixes=("", "_dev"), sort=False)
    if not pool._merge.eq("both").all() or any(not pool[c].eq(pool[c + "_dev"]).all() for c in check):
        raise ValueError("Dev 与 OOF 盘口、标注或水位证据不一致")
    # 共同预算按整池场次数冻结；过水门的场次不足时保留实际覆盖。
    budget = (pool.match_id.nunique() + 3) // 4
    scores = {"C1": base.prob_unb, "T02_UNIT": frames["T02_UNIT"].pred_unit,
              "T03_EV_unit": b2.five_state_scores(frames["T03_5STATE"])[0]}
    out = {"dev_data_sha256": track["data_sha256"], "frozen_dev": mechanism_rows(dev, dev),
           "oof_pool": mechanism_rows(pool, pool), "budget": budget, "models": {}}
    for model, score in scores.items():
        ranked = water.rank_rows(pool.assign(_rank_score=score), "_rank_score")
        views = {"without_water_gate": ranked, "with_water_gate": ranked.loc[ranked.hk_odds.ge(WATER_FLOOR)]}
        out["models"][model] = {view: mechanism_rows(r.drop_duplicates("match_id").head(budget), pool)
                                for view, r in views.items()}
    return out


def ci_text(ci):
    if ci is None:
        return "—"
    return f"{ci['difference_mean']:.5g} [{ci['ci_low']:.5g}, {ci['ci_high']:.5g}]"


def history_md(tracks):
    lines = []
    for lane, track in tracks.items():
        lines.extend([f"## {lane}", "", "### 相邻长度", ""])
        rows = []
        for pair, targets in track["adjacent"].items():
            for target, views in targets.items():
                if "status" in views:
                    rows.append([pair, target, views["status"], *["—"] * 6])
                    continue
                for label, view in views.items():
                    if view["status"] != "OK":
                        rows.append([pair, target, label, 0, *["—"] * 5])
                        continue
                    p = view["prediction"]["paired_ci"]
                    t = view["top25"]["paired_ci"]
                    rows.append([pair, target, label, len(view["windows"]),
                                 *[ci_text(p.get(m)) for m in ("unb_log_loss", "multiclass_log_loss",
                                                               "mean_daily_rank_ic_unit")],
                                 ci_text(t["units"]), ci_text(t["water_pnl"])])
        lines += water.table(["长度", "目标", "范围", "窗", "不败 LogLoss Δ", "五态 LogLoss Δ",
                              "日均 Rank IC Δ", "Top25 纯 Unit Δ", "Top25 实水 Δ"], rows)
        lines.extend(["### UNIT × 5STATE 历史长度矩阵", "", "单元格为 5STATE 减 UNIT 的 Top25 纯 Unit / 实水。", ""])
        rows = []
        for length, states in track["target_matrix"].items():
            rows.append([length, *[
                " / ".join(ci_text(view["top25"]["paired_ci"][k]) for k in ("units", "water_pnl"))
                if view["status"] == "OK" else view["status"] for view in states.values()]])
        lines += water.table(["UNIT \\ 5STATE", *LENGTHS], rows)
        lines.extend(["### 逐窗训练跨度", ""])
        rows = []
        for length, targets in track["training_spans"].items():
            # 同长度、同窗且训练证据完全一致的目标只在 Markdown 合并显示。
            joined = {}
            for target, folds in targets.items():
                for fold in folds:
                    key = tuple(fold[k] for k in ("window_id", "actual_hist_months", "train_min_kickoff",
                                                  "train_max_ready", "train_rows", "train_row_ids_hash"))
                    joined.setdefault(key, []).append(target)
            rows.extend([length, "/".join(targets), window, water.fmt(months, ".2f"), start, end, count]
                        for (window, months, start, end, count, _), targets in joined.items())
        lines += water.table(["长度", "目标", "窗", "实际月数", "最早开球", "最新成熟", "成熟样本"], rows)
    return lines


def ablation_md(tracks):
    lines = []
    for lane, track in tracks.items():
        lines.extend([f"## {lane}", ""])
        for exp, item in track["comparisons"].items():
            lines.extend([f"### {exp}", ""])
            if "status" in item:
                lines.extend([item["reason"], ""])
                continue
            pred = item["all_pool"]
            lines += water.table(["全池指标", "基线", "消融", "配对差及 95% CI"], [
                [label, water.fmt(pred["before"][k]), water.fmt(pred["after"][k]), ci_text(pred["paired_ci"].get(k))]
                for label, k in (("不败 LogLoss", "unb_log_loss"), ("不败 AUC", "auc_unb"),
                                 ("全池 Rank IC", "pooled_rank_ic_unit"), ("日均 Rank IC", "mean_daily_rank_ic_unit"))])
            lines += water.table(["选单", "基线", "消融", "重合", "Jaccard", "仅基线", "仅消融",
                                  "纯 Unit Δ", "实水 Δ"], [
                [mode, s["baseline"]["rows"], s["ablation"]["rows"], s["common"]["rows"],
                 water.fmt(s["overlap_rate"], ".2%"), s["only_baseline"]["rows"], s["only_ablation"]["rows"],
                 ci_text(s["paired_ci"].get("units")), ci_text(s["paired_ci"].get("water_pnl"))]
                for mode, s in item["selections"].items()])
            lines += water.table(["选单", "归属", "市场", "单数", "纯 Unit", "实水"], [
                [mode, label, cat, r["rows"], water.fmt(r["units"]), water.fmt(r["water_pnl"])]
                for mode, s in item["selections"].items() for label in ("only_baseline", "only_ablation")
                for cat, r in {"all": s[label], **s[label]["by_mcat"]}.items()])
    return lines


def line_md(tracks):
    lines = []
    for lane, track in tracks.items():
        lines.extend([f"## {lane}", ""])
        lines += water.table(["池", "盘口", "样本", "占比", "全输", "输半", "走水", "赢半", "全赢",
                              "均水", "Skew P10 / P50 / P90"], [
            [label, line, r["rows"], water.fmt(r["share"], ".2%"),
             *[water.fmt(v, ".2%") for v in r["settlement_rates"].values()], water.fmt(r["mean_hk"]),
             " / ".join(water.fmt(v) for v in r["skew_quantiles"].values())]
            for label in ("frozen_dev", "oof_pool") for line, r in track[label]["line_type"].items()])
        lines += water.table(["Top25 模型", "水门", "切面", "分组", "单数", "选单占比", "机会占比",
                              "纯 Unit", "实水"], [
            [water.LABELS[model], view, dim, label, r["rows"], water.fmt(r["share"], ".2%"),
             water.fmt(r["pool_share"], ".2%"), water.fmt(r["units"]), water.fmt(r["water_pnl"])]
            for model, views in track["models"].items() for view, section in views.items()
            for dim in ("total", "line_type", "skew_bin")
            for label, r in ({"all": section[dim]} if dim == "total" else section[dim]).items()])
    return lines


def write_report(out, name, report, markdown):
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{name}.json").open("w", encoding="utf-8-sig") as f:
        json.dump(water.json_ready(report), f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    (out / f"{name}.md").write_text("\n".join([f"# {report['title']}", "", *report["notes"], "",
                                               *markdown]) + "\n", encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = {
        "hist-dir": ART / "m3_history_memory_v1/kaggle_full_run/m3_hist_full",
        "a03-72m-dir": ART / "m3_batch3_v1/kaggle_run/m3_batch3_a03_72m",
        "batch1-dir": ART / "m3_night_batch_v1", "six-cell-dir": ART / "m3_six_cell_v1",
        "dev-dir": water.DEV, "out-dir": ART / "m3_batch3_prev_evidence",
    }
    for name, default in defaults.items():
        parser.add_argument(f"--{name}", type=Path, default=default)
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    if args.n_boot < 1:
        parser.error("--n-boot 须为正整数")
    cfg = ev.frozen.load_config(ev.CONFIG)
    watch = ev.read_json(ev.ACTIVE)["watchlist_only_markets"]
    if not isinstance(watch, list) or not watch:
        raise ValueError("缺少冻结观察名单")
    step = 0
    start = last = perf_counter()

    def tick(label):
        nonlocal last, step
        step += 1
        now = perf_counter()
        remaining = (now - start) / step * (6 - step)
        print(f"[{step}/6] {label} 完成，耗时 {now-last:.1f}s，预计剩余 {remaining:.1f}s", flush=True)
        last = now

    print("[0/6] 开始复核 A03/A04/A05", flush=True)
    clock = "Early 使用历史早盘，Live 使用 J1 收盘代理。成熟标签含 M0.08 时间地板代理。"
    ci = f"95% CI 按销售日配对有放回抽样 {args.n_boot} 次。差值为右侧减左侧，Rank IC 区间对应共同有效销售日内 Spearman 的日均值。"
    common = {"n_boot": args.n_boot}
    tracks = history_reports(args.hist_dir, args.a03_72m_dir, cfg, args.n_boot, tick)
    report = {**common, "title": "A03 历史长度零重训补算", "tracks": tracks,
              "notes": [clock, ci, "训练跨度沿用折账的最早训练开球至窗截点，最新成熟时刻另列。",
                        "Top25 使用目标原生排序，五态按 EV_unit。UNIT 缺少不败概率。",
                        "实水按候选冻结水位结算，包含推算水位。"]}
    write_report(args.out_dir, "a03_history_supplement", report, history_md(tracks))
    ablation, lines = {}, {}
    for lane in ev.LANES:
        frames, sources, scope = load_night(args, lane, cfg)
        ablation[lane] = {"sources": sources, "scope": scope,
                          "comparisons": ablation_report(frames, lane, watch, args.n_boot)}
        tick(f"A04 {lane}")
        lines[lane] = {"sources": {k: sources[k] for k in ("C1", "T02_UNIT", "T03_5STATE")},
                       "scope": scope, **line_report(frames, lane, args.dev_dir, cfg)}
        tick(f"A05 {lane}")
    report = {**common, "title": "A04 F6 / F8 消融深复核", "tracks": ablation,
              "notes": [clock, ci, ev.BOUNDARY, "同量产品对照按自然选单较小的单量全局截断，属于离线诊断。",
                        "重合以比赛、玩法、方向和盘口完整键计算。实水包含冻结推算水位。"]}
    write_report(args.out_dir, "a04_f6_f8_recheck", report, ablation_md(ablation))
    report = {**common, "title": "A05 水位与盘口表达机制审计", "tracks": lines,
              "notes": [clock, "盘口按原始 line 分类，非四分之一格点保留为 other。冻结 Dev 全底表与 OOF 池分别列账。",
                        f"水门为 HK ≥ {WATER_FLOOR:.2f}，两侧共用整池场次的 Top25 预算，同场最多一手。",
                        "分组机会占比来自共同 OOF 池，实水包含冻结推算水位。"]}
    write_report(args.out_dir, "a05_water_line_mechanism", report, line_md(lines))


if __name__ == "__main__":
    main()

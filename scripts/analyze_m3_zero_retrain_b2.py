"""Batch 2 B：只读历史 OOF，比较容量而非生成当前推荐；不训练、不调参。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for _env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import eval_m3_batch_contract as ev
from products.settlement import settlement_pnl
from model.core.selector import SelectorPolicy, select_official_picks

CAPS = (1, 2, 3, 5, 10)
SEASONS = ("2023-24", "2024-25", "2025-26")
TARGETS = {"C1": "UNB", "T01_WIN": "WIN", "T02_UNIT": "UNIT", "T03_5STATE": "5STATE",
           "T04_WATER": "WATER", "F6_referee_cards": "UNB", "F8_live_lineup": "UNB"}


def five_state_scores(f):
    p = f[ev.MASS].to_numpy(dtype=np.float64)
    if (not np.isfinite(f.hk_odds).all() or not f.hk_odds.gt(0).all() or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(axis=1), 1., rtol=0, atol=1e-10)):
        raise ValueError("invalid 5STATE probability mass")
    # 用公共五态结算，而不是把不败（含走水）当赢盘。
    return p @ ev.STATES, (p * settlement_pnl(ev.STATES, f.hk_odds.to_numpy()[:, None])).sum(axis=1)


def load_lane(folder, lane, cfg):
    """按签名回执读取需要的格；保留一张公共候选表，其余只留分数向量。"""
    base, scope, scores, sources = None, None, {}, {}
    for exp, target in TARGETS.items():
        if exp == "F8_live_lineup" and lane == "big5_early":
            continue
        path = folder / f"{lane}_{exp}.receipt.json"
        if not path.exists():
            matches = sorted(folder.rglob(f"{lane}_{exp}.receipt.json"))
            if len(matches) != 1:
                raise FileNotFoundError(f"{exp}: expected 1 receipt under {folder}, found {len(matches)}")
            path = matches[0]
        f, ident, _ = ev.load_cell(path, lane, exp, cfg, None)
        if (ident.get("exp_id") != exp or ident.get("verify_sha256") is not True
                or ident.get("smoke_windows") != 0 or not ident.get("clock") or not ident.get("maturity_evidence")):
            raise ValueError(f"{exp}: expected full signed night batch")
        required = [*ev.GROUP, *ev.SLICES, "season_round", "market_name", "ready_at", "window_cutoff_utc"]
        if (f[list(dict.fromkeys(required))].isna().any().any() or f.market_name.isin(ev.frozen.ALL20).any()
                or f.market_name.astype(str).str.strip().eq("").any()):
            raise ValueError(f"{exp}: missing or invalid policy metadata")
        if exp == "C1":
            base = f.sort_values(["window_id", *ev.KEY]).reset_index(drop=True)
            scope = ev._scope(ident)
            if not all(base.groupby("match_id")["decision_at"].nunique().eq(1)):
                raise ValueError("同场时钟冲突")
            f = base
        else:
            if ev._scope(ident) != scope:
                raise ValueError(f"{exp}: receipt scope mismatch")
            _, f = ev._aligned(base, f)
            for col in ("ready_at", "decision_at", "season_round", "market_name", "window_cutoff_utc"):
                if not base[col].eq(f[col]).all():
                    raise ValueError(f"{exp}: conflicting {col}")
        sources[exp] = ev.read_json(path)["oof_sha256"]
        if target == "5STATE":
            scores["T03_EV_unit"], scores["T03_EV_water"] = five_state_scores(f)
            if not np.allclose(scores["T03_EV_unit"], f.ev_unit, atol=1e-12, rtol=0):
                raise ValueError("stored ev_unit mismatch")
        else:
            native = {"UNB": "prob_unb", "WIN": "prob_win", "UNIT": "pred_unit", "WATER": "pred_pnl"}[target]
            if not np.allclose(f[native], f.raw_score, rtol=0, atol=1e-12):
                raise ValueError(f"{exp}: native score mismatch")
            scores[exp] = f.raw_score.to_numpy(copy=True)
    return base, scores, {"scope": scope, "oof_sha256": sources}


def consecutive_losses(values):
    loss = np.asarray(values) < 0
    ends = np.flatnonzero(np.r_[True, ~loss, True])
    return int(np.diff(ends).max() - 1) if len(loss) else 0


def stats(rows):
    rows = rows.sort_values(["sales_day", "decision_at", "match_id"])
    d = rows.groupby("sales_day", sort=True)[["unit", "_pnl"]].sum()
    acc = np.r_[0., d.unit.cumsum()]
    seq = np.r_[0., rows.unit.cumsum()]
    return {**ev.ledger(rows), "unit_per_pick": float(rows.unit.mean()) if len(rows) else None,
            "win_rate": float(rows.unit.gt(0).mean()) if len(rows) else None,
            "unit_max_daily_drawdown": float((np.maximum.accumulate(acc) - acc).max()),
            "unit_max_pick_drawdown": float((np.maximum.accumulate(seq) - seq).max()),
            "active_days": len(d), "net_profitable_day_rate": float(d._pnl.gt(0).mean()) if len(d) else None,
            "unit_profitable_day_rate": float(d.unit.gt(0).mean()) if len(d) else None,
            "longest_unit_losing_pick_streak": consecutive_losses(rows.unit),
            "longest_unit_losing_active_day_streak": consecutive_losses(d.unit)}


def book(rows):
    # 各切面均拆解同一份选单，不在每季、每个来源内重新挑一次 Top N。
    return {**stats(rows), "by_season": {s: stats(rows[rows.season.eq(s)]) for s in SEASONS},
            "by_price_origin": {s: ev.ledger(rows[rows.price_origin.eq(s)]) for s in ("observed", "model_derived")}}


def selections(frame, lane, causal_z, watch, floor):
    cls, select = ((ev.Big5EarlyPolicy, ev.run_big5_early_policy) if lane == "big5_early"
                   else (ev.Big5LivePolicy, ev.run_big5_live_policy))
    cfg = cls(min_hk=floor, watchlist_markets=watch)
    usable = causal_z.notna().groupby(frame.match_id).transform("all")
    if not usable.any():
        return frame.iloc[:0].assign(score_policy=0.), frame.iloc[:0].assign(score_policy=0.)
    w = frame.loc[usable].assign(score=causal_z[usable], round_no=pd.to_numeric(frame.loc[usable, "season_round"]))
    w["market"] = w.market_name
    batch = w.assign(mcat=list(zip(w.decision_at, w.mcat)))
    w["score_policy"] = ev.apply_zpen(batch, "score", cfg.zpen_gamma).score
    stages = select(w, config=cfg, score_col="score_policy")
    # 保留共同资格、观察名单等硬规，只取消分数门槛，得到固定日容量的同场候选。
    fixed = select_official_picks(stages["eligible"], score_col="score_policy",
                                  policy=SelectorPolicy(min_hk=floor, regular_threshold=-np.inf,
                                                        watchlist=watch), prepared=True)
    return fixed, stages["official"]


def capped(rows, cap, causal):
    # 临场日限额只能按决定时点先到先取；只在同一时点内比分，不偷看当天晚场。
    sort = ["decision_at"] if causal else []
    order = [*sort, "score_policy", "match_id", "market_key", "side_tag", "line"]
    rows = rows.sort_values(order, ascending=[True]*len(sort) + [False, True, True, True, True])
    return rows.groupby("sales_day", sort=False).head(cap)


def changes(before, after):
    key = ["match_id", "market_key", "side_tag", "line"]
    a, b = (x.set_index(key, drop=False, verify_integrity=True) for x in (before, after))
    def detail(x):
        return {"summary": ev.ledger(x), "market_counts": x.mcat.value_counts().to_dict(),
                "keys": x[key].to_dict("records")}
    added = b.loc[~b.index.isin(a.index)]
    removed = a.loc[~a.index.isin(b.index)]
    before_ids, after_ids = set(before.match_id.tolist()), set(after.match_id.tolist())
    return {"added": detail(added), "removed": detail(removed),
            "added_fixtures": sorted(after_ids-before_ids), "removed_fixtures": sorted(before_ids-after_ids),
            "changed_selection_same_fixture": sorted(set(added.match_id.tolist()) & set(removed.match_id.tolist())),
            "unchanged_keys": int(len(a.index.intersection(b.index))),
            "unit_delta": float(b.unit.sum()-a.unit.sum()), "water_delta": float(b._pnl.sum()-a._pnl.sum())}


def line_bins(line):
    # 保留真实非四分之一格点派生线；绝不强舍入成可交易盘口。
    frac = np.mod(line.to_numpy(dtype=np.float64), 1.)
    return np.select([frac == 0., frac == .5, (frac == .25) | (frac == .75)],
                     ["integer", "half", "quarter"], default="other")


def line_audit(f, official=None):
    selected = ev.picks(f)
    work = f.assign(selected=f.index.isin(selected.index), bin=line_bins(f.line),
                    rank_pct=f.raw_score.rank(pct=True), is_push=f.unit.eq(0), is_hw=f.unit.eq(.5), is_hl=f.unit.eq(-.5))
    groups = ["bin", "is_star", "price_origin"]
    rows = work.groupby(groups, observed=True).agg(rows=("line","size"), mean_hk=("hk_odds","mean"),
            avg_rank_percentile=("rank_pct","mean"), picks=("selected","sum"), push_rate=("is_push","mean"),
            half_win_rate=("is_hw","mean"), half_loss_rate=("is_hl","mean"), mean_unit=("unit","mean"))
    sel = work.loc[work.selected].groupby(groups, observed=True).unit.sum()
    rows["selected_unit"] = sel.reindex(rows.index, fill_value=0.)
    if official is not None:
        # 真正历史因果选单的拆账；保持同一选单，不在格点内重选。
        o = official.assign(bin=line_bins(official.line)).groupby(groups, observed=True)
        rows["causal_picks"] = o.size().reindex(rows.index, fill_value=0)
        rows["causal_unit"] = o.unit.sum().reindex(rows.index, fill_value=0.)
        rows["causal_water"] = o["_pnl"].sum().reindex(rows.index, fill_value=0.)
    return rows.reset_index().to_dict("records")


def dev_check(folder, cfg, lane, base):
    """可选底表只核对 OOF 盘口表达，不能把额外行补进 OOF。"""
    path = folder / cfg["tracks"][lane]["data_file"]
    if ev.frozen.file_sha(path) != cfg["tracks"][lane]["data_sha256"]:
        raise ValueError("Dev pack SHA mismatch")
    cols = ["match_id", "market_key", "side_tag", "line", "hk_odds", "is_star", "price_origin"]
    d = pd.read_parquet(path, columns=cols + (["opening_covered"] if lane=="big5_early" else []))
    if lane == "big5_early":
        d = d[d.opening_covered.eq(True)]
    if d.match_id.dtype != np.dtype("int64"):
        raise ValueError("expected Dev int64 IDs")
    keys = cols[:4]
    match = base[cols].merge(d, on=keys, how="left", validate="one_to_one", suffixes=("", "_dev"),indicator=True)
    if not match._merge.eq("both").all() or any(not match[c].eq(match[c+"_dev"]).all() for c in cols[4:]):
        raise ValueError("Dev/OOF line evidence mismatch")
    return {"matched_oof_rows":len(match),"source":"same signed dev pack; no extra candidates admitted"}


def analyze(f, scores, lane, watch):
    if (f.empty or f.match_id.dtype != np.dtype("int64") or not f.season.isin(SEASONS).all()
            or f[["ready_at", "decision_at"]].isna().any().any()):
        raise ValueError("非 Dev / ID 或时钟合同不符")
    score = dict(scores)
    score["Blend_equal"] = .5*(score["T02_UNIT"] + score["T03_EV_unit"])
    z = {}
    for name, v in score.items():
        typ = TARGETS.get(name, "UNIT")
        z[name], _ = ev.standardized_scores(f.assign(raw_score=v), typ)
    # 两项共用纯单位量纲的等权融合，另做先按历史标尺再等权的对照，不二次标准化。
    z["Blend_prior_z"] = .5*(z["T02_UNIT"]+z["T03_EV_unit"])
    score["Blend_prior_z"] = z["Blend_prior_z"]
    out = {"capacity": {}, "mechanisms": {}, "objectives": {}, "ablation": {}, "line_expression": {}}
    official = {}
    for name, v in score.items():
        usable = z[name].notna().groupby(f.match_id).transform("all")
        # 因果策略 warmup 和仅用于离线对比的 Top25 都报告实际分母。
        g = f.assign(raw_score=v)
        rank_subset = g.loc[g.raw_score.notna().groupby(g.match_id).transform("all")]
        is_ablation = name.startswith("F6_") or name.startswith("F8_")
        if not is_ablation:
            out["capacity"][name], out["mechanisms"][name] = {}, {}
            out["objectives"][name] = {"rank_opportunities":len(rank_subset),
                    "causal_scored_rows":int(usable.sum()), "warmup_or_missing_rows":int((~usable).sum()),
                    "ranking":ev.ranking(rank_subset) if len(rank_subset) else ev.blocked("无成熟标尺"),
                    "paired_top25":{}}
            refs = ["C1"] + (["T02_UNIT"] if name.startswith("Blend") else [])
            for ref in refs:
                if ref != name and len(rank_subset):
                    cmp = ev.paired(rank_subset, f.assign(raw_score=score[ref]).loc[rank_subset.index], "UNIT")
                    out["objectives"][name]["paired_top25"][ref] = {
                        "n_fixture":cmp["n_fixture"], "delta_candidate_minus_reference":cmp["delta_candidate_minus_C1"]}
        for water, floor in [("hk_ge_0.76", .76), ("without_hk_floor", 0.)]:
            if is_ablation and floor == 0.:
                continue
            best, selected = selections(f, lane, z[name], watch, floor)
            if water == "hk_ge_0.76" and name in ("C1","T02_UNIT","T03_EV_unit","T03_EV_water"):
                out["line_expression"][name] = line_audit(rank_subset,selected)
            if water == "hk_ge_0.76" and (name == "C1" or is_ablation):
                official[name] = selected
            if not is_ablation:
                out["capacity"][name][water] = {str(n):{
                    "fixed_daily_DIAGNOSTIC_ONLY":book(capped(best,n,False)),
                    "causal_threshold_then_cap":book(capped(selected,n,True))} for n in CAPS}
                out["mechanisms"][name][water] = {"causal_threshold_uncapped":book(selected)}
    for name in ("F6_referee_cards", "F8_live_lineup"):
        out["ablation"][name] = (changes(official["C1"],official[name]) if name in official
                                   else {"status":"NOT_APPLICABLE", "reason":"Early 无临场首发族"})
    return out


def markdown(report):
    lines = ["# Batch 2 零重训历史研究", report["scope"]]
    for lane, res in report["tracks"].items():
        lines += [f"\n## {lane}", f"时钟：{res['identity']['scope']['clock']}；成熟：{res['identity']['scope']['maturity_evidence']}",
                  "\n|目标|水门|日上限|固定排序 单/纯u|因果限额 单/纯u|因果不限额 单/纯u|",
                  "|---|---|---:|---:|---:|---:|"]
        for target, floors in res["capacity"].items():
            for water, ns in floors.items():
                uncapped = res["mechanisms"][target][water]["causal_threshold_uncapped"]
                for n, m in ns.items():
                    a,b = m["fixed_daily_DIAGNOSTIC_ONLY"],m["causal_threshold_then_cap"]
                    lines.append(f"|{target}|{water}|{n}|{a['rows']}/{a['units']:+.2f}|{b['rows']}/{b['units']:+.2f}|{uncapped['rows']}/{uncapped['units']:+.2f}|")
        lines += ["\n|排序目标|Top25 纯u / 混合价净u|对照|每场纯u差 95% CI|", "|---|---:|---|---|"]
        for name, obj in res["objectives"].items():
            r = obj["ranking"].get("top25")
            if not r:
                continue
            for ref, ci in obj["paired_top25"].items() or [("BASE", {})]:
                delta = ci.get("delta_candidate_minus_reference",{}).get("top25_units_per_common_fixture")
                ci_text = f"[{delta['ci_low']:.5f}, {delta['ci_high']:.5f}]" if delta else "—"
                lines.append(f"|{name}|{r['units']:+.2f}/{r['water_pnl']:+.2f}|{ref}|{ci_text}|")
        for name, diff in res["ablation"].items():
            lines.append(f"- {name}："+(f"新增 {diff['added']['summary']['rows']}、剔除 {diff['removed']['summary']['rows']} 个候选键，净变 {diff['unit_delta']:+.2f}u。" if "added" in diff else "不适用。"))
        for name, bins in res["line_expression"].items():
            counts = {b: sum(x["picks"] for x in bins if x["bin"] == b) for b in sorted({x["bin"] for x in bins})}
            lines.append(f"- {name} 盘口格点：" + ", ".join(f"{k}: {v}" for k,v in counts.items()) + "（全池 Top25 选中数）。")
    return "\n".join(lines)+"\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oof-dir",type=Path,required=True)
    p.add_argument("--dev-dir",type=Path)
    p.add_argument("--out-dir",type=Path,required=True)
    args = p.parse_args(argv)
    cfg = ev.frozen.load_config(ev.CONFIG)
    watch = ev.read_json(ev.ACTIVE)["watchlist_only_markets"]
    if not isinstance(watch,list) or not watch or not all(isinstance(v,str) and v.strip() for v in watch):
        raise ValueError("invalid watchlist")
    report = {"fit_calls":0, "scope":("仅历史 Dev，非上线验收。固定 Top N 是全日回看排序诊断，并非可执行日内选单；"
              "因果限额按决定时点先到先取，不补足名额。两者只用有先前成熟标尺的候选。净盈利日率仅计有单销售日。"
              "全池 Top25/CI 混合真实及推算报价，季节/来源账本按同一选单拆账。"), "tracks":{}}
    for lane in ev.LANES:
        f, scores, identity = load_lane(args.oof_dir, lane, cfg)
        result = analyze(f, scores, lane, frozenset(watch))
        result["identity"] = identity
        if args.dev_dir:
            result["line_expression_dev"] = dev_check(args.dev_dir,cfg,lane,f)
        report["tracks"][lane] = result
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir/"zero_retrain_b2.json").write_text(json.dumps(report,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8-sig")
    (args.out_dir/"zero_retrain_b2.md").write_text(markdown(report),encoding="utf-8-sig")


if __name__ == "__main__":
    main()

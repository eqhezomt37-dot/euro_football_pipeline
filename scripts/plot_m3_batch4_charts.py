"""Render Batch 4 research charts from receipts, never from invented data.

Evaluator: native chart_rows tables; runner: <lane>_<exp>_perturb.json.
Local zero-retrain/tick producers: pass a chart_rows mapping (or named tables
at root). Every table is a list of records. See --schema for exact columns.
Optional row context: track, exp_id, n, scope, equal_volume, causal, series.
Use actual n or leave absent; never use zero as a synonym for unavailable.
All charts/JSON pairs for THIS run are enumerated by chart_index.json.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import textwrap

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ft2font import FT2Font
import numpy as np


# Each panel has just ONE unit/denominator. Never put counts and PnL on one axis.
# name: (table, x column, y columns/panels, mark, definition)
SPECS = {
    "hk_distribution": ("hk_bins", "hk_upper", ["count"], "step", "HK price histogram; counts in upstream bins."),
    "hk_cdf": ("hk_bins", "hk_upper", ["cdf"], "step", "Cumulative share of reported bin counts at each upper edge."),
    "tick_changes": ("tick_bins", "change_upper", ["count"], "step", "Counts of actual quote changes, by horizon; not closing proxies."),
    "perturb_drift": ("perturbation", "delta", ["prob_mad", "prob_p95", "prob_p99", "ev_unit_drift"], "window", "Mean of reported window statistics (not pooled quantiles)."),
    "perturb_selection": ("perturbation", "delta", ["top25_overlap", "selection_retention", "candidate_jaccard"], "window", "Offline fixed Top25 overlap; water-gated retention; candidate-set Jaccard."),
    "perturb_unit": ("perturbation", "delta", ["pure_unit_delta", "water_net_delta"], "window", "Mean window change vs original selection, pure units and HK net separately."),
    "robust_pareto": ("robustness", "top25_unit", ["top25_overlap"], "front", "Original within-window Top25 units summed vs mean window Top25 overlap on matching nonzero shocks."),
    "unb_reliability": ("reliability", "pred", ["observed"], "identity", "UNB: predicted bin mean vs observed non-loss frequency."),
    "five_state_reliability": ("reliability", "pred", ["observed"], "identity", "One-vs-rest reliability, FL/HL/P/HW/FW, per nonempty bin."),
    "ev_deciles": ("ev_deciles", "decile", ["predicted_ev", "realized_unit"], "lines", "Predicted EV in pure units and realized pure units, by empirical EV decile."),
    "lift_gains": ("lift_gains", "fraction", ["lift", "gain"], "line", "Cumulative lift vs population rate; cumulative share of positives captured."),
    "illegal_mass": ("legal_mass", "line_grid", ["illegal_mass"], "dot", "Mean probability assigned to impossible settlement states, by market and line grid."),
    "illegal_mass_histogram": ("illegal_hist", "upper", ["fraction"], "step", "Fraction of rows per right-closed illegal-probability bin; zero is an exact-zero bin."),
    "legal_comparison": ("legal_comparison", "metric", ["original", "legal"], "lines", "Five-state metric as reported: original vs legal probabilities."),
    "market_increment": ("market_model", "outcome", ["brier_gain"], "dot", "Market Brier minus model Brier on the same cohort; positive favors model."),
    "volume_quality": ("recommendations", "n", ["unit_per_pick"], "dot", "Selected count vs mean pure units per pick."),
    "quantity_waterfall": ("decomposition", "comparison", ["quantity_unit", "quality_unit", "delta_unit"], "waterfall", "Change in total pure units = volume contribution + per-pick quality contribution."),
    "water_floor": ("floor_sweep", "floor", ["n", "unit_sum", "water_sum", "water_dd"], "line", "Minimum HK price vs selected count, pure units, HK net and HK drawdown."),
    "daily_capacity": ("capacity", "cap", ["n", "unit_sum", "unit_per_pick"], "line", "Daily cap vs selected count, pure units and pure units per pick."),
    "thresholds": ("thresholds", "threshold_rule", ["n", "unit_sum", "water_sum"], "dot", "Global vs market-specific threshold; matched volume only if receipt specifies it."),
    "season_returns": ("season", "season", ["unit_sum", "water_sum"], "dot", "Reported season totals: pure units and HK net (price origins split only when supplied)."),
    "candidate_pareto": ("pareto", "rank_ic", ["top25_unit"], "candidate", "Rank IC vs Top25 units; rings indicate the evaluator's Pareto flag incl. its other objectives."),
}
GROUP_KEYS = ("series", "market", "line_grid", "price_origin", "mode", "horizon", "policy")
EXTERNAL = {"hk_bins": "hk_upper,count[,price_origin]", "tick_bins": "horizon,change_upper,count (adjacent/1m/3m/5m/10m)",
            "recommendations": "n,unit_per_pick", "decomposition": "comparison,quantity_unit,quality_unit,delta_unit",
            "floor_sweep": "floor,n,unit_sum,water_sum,water_dd", "capacity": "cap,n,unit_sum,unit_per_pick",
            "thresholds": "threshold_rule,n,unit_sum,water_sum", "season": "season,n,unit_sum,water_sum"}


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        doc = json.load(f, parse_constant=lambda s: (_ for _ in ()).throw(ValueError(f"invalid JSON {s}")))
    if not isinstance(doc, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return doc


def write(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8-sig")


def load_tables(inputs, perturb_dir):
    tables, notices = defaultdict(list), []
    def add(table, rows, defaults, path):
        if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
            raise ValueError(f"{path}: {table} must be an array of records")
        tables[table].extend({**defaults, **r, "_source": str(path)} for r in rows)

    for kind, path in inputs.items():
        if path is None or not path.is_file():
            notices.append(f"{kind}: no file" + (f" at {path}" if path else ""))
            continue
        doc = read(path)
        group = doc.get("chart_rows", doc)
        if not isinstance(group, dict):
            raise ValueError(f"{path}: chart_rows must be an object")
        found = sorted(set(group) & {v[0] for v in SPECS.values()})
        if not found:
            notices.append(f"{kind}: no supported tables in {path}; see --schema")
        for table in found:
            ctx = {k: doc[k] for k in ("track", "exp_id", "scope", "causal", "equal_volume") if k in doc}
            if kind == "eval":
                ctx.setdefault("causal", False)
                if table in {"reliability","ev_deciles","legal_mass","legal_comparison","market_model"}:
                    ctx["scope"] = "offline OOF opportunities, before selection"
                else:
                    ctx.setdefault("scope", "offline Top25" if table == "season" else "offline evaluation")
            add(table, group[table], ctx, path)
        if kind == "eval":
            for r in group.get("legal_mass", []):
                hist = r.get("illegal_mass_histogram")
                if hist is None:
                    continue
                n = r["n"]
                if (type(n) is not int or n <= 0 or not hist or
                    any(type(b.get("count")) is not int or b["count"] < 0
                        or not finite(b.get("upper")) or not 0<=b["upper"]<=1 for b in hist)
                    or sum(b["count"] for b in hist) != n):
                    raise ValueError("invalid illegal mass histogram/denominator")
                context = {k:v for k,v in r.items() if k!="illegal_mass_histogram"}
                add("illegal_hist",[dict(b,fraction=b["count"]/n) for b in hist],
                    dict(context,scope="offline evaluation",causal=False),path)
            for track, lane in doc.get("tracks", {}).items():
                for exp, cell in lane.get("cells", {}).items():
                    rec = dict(cell.get("receipt", {}))
                    rec["denominator_sha256"] = cell.get("L0_scope", {}).get("denominator_sha256")
                    n = cell.get("L0_scope", {}).get("n")
                    top = cell.get("L3_selection", {}).get("top25", {})
                    if rec.get("oof_sha256") and finite(top.get("unit_sum")):
                        tables["original_effect"].append(dict(track=track,exp_id=exp,top25_unit=top["unit_sum"],
                            n=n,_source=str(path),receipt=rec))
            for comp in group.get("comparisons", []):
                d = comp.get("quantity_quality", {})
                if all(finite(d.get(k)) for k in ("quantity","quality","delta_u")):
                    add("decomposition", [dict(comparison=comp["candidate"]+" minus "+comp["removed"],
                        quantity_unit=d["quantity"],quality_unit=d["quality"],delta_unit=d["delta_u"],
                        n=comp.get("n"),causal=False,scope=comp.get("scope","offline paired comparison"))],
                        {"track":comp["track"],"exp_id":comp["candidate"]}, path)
    # Prefer already validated evaluator perturbations. Supplement only absent cells.
    bound = {(r.get("track"), r.get("exp_id")) for r in tables["perturbation"]}
    paths = sorted(perturb_dir.rglob("*_perturb.json")) if perturb_dir else []
    if not paths:
        notices.append("perturb-dir: no *_perturb.json files")
    for path in paths:
        doc = read(path)
        ctx = {k: doc[k] for k in ("track", "exp_id", "scope")}
        if (ctx["track"],ctx["exp_id"]) not in bound:
            add("perturbation", doc["rows"], {**ctx, "causal": False,"_oof_sha256":doc.get("oof_sha256")}, path)
    return tables, notices


def robust_points(tables):
    """Don't compare perturbation averages across a different set of shocks."""
    sets = defaultdict(dict)
    for r in tables["perturbation"]:
        key = (r.get("track"), r.get("exp_id"))
        sig = (r.get("mode"), r.get("delta"), r.get("window_id"))
        if None in (*key, *sig) or sig[1] == 0 or not finite(r.get("top25_overlap")):
            continue
        if sig in sets[key]:
            raise ValueError(f"duplicate perturbation: {key} {sig}")
        sets[key][sig] = r
    joined = defaultdict(list)
    for p in tables.get("original_effect", []):
        key = (p.get("track"), p.get("exp_id"))
        rr = sets.get(key, {})
        if rr and finite(p.get("top25_unit")):
            waves = sorted(rr)
            # Match window coverage and counts, not just a shared experiment name.
            if any(type(rr[w].get("n")) is not int or rr[w]["n"] <= 0 for w in waves):
                continue
            receipt = p["receipt"]
            for row in rr.values():
                if "_oof_sha256" in row and row["_oof_sha256"] != receipt["oof_sha256"]:
                    raise ValueError(f"perturbation OOF digest mismatch: {key}")
            if not receipt.get("denominator_sha256"):
                continue  # Identical row counts do not prove identical opportunities.
            paired_scope = {k:v for k,v in receipt.items() if k != "oof_sha256"}
            digest = hashlib.sha256(json.dumps([paired_scope, [(w, rr[w]["n"]) for w in waves]],
                                              sort_keys=True).encode()).hexdigest()[:12]
            joined[(key[0], digest)].append({**p, "top25_overlap": sum(rr[w]["top25_overlap"] for w in waves)/len(waves),
                                  "scope": "offline_top25_shockset_" + digest, "causal": False,
                                  "shock_window_count": len(waves), "shock_window_keys": waves,
                                  "_perturb_sources": sorted({r["_source"] for r in rr.values()})})
    return [p for points in joined.values() if len(points) >= 2 for p in points]


def font_setup():
    selected = next((name for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans")
                     if any(f.name == name for f in font_manager.fontManager.ttflist)), "DejaVu Sans")
    plt.rcParams.update({"font.family": selected, "axes.unicode_minus": False})
    coverage = FT2Font(font_manager.findfont(selected)).get_charmap()
    # For an uncommon track ID with unsupported characters, ASCII escapes beat tofu.
    return lambda v: "".join(c if ord(c) in coverage or c.isspace() else ascii(c)[1:-1] for c in str(v))


def points(rows, xkey, ykey, mark):
    pairs = [(r.get(xkey), r.get(ykey)) for r in rows]
    pairs = [(x,y) for x,y in pairs if (finite(x) or (isinstance(x, str) and x)) and finite(y)]
    if not pairs:
        return [], []
    if len({isinstance(x, str) for x, _ in pairs}) != 1:
        raise ValueError(f"mixed categorical and numerical values: {xkey}")
    if mark == "window":
        groups = defaultdict(list)
        for x, y in pairs:
            groups[x].append(y)
        return sorted(groups), [float(np.mean(groups[x])) for x in sorted(groups)]
    if mark == "identity":  # reliability: use bin order, not receipt order
        pairs.sort()
    elif mark not in ("dot", "candidate", "front"):
        pairs.sort(key=lambda p: p[0])
    return [p[0] for p in pairs], [p[1] for p in pairs]


def render(name, rows, out, ctx, label):
    table, xkey, ys, mark, desc = SPECS[name]
    rows = [dict(r) for r in rows]
    if table == "reliability":
        allowed = {"UNB"} if name == "unb_reliability" else {"FL", "HL", "P", "HW", "FW"}
        rows = [r for r in rows if r.get("outcome") in allowed]
    for r in rows:
        if table == "market_model" and finite(r.get("market_brier")) and finite(r.get("model_brier")):
            r["brier_gain"] = r["market_brier"] - r["model_brier"]
    groups = defaultdict(list)
    for r in rows:
        keys = [*GROUP_KEYS]
        if table == "reliability" or mark in ("front", "candidate"):
            keys.append("outcome" if table == "reliability" else "exp_id")
        group = tuple((k, str(r[k])) for k in keys if k != xkey and r.get(k) is not None)
        groups[group].append(r)
    if table in ("hk_bins", "tick_bins"):
        for block in groups.values():
            if any(not finite(r.get(xkey)) or type(r.get("count")) != int or r["count"] < 0 for r in block):
                raise ValueError(f"{table}: invalid histogram edge or count")
            if len({r[xkey] for r in block}) != len(block):
                raise ValueError(f"{table}: duplicate bin edge in one series")
            block.sort(key=lambda r: r[xkey])
            total = sum(r["count"] for r in block)
            if not total:
                continue
            acc = 0
            for r in block:
                acc += r["count"]
                r["cdf"] = acc/total
    series = []
    if mark == "waterfall":
        for r in rows:
            if not all(finite(r.get(k)) for k in ys) or not r.get(xkey):
                continue
            a,b,total = [r[k] for k in ys]
            if not math.isclose(a+b,total,abs_tol=1e-9,rel_tol=1e-10):
                raise ValueError("quantity/quality decomposition does not reconcile")
            series.append({"label": str(r[xkey]), "metric": "delta_unit", "x": ["volume","quality","total"],
                           "y":[a,b,total], "bottom":[0,a,0]})
    else:
        for ykey in ys:
            for group, block in sorted(groups.items()):
                xx,yy = points(block,xkey,ykey,mark)
                if xx:
                    series.append({"label": ", ".join(v for _,v in group) or "receipt", "metric": ykey, "x":xx,"y":yy})
    if not series:
        return None
    track, exp, scope, equal, causal = ctx
    md = {"source": sorted({r["_source"] for r in rows} | {s for r in rows for s in r.get("_perturb_sources", [])}),
          "config": f"{track} / {exp}", "scope": scope, "metric": desc, "equal_volume": equal, "causal": causal}
    counts = [r["n"] for r in rows if type(r.get("n")) is int and r["n"] >= 0]
    if table in ("hk_bins","tick_bins"):
        totals = [sum(r["count"] for r in block) for block in groups.values()]
        md["N"] = f"{min(totals)}..{max(totals)} observations/series"
    else:
        md["N"] = (f"{min(counts)}..{max(counts)} per reported row" if counts else "not supplied")
    dims = [s["metric"] for s in series]
    panels = list(dict.fromkeys(dims)) if mark not in ("lines","waterfall") else ["shared"]
    fig, axs = plt.subplots(len(panels), 1, figsize=(9.2, 3.6+2.2*(len(panels)-1)+1.7), squeeze=False)
    try:
        for i,s in enumerate(series):
            ax = axs[panels.index(s["metric"]) if panels != ["shared"] else 0, 0]
            x, y = s["x"], s["y"]
            legend = label(f"{s['label']} | {s['metric']}" if mark == "lines" else s["label"])
            if mark == "waterfall":
                xx = np.arange(3) + i*4
                ax.bar(xx, y, bottom=s["bottom"], color=["#338870","#ce8136","#3a6eaa"])
                ax.set_xticks(np.arange(4*len(series))[np.tile([True,True,True,False],len(series))],
                              [label(z+"\n"+ss["label"]) for ss in series for z in ss["x"]],fontsize=8)
            elif mark in ("front","candidate","dot"):
                ax.scatter([label(v) if isinstance(v,str) else v for v in x],y,label=legend,s=35)
                if mark in ("front","candidate"):
                    for a,b in zip(x,y):
                        ax.annotate(legend, (a,b), xytext=(3,4), textcoords="offset points", fontsize=7)
            elif mark == "step":
                ax.step(x,y,where="post" if name=="hk_cdf" else "pre",label=legend,marker=".")
            else:
                ax.plot([label(v) if isinstance(v,str) else v for v in x],y,".-",label=legend)
        for j,p in enumerate(panels):
            ax = axs[j,0]
            if table == "illegal_hist":
                ax.set_xscale("symlog",linthresh=.001)
            if mark == "identity":
                ax.plot([0,1],[0,1],":",color="0.5"); ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02))
            if mark in ("front","candidate"):
                for r in rows:
                    a,b = r.get(xkey), r.get(ys[0])
                    if not finite(a) or not finite(b):
                        continue
                    on = r.get("pareto") is True if mark == "candidate" else not any(
                        t[xkey]>=a and t[ys[0]]>=b and (t[xkey]>a or t[ys[0]]>b) for t in rows)
                    if on:
                        ax.scatter([a],[b],s=95,facecolors="none",edgecolors="black")
            ax.set_xlabel(xkey); ax.set_ylabel("pure unit" if mark=="waterfall" else (p if p!="shared" else "value"))
            ax.grid(alpha=.18)
            if mark not in ("front","candidate","waterfall"):
                ax.legend(fontsize=7,ncol=3)
        fig.suptitle(label(f"{name.replace('_',' ')}   |   {track} / {exp}"),fontsize=13)
        short_sources = [Path(p).name for p in md["source"]]
        source = ", ".join(short_sources[:2]) + (f" (+{len(short_sources)-2} in JSON)" if len(short_sources)>2 else "")
        foot = [f"Source: {source} | Config: {md['config']} | N: {md['N']}",
                f"Scope: {scope} | Equal volume: {equal} | Causal policy: {causal}", f"Metric: {desc}"]
        fig.text(.045,.02,"\n".join(label(v) for t in foot for v in textwrap.wrap(t,125)),fontsize=7,va="bottom")
        fig.tight_layout(rect=(0,.19 if len(panels)==1 else .14,1,.95))
        slug = re.sub(r"[^A-Za-z0-9_.-]+","-",f"{name}_{track}_{exp}")[:115]
        suffix = hashlib.sha256(json.dumps(ctx,ensure_ascii=False).encode()).hexdigest()[:10]
        path = out / f"{slug}_{suffix}.png"
        fig.savefig(path,dpi=220)
        write(path.with_suffix(".json"), {"chart": name, "metadata": md, "series": series, "rows": rows})
        return path.name
    finally:
        plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("zero-retrain-json","ticks-json","eval-json","perturb-dir","out-dir"):
        ap.add_argument("--"+arg,type=Path)
    ap.add_argument("--schema",action="store_true",help="print external producer chart_rows tables")
    a = ap.parse_args(argv)
    if a.schema:
        print(json.dumps(EXTERNAL,indent=2)); return
    if not a.out_dir:
        ap.error("--out-dir required")
    a.out_dir.mkdir(parents=True,exist_ok=True)
    tables, notices = load_tables({"zero-retrain":a.zero_retrain_json,"ticks":a.ticks_json,"eval":a.eval_json},a.perturb_dir)
    tables["robustness"] = robust_points(tables)
    label = font_setup()
    index = {"charts": {}, "notices": notices, "skipped":{}}
    for name,(table,_,_,mark,_) in SPECS.items():
        cohorts = defaultdict(list)
        for r in tables[table]:
            scope = r.get("scope","receipt / scope unreported")
            if mark == "candidate" and r.get("comparison_scope"):
                scope = str(scope) + " / denominator " + str(r["comparison_scope"])[:16]
            ctx = (r.get("track","unspecified"), "cross-experiment" if mark in ("front","candidate") else r.get("exp_id","unspecified"),
                   scope, r.get("equal_volume","unreported"), r.get("causal","unreported"))
            cohorts[ctx].append(r)
        result = [p for ctx,rows in cohorts.items() if (p:=render(name,rows,a.out_dir,ctx,label))]
        if result:
            index["charts"][name] = result
        else:
            index["skipped"][name] = f"no usable rows: {table}"
    tick_rows = tables["tick_bins"]
    if tick_rows:
        missing = {"adjacent","1m","3m","5m","10m"} - {str(r.get("horizon")) for r in tick_rows}
        if missing:
            notices.append(f"tick_bins: horizons not supplied: {', '.join(sorted(missing))}")
    write(a.out_dir/"chart_index.json",index)
    print(f"PNG/JSON pairs: {sum(map(len,index['charts'].values()))}; skipped families: {', '.join(index['skipped']) or 'none'}")
    for notice in notices:
        print(notice)
    return index


if __name__ == "__main__":
    main()

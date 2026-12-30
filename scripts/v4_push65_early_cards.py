"""Early43F signed full-pool baseline with one frozen-recipe card-head intervention."""
import argparse
import ast
import inspect
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
os.environ.setdefault("V4_RESEARCH_ROOT", "D:/euro_football_pipeline")
from scripts import v4_early_dual_devonly as early, v4_cards_stress_head as head
from scripts import v4_live_policy_tighten as tab
from products import policy, settlement
import numpy as np
import pandas as pd
import psutil
from threadpoolctl import threadpool_limits

KEY = ["match_id", "market_key", "side_tag", "line", "price_origin"]
SIX = tuple(head.original.fc.WINDOWS)
P5, U, ok = list(early.P5), early.U, early.check
sha = early.b4.base.file_sha


def read(path):
    return json.loads(path.read_bytes())


def idx(frame):
    index = pd.MultiIndex.from_frame(frame[KEY])
    ok(index.is_unique and frame.match_id.dtype == np.dtype("int64"), "duplicate keys or non-int64 ID")
    return index


def ordered(source, target):
    a, b = idx(source), idx(target)
    i = a.get_indexer(b)
    ok(len(a) == len(b) and (i >= 0).all(), "strong-key coverage mismatch")
    return source.iloc[i].reset_index(drop=True)


def utc(values):
    return pd.to_datetime(values, format="mixed", utc=True).astype("datetime64[ns, UTC]")


def match_rows(source, target):
    z = ordered(source, target)
    for col in ("unit", "hk_odds", "legal_mask"):
        if col in source and col in target:
            ok(np.array_equal(z[col], target[col]), "different "+col)
    for col in ("kickoff_utc", "decision_at", "label_available_at"):
        ok(np.array_equal(utc(z[col]).array.asi8, utc(target[col]).array.asi8), "different "+col)
    return z


def signatures(directory, cols, cfg):
    s = read(directory/"summary.json")
    ident = s["identity"]
    ok(s["rows"] == 182056 and s["physical_fits_total"] == 310 and s["illegal_mass"] == 0
       and ident["data_sha256"] == early.PIN and ident["features"] == cols and len(cols) == 43
       and ident["config"] == early.b4.base.semantic(cfg) and ident["seeds"] == list(early.SEEDS)
       and ident["members"] == [list(k) for k in early.MEMBERS] and ident["exposure_rows"] == 0
       and set(s["partitions"]) == set(early.WINDOWS), "changed Early reference")
    pieces = []
    for w in early.WINDOWS:
        folder = directory/w
        ok(s["partitions"][w] == sha(folder/"receipt.json"), "bad anchor receipt "+w)
        rr = read(folder/"receipt.json")
        ok(rr["identity"] == ident and rr["window"] == w and not rr["diagnostic_only"]
           and rr["physical_fits"] == 10 and rr["illegal_mass"] == 0
           and sha(folder/"predictions.parquet") == rr["prediction_sha256"], "bad anchor "+w)
        g = pd.read_parquet(folder/"predictions.parquet", columns=early.META+["window_id","legal_mask"]+P5,
                            use_threads=False)
        ok(g.season.eq(w[:7]).all() and g.window_id.eq(w).all() and len(g) == rr["rows"], "window changed")
        early.validate_probs(g[P5].to_numpy(), g.legal_mask, g.unit)
        pieces.append(g)
    data = pd.concat(pieces, ignore_index=True)
    idx(data)
    ok(len(data) == 182056, "missing anchor rows")
    return data


def train_fold(w, tr, va, cols, cfg, anchor, stamp, outdir, threads):
    from scripts import kaggle_m3_batch4_runner as b4
    path = outdir/w
    base = match_rows(anchor, va)
    cut = early.validate_fold(w, tr, va)
    ok(len(cols) == 43 and tr.mcat.eq("card").all() and va.mcat.eq("card").all(), "wrong card task")
    mask = b4.geometry(va)[2]
    ok(np.array_equal(base.legal_mask, mask), "anchor/source mask differs")
    identity = dict(source=early.PIN, anchor=stamp, window=w, features=cols,
                    code={Path(p).name:sha(Path(p)) for p in (
                        __file__, head.__file__, head.original.__file__, head.cd.__file__, b4.__file__)},
                    config=b4.base.semantic(cfg), recipe=head.original.XGB_REG, seed=42)
    if path.exists():
        r = read(path/"receipt.json")
        archived = json.loads(json.dumps(r["identity"]))
        script_name = Path(__file__).name
        if archived["code"][script_name] == "f9383c5713bfa9fa900518894ca758759db9c4f977c696b23c2598019226c479":
            # Initial six checkpoints predate only the nonfitting source-bookmaker/report fix.
            # Confirm actual training code (apart from this cache reader) before reuse.
            fun = ast.parse(inspect.getsource(train_fold)).body[0]
            fun.body = [n for n in fun.body if not (isinstance(n, ast.If) and ast.unparse(n.test) == "path.exists()")]
            ok(hashlib.sha256(ast.dump(fun).encode()).hexdigest() ==
               "0ac03beacb42c74e26f33899e4e19839f9c845bef8865ca08202fb40ccbe4741", "training code changed")
            archived["code"][script_name] = identity["code"][script_name]
        ok(archived == identity and r["prediction_sha256"] == sha(path/"card.parquet"), "stale checkpoint")
        return pd.read_parquet(path/"card.parquet"), r, 0
    st = time.monotonic()
    with threadpool_limits(limits=1, user_api="blas"), early.tree_threads(threads):
        smooth, proof = head.cd.smooth(tr, va, cols)
        pred, folds = head.original.predict_pair(tr, va, cols, cfg, smooth, arms=(head.original.XGB,))
    ok(proof["physical_head_fits"] == 1 and len(folds) == 2
       and all(pd.Timestamp(f["max_ready"]) < pd.Timestamp(f["first_held"]) for f in folds), "inner maturity")
    prob = pred[head.original.XGB]
    early.validate_probs(prob, mask, va.unit.to_numpy())
    out = va[KEY+["unit","hk_odds","kickoff_utc","decision_at","label_available_at"]].copy()
    out["window_id"], out["legal_mask"] = w, mask
    out[P5] = prob
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        folder = Path(tmp)/"sealed"
        folder.mkdir()
        out.to_parquet(folder/"card.parquet", index=False)
        r = dict(identity=identity, physical_fits=4, smooth_fits=3, xgb_fits=1,
                 train_rows=len(tr), eval_rows=len(va), train_max_ready=tr._ready.max().isoformat(),
                 cutoff=cut.isoformat(), inner=folds, illegal_probability=0, exposure=0,
                 elapsed_sec=time.monotonic()-st, prediction_sha256=sha(folder/"card.parquet"))
        (folder/"receipt.json").write_text(json.dumps(r, indent=2), encoding="utf-8")
        folder.rename(path)
    return out, r, 4


def scores(g, p):
    early.validate_probs(p, g.legal_mask, g.unit.to_numpy())
    y = np.eye(5)[np.searchsorted(U, g.unit.to_numpy())]
    obs = p[np.arange(len(p)), y.argmax(axis=1)]
    return dict(rows=len(g), fixtures=g.match_id.nunique(),
                ll=float(-np.log(np.clip(obs, 1e-15, 1)).mean()),
                brier5_sum=float(np.square(p-y).sum(axis=1).mean()))


def enrich_policy(g):
    g = g.copy()
    for c in ("kickoff_utc","decision_at","label_available_at"):
        g[c] = utc(g[c])
    planned = (g.kickoff_utc-pd.Timedelta(hours=4)).dt.floor("D")+pd.Timedelta(hours=11)
    ok(g.decision_at.eq(planned).all() and g.decision_at.lt(g.kickoff_utc).all(), "wrong Early clock")
    g["opportunity_key"] = (g.market_key+"|"+g.kind+"|"+g.side_tag+"|"+
                            g.line.astype(float).astype(str)+"|"+g.is_star.astype(str))
    g["eligible"] = True
    g["ev_unit"] = g[P5].to_numpy()@U
    g["sales_day"] = (g.decision_at-pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
    g["pure_unit"] = g.unit
    g["pnl_w"] = settlement.settlement_pnl(g.unit, g.hk_odds)
    g["hit"], g["unbeaten"] = g.unit.gt(0), g.unit.ge(0)
    return g


def replay(g):
    # Do not use the Live helper on rows whose Early clock falls inside the last 20m.
    cols = list(dict.fromkeys(tab.INPUT+["market_key","kind","side_tag","line","is_star","is_half","price_origin",
                                          "pool_tag","ev_unit"]+P5+
                             [c for c in ["pair_id","quote_time","quote_timing","quote_bookmaker","source_bookmaker","snapshot_id"] if c in g]))
    inp = g[cols].assign(rowid=g.index.to_numpy(np.int64))
    if g.decision_at.le(g.kickoff_utc-pd.Timedelta(minutes=20)).all():
        cell = (60,.70,None)
        result, _ = policy._batch_live_replay(inp, ev_floor=.06, water_min=.70, cells=[cell],
                                       cap_mode="ratio", cap_ratio=.30, mirror_sym=True)[cell]
    else:
        result, _ = policy.select_v4_online(inp, mode="early_batch", cap=None, hard_cap=None, ev_min=.06,
                            q_quantile=.70, history_days=60, history_ev_floor=.06, history_water_min=.70,
                            exec_water_min=.70, cap_mode="ratio", cap_ratio=.30, mirror_sym=True,
                            include_wave_receipts=False)
    picks = g.loc[result.rowid.to_numpy(np.int64)].copy()
    ok(not picks.match_id.duplicated().any(), "duplicate pick")
    return picks


def eval_all(g, replacements, months, dest):
    cand = pd.concat(replacements, ignore_index=True)
    subset = g.window_id.isin(months) & g.mcat.eq("card")
    aligned = match_rows(cand, g.loc[subset])
    a, b = g.copy(), g.copy()
    b.loc[subset, P5] = aligned[P5].to_numpy()
    unchanged = ~subset
    ok(np.array_equal(b.loc[unchanged,P5], a.loc[unchanged,P5]), "nonintervention row changed")
    rows, seasons, metrics, summary = [], [], [], {}
    for label, arm in (("dual",a),("cards",b)):
        a0 = enrich_policy(arm)
        for pool, inp in (("all",a0),("observed",a0.loc[a0.price_origin.eq("observed")])):
            ids = inp.mcat.eq("card") & inp.window_id.isin(months)
            cf = inp.loc[ids]
            metrics.append(dict(arm=label, pool=pool, **scores(cf, cf[P5].to_numpy())))
            sel = replay(inp)
            whole31 = tab.stats(sel)
            if label == "dual":
                # Inputs must reproduce both trusted 31-window tables before any policy claim.
                expected = {"all":(1408,237.5,72.16), "observed":(1406,257.5,92.12)}[pool]
                ok((whole31["n"],round(whole31["pure"],2),round(whole31["w"],2)) == expected,
                   f"Early31 baseline mismatch: {pool} n={whole31['n']} U={whole31['pure']} W={whole31['w']}")
            sub = sel.loc[sel.window_id.isin(months)].copy()
            sub.to_csv(dest/f"{label}_{pool}_picks.csv", columns=KEY+["window_id","decision_at","unit","pnl_w"], index=False)
            m=tab.stats(sub)
            ss=tab.periods(sub,early.DEV)
            weeks=pd.to_datetime(inp.loc[inp.window_id.isin(months),"sales_day"]).dt.to_period("W-SUN").nunique()
            rows.append(dict(arm=label,pool=pool,orders=m["n"],orders_per_week=m["n"]/weeks,
                season_share=" / ".join(f"{100*ss[y]['n']/max(1,m['n']):.1f}%" for y in early.DEV),
                season_unit=" / ".join(str(ss[y]["pure"]) for y in early.DEV),
                market_mix=m["market"],hk_mean=m["odds"],unbeaten=m["unb"],win_ex_push=m["hit"],
                unit=m["pure"],unit_dd=m["dd"],water=m["w"],roi=m["roi"],streak=f"{m['loss']} / {m['days']}",
                pressure_2627="NOT_EVALUATED_NO_EARLY_FROZEN_HEAD"))
            seasons.extend(dict(arm=label,pool=pool,season=y,**v) for y,v in ss.items())
            summary[f"{label}_{pool}"]=dict(eval=m,anchor_or_hybrid31=whole31)
    pd.DataFrame(rows).to_csv(dest/"comparison.csv",index=False)
    pd.DataFrame(seasons).to_csv(dest/"season.csv",index=False)
    pd.DataFrame(metrics).to_csv(dest/"probability.csv",index=False)
    return summary



def present(g, months, summary, dest):
    by_season = pd.read_csv(dest/"season.csv")
    anchors = g.loc[g.window_id.isin(months)].copy()
    days = (utc(anchors.decision_at)-pd.Timedelta(hours=4)).dt.tz_localize(None)
    weeks = days.dt.to_period("W-SUN").nunique()
    names={"dual":"早盘双树","cards":"早盘仅替换牌头"}
    compare=[]; obs=[]; sea=[]
    def row(name,m,ss):
        n=m["n"]; ratios=lambda values:" / ".join(f"{100*v/max(n,1):.1f}%" for v in values)
        return [name,n,round(n/weeks,2),ratios([ss[y]["n"] for y in early.DEV]),
                " / ".join(f"{ss[y]['pure']:+g}" for y in early.DEV),ratios(m["market"]),round(m["odds"],3),
                round(100*m["unb"],2),round(100*m["hit"],2),m["pure"],m["dd"],round(m["w"],2),
                round(100*m["roi"],2),f"{m['loss']} / {m['days']}d","待补早盘同源冻结压力赛季"]
    for (a,p),s in by_season.groupby(["arm","pool"],sort=False):
        m=summary[a+"_"+p]["eval"]; ss=s.set_index("season").to_dict("index")
        if p=="all": compare.append(row(names[a],m,ss))
        if p=="observed":
            obs.append([names[a],m["n"],round(100*m["unb"],2),m["pure"],round(m["w"],2),round(m["wdd"],2)])
        pool=anchors if p=="all" else anchors.loc[anchors.price_origin.eq("observed")]
        for y in early.DEV:
            d=ss[y]; eligible=pool.loc[pool.season.eq(y),"match_id"].nunique()
            sea.append([names[a],p,y,eligible,d["n"],round(100*d["n"]/eligible,2),d["market"],
                        round(d["odds"],3),round(100*d["unb"],2),d["pure"],round(d["w"],2),round(100*d["roi"],2)])
        sea.append([names[a],p,"2026-27","待补","","","","","","","",""])
    v34=summary.get("v34_native_reference")
    if v34: compare.append(row("V3.4 原生早盘（同月，不同选择器）",v34["same_months"],v34["season"]))
    pd.DataFrame(compare,columns=tab.s.NEW).to_csv(dest/"table1_all15.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(obs,columns=["方案","注数","不败率(%)","纯收益(U)","实水收益(W)","实水回撤(W)"]).to_csv(
        dest/"table2_observed6.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(sea,columns=["方案","池","赛季","同源有效场次（门槛前）","注数","出单率(%)","球/角/牌数",
        "均水","不败率(%)","纯收益(U)","实水收益(W)","ROI(%)"]).to_csv(dest/"table3_seasons.csv",index=False,encoding="utf-8-sig")



def pair_uncertainty(dest, months):
    # Resample the same calendar blocks for both arms; never bridge two selected months' gap.
    rng=np.random.default_rng(42)
    ci={}
    for pool in ("all","observed"):
        raw=[]
        for arm in ("dual","cards"):
            z=pd.read_csv(dest/f"{arm}_{pool}_picks.csv",dtype={"match_id":"int64"})
            z["day"]=(utc(z.decision_at)-pd.Timedelta(hours=4)).dt.normalize()
            z["hits"]=z.unit.ge(0); z["orders"]=1
            raw.append(z)
        draws=np.zeros((2000,2,4),dtype=float)
        for w in months:
            first=pd.Timestamp(w[-7:]+"-01",tz="UTC")
            # Previous-day Early cutoffs are possible for a kickoff in the early morning on the first.
            start=min([first]+[z.loc[z.window_id.eq(w),"day"].min() for z in raw if z.window_id.eq(w).any()])
            end=first+pd.offsets.MonthEnd(0)
            days=pd.date_range(start,end, freq="D")
            daily=np.stack([z.loc[z.window_id.eq(w)].groupby("day")[["hits","orders","unit","pnl_w"]].sum()
                              .reindex(days,fill_value=0).to_numpy(np.float64) for z in raw],axis=1)
            blocks=np.stack([daily[i:i+7].sum(axis=0) for i in range(0,len(days),7)])
            draws+=blocks[rng.integers(len(blocks),size=(len(draws),len(blocks)))].sum(axis=1)
        delta=draws[:,1,:]-draws[:,0,:]
        pu=100*(draws[:,1,0]/draws[:,1,1]-draws[:,0,0]/draws[:,0,1])
        ci[pool]={k:np.quantile(x,[.025,.975]).tolist() for k,x in
                  (("unbeaten_diff_pp",pu),("pure_diff",delta[:,2]),("water_diff",delta[:,3]))}
    tab.write_json(dest/"paired_7d.json",dict(method="paired nonoverlapping seven-calendar-day blocks; stratified by selected month; percentile 95%; 2000 draws; seed=42",ci=ci))


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--mode",choices=["one","six","full31"],default="six")
    ap.add_argument("--phase",choices=["fit","all","report"],default="all")
    ap.add_argument("--threads",type=int,choices=[1,2,3],default=2)
    ap.add_argument("--shard",choices=["even","odd"])
    ap.add_argument("--legacy",type=Path,default=Path("D:/euro_football_pipeline/artifacts/m3_mic/agent_m/dev_early_picks.csv"))
    ap.add_argument("--data",type=Path,default=early.DATA)
    ap.add_argument("--anchor",type=Path,default=early.DEST)
    args=ap.parse_args()
    ok(not args.shard or args.phase=="fit","shards only apply to fit")
    early.DATA=args.data
    base=time.monotonic()
    print(f"[{time.strftime('%H:%M:%S')}] 开始：核验早盘43列资产和逐窗锚点",flush=True)
    f,plan,cols,cfg=early.load()
    g=signatures(args.anchor,cols,cfg)
    meta=["pair_id","quote_time","quote_timing","quote_bookmaker","source_bookmaker","snapshot_id"]
    spec=pd.concat([f.loc[plan[w][1], KEY+meta] for w in early.WINDOWS])
    joined=ordered(spec,g)
    for col in meta:
        g[col]=joined[col]
    # Derived quotes carry the ordered parent bookmaker list in Arrow; preserve each element and order.
    g["source_bookmaker"]=g.source_bookmaker.map(lambda x: tuple(x.tolist()) if isinstance(x,np.ndarray) else x)
    cards=f.loc[f.mcat.eq("card")]
    cards=early.b4.enrich(early.b4.contract_quotes(cards),early.MEMBERS[0][0])
    months=early.WINDOWS if args.mode=="full31" else SIX[:1] if args.mode=="one" else SIX
    if args.shard: months=months[0 if args.shard=="even" else 1::2]
    dest=args.out/("report_"+args.mode)
    dest.mkdir(exist_ok=True,parents=True)
    counts=0; recs={}; replacements=[]
    for j,w in enumerate(months,1):
        tick=time.monotonic()
        print(f"[{time.strftime('%H:%M:%S')}] [{j-1}/{len(months)}] {w} 前向平滑与单牌残差头，优先验签复用",flush=True)
        ti,vi=plan[w]
        tr=cards.loc[cards.index.intersection(ti,sort=False)]
        va=cards.loc[cards.index.intersection(vi,sort=False)]
        anchor=g.loc[g.window_id.eq(w)&g.mcat.eq("card")]
        if args.phase=="report":ok((args.out/"folds"/w/"receipt.json").is_file(),"missing fold "+w)
        z,r,n=train_fold(w,tr,va,cols,cfg,anchor,sha(args.anchor/w/"receipt.json"),args.out/"folds",args.threads)
        counts+=n;recs[w]=r;replacements.append(z)
        elapsed=time.monotonic()-base
        print(f"[{time.strftime('%H:%M:%S')}] [{j}/{len(months)}] {w} {len(va)}牌行/{n}新拟合 | 本步 {time.monotonic()-tick:.1f}s | 预计剩余 {elapsed*(len(months)-j)/j:.1f}s",flush=True)
    if args.phase=="fit":
        return
    summary=eval_all(g,replacements,months,dest)
    if args.legacy.is_file():
        expected_legacy="bcc6dfbd24105e580bf66ca3b8503b3687bbe41edcd5818cdb86ad56c13c857c"
        ok(sha(args.legacy)==expected_legacy,"not the frozen V3.4 Early pick tape")
        legacy=pd.read_csv(args.legacy,dtype={"match_id":"int64"})
        kick=utc(legacy.kickoff_utc)
        legacy["sales_day"]=(kick-pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
        legacy["window_id"]=legacy.season+"_"+kick.dt.strftime("%Y-%m")
        legacy["pure_unit"]=legacy.unit;legacy["pnl_w"]=settlement.settlement_pnl(legacy.unit,legacy.hk_odds)
        legacy["hit"]=legacy.unit.gt(0);legacy["unbeaten"]=legacy.unit.ge(0)
        z=tab.stats(legacy)
        ok(z["n"]==714 and abs(z["w"]-91.531)<1e-8,"V3.4 full native baseline mismatch")
        subset=legacy.loc[legacy.window_id.isin(months)]
        summary["v34_native_reference"]=dict(sha256=expected_legacy, full=z, same_months=tab.stats(subset),
            season=tab.periods(subset,early.DEV), source_counts=subset.price_origin.value_counts().to_dict(),
            meaning="V3.4 native policy, matched calendar only; not re-selected in observed-only pool")
    present(g,months,summary,dest)
    pair_uncertainty(dest,months)
    proc=psutil.Process()
    tab.write_json(dest/"summary.json",dict(anchor_sha=sha(args.anchor/"summary.json"),data_sha=early.PIN,
       windows=list(months),history="Early dual in untouched months; card head only in named windows; continuous 60-day history",
       new_physical_fits=counts,attributable_fits=4*len(months),seconds=time.monotonic()-base,
       peak_mib=getattr(proc.memory_info(),"peak_wset",proc.memory_info().rss)/2**20,
       exposure_rows=0,results=summary))
    print("REPORT",dest,flush=True)


if __name__=="__main__":
    main()
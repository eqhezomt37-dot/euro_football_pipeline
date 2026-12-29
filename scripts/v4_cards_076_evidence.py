"""历史牌头的 .70/.76 两口径归因；只复用已结算档案，不拟合、不写生产。"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from products.settlement import settlement_pnl

ROOT = Path(os.environ.get("V4_RESEARCH_ROOT", Path(__file__).resolve().parents[1])).resolve()
BUS = Path("D:/dot_bus")
BASE = ROOT / "artifacts/v4_cards_catchup"
LEG, D, X = "L-TT-S", "D-Live", "C_resid_reg_xgb"
MODELS = (LEG, D, X)
SCOPES = ("all", "observed_only")
GATES = (.60, .70, .76)
ORIG = "8497fb7e0fa2cadce103c61e911a0feebf80231b8cad2d3e255057afedd650a1"
COPY = "223859ee03067e7ab1c50422c842c9a52df9a2dd9840b7f851fca98b36d55f70"
FUSION = "cc5e78511629d0284a0b08ad3be84ffd7d68452792cd8d68c40120117ebe33d5"
DUAL = "e036a3d499d2d77133b0d332ecb9c7dd8e99bde55a53a56ee05571e0fff8daf5"
SMOKE = "d7e8f2d9806802557eeb66778369e80e7508864a0fcae74f41b3422dcb43ac83"
N, U, W = "注数", "纯 unit", "实水 PnL"
NONLOSS, UDD, WDD = "不败率", "纯 unit 回撤", "实水回撤"
UNIT = np.array([-1., -.5, 0., .5, 1.])
P5 = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
KEY = ["match_id", "market_key", "side_tag", "line", "is_star", "price_origin"]
BANDS = [0, .60, .70, .76, .85, 1., float("inf")]


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def signed(path, digest):
    check(sha(path) == digest, f"签名不符：{path}")
    return json.loads(Path(path).read_bytes())


def archived():
    original = BASE/"online_policy_replay_31w_v1/summary.json"
    source = original if original.is_file() else BUS/"v4_cards_scale_align_20261229/results/summary.json"
    obj = signed(source, ORIG if source == original else COPY)
    if source != original:
        check(obj["baseline_sha256"] == ORIG and obj["archived_rows"] == 24, "归档来源错位")
    check(obj["complete"] and obj["inputs"]["rows"] == 184534 and obj["inputs"]["fixtures"] == 5247, "总体不匹配")
    return source, obj


def matrix(obj):
    rows = {(r["scope"], r["gate"], r["cap"], r["arm"]): r for r in obj["comparisons"] if r["arm"] in (D, X)}
    expected = {(s, g, c, a) for s in SCOPES for g in GATES for c in (5, 3) for a in (D, X)}
    check(len([i for i in obj["comparisons"] if i["arm"] in (D, X)]) == 24 and set(rows) == expected, "重复/缺少已验收格")
    out = []
    for s in SCOPES:
        for c in (5, 3):
            for g in GATES:
                base = rows[s,g,c,D]["main"]
                check(len(base) == 15, "不是原15列合同")
                label, stress = next(iter(base)), list(base)[-1]
                r = {key: None for key in base}
                r[label] = f"{s} · P{19 if c == 5 else 11} · {g:.2f} · {LEG}（无同钟期望纯收益，未回放）"
                r[stress] = "不可评估：缺合法冻结源"
                out.append(r)
                for a in (D, X):
                    r = dict(rows[s,g,c,a]["main"])
                    check(tuple(r) == tuple(base), "列合同变化")
                    r[stress] = "不可评估：缺完整冻结输入"
                    out.append(r)
    return rows, pd.DataFrame(out)


def signed_bridges(cells):
    """先算同水位残差头减双树，再算两水位的差上差。三种拆账不相加。"""
    out = []
    for s in SCOPES:
        for cap in (5, 3):
            refs = {k:cells[s,g,cap,a] for k,(g,a) in enumerate(((.7,D),(.7,X),(.76,D),(.76,X)))}
            for group in ("main", "market", "source", "season"):
                parts = ["合计"] if group == "main" else list(refs[0][group])
                for part in parts:
                    rr = [r[group] if group == "main" else r[group][part] for r in refs.values()]
                    record = dict(scope=s, cap=cap, ledger=group, part=part)
                    for col in (N, NONLOSS, U, W, UDD, WDD):
                        v = [r[col] for r in rr]
                        # 真盘独立回放中的推算盘是空集，不败率留空，不是0。
                        if any(i is None or pd.isna(i) for i in v):
                            continue
                        a, b = round(v[1]-v[0], 3), round(v[3]-v[2], 3)
                        record.update({f"{col}_差070":a, f"{col}_差076":b, f"{col}_差的变化":round(b-a, 3)})
                    out.append(record)
                # 发布汇总的W保留2位，各分项允许舍入；回撤、比率不可做加法归因。
                if group != "main":
                    for r in refs.values():
                        check(sum(r[group][k][N] for k in parts) == r["main"][N], "分项数量不合")
                        check(abs(sum(r[group][k][W] for k in parts)-r["main"][W]) <= .031, "分项实水不合")
    return pd.DataFrame(out)


def paired_slice(rows, arm):
    """切片只描述输入或同场首选，不声称入选日额度；结算不进入排序。"""
    z = rows.copy()
    z["price_band"] = pd.cut(z.hk_odds, BANDS, right=False).astype(str)
    quarters = (z.line.abs()*4).round()
    check(np.allclose(z.line.abs()*4, quarters), "不是整/半/四分之一线")
    z["geometry"] = np.select([quarters%4 == 0, quarters%4 == 2], ["整", "半"], default="四分之一")
    z["score"] = z[arm]
    return z.groupby(["mcat","price_origin","side_tag","kind","is_half","geometry","price_band"],
                     sort=True,observed=True).agg(contracts=("match_id","size"),fixtures=("match_id","nunique"),
                     ev=("score","mean"),pure=("pure_unit","sum"),W=("pnl_w","sum")).reset_index()


def score_sample(out):
    """唯一已验签的真实 XGB 牌头小样本。全月同场竞选，还原牌/角/球竞争而不是只在牌内排。"""
    cache = ROOT.parent/"euro_football_pipeline_v34_h2h/artifacts/m3_v34_h2h/cache/v4_live_t20_dual_oof.parquet"
    sm = BUS/"v4_cards_push_chart_and_xgb_resid_20261228_01/scratch/smoke1"
    doc = signed(sm/"summary.json", SMOKE)
    w = doc["windows"][0]
    fp = sm/(w+".parquet")
    check(sha(fp) == doc["evidence"][w]["prediction_sha256"] and sha(cache) == DUAL, "样本签名不符")
    d = pd.read_parquet(cache, columns=list(dict.fromkeys(KEY+["season","kickoff_utc","decision_at","label_available_at",
        "mcat","kind","is_half","hk_odds","unit","ev_unit","legal_mask"])),
        filters=[("season","in",["2023-24","2024-25","2025-26"])])
    check(len(d)==184534 and d.match_id.dtype==np.dtype("int64") and d.match_id.nunique()==5247
          and d.price_origin.value_counts().to_dict()=={"observed":89590,"model_derived":94944}
          and not d.duplicated(KEY).any() and d.legal_mask.gt(0).all(), "冻结双树宇宙不符")
    for c in ("kickoff_utc","decision_at","label_available_at"):
        d[c] = pd.to_datetime(d[c], utc=True, format="mixed")
    check(d.decision_at.eq(d.kickoff_utc-pd.Timedelta(minutes=20)).all()
          and d.label_available_at.ge(d.kickoff_utc+pd.Timedelta(minutes=150)).all(), "时钟或成熟不符")
    # 每个开发季固定9月第一波，直接问权威历史分位函数；不读取赛果或重跑已完成的24/36个策略。
    from products.policy import prior_positive_ev_q25
    history=d[["match_id","kickoff_utc","decision_at","label_available_at","hk_odds","ev_unit","price_origin"]].copy()
    history["opportunity_key"]=d.market_key+"|"+d.kind+"|"+d.side_tag+"|"+d.line.astype(float).astype(str)+"|"+d.is_star.astype(str)
    qs=[]
    for season in (2023,2024,2025):
        ts=history.decision_at
        at=ts.loc[ts.dt.year.eq(season)&ts.dt.month.eq(9)].min()
        if pd.isna(at):
            continue
        for sc in SCOPES:
            h=history.loc[ts.lt(at)&(history.price_origin.eq("observed") if sc=="observed_only" else True)]
            for gate in (.70,.76):
                val=prior_positive_ev_q25(h,at,history_maturity="mature_only",history_unit="wave_fixture_best",
                                         history_ev_floor=.02,history_water_min=gate)
                qs.append(dict(scope=sc,utc=at.isoformat(),price_gate=gate,arm=D,prior_best_q25=val))
    pd.DataFrame(qs).to_csv(out/"historical_q25_spot.csv",index=False,encoding="utf-8-sig")
    card = pd.read_parquet(fp, columns=KEY+["window_id","kickoff_utc","decision_at","hk_odds","mcat","pure_unit",D,X]
                           +[X+"_"+p for p in P5], filters=[("season","==","2023-24")])
    check(card.window_id.eq(w).all() and card.mcat.eq("card").all() and not card.duplicated(KEY).any(), "牌头换了宇宙")
    probs = card[[X+"_"+p for p in P5]].to_numpy()
    z = d[d.decision_at.dt.strftime("%Y-%m").eq(w[-7:])].copy()
    # 窗标签按训练器的月份，不以是否出单选场；月界错位必须明报。
    check(set(z.loc[z.mcat.eq("card"),"match_id"]) == set(card.match_id), "窗边界不一致")
    ck = z[z.mcat.eq("card")].set_index(KEY).loc[pd.MultiIndex.from_frame(card[KEY])]
    mask=ck.legal_mask.to_numpy(dtype="int64")[:,None] & (1 << np.arange(5))
    check(len(ck)==len(card)==z.mcat.eq("card").sum() and np.isfinite(probs).all() and (probs>=0).all()
          and np.allclose(probs.sum(axis=1),1,rtol=0,atol=1e-12) and not np.any(probs[mask==0])
          and np.allclose(probs @ UNIT,card[X],rtol=0,atol=2e-15)
          and np.allclose(ck.ev_unit,card[D],rtol=0,atol=2e-15)
          and np.array_equal(ck.hk_odds.to_numpy(),card.hk_odds.to_numpy())
          and np.array_equal(ck.unit.to_numpy(),card.pure_unit.to_numpy())
          and np.array_equal(ck.decision_at.to_numpy(),card.decision_at.to_numpy())
          and np.array_equal(ck.kickoff_utc.to_numpy(),card.kickoff_utc.to_numpy()), "样本不同键/价格/标签/分数")
    z = z.rename(columns={"ev_unit":D,"unit":"pure_unit"}).merge(card[KEY+[X]],on=KEY,how="left",validate="1:1")
    z[X] = z[X].fillna(z[D])
    z["pnl_w"] = settlement_pnl(z.pure_unit,z.hk_odds)
    z["opportunity_key"] = z.market_key+"|"+z.kind+"|"+z.side_tag+"|"+z.line.astype(float).astype(str)+"|"+z.is_star.astype(str)
    frames=[]; tops=[]
    for arm in (D,X):
        frames.append(paired_slice(z[z.mcat.eq("card")],arm).assign(stage="牌候选行，非策略结果",arm=arm))
        for s in SCOPES:
            pool = z if s=="all" else z[z.price_origin.eq("observed")]
            for gate in (.70,.76):
                q = pool[pool.hk_odds.ge(gate)].sort_values(["match_id",arm,"opportunity_key"],
                             ascending=[True,False,True],kind="stable").drop_duplicates("match_id")
                frames.append(paired_slice(q,arm).assign(stage="同场首选，未加分位/容量",arm=arm,scope=s,gate=gate))
                tops.append(dict(scope=s,gate=gate,arm=arm,fixtures=len(q),U=q.pure_unit.sum(),W=q.pnl_w.sum(),
                    card_fixtures=int(q.mcat.eq("card").sum()),card_U=q.loc[q.mcat.eq("card"),"pure_unit"].sum(),
                    card_W=q.loc[q.mcat.eq("card"),"pnl_w"].sum()))
    pd.concat(frames,ignore_index=True).to_csv(out/"sample_price_side_line.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(tops).to_csv(out/"sample_prepolicy.csv",index=False,encoding="utf-8-sig")
    return dict(window=w,rows=len(z),card_rows=len(card),card_fixtures=card.match_id.nunique(),
                source_sha256=doc["evidence"][w]["prediction_sha256"],control_sha256=DUAL,
                note="同窗双树逐强键和牌残差校验；一窗机会层，不能解释31窗最终入选清单。")


def legacy():
    from scripts.v34_phase1a_train import OUT, T20, WINDOWS
    portal = ROOT/"artifacts/v4_phase1b_fusion0fit"
    proof=signed(portal/"complete.json",FUSION)
    inputs=signed(portal/"input_sha256.json",proof["outputs"]["input_sha256.json"])
    check(proof["windows"]==31 and proof["rows"]==184534 and proof["fixtures"]==5247 and proof["alignment_delta"]==0, "31窗冻结对账不符")
    observed=[]; missing=[]
    for fn,digest in inputs.items():
        loc=Path(fn)
        if loc.name not in ("TT-S.parquet","predictions.parquet"):
            continue
        w=loc.parent.name
        path=(OUT if w in WINDOWS else ROOT/"artifacts/v4_phase1b_live31w/tt_s_only")/w/loc.name
        if not path.exists():
            missing.append(w)
            continue
        check(sha(path)==digest,w+": frozen legacy hash")
        a=pd.read_parquet(path,columns=["match_id","score_raw","clock",*P5],
                          filters=[("arm","==",LEG),("season","==",w.split("_")[0])])
        check(len(a)>0 and a.match_id.dtype==np.dtype("int64") and a.clock.eq(T20).all()
              and a[P5].isna().all().all() and np.isfinite(a.score_raw).all(), "旧臂合同已改变，请重审")
        observed.append(dict(window=w,n=len(a),outside=int(a.score_raw.abs().gt(1).sum()),
                             lo=float(a.score_raw.min()),hi=float(a.score_raw.max())))
    check(len(observed)+len(missing)==31,"缺少原31窗签名")
    return dict(past_signed=dict(windows=31,fixtures=5247,rows=184534),direct_checks=observed,unavailable=missing,
                published_score="score_raw_odd; cal-tail SD-normalized/clipped; NOT E[Unit]",
                adapter="No identified signed strict-T20 pre-window E[Unit] map. Historical J1 settlement head has a different base; its ev is HK-water not pure Unit.",
                action="12 numeric rows withheld; neutral ranks remain available in archived Phase1B, not mixed into P19/P11.")


def stress():
    folder=ROOT/"model/artifacts/datasets"
    f=folder/"big5_v32_live_t20_train_clean.parquet"
    cols=["match_id","decision_as_of_utc","live_cutoff_utc","kickoff_utc","quote_time","snapshot_id","price_origin"]
    # 不读标签、收益或任何预测；压力季既不拟合，也不据此选择修法。
    x=pd.read_parquet(f,columns=cols,filters=[("season","==","2026-27")])
    for c in cols[1:5]:
        x[c]=pd.to_datetime(x[c],utc=True,format="mixed",errors="coerce")
    cutoff=x.kickoff_utc-pd.Timedelta(minutes=20)
    market=ROOT/"artifacts/m3_strategy_conv/track_f/candidate_live"
    r=json.loads((market/"candidate_live_receipt.json").read_bytes())
    manifest=signed(market/"model_manifest.json", r["model_asset_id"])["frozen_learned_assets"]
    declared=dict(manifest["feature_schema"])
    schema=pq.read_schema(f)
    unavailable=[col for col in declared if col not in schema.names]
    wrong_dtype={col:[str(schema.field(col).type.to_pandas_dtype().__name__),dt] for col,dt in declared.items()
                 if col in schema.names and str(schema.field(col).type.to_pandas_dtype().__name__)!=dt}
    features=manifest["feature_generators"]["F14"]
    check(sha(market/features["path"])==features["sha256"],"F14 SHA不同")
    pr=manifest["learned_prior"]["asset"]
    check(sha(market/pr["path"])==pr["sha256"],"历史先验SHA不同")
    weights=manifest["model_weights"]
    intact=[k for k,i in weights.items() if (market/i["path"]).is_file() and sha(market/i["path"])==i["sha256"]]
    original=ROOT/"artifacts/m3_mic/m3_h2h_14d/models/big5_live_B04_B_42.json"
    old=json.loads(original.read_bytes())
    blockers=json.loads((original.parent.parent/"h2h_14d_receipt.json").read_bytes())["blocked_items"]
    check(x.match_id.dtype==np.dtype("int64") and len(x)>0 and r["used_exposure_for_fit"] is False
          and pd.Timestamp(r["fit_cutoff_utc"])<pd.Timestamp("2026-07-01",tz="UTC")
          and pd.Timestamp(r["max_ready_utc"])<pd.Timestamp(r["fit_cutoff_utc"]), "特征/冻结身份变化")
    return dict(role="read_only_stress",season="2026-27",rows=len(x),fixtures=x.match_id.nunique(),
                strict_decision_rows=int((x.live_cutoff_utc.eq(cutoff)&x.decision_as_of_utc.eq(cutoff)).sum()),
                quoted_by_cutoff=int(x.quote_time.le(cutoff).sum()),missing_quote=int(x.quote_time.isna().sum()),
                after_cutoff=int(x.quote_time.gt(cutoff).sum()),missing_snapshot_id=int(x.snapshot_id.isna().sum()),
                input_path=str(f),result_columns_read=[],predicted=0,
                frozen_schema_missing_columns=unavailable,frozen_schema_dtype_mismatch=wrong_dtype,
                frozen_F14_sha256=features["sha256"],frozen_historical_prior_sha256=pr["sha256"],
                D_weights_sha_ok=intact,D_weights_expected=len(weights),D_cutoff=r["fit_cutoff_utc"],
                D_model_asset_id=r["model_asset_id"],D_train_source_sha256=r["source_data_sha256"],
                other_14day_weight_clock=old["training_input_clock"],
                prior_14day_feature_proof=blockers.get("full_candidate_features_proven"),
                missing=["signed row-level strict feature lineage incl XI availability/F14 and mature policy-history binding",
                         "frozen pre-July full card head, prior transform and feature contract matching C_resid_reg_xgb",
                         "strict L-TT-S model/scalers and E[Unit] adapter"],
                verdict="BLOCKED: 0 stress picks evaluated; no outcome read, no manufactured zero return")


def full_diagnostics(out):
    """仅在原始冻结源恢复后。新增无日上限对照，不重跑既有24/36格；不能从它推断哪一单是原策略所选。"""
    from scripts import v4_fullmarket_online_replay as r
    g,_,_=r.load_inputs()
    split=[]; counts=[]
    for sc in SCOPES:
        pool=g if sc=="all" else g[g.price_origin.eq("observed")]
        for gate in (.70,.76):
            for arm in (D,X):
                q,waves=r.replay(pool,arm,gate,2**20,include_wave_receipts=False)
                split.append(paired_slice(q,arm).assign(scope=sc,gate=gate,arm=arm,stage="成熟分位，无日容量"))
                counts.append(dict(scope=sc,gate=gate,arm=arm,waves=waves,n=len(q),U=q.pure_unit.sum(),W=q.pnl_w.sum()))
    pd.concat(split,ignore_index=True).to_csv(out/"full_uncapped_detail.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(counts).to_csv(out/"full_uncapped_summary.csv",index=False,encoding="utf-8-sig")


def run(out, full=False):
    t=time.perf_counter(); out=Path(out); out.mkdir(exist_ok=False,parents=True)
    src,obj=archived(); cells,main=matrix(obj)
    main.to_csv(out/"main.csv",index=False,encoding="utf-8-sig")
    signed_bridges(cells).to_csv(out/"bridge.csv",index=False,encoding="utf-8-sig")
    print("[1/4] 24个历史结果分市场、盘源、容量对账；12格无合法标尺留空",flush=True)
    old=legacy(); print(f"[2/4] 31窗历史回执；本机逐字节复核 {len(old['direct_checks'])} 窗",flush=True)
    sample=score_sample(out); print(f"[3/4] 独立样本：{sample['card_rows']}条牌盘，未冒充策略入选",flush=True)
    sealed=stress()
    if full:
        full_diagnostics(out)
    import psutil
    mem=psutil.Process().memory_info()
    doc=dict(status="PARTIAL",source=str(src),source_sha256=sha(src),baseline_receipt_sha256=ORIG,
             historical_reference=obj["inputs"],verified_legacy=old,observed_sample=sample,stress=sealed,
             new_replays=8 if full else 0,baseline_replays=0,fits=0,full_uncapped=full,
             wall_sec=round(time.perf_counter()-t,3),peak_rss_mib=round(getattr(mem,"peak_wset",mem.rss)/2**20,1),
             outputs={p.name:sha(p) for p in sorted(out.glob("*.csv"))})
    (out/"receipt.json").write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[4/4] 写出36行×15列；压力季只查时间元数据，未计算成绩。{doc['wall_sec']:.1f}s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--full-inputs-restored",action="store_true",help="仅在已还原31窗原件后追加8格冻结的无日容量诊断")
    a=p.parse_args();run(a.out,a.full_inputs_restored)

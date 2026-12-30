"""Fixed 26/27 Early stress only; no fit, tuning, or use to choose release. Reports historical reconstruction."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import time

os.environ.setdefault("V4_RESEARCH_ROOT","D:/euro_football_pipeline")
from scripts import v4_early_dual_devonly as early
from scripts import v4_early43f_freeze as freezer
from verification.live_cutover import early_assets, early_config, recipe, CUTOFF
from prediction.frozen_live_heads import predict, UNIT
from products.policy import select_v4_online, _FIVE_P
from products.settlement import settlement_pnl
import pandas as pd
import numpy as np

FULL_SHA="4518ed210f0b892628877e39850a9059c66437095bc40b500579c735d660a85d"
METADATA=["match_id","market_key","side_tag","line","is_half","is_star","season","kind","mcat","market",
          "price_origin","hk_odds","kickoff_utc","cutoff_1900_utc","decision_as_of_utc","six_feature_cutoff_utc",
          "quote_time","team_played_min","pair_id","eff_line","opp_hk_odds","quote_bookmaker","quote_timing",
          "source_bookmaker","snapshot_id"]
KEY=["match_id","market_key","side_tag","line","price_origin"]
YEARS=("2023-24","2024-25","2025-26")


def source(path):
    if freezer.file_sha(path)!=FULL_SHA:
        raise ValueError("different Early pressure source; do not silently replace it")
    cols=early_config()["features"]
    frame=pd.read_parquet(path,columns=list(dict.fromkeys(cols+METADATA)),filters=[("season","==","2026-27")])
    if frame.match_id.dtype!=np.int64 or frame.match_id.le(0).any() or frame.duplicated(KEY).any():
        raise ValueError("invalid pressure denominator keys")
    for name in ("kickoff_utc","cutoff_1900_utc","decision_as_of_utc","six_feature_cutoff_utc","quote_time"):
        frame[name]=pd.to_datetime(frame[name],utc=True,format="mixed")
    at=(frame.kickoff_utc-pd.Timedelta(hours=4)).dt.normalize()+pd.Timedelta(hours=11)
    valid=at.eq(frame.cutoff_1900_utc)&at.eq(frame.decision_as_of_utc)&at.eq(frame.six_feature_cutoff_utc)&frame.quote_time.le(at)&at.lt(frame.kickoff_utc)&at.ge(CUTOFF)
    known=frame.price_origin.isin(("observed","model_derived")) & frame.market_key.isin(early.b4.base.ALL20)
    valid &= known
    g=frame.loc[valid].copy()
    if not g.price_origin.eq("model_derived").eq(g.is_star.eq(1)).all():
        raise ValueError("quote origin and derived status disagree")
    if g.empty:
        raise ValueError("no causal pressure rows")
    g["decision_at"]=g["_decision"]=g.cutoff_1900_utc
    g["side"]=g.side_tag;g["market"]=g.market_key
    report=dict(source_sha=FULL_SHA,source_rows=len(frame),source_fixtures=int(frame.match_id.nunique()),
                usable_rows=len(g),usable_fixtures=int(g.match_id.nunique()),excluded=int((~valid).sum()),
                excluded_unknown_or_outside_all20=int((~known).sum()),
                earliest=str(g.decision_at.min()),latest=str(g.decision_at.max()),
                boundary="point-in-time checks on historical reconstruction, not independent real captured production")
    return g,report


def tagged(g):
    g=g.copy().reset_index(drop=True)
    # Parquet-derived provenance can be a list of actual contributors. Make it hashable without dropping source or conflating sets.
    if "source_bookmaker" in g:
        g["source_bookmaker"]=g.source_bookmaker.map(lambda x:tuple(x.tolist()) if isinstance(x,np.ndarray) else tuple(x) if isinstance(x,list) else x)
    g["opportunity_key"]=g.market_key+"|"+g.kind+"|"+g.side_tag+"|"+g.line.astype(str)+"|"+g.is_star.astype(str)
    g["sales_day"]=(g.decision_at-pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
    g["ev_unit"]=g[list(_FIVE_P)].to_numpy()@UNIT
    g["pure_unit"]=g.unit
    g["pnl_w"]=settlement_pnl(g.unit,g.hk_odds)
    g["eligible"]=g.legal_mask.gt(0)
    g["unbeaten"]=g.unit.ge(0)
    g["hit"]=g.unit.gt(0)
    return g


def evaluate(g,cfg,scope):
    pool=g if scope=="all" else g.loc[g.price_origin.eq("observed")]
    return select_v4_online(pool,include_wave_receipts=False,**cfg["selection"])[0]


def numbers(z,weeks):
    # Same daily real-water/pure-unit cumulative drawdown and losing-day definitions as the shared report.
    from scripts import v4_live_policy_tighten as tab
    s=tab.stats(z)
    return dict(s,weekly=len(z)/max(1,weeks))


def legacy_reference(weeks):
    """Historical pre-existing anchor, explicitly not strict new 43F denominator."""
    f=early.ROOT/"artifacts/m3_v34_h2h/p0/h11_five_dim_scorecard_clean.csv"
    if freezer.file_sha(f)!="650bae7728eb358b737d7826de5600eccb1a9cd23b8c7fce5d3dc754bbd2c0d4":
        raise ValueError("legacy reference digest changed")
    d=pd.read_csv(f)
    r=d.loc[d["product"].eq("V3.4_Early_Active")]
    if len(r)!=1: raise ValueError("legacy reference ambiguous")
    r=r.iloc[0]; pct=lambda x:round(float(x)*100,2)
    return ["V3.4 Early历史复刻（旧底表；非严格同母集）",int(r.n),round(r.n/weeks,2),None,None,
            " / ".join(f"{pct(r[m]):.1f}%" for m in ("goal_share","corner_share","card_share")),
            r.mean_hk_odds,pct(r.unbeaten_rate),pct((r.state_hw_rate+r.state_fw_rate)/(1-r.state_push_rate)),
            r.unit_total,r.max_dd_unit,r.water_total,pct(r.water_total/r.n),f"{int(r.longest_black_streak)} / {int(r.longest_losing_sales_days)}d",
            "BLOCKED: no signed V3.4 early pressure roster"]


def metrics_row(name,dev,stress,weeks):
    d=numbers(dev,weeks)
    n=max(1,len(dev))
    pct=lambda x:round(float(x)*100,2) if x is not None else None
    if stress is None:
        tail="BLOCKED: no signed V3.4 early pressure picks"
    else:
        s=numbers(stress,1)
        tail=f"{len(stress)} · {s['pure']:+.1f}U / {s['w']:+.2f}W"
    return [name,len(dev),round(d["weekly"],2)," / ".join(f"{pct(dev.season.eq(y).sum()/n):.1f}%" for y in YEARS),
            " / ".join(f"{dev.loc[dev.season.eq(y),'pure_unit'].sum():+.1f}" for y in YEARS),
            " / ".join(f"{pct(dev.mcat.eq(y).sum()/n):.1f}%" for y in ("goal","corner","card")),
            round(d["odds"],4) if d["odds"] is not None else None,pct(d["unb"]),pct(d["hit"]),d["pure"],d["dd"],round(d["w"],2),
            pct(d["roi"]),f"{d['loss']} / {d['days']}d",tail]


def validate_v34(path,digest,source_frame,stress):
    # Caller supplies independent already-selected V3.4 roster, not a made-up expected Unit calibration.
    if freezer.file_sha(path)!=digest:
        raise ValueError("V3.4 roster digest mismatch")
    z=pd.read_parquet(path).reset_index(drop=True)
    src=source_frame.set_index(KEY,verify_integrity=True)
    if z.match_id.dtype!=np.int64 or z.match_id.duplicated().any():
        raise ValueError("V3.4 roster invalid")
    aligned=src.loc[pd.MultiIndex.from_frame(z[KEY])].reset_index()
    if not (aligned.hk_odds.eq(z.hk_odds).all() and aligned.unit.eq(z.unit).all()
            and aligned.decision_at.eq(pd.to_datetime(z.decision_at,utc=True,format="mixed")).all()):
        raise ValueError("V3.4 roster different quote, settlement or clock")
    in_period=aligned.season.eq("2026-27") if stress else aligned.season.isin(YEARS)
    if not in_period.all():
        raise ValueError("V3.4 season mismatch")
    return aligned


def main():
    a=ArgumentParser(__doc__);a.add_argument("--assets",type=Path);a.add_argument("--manifest-sha")
    a.add_argument("--out",type=Path);a.add_argument("--check-input",action="store_true")
    a.add_argument("--v34-dev",type=Path);a.add_argument("--v34-dev-sha")
    a.add_argument("--v34-stress",type=Path);a.add_argument("--v34-stress-sha")
    args=a.parse_args()
    ts=time.monotonic()
    full=early.DATA.parent/"big5_early1900_v2_full.parquet"
    pressure,receipt=source(full)
    print(json.dumps(receipt,ensure_ascii=False),flush=True)
    if args.check_input: return
    if not args.assets or not args.manifest_sha or not args.out or args.out.exists():
        a.error("explicit production frozen assets, digest and NEW output path required")
    rid,cfg=recipe("early",args.manifest_sha)
    bundle=early_assets(args.assets,rid)
    b4=early.b4
    t=b4.enrich(b4.contract_quotes(pressure),early.MEMBERS[0][0])
    bits=b4.geometry(t)[2]
    p=predict(t,bundle["columns"],bundle["dual"],None,bits)
    if p.shape!=(len(t),5) or not np.isfinite(p).all() or (p<0).any() or p[(bits[:,None]&(1<<np.arange(5)))==0].any():
        raise ValueError("illegal five-state pressure distribution")
    # Only after predictions join the separately persisted mature outcomes.
    labels=pd.read_parquet(full,columns=KEY+["unit","label_available_at"],filters=[("season","==","2026-27")]).set_index(KEY,verify_integrity=True)
    aligned=labels.loc[pd.MultiIndex.from_frame(t[KEY])]
    t["label_available_at"]=pd.to_datetime(aligned.label_available_at,utc=True,format="mixed").to_numpy()
    t["unit"]=aligned.unit.to_numpy()
    if not t.unit.isin(UNIT).all() or not (pd.to_datetime(t.label_available_at,utc=True)>=t.kickoff_utc+pd.Timedelta(minutes=150)).all():
        raise ValueError("missing/immature pressure labels; no fabricated zero")
    t["legal_mask"]=bits;t[list(_FIVE_P)]=p
    stress=tagged(t)
    print(f"[{time.strftime('%H:%M:%S')}] [1/3] 压力季已完成固定预测并连接结算 | {time.monotonic()-ts:.1f}s",flush=True)
    from scripts.v4_push65_early_cards import signatures
    # Archived signed 31-window forecasts are distinct from the newly frozen model; no in-sample full-fit backfill.
    research_cfg=b4.base.load_config(early.CODE/"configs/research_base_v1.yaml")
    dev0=signatures(early.DEST,bundle["columns"],research_cfg)
    for c in ("decision_at","kickoff_utc","label_available_at"):
        dev0[c]=pd.to_datetime(dev0[c],utc=True,format="mixed")
    dev=tagged(dev0)
    weeks=pd.to_datetime(dev.sales_day).dt.to_period("W-SUN").nunique()
    selected={pool:(evaluate(dev,cfg,pool),evaluate(stress,cfg,pool)) for pool in ("all","observed")}
    print(f"[{time.strftime('%H:%M:%S')}] [2/3] 开发/压力季独立同规则重放 | {time.monotonic()-ts:.1f}s",flush=True)
    rows=[metrics_row("Early43F 固定43列双树镜像/前4轮停推",*selected["all"],weeks)]
    guard=[]
    for label,pool,picks in (("Early43F","observed",selected["observed"]),):
        d,s=picks
        for season,z in (("Dev31",d),("2026-27",s)):
            m=numbers(z,1);guard.append([label+"/"+season,len(z),m["unb"],m["pure"],m["w"],m["roi"]])
    if args.v34_dev and args.v34_dev_sha:
        legacy=validate_v34(args.v34_dev,args.v34_dev_sha,dev,False)
        previous=validate_v34(args.v34_stress,args.v34_stress_sha,stress,True) if args.v34_stress and args.v34_stress_sha else None
        rows.append(metrics_row("V3.4 原策略独立签名选单",legacy,previous,weeks))
        for season,z in (("Dev31",legacy),("2026-27",previous)):
            if z is not None:
                m=numbers(z.loc[z.price_origin.eq("observed")],1);guard.append(["V3.4 已选真盘/"+season,m["n"],m["unb"],m["pure"],m["w"],m["roi"]])
    else:
        rows.append(legacy_reference(weeks))
    from scripts.v4_cards_stress_2627 import NEW
    args.out.mkdir(parents=True)
    pd.DataFrame(rows,columns=NEW).to_csv(args.out/"main15.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(guard,columns=["方案/时期","注数","不败率(比例)","纯单位净收益","按报价结算净收益","实际ROI(比例)"]).to_csv(args.out/"observed6.csv",index=False,encoding="utf-8-sig")
    receipt.update(fits=0,release=rid,illegal_mass=0.,no_selection_use=True,
                   stress_warmup="empty same-release history initially; only mature rolling stress observations later",
                   v34="signed comparable roster" if args.v34_dev and args.v34_stress else "BLOCKED missing independently signed roster",
                   metrics={k:{"development":numbers(d,weeks),"pressure":numbers(s,1)} for k,(d,s) in selected.items()},
                   seconds=time.monotonic()-ts)
    (args.out/"receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[{time.strftime('%H:%M:%S')}] [3/3] 压力报告完成 | {time.monotonic()-ts:.1f}s",flush=True)


if __name__=="__main__":main()

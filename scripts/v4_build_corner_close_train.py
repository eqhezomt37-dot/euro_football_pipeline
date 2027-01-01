"""Dev-only Bet365 corner Close quote/settlement audit.

A contract audit is NOT a training feature table. Full training replay needs a
Dev-scoped authoritative history builder; do not publish rows with stale tgt_*/F14.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from core.common import open_readonly_db, normalize_season
from core.settlement import load_finished_fixtures, settle_contract_unit
from core.unified_quotes import _titan_hk_to_decimal, stable
from model.features.v2_prematch import valid_v4_quote
from app.v4_raw_wave import markets
from scripts.v4_t20_quote_source import parents, quote_map
from scripts import v4_clean_rebuild_6w as runner

NATIVE = ("corner_asian", "corner_line", "corner_line_half")
ALL_CORNER = frozenset((*NATIVE, "corner_asian_half", "away_corner_ft", "away_corner_h1",
                        "home_corner_ft", "home_corner_h1"))
KEY = ["match_id", "market_key", "side_tag"]
DEVS = runner.DEV_SEASONS
U = np.array([-1., -.5, 0., .5, 1.])


def close_values(key, line, first, second, titan=False):
    try:
        ln=float(line)*(-1 if titan and key=="corner_asian" else 1)
        a,b=(_titan_hk_to_decimal(float(first)),_titan_hk_to_decimal(float(second))) if titan else (float(first),float(second))
        if not valid_v4_quote("hcap" if key=="corner_asian" else "total",ln,a,b):
            return None
        x,y=("home","away") if key=="corner_asian" else ("over","under")
        return {"line":ln,x:a,y:b}
    except (TypeError,ValueError,OverflowError):
        return None


def read_close_sources(db, sub, ids, marks, counts):
    quote={i:{} for i in ids}
    seen=set()
    for fid,blob in db.execute(f"SELECT fixture_id,bet365_json FROM fixture_odds WHERE fixture_id IN ({marks})",ids):
        runner.need(fid not in seen,"重复Bet365主报价身份");seen.add(fid)
        raw=json.loads(blob or "{}")
        runner.need(isinstance(raw,dict),"无效Bet365赔率对象")
        for k in NATIVE:
            data=(raw.get(k) or {}).get("closing") or {}
            first,second=("home","away") if k=="corner_asian" else ("over","under")
            v=close_values(k,data.get("line"),data.get(first),data.get(second))
            if v is not None:quote[fid][k]=(None,v,"Bet365_closing","untimed_close")
    # Do not query Crown at all. Only absent/unusable main-market closes use the named 365 fallback.
    candidates={}
    meta=sub.set_index("match_id")
    fields="corner_ah_close_line,corner_ah_close_h,corner_ah_close_a,corner_ou_close_line,corner_ou_close_o,corner_ou_close_u,corner_ou_half_close_line,corner_ou_half_close_o,corner_ou_half_close_u"
    for fid,book,season,league,kickoff,*values in db.execute(
        f"SELECT fivedollar_id,bookmaker,season,league,kickoff_utc,{fields} FROM titan_corner_odds WHERE fivedollar_id IN ({marks}) AND bookmaker LIKE '36%'",
        list(map(str,ids))):
        fid=int(fid);runner.need(str(book).startswith("36"),"禁止非365补源")
        # Match ID + season/league/clock must identify the same physical fixture.
        if (normalize_season(season)!=meta.loc[fid,"season"] or league!=meta.loc[fid,"league"]
            or pd.Timestamp(kickoff)!=meta.loc[fid,"kickoff_utc"]):
            counts["titan_identity_quarantined"]+=1;continue
        for i,k in enumerate(NATIVE):
            if k in quote[fid]:continue
            v=close_values(k,*values[i*3:i*3+3],titan=True)
            if v is not None:candidates.setdefault((fid,k),set()).add(json.dumps(v,sort_keys=True))
    for (fid,key),vals in candidates.items():
        if len(vals)!=1:counts["titan_conflicting_close"]+=1;continue
        quote[fid][key]=(None,json.loads(next(iter(vals))),"Titan_365_closing","untimed_close")
    for q in quote.values():
        for k in NATIVE:
            counts[(q[k][2]+":"+k) if k in q else ("missing:"+k)]+=1
    return quote


def rows_at(fid, q, kickoff, cutoff, ready, facts, native_only=False):
    out=[]
    if native_only:
        candidates=[dict(market_key=k,side=side,line=(-v["line"] if k=="corner_asian" and side=="away" else v["line"]),
                         hk_odds=v[side]-1.,price_origin="observed")
                    for k,(_,v,_,_) in q.items() for side in (("home","away") if k=="corner_asian" else ("over","under"))]
    else:
        candidates=markets(quote_map(q))
    for row in candidates:
        k=row["market_key"]
        if k not in ALL_CORNER:continue
        is_half=k.endswith("_half") or k.endswith("_h1")
        kind="hcap" if "asian" in k else "total" if k in NATIVE else "team_total";star=k not in NATIVE;ps=parents(k,q)
        runner.need(bool(ps) and all(i in q for i in ps),"临盘派生缺父盘")
        line=round(float(row["line"])*4)/4
        st=settle_contract_unit(facts,{"exec_line":line},
                 {"market_key":k,"mcat":"corner","kind":kind,"side_tag":row["side"],"is_half":is_half})[0]
        if st is None or not np.isfinite(st):continue
        runner.need(st in U,"非法角球结算")
        src={x:q[x][2] for x in ps};dig={x:stable(q[x][1]) for x in ps}
        out.append(dict(match_id=np.int64(fid),market_key=k,side_tag=row["side"],side=row["side"],line=line,
                        hk_odds=row["hk_odds"],kind=kind,mcat="corner",is_half=int(is_half),is_star=int(star),
                        price_origin=row["price_origin"],quote_time=None,quote_timing="untimed_close_training_audit_only",
                        parent_sources=json.dumps(src,sort_keys=True),parent_values_sha256=stable(dig),
                        source_bookmaker=q[ps[0]][2] if k in NATIVE else "model_derived",
                        has_crown_parent=False,kickoff_utc=kickoff,t20_decision_at=cutoff,label_available_at=ready,
                        unit=float(st)))
    return out


def scope_ids(db, selected):
    # Only fixture IDs explicitly drawn from the seven signed Dev seasons; verify DB identity before reading labels.
    for start in range(0,len(selected),300):
        sub=selected.iloc[start:start+300];ids=list(map(int,sub.match_id));marks=",".join("?" for _ in ids)
        meta={int(fid):(normalize_season(season),pd.Timestamp(ko),status) for fid,season,ko,status in db.execute(
            f"SELECT fixture_id,season,kickoff_utc,status FROM fixtures WHERE fixture_id IN ({marks})",ids)}
        runner.need(len(meta)==len(ids),"授权开发场次有缺失")
        for fid,ss,ko in sub[["match_id","season","kickoff_utc"]].itertuples(index=False,name=None):
            prior=meta[int(fid)]
            runner.need(prior[0]==ss and prior[1]==ko and prior[2].lower()=="finished" and ss in DEVS,
                        "授权开发场次与源库身份不符")
        yield sub,ids,marks


def summarize(base, close, fixtures):
    both=base.merge(close,on=KEY,how="outer",indicator=True,suffixes=("_t20","_close"),validate="one_to_one")
    rows=[]
    for season in sorted(fixtures.season.unique()):
        ids=fixtures.loc[fixtures.season.eq(season),"match_id"]
        for k in NATIVE:
            g=both.loc[both.match_id.isin(ids)&both.market_key.eq(k)]
            common=g[g._merge.eq("both")]
            # Both sides contribute to water; line and coverage counted once per fixture.
            one=common[common.side_tag.isin(("home","over"))]
            same=one.line_t20.eq(one.line_close)
            w=(common.hk_odds_close-common.hk_odds_t20).abs()
            rows.append(dict(season=season,market=k,fixtures=len(ids),
                t20_fixtures=g.loc[g._merge.ne("right_only"),"match_id"].nunique(),
                close_fixtures=g.loc[g._merge.ne("left_only"),"match_id"].nunique(),
                common_fixtures=len(one),same_line_count=int(same.sum()),same_line_rate=float(same.mean()) if len(one) else None,
                line_mae=float((one.line_close-one.line_t20).abs().mean()) if len(one) else None,
                water_abs_p50=float(w.quantile(.5)) if len(w) else None,water_abs_p90=float(w.quantile(.9)) if len(w) else None,
                changed_unit_rows=int(common.unit_t20.ne(common.unit_close).sum()),
                missing_close_fixtures=g.loc[g._merge.eq("left_only"),"match_id"].nunique(),
                newly_closed_fixtures=g.loc[g._merge.eq("right_only"),"match_id"].nunique()))
    return rows


def run(source, database, out, limit=None, native_only=False):
    source=Path(source).resolve();out=Path(out).resolve()
    runner.need(source.name=="rows.parquet" and source.parent.name=="dev","只接受开发季签名底表")
    runner.need(not out.is_relative_to(runner.MAIN.resolve()) and not out.is_relative_to(runner.ROOT.resolve()),
                "不得写主仓/工作树")
    rec=json.loads((source.parent/"receipt.json").read_bytes());runner.validate_builder(rec,"dev")
    runner.need(rec["schema"]==runner.STRICT and rec["files"]["rows.parquet"]==runner.sha(source)
                and not rec["probe"] and rec["science_fits"]==0,"严格开发表签名不符")
    cols=["match_id","season","league","kickoff_utc","_decision","decision_at","_ready","label_available_at",
          "market_key","mcat","kind","is_half","side_tag","line","hk_odds","unit","quote_time","has_titan_close_parent","has_crown_parent"]
    raw=pd.read_parquet(source,columns=cols);runner.flags(raw,"dev")
    runner.need(len(raw)==rec["rows"] and not raw.has_titan_close_parent.any() and not raw.has_crown_parent.any()
                and raw.quote_time.le(raw._decision).all(),"主表并非严格T20")
    fixtures=raw[["match_id","season","league","kickoff_utc","_decision","_ready"]].drop_duplicates()
    runner.need(not fixtures.match_id.duplicated().any(),"严格表比赛时钟冲突")
    if limit:
        fixtures=fixtures.assign(rank=fixtures.match_id.map(lambda i:hashlib.sha256(f"close-audit:{i}".encode()).hexdigest()))
        # Stratify deterministically across seven Dev seasons, round-robin to fill exact budget.
        fixtures=fixtures.sort_values(["season","rank"]);fixtures["turn"]=fixtures.groupby("season").cumcount()
        fixtures=fixtures.sort_values(["turn","season"]).head(limit)
    selected=(raw.match_id.isin(fixtures.match_id)&raw.mcat.eq("corner"))
    if native_only:selected &= raw.market_key.isin(NATIVE)
    expected=raw.loc[selected,KEY+["line","hk_odds","unit","quote_time"]].copy()
    runner.need(not expected.duplicated(KEY).any(),"原表业务键重复")
    out.mkdir(parents=True,exist_ok=True)
    runner.need(not (out/"close_vs_t20_audit.json").exists(),"诊断目录已有回执，另选路径")
    count=Counter();new=[];verified=0;begin=time.monotonic()
    original=raw.loc[selected]
    with closing(open_readonly_db(database)) as db:
        runner.need(db.execute("PRAGMA query_only").fetchone()==(1,),"SQLite 必须只读")
        done=0
        for sub,ids,marks in scope_ids(db,fixtures):
            facts=load_finished_fixtures(db,ids);runner.need(len(facts)==len(ids),"完赛事实缺失")
            q=read_close_sources(db,sub,ids,marks,count)
            # Same authoritative facts, first independently confirm the existing signed T20 settlements.
            for row in original.loc[original.match_id.isin(ids)].itertuples(index=False):
                st=settle_contract_unit(facts[str(row.match_id)],{"exec_line":row.line},
                         {"market_key":row.market_key,"mcat":"corner","kind":row.kind,
                          "side_tag":row.side_tag,"is_half":row.is_half})[0]
                runner.need(st==row.unit,"严格表原线结算 A/A 不一致");verified+=1
            for fid,ko,cut,ready in sub[["match_id","kickoff_utc","_decision","_ready"]].itertuples(index=False,name=None):
                new+=rows_at(fid,q[fid],ko,cut,ready,facts[str(fid)],native_only)
            done+=len(ids);print(f"[{time.strftime('%H:%M:%S')}] [{done}/{len(fixtures)}] 角球报价与结算",flush=True)
    b=pd.DataFrame(new);runner.need(len(b)>0 and verified==len(expected),"角球合约为空或原线A/A不足")
    mask=runner.b4.geometry(b)[2];y=np.searchsorted(U,b.unit.to_numpy())
    runner.need(((mask&(1<<y))!=0).all() and not b.duplicated(KEY).any(),"临盘五态格点或身份失败")
    pair=b.groupby(["match_id","market_key"])
    runner.need(pair.size().eq(2).all() and pair.unit.sum().eq(0).all(),"临盘双边缺失/结算非对称")
    b["legal_mask"]=mask
    aa=dict(original=len(expected),replayed_authoritative_settlement=verified,same_units=True,
            quote_baseline="signed strict7_v7 only; no new tick scan")
    b["quote_time"]=pd.to_datetime(b.quote_time,utc=True);b["match_id"]=b.match_id.astype(np.int64)
    b=b.merge(fixtures[["match_id","season"]],on="match_id",validate="many_to_one")
    path=out/"close_contract_audit.parquet";b.to_parquet(path,index=False)
    rpt=dict(status="AUDIT_ONLY",training_ready=False,reason="未重新构建盘口历史及 F09/F14 等价特征；不得作训练底表",
             scope="100-fixture audit" if limit else "seven Dev seasons",native_only=native_only,source_sha256=runner.sha(source),
             fixtures=len(fixtures),fit_count=0,aa=aa,counters=dict(count),
             clock=dict(untimed_rows=len(b),verified_t20_rows=0,decision_anchor="original strict T20, never quote clock",
                        true_quote_timestamp=None),
             source="fixture_odds.bet365_json closing first; Titan 36* only as fallback; unknown quote timestamp",
             rows_close=len(b),by_season=summarize(expected,b,fixtures),
             close_audit_sha256=runner.sha(path),seconds=time.monotonic()-begin)
    (out/"close_vs_t20_audit.json").write_text(json.dumps(rpt,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding="utf-8-sig")
    print("AUDIT ONLY",rpt["fixtures"],rpt["rows_close"],"seconds",round(rpt["seconds"],2),"A/A",aa,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--database",type=Path,required=True)
    ap.add_argument("--audit-out",type=Path,required=True)
    ap.add_argument("--limit",type=int)
    ap.add_argument("--native-only",action="store_true",help="全季极速三原生盘口对账；不构造派生训练特征")
    a=ap.parse_args()
    runner.need(a.limit is None or 1<=a.limit<=100,"短时验货不超过100场")
    run(a.source,a.database,a.audit_out,a.limit,a.native_only)

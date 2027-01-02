"""Dev-only Bet365 corner Close quote/settlement audit.

A contract audit is NOT a training feature table. The separate scoped replay
path must pass complete authoritative T20 feature A/A before signing Close training.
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


def replay_preflight(source, database, out):
    """可证伪权威重放：仅允许签名 rows 场次，绝不扩查 roster-only 赛果。
    这不是全特征训练资产，任一 A/A 失败都禁止将本回执作为正式重放。
    """
    from collections import defaultdict
    from datetime import timedelta
    from core.unified_quotes import NATIVE as NATIVE9
    from model.features.match_spine import _norm_team, load_display_names
    from model.features.v3_common import compute_schedule_load
    from model.features.water_lines import derive_market_eff_lines, de_vig_prob
    source=Path(source).resolve();folder=source.parent;out=Path(out).resolve()
    runner.need(source.name=="rows.parquet" and folder.name=="dev" and
                not out.is_relative_to(runner.MAIN.resolve()) and not out.is_relative_to(runner.ROOT.resolve()),"只允许独立开发诊断")
    rec=json.loads((folder/"receipt.json").read_bytes());runner.validate_builder(rec,"dev")
    runner.need(rec["schema"]==runner.STRICT and runner.sha(source)==rec["files"]["rows.parquet"]
                and runner.sha(folder/"roster.parquet")==rec["files"]["roster.parquet"],"签名开发表不符")
    # Metadata-only season preflight before reading any actual fields.
    ss=pd.read_parquet(source,columns=["season"]);runner.need(set(ss.season)==DEVS,"非开发季，拒读")
    cols=["match_id","season","league","kickoff_utc","_decision","_ready","team_played_min","market_key",
          "mcat","kind","is_half","side_tag","price_origin","line","hk_odds","unit","eff_line","mkt_water_skew",
          "xm_hcap_cor_dir","xm_cor_to_goal","xm_half_cor_ratio","rest_days_dir","games_14d_dir","games_7d_dir"]
    f=pd.read_parquet(source,columns=cols)
    fx=f[cols[:7]].drop_duplicates()
    roster=pd.read_parquet(folder/"roster.parquet",columns=["match_id","season","settled_rows"])
    runner.need(len(f)==rec["rows"] and fx.match_id.dtype==np.int64 and not fx.match_id.duplicated().any()
                and roster.match_id.dtype==np.int64 and roster.season.isin(DEVS).all()
                and not roster.match_id.duplicated().any(),"签名身份非法")
    missing=roster.loc[~roster.match_id.isin(fx.match_id)]
    # Recompute the authoritative mature-count and schedule formulas from ONLY the approved candidate IDs.
    raw=[];ids=list(map(int,fx.match_id))
    with closing(open_readonly_db(database)) as db:
        runner.need(db.execute("PRAGMA query_only").fetchone()==(1,),"只读数据库")
        for start in range(0,len(ids),300):
            b=ids[start:start+300];marks=",".join("?" for _ in b)
            raw+=db.execute(f"SELECT fixture_id,season,kickoff_utc,home_team,away_team FROM fixtures WHERE fixture_id IN ({marks})",b).fetchall()
    meta=pd.DataFrame(raw,columns=["match_id","source_season","source_kickoff","home","away"])
    fx=fx.merge(meta,on="match_id",validate="one_to_one")
    runner.need(len(fx)==len(ids) and fx.source_season.map(normalize_season).eq(fx.season).all()
                and pd.to_datetime(fx.source_kickoff,utc=True).eq(fx.kickoff_utc).all(),"Dev身份/时间不匹配")
    names=load_display_names()
    for side in ("home","away"):
        fx[side+"_norm"]=[_norm_team(n,lg,names) for n,lg in fx[[side,"league"]].itertuples(index=False,name=None)]
    sides=pd.concat([fx[["match_id","league","season","_ready","_decision",side+"_norm"]]
                      .rename(columns={side+"_norm":"team"}).assign(role=side) for side in ("home","away")],ignore_index=True)
    values=np.zeros(len(sides),dtype=np.int64)
    for _,g in sides.groupby(["league","season","team"],sort=False):
        values[g.index]=np.searchsorted(np.sort(g._ready.to_numpy(dtype="datetime64[ns]")),
                                        g._decision.to_numpy(dtype="datetime64[ns]"),side="right")
    sides["played"]=values
    counts=sides.pivot(index="match_id",columns="role",values="played").min(axis=1)
    fx["replay_played"]=fx.match_id.map(counts)
    fx["delta"]=fx.replay_played-fx.team_played_min
    dif=fx.loc[fx.delta.ne(0)]
    schedules=defaultdict(list)
    for d,h,a in fx[["kickoff_utc","home","away"]].itertuples(index=False,name=None):
        for name in (h,a):schedules[name].append((d.to_pydatetime(),"league"))
    for key in schedules:schedules[key].sort()
    dates={key:[d for d,_ in rows] for key,rows in schedules.items()}
    calc=[]
    for fid,ko,cut,h,a,nh,na in fx[["match_id","kickoff_utc","_decision","home","away","home_norm","away_norm"]].itertuples(index=False,name=None):
        d=ko.to_pydatetime();lim=cut.to_pydatetime()-timedelta(minutes=150);tmp=[];known=False
        for raw_name,norm in ((h,nh),(a,na)):
            key=norm if norm in schedules else raw_name
            q=dates.get(key,[]);known|=any(v<d and v<=lim for v in q)
            tmp.append(compute_schedule_load(schedules.get(key,[]),q,d,decision_as_of_dt=lim))
        vec=np.array(tmp[0])-np.array(tmp[1])
        if not known:vec[:3]=np.nan
        calc.append(dict(match_id=np.int64(fid),replay_rest=vec[0],replay_7=vec[1],replay_14=vec[2]))
    one=f.loc[f.market_key.eq("corner_asian")&f.side_tag.eq("home")].merge(pd.DataFrame(calc),on="match_id",validate="one_to_one")
    res={}
    for a,b in (("rest_days_dir","replay_rest"),("games_7d_dir","replay_7"),("games_14d_dir","replay_14")):
        x=one[a].to_numpy(float);y=one[b].to_numpy(float);ok=np.isfinite(x)&np.isfinite(y)
        bad=~np.isclose(x,y,rtol=0,atol=1e-12,equal_nan=True)
        res[a]=dict(in_slim39=a in runner.recipes.SLIM_FEATURES,rows=len(one),changed=int(bad.sum()),
                    missing_mask_diff=int((np.isnan(x)!=np.isnan(y)).sum()),max_abs=float(np.max(np.abs(x[ok]-y[ok]))) if ok.any() else None,
                    by_season=one.loc[bad].groupby("season").size().to_dict())
    # Independent quote formula A/A: reconstruct signed native T20 double prices (not frozen feature values),
    # then use authoritative derived-quote generator/market effective-line functions.
    native=f.loc[f.market_key.isin(NATIVE9)&f.price_origin.eq("observed")]
    required={"goal_line","asian_handicap",*NATIVE}
    eligible=native.loc[native.market_key.isin(required)].groupby("match_id").size()
    sample=fx.loc[fx.match_id.isin(eligible[eligible.eq(2*len(required))].index)].copy()
    sample["rank"]=sample.match_id.map(lambda x:hashlib.sha256(f"strict-quote-aa:{x}".encode()).hexdigest())
    sample=sample.sort_values(["season","rank"]);sample["turn"]=sample.groupby("season").cumcount()
    sample=sample.sort_values(["turn","season"]).head(100)
    runner.need(len(sample)==100 and set(sample.season)==DEVS,"100场报价A/A样本覆盖不足")
    sample_rows=f.loc[f.match_id.isin(sample.match_id)]
    # All sample fixture IDs already passed DB metadata check; independently settle at signed T20 line.
    with closing(open_readonly_db(database)) as db:
        runner.need(db.execute("PRAGMA query_only").fetchone()==(1,),"只读结算源")
        facts=load_finished_fixtures(db,list(map(int,sample.match_id)))
    runner.need(len(facts)==len(sample),"A/A完赛事实缺失")
    errs={k:[] for k in ("line","hk_odds","native_eff_line","mkt_water_skew","xm_hcap_cor_dir","xm_cor_to_goal","xm_half_cor_ratio")}
    na={k:0 for k in errs};common=0;settled=0
    for fid,g in sample_rows.groupby("match_id",sort=False):
        quoted={}
        for mk,pair in g.loc[g.market_key.isin(NATIVE9)&g.price_origin.eq("observed")].groupby("market_key"):
            a,b=("home","away") if NATIVE9[mk]=="hcap" else ("over","under")
            ix=pair.set_index("side_tag");runner.need(set(ix.index)=={a,b},"T20双边缺")
            quoted[mk]=(None,{"line":float(ix.loc[a,"line"]),a:1+float(ix.loc[a,"hk_odds"]),b:1+float(ix.loc[b,"hk_odds"])},"Bet365","signed_t20")
        raw={k:(v[1]["line"],v[1]["home" if NATIVE9[k]=="hcap" else "over"],
                v[1]["away" if NATIVE9[k]=="hcap" else "under"]) for k,v in quoted.items()}
        eff=derive_market_eff_lines(raw,include_half_corner=True)
        generated=markets(quote_map(quoted))
        world={(r["market_key"],r["side"]):r for r in generated}
        pair_price={(k,s):r["hk_odds"] for (k,s),r in world.items()}
        for r in g.loc[g.mcat.eq("corner")].itertuples(index=False):
            sg=1. if r.side_tag in ("home","over") else -1.
            d=world.get((r.market_key,r.side_tag))
            runner.need(d is not None,"T20角球生成身份不符")
            common+=1
            label=settle_contract_unit(facts[str(r.match_id)],{"exec_line":r.line},
                      {"market_key":r.market_key,"mcat":"corner","kind":r.kind,"side_tag":r.side_tag,"is_half":r.is_half})[0]
            runner.need(label==r.unit,"原线独立A/A结算不符")
            settled+=1
            first,second=("home","away") if "asian" in r.market_key else ("over","under")
            p=de_vig_prob(1+pair_price[r.market_key,first],1+pair_price[r.market_key,second])
            checks={"line":(r.line,round(d["line"]*4)/4),"hk_odds":(r.hk_odds,d["hk_odds"]),
                "mkt_water_skew":(r.mkt_water_skew,sg*(p-.5)),
                "xm_hcap_cor_dir":(r.xm_hcap_cor_dir,sg*(eff["corner_asian"]-2*eff["asian_handicap"])),
                "xm_cor_to_goal":(r.xm_cor_to_goal,sg*eff["corner_line"]/max(.5,eff["goal_line"])),
                "xm_half_cor_ratio":(r.xm_half_cor_ratio,sg*eff["corner_line_half"]/max(1.,eff["corner_line"]))}
            if r.market_key in NATIVE:
                expect=eff[r.market_key]*(sg if r.kind=="hcap" else 1.)
                checks["native_eff_line"]=(r.eff_line,expect)
            for k,(a,b) in checks.items():
                if np.isnan(a)!=np.isnan(b):na[k]+=1
                elif np.isfinite(a) and np.isfinite(b):errs[k].append(abs(a-b))
    qres={k:dict(common=len(v),max_abs=float(max(v)) if v else None,missing_mask_diff=na[k]) for k,v in errs.items()}
    # A/A of these formulas cannot imply 39/54F equivalence; the schedule counterexample refutes the authorized scope.
    report=dict(status="BLOCKED_SCOPE_NOT_EQUIVALENT",training_ready=False,source_sha256=runner.sha(source),
       approved_fixture_ids=len(fx),signed_full_roster=len(roster),roster_only_ids=missing[["match_id","season","settled_rows"]].to_dict("records"),
       scope_sql="12,354 signed candidate fixture IDs; only metadata queries; no result labels",
       maturity_count_aa=dict(changed_fixtures=len(dif),delta_counts={str(k):int(v) for k,v in dif.delta.value_counts().items()},
          affected_corner_rows=int(f.loc[f.mcat.eq("corner")&f.match_id.isin(dif.match_id)].shape[0]),
          examples=dif[["match_id","season","team_played_min","replay_played"]].head(6).to_dict("records")),
       schedule_feature_aa=res,quote_aa=dict(fixtures=len(sample),by_season=sample.groupby("season").size().to_dict(),corner_rows=common,independent_settlement_rows=settled,metrics=qres),
       all_39f_aa=False,all_54f_aa=False,fits=0,pressure_labels_read=0)
    out.mkdir(exist_ok=True,parents=True)
    (out/"dev_scope_aa_preflight.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding="utf-8-sig")
    print("BLOCKED_SCOPE_NOT_EQUIVALENT",len(dif),"maturity mismatches",res,"quote A/A",qres,"settle A/A",settled,flush=True)
    return report


def pitch_scope_map(db, meta):
    """Only map signed Dev fixture identities; never return goals/stats payloads."""
    from datetime import timedelta
    from model.features.match_spine import (_norm_team, _parse_date, _build_fixture_index,
                                           _match_fixture, load_display_names, LEAGUE_BY_ID)
    names=load_display_names()
    groups={}
    for fid,lid,season,ko,home,away in meta:
        ss=normalize_season(season);lg=LEAGUE_BY_ID[lid]
        runner.need(ss in DEVS,"not Dev fixture")
        groups.setdefault((ss,lg),[]).append(dict(fixture_id=int(fid),league=lg,_date=_parse_date(ko),
                    norm_home=_norm_team(home,lg,names),norm_away=_norm_team(away,lg,names)))
    found={};reverse={};coverage=Counter()
    for (ss,lg),records in sorted(groups.items()):
        idx=_build_fixture_index(records)
        days=sorted({str(r["_date"]+timedelta(days=d)) for r in records for d in (-1,0,1)})
        # PitchAPI stores full-year pairs (e.g. 2021/2022), unlike many other providers.
        start=int(ss[:4]);native=f"{start}/{start+1}"
        def match(day,h,hid,a,aid):
            return _match_fixture(idx,lg,_parse_date(day),
                   _norm_team(h,lg,names,source="PitchAPI",source_id=hid),
                   _norm_team(a,lg,names,source="PitchAPI",source_id=aid))
        db.create_function("authorized_fixture",5,match)
        q="""WITH m AS (
            SELECT match_id,json_extract(payload,'$.id') AS pid,
              authorized_fixture(coalesce(json_extract(payload,'$.time_utc'),json_extract(payload,'$.date')),
                json_extract(payload,'$.home_team.name'),json_extract(payload,'$.home_team.id'),
                json_extract(payload,'$.away_team.name'),json_extract(payload,'$.away_team.id')) AS fid
            FROM context_raw WHERE source='PitchAPI' AND competition=? AND season=? AND kind='fixture'
              AND json_valid(payload)
              AND date(coalesce(json_extract(payload,'$.time_utc'),json_extract(payload,'$.date')))
                    IN (SELECT value FROM json_each(?))
            ) SELECT fid,match_id,coalesce(pid,match_id) FROM m WHERE fid IS NOT NULL"""
        for fid,mid,pid in db.execute(q,(lg,native,json.dumps(days))):
            pid=str(pid)
            # A split identity or ambiguous mapping must be investigated, not widened.
            runner.need(str(mid)==pid and found.get(fid,pid)==pid and reverse.get(pid,fid)==fid,
                        "ambiguous Pitch identity")
            if fid not in found:coverage[ss]+=1
            found[int(fid)]=pid;reverse[pid]=int(fid)
    return sorted(found.items()),{ss:coverage[ss] for ss in sorted(DEVS)}


def refresh_external_scope(source,database,scope_path,scope_sha,out):
    """Re-seal the existing 007 allowlist with only proven Pitch/TM identities."""
    out=Path(out).resolve();scope_path=Path(scope_path)
    runner.need(not out.is_relative_to(runner.MAIN.resolve()) and not out.is_relative_to(runner.ROOT.resolve()),
                "独立输出目录")
    runner.need(runner.sha(scope_path)==scope_sha,"scope signature mismatch")
    import copy
    scope=json.loads(scope_path.read_text(encoding="utf-8-sig"));gate=ScopedSQL(source,database,scope)
    with closing(open_readonly_db(database)) as db:
        runner.need(db.execute("PRAGMA query_only").fetchone()==(1,),"read only")
        meta=db.execute("""SELECT fixture_id,league_id,season,kickoff_utc,home_team,away_team FROM fixtures
            WHERE fixture_id IN (SELECT value FROM json_each(?))
            ORDER BY fixture_id""",(gate.j(gate.roster),)).fetchall()
        runner.need({int(r[0]) for r in meta}==gate.roster and len(meta)==len(gate.roster),"roster drift")
        expected={int(r["match_id"]): (normalize_season(r["season"]),pd.Timestamp(r["kickoff"])) for r in scope["fixture_meta"]}
        runner.need(all(expected[int(fid)]==(normalize_season(ss),pd.Timestamp(ko))
                        for fid,_,ss,ko,_,_ in meta),"signed fixture time/season drift")
        mappings,coverage=pitch_scope_map(db,meta)
        # The 33 reproduced coach mismatches all involve this same signed Dev team.
        clubs=db.execute("""SELECT tm_club_id,club_name FROM tm_clubs
            WHERE tm_club_id=? AND club_name=?""",("65","SpVgg Greuther Fürth")).fetchall()
        runner.need(len(clubs)==1 and str(clubs[0][0])=="65" and
                    any("Greuther Furth" in (h,a) for _,_,_,_,h,a in meta),"coach identity changed")
    old=copy.deepcopy(scope)
    native={f"{s[:4]}/{int(s[:4])+1}" for s in DEVS}
    scope["season_strings"]=sorted(set(scope["season_strings"])|native)
    pitch_map={tuple(r) for r in scope["mappings"].get("pitch",[])}|set(mappings)
    runner.need(len({i for i,_ in pitch_map})==len({e for _,e in pitch_map})==len(pitch_map),
                "ambiguous merged Pitch mapping")
    scope["mappings"]["pitch"]=[list(x) for x in sorted(pitch_map)]
    scope["pitch_ids"]=sorted(set(scope["pitch_ids"])|{pid for _,pid in mappings})
    scope["tm_club_ids"]=sorted(set(scope["tm_club_ids"])|{"65"})
    # Source and roster identity constraints are never rewritten.
    scope["external_scope_refresh"]={"parent_scope_sha256":scope_sha,
        "pitch_fixtures_by_season":coverage,"new_pitch_ids":len(set(scope["pitch_ids"])-set(old["pitch_ids"])),
        "new_tm_club_ids":sorted(set(scope["tm_club_ids"])-set(old["tm_club_ids"])),
        "evidence":"Dev-only date/league/home-away mapping; identity metadata, no outcomes"}
    out.mkdir(parents=True,exist_ok=True)
    dest=out/"scope_allow_007d.json"
    runner.need(not dest.exists(),"refuse overwrite scope")
    tmp=dest.with_suffix(".tmp");tmp.write_text(json.dumps(scope,ensure_ascii=False,indent=2),encoding="utf-8-sig")
    tmp.replace(dest)
    print(json.dumps({"path":str(dest),"sha256":runner.sha(dest),**scope["external_scope_refresh"]},ensure_ascii=False),flush=True)
    return dest


class ScopedSQL:
    """Read-only SQL gateway for the existing canonical operators. Every data table is scoped in SQL;
    unknown tables/statement forms fail closed. No SQLite copies, TEMP writes, or raw-cursor escape.
    """
    def __init__(self, source, database, scope, limit=None):
        self.database=Path(database).resolve()
        self.scope=scope
        self.calls=Counter()
        src=Path(source).resolve()
        signed=json.loads((src.parent/"receipt.json").read_bytes())
        runner.validate_builder(signed,"dev")
        runner.need(scope.get("schema")=="v4_dev_scoped_replay_v1" and scope["strict_sha256"]==runner.sha(src)==signed["files"]["rows.parquet"]
            and scope["roster_sha256"]==runner.sha(src.parent/"roster.parquet")==signed["files"]["roster.parquet"],"scope签名不符")
        roster=pd.read_parquet(src.parent/"roster.parquet",columns=["match_id","season"])
        runner.need(roster.match_id.dtype==np.int64 and set(roster.season)==DEVS and set(scope["roster_ids"])==set(roster.match_id)
            and set(scope["history_ids"])<=set(scope["roster_ids"]),"非法历史scope")
        meta=pd.DataFrame(scope["fixture_meta"]);meta["kickoff"]=pd.to_datetime(meta.kickoff,utc=True)
        runner.need(not meta.match_id.duplicated().any() and set(meta.match_id)==set(scope["roster_ids"])
            and meta.season.map(normalize_season).isin(DEVS).all(),"scope元数据非法")
        self.roster=set(map(int,scope["roster_ids"]));self.history=set(map(int,scope["history_ids"]))
        self.espn=set(scope["espn_ids"]);self.fd=set(scope["fd_ids"]);self.pitch=set(scope["pitch_ids"])
        if limit:
            # Chronological prefix is the only valid short smoke: all preceding same-season history is included.
            # Target first eligible 100, retaining ALL chronological dependencies.
            base=pd.read_parquet(src,columns=["match_id","kickoff_utc","team_played_min"]).drop_duplicates()
            runner.need(not base.match_id.duplicated().any(),"ambiguous round")
            target=base.loc[base.team_played_min.ge(4)].sort_values(["kickoff_utc","match_id"]).head(limit)
            runner.need(len(target)==limit,"no eligible smoke fixtures")
            self.smoke_ids=set(map(int,target.match_id))
            last=target.kickoff_utc.max()
            chosen=meta.loc[meta.kickoff.le(last)].copy()
            runner.need(len(chosen)<=600,"short smoke history too large")
            horizon=last-pd.Timedelta(minutes=20)
            self.roster=set(map(int,chosen.match_id));self.history=set(meta.loc[meta.match_id.isin(self.roster)&
                  meta.kickoff.le(horizon-pd.Timedelta(minutes=150)),"match_id"])
            self.espn={str(e) for i,e in scope["mappings"]["espn"] if int(i) in self.roster}
            self.fd={str(e) for i,e in scope["mappings"]["fd"] if int(i) in self.roster}
            self.pitch={str(e) for i,e in scope.get("mappings",{}).get("pitch",[]) if int(i) in self.roster}
        self.team=scope["team_names"]
        self.seasons=scope["season_strings"]
        # All source result paths are limited by signed Dev IDs; raw season forms are included for source tables.
        self.players=scope["tm_player_ids"];self.athletes=scope["athlete_ids"];self.clubs=scope["tm_club_ids"]

    @staticmethod
    def j(values):
        return json.dumps(sorted(values),ensure_ascii=True)

    def rewrite(self, sql, params=()):
        import re
        normal=" ".join(sql.split());upper=normal.upper()
        if upper.startswith("PRAGMA TABLE_INFO(") or upper=="PRAGMA QUERY_ONLY":return sql,tuple(params)
        runner.need(upper.startswith(("SELECT ","WITH ")) and not re.search(r"(?i)\bmain\s*\.",sql)
            and ";" not in normal.rstrip(";"),"scope拒绝非只读/限定名SQL")
        # Canonical statements are known simple SELECTs; explicitly preserve existing CTE names.
        own=set(re.findall(r"(?i)(?:WITH|,)\s*([a-z_][a-z0-9_]*)\s+AS\s*\(",sql))
        tables=list(dict.fromkeys(x.lower() for x in re.findall(r"(?i)\b(?:FROM|JOIN)\s+([a-z_][a-z0-9_]*)",sql)))
        skip={"sqlite_master","sqlite_schema","json_each","json_tree",*[x.lower() for x in own]}
        d=self.scope;args=[];ctes=[];J="(SELECT value FROM json_each(?))"
        def make(table,where,vals,projection="rowid AS rowid,*"):
            args.extend(vals);ctes.append(f"{table} AS (SELECT {projection} FROM main.{table} WHERE {where})")
            self.calls[table]+=1
        for tbl in tables:
            if tbl in skip:continue
            if tbl=="fixtures":
                if re.match(r"SELECT LEAGUE_ID\s*,\s*KICKOFF_UTC\s*,\s*HOME_TEAM\s*,\s*AWAY_TEAM FROM FIXTURES\b",upper):
                    # The ONLY expanded game inventory is metadata-only schedule. No label column exists in its CTE.
                    make(tbl,f"(home_team IN {J} OR away_team IN {J}) AND julianday(kickoff_utc)<=julianday(?)",
                        (self.j(self.team),self.j(self.team),d["schedule_limit"]),"league_id,kickoff_utc,home_team,away_team,status")
                else:
                    ids=self.history if "FROM FIXTURES WHERE STATUS IN" in upper and "ORDER BY KICKOFF_UTC ASC" in upper else self.roster
                    make(tbl,f"fixture_id IN {J}",(self.j(ids),))
            elif tbl in ("fixture_events","fixture_odds","fixture_revisions","web_odds_5d"):
                make(tbl,f"fixture_id IN {J}",(self.j(self.roster),))
            elif tbl=="fixture_odds_multi":
                make(tbl,f"fixture_id IN {J} AND lower(bookmaker) IN ('bet365','pinnacle')",(self.j(self.roster),))
            elif tbl=="fixture_odds_history":
                make(tbl,f"fixture_id IN {J} AND lower(bookmaker)='bet365'",(self.j(self.roster),))
            elif tbl=="titan_corner_odds":
                make(tbl,f"fivedollar_id IN {J} AND bookmaker LIKE '36%'",(self.j(map(str,self.roster)),))
            elif tbl=="match_links":
                make(tbl,f"api_id IN {J} AND season IN {J}",(self.j(map(str,self.roster)),self.j(self.seasons)))
            elif tbl=="fd_matches":
                make(tbl,f"match_id IN {J} AND season IN {J}",(self.j(self.fd),self.j(self.seasons)))
            elif tbl=="source_raw":
                make(tbl,f"((source='5Dollar' AND source_id IN {J}) OR (source='ESPN' AND source_id IN {J})) AND season IN {J}",
                     (self.j(map(str,self.roster)),self.j(self.espn),self.j(self.seasons)))
            elif tbl=="context_raw":
                make(tbl,f"((source='ESPN' AND match_id IN {J}) OR (source='PitchAPI' AND match_id IN {J})) AND season IN {J}",
                     (self.j(self.espn),self.j(self.pitch),self.j(self.seasons)))
            elif tbl=="pitch_raw":
                make(tbl,f"pitch_id IN {J}",(self.j(self.pitch),))
            elif tbl=="lineup_snapshots":
                make(tbl,f"source='ESPN' AND fixture_id IN {J} AND julianday(collected_at)<=julianday(kickoff_utc,'-20 minutes') AND julianday(kickoff_utc)<=julianday(?)",
                      (self.j(self.espn),d["schedule_limit"]))
            elif tbl=="player_links":
                make(tbl,f"espn_athlete_id IN {J} AND tm_player_id IN {J}",(self.j(self.athletes),self.j(self.players)))
            elif tbl=="tm_clubs":
                make(tbl,f"tm_club_id IN {J}",(self.j(self.clubs),))
            elif tbl=="tm_coach_tenures":
                make(tbl,f"tm_club_id IN {J} AND date(start_date)<=date(?)",(self.j(self.clubs),d["latest_dev_decision"]))
            elif tbl=="tm_player_roster":
                make(tbl,f"tm_player_id IN {J} AND season IN {J}",(self.j(self.players),self.j(self.seasons)))
            elif tbl=="tm_player_absences_history":
                make(tbl,f"tm_player_id IN {J} AND date(from_date)<=date(?)",(self.j(self.players),d["latest_dev_decision"]))
            elif tbl=="tm_absences_snapshot":
                make(tbl,f"tm_player_id IN {J} AND date(snapshot_date)<=date(?)",(self.j(self.players),d["latest_dev_decision"]))
            elif tbl=="tm_player_history_sync":
                make(tbl,f"tm_player_id IN {J}",(self.j(self.players),))
            else:raise ValueError("BLOCKED: unknown canonical table "+tbl)
        if not ctes:return sql,tuple(params)
        prefix="WITH "+", ".join(ctes)
        rest=re.sub(r"(?i)^\s*WITH\s+","",sql,count=1) if upper.startswith("WITH ") else sql
        return prefix+(", " if upper.startswith("WITH ") else " ")+rest,tuple(args)+tuple(params)

    def connect(self,db_path,timeout=15):
        runner.need(Path(db_path).resolve()==self.database,"scope禁止其他DB")
        raw=open_readonly_db(db_path,timeout=timeout)
        runner.need(raw.execute("PRAGMA query_only").fetchone()==(1,),"只读SQLite")
        return ScopedConnection(raw,self)


class ScopedCursor:
    def __init__(self,raw,gate):self._raw=raw;self._gate=gate
    def execute(self,sql,params=()):
        q,p=self._gate.rewrite(sql,params)
        self._raw.execute(q,p);return self
    @property
    def description(self):return self._raw.description
    def fetchall(self):return self._raw.fetchall()
    def fetchone(self):return self._raw.fetchone()
    def fetchmany(self,size=None):return self._raw.fetchmany() if size is None else self._raw.fetchmany(size)
    def __iter__(self):return iter(self._raw)
    def close(self):self._raw.close()


class ScopedConnection:
    def __init__(self,raw,gate):self._raw=raw;self._gate=gate
    def cursor(self):return ScopedCursor(self._raw.cursor(),self._gate)
    def execute(self,sql,params=()):return self.cursor().execute(sql,params)
    def close(self):self._raw.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    @property
    def row_factory(self):return self._raw.row_factory
    @row_factory.setter
    def row_factory(self,value):self._raw.row_factory=value


class CloseReplay(runner.builder.Replay):
    """Same canonical temporal builder, with explicitly untimed training corner prices.

    No fabricated cutoff timestamp. F09/F14 and target-history formulas are
    called from their original operators. Non-corner columns are NOT emitted:
    the training runner retains every non-target row from the signed strict table.
    """
    close_markets=ALL_CORNER
    native_markets=NATIVE
    read_sources=staticmethod(read_close_sources)
    persist_parent_values=False

    def __init__(self):
        super().__init__("dev",None,feature_missing_contract="v4.native_missing.v1",
                         generation_schema=runner.builder.STRICT7,seasons="7s")
        self.close_counts=Counter()

    def load(self,db,spine):
        raw=super().load(db,spine)
        self.priced=[r for r in self.priced if r["market_key"] not in self.close_markets]
        chosen=spine[["fixture_id","season","league","kickoff_utc"]].rename(columns={"fixture_id":"match_id"}).copy()
        chosen["season"]=chosen.season.map(normalize_season)
        chosen["kickoff_utc"]=pd.to_datetime(chosen.kickoff_utc,utc=True)
        for start in range(0,len(chosen),300):
            sub=chosen.iloc[start:start+300]
            ids=list(map(int,sub.match_id));marks=",".join("?" for _ in ids)
            quotes=self.read_sources(db,sub,ids,marks,self.close_counts)
            for fid,ss in sub[["match_id","season"]].itertuples(index=False,name=None):
                fid=int(fid);q=quotes[fid]
                existing=raw.setdefault(fid,{})
                for k in self.native_markets:existing.pop(k,None)
                existing.update(quote_map(q))
                for r in markets(quote_map(q)):
                    k=r["market_key"];ps=parents(k,q)
                    if k not in self.close_markets:continue
                    if k not in ("corner_asian","corner_asian_half","card_asian") and r["line"]<=0:continue
                    runner.need(bool(ps) and all(x in q for x in ps),"Close derived missing parents")
                    n=k in self.native_markets;book=q[k][2] if n else "model_derived"
                    self.priced.append(dict(match_id=fid,market_key=k,side_tag=r["side"],line=r["line"],
                        hk_odds=r["hk_odds"],price_origin=r["price_origin"],quote_time=None,
                        provider_parents=json.dumps({x:None for x in ps},sort_keys=True),
                        parent_values_sha256=stable({x:stable(q[x][1]) for x in ps}),
                        parent_sources=json.dumps({x:q[x][2] for x in ps},sort_keys=True),
                        market_first_seen_utc="UNKNOWN",has_titan_close_parent=False,has_crown_parent=False,
                        quote_bookmaker=book,quote_price_kind="untimed_close_training" if n else "model_derived",
                        quote_age_min=np.nan,early_to_t20_line_delta=np.nan,early_to_t20_water_delta=np.nan,
                        season=ss,capture_price_match=False,independent_capture_at=None,
                        confirmed_xi_at_cutoff=fid in self.xi))
                    if self.persist_parent_values:
                        self.priced[-1]["parent_values_json"]=json.dumps({x:q[x][1] for x in ps},sort_keys=True)
        return raw

    def finalize(self,f,db):
        # Canonical finalization seam. Clock gate differs ONLY for explicit
        # untimed experimental Close corner legs; all strict legs still gate.
        b=runner.builder
        prices=pd.DataFrame(self.priced)
        runner.need(not f.empty and not prices.empty,"empty Close replay")
        f["match_id"]=f.match_id.astype(np.int64)
        prices["match_id"]=prices.match_id.astype(np.int64)
        f=f[f.market_key.isin(b.EXPECTED)].copy()
        prices["line"]=np.round(prices.line.to_numpy(float)*4)/4
        runner.need(not f.duplicated(b.ID).any() and not prices.duplicated(b.ID).any(),"ambiguous Close contract")
        j=f.merge(prices,on=b.KEY+["season"],how="left",validate="one_to_one",indicator=True,suffixes=("","_source"))
        runner.need(j._merge.eq("both").all() and np.allclose(j.hk_odds,j.hk_odds_source,atol=1e-6,rtol=0),"Close independent quote mismatch")
        j=j.drop(columns=["_merge","hk_odds_source"])
        j["quote_bookmaker"]=j.pop("quote_bookmaker_source")
        j["match_id"]=j.match_id.astype(np.int64)
        j["quote_time"]=b.dt(j.quote_time);j["kickoff_utc"]=b.dt(j.kickoff_utc)
        j["label_available_at"]=b.dt(j.label_available_at);j["decision_at"]=j.kickoff_utc-pd.Timedelta(minutes=20)
        for c in ("decision_as_of_utc","live_cutoff_utc","_decision","_when"):j[c]=j.decision_at
        j["_ready"]=j.label_available_at
        corner=j.market_key.isin(self.close_markets)
        runner.need(j._ready.ge(j.kickoff_utc+pd.Timedelta(minutes=150)).all() and
                    j.loc[corner,"quote_time"].isna().all() and j.loc[~corner,"quote_time"].le(j.loc[~corner,"decision_at"]).all(),
                    "Close/strict/maturity clock violation")
        runner.need(j.has_crown_parent.eq(False).all(),"forbidden Crown")
        pairs=j.groupby(["match_id","market_key"],sort=False)
        runner.need(pairs.size().eq(2).all(),"unpaired prices")
        j["opp_hk_odds"]=pairs.hk_odds.transform("sum")-j.hk_odds
        j["quote_timing"]=np.where(corner,"untimed_close_training_only",b.MODE);j["side"]=j.side_tag
        j["bookmaker"]=j.quote_bookmaker
        j["source_bookmaker"]=j.bookmaker;j["quote_timestamp"]=j.quote_time;j["snapshot_id"]=None
        raw=j.copy();raw["eff_line"]=raw["_s_tier_eff_line_raw"].fillna(raw.eff_line)
        clocks=dict(zip(j.match_id,j.decision_at))
        edges=b.compute_event_edge_features(raw,db_path=db,as_of_utc=clocks,frozen_f14_bytes=None,
                     s_tier_dtype="float64",strict_event_stream=True)
        for c in b.EVENT_EDGE_COLUMNS:j[c]=edges[c].to_numpy(np.float64)
        j["open_bm_spread"]=np.nan;j["open_line_shift_abs"]=np.nan
        from model.features.v4_missing_contract import require_generation,finish_rows
        require_generation(self.feature_missing_contract)
        j=finish_rows(j,"live",require_discipline_masks=True)
        runner.need(not np.isinf(j[runner.LIVE].to_numpy(dtype=float)).any(),"bad Close features")
        with closing(b.b.open_readonly_db(db)) as con:
            ids=j.match_id.unique().tolist();actual={}
            for i in range(0,len(ids),350):actual.update(load_finished_fixtures(con,ids[i:i+350]))
        labels=np.array([settle_contract_unit(actual[str(r.match_id)],{"exec_line":r.line},
                   {"market_key":r.market_key,"mcat":r.mcat,"kind":r.kind,"side_tag":r.side_tag,"is_half":r.is_half})[0]
                        for r in j.itertuples()],dtype=float)
        valid=np.isfinite(labels)
        j=j.loc[valid].reset_index(drop=True);labels=labels[valid]
        runner.need(len(j)>0 and np.array_equal(j.unit.to_numpy(),labels),"independent new-line unit mismatch")
        mask=runner.b4.geometry(j)[2]
        runner.need(((mask&(1<<np.searchsorted(U,labels)))!=0).all(),"illegal settled state")
        j["legal_mask"]=mask
        corner=j.market_key.isin(self.close_markets)
        j["evidence_scope"]=np.where(corner,"untimed_close_training_only",b.MODE)
        j["fixture_uses_close_proxy"]=corner
        self.census=prices
        self.omitted_settlements=int(len(prices)-len(j))
        return j.loc[corner].drop(columns=["_s_tier_eff_line_raw"]).sort_values(["kickoff_utc",*b.ID],kind="stable").reset_index(drop=True)


def canonical_replay(source,database,out,gate,rep):
    from contextlib import ExitStack
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import core.common as common
    from model.features import build_big5_v2,match_spine,multi_season_state,v2_loaders,context_align,v32_new_features
    # Canonical entry aliases only; no copied SQLite or modified core.
    with TemporaryDirectory(prefix=".scoped-replay-",dir=out) as temp,ExitStack() as stack:
        for mod in (common,match_spine,multi_season_state,v2_loaders,context_align,build_big5_v2,v32_new_features):
            stack.enter_context(patch.object(mod,"open_readonly_db",gate.connect))
        stage=Path(temp)
        return build_big5_v2.build_big5_v2_dataset(db_path=Path(database),out_path=stage/"unused.parquet",
            checkpoint_dir=stage,feature_version="v3",water_kappas="poisson",t20_replay=rep)


def close_asset(source,database,out,scope_path,scope_sha,limit=None):
    # Re-run A/A on EXACT same scope immediately before Close replay; a short
    # smoke can NEVER sign a production-size research training receipt.
    out=Path(out).resolve();source=Path(source).resolve()
    runner.need(not out.is_relative_to(runner.MAIN.resolve()) and not out.is_relative_to(runner.ROOT.resolve()),"invalid output")
    runner.need(not (out/"corner_close_dev.parquet").exists() and not (out/"receipt.json").exists(),"refuse overwrite")
    aa=scoped_aa(source,database,out,scope_path,scope_sha,limit)
    runner.need(aa["all_54f_aa"] and aa["all_39f_aa"],"A/A did not pass")
    scope=json.loads(Path(scope_path).read_text(encoding="utf-8-sig"))
    gate=ScopedSQL(source,database,scope,limit)
    rep=CloseReplay()
    f=canonical_replay(source,database,out,gate,rep)
    strict=pd.read_parquet(source,columns=[*runner.EXTRA_KEY,"season","kickoff_utc","_decision","_ready"],
                           filters=[("match_id","in",list(gate.roster))])
    f=f.loc[f.match_id.isin(strict.match_id)].reset_index(drop=True)
    if limit is not None:f=f.loc[f.match_id.isin(gate.smoke_ids)].reset_index(drop=True)
    runner.check_corner_close_rows(f,strict)
    rec=json.loads((source.parent/"receipt.json").read_bytes())
    # A sample schema check uses the exact same selected strict fixtures, not a 416k row second preparation.
    if limit is not None:
        raw_strict=pd.read_parquet(source,columns=[c for c in runner.LOAD_ROLE_COLS if c in f],
                                  filters=[("match_id","in",list(gate.smoke_ids))])
        strict_loaded=runner.prepare_training_rows(raw_strict)
    else:
        strict_loaded,rec=runner.load_role(source.parent.parent,"dev",False)
    prep=runner.prepare_training_rows(f[[c for c in runner.LOAD_ROLE_COLS if c in f]])
    if set(prep)!=set(strict_loaded) or not prep[strict_loaded.columns].dtypes.equals(strict_loaded.dtypes):
        print("SCHEMA missing",sorted(set(strict_loaded)-set(prep)),"extra",sorted(set(prep)-set(strict_loaded)),
              "dtypes",[(c,str(prep[c].dtype),str(strict_loaded[c].dtype)) for c in set(prep)&set(strict_loaded) if prep[c].dtype!=strict_loaded[c].dtype],flush=True)
    runner.need(len(prep)>0 and len(strict_loaded)>0 and set(prep)==set(strict_loaded) and prep[strict_loaded.columns].dtypes.equals(strict_loaded.dtypes),
                "Close recipe schema differs from strict")
    if limit is None:runner.need(aa["rows_expected"]==rec["rows"],"full source census mismatch")
    proof=dict(schema="v4_corner_close_training_features_v1",training_ready=limit is None,role="dev",
        strict_dev_sha256=scope["strict_sha256"],feature_missing_contract=runner.recipes.COMMON["missing"],features=runner.LIVE,
        quote_clock="untimed_close_training_only",history_pass="dev_scoped_canonical_replay",
        t20_feature_aa=dict(rows=aa["rows_expected"],all_features_exact=aa["all_54f_aa"],
            all_contracts_exact=aa["contracts_same"],source_sha256=scope["strict_sha256"]),
        settlement_verified_rows=len(f),rows=len(f),fits=0,pressure_labels_read=0,scope_sha256=scope_sha,
        scope={"roster_ids":len(gate.roster),"history_ids":len(gate.history),"smoke_target_fixtures":limit},prepared_rows=len(prep),close_counts=dict(rep.close_counts),
        scoped_query_counts=dict(gate.calls),smoke=limit is not None)
    path=out/("corner_close_smoke.parquet" if limit is not None else "corner_close_dev.parquet")
    # Explicitly exclude any rows absent from original signed strict fixture census.
    temp=path.with_suffix(".tmp.parquet");f.to_parquet(temp,index=False);temp.replace(path)
    proof["files"]={path.name:runner.sha(path)}
    receipt=out/("close_smoke_receipt.json" if limit is not None else "receipt.json")
    rp=receipt.with_suffix(".tmp");rp.write_text(json.dumps(proof,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    rp.replace(receipt)
    if limit is None:runner.corner_close_receipt(path,rec)
    print("[Close] "+str(len(f))+" rows; training_ready="+str(proof["training_ready"]),flush=True)
    return proof


def aa_feature_stats(x):
    stats={}
    for c in runner.LIVE:
        a=x[c+"_old"].to_numpy(float);b=x[c+"_new"].to_numpy(float)
        nans=int((np.isnan(a)!=np.isnan(b)).sum());ok=np.isfinite(a)&np.isfinite(b)
        stats[c]=dict(common=int(ok.sum()),max_abs=float(np.abs(a[ok]-b[ok]).max()) if ok.any() else None,
                      nan_diff=nans,exact=bool(not np.isinf(a).any() and not np.isinf(b).any()
                                            and np.array_equal(a,b,equal_nan=True)))
    return stats


def stratified_aa(x,metadata):
    """Same authoritative full-history replay, not seven amputated histories.
    Sample across each season and include available positive source sentinels.
    Selection uses identity/time and missingness, never outcome or numerical edge."""
    meta=pd.DataFrame(metadata);meta["ss"]=meta.season.map(normalize_season)
    bad=x.loc[x._merge.ne("both"),"match_id"]
    out={}
    for ss,g in meta.groupby("ss"):
        pool=g.loc[g.match_id.isin(x.match_id)].sort_values(["kickoff","match_id"])
        n=min(40,len(pool))
        if not n:continue
        ids=set(pool.iloc[np.linspace(0,len(pool)-1,n,dtype=int)].match_id)
        for c in runner.LIVE:
            avail=x.loc[x[c+"_old"].notna() & x.match_id.isin(pool.match_id),"match_id"]
            if not avail.isin(ids).any() and len(avail):
                ids.add(pool.loc[pool.match_id.isin(avail),"match_id"].iloc[0])
        sample=x.loc[x.match_id.isin(ids)&x._merge.eq("both")]
        stats=aa_feature_stats(sample)
        contracts=(not bad.isin(ids).any() and sample.unit_old.eq(sample.unit_new).all() and
                   np.array_equal(sample.hk_odds_old.to_numpy(),sample.hk_odds_new.to_numpy(),equal_nan=False))
        out[ss]={"fixtures":len(ids),"rows":len(sample),"exact":bool(contracts and all(v["exact"] for v in stats.values())),
                 "fixture_ids":[int(i) for i in sorted(ids)],"features":stats}
    return out


def scoped_aa(source,database,out,scope_path,scope_sha,limit=None):
    source=Path(source);out=Path(out).resolve();scope_path=Path(scope_path)
    runner.need(runner.sha(scope_path)==scope_sha,"scope manifest SHA不符")
    scope=json.loads(scope_path.read_text(encoding="utf-8-sig"))
    gate=ScopedSQL(source,database,scope,limit)
    runner.need(not out.is_relative_to(runner.MAIN.resolve()) and not out.is_relative_to(runner.ROOT.resolve()),"独立输出目录")
    out.mkdir(parents=True,exist_ok=True)
    t=time.monotonic()
    rep=runner.builder.Replay("dev",None,feature_missing_contract="v4.native_missing.v1",generation_schema=runner.builder.STRICT7,seasons="7s")
    frame=canonical_replay(source,database,out,gate,rep)
    strict=pd.read_parquet(source,columns=["match_id","market_key","side_tag","price_origin","line","hk_odds","unit",*runner.LIVE],
        filters=[("match_id","in",list(gate.roster))])
    # The historical corner-only experiment may never publish on a mismatched A/A.
    join=["match_id","market_key","side_tag","price_origin","line"]
    x=strict.merge(frame[join+["hk_odds","unit",*runner.LIVE]],on=join,how="outer",indicator=True,suffixes=("_old","_new"),validate="one_to_one")
    both=x._merge.eq("both")
    stats=aa_feature_stats(x.loc[both])
    mismatch=x.loc[both & (x.new_coach_w5_dir_old.isna()!=x.new_coach_w5_dir_new.isna()),["match_id","market_key","side_tag","new_coach_w5_dir_old","new_coach_w5_dir_new"]]
    mismatch.to_csv(out/"coach_mismatch_identity.csv",index=False)
    contract_same=len(strict)==len(frame)==len(x) and both.all() and x.loc[both,"unit_old"].eq(x.loc[both,"unit_new"]).all() and np.array_equal(x.loc[both,"hk_odds_old"].to_numpy(),x.loc[both,"hk_odds_new"].to_numpy(),equal_nan=False)
    exact=contract_same and all(v["exact"] for v in stats.values())
    strata={} if limit is not None else stratified_aa(x,scope["fixture_meta"])
    if limit is None:
        runner.need(set(strata)==DEVS and all(v["fixtures"]>=40 for v in strata.values()),"missing season strata")
        exact=exact and all(v["exact"] for v in strata.values())
    proof=dict(status="AA_PASS" if exact else "AA_FAIL",training_ready=False,smoke=limit is not None,rows_expected=len(strict),rows_replay=len(frame),common=int(both.sum()),
        scope_fixture_count=len(gate.roster),smoke_target_count=limit,features=stats,stratified_aa=strata,all_54f_aa=bool(exact),all_39f_aa=bool(exact and all(stats[c]["exact"] for c in runner.recipes.SLIM_FEATURES)),
        contracts_same=bool(contract_same),label_same=bool(x.loc[both,"unit_old"].eq(x.loc[both,"unit_new"]).all()),source_sha256=scope["strict_sha256"],scope_sha256=scope_sha,
        fits=0,pressure_labels_read=0,scoped_query_counts=dict(gate.calls),seconds=time.monotonic()-t)
    (out/"scoped_aa_receipt.json").write_text(json.dumps(proof,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8-sig")
    print("SCOPED AA",proof["status"],proof["rows_expected"],proof["rows_replay"],"seconds",round(proof["seconds"],2),flush=True)
    runner.need(exact,"BLOCKED: 原权威全特征A/A不等价")
    return proof


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--database",type=Path,required=True)
    ap.add_argument("--audit-out",type=Path,required=True)
    ap.add_argument("--limit",type=int)
    ap.add_argument("--aa-check",action="store_true",help="独立只读权威全特征A/A（先验签精确scope）")
    ap.add_argument("--build-close",action="store_true",help="通过同范围真实A/A后构建Close实验资产；Smoke不能签正式资产")
    ap.add_argument("--scope-manifest",type=Path)
    ap.add_argument("--scope-sha")
    ap.add_argument("--refresh-external-scope",action="store_true",help="重新封签 Dev-only 外部源身份")
    ap.add_argument("--replay-preflight",action="store_true",help="严格已授权签名rows场次内的真实部分特征A/A及scope反证")
    ap.add_argument("--native-only",action="store_true",help="全季极速三原生盘口对账；不构造派生训练特征")
    a=ap.parse_args()
    runner.need(a.limit is None or 1<=a.limit<=100,"短时验货不超过100场")
    if a.build_close or a.aa_check or a.refresh_external_scope:runner.need(a.scope_manifest is not None and a.scope_sha is not None,"scope signature required")
    if a.refresh_external_scope:refresh_external_scope(a.source,a.database,a.scope_manifest,a.scope_sha,a.audit_out)
    elif a.build_close:close_asset(a.source,a.database,a.audit_out,a.scope_manifest,a.scope_sha,a.limit)
    elif a.aa_check:scoped_aa(a.source,a.database,a.audit_out,a.scope_manifest,a.scope_sha,a.limit)
    elif a.replay_preflight:replay_preflight(a.source,a.database,a.audit_out)
    else:run(a.source,a.database,a.audit_out,a.limit,a.native_only)

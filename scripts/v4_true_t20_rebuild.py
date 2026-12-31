"""Build a new signed Dev/pressure generation without reading predictions or selecting bets."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import closing
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
import psutil
from core.common import BIG5_LEAGUES, FIVEDOLLAR_LEAGUES, normalize_season
from core.settlement import load_finished_fixtures, settle_contract_unit
from model.features import build_big5_v2 as b
from model.features.v2_prematch import _normalize_xi_input, v4_clean_odds
from model.features.v2_schedule_reader import _extract_xi, _extract_referee_name
from core.team_lookup import loose_key
from model.features.v32_new_features import compute_event_edge_features, EVENT_EDGE_COLUMNS
from scripts.v4_t20_quote_source import (COHORT, COHORT_7S, DEV, STRESS, EXPECTED, NATIVE, MISSING, quote_map,
                                         read_quotes, read_quotes_v3, read_early_quotes, stable, universe, utc)
from core.unified_quotes import CORNER_AH_FULL_BACKFILL, CORNER_AH_STRICT_5D
from app.v4_raw_wave import markets

ROOT=Path(__file__).resolve().parents[1]
MAIN=Path("D:/euro_football_pipeline")
DB=MAIN/"data/europe_football.sqlite3"
PREVIOUS=MAIN/"artifacts/v4_cards_catchup/full_template_v34_v4_v1/dev_only.parquet"
OLD_SHA="12a9c9f25ad33ea858d79a422749d9d540e0cd841fb06917f768d78c80ccaf3b"
OUT=MAIN/"artifacts/v4_true_t20"
F14=MAIN/"model/artifacts/v4_prod/big5_live_v4/f14_dev_frozen_20260701.json"
F14_SHA="8a7434eb4d5a816716a669d283f33cdaf14e3b49366850930b7abdee7e526f57"
ID=["match_id","market_key","side_tag","price_origin"]
KEY=ID+["line"]
UNIT=np.array([-1.,-.5,0.,.5,1.])
MODE="provider_last_tick_reconstruction"
BUILDER_FEATURE_SOURCES = (
    "scripts/v4_true_t20_rebuild.py", "scripts/v4_t20_quote_source.py", "code/core/unified_quotes.py",
    "model/features/build_big5_v2.py", "model/features/water_lines.py", "model/features/v3_common.py",
    "model/features/v2_loaders.py", "model/features/v32_new_features.py", "model/features/multi_season_state.py",
    "model/features/context_align.py", "model/features/history_buffer.py", "model/features/match_spine.py",
)
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(path):
    with Path(path).open("rb") as src:return hashlib.file_digest(src,"sha256").hexdigest()
def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding="utf-8")
def dt(s):
    return pd.to_datetime(s,utc=True,format="mixed")
def features():
    import yaml
    return yaml.safe_load((ROOT/"configs/research_base_v1.yaml").read_bytes())["tracks"]["big5_live"]["full_features"]


STRICT7="v4_t20_replay_v3_strict7"
PROXY7="v4_t20_replay_v3_titan_backfill"
V3_SCHEMAS=(STRICT7,PROXY7)

def validate_corner_coverage(coverage, *, smoke=False):
    """正式底表按赛季 fail-closed；极短 smoke 只记录覆盖率。"""
    if smoke:
        return
    if not coverage:
        raise ValueError("缺失赛季覆盖率")
    for season, ratio in coverage.items():
        # 早 3 季历史与进行中的 2026-27 赛季（最新轮次尚未归档）下限 90%；已完结近 4 季严守 95%。
        floor = 0.90 if season in (*COHORT_7S[:3], STRESS) else 0.95
        if not np.isfinite(ratio) or not floor <= float(ratio) <= 1:
            raise ValueError(f"corner_asian 覆盖率硬熔断：{season} {float(ratio):.3%} < {floor:.0%}")


def preceding_early(kickoff, cutoff):
    # 同一营业日的北京时间19:00尚未到达时没有早盘锚；不拿T−20充当19:00。
    anchor=(pd.Timestamp(kickoff)-pd.Timedelta(hours=4)).floor("D")+pd.Timedelta(hours=11)
    return anchor if anchor<=pd.Timestamp(cutoff) else None


class Replay:
    def __init__(self, role, limit=None, *, feature_missing_contract=None, generation_schema="legacy", seasons="4s"):
        self.feature_missing_contract = feature_missing_contract
        self.generation_schema, self.seasons = generation_schema, seasons
        self.cohort = COHORT_7S if generation_schema in V3_SCHEMAS and seasons == "7s" else COHORT
        self.role,self.limit=role,limit
        self.xi={};self.referee={};self.fifa_csv=MAIN/"output"/"分析基础"/"球队FIFA国脚损耗.csv";self.capture={};self.priced=[];self.stamps={};self.conflicts=Counter();self.expected=[];self.roster_counts={}
    def spine(self,f):
        f=f.copy()
        periods=f.season.map(normalize_season)
        f=f.loc[periods.isin(self.cohort if self.role=="dev" else self.cohort+(STRESS,))].copy()
        self.roster_counts={str(k):int(v) for k,v in f.loc[f.season.map(normalize_season).eq(STRESS) if self.role=="stress" else f.season.map(normalize_season).isin(self.cohort),"status"].value_counts(dropna=False).items()}
        f=f.loc[f.status.eq("finished")].copy()
        self.season_denominator=f.groupby(f.season.map(normalize_season)).fixture_id.nunique().to_dict()
        f["effective_as_of_utc"]=dt(f.kickoff_utc)-pd.Timedelta(minutes=20)
        f["decision_as_of_utc"]=f.effective_as_of_utc
        f=f.sort_values(["effective_as_of_utc","fixture_id"],kind="stable")
        if self.limit:
            # Deliberately narrow computational smoke, not usable as a training population.
            choice="2023-24" if self.role=="dev" else STRESS
            allowed=self.cohort if self.generation_schema in V3_SCHEMAS and self.role=="dev" else (choice,)
            f=f.loc[f.season.map(normalize_season).isin(allowed)].copy()
            if self.generation_schema==PROXY7 and self.role=="dev":
                import sqlite3
                ids=[int(x) for x in f.fixture_id]
                with sqlite3.connect(f"file:{DB.as_posix()}?mode=ro",uri=True) as conn:
                    titan=[]
                    for start in range(0,len(ids),700):
                        batch=ids[start:start+700];marks=",".join("?" for _ in batch)
                        titan.extend(conn.execute(f"SELECT fivedollar_id,bookmaker FROM titan_corner_odds WHERE fivedollar_id IN ({marks}) AND corner_ah_close_line IS NOT NULL AND corner_ah_close_h IS NOT NULL AND corner_ah_close_a IS NOT NULL AND bookmaker IN ('36*','Crow*')",batch).fetchall())
                    has_365={int(x[0]) for x in titan if x[1]=="36*"}
                    by_source={"36*":[],"Crow*":[]}
                    for fid,book in titan:
                        fid=int(fid)
                        if book=="36*": by_source["36*"].append(fid)
                        elif fid not in has_365: by_source["Crow*"].append(fid)
                    seasons_by_id=dict(zip(f.fixture_id.astype("int64"),f.season.map(normalize_season)))
                    candidates=list(dict.fromkeys([i for i in by_source["36*"] if seasons_by_id.get(i)=="2025-26"][:1000]+by_source["Crow*"][:1000]))
                    from core.unified_quotes import _strict_observed
                    cutoffs={int(row.fixture_id):pd.Timestamp(row.effective_as_of_utc).to_pydatetime() for row in f.loc[f.fixture_id.isin(candidates)].itertuples()}
                    observed,_,_=_strict_observed(conn,cutoffs)
                    missing={fid for fid,markets in observed.items() if "corner_asian" not in markets}
                by_book={"36*":[],"Crow*":[]}
                for fid,book in titan:
                    fid=int(fid)
                    if fid not in missing: continue
                    if book=="36*": by_book["36*"].append(fid)
                    elif book=="Crow*" and not any(int(x[0])==fid and x[1]=="36*" for x in titan): by_book["Crow*"].append(fid)
                recent_365=[fid for fid in by_book["36*"] if seasons_by_id.get(fid)=="2025-26"]
                print(f"[{time.strftime('%H:%M:%S')}] [smoke] 真实缺失候选 36*={len(recent_365)} / Crow*={len(by_book['Crow*'])}",flush=True)
                chosen=list(dict.fromkeys(recent_365[:max(1,self.limit//3)]+by_book["Crow*"][:max(1,self.limit-self.limit//3)]))
                chosen.extend(int(x) for x in f.fixture_id if int(x) not in chosen)
                selected=set(chosen[:self.limit])
                selected_books={fid:({book for row_id,book in titan if int(row_id)==fid}) for fid in selected}
                print(f"[{time.strftime('%H:%M:%S')}] [smoke] 选中球探来源={{{', '.join(sorted({b for books in selected_books.values() for b in books}))}}}",flush=True)
                f=f.loc[f.fixture_id.isin(selected)].copy()
            else:
                f=f.head(self.limit).copy()
        return f
    def load(self,db,spine):
        cut={int(fid):t.to_pydatetime() for fid,t in zip(spine.fixture_id,spine.effective_as_of_utc)}
        meta=spine.set_index("fixture_id",verify_integrity=True).to_dict("index")
        policy = CORNER_AH_FULL_BACKFILL if self.generation_schema==PROXY7 else CORNER_AH_STRICT_5D
        if self.generation_schema in V3_SCHEMAS:
            q,stats,self.stamps=read_quotes_v3(db,cut,corner_ah_policy=policy)
        else:
            q,stats,self.stamps=read_quotes(db,cut,corner_ah_policy=policy)
        self.conflicts.update(stats)
        if self.limit: print(f"[{time.strftime('%H:%M:%S')}] [smoke] backfill={self.conflicts['titan_365_backfilled']}/{self.conflicts['titan_crown_backfilled']}",flush=True)
        early_cut={}
        if self.generation_schema in V3_SCHEMAS:
            for fid, kickoff in zip(spine.fixture_id, spine.kickoff_utc):
                early_at=preceding_early(kickoff,cut[int(fid)])
                if early_at is not None:
                    early_cut[int(fid)]=early_at
            early=read_early_quotes(db,early_cut)
        else: early={}
        # Only link known ESPN fixture IDs. Distinct conflicting equal-time objects are not ordered by rowid.
        by_espn={(str(z["espn_event_id"]),z["league"],utc(z["kickoff_utc"])):i for i,z in meta.items() if pd.notna(z["espn_event_id"])}
        latest={}
        for key,lg,ko,ts,blob in db.execute("SELECT fixture_id,league,kickoff_utc,collected_at,payload FROM lineup_snapshots WHERE source='ESPN'"):
            fid=by_espn.get((str(key),lg,utc(ko)));t=utc(ts)
            if fid is None or t is None or t>cut[fid]:continue
            if fid not in latest or t>latest[fid][0]:latest[fid]=(t,{blob})
            elif t==latest[fid][0]:latest[fid][1].add(blob)
        for fid,(stamp,blobs) in latest.items():
            if len(blobs)!=1:continue
            blob=next(iter(blobs))
            try: raw=json.loads(blob)
            except (ValueError,TypeError): continue
            if not isinstance(raw,dict): continue
            sides={}
            ref=_extract_referee_name(raw)
            if ref and loose_key(str(ref)):self.referee[fid]=loose_key(str(ref))
            if self.feature_missing_contract is not None:
                from model.features.v2_schedule_reader import _bound_payload, strict_snapshot_xi
                rec = meta[fid]
                source_id = str(rec["espn_event_id"])
                match = {"home": rec.get("home_team"), "away": rec.get("away_team"), "league": rec["league"],
                         "kickoff_utc": rec["kickoff_utc"], "espn_match_id": source_id}
                snapshot = {"source": "ESPN", "source_fixture_identifier": source_id, "league": rec["league"],
                            "kickoff_utc": rec["kickoff_utc"], "collected_at": stamp, "raw_payload": blob}
                sides = strict_snapshot_xi("ESPN", _bound_payload(match, snapshot))
                if sides is not None:
                    self.xi[fid] = sides
                continue
            for side in ("home","away"):
                part=raw.get(side) or {}
                if part.get("confirmed") is not True:break
                form,players,_=_extract_xi(part,"",{},trust_raw_id=True)
                ids,gk=_normalize_xi_input(players)
                if len(ids)!=11 or len(set(ids))!=11:break
                sides[side]=dict(starters=ids,gk=gk,formation=form)
            if len(sides)==2:self.xi[fid]=sides
        # Cross-check actual capture separately. A matched historical price is not evidence of every feature's time.
        if self.role=="stress":
            for key,lg,ko,ts,blob in db.execute("SELECT fixture_id,league,kickoff_utc,collected_at,odds_json FROM odds_snapshots WHERE lower(source)='5dollar' AND lower(bookmaker)='bet365'"):
                try:fid=int(key)
                except (ValueError,TypeError):continue
                t=utc(ts)
                if fid not in cut or str(meta[fid]["league"])!=lg or normalize_season(meta[fid]["season"])!=STRESS or utc(ko)!=utc(meta[fid]["kickoff_utc"]) or t is None or not timedelta(0)<=cut[fid]-t<=timedelta(minutes=5):continue
                old=self.capture.get(fid)
                if old is None or t>old[0]:self.capture[fid]=(t,{blob})
                elif t==old[0]:old[1].add(blob)
        for i,fid in enumerate(q):
            period=normalize_season(meta[fid]["season"])
            self.expected.append((fid,period))
            if self.role=="stress" and period!=STRESS:continue
            legs=universe(fid,q[fid],early_quotes=early,decision_at=cut[fid] if self.generation_schema in V3_SCHEMAS else None); live=self.capture.get(fid); actual={}
            if live and len(live[1])==1:
                clean=v4_clean_odds(json.loads(next(iter(live[1]))))
                actual={(v["market_key"],v["side"]):(v["line"],v["hk_odds"]) for v in markets(clean)}
            for r in legs:
                rp=actual.get((r["market_key"],r["side_tag"]))
                r.update(season=period,capture_price_match=rp is not None and bool(np.allclose(rp,(r["line"],r["hk_odds"]),atol=1e-8,rtol=0)),
                         independent_capture_at=live[0].isoformat() if live and len(live[1])==1 else None,
                         confirmed_xi_at_cutoff=fid in self.xi)
            self.priced.extend(legs)
            if i and i%500==0:print(f"[{time.strftime('%H:%M:%S')}] [{i}/{len(q)}] cutoff quotes",flush=True)
        return {fid:quote_map(v) for fid,v in q.items()}

    def referee_known(self,fid,terminal_name):
        ref=self.referee.get(fid)
        return bool(ref and ref==loose_key(terminal_name or ""))
    def finalize(self,f,db):
        prices=pd.DataFrame(self.priced)
        need(not f.empty and not prices.empty,"No priced and settled rows; do not publish an empty generation")
        if self.role=="stress":f=f[f.season.eq(STRESS)].copy()
        f["match_id"]=f.match_id.astype(np.int64);prices["match_id"]=prices.match_id.astype(np.int64)
        f=f[f.market_key.isin(EXPECTED)].copy()
        # Legacy round-to-quarter projection is the signed emissions contract; never join a different line/price.
        prices["line"]=np.round(prices.line.to_numpy(float)*4)/4
        need(not f.duplicated(ID).any() and not prices.duplicated(ID).any(),"ambiguous candidate side")
        j=f.merge(prices,on=KEY+["season"],how="left",validate="one_to_one",indicator=True,suffixes=("","_source"))
        need(j._merge.eq("both").all(),"unexpected side/line vs independent pre-outcome ALL20 quote universe")
        need(np.allclose(j.hk_odds,j.hk_odds_source,atol=1e-6,rtol=0),"source price differs")
        j=j.drop(columns=["_merge","hk_odds_source"])
        if self.generation_schema in V3_SCHEMAS and "quote_bookmaker_source" in j:
            # 构表器已有同名的旧兼容展示列；以统一报价来源层的精确来源为权威值。
            j["quote_bookmaker"]=j["quote_bookmaker_source"]
            j=j.drop(columns=["quote_bookmaker_source"])
        j["match_id"]=j.match_id.astype(np.int64)
        j["quote_time"]=dt(j.quote_time);j["kickoff_utc"]=dt(j.kickoff_utc)
        j["label_available_at"]=dt(j.label_available_at);j["decision_at"]=j.kickoff_utc-pd.Timedelta(minutes=20)
        for c in ("decision_as_of_utc","live_cutoff_utc","_decision","_when"):j[c]=j.decision_at
        j["_ready"]=j.label_available_at
        need(j._ready.ge(j.kickoff_utc+pd.Timedelta(minutes=150)).all() and (j.quote_time.le(j.decision_at) | (j.quote_time.isna() & j.get("has_titan_close_parent",False))).all(),"clock or maturity violation")
        pairs=j.groupby(["match_id","market_key"],sort=False)
        need(pairs.size().eq(2).all(),"unpaired price")
        j["opp_hk_odds"]=pairs.hk_odds.transform("sum")-j.hk_odds
        j["quote_timing"]=MODE;j["side"]=j.side_tag
        if self.generation_schema in V3_SCHEMAS:
            j["bookmaker"]=j.quote_bookmaker
        else:
            j["bookmaker"]=np.where(j.price_origin.eq("observed"),"Bet365","model_derived")
            j["quote_bookmaker"]=j.bookmaker
        j["source_bookmaker"]=j.bookmaker;j["quote_timestamp"]=j.quote_time;j["snapshot_id"]=None
        # Explicitly price-conditioned F09/F14. Never use a July frozen F14 in a historical Dev month.
        raw=j.copy();raw["eff_line"]=raw["_s_tier_eff_line_raw"].fillna(raw.eff_line)
        clocks=dict(zip(j.match_id,j.decision_at));frozen=None
        if self.role=="stress":
            need(sha(F14)==F14_SHA,"wrong pre-season frozen F14")
            frozen=F14.read_bytes()
        edges=compute_event_edge_features(raw,db_path=db,as_of_utc=clocks,frozen_f14_bytes=frozen,s_tier_dtype="float64",
                                         strict_event_stream=self.feature_missing_contract is not None)
        for c in EVENT_EDGE_COLUMNS:j[c]=edges[c].to_numpy(np.float64)
        j["open_bm_spread"]=np.nan;j["open_line_shift_abs"]=np.nan
        if self.feature_missing_contract is not None:
            from model.features.v4_missing_contract import require_generation, finish_rows
            require_generation(self.feature_missing_contract)
            j=finish_rows(j,"live",require_discipline_masks=True)
        fcols=features();need(len(fcols)==len(set(fcols))==54 and not np.isinf(j[fcols].to_numpy(dtype=float)).any(),"non-finite or wrong feature contract")
        # Independent settlement pass, comparing physical U at new line, not historical frozen labels.
        with closing(b.open_readonly_db(db)) as con:
            ids=j.match_id.unique().tolist();actual={}
            for ix in range(0,len(ids),350):actual.update(load_finished_fixtures(con,ids[ix:ix+350]))
        result=np.array([settle_contract_unit(actual[str(r.match_id)],{"exec_line":r.line},
                    {"market_key":r.market_key,"mcat":r.mcat,"kind":r.kind,"side_tag":r.side_tag,"is_half":r.is_half})[0] for r in j.itertuples()],dtype=float)
        # 权威结算核心对脏半场统计（如半场 > 全场）返回 None/NaN，此类脏行直接剔除并计入 omitted_settlements。
        valid_settlement=np.isfinite(result)
        if not valid_settlement.all():
            print(f"[{time.strftime('%H:%M:%S')}] [t20_rebuild] 剔除权威结算拒算脏统计行={int((~valid_settlement).sum())}",flush=True)
            j=j.loc[valid_settlement].reset_index(drop=True)
            result=result[valid_settlement]
        diff_mask=~np.equal(result,j.unit.to_numpy())
        if diff_mask.any():
            sample=j.loc[diff_mask,["match_id","market_key","side_tag","line","unit"]].head(5).assign(core_unit=result[diff_mask][:5]).to_dict("records")
            raise ValueError(f"new-line settlement disagrees with independent settlement core ({int(diff_mask.sum())} rows): {sample}")
        need(len(j)>0,"no valid settled rows after authoritative settlement check")
        from scripts.v4_live_dual_devonly import b4
        mask=b4.geometry(j)[2]
        need((mask & (1<<np.searchsorted(UNIT,result)) !=0).all(),"settled state impossible at new line")
        j["legal_mask"]=mask;j["evidence_scope"]=MODE
        if self.generation_schema in V3_SCHEMAS:
            # 同场特征也可消费该角球市场；不能只删掉 Titan 报价行后自称严格 T-20。
            fixture_proxy=j.match_id.isin({int(row["match_id"]) for row in self.priced if row.get("has_titan_close_parent")})
            j["fixture_uses_close_proxy"]=fixture_proxy
            j.loc[fixture_proxy,"evidence_scope"]="counterfactual_mixed_titan_close"
            j.loc[j.has_titan_close_parent,"quote_timing"]="untimed_close_proxy"
            need(j.loc[j.has_titan_close_parent,"quote_time"].isna().all(),"proxy assigned a clock")
        self.census=prices
        self.omitted_settlements=int(len(prices)-len(j))
        return j.drop(columns=["_s_tier_eff_line_raw"]).sort_values(["kickoff_utc",*ID],kind="stable").reset_index(drop=True)


def compare(old,new):
    j=old[KEY+["hk_odds","unit"]].merge(new[KEY+["hk_odds","unit"]],on=ID,how="outer",suffixes=("_old","_new"),validate="one_to_one",indicator=True)
    both=j._merge.eq("both");same=both&np.isclose(j.line_old,j.line_new,atol=1e-8,rtol=0)
    return dict(old=len(old),new=len(new),shared_market_side=int(both.sum()),shared_strong_key=int(same.sum()),
             missing_side=int(j._merge.eq("left_only").sum()),added_side=int(j._merge.eq("right_only").sum()),
             changed_line=int((both&~same).sum()),changed_water_same_line=int((same&~np.isclose(j.hk_odds_old,j.hk_odds_new,atol=1e-6,rtol=0)).sum()),
             changed_settlement=int((both&j.unit_old.ne(j.unit_new)).sum()),same_line_different_settlement=int((same&j.unit_old.ne(j.unit_new)).sum()))


def run(role,limit=None,*,feature_missing_contract=None,generation_root=None,generation_schema="legacy",seasons="4s"):
    import sqlite3
    if generation_schema in V3_SCHEMAS: feature_missing_contract="v4.native_missing.v1"
    out_root=OUT
    if feature_missing_contract is not None or generation_root is not None:
        from model.features.v4_missing_contract import require_generation
        require_generation(feature_missing_contract)
        if generation_root is None or Path(generation_root).resolve().is_relative_to(OUT.resolve()):
            raise ValueError("new missing contract requires separate explicit generation root outside the legacy tree")
        out_root=Path(generation_root)
    begin=time.monotonic(); tag=(f"smoke-{role}-{limit}" if limit else role);dest=out_root/tag
    need(not dest.exists(),"generation exists; verify or select a new explicit generation, never overwrite")
    out_root.mkdir(exist_ok=True,parents=True)
    rep=Replay(role,limit,feature_missing_contract=feature_missing_contract,generation_schema=generation_schema,seasons=seasons);need(DB.is_file() and DB.stat().st_size>1000,"missing authoritative SQLite")
    print(f"[{time.strftime('%H:%M:%S')}] [0/3] {tag} provider history, no old predictions",flush=True)
    with TemporaryDirectory(prefix=".t20-",dir=out_root) as temp:
        stage=Path(temp)/"gen";stage.mkdir()
        frame=b.build_big5_v2_dataset(db_path=DB,out_path=stage/"unused.parquet",checkpoint_dir=stage,feature_version="v3",water_kappas="poisson",t20_replay=rep)
        if generation_schema==PROXY7 and limit:
            print(f"[{time.strftime('%H:%M:%S')}] [smoke] output bookmakers={frame.quote_bookmaker.value_counts().to_dict()}",flush=True)
            need({"Titan_365","Titan_Crown"}.issubset(set(frame.quote_bookmaker)),"smoke sample did not exercise both Titan fallback sources")
            need(frame[["quote_age_min","early_to_t20_line_delta","early_to_t20_water_delta"]].notna().any().all(),"smoke sample has no observed early/T20 dynamic features")
        active_cohort=rep.cohort
        need((frame.season.isin(active_cohort) if role=="dev" else frame.season.eq(STRESS)).all(),"mixed output season roles")
        need(not frame.duplicated(KEY).any() and frame.match_id.dtype==np.int64,"wrong strong key")
        need(sha(PREVIOUS)==OLD_SHA,"old reference signature changed")
        filters=[("season","in",list(COHORT))]
        oldpath=PREVIOUS
        if role=="stress":
            from scripts.v4_cards_stress_2627 import RAW,RAW_SHA
            oldpath = RAW if RAW.is_file() else MAIN / "model/artifacts/datasets" / RAW.name
            need(sha(oldpath)==RAW_SHA,"old exposure price source changed")
            filters=[("season","==",STRESS)]
        old=pd.read_parquet(oldpath,columns=KEY+["season","hk_odds","unit"],filters=filters)
        old=old.loc[old.market_key.isin(EXPECTED)&old.hk_odds.gt(0)].copy()
        if limit:old=old[old.match_id.isin([fid for fid,_ in rep.expected])]
        compare_frame=frame.loc[frame.season.isin(COHORT)] if generation_schema in V3_SCHEMAS and role=="dev" else frame
        diff=compare(old,compare_frame)
        coverage={}
        if generation_schema in V3_SCHEMAS:
            observed=rep.census.loc[rep.census.market_key.eq("corner_asian") & rep.census.price_origin.eq("observed")].groupby("season").match_id.nunique()
            seasons_to_check=rep.cohort if role=="dev" else (STRESS,)
            for season in seasons_to_check:
                n=rep.season_denominator.get(season,0)
                ratio=float(observed.get(season,0)/n) if n else 0.0;coverage[str(season)]=ratio
            if generation_schema==PROXY7:
                validate_corner_coverage(coverage,smoke=bool(limit))
            elif not limit:
                need(all(0 < f <= 1 for f in coverage.values()),"missing strict corner stratum")
        frame.to_parquet(stage/"rows.parquet",index=False)
        rep.census.to_parquet(stage/"all_candidates_before_labels.parquet",index=False)
        # Snapshot provenance is inventoried separately, including fixtures with no eligible quote.
        ids=[(int(i),p) for i,p in rep.expected if role=="dev" or p==STRESS]
        n=frame.groupby("match_id").size().to_dict()
        pd.DataFrame([dict(match_id=np.int64(i),season=p,settled_rows=n.get(i,0),has_independent_fresh_capture=i in rep.capture and len(rep.capture[i][1])==1,
                   confirmed_xi_at_cutoff=i in rep.xi) for i,p in ids]).to_parquet(stage/"roster.parquet",index=False)
        pd.DataFrame([(np.int64(i),k,*v) for (i,k),v in rep.stamps.items() if role=="dev" or i in n],
              columns=["match_id","market","latest_provider_at","values_sha256","archive_fetched_at"]).to_parquet(stage/"source_endpoints.parquet",index=False)
        schema_name=generation_schema if generation_schema in V3_SCHEMAS else "v4_t20_replay_v2"
        rec=dict(schema=schema_name, seasons=list(active_cohort) if role=="dev" else [STRESS], corner_asian_coverage_by_season=coverage,
                 titan_backfill_counts={k:int(v) for k,v in rep.conflicts.items() if "titan_" in k},
                 code_sha256={n:sha(ROOT/n) for n in BUILDER_FEATURE_SOURCES},role=role,probe=bool(limit),science_fits=0,
                 maturity="frozen schedule reconstruction; no independent historical first_seen for provider ticks",
                 sqlite=str(DB),empty_named_db_bytes=(MAIN/"data/football.db").stat().st_size if (MAIN/"data/football.db").exists() else None,
                 selection="latest eligible provider timestamp; identical duplicates coalesce; conflicting/invalid last timestamp unavailable",
                 wrong_1900_lock_count=rep.conflicts["erroneous_early_locks"],observed_dates_are_not_capture=True,full_spine_by_status=rep.roster_counts, executable_archive="not_established", fixtures_roster=len(ids),rows=len(frame),priced_before_labels=len(rep.census),
                 missing_or_unknown_settlement=rep.omitted_settlements,market_count=int(frame.market_key.nunique()),markets_sorted=sorted(frame.market_key.unique()),
                 rows_with_fresh_capture_same_price=int(frame.capture_price_match.sum()),source_diagnostics=rep.conflicts,
                 confirmed_xi_fixtures=int(frame.loc[frame.confirmed_xi_at_cutoff,"match_id"].nunique()),features=features(),
                 fifa_csv_sha256=sha(rep.fifa_csv), ref_previous_sha256=sha(oldpath),diff=diff,f14_frozen_sha256=F14_SHA if role=="stress" else None,
                 files={p.name:sha(p) for p in stage.glob("*.parquet")},seconds=round(time.monotonic()-begin,2),
                 peak_mib=round(getattr(psutil.Process().memory_info(),"peak_wset",psutil.Process().memory_info().rss)/1048576,1))
        if feature_missing_contract is not None:
            rec.update(
                clock_provenance_version=2,
                schema=schema_name if generation_schema in V3_SCHEMAS else "v4_t20_replay_v2_native_missing_v1",
                feature_missing_contract=feature_missing_contract,
            )
            rec["code_sha256"]["model/features/v4_missing_contract.py"]=sha(ROOT/"model/features/v4_missing_contract.py")
        write(stage/"receipt.json",rec)
        stage.rename(dest)
    print(f"[{time.strftime('%H:%M:%S')}] [3/3] {dest} {len(frame)} rows {rec['seconds']}s {rec['peak_mib']}MiB",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--role",choices=("dev","stress"),required=True);p.add_argument("--smoke",type=int)
    p.add_argument("--feature-missing-contract",choices=["v4.native_missing.v1"]);p.add_argument("--generation-root",type=Path)
    p.add_argument("--generation-schema",choices=("legacy",*V3_SCHEMAS),default="legacy")
    p.add_argument("--seasons",choices=("4s","7s"))
    a=p.parse_args()
    if a.smoke is not None:need(1<=a.smoke<=30,"smoke is 1..30 fixtures")
    selected_seasons=a.seasons or ("7s" if a.generation_schema in V3_SCHEMAS else "4s")
    run(a.role,a.smoke,feature_missing_contract=a.feature_missing_contract,generation_root=a.generation_root,generation_schema=a.generation_schema,seasons=selected_seasons)

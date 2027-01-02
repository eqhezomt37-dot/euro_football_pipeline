"""Dev-only missing-native quote replay. Keep original strict rows bit-exact; only emit new whole opportunities."""
from __future__ import annotations
import argparse,json,time
from collections import Counter
from contextlib import closing
from pathlib import Path
import numpy as np
import pandas as pd
from core.common import normalize_season,open_readonly_db
from core.settlement import load_finished_fixtures,settle_contract_unit
from core.unified_quotes import NATIVE,stable
from model.features.v2_prematch import valid_v4_quote
from app.v4_raw_wave import markets
from scripts.v4_t20_quote_source import parents,quote_map
from scripts import v4_build_corner_close_train as cc,v4_build_card_close_train as card,v4_clean_rebuild_6w as runner,v4_sameenv_gc as gc,v4_sameenv_anchor as a

U=runner.U
K=["match_id","market_key"]
SIDE=runner.EXTRA_KEY
need=a.need;sha=a.sha;read=a.read
GOAL=("asian_handicap","asian_handicap_half","goal_line","goal_line_half")
FULL="missing_only_prepared_dev.parquet"
SCHEMA="v42.missing_only.prepared.v1"


def read_goal(db,sub,ids,marks,counts):
    out={i:{} for i in ids}
    for fid,blob in db.execute(f"SELECT fixture_id,bet365_json FROM fixture_odds WHERE fixture_id IN ({marks})",ids):
        raw=json.loads(blob or "{}");need(isinstance(raw,dict),"bad Bet365 JSON")
        for k in GOAL:
            q=(raw.get(k) or {}).get("closing") or {};first,second=("home","away") if NATIVE[k]=="hcap" else ("over","under")
            try:line,x,y=(float(q[t]) for t in ("line",first,second))
            except (KeyError,TypeError,ValueError,OverflowError):continue
            if valid_v4_quote(NATIVE[k],line,x,y):out[int(fid)][k]=(None,{"line":line,first:x,second:y},"Bet365_closing","untimed_close")
    return out


def merge_native(strict,close):
    need(set(strict)<=set(NATIVE) and set(close)<=set(NATIVE),"not native")
    # Each entry is one complete verified bilateral native market, never one direction or a stale common price.
    add={k:v for k,v in close.items() if k not in strict}
    mixed={**strict,**add}
    need(all(mixed[k]==v for k,v in strict.items()),"T20 parent overwritten")
    return mixed,set(add)


def missing_opportunities(original,generated):
    # Opportunity key ignores line and side; never treat changed price or changed settlement as new.
    return set(generated)-set(original)


class MixedReplay(cc.CloseReplay):
    def __init__(self):
        super().__init__(); self.added=set();self.native_add=Counter();self.missing_sources={}
    def load(self,db,spine):
        # Bypass CloseReplay.load: it removes every common corner quote. Read strict canonical source unchanged.
        raw=runner.builder.Replay.load(self,db,spine)
        old={}
        for x in self.priced:old.setdefault(int(x["match_id"]),[]).append(x)
        output=[]
        chosen=spine[["fixture_id","season","league","kickoff_utc"]].rename(columns={"fixture_id":"match_id"}).copy()
        chosen["season"]=chosen.season.map(normalize_season);chosen["kickoff_utc"]=pd.to_datetime(chosen.kickoff_utc,utc=True)
        for start in range(0,len(chosen),300):
            sub=chosen.iloc[start:start+300];ids=list(map(int,sub.match_id));marks=",".join("?" for _ in ids)
            quotes=[reader(db,sub,ids,marks,self.close_counts) for reader in (read_goal,cc.read_close_sources,card.read_card_sources)]
            for fid,ss in sub[["match_id","season"]].itertuples(index=False,name=None):
                fid=int(fid);oldrows=old.get(fid,[]);existing=raw.setdefault(fid,{})
                strict={}
                for mk in NATIVE:
                    if mk not in existing:continue
                    rows=[x for x in oldrows if x["market_key"]==mk]
                    need(len(rows)==2 and len({x["side_tag"] for x in rows})==2,"raw strict native not complete bilateral")
                    x=rows[0];v=existing[mk]["closing"]
                    need(stable({mk:stable(v)})==x["parent_values_sha256"],"strict parent hash mismatch")
                    strict[mk]=(pd.Timestamp(x["quote_time"]),v,x["quote_bookmaker"],x["quote_price_kind"])
                close={k:v for qq in quotes for k,v in qq[fid].items()}
                mixed,new=merge_native(strict,close)
                if not new:output.extend(oldrows);continue
                for k in new:
                    existing[k]={"closing":mixed[k][1]};self.native_add[k]+=1
                before={x["market_key"] for x in oldrows};lookup={(x["market_key"],x["side_tag"]):x for x in oldrows}
                for row in markets(existing):
                    mk=row["market_key"]
                    if mk not in runner.builder.EXPECTED:continue
                    if NATIVE.get(mk,"team_total")!="hcap" and mk!="corner_asian_half" and row["line"]<=0:continue
                    ps=parents(mk,mixed);need(ps and set(ps)<=set(mixed),"missing actual parent")
                    uses_close=any(k in new for k in ps)
                    if not uses_close:
                        x=lookup.get((mk,row["side"]))
                        need(x is not None and abs(x["line"]-row["line"])<1e-8 and abs(x["hk_odds"]-row["hk_odds"])<1e-8,"strict-only parent changed")
                        output.append(x);continue
                    stamps={k:mixed[k][0].isoformat() if mixed[k][0] is not None else None for k in ps}
                    sources={k:mixed[k][2] for k in ps};values={k:mixed[k][1] for k in ps}
                    n=mk in NATIVE;book=sources[mk] if n else "model_derived"
                    x=dict(match_id=fid,market_key=mk,side_tag=row["side"],line=row["line"],hk_odds=row["hk_odds"],price_origin=row["price_origin"],
                        quote_time=None,provider_parents=json.dumps(stamps,sort_keys=True),parent_values_sha256=stable({k:stable(v) for k,v in values.items()}),
                        parent_sources=json.dumps(sources,sort_keys=True),parent_values_json=json.dumps(values,sort_keys=True),market_first_seen_utc="UNKNOWN",
                        has_titan_close_parent=any(v=="Titan_365_closing" for v in sources.values()),has_crown_parent=False,quote_bookmaker=book,
                        quote_price_kind="untimed_close_training" if n else "model_derived",quote_age_min=np.nan,early_to_t20_line_delta=np.nan,early_to_t20_water_delta=np.nan,
                        season=ss,capture_price_match=False,independent_capture_at=None,confirmed_xi_at_cutoff=fid in self.xi)
                    if mk not in before:self.added.add((fid,mk));self.missing_sources[(fid,mk)]=sources
                    output.append(x)
        self.priced=output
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
        corner=j.quote_time.isna()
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
        corner=j.quote_time.isna()
        j["evidence_scope"]=np.where(corner,"untimed_close_training_only",b.MODE)
        j["fixture_uses_close_proxy"]=corner
        self.census=prices
        self.omitted_settlements=int(len(prices)-len(j))
        added=pd.MultiIndex.from_frame(j[["match_id","market_key"]]).isin(self.added); runner.need(j.loc[added,"quote_time"].isna().all(),"new mixed row must carry untimed Close parent")
        return j.loc[added].drop(columns=["_s_tier_eff_line_raw"]).sort_values(["kickoff_utc",*b.ID],kind="stable").reset_index(drop=True)




def verified_candidates(source):
    rec=read(source/"dev"/"receipt.json")
    path=source/"dev"/"all_candidates_before_labels.parquet"
    need(sha(path)==rec["files"]["all_candidates_before_labels.parquet"],"strict native opportunity source changed")
    return pd.read_parquet(path,columns=K).drop_duplicates()


def verify_appended(strict,extra):
    runner.check_extra_key(strict);runner.check_extra_key(extra)
    need(not pd.MultiIndex.from_frame(extra[K]).isin(pd.MultiIndex.from_frame(strict[K])).any(),"common opportunity overwrite")
    need(extra.groupby(K).size().eq(2).all() and extra.groupby(K).unit.sum().eq(0).all(),"partial or asymmetric added pair")
    need(extra.season.isin(runner.DEV_SEASONS).all() and extra._decision.eq(extra.kickoff_utc-pd.Timedelta(minutes=20)).all()
         and extra._ready.ge(extra.kickoff_utc+pd.Timedelta(minutes=150)).all()
         and extra.quote_time.isna().all() and extra.fixture_uses_close_proxy.eq(True).all()
         and extra.has_crown_parent.eq(False).all(),"wrong added source/clock")
    mask=runner.b4.geometry(extra)[2]
    yy=np.searchsorted(U,extra.unit.to_numpy())
    need(np.isin(extra.unit,U).all() and np.array_equal(mask,extra.legal_mask) and ((mask&(1<<yy))!=0).all(),"illegal added outcome geometry")
    need(set(strict)==set(extra) and extra[strict.columns].dtypes.equals(strict.dtypes),"mixed prepared schema differs")
    result=pd.concat([strict,extra[strict.columns]],ignore_index=True)
    # No recomputation of original row features, quote metadata, five-state priors or labels after append.
    need(result.iloc[:len(strict)].reset_index(drop=True).equals(strict.reset_index(drop=True)),"strict prepared rows changed")
    runner.check_extra_key(result)
    return result


def prepare_extra(source,raw,strict):
    from pyarrow.parquet import ParquetFile
    original=source/"dev"/"rows.parquet";schema=ParquetFile(original).schema.names
    cols=[c for c in runner.LOAD_ROLE_COLS if c in schema]
    t=pd.read_parquet(original,columns=cols)
    need(set(cols)<=set(raw),"mixed raw missing features")
    need(not pd.MultiIndex.from_frame(raw[K]).isin(pd.MultiIndex.from_frame(t[K])).any(),"raw common overwritten")
    # Only new rows consume the mixed theoretical quote context. Preserve all original prepared rows independently.
    mix=runner.prepare_training_rows(pd.concat([t,raw[cols]],ignore_index=True))
    pos=pd.MultiIndex.from_frame(mix[K]).isin(pd.MultiIndex.from_frame(raw[K]))
    extra=mix.loc[pos].reset_index(drop=True)
    verify_appended(strict,extra)
    return extra


def counts(extra):
    return {m:dict(rows=int(extra.mcat.eq(m).sum()),native_rows=int((extra.mcat.eq(m)&extra.market_key.isin(NATIVE)).sum()),
                   fixtures=int(extra.loc[extra.mcat.eq(m),"match_id"].nunique())) for m in ("goal","corner","card")}


def save_extra(out,extra,training_ready,proof,raw=None):
    out.mkdir(parents=True,exist_ok=True)
    paths={}
    if raw is not None:
        p=out/"mixed_native_and_derived_raw.parquet";tmp=p.with_suffix(".tmp.parquet");raw.to_parquet(tmp,index=False);tmp.replace(p);paths[p.name]=sha(p)
    p=out/FULL;need(not p.exists(),"refuse overwrite");tmp=p.with_suffix(".tmp.parquet");extra.to_parquet(tmp,index=False);tmp.replace(p);paths[p.name]=sha(p)
    rec=dict(schema=SCHEMA,source=a.DEV,role="dev",training_ready=training_ready,fully_mixed_replay=training_ready,
        original_overwrites=0,common_rows_exact=True,pressure_labels_read=0,fits=0,rows=len(extra),counts=counts(extra),
        **proof,files=paths)
    tmp=out/"receipt.tmp";runner.write(tmp,rec);tmp.replace(out/"receipt.json")
    return rec


def build(source,close,db,out,scope,scope_sha):
    need(not out.exists() and not any(out.is_relative_to(x.resolve()) for x in (runner.MAIN,runner.ROOT,source)),"protected/fresh out")
    gc.source_guard(source,close)
    need(sha(scope)==scope_sha and scope_sha=="116d1a587e2f4bd9c39d5dfb05e4a37d2dca6fb2726a8540af8a01fe9fa239c0","unknown approved scope")
    gate=cc.ScopedSQL(source/"dev"/"rows.parquet",db,read(scope))
    out.mkdir(parents=True);rep=MixedReplay();t=time.monotonic()
    raw=cc.canonical_replay(source/"dev"/"rows.parquet",db,out,gate,rep)
    strict,_=runner.load_role(source,"dev",False)
    # Only fixtures already present in the signed settled strict table. Added rows never introduce a new unsupported fixture identity.
    raw=raw.loc[raw.match_id.isin(strict.match_id)].reset_index(drop=True)
    base=verified_candidates(source)
    need(not pd.MultiIndex.from_frame(raw[K]).isin(pd.MultiIndex.from_frame(base[K])).any(),"would overwrite available native or derived T20 quote")
    runner.check_extra_key(raw)
    for row in raw.itertuples():
        pv=json.loads(row.parent_values_json);ps=json.loads(row.parent_sources);ts=json.loads(row.provider_parents)
        need(set(pv)==set(ps)==set(ts) and stable({k:stable(v) for k,v in pv.items()})==row.parent_values_sha256
             and any(v is None for v in ts.values()) and all((v is None)==ps[k].endswith("_closing") for k,v in ts.items()),"bad mixed parent lineage")
    extra=prepare_extra(source,raw,strict)
    need(len(extra)>0,"no new mature eligible rows")
    rec=save_extra(out,extra,True,dict(scope_sha=scope_sha,close_receipt_sha=gc.CLOSE_REC,
        original_prepared_rows=len(strict),raw_rows=len(raw),native_candidates=dict(rep.native_add),
        code_sha=runner.dual.code_sha(__file__),seconds=time.monotonic()-t),raw=raw)
    print(rec["counts"],flush=True)


def smoke_extra(source,out,strict,corner):
    # Transport/fit-only smoke from signed actual corner AllClose native prices, not mixed-context features.
    # The formal loader rejects this flag; no claim of production-ready mixed features or goal/card fallback.
    pool=verified_candidates(source)
    mask=corner.market_key.isin(cc.NATIVE)&~pd.MultiIndex.from_frame(corner[K]).isin(pd.MultiIndex.from_frame(pool[K]))
    extra=corner.loc[mask].reset_index(drop=True)
    need(len(extra)>0,"no real missing native close pairs for plumbing smoke")
    verify_appended(strict,extra)
    return save_extra(out,extra,False,dict(scope="native corner signed close plumbing only; full mixed replay not run",original_prepared_rows=len(strict)))


def load_extra(path,strict,smoke):
    rec=read(path/"receipt.json");need(rec["schema"]==SCHEMA and rec["source"]==a.DEV and rec["role"]=="dev" and rec["original_overwrites"]==0 and rec["common_rows_exact"] and rec["pressure_labels_read"]==0,
         "sidecar provenance")
    need((smoke or (rec["training_ready"] is True and rec["fully_mixed_replay"] is True and rec.get("code_sha")==runner.dual.code_sha(__file__))),"BLOCKED: full signed mixed replay not built")
    need(all(sha(path/k)==v for k,v in rec["files"].items()),"sidecar bytes drift")
    extra=pd.read_parquet(path/FULL);need(len(extra)==rec["rows"] and counts(extra)==rec["counts"],"sidecar coverage")
    verify_appended(strict,extra)
    return extra,sha(path/FULL)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","close","db","out","scope"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--scope-sha",required=True);x=p.parse_args();build(x.source.resolve(),x.close.resolve(),x.db.resolve(),x.out.resolve(),x.scope.resolve(),x.scope_sha)


if __name__=="__main__":main()


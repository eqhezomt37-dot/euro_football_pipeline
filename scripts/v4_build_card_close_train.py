"""Dev-only card closing feature asset; canonical feature replay, no late validation."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scripts import v4_build_corner_close_train as cc, v4_clean_rebuild_6w as r
from model.features.v2_prematch import valid_v4_quote
from scripts.v4_t20_quote_source import parents,quote_map
from app.v4_raw_wave import markets
from core.unified_quotes import stable

NATIVE=("card_asian","card_line")
MARKETS=frozenset((*NATIVE,"home_card_ft","away_card_ft"))
SCHEMA="v4_card_close_training_features_v1"
K=r.EXTRA_KEY
need=r.need

def read_card_sources(db,sub,ids,marks,counts):
    out={i:{} for i in ids};seen=set()
    for fid,blob in db.execute(f"SELECT fixture_id,bet365_json FROM fixture_odds WHERE fixture_id IN ({marks})",ids):
        need(fid not in seen,"duplicate Bet365 main fixture");seen.add(fid)
        raw=json.loads(blob or "{}");need(isinstance(raw,dict),"bad Bet365 JSON")
        for k in NATIVE:
            q=(raw.get(k) or {}).get("closing") or {};a,b=("home","away") if k=="card_asian" else ("over","under")
            try: ln,x,y=(float(q[c]) for c in ("line",a,b))
            except (KeyError,TypeError,ValueError,OverflowError):continue
            if not valid_v4_quote("hcap" if k=="card_asian" else "total",ln,x,y):continue
            out[fid][k]=(None,{"line":ln,a:x,b:y},"Bet365_closing","untimed_close")
    for q in out.values():
        for k in NATIVE:counts[("Bet365_closing:" if k in q else "missing:")+k]+=1
    return out

class CardCloseReplay(cc.CloseReplay):
    close_markets=MARKETS
    native_markets=NATIVE
    read_sources=staticmethod(read_card_sources)
    persist_parent_values=True

def check_rows(f,strict):
    r.check_extra_key(f)
    need(f.mcat.eq("card").all() and f.market_key.isin(MARKETS).all() and f.season.isin(r.DEV_SEASONS).all()
         and f.kickoff_utc.lt(r.FREEZE).all() and f.quote_time.isna().all()
         and f.quote_timing.eq("untimed_close_training_only").all() and f.fixture_uses_close_proxy.eq(True).all()
         and f.has_crown_parent.eq(False).all() and f.has_titan_close_parent.eq(False).all()
         and f._decision.eq(f.decision_at).all() and f.decision_at.eq(f.kickoff_utc-pd.Timedelta(minutes=20)).all()
         and f._ready.eq(f.label_available_at).all() and f._ready.ge(f.kickoff_utc+pd.Timedelta(minutes=150)).all()
         and f.side.eq(f.side_tag).all() and f.match_id.dtype==np.int64,"card close clock/scope")
    n=f.market_key.isin(NATIVE)
    need(f.loc[n,"price_origin"].eq("observed").all() and f.loc[~n,"price_origin"].eq("model_derived").all()
         and f.loc[n,"source_bookmaker"].eq("Bet365_closing").all()
         and f.loc[~n,"source_bookmaker"].eq("model_derived").all() and f.source_bookmaker.eq(f.quote_bookmaker).all(),
         "wrong native/derived source")
    need(f.groupby(["match_id","market_key"]).size().eq(2).all()
         and f.groupby(["match_id","market_key"]).unit.sum().eq(0).all(),"broken bilateral settlement")
    native=f.loc[n].set_index(["match_id","market_key","side_tag"])
    for fid,mk,ss,src,stamp,digest,values in f[["match_id","market_key","side_tag","parent_sources","provider_parents","parent_values_sha256","parent_values_json"]].itertuples(index=False,name=None):
        p=parents(mk,{})
        q=json.loads(src);ts=json.loads(stamp);pv=json.loads(values)
        need(set(pv)==set(p) and stable({k:stable(v) for k,v in pv.items()})==digest,"parent value signature mismatch")
        need(set(p)==set(q)==set(ts) and all(x=="Bet365_closing" for x in q.values()) and all(x is None for x in ts.values()),"bad close parent proof")
        # Recompute signed native parent prices and loaned lineage. Rounded HK storage can differ by 1ulp
        # so parent hashes are verified during independent canonical quote generation, not invented from display water.
        need(all((fid,k,"home" if k=="card_asian" else "over") in native.index for k in p)
             and isinstance(digest,str) and len(digest)==64,"missing actual close parent")
    # Recompute every emitted native/derived quote from the independently recorded parent values.
    for fid,g in f.groupby("match_id",sort=False):
        q={}
        for x in g.loc[g.market_key.isin(NATIVE),"parent_values_json"]:
            for k,v in json.loads(x).items():
                need(k not in q or q[k][1]==v,"parent quote conflict");q[k]=(None,v,"Bet365_closing","untimed_close")
        prices={(x["market_key"],x["side"]):x for x in markets(quote_map(q))}
        for row in g.itertuples(index=False):
            x=prices.get((row.market_key,row.side_tag));need(x is not None and abs(x["line"]-row.line)<1e-8 and abs(x["hk_odds"]-row.hk_odds)<1e-6,"parent independently rederived quote mismatch")
    mc=["match_id","season","kickoff_utc","_decision","_ready"]
    sc=strict[mc].drop_duplicates();fc=f[mc].drop_duplicates()
    need(not sc.match_id.duplicated().any() and not fc.match_id.duplicated().any()
         and pd.MultiIndex.from_frame(fc).isin(pd.MultiIndex.from_frame(sc)).all(),"close clock/fixture identity")
    ma=r.b4.geometry(f)[2];y=np.searchsorted(r.U,f.unit.to_numpy())
    need(np.isin(f.unit,r.U).all() and np.array_equal(ma,f.legal_mask) and ((ma&(1<<y))!=0).all(),"illegal card outcome")

def canonical_asset(source,database,out,scope_path,scope_sha,limit=None):
    source=source.resolve();out=out.resolve()
    need(not any(out.is_relative_to(x.resolve()) for x in (r.ROOT,r.MAIN)),"protected out")
    need(source.name=="rows.parquet" and source.parent.name=="dev" and (limit is None or 1<=limit<=100),"invalid source/smoke")
    need(not (out/"receipt.json").exists() and not (out/"card_close_dev.parquet").exists() and not (out/"card_close_smoke.parquet").exists(),"fresh out")
    aa=cc.scoped_aa(source,database,out,scope_path,scope_sha,limit)
    need(aa["all_54f_aa"] and aa["all_39f_aa"] and aa["contracts_same"],"strict replay AA")
    scope=json.loads(scope_path.read_text(encoding="utf-8-sig"));gate=cc.ScopedSQL(source,database,scope,limit)
    rep=CardCloseReplay();start=time.monotonic()
    f=cc.canonical_replay(source,database,out,gate,rep)
    strict=pd.read_parquet(source,columns=[*r.EXTRA_KEY,"season","kickoff_utc","_decision","_ready"],filters=[("match_id","in",list(gate.roster))])
    # The complete strict fixture spine is the sole eligible training universe.
    f=f.loc[f.match_id.isin(strict.match_id)].reset_index(drop=True)
    if limit is not None:f=f.loc[f.match_id.isin(gate.smoke_ids)].reset_index(drop=True)
    need(len(f)>0,"no card closes in scope")
    check_rows(f,strict)
    rec=json.loads((source.parent/"receipt.json").read_bytes())
    prep=r.prepare_training_rows(f[[c for c in r.LOAD_ROLE_COLS if c in f]])
    if limit is not None:
        raw=pd.read_parquet(source,columns=[c for c in r.LOAD_ROLE_COLS if c in f],filters=[("match_id","in",list(gate.smoke_ids))])
        d=r.prepare_training_rows(raw)
    else:
        need(aa["rows_expected"]==rec["rows"],"full AA census drift")
        d,_=r.load_role(source.parent.parent,"dev",False)
    need(set(prep)==set(d) and prep[d.columns].dtypes.equals(d.dtypes) and len(prep),"prepared matrix schema drift")
    proof=dict(schema=SCHEMA,training_ready=limit is None,role="dev",strict_dev_sha256=scope["strict_sha256"],
       feature_missing_contract=r.recipes.COMMON["missing"],features=r.LIVE,quote_clock="untimed_close_training_only",
       history_pass="dev_scoped_canonical_replay",source="Bet365_closing_only",scope_sha256=scope_sha,
       t20_feature_aa=dict(rows=aa["rows_expected"],all_features_exact=aa["all_54f_aa"],all_contracts_exact=aa["contracts_same"],source_sha256=scope["strict_sha256"]),
       rows=len(f),prepared_rows=len(prep),settlement_verified_rows=len(f),fits=0,pressure_labels_read=0,
       scope={"roster_ids":len(gate.roster),"history_ids":len(gate.history),"smoke_target_fixtures":limit},smoke=limit is not None,
       smoke_ids=sorted(gate.smoke_ids) if limit is not None else [],close_counts=dict(rep.close_counts),
       per_market=f.groupby(["season","market_key"]).size().rename("rows").reset_index().to_dict("records"),
       close_seconds=time.monotonic()-start)
    p=out/("card_close_smoke.parquet" if limit else "card_close_dev.parquet")
    tmp=p.with_suffix(".tmp.parquet");f.to_parquet(tmp,index=False);tmp.replace(p)
    proof["files"]={p.name:r.sha(p)};r.write(out/("smoke_receipt.json" if limit else "receipt.json"),proof)
    print("[CardClose]",len(f),"training_ready",proof["training_ready"],flush=True)

def load_asset(path,dev,src,source_rec,smoke=False):
    p=Path(path);receipt=p.parent/("smoke_receipt.json" if smoke else "receipt.json")
    z=json.loads(receipt.read_bytes());aa=z["t20_feature_aa"]
    need(z["schema"]==SCHEMA and z["role"]=="dev" and z["training_ready"] is (not smoke)
         and z["smoke"] is smoke and z["source"]=="Bet365_closing_only" and z["strict_dev_sha256"]==r.source_rows_sha(source_rec)
         and z["feature_missing_contract"]==r.recipes.COMMON["missing"] and z["features"]==r.LIVE
         and z["quote_clock"]=="untimed_close_training_only" and z["history_pass"]=="dev_scoped_canonical_replay"
         and aa["all_features_exact"] and aa["all_contracts_exact"] and aa["source_sha256"]==r.source_rows_sha(source_rec)
         and (smoke or aa["rows"]==source_rec["rows"]) and z["rows"]==z["settlement_verified_rows"]>0
         and z["fits"]==z["pressure_labels_read"]==0 and z["files"]=={p.name:r.sha(p)},"unsealed or wrong close asset")
    seasons=pd.read_parquet(p,columns=["season"]);need(seasons.season.isin(r.DEV_SEASONS).all() and len(seasons)==z["rows"],"nondev rows")
    f=pd.read_parquet(p)
    # strict prepared dev retains only eligible rows, raw source retains all fixture identities needed by close additions.
    strict=pd.read_parquet(Path(src)/"dev/rows.parquet",columns=["match_id","season","kickoff_utc","_decision","_ready"])
    check_rows(f,strict)
    prep=r.prepare_training_rows(f[[c for c in r.LOAD_ROLE_COLS if c in f]])
    need(set(prep)==set(dev) and prep[dev.columns].dtypes.equals(dev.dtypes),"matrix schema differs")
    return prep[dev.columns],z

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("source","database","out","scope"):p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--scope-sha",required=True);p.add_argument("--limit",type=int)
    a=p.parse_args(argv);canonical_asset(a.source,a.database,a.out,a.scope,a.scope_sha,a.limit)

if __name__=="__main__":main()

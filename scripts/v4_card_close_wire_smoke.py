"""Real quote-wire two-round smoke; intentionally NOT a full historical feature replay."""
from pathlib import Path
import argparse,json,time
import numpy as np,pandas as pd
from contextlib import closing
from collections import Counter
from core.common import open_readonly_db
from core.settlement import load_finished_fixtures,settle_contract_unit
from app.v4_raw_wave import markets
from scripts.v4_t20_quote_source import quote_map,parents
from scripts import v4_card_close_48m as c,v4_build_card_close_train as b,v4_clean_rebuild_6w as r
def main():
 p=argparse.ArgumentParser(description=__doc__)
 for n in ("source","database","card","old-plan","gc","out"):p.add_argument("--"+n,type=Path,required=True)
 x=p.parse_args();t=time.monotonic();c.c.init(x.source,2)
 dev=r.STATE["dev"];win="2023-24_2023-09";cut,trs=c.c.folds(dev,win);strict=trs[1]
 # Only signed Dev card fixture IDs, before first Dev evaluation. Enough data to exercise real closing labels.
 ids0=strict[["match_id","season","league","kickoff_utc","_ready","_decision"]].drop_duplicates().sort_values("kickoff_utc").head(30)
 raw=pd.read_parquet(x.source/"dev/rows.parquet",filters=[("match_id","in",list(ids0.match_id))])
 changed=[];selected=set();counts=Counter();all_quote=[]
 with closing(open_readonly_db(x.database)) as db:
  c.need(db.execute("pragma query_only").fetchone()==(1,),"sqlite not readonly")
  for sub,ids,marks in b.cc.scope_ids(db,ids0):
   quotes=b.read_card_sources(db,sub,ids,marks,counts);facts=load_finished_fixtures(db,ids)
   for fid,q in quotes.items():
    for m in markets(quote_map(q)):
     mk=m["market_key"]
     if mk not in b.MARKETS:continue
     c.need(set(parents(mk,q))<=set(q),"missing parent")
     kind="hcap" if mk=="card_asian" else "total" if mk=="card_line" else "team_total"
     unit=settle_contract_unit(facts[str(fid)],{"exec_line":m["line"]},{"market_key":mk,"mcat":"card","kind":kind,"side_tag":m["side"],"is_half":False})[0]
     if unit is None or not np.isfinite(unit):continue
     all_quote.append(dict(match_id=np.int64(fid),market_key=mk,side_tag=m["side"],line=m["line"],hk=m["hk_odds"],unit=unit))
     # Apply only same-line native pairs, so this wiring smoke has no fabricated label or missing derived dependencies.
     if mk not in b.NATIVE:continue
     ix=raw.index[raw.match_id.eq(fid)&raw.market_key.eq(mk)&raw.side_tag.eq(m["side"])&raw.line.eq(m["line"])]
     if len(ix)!=1:continue
     k=ix[0];c.need(unit==raw.at[k,"unit"],"same-line settlement changed")
     if abs(raw.at[k,"hk_odds"]-m["hk_odds"])>1e-10:
      changed.append(dict(match_id=np.int64(fid),market_key=mk,side_tag=m["side"],line=m["line"],old=raw.at[k,"hk_odds"],close=m["hk_odds"],unit=unit))
      selected.add(int(fid))
      raw.at[k,"hk_odds"]=m["hk_odds"]
      raw.at[k,"quote_time"]=pd.NaT;raw.at[k,"quote_timestamp"]=pd.NaT
      raw.at[k,"quote_timing"]="untimed_close_training_only";raw.at[k,"fixture_uses_close_proxy"]=True
      raw.at[k,"quote_price_kind"]="untimed_close_training";raw.at[k,"quote_bookmaker"]="Bet365_closing";raw.at[k,"source_bookmaker"]="Bet365_closing";raw.at[k,"bookmaker"]="Bet365_closing"
      raw.at[k,"quote_age_min"]=np.nan;raw.at[k,"early_to_t20_line_delta"]=np.nan;raw.at[k,"early_to_t20_water_delta"]=np.nan
 c.need(len(changed)>0,"no actual changed same-line prices")
 # Complete pairs, recalc two-sided water; historical context remains frozen, hence not eligible scientific evidence.
 raw=raw[raw.match_id.isin(selected)].copy()
 raw["opp_hk_odds"]=raw.groupby(["match_id","market_key"]).hk_odds.transform("sum")-raw.hk_odds
 change=raw.quote_timing.eq("untimed_close_training_only")
 a=1/(1+raw.hk_odds);b0=1/(1+raw.opp_hk_odds);raw.loc[change,"mkt_water_skew"]=(a/(a+b0)-.5)[change]
 prepared=r.prepare_training_rows(raw[list(dict.fromkeys(k for k in r.LOAD_ROLE_COLS if k in raw))])
 prepared=prepared.loc[prepared.mcat.eq("card"),dev.columns].copy()
 c.need(prepared.dtypes.equals(dev.dtypes) and prepared._ready.le(cut).all(),"smoke schema")
 x.out.mkdir(parents=True,exist_ok=True);pd.DataFrame(all_quote).to_csv(x.out/"real_close_contracts.csv",index=False,encoding="utf-8-sig");pd.DataFrame(changed).to_csv(x.out/"changed_pairs.csv",index=False,encoding="utf-8-sig")
 sm=x.out/"wire_only.parquet";prepared.to_parquet(sm,index=False)
 r.STATE.update(card_close=prepared,card_close_receipt={"smoke":True,"smoke_ids":list(selected)},card_close_sha=c.sha(sm))
 old=c.read(x.old_plan);rr={}
 for f in c.F:
  _,rec,h=c.verify_base(x.card,old,win,f);rr[f]=dict(receipt=h,fold=rec["fold"],env=c.env_sig(rec["audit_env"]))
 pair=x.gc/"pairs"/c.a.ALL/win/"pair.receipt.json";gcproof={f:dict(receipt=c.sha(x.gc/"cells"/c.a.ALL/win/f/"gc.receipt.json")) for f in c.F}
 anchor=dict(windows={win:dict(card=rr,gc=gcproof,gc_pair=c.sha(pair))})
 doc=c.census(x.source,sm,anchor,[win],True);c.need(not doc[win]["shared"],"unchanged smoke")
 r.write(x.out/"smoke_plan.json",doc)
 c.run(x.source,doc,win,x.out/"cells",[42],True,2)
 c.score.evaluate(x.out/"cells",x.gc,doc,x.out/"score",[win],[42],True,packet_loader=c.loader(x.card,old),arms=c.ARMS)
 r.write(x.out/"wire_receipt.json",dict(status="WIRE_ONLY",training_ready=False,formal_feature_replay=False,window=win,physical_fits=2,changed_rows=len(changed),actual_close_contracts=len(all_quote),selected_fixtures=len(selected),seconds=time.monotonic()-t,cloud_calls=0,pressure_labels_read=0))
 print("real quote/settlement wire smoke PASS, NOT full Close feature replay",flush=True)
if __name__=="__main__":main()

"""Independent zero-fit upper bound for whether the three lineup columns can vary in six real Dev windows."""
from collections import Counter
from contextlib import closing
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from core.common import BIG5_LEAGUES,normalize_season
from model.features.match_spine import build_match_spine
from model.features import build_big5_v2 as b
from scripts.v4_true_t20_rebuild import DB,OUT,sha,write,need
from scripts.v4_t20_quote_source import COHORT,DEV,utc
from scripts.v34_phase1a_train import WINDOWS as SIX
def run():
    t=time.monotonic()
    dest=OUT/"preflight-lineup-inventory"
    need(not dest.exists(),"inventory already frozen")
    z=build_match_spine(db_path=DB,leagues=BIG5_LEAGUES)
    z=z.loc[z.status.eq("finished") & z.season.map(normalize_season).isin(COHORT)]
    # Counts are upper bounds: this independent pass includes any ESPN snapshot, even incomplete lineups.
    keys={(str(r.espn_event_id),r.league,utc(r.kickoff_utc)):(int(r.fixture_id),normalize_season(r.season),str(r.kickoff_utc)[:7])
          for r in z.itertuples() if r.espn_event_id is not None and utc(r.kickoff_utc) is not None}
    all_ids={int(r.fixture_id):(normalize_season(r.season),str(r.kickoff_utc)[:7]) for r in z.itertuples()}
    hits=set()
    with closing(b.open_readonly_db(DB)) as con:
        for eid,league,k,timestamp in con.execute("SELECT fixture_id,league,kickoff_utc,collected_at FROM lineup_snapshots WHERE source='ESPN'"):
            ko=utc(k);obs=utc(timestamp);meta=keys.get((str(eid),league,ko))
            if meta and obs and obs<=ko-timedelta(minutes=20):hits.add(meta[0])
    report={}
    for label,ids in [("warmup_and_dev",set(all_ids)),("dev",set(i for i,(s,m) in all_ids.items() if s in DEV))]+[
            (w,set(i for i,(s,m) in all_ids.items() if w==s+"_"+m)) for w in SIX]:
        report[label]=dict(roster=len(ids),with_any_matching_espn_snapshot_at_cutoff=len(ids & hits))
    zero=all(report[w]["with_any_matching_espn_snapshot_at_cutoff"]==0 for w in SIX)
    row=dict(status="BLOCKED_NO_TIME_PROVEN_FORM" if zero else "CHECK_CONFIRMED_FORM_VARIATION",
             denominator="finished retrospective roster, not quoted-row denominator",windows=report,
             physical_fits=0,elapsed_sec=round(time.monotonic()-t,2),source="lineup_snapshots/ESPN; exact fixture/league/kickoff, collected_at <= KO-20m")
    OUT.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=OUT) as temp:
        p=Path(temp)/"generation";p.mkdir();write(p/"receipt.json",row);p.rename(dest)
    print(row,sha(dest/"receipt.json"),flush=True)
if __name__=="__main__":run()

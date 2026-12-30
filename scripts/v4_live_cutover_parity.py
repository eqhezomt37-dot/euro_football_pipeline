"""Bounded local dry-run with real frozen weights, real historical features, no training/publication."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import psutil


def main():
    a=argparse.ArgumentParser();a.add_argument("--assets",required=True,type=Path)
    a.add_argument("--sample-rows",type=int,default=480)
    args=a.parse_args()
    if not 64<=args.sample_rows<=1500: a.error("bounded diagnostic: 64..1500 rows")
    proc=psutil.Process(); cpus=proc.cpu_affinity()[:2];proc.cpu_affinity(cpus)
    started=time.perf_counter()
    from verification.live_cutover import C,SOURCE,assets,recipe
    from products.settlement import five_state_geometry
    from prediction.frozen_live_heads import predict
    from scripts import v4_cards_stress_head as oracle
    rid=recipe()[0];b=assets(args.assets,rid)
    directory=args.assets / "v4_cards_catchup/full_template_v34_v4_v1"
    p=directory/"dev_only.parquet"
    h=sha256()
    with p.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20),b""): h.update(chunk)
    if h.hexdigest()!=SOURCE: raise ValueError("unexpected Dev feature bytes")
    # Stored records are market-sorted, not fixture-sorted. Pick full fixtures from a card-covered stratum.
    import pyarrow.dataset as ds
    src=ds.dataset(p,format="parquet")
    roster=src.to_table(columns=["match_id","mcat"]).to_pandas()
    covered=roster.groupby("match_id",sort=False).mcat.nunique()
    ids=covered.index[covered.eq(3)][:max(2,args.sample_rows//40)].tolist()
    raw=src.to_table(filter=ds.field("match_id").isin(ids)).to_pandas()
    # No deployment inference in historical time: only numerical implementation parity on exact signed rows.
    last=raw._ready.max()
    f=raw.loc[raw.season.ne("2026-27")].copy()
    if len(f)!=len(raw) or (f._ready>=oracle.CUTOFF).any(): raise ValueError("not pre-cutoff Dev inputs")
    f=f.loc[~(f.kind.isin(["total","team_total"])&f.line.le(0))].copy()
    f=oracle.b4.enrich(oracle.b4.contract_quotes(f),"B04_B_5state_init_score")
    f=f.assign(side_tag=f.side)
    cols=b["columns"]; mask=five_state_geometry(f)[2]
    # Preserve original D+D and replacing card algorithm as independent gold source.
    st={"verified_bytes":{"model_weights":{k:val for k,val in b["dual"].items() if k!="prior.json"},
                          "learned_prior": b["dual"]["prior.json"]}}
    old=oracle.predict_dual(f,cols,st); card=f.mcat.eq("card")
    prior,tree=oracle.load_card(args.assets/C,cols,SOURCE)
    old[card]=oracle.predict_card(f.loc[card],cols,prior,tree)
    tic=time.perf_counter();new=predict(f,cols,b["dual"],b["card"],mask); scoring=time.perf_counter()-tic
    bad=np.max(np.where((mask[:,None] & (1<<np.arange(5)))==0,new,0.))
    err=np.max(np.abs(old-new))
    if err>2e-14 or bad!=0 or not np.allclose(new.sum(1),1,atol=2e-14,rtol=0) or not card.any() or card.all():
        raise ValueError(f"historical parity failure {err}, illegal mass {bad}")
    rss=proc.memory_info()
    print(json.dumps(dict(status="LOCAL_DRY_RUN",release=rid,**{"dual_sha":b["cfg"]["dual_manifest"],
        "card_sha":b["cfg"]["card_manifest"],"f14_sha":b["cfg"]["f14_sha256"]},
        fixtures=int(f.match_id.nunique()),rows=len(f),cat=f.mcat.value_counts().to_dict(),source_sha=SOURCE,
        latest_sample_maturity=str(last), fits=0, forecast_parity_max_abs=float(err), illegal_mass=float(bad),
        scoring_seconds=round(scoring,3),wall_seconds=round(time.perf_counter()-started,3),
        peak_rss_mib=round(getattr(rss,"peak_wset",rss.rss)/2**20,1),cpu_affinity=cpus,
        machine="local_windows_no_ram_limit",actual_ecs_2c2g=False,publication=False),ensure_ascii=False))


if __name__=="__main__": main()

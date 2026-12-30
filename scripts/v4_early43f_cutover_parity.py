"""Bounded local inference/resource check on a verified Early pack; not a live-wave proof."""
from argparse import ArgumentParser
from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
import psutil
import pyarrow.dataset as ds

from scripts.v4_early43f_freeze import file_sha
from scripts import v4_early_dual_devonly as early
from scripts.v4_early43f_stress import METADATA
from verification.live_cutover import early_assets, recipe
from prediction.frozen_live_heads import predict


def main():
    a=ArgumentParser(__doc__);a.add_argument("--assets",type=Path,required=True)
    a.add_argument("--smoke-pack",action="store_true");args=a.parse_args()
    start=time.monotonic();proc=psutil.Process();cores=proc.cpu_affinity()[:2];proc.cpu_affinity(cores)
    folder=args.assets/"big5_early_v4" if (args.assets/"big5_early_v4").is_dir() else args.assets
    rid=recipe("early",file_sha(folder/"MANIFEST.json"))[0]
    b=early_assets(folder,rid,smoke=args.smoke_pack)
    if file_sha(early.DATA)!=early.PIN:raise ValueError("wrong sample source")
    data=ds.dataset(early.DATA,format="parquet")
    fids=data.to_table(columns=["match_id","season"]).to_pandas()
    ids=fids.loc[fids.season.eq("2025-26"),"match_id"].drop_duplicates().iloc[:12].tolist()
    raw=data.to_table(columns=list(dict.fromkeys(b["columns"]+METADATA+["label_available_at","unit"])),
                      filter=ds.field("match_id").isin(ids)).to_pandas()
    raw,_,_=early.strict_early(raw)
    raw["side"]=raw.side_tag;raw["market"]=raw.market_key;raw["_decision"]=raw.cutoff_1900_utc
    b4=early.b4;g=b4.enrich(b4.contract_quotes(raw),early.MEMBERS[0][0]);mask=b4.geometry(g)[2]
    tic=time.monotonic();p=predict(g,b["columns"],b["dual"],None,mask,seeds=b["seeds"]);latency=time.monotonic()-tic
    early.validate_probs(p,mask,g.unit.to_numpy())
    info=proc.memory_info()
    print(json.dumps(dict(status="SMOKE_ONLY" if args.smoke_pack else "LOCAL_DRY_RUN",release=rid,fixtures=int(g.match_id.nunique()),
        rows=len(g),members=len(b["dual"])-1,features=len(b["columns"]),scoring_seconds=round(latency,3),
        elapsed_seconds=round(time.monotonic()-start,3),peak_rss_mib=round(getattr(info,"peak_wset",info.rss)/2**20,1),
        affinity=cores,illegal_mass=0.,source_sha=early.PIN,actual_ecs_2c2g=False,ram_limit=False,fits=0,publication=False),ensure_ascii=False))


if __name__=="__main__":main()

import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from scripts import v4_sameenv_jobs as j
from scripts import v4_sameenv_score as s


def test_shards_are_exhaustive_paired_and_alternatives_not_additive():
    ws=[str(i) for i in range(28)]+["freeze"]
    runs=[(f,w) for _,f,part in j.chunks(ws) for w in part]
    assert sorted(runs)==sorted((f,w) for f in j.FAMILIES for w in ws)
    for _,f,part in j.chunks(ws):
        gr=j.grid(part,f); assert len(gr)==2*len(part)
        j.check_contract({"parts":{"a":gr}},f,part)
        with pytest.raises(ValueError):
            j.check_contract({"parts":{"a":gr[:1]}},f,part)
    assert j.payload_names("xgboost")==({"head_xgboost.json"}|{f"xgb-{s}.ubj" for s in j.SEEDS}|{f"gc_seed_{s}.parquet" for s in j.SEEDS})


def test_formal_score_rejects_smoke_and_nonbitexact_cards(tmp_path):
    arm="AllCorner_GC_sameenv"; w="freeze"; f=tmp_path/arm/w;f.mkdir(parents=True)
    (f/"pair.receipt.json").write_text(json.dumps(dict(schema="sameenv.gc-pair.v1",arm=arm,window=w,seeds=j.SEEDS,smoke=True)))
    with pytest.raises(ValueError):s.packet(tmp_path,arm,w)
    q=pd.DataFrame(dict(match_id=[1],market_key=["card"],side_tag=["over"],line=[2.5],opportunity_key=["a"],window_id=[w],partition=["evaluation"],unit=[1.],base_hk=[.81],mcat=["card"],quote_price_kind=["observed_tick"],fixture_uses_close_proxy=[False],price_origin=["observed"],decision_at=[1],kickoff_utc=[2]))
    for n in s.r.P:q["base_"+n]=np.float64(.2)
    other=q.copy();s.same_rows(q,other)
    other.loc[0,"base_"+s.r.P[0]]=np.nextafter(.2,0.)
    with pytest.raises(ValueError,match="card drift"):s.same_rows(q,other)
    other=q.copy();other["base_hk"]+=.01
    with pytest.raises(ValueError,match="unpaired"):s.same_rows(q,other)

def test_local_plan_contract_roundtrip_offline(monkeypatch,tmp_path):
    import importlib.util
    import sys
    import hashlib
    from pathlib import Path
    from types import SimpleNamespace
    import pytest
    guard=Path.home()/".gemini/config/skills/cloud-compute-harvest/scripts"
    if not (guard/"cloud_transfer_guard.py").exists(): pytest.skip("optional AGY offline harvest adapter unavailable")
    monkeypatch.syspath_prepend(str(guard))
    import cloud_transfer_guard as g
    from scripts import v4_sameenv_jobs as job
    runid="test-run";name="kg1-lgb";fam="lightgbm";wins=["2023-24_2023-09"]
    ct={"run_id":runid,"shard":name,"parts":{"p01":job.grid(wins,fam)}}
    plan=tmp_path/"plan";plan.mkdir();job.write(plan/(name+".json"),ct)
    job.write(plan/"plan.json",{"run_id":runid,"shards":{name:{"family":fam,"windows":wins,"contract":name+".json","device":"cpu"}}})
    def synthetic(cmd,check):
        root=Path(cmd[cmd.index("--out-root")+1])
        for m in job.grid(wins,fam):
            dest=root/m; dest.parent.mkdir(parents=True,exist_ok=True); hashes={}
            for n in job.payload_names(fam):
                b=n.encode(); (dest.parent/n).write_bytes(b);hashes[n]=hashlib.sha256(b).hexdigest()
            job.write(dest,{"family":fam,"files":hashes})
    monkeypatch.setattr(job.subprocess,"run",synthetic)
    sealed=tmp_path/"sealed";unpacked=tmp_path/"unpacked"
    job.remote(SimpleNamespace(plan=plan,shard=name,dest=sealed,source=tmp_path,close=tmp_path))
    assert g.verify_harvest(sealed,ct)==1
    working=tmp_path/"kaggle";working.mkdir();job.export_kaggle(sealed,ct,working);assert g.verify_harvest(working,ct)==1
    args=SimpleNamespace(contract=plan/(name+".json"),harvest=sealed,dest=unpacked)
    job.unpack(args);job.unpack(args)
    for m in job.grid(wins,fam):
        assert (unpacked/m).is_file()
    arbitrary=(unpacked/job.grid(wins,fam)[0]).parent/"lgb-42.txt"
    arbitrary.write_bytes(b"unrelated")
    with pytest.raises(ValueError,match="conflicting"):job.unpack(args)

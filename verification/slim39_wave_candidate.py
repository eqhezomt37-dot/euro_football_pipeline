"""只读已验收包，离线求值单波，不调度、不发布、不读取当前波赛后标签。"""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prediction.frozen_live_heads import UNIT
from products.policy import _FIVE_P, mirror_five_state
from verification.live_cutover import _time, card_gate, decide, validate_wave
from verification.slim39_wave_parity import require


def code_pin():
    root=Path(__file__).resolve().parents[1]
    members=("verification/slim39_wave_candidate.py","verification/slim39_fifa.py",
             "verification/live_cutover.py","release/m4_slim39.py","prediction/feature_transforms.py",
             "products/policy.py","products/settlement.py","model/features/v2_loaders.py",
             "infrastructure/settlement_leaves.py","prediction/frozen_live_heads.py","verification/v4_inference_bundle.py",
             "model/features/v3_common.py","model/features/v2_prematch.py","code/app/check_freshness.py","code/ingest/stage_fifa_csv.py")
    h={name:sha256((root/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest() for name in members}
    return sha256(json.dumps(h,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def load_packet(root, pin):
    def signed(name, h):
        require(not (root/name).is_symlink(), "linked packet member")
        data=(root/name).read_bytes()
        require(sha256(data).hexdigest()==h, "packet digest mismatch: "+name)
        return data
    meta=json.loads(signed("packet.json",pin))
    require(meta["schema"]=="m4-slim39-shadow-wave-v1", "wrong packet version")
    names={"rows.parquet","earlier_today.parquet","history.parquet","proof.json","fixtures.json","issued.json"}
    require(set(meta["files"])==names, "incomplete signed packet")
    items={}
    for name in sorted(names):
        data=signed(name,meta["files"][name])
        items[name]=pd.read_parquet(BytesIO(data)) if name.endswith(".parquet") else json.loads(data)
    return meta,items


def bind_inputs(frame, proof, at):
    require(not (set(frame) & {"unit","pure_unit","settlement","pnl_w","unbeaten","hit","target"}), "outcomes forbidden in current wave")
    require(frame.eligible.dtype==np.bool_ and frame.fixture_uses_close_proxy.dtype==np.bool_
            and not frame.fixture_uses_close_proxy.any(), "unsigned or proxy source not supported in T-20 drill")
    for r in frame.itertuples(index=False):
        d=proof[f"{r.match_id}/{r.opportunity_key}"]
        for name in ("eligible","fixture_uses_close_proxy","opportunity_key","quote_price_kind"):
            item=d[name]
            require(item["value"]==getattr(r,name) and isinstance(item["source_id"],str) and bool(item["source_id"].strip())
                    and _time(item["available_at"])<=at, "unbound current row: "+name)
    # JSON timestamps are ISO strings; the shared checker compares actual values, not format.
    rows=frame.copy()
    for name in ("kickoff_utc","decision_at"):
        rows[name]=rows[name].map(lambda v:_time(v).isoformat())
    checked_proof={k:dict(v) for k,v in proof.items()}
    for v in checked_proof.values():
        for c in ("decision_at","kickoff_utc"):
            v[c]={**v[c],"value":_time(v[c]["value"]).isoformat()}
    return rows,checked_proof


def run_wave(meta, items, bundle, model_pin, packet_pin, score, fifa):
    require(meta["release_sha256"]==model_pin==bundle.manifest_sha256, "incompatible packet/model")
    at=_time(meta["decision_at"]); started=_time(meta["started_at"])
    require(at<=started<=at+pd.Timedelta(seconds=300), "outside scheduled launch deadline")
    current=items["rows.parquet"]
    require(not current.empty, "no candidate opportunities; use independent signed empty-day drill")
    require(isinstance(items["fixtures.json"],dict) and set(items["fixtures.json"])==set(current.match_id.astype(str)), "fixture coverage differs")
    cols=list(bundle.features)
    params=dict(mode="live_wave",min_season_round=5,ev_min=.10,history_ev_floor=.10,
                exec_water_min=.70,history_water_min=.70,history_days=60,q_quantile=.70,
                history_unit="wave_fixture_best",history_maturity="mature_only",
                cap_mode="ratio",cap_ratio=.30,cap=None,hard_cap=None,mirror_sym=False)
    require(meta["code_sha256"]==code_pin(), "candidate code pin mismatch")
    release="m4.slim39."+model_pin+"."+meta["code_sha256"]
    wrapper=dict(release=release,columns=cols,cfg={"selection":params},schema={
        "feature_schema":[[c,"float64"] for c in cols],"missing_and_cold_start":{"missing":"native_nan"}})
    raw,proof=bind_inputs(current,items["proof.json"],at)
    for name in cols:
        require(raw[name].dtype.kind in "fiu", "non-numeric signed feature: "+name)
        raw[name]=raw[name].astype("float64")
    f=validate_wave(raw,proof,wrapper,at)
    if "side" in f:
        require(f.side.eq(f.side_tag).all(),"ambiguous contract side")
    f["side"]=f.side_tag
    fifa.check_rows(f,items["fixtures.json"])
    p=score(f,bundle)
    f[list(_FIVE_P)]=p
    f["ev_unit"]=p @ UNIT
    # Mirror on the complete paired pool before referee/fixture eligibility or price filtering.
    f=card_gate(mirror_five_state(f))
    earlier,hist=items["earlier_today.parquet"],items["history.parquet"]
    for prior in (earlier,hist):
        if not prior.empty:
            require(prior.model_recipe_id.eq(release).all() and prior.score_stage.eq("post_mirror").all(),
                    "previous packet not a signed mirrored score from this release")
            require(prior.decision_at.map(_time).lt(at).all() and
                    prior.available_at.map(_time).le(prior.decision_at.map(_time)).all(),"future history input")
    if not hist.empty:
        require(hist.label_available_at.map(_time).lt(at).all() and
                hist.label_available_at.map(_time).ge(hist.kickoff_utc.map(_time)+pd.Timedelta(minutes=150)).all(),
                "history is not mature")
    f["eligible"] &= f.team_played_min.ge(4)
    picks,_=decide(f,earlier,hist,items["issued.json"],wrapper,at)
    keys=set() if picks.empty else set(zip(picks.match_id,picks.opportunity_key))
    f["selected"]=[k in keys for k in zip(f.match_id,f.opportunity_key)]
    f["packet_sha256"],f["release_sha256"]=packet_pin,model_pin
    return f[["decision_at","kickoff_utc","match_id","opportunity_key","mcat","legal_mask","line","hk_odds",
              *_FIVE_P,"ev_unit","eligible","selected","packet_sha256","release_sha256"]]


def main():
    from release.m4_slim39 import load_slim39,score_slim39
    from verification.slim39_fifa import FifaSupply
    c=argparse.ArgumentParser(description=__doc__)
    for n in ("packet","packet-sha256","package","release-sha256","fifa-dir","out"):
        c.add_argument("--"+n,required=True)
    a=c.parse_args()
    meta,items=load_packet(Path(a.packet),a.packet_sha256)
    bundle=load_slim39(Path(a.package),a.release_sha256)
    fifa=FifaSupply(a.fifa_dir,meta["fifa_sha256"],meta["decision_at"])
    f=run_wave(meta,items,bundle,a.release_sha256,a.packet_sha256,score_slim39,fifa)
    with Path(a.out).open("xb") as file:
        f.to_parquet(file,index=False)
    print(json.dumps({"status":"OFFLINE_CANDIDATE","rows":len(f),"selected":int(f.selected.sum())}))

if __name__=="__main__":
    main()

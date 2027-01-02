"""离线 M4 单波验收。签名参照来自独立冻结模型；不是替生产采集或切流。"""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from prediction.frozen_live_heads import UNIT
from products.policy import _FIVE_P


def require(condition, message):
    if not condition:
        raise ValueError(message)


def keyed(frame, release, packet):
    require(len(frame) and frame.columns.is_unique, "empty or ambiguous wave; use separate empty-day drill")
    x = frame.copy()
    require(x.match_id.dtype == np.int64 and x.match_id.gt(0).all(), "expected positive int64 fixture ID")
    require(x.opportunity_key.map(lambda k: isinstance(k, str) and bool(k.strip())).all(), "invalid contract key")
    require(x.release_sha256.eq(release).fillna(False).all() and x.packet_sha256.eq(packet).fillna(False).all(), "release/packet identity")
    for c in ["decision_at", "kickoff_utc"]:
        require(x[c].map(lambda v: pd.notna(v) and pd.Timestamp(v).tz is not None).all(), "timezone required")
        x[c] = pd.to_datetime(x[c], utc=True)
    require(x.decision_at.nunique() == 1 and (x.kickoff_utc - x.decision_at).eq(pd.Timedelta(minutes=20)).all(), "not one frozen T-20 wave")
    require(set(x.mcat) <= {"goal", "corner", "card"} and "card" in set(x.mcat) and bool(set(x.mcat) & {"corner", "goal"}), "both frozen heads required")
    require(np.isfinite(x[["line","hk_odds"]].to_numpy()).all() and x.hk_odds.gt(0).all(), "invalid quote")
    for c in ["eligible","selected"]:
        require(x[c].dtype == np.bool_, "strict boolean required: " + c)
    require(not (x.selected & ~x.eligible).any() and not x.loc[x.selected,"match_id"].duplicated().any(), "invalid selected set")
    require(x.legal_mask.dtype.kind in "iu" and x.legal_mask.between(1,31).all(), "invalid mask")
    p = x[list(_FIVE_P)].to_numpy(dtype=np.float64)
    legal = (x.legal_mask.to_numpy(dtype=np.int64)[:,None] & (1 << np.arange(5))) != 0
    require(np.isfinite(p).all() and (p >= 0).all() and (p[~legal] == 0).all() and np.allclose(p.sum(1),1,atol=1e-12,rtol=0), "illegal probabilities")
    require(np.allclose(x.ev_unit,p @ UNIT,atol=1e-12,rtol=0), "EV differs from five-state expectation")
    return x.set_index(["decision_at","match_id","opportunity_key"], verify_integrity=True).sort_index()


def compare(expected, actual, release, packet):
    require(all(re.fullmatch("[0-9a-f]{64}",s) for s in (release,packet)), "independent release/packet pins required")
    a,b = (keyed(x,release,packet) for x in (expected,actual))
    require(a.index.equals(b.index), "wave keys differ")
    for c in ["kickoff_utc","line","hk_odds","mcat","legal_mask","eligible","selected"]:
        require(np.array_equal(a[c].to_numpy(),b[c].to_numpy()), "row field differs: " + c)
    err = (a[[*_FIVE_P,"ev_unit"]] - b[[*_FIVE_P,"ev_unit"]]).abs()
    require(float(err.max().max()) <= 1e-12, "probability/EV differs from frozen reference")
    return dict(rows=len(a), selected=int(a.selected.sum()), markets=a.mcat.value_counts().to_dict(),
                max_abs=float(err.max().max()), status="OFFLINE_PARITY_ONLY")


def main():
    cli = ArgumentParser(description=__doc__)
    for name in ["expected","actual","expected-sha256","release-sha256","packet-sha256"]:
        cli.add_argument("--"+name,required=True)
    args = cli.parse_args()
    gold, actual = Path(args.expected),Path(args.actual)
    require(not gold.samefile(actual), "independent reference and candidate files required")
    data = gold.read_bytes()
    require(sha256(data).hexdigest() == args.expected_sha256, "golden SHA mismatch")
    result = compare(pd.read_parquet(BytesIO(data)),pd.read_parquet(actual),args.release_sha256,args.packet_sha256)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

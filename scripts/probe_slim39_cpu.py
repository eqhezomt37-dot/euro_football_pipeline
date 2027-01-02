"""2C2G-offline model A/A probe on a pinned tiny fixture (no provider, no result data)."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
import numpy as np
import pandas as pd
from release.m4_slim39 import load_slim39, score_slim39

KEY=["match_id","market_key","side_tag","line","price_origin"]
P=["base_p_"+s for s in ("loss","half_loss","push","half_win","win")]
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--package",required=True,type=Path)
    p.add_argument("--model-sha",required=True)
    p.add_argument("--corpus",required=True,type=Path)
    p.add_argument("--corpus-sha",required=True)
    a=p.parse_args()
    start=perf_counter()
    declared=a.corpus/"corpus.json"
    if digest(declared)!=a.corpus_sha:
        p.error("corpus pin mismatch")
    m=json.loads(declared.read_bytes())
    files={"model_inputs.parquet","expected.parquet"}
    if (m["schema"]!="slim39.frozen-inference-only.v1" or m["model_sha256"]!=a.model_sha or
        set(m["files"])!=files or any(digest(a.corpus/k)!=m["files"][k] for k in files)):
        p.error("corpus/model binding mismatch")
    f=pd.read_parquet(a.corpus/"model_inputs.parquet")
    gold=pd.read_parquet(a.corpus/"expected.parquet").set_index(KEY,verify_integrity=True)
    idx=pd.MultiIndex.from_frame(f[KEY])
    if (not idx.is_unique or len(gold)!=len(idx) or set(idx)!=set(gold.index) or
        not len(f)==m["rows"] or not f.match_id.nunique()==m["matches"]):
        p.error("one-to-one fixture key mismatch")
    t=perf_counter()
    frozen=load_slim39(a.package,a.model_sha)
    load_s=perf_counter()-t
    t=perf_counter()
    got=score_slim39(f,frozen)
    infer_s=perf_counter()-t
    expected=gold.reindex(idx)[P].to_numpy()
    err=np.max(np.abs(expected-got))
    legal=(f.legal_mask.to_numpy()[:,None] & (1<<np.arange(5)))!=0
    illegal=int(np.count_nonzero(got[~legal]))
    try:
        if sys.platform=="win32":
            import psutil
            peak_mib=psutil.Process().memory_info().peak_wset/(1024**2)
        elif sys.platform.startswith("linux"):
            import resource
            peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        else:
            peak_mib=None
    except (ImportError,AttributeError,OSError):
        peak_mib=None
    info={"tier":"model parity only; not ECS acceptance","platform":sys.platform,"matches":m["matches"],
          "rows":len(f),"max_abs":float(err),"illegal":illegal,"threads":1,
          "model_load_sec":round(load_s,3),"inference_sec":round(infer_s,3),
          "peak_mib":None if peak_mib is None else round(peak_mib,1),
          "elapsed_sec":round(perf_counter()-start,3),"pass":bool(np.isfinite(err) and err<=1e-12 and illegal==0)}
    print(json.dumps(info),flush=True)
    return 0 if info["pass"] else 1

if __name__=="__main__":
    raise SystemExit(main())

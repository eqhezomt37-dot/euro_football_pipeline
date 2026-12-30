"""Actual signed Dev rows + actual frozen manifest, no fit or effectiveness comparison."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
import pandas as pd
import numpy as np

from scripts.v4_early43f_freeze import file_sha
from verification.live_cutover import recipe, assets, SOURCE
from verification.v4_inference_bundle import _validate_built_frame
from prediction.frozen_live_heads import predict
from products.settlement import five_state_geometry


def main(root):
    from scripts import kaggle_m3_batch4_runner as b4
    b=assets(root/"model/artifacts/v4_prod",recipe()[0]);cols=b["columns"]
    src=root/"artifacts/v4_cards_catchup/full_template_v34_v4_v1/dev_only.parquet"
    if file_sha(src)!=SOURCE:raise ValueError("untrusted source")
    p=pd.read_parquet(src,columns=["match_id",*cols])
    ids=p.loc[p.xg_edge_all.isna(),"match_id"].drop_duplicates().iloc[:6]
    a=pd.read_parquet(src,filters=[("match_id","in",ids.tolist())])
    if a.empty or not a.season.isin(("2022-23","2023-24","2024-25","2025-26")).all():raise ValueError("non-Dev probe")
    a[cols]=a[cols].astype(np.float64)
    _validate_built_frame(b["schema"],a[cols])  # actual signed manifest policy, not fixture native_nan
    a=b4.enrich(b4.contract_quotes(a),"B04_B_5state_init_score")
    mask=five_state_geometry(a)[2]
    prob=predict(a,cols,b["dual"],b["card"],mask)
    legal=(mask[:,None]&(1<<np.arange(5)))>0
    if prob[~legal].any() or not np.allclose(prob.sum(1),1,atol=1e-12):raise ValueError("illegal state")
    # Only explicit known-missing lineup is neutral zero in actual Dev; do not zero-fill all model features.
    x=[c for c in cols if c.startswith("live_")]
    raw=root/"model/artifacts/datasets/big5_v32_live_t20_train_clean.parquet"
    f=pd.read_parquet(raw,columns=["season","has_live_xi_mask",*x],filters=[("season","in",["2022-23","2023-24","2024-25","2025-26"])])
    missed=f.loc[f.has_live_xi_mask.eq(0),x]
    print(json.dumps(dict(signed_policy=b["schema"]["missing_and_cold_start"]["missing"],rows=len(a),fixtures=int(a.match_id.nunique()),
        real_nan_counts={k:int(v) for k,v in a[cols].isna().sum().items() if v},signed_dev_source_sha=SOURCE,
        illegal_mass=float(prob[~legal].max(initial=0.)),fitted_models_retrained=0,
        raw_dev_missing_xi_rows=len(missed),raw_dev_missing_xi_all_zero=int(missed.eq(0).all(axis=1).sum()),
        raw_dev_missing_xi_all_nan=int(missed.isna().all(axis=1).sum()),scope="Dev actual frozen bytes numerical validity only"),ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__);p.add_argument("--root",required=True,type=Path);main(p.parse_args().root)

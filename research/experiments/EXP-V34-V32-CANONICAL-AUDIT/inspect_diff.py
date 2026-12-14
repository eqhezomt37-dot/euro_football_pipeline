from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

root=Path.cwd()
old=pd.read_parquet(root/'model/artifacts/datasets/big5_v32_dataset.parquet',columns=['match_id','market_key','side_tag','line','league','season','state_adj_event_edge','state_adj_corner_shift','ad_event_edge'])
new=pd.read_parquet(root/'research/experiments/EXP-V34-V32-CANONICAL-AUDIT/outputs/big5_v32_dataset_canonical.parquet',columns=['state_adj_event_edge','state_adj_corner_shift','ad_event_edge'])
for col in ('state_adj_event_edge','state_adj_corner_shift','ad_event_edge'):
    a=pd.to_numeric(old[col],errors='coerce').to_numpy(dtype=np.float64)
    b=pd.to_numeric(new[col],errors='coerce').to_numpy(dtype=np.float64)
    d=b-a
    changed=np.flatnonzero(d!=0)
    print(col,'dtype=',old[col].dtype,'changed=',len(changed),'old_sample=',a[:12].tolist(),'new_sample=',b[:12].tolist())
    if len(changed):
        ix=changed[:12]
        print('first_changed=',[(int(i),float(a[i]),float(b[i]),float(d[i])) for i in ix])
        print('diff_quantiles=',np.quantile(d[np.isfinite(d)],[0,.01,.5,.99,1]).tolist(),'unique_round4=',len(np.unique(np.round(a[np.isfinite(a)],4))),len(np.unique(np.round(b[np.isfinite(b)],4))))
print('row_sample=',old.iloc[:5][['match_id','league','season','market_key','side_tag','line','state_adj_event_edge','ad_event_edge']].to_dict('records'))
live=pd.read_parquet(root/'model/artifacts/datasets/big5_v32_s_tier_live_cols.parquet')
canon=pd.read_parquet(root/'research/experiments/EXP-V34-V32-CANONICAL-AUDIT/outputs/big5_v32_s_tier_live_cols_canonical.parquet')
for col in ('state_adj_event_edge','state_adj_corner_shift','ad_event_edge'):
    a=live[col].to_numpy(dtype=np.float64);b=canon[col].to_numpy(dtype=np.float64);d=b-a
    ix=np.flatnonzero(d!=0)
    print('s_tier',col,'changed=',len(ix),'first=',[(int(i),float(a[i]),float(b[i]),float(d[i]),int(live.match_id.iloc[i]),str(live.market_key.iloc[i])) for i in ix[:12]])

from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import joblib
root = Path.cwd()
for rel in ('model/artifacts/datasets/big5_v32_dataset.parquet','model/artifacts/datasets/big5_v32_live_t20_dataset.parquet','model/artifacts/datasets/big5_v32_s_tier_live_cols.parquet'):
    path=root/rel
    frame=pd.read_parquet(path, engine='pyarrow')
    print(f'{rel}: rows={len(frame):,} cols={len(frame.columns)} matches={frame.match_id.nunique():,}')
    print(' seasons=', frame['season'].value_counts(dropna=False).sort_index().to_dict() if 'season' in frame else None)
    print(' edge_cols=', {k:(k in frame) for k in ('state_adj_event_edge','state_adj_corner_shift','ad_event_edge')})
    print(' keys=', [k for k in ('match_id','fixture_id','league','season','home_team','away_team','kickoff_utc','pair_id','market_key','side_tag','line','eff_line','mcat','kind','is_half') if k in frame])
    del frame
active=json.loads((root/'model/registry/deployments/active.json').read_text(encoding='utf-8-sig'))
print('live_package=',active['packages']['prod_live'])
pkg=joblib.load(root/active['packages']['prod_live']['package_path'])
print('pkg_type=',type(pkg).__name__)
print('pkg_keys=',sorted(pkg.keys()) if isinstance(pkg,dict) else None)
if isinstance(pkg,dict):
    meta=pkg.get('metadata') or pkg.get('meta') or {}
    print('pkg_meta_keys=',sorted(meta.keys()) if isinstance(meta,dict) else type(meta).__name__)
    print('feature_cols=',pkg.get('feature_cols') or pkg.get('features'))

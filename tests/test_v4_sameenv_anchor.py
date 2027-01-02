"""No-fit tests for the frozen card / environment / strong-key combine contract."""
import hashlib, json
import numpy as np
import pandas as pd
import pytest
try:
    import scripts.v4_sameenv_anchor as a
except ModuleNotFoundError as e:
    if e.name not in ('scripts','scripts.v4_sameenv_anchor'): raise
    import v4_sameenv_anchor as a

def sample():
    d=pd.DataFrame({'match_id':np.array([10,11,12],np.int64),'market_key':['asian_ft','corner_ft','card_ft'],'side_tag':['home']*3,'line':[.5,.5,.5],'price_origin':['observed']*3,'window_id':['w']*3,'partition':['evaluation']*3,'mcat':['goal','corner','card'],'legal_mask':[17]*3})
    for j,n in enumerate(a.P): d[n]=np.array([.2+j*.01 if j==0 else .8 if j==4 else 0.]*3,dtype=float)
    return d

def test_join_order_must_follow_strong_key():
    f=sample().iloc[:2].copy();g=f[a.K+a.P].copy()
    g.loc[g.index[1],a.P[0]]=.8; g.loc[g.index[1],a.P[-1]]=.2
    got=a.align(f,g.iloc[::-1]);assert got[0,0]==.2 and got[1,0]==.8
@pytest.mark.parametrize("fault",["duplicated","price_origin","side","line","wrong_dtype","nonfinite","illegal_mass","drift_sum","missing","extra"])
def test_corrupt_seed_refused(fault):
    f=sample().iloc[:2].copy();g=f[a.K+a.P].copy()
    if fault=='duplicated':g=pd.concat([g.iloc[:1]]*2)
    elif fault=='price_origin':g.loc[g.index[0],'price_origin']='fake'
    elif fault=='side':g.loc[g.index[0],'side_tag']='away'
    elif fault=='line':g.loc[g.index[0],'line']=1.5
    elif fault=='wrong_dtype':g['match_id']=g.match_id.astype('int32')
    elif fault=='nonfinite':g.loc[g.index[0],a.P[0]]=np.nan
    elif fault=='illegal_mass':g.loc[g.index[0],a.P[1]]=1e-16
    elif fault=='drift_sum':g.loc[g.index[0],a.P[0]]+=1e-5
    elif fault=='missing':g=g.iloc[:1]
    else:g['unapproved']=0
    with pytest.raises(ValueError):a.align(f,g)
def test_card_bits_and_math():
    f=sample();f.loc[f.mcat.eq('card'),a.P[1]]=-0.
    p=np.array([[.1,0,0,0,.9],[.7,0,0,0,.3]])
    r,cs,d=a.combine(f,[[p,p[::-1]],[p,p]])
    assert cs==a.bh(a.probs(f.iloc[2:])) and d<=1e-12 and r.iloc[2:].equals(f.iloc[2:]); assert a.bh([[0.]])!=a.bh([[-0.]])
    assert abs(r.iloc[0][a.P[0]]-.25)<1e-15
def est():
    rec={k:'ok' for k in ('actual_rounds','requested_backend','requested_threads','valid_key_sha','cutoff','code','recipe_sha','source','close_sha','stress_sha','full_fit','seeds','canonical_order','training_key_sha','rows','counts')}
    return {f:dict(rec,audit_env={'actual_device':'cuda:0' if f=='xgboost' else 'cpu'}) for f in a.FAM}
def test_paired_env_and_fold():
    x=est(); y=est();a.compare([x,y])
    y['xgboost']['audit_env']['actual_device']='cpu'
    with pytest.raises(ValueError):a.compare([x,y])
    y=est(); y['xgboost']['training_key_sha']='changed'
    with pytest.raises(ValueError):a.compare([x,y])
    y=est(); y['lightgbm']['cutoff']='later'
    with pytest.raises(ValueError):a.compare([x,y])
def test_unpinned_anchor_not_accepted(tmp_path):
    d=tmp_path/'2023-24_2023-09';d.mkdir();(d/'receipt.json').write_text('{}')
    with pytest.raises(ValueError,match='receipt index'):a.index(tmp_path)
def test_no_silent_partial_seed_ensemble():
    with pytest.raises(ValueError):a.combine(sample(),[[],[]])
    with pytest.raises(ValueError):a.combine(sample(),[[np.empty((2,5))]])

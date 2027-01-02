import numpy as np
import pandas as pd
import pytest
from verification.slim39_wave_parity import compare
from products.policy import _FIVE_P

def wave():
    f=pd.DataFrame(dict(match_id=np.array([2**32+1]*2,dtype=np.int64),opportunity_key=["A","B"],
        decision_at=["2026-09-01T11:40Z"]*2,kickoff_utc=["2026-09-01T12:00Z"]*2,mcat=["corner","card"],
        legal_mask=[17,17],line=[1.,2.],hk_odds=[.80,.95],eligible=[True,True],selected=[True,False],
        ev_unit=[.50,0.],packet_sha256=["a"*64]*2,release_sha256=["b"*64]*2))
    f[list(_FIVE_P)]=np.array([[.25,0,0,0,.75],[.5,0,0,0,.5]])
    return f

def test_real_keys_not_row_order():
    assert compare(wave(),wave().iloc[::-1],"b"*64,"a"*64)["selected"]==1

@pytest.mark.parametrize("field,value",[
    ("release_sha256","c"*64),("packet_sha256","c"*64),("mcat","corner"),
    ("opportunity_key","A"),("eligible","True"),("hk_odds",.1),
    ("selected",True),("ev_unit",.1),("p_push",.01),("decision_at","2026-09-01T11:41Z")])
def test_refuse_different_wave(field,value):
    f=wave()
    if field=="eligible":f[field]=f[field].astype(object)
    f.loc[1,field]=value
    with pytest.raises((ValueError,KeyError)):
        compare(wave(),f,"b"*64,"a"*64)

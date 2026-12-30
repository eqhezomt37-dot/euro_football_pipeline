import numpy as np
import pandas as pd
import pytest
from scripts.v4_push65_guard import rounds, verify_scope, select_rows


def test_rounds_are_clock_local_and_int64():
    f=pd.DataFrame({"match_id":pd.Series([3000000001,3000000001,3000000002],dtype="int64"),
                    "team_played_min":[3,3,4]})
    assert rounds(f).tolist()==[4,4,5]
    with pytest.raises(ValueError):rounds(f.assign(team_played_min=[3,4,4]))
    with pytest.raises(ValueError):rounds(f.assign(team_played_min=[-1,-1,4]))


def test_observed_does_not_admit_synthetic():
    f=pd.DataFrame({"price_origin":["observed","model_derived"],"kind":["hcap","team_total"],
                    "is_star":[False,True],"market_key":["a","b"],"pool_tag":["Real_Asian","Derived_Star"]})
    assert verify_scope(f).tolist()==[True,False]
    with pytest.raises(ValueError):verify_scope(f.assign(price_origin="observed"))
    with pytest.raises(ValueError):verify_scope(f.assign(pool_tag="Derived_Star"))


def test_twenty_visible_has_six_slots_and_water_is_inclusive():
    t=pd.Timestamp("2025-10-10T11:00:00Z")
    # 用整数半场构造；前6个满足 strict >.06，其余恰等 .06 均不准入。
    f=pd.DataFrame({"eligible":True,"legal_mask":17,"rowid":np.arange(20,dtype=np.int64),
        "match_id":np.arange(3000000000,3000000020,dtype=np.int64),"opportunity_key":"fixed",
        "decision_at":t,"kickoff_utc":t+pd.Timedelta(minutes=20),"label_available_at":t+pd.Timedelta(days=1),
        "ev_unit":[.22,.21,.20,.19,.18,.17]+[.06]*14,"hk_odds":[.70]*20})
    assert select_rows(f,.70)[0].tolist()==[0,1,2,3,4,5]
    assert len(select_rows(f,.76)[0])==0

"""D frozen 31-window replay preconditions: synthetic tests only, no train calls."""
import numpy as np
import pandas as pd
import pytest

from scripts import v34_phase1a_d_native as d


def row(mid, side, u):
    when = pd.Timestamp("2024-11-01T17:40:00Z")
    return dict(match_id=np.int64(mid), market_key="goal_hcap", side_tag=side, line=-.5, is_half=0, is_star=0,
                season="2024-25", league="PL", market="全场让球", kind="hcap", mcat="goal",
                price_origin="observed", hk_odds=.8, unit=u, kickoff_utc=when+pd.Timedelta(minutes=20),
                decision_at=when, label_available_at=when+pd.Timedelta(minutes=170),
                window_id="2024-25_2024-11", legal_mask=17, p_loss=.4, p_half_loss=0., p_push=0.,
                p_half_win=0., p_win=.6, ev_unit=.2)


def test_full_key_alignment_and_fail_closed():
    b=pd.DataFrame([row(1,"home",1.),row(2,"away",-1.)])
    c=b.iloc[::-1].copy()
    c[["p_loss","p_win","ev_unit"]]=[[.2,.8,.6],[.7,.3,-.4]]
    combined=d.combine(b,c)
    assert np.allclose(combined.ev_unit,[-.1,.4])
    assert combined.match_id.dtype==np.dtype("int64")
    assert np.allclose(combined[d.PROBS].to_numpy()@d.UNIT,combined.ev_unit)
    with pytest.raises(ValueError,match="keys mismatch"):
        d.combine(b,c.iloc[:1])
    c.loc[c.index[0],"hk_odds"]+=.02
    with pytest.raises(ValueError,match="hk_odds mismatch"):
        d.combine(b,c)
    c.loc[c.index[0],"hk_odds"]=.8
    c.loc[c.index[0],"p_half_win"]=.1
    c.loc[c.index[0],"p_win"]-=.1
    with pytest.raises(ValueError,match="illegal probabilities"):
        d.combine(b,c)


def test_replay_rejects_sparse_history():
    b=pd.DataFrame([row(1,"home",1.),row(2,"away",-1.)])
    with pytest.raises(ValueError,match="entire frozen 31-window"):
        d.replay(d.combine(b,b))

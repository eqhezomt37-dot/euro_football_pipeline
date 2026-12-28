import numpy as np
import pandas as pd
import pytest

from scripts import v4_cards_resid_tree_31w as rr


def test_forward_folds_never_include_late_labels_or_shared_fixture():
    t = pd.date_range("2023-01-01", periods=9, tz="UTC")
    tr = pd.DataFrame(dict(_decision=t, kickoff_utc=t, _ready=t+pd.Timedelta(hours=3),
                           match_id=np.arange(9,dtype=np.int64)))
    tr.loc[0,"_ready"] = t[-1]
    folds = list(rr.forward_pairs(tr))
    assert [h.index.tolist() for _,h in folds] == [[3,4,5],[6,7,8]]
    for learn, hold in folds:
        assert 0 not in learn.index and learn._ready.max() < hold._decision.min()
        assert set(learn.match_id).isdisjoint(hold.match_id)
    tr.loc[4,"match_id"] = tr.match_id.iloc[0]
    with pytest.raises((ValueError, RuntimeError, AssertionError)):
        list(rr.forward_pairs(tr))


def test_reg_changes_only_frozen_tree_package():
    cfg = {"models":{"lightgbm":{"max_depth":6,"reg_lambda":5,"n_estimators":400}}}
    assert rr.recipe(cfg,rr.RAW) is cfg
    reg = rr.recipe(cfg,rr.REG)
    assert reg["models"]["lightgbm"] == {**cfg["models"]["lightgbm"],**rr.REGULARIZED}
    assert cfg["models"]["lightgbm"]["reg_lambda"] == 5


def test_exp04_invalid_probabilities_cannot_pass_golden():
    a = pd.DataFrame({k:[1,2] for k in rr.aa.KEY})
    with pytest.raises((ValueError, RuntimeError, AssertionError),match="exp04"):
        rr.raw_reference(rr.fc.WINDOWS[0],a,np.full((2,5),.2))

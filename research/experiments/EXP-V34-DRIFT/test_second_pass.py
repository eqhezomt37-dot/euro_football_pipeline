import numpy as np
import pandas as pd
from second_pass import CORE, ENV, window, NAMES


def fixture():
    rng = np.random.default_rng(34)
    t = pd.DataFrame(rng.normal(size=(210, len(CORE + ENV))), columns=CORE + ENV)
    t["prob"] = 0.60
    t["unit"] = rng.choice([-1.0, -0.5, 0.5, 1.0], size=len(t))
    t["hk_odds"] = 0.85
    t["window_id"] = ["a"] * 200 + ["b"] * 10
    t["decision_as_of_utc"] = np.arange(len(t))
    t["ready_at"] = t.decision_as_of_utc + 4
    return t


def test_no_future():
    t = fixture()
    a = window(t, "b")
    t.loc[197:, "unit"] *= -1
    t.loc[197:199, CORE + ENV] = 100.0
    pd.testing.assert_frame_equal(window(t, "b"), a)
    t.loc[201:, CORE + ENV] = -200.0
    pd.testing.assert_series_equal(window(t, "b").loc[200], a.loc[200])


def test_cold():
    t = fixture()
    t.loc[:48, "unit"] = 0
    assert window(t, "b") is None
    t.loc[:1, "unit"] = 1
    t.loc[204, "prob"] = np.nan
    z = window(t, "b")
    assert len(z) == 9 and 204 not in z.index
    assert z[NAMES[1:5]].gt(0).all().all() and z[NAMES[1:5]].lt(1).all().all()


def test_volume_and_stress():
    from second_pass import same_volume, stress

    t = pd.DataFrame(
        dict(
            window_id=["a", "a", "b", "b"],
            score=[2, 3, 4, 5],
            pair_id=list("abcd"),
            stake_prod=1.0,
            hk_odds=0.8,
            unit=[-1.0, -0.5, 1.0, 0.0],
            a8=[False, False, False, True],
        )
    )
    assert same_volume(t, t.iloc[[0, 2]]).index.tolist() == [1, 3]
    assert stress(t, "window_id") == [0.7, "a", 1.5, -0.8, 1.5]


def test_exposure_order():
    from second_pass import exposure

    t = pd.DataFrame(
        dict(
            match_id=[1, 2, 3, 4, 5, 6],
            sales_day=[1, 1, 1, 1, 1, 2],
            decision_as_of_utc=[1, 2, 2, 3, 4, 5],
            score=[1.8, 2.0, 2.2, 3.0, 2.0, 2.0],
            league=["甲", "乙", "甲", "丙", "乙", "甲"],
            side_tag="under",
            mcat=["card", "card", "card", "card", "corner", "card"],
        )
    )
    a, b, c = exposure(t).values()
    assert a.match_id.tolist() == [1, 3, 5, 6]
    assert b.match_id.tolist() == [1, 2, 3, 5, 6]
    assert c.match_id.tolist() == [1, 2, 4, 5, 6]

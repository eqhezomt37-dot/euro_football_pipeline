import numpy as np
import pandas as pd
from scipy.stats import poisson
from direction import MODELS, price, prefix, loss, filter_picks


def test_price():
    # 1.75 进 2 赢半，2.25 进 2 输半。两者非边界条件概率相同。
    values = price(np.array([1.5, 1.75, 2, 2.25, 2.5]), 2.0)
    assert np.allclose(values[1:4], poisson.sf(2, 2) / (1 - poisson.pmf(2, 2)))
    assert np.isclose(values[0], poisson.sf(1, 2)) and np.isclose(
        values[4], poisson.sf(2, 2)
    )


def test_ready():
    v = pd.DataFrame(
        dict(
            window_id=["a", "a", "b", "c"],
            decision_as_of_utc=[0, 1, 3, 4],
            ready_at=[3, 4, 6, 7],
        )
    )
    tr, te = prefix(v, "b")
    assert tr.tolist() == [True, False, False, False] and te.sum() == 1


def test_settle():
    v = pd.DataFrame(
        dict(
            match_id=range(5),
            market_key="card_line",
            line=4.0,
            r=0.2,
            unit=[1, 0.5, 0, -0.5, -1],
        )
    )
    for k in MODELS:
        v[k] = 0.5
    _, nll = loss(v)
    assert np.allclose(np.exp(-nll[:, 0]), [0.4, 0.2, 0.2, 0.2, 0.4])
    p = v.drop(columns=MODELS).assign(
        t=0.5, hk_odds=1.0, ev=0.01, side_tag=["over", "under", "over", "under", "over"]
    )
    v[MODELS[1]] = 0.6
    g = filter_picks(p, v)
    assert len(g[MODELS[0]]) == 5 and g[MODELS[1]].match_id.tolist() == [0, 2, 4]

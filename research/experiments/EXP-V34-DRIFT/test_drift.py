"""只用合成比赛验证因果边界。"""

import numpy as np
import pandas as pd
from evaluate import history, variants


def test_cutoff():
    d = pd.date_range("2024-08-01", periods=35, tz="UTC")
    t = pd.DataFrame(
        dict(
            match_id=range(35),
            league="L",
            season="2024-25",
            market_key="card_line",
            line=4.0,
            side_tag="over",
            round_no=7,
            sales_day=d.strftime("%Y-%m-%d"),
            ready_at=d + pd.Timedelta(hours=18),
            unit=1.0,
            W=0.45,
            L=0.45,
            eff_line=4.0,
            actual=5.0,
            ref_cards_r5=4.0,
            ref_cards_bayes=4.0,
            games_7d_dir=1,
            score=-2.0,
        )
    )
    t.loc[0, "ready_at"] = d[-1] + pd.Timedelta(days=2)
    t.loc[33, "sales_day"] = t.loc[34, "sales_day"]
    t.loc[33, "ready_at"] = d[-1] + pd.Timedelta(hours=1)
    a = history(t)[60].set_index("match_id")
    t.loc[[0, 33, 34], ["unit", "actual"]] = -100.0
    b = history(t.sample(frac=1, random_state=42))[60].set_index("match_id")
    assert a.at[34, "bias"] == b.at[34, "bias"] and b.at[34, "n"] == 32
    assert a.at[34, "strong_bias"] == b.at[34, "strong_bias"]
    assert np.isnan(a.at[20, "bias"])
    t.loc[34, "season"] = "2025-26"
    assert history(t)[60].set_index("match_id").at[34, "n"] == 0


def test_direction():
    p = pd.DataFrame(
        dict(
            match_id=[1, 2],
            market_key="card_line",
            mcat="card",
            line=4.0,
            side_tag=["over", "under"],
            score=2.0,
            t=0.5,
            r=0.2,
            ev=0.01,
            hk_odds=0.9,
        )
    )
    b = p[["match_id", "market_key", "line"]].assign(
        d_eff_line=-0.4, d_gap=0.3, bias=0.12, strict=0.0, busy=0.0, strong_bias=-0.1
    )
    groups = list(variants(p, b).values())
    assert all(groups[i].match_id.tolist() == [1] for i in [2, 3, 4, 5, 8])
    assert len(groups[9]) == 2
    assert all(
        len(x) == 2
        for x in variants(
            p, b.assign(bias=np.nan, d_gap=np.nan, d_eff_line=np.nan)
        ).values()
    )

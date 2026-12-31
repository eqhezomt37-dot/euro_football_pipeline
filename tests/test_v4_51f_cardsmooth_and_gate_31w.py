from io import StringIO

import numpy as np
import pandas as pd
import pytest

from scripts import v4_51f_cardsmooth_and_gate_31w as run


def test_blend_cards_keeps_other_heads_and_illegal_slots_exact():
    rows = pd.DataFrame({"match_id": np.array([2**31 + 1, 2**31 + 2, 2**31 + 3], dtype=np.int64),
                         "mcat": ["goal", "card", "corner"], "legal_mask": [17, 21, 17]})
    base = np.array([[.4, 0., 0., 0., .6], [.25, 0., .25, 0., .5], [.7, 0., 0., 0., .3]])
    smooth = np.array([[.5, 0., .25, 0., .25]])
    for alpha in run.ALPHAS:
        out = run.blend_cards(rows, base, smooth, alpha)
        np.testing.assert_array_equal(out[[0, 2]], base[[0, 2]])
        np.testing.assert_array_equal(out[1], (1. - alpha) * base[1] + alpha * smooth[0])
        np.testing.assert_array_equal(out[:, [1, 3]], 0.)
    with pytest.raises(ValueError, match="五态"):
        run.blend_cards(rows, base, np.array([[.5, .25, 0., 0., .25]]), 1.)


def test_anchor_checks_every_cell_and_column():
    columns = ["方案", "单数", "不败率", "压力"]
    row = dict(zip(columns, ["51F", 1168, 59.16, "143单 · -4U"]))
    expected = pd.read_csv(StringIO("方案,单数,不败率,压力\n51F,1168,59.16,143单 · -4U\n"), dtype=str)
    run.verify_anchor(row, expected, columns)
    for key in columns:
        with pytest.raises(AssertionError):
            run.verify_anchor(row | {key: "错位"}, expected, columns)


def test_dev_rank_rejects_pressure_season():
    with pytest.raises(ValueError, match="开发季"):
        run.dev_rank(pd.DataFrame({"season": ["2025-26", "2026-27"]}))


def test_replay_gap_requires_disjoint_history_and_fixtures():
    start = pd.Timestamp("2026-08-15", tz="UTC")
    stress = pd.DataFrame({"match_id": [2**31 + 1], "decision_at": [start]})
    dev = pd.DataFrame({"match_id": [2**31 + 2], "decision_at": [start - pd.Timedelta(days=61)]})
    run.verify_replay_gap(dev, stress)
    with pytest.raises(ValueError, match="共享选单状态"):
        run.verify_replay_gap(dev.assign(decision_at=start - pd.Timedelta(days=60)), stress)
    with pytest.raises(ValueError, match="共享选单状态"):
        run.verify_replay_gap(dev.assign(match_id=stress.match_id), stress)


def test_smoothed_window_excludes_boundary_and_future(monkeypatch):
    # 同一截止点的标签、超过 36 个月的标签与压力季行都不进拟合。
    cut = pd.Timestamp("2025-09-01", tz="UTC")
    ready = [cut - pd.DateOffset(months=36), cut - pd.DateOffset(months=36, days=1),
             cut - pd.Timedelta(seconds=1), cut, cut + pd.Timedelta(days=2), run.old.END]
    rows = pd.DataFrame({
        "match_id": np.arange(2**31, 2**31 + len(ready), dtype=np.int64),
        "season": ["2022-23", "2022-23", "2024-25", "2024-25", "2025-26", "2026-27"],
        "_ready": ready, "mcat": "card",
    })
    rows["kickoff_utc"] = rows._ready - pd.Timedelta(minutes=150)
    rows["_decision"] = rows.kickoff_utc - pd.Timedelta(minutes=20)
    train = rows.iloc[[0, 2]]
    valid = rows.iloc[[4]]
    monkeypatch.setattr(run.old, "split", lambda d, w: (train, None, valid, cut))
    monkeypatch.setattr(run.old, "prediction_meta", lambda frame, w: frame)

    def fit(tr, va, cols):
        assert list(tr.index) == [0, 2]
        assert list(va.index) == [4]
        return np.array([[.25, 0., .25, 0., .5]]), {}

    monkeypatch.setattr(run.old.cd, "smooth", fit)
    rec = {"rolling_card_rows": 2, "valid_rows": 1, "cutoff": cut.isoformat()}
    run.smooth_window(rows, rows, valid, "2025-26_2025-09", rec, [])
    train = rows.iloc[[0, 3]]
    with pytest.raises(ValueError, match="成熟边界"):
        run.smooth_window(rows, rows, valid, "2025-26_2025-09", rec, [])

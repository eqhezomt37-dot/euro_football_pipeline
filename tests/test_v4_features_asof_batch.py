"""合成快照的逐键、时点、证据与数值等价；不读取主库或产物。"""
from datetime import datetime, timedelta, timezone
from math import isnan
from random import Random
from statistics import median
from time import perf_counter

import polars as pl
import pytest

from dataprep.features.features_asof import build_asof_features
from dataprep.features.features_asof_batch import build_asof_features_batch

UTC = timezone.utc
START = datetime(2024, 9, 1, 12, tzinfo=UTC)
LARGE = 2**31 + 20


def _fixture(fid, hour, home, away, *, end=None, status="finished"):
    k = START + timedelta(hours=hour)
    return {"fixture_id": fid, "kickoff_utc": k, "status": status, "home_team": home, "away_team": away,
            "actual_end_at": None if end is None else START + timedelta(hours=end)}


def _frame(rows):
    return pl.DataFrame(rows, schema_overrides={"fixture_id": pl.UInt32, "actual_end_at": pl.Datetime("us", "UTC")})


def _events(ids):
    return pl.DataFrame({
        "fixture_id": pl.Series(ids, dtype=pl.UInt32),
        "home_team": ["来源队名不用来配对"] * len(ids),
        "away_team": ["来源队名不用来配对"] * len(ids),
        **{name: [None if (i + j) % 13 == 0 else ((i * 17 + j * 11) % 101 - 9) / (17 + j)
                  for i in range(len(ids))]
           for j, name in enumerate(("h_g90", "a_g90", "h_h1_ratio", "a_h1_ratio", "h_late_cor",
                                     "a_late_cor", "h_sos", "a_sos"))},
    })


def _legacy(f, q, events, archive):
    return [build_asof_features(f, target_fixture_id=fid, decision_at=cutoff,
                                event_metrics=events, archive_records=archive) for fid, cutoff in q]


def _parity(before, after):
    assert len(before) == len(after)
    error = 0.0
    for a, b in zip(before, after, strict=True):
        assert a.keys() == b.keys()
        for key in a:
            if isinstance(a[key], float) and not isnan(a[key]):
                error = max(error, abs(a[key] - b[key]))
            elif isinstance(a[key], float):
                assert isnan(b[key]), key
            else:
                assert a[key] == b[key], key
    assert error <= 1e-12
    return error


def test_unsorted_equal_time_explicit_end_and_large_ids():
    rows = [
        _fixture(LARGE + 5, 28, "C", "B", status="scheduled"),
        _fixture(LARGE + 1, 0, "A", "D", end=27),
        _fixture(LARGE + 3, 6, "B", "D", end=6.1),
        _fixture(LARGE + 2, 0, "B", "E"),
        _fixture(LARGE + 4, 28, "A", "B", status="scheduled"),
        _fixture(LARGE + 6, 32, "C", "D", status="postponed"),
        _fixture(LARGE + 7, 7, "A", "C", status="postponed"),
    ]
    fixtures, events = _frame(rows), _events(list(reversed([x["fixture_id"] for x in rows])))
    archive = pl.DataFrame({"recorded_at": [START + timedelta(hours=6), START-timedelta(days=2),
                                             START + timedelta(hours=1), START + timedelta(hours=1)],
                            "fifa_mins_dir": [99.0, 1.25, 3.25, 4.25], "new_coach_w5_dir": [1., 0., None, 9.]})
    queries = [
        (LARGE + 4, START + timedelta(hours=27)),
        (LARGE + 4, START + timedelta(hours=2, minutes=30)),
        (LARGE + 5, START + timedelta(hours=26)),
        (LARGE + 4, (START + timedelta(hours=27) - timedelta(microseconds=1)).astimezone(
            timezone(timedelta(hours=8)))),
        (LARGE + 4, START + timedelta(hours=27)),
    ]
    result = build_asof_features_batch(fixtures, requests=queries, event_metrics=events, archive_records=archive)
    _parity(_legacy(fixtures, queries, events, archive), result)
    assert result[0]["history_fixture_ids"] == [LARGE + 1, LARGE + 3, LARGE + 2]
    assert result[1]["history_fixture_ids"] == [LARGE + 2]
    assert LARGE + 1 not in result[3]["history_fixture_ids"]
    assert result[0]["history_fixture_ids"] is not result[-1]["history_fixture_ids"]
    assert result[0]["decision_at"].utcoffset() == timedelta(0)


def test_schedule_window_edges_and_schedule_before_ready():
    f = _frame([
        _fixture(LARGE, 0, "A", "x"),
        _fixture(LARGE + 1, 24 * 7, "A", "y"),
        _fixture(LARGE + 2, 24 * 14.5, "A", "B"),
        _fixture(LARGE + 3, 24 * 14.5, "B", "z"),
    ]).drop("actual_end_at")
    # 即使晚跑时同一 kickoff 已成熟，赛程仍严格使用更早 kickoff。
    q = [(LARGE + 2, START + timedelta(days=16))]
    result = build_asof_features_batch(f, requests=q)
    _parity(_legacy(f, q, None, None), result)
    assert result[0]["games_7d_dir"] == 1.0
    assert result[0]["games_14d_dir"] == 2.0
    assert result[0]["rest_days_dir"] == .5


@pytest.mark.parametrize("case", ["ties", "duplicate_events", "extreme", "missing_teams", "empty_team"])
def test_exceptional_semantics_preserved(case):
    f = _frame([
        _fixture(LARGE, 0, "A", "x"),
        _fixture(LARGE + 1, 0 if case == "ties" else 10, "A", "B"),
        _fixture(LARGE + 2, 24, "A", "B"),
    ])
    ids = [LARGE, LARGE + 1, LARGE + 2]
    if case == "duplicate_events":
        ids.append(LARGE + 1)
    events = _events(ids)
    if case in ("ties", "extreme"):
        events = events.with_columns(pl.lit(1e300 if case == "extreme" else 2.).alias("h_g90"))
    if case == "missing_teams":
        f = f.drop("home_team", "away_team")
        events = events.drop("home_team", "away_team")
    if case == "empty_team":
        f = f.with_columns(pl.when(pl.col("home_team") == "A").then(pl.lit("")).otherwise(
            pl.col("home_team")).alias("home_team"))
    q = [(LARGE + 2, START + timedelta(hours=20))]
    _parity(_legacy(f, q, events, None), build_asof_features_batch(f, requests=q, event_metrics=events))


def test_reject_or_preserve_bad_request():
    f = _frame([_fixture(LARGE, 0, "A", "B")])
    assert build_asof_features_batch(f, requests=[]) == []
    with pytest.raises(ValueError, match="positive Int64"):
        build_asof_features_batch(f, requests=[(float(LARGE), START)])
    with pytest.raises(ValueError, match="exactly once"):
        build_asof_features_batch(f, requests=[(LARGE + 1, START)])
    with pytest.raises(ValueError):
        build_asof_features_batch(f, requests=[(LARGE, START.replace(tzinfo=None))])


@pytest.mark.slow
def test_synthetic_timing_and_equivalence():
    n = 380
    rng = Random(1219)
    rows = [_fixture(LARGE + i, i * 4, f"T{i % 24}", f"T{(i + 9) % 24}",
                     end=(i * 4 + 8) if i % 7 == 0 else None,
                     status="postponed" if i % 37 == 0 else "finished") for i in range(n)]
    queries = [(LARGE + i, START + timedelta(hours=i * 4 - .1)) for i in range(45, n, 2)]
    rng.shuffle(rows)
    rng.shuffle(queries)
    fixtures, events = _frame(rows), _events([r["fixture_id"] for r in rows][::-1])
    baseline_times, batch_times = [], []
    for _ in range(2):
        begin = perf_counter()
        expected = _legacy(fixtures, queries, events, None)
        baseline_times.append(perf_counter() - begin)
        begin = perf_counter()
        actual = build_asof_features_batch(fixtures, requests=queries, event_metrics=events)
        batch_times.append(perf_counter() - begin)
        error = _parity(expected, actual)
    before, after = median(baseline_times), median(batch_times)
    print(f"asof batch: {n} fixtures, {len(queries)} requests, median of 2; "
          f"legacy {before:.4f}s; batch {after:.4f}s; {before / after:.2f}x synthetic; "
          f"max abs feature error {error:.3g}", flush=True)

from datetime import datetime, timezone

import polars as pl

from dataprep.features.features_asof import build_asof_features, truncate_history


def _fixtures() -> pl.DataFrame:
    return pl.DataFrame({
        "fixture_id": [2**31 + 7, 2**31 + 8, 2**31 + 9],
        "kickoff_utc": ["2024-08-01T17:00:00Z", "2024-08-09T17:00:00Z", "2024-08-10T17:00:00Z"],
        "status": ["finished", "finished", "scheduled"],
        "home_team": ["A", "A", "A"], "away_team": ["B", "C", "B"],
    })


def test_future_injection_after_ready_cutoff_does_not_change_features():
    cutoff = datetime(2024, 8, 10, 18, 0, tzinfo=timezone.utc)
    base = _fixtures()
    metrics = pl.DataFrame({"fixture_id": [2**31 + 7, 2**31 + 8], "h_g90": [2.0, 1.0], "a_g90": [0.0, 1.0],
                            "home_team": ["A", "A"], "away_team": ["B", "C"]})
    before = build_asof_features(base, target_fixture_id=2**31 + 9, decision_at=cutoff, event_metrics=metrics)
    injected = pl.concat([base, pl.DataFrame({"fixture_id": [2**31 + 10], "kickoff_utc": ["2024-08-10T17:00:00Z"],
                                               "status": ["finished"], "home_team": ["A"], "away_team": ["B"]})])
    metrics_injected = pl.concat([metrics, pl.DataFrame({"fixture_id": [2**31 + 10], "h_g90": [999.0], "a_g90": [-999.0],
                                                        "home_team": ["A"], "away_team": ["B"]})])
    after = build_asof_features(injected, target_fixture_id=2**31 + 9, decision_at=cutoff, event_metrics=metrics_injected)
    assert before == after
    assert 2**31 + 10 not in after["history_fixture_ids"]
    assert before["ev11_rate_edge"] == after["ev11_rate_edge"]


def test_t_minus_one_archive_cutoff_and_provenance():
    cutoff = datetime(2024, 8, 10, 18, 0, tzinfo=timezone.utc)
    archive = pl.DataFrame({"recorded_at": ["2024-08-09T18:00:00Z", "2024-08-10T00:00:00Z"],
                            "new_coach_w5_dir": [3.0, 99.0], "fifa_callups_dir": [2.0, 88.0]})
    result = build_asof_features(_fixtures(), target_fixture_id=2**31 + 9, decision_at=cutoff, archive_records=archive)
    assert result["new_coach_w5_dir"] == 3.0
    assert result["fifa_callups_dir"] == 2.0
    assert result["archive_provenance"] == "KNOWN_ARCHIVE_PROXY"


def test_int64_ids_utc_normalization_and_150_minute_floor():
    data = pl.DataFrame({"fixture_id": [2**31 + 7], "kickoff_utc": ["2024-08-01T17:00:00+00:00"], "status": ["finished"]})
    eligible, source = truncate_history(data, datetime(2024, 8, 1, 19, 29, tzinfo=timezone.utc))
    assert eligible.schema["fixture_id"] == pl.Int64
    assert eligible.height == 0
    assert source == "unknown"  # 没有入选历史不能自称有成熟证据。
    eligible, _ = truncate_history(data, datetime(2024, 8, 1, 19, 30, tzinfo=timezone.utc))
    assert eligible["fixture_id"].to_list() == [2**31 + 7]
    assert eligible.schema["kickoff_utc"].time_zone == "UTC"

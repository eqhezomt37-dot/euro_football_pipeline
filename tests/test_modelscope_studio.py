"""脱敏发布、早临变线合并、双向分数补齐、赛后亮灯与本机排程的离线验收。"""
from __future__ import annotations

import csv
from datetime import date, datetime, timedelta, timezone
import importlib
import json
import sqlite3
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

pytestmark = pytest.mark.slow


BJT = timezone(timedelta(hours=8))


def _publisher():
    return importlib.import_module("app.publish_to_modelscope")


def _exclude_added_policy(monkeypatch, publisher):
    monkeypatch.setattr(publisher, "_live_confirm_policy", lambda: "exclude_added")


def test_live_confirm_policy_reads_active_json(tmp_path, monkeypatch):
    publisher = _publisher()
    active_path = tmp_path / "active.json"
    active_path.write_text(json.dumps({"live_confirm_policy": "same_category_swap"}), encoding="utf-8")
    monkeypatch.setattr(publisher, "ACTIVE_PATH", active_path)
    assert publisher._live_confirm_policy() == "same_category_swap"


@pytest.mark.parametrize("active_content", [None, "{", "[]", "{}", '{"live_confirm_policy":"unknown"}'])
def test_live_confirm_policy_falls_back_when_active_json_missing_or_broken(tmp_path, monkeypatch, active_content):
    publisher = _publisher()
    active_path = tmp_path / "active.json"
    monkeypatch.setattr(publisher, "ACTIVE_PATH", active_path)
    if active_content is not None:
        active_path.write_text(active_content, encoding="utf-8")
    assert publisher._live_confirm_policy() == "same_category_swap"


def test_live_confirm_policy_still_allows_explicit_include_added(tmp_path, monkeypatch):
    publisher = _publisher()
    active_path = tmp_path / "active.json"
    active_path.write_text(json.dumps({"live_confirm_policy": "include_added"}), encoding="utf-8")
    monkeypatch.setattr(publisher, "ACTIVE_PATH", active_path)
    assert publisher._live_confirm_policy() == "include_added"


def _studio():
    return importlib.import_module("web_studio.app")


def _write_csv(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _source_row(**overrides) -> dict:
    row = {
        "match_id": "m-1", "market_key": "total_ft", "league": "英超",
        "home_team": "主队", "away_team": "客队", "kickoff_utc": "2026-12-04T14:00:00+00:00",
        "market": "全场进球", "side_tag": "over", "cur_line": "2.5", "hk_odds": "0.82",
        "signal_tier": "高置信门槛精选", "stake_units": "1.5", "decision_type": "official_pick",
    }
    row.update(overrides)
    return row


def test_publish_feed_strict_whitelist_and_double_confirmation(tmp_path, monkeypatch):
    publisher = _publisher()
    day = date(2026, 12, 4)
    snapshots = tmp_path / "snapshots"
    monkeypatch.setenv("MODELSCOPE_TOKEN", "fake-hidden-token")
    early = _source_row(
        secret_feature="DO_NOT_EXPORT", db_path="D:\\private\\db.sqlite3",
        league="fake-hidden-token", score="1.85", quote_origin="Bet365（真实盘）",
        pinnacle_quote_text="大 2.5 @ 0.84",
    )
    live = _source_row(
        secret_feature="DO_NOT_EXPORT", model_path="model/a.joblib",
        score="1.92", quote_origin="Bet365（真实盘）", pinnacle_quote_text="大 2.5 @ 0.85",
    )
    _write_csv(snapshots / f"early_{day}.csv", [early])
    _write_csv(snapshots / f"live_{day}.csv", [live])

    feed = publisher.build_feed("live", now=datetime(2026, 12, 4, 21, 45, tzinfo=BJT),
                                snapshots=snapshots, picks_dir=tmp_path / "missing", target_day=day)
    assert feed["schema_version"] == 1
    assert feed["current_sales_date"] == "2026-12-04"
    assert isinstance(feed["daily_status"], dict)
    assert feed["daily_status"]["2026-12-04"]["early_state"] == "done_picks"
    assert len(feed["picks"]) == 1
    pick = feed["picks"][0]
    assert pick["double_confirmed"] is True
    assert pick["track_status"] == "confirmed"
    assert pick["line_changed"] is False
    assert pick["market_dim"] == "goal"
    assert pick["quote_origin"] == "真实盘"
    assert pick["peer_hint"] == "平博 大 2.5 @ 0.85"
    assert pick["early_score"] == 1.85
    assert pick["live_score"] == 1.92
    assert pick["score_delta"] == 0.07
    assert "1.850 → 1.920" in pick["track_reason"]
    assert feed["recent_summary"] is None
    assert feed["recent_equity_curve"] == []
    assert feed["recent_settled"] == []
    allowed = {
        "pick_id", "sales_date", "section", "slot", "league", "matchup", "kickoff_bjt",
        "market", "market_dim", "side", "line", "hk_odds", "confidence", "stake_units",
        "signal_track", "board_score", "is_vip",
        "double_confirmed", "track_status", "line_changed", "line_delta", "odds_delta",
        "score_delta", "early_line", "early_odds", "early_score", "live_line", "live_odds",
        "live_score", "kickoff_changed", "early_kickoff_bjt", "special_case", "track_reason", "quote_origin",
        "peer_hint", "outcome", "actual_text",
    }
    assert set(pick) == allowed
    serialized = json.dumps(feed, ensure_ascii=False)
    assert "secret_feature" not in serialized
    assert "private" not in serialized
    assert "joblib" not in serialized
    assert "fake-hidden-token" not in serialized
    assert "🪈" not in serialized


def test_publish_exposes_board_fields_without_internal_probability_details(tmp_path):
    publisher = _publisher()
    day = date(2026, 12, 4)
    row = _source_row(score="1.92", signal_track="corner_solo", board_score="95.0", is_vip="True",
                      p_unb="0.70", ev="0.03", foul_supply_demand_edge="9.9", internal_path="private")
    _write_csv(tmp_path / f"live_{day}.csv", [row])
    feed = publisher.build_feed(
        "live", now=datetime(2026, 12, 4, 22, 0, tzinfo=BJT), snapshots=tmp_path,
        picks_dir=tmp_path / "missing", target_day=day,
    )
    pick = feed["picks"][0]
    assert (pick["signal_track"], pick["board_score"], pick["is_vip"], pick["stake_units"]) == (
        "corner_solo", 89.0, False, 1.0,
    )
    assert "p_unb" not in pick and "ev" not in pick and "internal_path" not in json.dumps(feed)


def test_feed_reports_corner_wave_receipt_and_done_label(tmp_path, monkeypatch):
    publisher = _publisher()
    day = date(2026, 12, 4)
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    db_path = tmp_path / "read-only-placeholder.sqlite3"
    db_path.touch()
    # 21:16 已越过真实 T-20 任务点，但仍处于对外预计时间 T-15（21:20）之前。
    now = datetime(2026, 12, 4, 21, 16, tzinfo=BJT)
    monkeypatch.setattr(publisher, "latest_kickoff_times", lambda *a, **k: {})
    monkeypatch.setattr(publisher, "latest_fixture_statuses", lambda *a, **k: {})
    monkeypatch.setattr(publisher, "live_wave_times", lambda *a, **k: {})
    wave = {"at_bjt": "2026-12-04T21:15:00+08:00", "kickoff_bjt": "2026-12-04T21:35:00+08:00",
            "fixture_count": 3, "leagues": ["英超"]}
    monkeypatch.setattr(publisher, "schedule_overview", lambda path, sale_day, **kw: {
        "fixture_count": 3 if sale_day == day else 0,
        "live_waves": [wave] if sale_day == day else [],
    })
    status = {"live": {"last_wave": {"at_bjt": "2026-12-04T19:40:00+08:00", "scanned_matches": 2,
                                      "main_confirmed_count": 1, "corner_added_count": 1}}}
    (snapshots / f"run_status_{day}.json").write_text(json.dumps(status), encoding="utf-8")
    feed = publisher.build_feed("live", now=now, picks_dir=tmp_path / "missing", snapshots=snapshots,
                                target_day=day, db_path=db_path)
    assert feed["next_refresh"]["label"] == "下波临场复核 21:20"
    assert feed["next_refresh"]["at_bjt"] == "2026-12-04T21:20+08:00"
    assert feed["corner_pending_count"] == 3
    assert feed["last_wave_receipt"]["corner_added_count"] == 1
    assert feed["daily_status"][day.isoformat()]["live_review_state"] == "pending"
    assert feed["daily_status"][day.isoformat()]["live_review_text"] == "赛前 15 分钟自动复核"

    _write_csv(snapshots / f"live_{day}.csv", [_source_row(match_id="m-1")])
    partial = publisher.build_feed(
        "live", now=now, picks_dir=tmp_path / "missing", snapshots=snapshots,
        target_day=day, db_path=db_path,
    )
    assert partial["daily_status"][day.isoformat()]["live_review_state"] == "in_progress"
    assert partial["daily_status"][day.isoformat()]["live_review_text"] == "临场复核中 · 已复核 1 场"

    _write_csv(snapshots / f"live_{day}.csv", [_source_row(raw_status="confirmed")])
    _write_csv(snapshots / f"live_{day}_scores.csv", [{"match_id": "m-1", "kickoff_utc": "2026-12-04T14:00:00+00:00"}])
    status["live"]["waves_done"] = 1
    (snapshots / f"run_status_{day}.json").write_text(json.dumps(status), encoding="utf-8")
    monkeypatch.setattr(publisher, "schedule_overview", lambda path, sale_day, **kw: {
        "fixture_count": 0, "live_waves": [],
    })
    completed = publisher.build_feed(
        "live", now=datetime(2026, 12, 4, 23, 0, tzinfo=BJT), picks_dir=tmp_path / "missing",
        snapshots=snapshots, target_day=day, db_path=db_path,
    )
    assert completed["daily_status"][day.isoformat()]["live_waves_done"] == 1
    assert completed["next_refresh"]["label"] == "今日复核已完成"


def test_live_review_requires_snapshot_or_finished_fixtures(tmp_path, monkeypatch):
    publisher = _publisher()
    day = date(2026, 12, 4)
    snapshots = tmp_path / "snapshots"
    db_path = tmp_path / "fixtures.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE fixtures (fixture_id TEXT, status TEXT)")
    conn.execute("INSERT INTO fixtures VALUES ('match-1', 'finished')")
    conn.commit()
    conn.close()
    _write_csv(snapshots / f"early_{day}_scores.csv", [{
        "match_id": "match-1", "kickoff_utc": "2026-12-04T14:00:00+00:00",
    }])
    monkeypatch.setattr(publisher, "schedule_overview", lambda *a, **k: {
        "fixture_count": 0, "live_waves": [],
    })

    feed = publisher.build_feed("live", now=datetime(2026, 12, 4, 23, 0, tzinfo=BJT),
                                snapshots=snapshots, picks_dir=tmp_path / "missing",
                                target_day=day, db_path=db_path)
    assert feed["daily_status"][day.isoformat()]["live_review_state"] == "done"

    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE fixtures SET status='scheduled'")
    conn.commit()
    conn.close()
    pending = publisher.build_feed("live", now=datetime(2026, 12, 4, 23, 0, tzinfo=BJT),
                                   snapshots=snapshots, picks_dir=tmp_path / "missing",
                                   target_day=day, db_path=db_path)
    assert pending["daily_status"][day.isoformat()]["live_review_state"] == "in_progress"
    assert pending["daily_status"][day.isoformat()]["live_review_text"] == "临场复核中 · 已复核 0 场"


def test_s2_swaps_only_official_early_picks_within_market_category(tmp_path, monkeypatch):
    publisher = _publisher()
    day = date(2026, 12, 4)
    snapshots = tmp_path / "snapshots"
    active_path = tmp_path / "active.json"
    active_path.write_text(json.dumps({"live_confirm_policy": "same_category_swap"}), encoding="utf-8")
    monkeypatch.setattr(publisher, "ACTIVE_PATH", active_path)
    _write_csv(snapshots / f"early_{day}.csv", [
        _source_row(match_id="swap", market="全场大小牌*", market_key="card_line", side_tag="under"),
        _source_row(match_id="cross", market="全场大小牌*", market_key="card_line", side_tag="under"),
        _source_row(match_id="reference", market="全场进球", market_key="total_ft", decision_type="reference_pick"),
        _source_row(match_id="same", market="全场进球", market_key="total_ft"),
    ])
    _write_csv(snapshots / f"live_{day}.csv", [
        _source_row(match_id="swap", market="客队罚牌小", market_key="away_card_ft", side_tag="under"),
        _source_row(match_id="cross", market="全场角球大", market_key="corner_line"),
        _source_row(match_id="added", market="全场进球", market_key="total_ft"),
        _source_row(match_id="reference", market="客队罚牌小", market_key="away_card_ft", side_tag="under"),
        _source_row(match_id="same", market="全场进球", market_key="total_ft", cur_line="3.0"),
    ])

    feed = publisher.build_feed("live", now=datetime(2026, 12, 4, 21, 45, tzinfo=BJT),
                                snapshots=snapshots, picks_dir=tmp_path / "missing", target_day=day)
    swapped = next(pick for pick in feed["picks"] if pick["track_status"] == "swapped")
    old = next(pick for pick in feed["picks"] if pick["track_reason"] == "临场同类换盘")
    assert swapped["market"] == "客队罚 🟨小" and swapped["double_confirmed"] is True
    assert swapped["track_reason"].startswith("同类换盘 · 原早盘")
    assert old["track_status"] == "cancelled" and old["market_dim"] == "card"
    assert any(pick["track_status"] == "line_shifted" for pick in feed["picks"])
    assert not any(pick["market_dim"] == "corner" for pick in feed["picks"])
    assert len(feed["picks"]) == 5  # 跨类临场单、纯新晋与参考单换盘均被拦截；原早盘参考单保留展示状态。


@pytest.mark.parametrize("sale_day,keep_references", [(date(2026, 12, 5), True),
                                                        (date(2026, 12, 6), False),
                                                        (date(2026, 12, 7), False)])
def test_s2_official_only_starts_on_configured_sale_day(tmp_path, monkeypatch, sale_day, keep_references):
    publisher = _publisher()
    snapshots = tmp_path / "snapshots"
    active_path = tmp_path / "active.json"
    active_path.write_text(json.dumps({"live_confirm_policy": "same_category_swap"}), encoding="utf-8")
    monkeypatch.setattr(publisher, "ACTIVE_PATH", active_path)
    _write_csv(snapshots / f"early_{sale_day}.csv", [
        _source_row(match_id="reference-early", kickoff_utc=f"{sale_day}T14:00:00+00:00",
                    market="参考进球", decision_type="reference_pick", stake_units="0.5"),
        _source_row(match_id="reference-confirmed", kickoff_utc=f"{sale_day}T14:00:00+00:00",
                    market="参考进球", decision_type="reference_pick", stake_units="0.5"),
        _source_row(match_id="official-swap", kickoff_utc=f"{sale_day}T14:00:00+00:00",
                    market="主队罚牌小", market_key="home_card_ft",
                    side_tag="under", decision_type="official_pick"),
        _source_row(match_id="official-confirmed", kickoff_utc=f"{sale_day}T14:00:00+00:00",
                    decision_type="official_pick"),
    ])
    _write_csv(snapshots / f"live_{sale_day}.csv", [
        _source_row(match_id="reference-confirmed", kickoff_utc=f"{sale_day}T14:00:00+00:00",
                    market="参考进球", decision_type="reference_pick", stake_units="0.5"),
        _source_row(match_id="official-swap", kickoff_utc=f"{sale_day}T14:00:00+00:00",
                    market="客队罚牌小", market_key="away_card_ft",
                    side_tag="under", decision_type="official_pick"),
        _source_row(match_id="official-confirmed", kickoff_utc=f"{sale_day}T14:00:00+00:00",
                    decision_type="official_pick"),
    ])
    _write_csv(snapshots / f"live_{sale_day}_scores.csv", [
        {"match_id": match_id, "market_key": "total_ft", "side_tag": "over", "line": "2.5", "score": "1.9"}
        for match_id in ("reference-confirmed", "official-confirmed")
    ] + [
        {"match_id": "official-swap", "market_key": "away_card_ft", "side_tag": "under", "line": "2.5", "score": "1.9"},
    ])

    feed = publisher.build_feed("live", now=datetime.combine(sale_day, datetime.min.time()).replace(
        tzinfo=BJT) + timedelta(hours=22), snapshots=snapshots,
        picks_dir=tmp_path / "missing", target_day=sale_day)
    reference_picks = [pick for pick in feed["picks"] if "参考进球" in pick["market"]]
    assert bool(reference_picks) is keep_references
    if keep_references:
        assert {pick["track_status"] for pick in reference_picks} == {"early_only", "confirmed"}
    else:
        assert all(pick["stake_units"] > 0 for pick in feed["picks"])
    assert any(pick["market_dim"] == "card" for pick in feed["picks"])
    assert any(pick["track_status"] == "confirmed" for pick in feed["picks"])


def test_publish_sanitizes_market_and_handles_line_shift_reverse_scores_and_not_due_t45(tmp_path, monkeypatch):
    publisher = _publisher()
    _exclude_added_policy(monkeypatch, publisher)
    day = date(2026, 12, 4)
    snapshots = tmp_path / "snapshots"
    # 当前时间 21:45 BJT：22:00 场次已过 T-20（21:40），04:00 场次未到 T-20（03:40）。
    now = datetime(2026, 12, 4, 21, 45, tzinfo=BJT)
    _write_csv(snapshots / f"early_{day}.csv", [
        _source_row(match_id="m-shift", market="全场主队角球*", market_key="home_corner_ft", cur_line="6.75", hk_odds="0.85", score="1.82"),
        _source_row(match_id="m-cancel", market="全场大小牌*", market_key="card_line", cur_line="3.5", hk_odds="0.82", score="1.89"),
        _source_row(match_id="m-rev", market="全场进球", market_key="total_ft", side_tag="over", cur_line="2.5", hk_odds="0.84", score="1.81"),
        _source_row(match_id="m-late", market="全场大小牌*", market_key="card_line",
                    kickoff_utc="2026-12-04T20:00:00+00:00", cur_line="4.5", hk_odds="0.83", score="1.86"),
    ])
    _write_csv(snapshots / f"live_{day}.csv", [
        _source_row(match_id="m-shift", market="全场主队角球*", market_key="home_corner_ft", cur_line="7.0", hk_odds="0.88", score="1.91"),
        _source_row(match_id="m-rev", market="全场进球", market_key="total_ft", side_tag="under", cur_line="2.5", hk_odds="0.80", score="1.85"),
        _source_row(match_id="m-add", market="半场让角*", market_key="corner_asian_half", side_tag="home", cur_line="-0.5", hk_odds="0.79", score="1.72"),
    ])
    _write_csv(snapshots / f"early_{day}_scores.csv", [
        {"match_id": "m-add", "market_key": "corner_asian_half", "side_tag": "home", "line": "-0.5", "hk_odds": "0.88", "score": "1.31"},
    ])
    _write_csv(snapshots / f"live_{day}_scores.csv", [
        {"match_id": "m-cancel", "market_key": "card_line", "side_tag": "over", "line": "3.75", "hk_odds": "0.99", "score": "0.94"},
        {"match_id": "m-late", "market_key": "card_line", "side_tag": "over", "line": "4.5", "hk_odds": "0.86", "score": "1.52"},
    ])

    feed = publisher.build_feed("live", now=now, snapshots=snapshots, picks_dir=tmp_path / "missing", target_day=day)
    assert "*" not in json.dumps(feed, ensure_ascii=False)
    assert "🪈" not in json.dumps(feed, ensure_ascii=False)
    by_market_and_line = {(row["market"], row["early_line"], row["live_line"]): row for row in feed["picks"]}
    # S2 排除早盘未入选的临场新晋单；换盘、撤回、反向和未到 T-20 的早盘单仍保留。
    assert len(feed["picks"]) == 4

    shifted = next(r for r in feed["picks"] if r["track_status"] == "line_shifted")
    assert shifted["market"] == "全场主队 🚩" and shifted["market_dim"] == "corner"
    assert shifted["double_confirmed"] is True
    assert shifted["line_changed"] is True and shifted["line_delta"] == 0.25
    assert shifted["early_line"] == 6.75 and shifted["live_line"] == 7.0
    assert shifted["score_delta"] == 0.09

    cancelled = next(r for r in feed["picks"] if r["track_status"] == "cancelled")
    assert cancelled["market"] == "全场 🟨" and cancelled["market_dim"] == "card"
    assert cancelled["early_score"] == 1.89 and cancelled["live_score"] == 0.94
    assert cancelled["live_line"] == 3.75 and cancelled["live_odds"] == 0.99
    assert cancelled["score_delta"] == -0.95
    assert cancelled["special_case"] is False

    reversed_pick = next(r for r in feed["picks"] if r["track_status"] == "reversed")
    assert reversed_pick["side"] == "大"
    assert reversed_pick["special_case"] is False

    late = next(r for r in feed["picks"] if r["track_status"] == "early_only")
    assert late["early_score"] == 1.86 and late["live_score"] is None

    assert not any(r["track_status"] == "added" for r in feed["picks"])
    assert by_market_and_line  # 保持变量可读检查


def test_publish_ignores_live_rows_before_wave(tmp_path):
    publisher = _publisher()
    day = date(2026, 12, 5)
    snapshots = tmp_path / "snapshots"
    now = datetime(2026, 12, 5, 21, 45, tzinfo=BJT)
    early = [
        _source_row(match_id="same", home_team="Same", kickoff_utc="2026-12-05T15:00:00+00:00", score="1.8"),
        _source_row(match_id="shift", home_team="Shift", kickoff_utc="2026-12-05T15:00:00+00:00", score="1.8"),
        _source_row(match_id="reverse", home_team="Reverse", kickoff_utc="2026-12-05T15:00:00+00:00", score="1.8"),
    ]
    live = [
        _source_row(match_id="same", home_team="Same", kickoff_utc="2026-12-05T15:00:00+00:00", score="2.1"),
        _source_row(match_id="shift", home_team="Shift", kickoff_utc="2026-12-05T15:00:00+00:00", cur_line="3.0", score="2.2"),
        _source_row(match_id="reverse", home_team="Reverse", kickoff_utc="2026-12-05T15:00:00+00:00", side_tag="under", score="2.3"),
        _source_row(match_id="added", home_team="Added", kickoff_utc="2026-12-05T15:00:00+00:00", score="2.4"),
    ]
    _write_csv(snapshots / f"early_{day}.csv", early)
    _write_csv(snapshots / f"live_{day}.csv", live)
    _write_csv(snapshots / f"live_{day}_scores.csv", live)

    feed = publisher.build_feed("live", now=now, snapshots=snapshots, picks_dir=tmp_path / "missing", target_day=day)
    by_match = {row["matchup"]: row for row in feed["picks"]}
    assert len(by_match) == 3
    assert all(row["track_status"] == "early_only" for row in by_match.values())
    assert all(row["double_confirmed"] is False and row["live_score"] is None for row in by_match.values())
    assert all("Added" not in row["matchup"] for row in feed["picks"])


def test_publish_uses_merged_wave_time_for_later_fixture(tmp_path):
    publisher = _publisher()
    day = date(2026, 12, 5)
    snapshots = tmp_path / "snapshots"
    db_path = tmp_path / "fixtures.sqlite3"
    _fixture_db(db_path, [
        ("英超", "f-23", "2026-12-05T15:00:00+00:00", "A", "B"),
        ("西甲", "f-2315", "2026-12-05T15:15:00+00:00", "C", "D"),
    ])
    row = _source_row(match_id="5Dollar-f-2315", kickoff_utc="2026-12-05T15:15:00+00:00")
    _write_csv(snapshots / f"early_{day}.csv", [row])
    _write_csv(snapshots / f"live_{day}.csv", [row])

    feed = publisher.build_feed(
        "live", now=datetime(2026, 12, 5, 22, 55, tzinfo=BJT), snapshots=snapshots,
        picks_dir=tmp_path / "missing", target_day=day, db_path=db_path,
    )
    pick = next(row for row in feed["picks"] if row["matchup"] == "主队 vs 客队")
    assert pick["track_status"] == "confirmed"
    assert pick["double_confirmed"] is True


def test_publish_updates_rescheduled_kickoff_and_uses_new_t20(tmp_path):
    publisher = _publisher()
    day = date(2026, 12, 5)
    snapshots = tmp_path / "snapshots"
    db_path = tmp_path / "fixtures.sqlite3"
    _fixture_db(db_path, [
        ("英超", "rescheduled", "2026-12-05T16:00:00+00:00", "曼联", "考文垂"),
    ])
    conn = sqlite3.connect(db_path)
    conn.execute("""CREATE TABLE fixtures (
        fixture_id TEXT, kickoff_utc TEXT, status TEXT, home_goals INTEGER, away_goals INTEGER,
        home_corners INTEGER, away_corners INTEGER, home_yellows INTEGER, away_yellows INTEGER,
        home_reds INTEGER, away_reds INTEGER, raw_json TEXT
    )""")
    conn.executemany("INSERT INTO fixtures (fixture_id, kickoff_utc) VALUES (?, ?)", [
        ("rescheduled", "2026-12-05T15:00:00+00:00"),
        ("fallback", "2026-12-05T16:15:00+00:00"),
    ])
    conn.commit()
    conn.close()
    original = _source_row(
        match_id="5Dollar-rescheduled", fixture_id="rescheduled", home_team="曼联", away_team="考文垂",
        kickoff_utc="2026-12-05T15:00:00+00:00", market_key="home_card_ft", market="全场主队牌数*",
        side_tag="under", cur_line="1.75", score="1.66",
    )
    _write_csv(snapshots / f"early_{day}.csv", [original])
    _write_csv(snapshots / f"live_{day}.csv", [{
        **original, "kickoff_utc": "2026-12-05T16:00:00+00:00",
        "odds_collected_at": "2026-12-05T14:40:25+00:00",
    }])
    _write_csv(snapshots / f"live_{day}_scores.csv", [{
        **original, "kickoff_utc": "2026-12-05T16:00:00+00:00", "score": "1.24", "hk_odds": "0.851",
    }])

    times = publisher.latest_kickoff_times(db_path, snapshots, day)
    assert times["rescheduled"] == datetime(2026, 12, 6, 0, tzinfo=BJT)
    assert times["fallback"] == datetime(2026, 12, 6, 0, 15, tzinfo=BJT)
    wave_times = publisher.live_wave_times(db_path, day)
    assert wave_times["rescheduled"] == datetime(2026, 12, 5, 23, 40, tzinfo=BJT)
    assert not publisher.due_for_live(
        day, times["rescheduled"], datetime(2026, 12, 5, 23, 39, tzinfo=BJT),
        "5Dollar-rescheduled", wave_times,
    )
    assert publisher.due_for_live(
        day, times["rescheduled"], datetime(2026, 12, 5, 23, 40, tzinfo=BJT),
        "5Dollar-rescheduled", wave_times,
    )

    feed = publisher.build_feed(
        "live", now=datetime(2026, 12, 5, 23, 30, tzinfo=BJT), snapshots=snapshots,
        picks_dir=tmp_path / "missing", target_day=day, db_path=db_path,
    )
    pick = next(row for row in feed["picks"] if row["matchup"] == "曼联 vs 考文垂")
    assert pick["kickoff_bjt"] == "2026-12-06T00:00:00+08:00"
    assert pick["kickoff_changed"] is True
    assert pick["early_kickoff_bjt"] == "2026-12-05T23:00:00+08:00"
    assert pick["track_status"] == "early_only"

    after_wave = publisher.build_feed(
        "live", now=datetime(2026, 12, 5, 23, 50, tzinfo=BJT), snapshots=snapshots,
        picks_dir=tmp_path / "missing", target_day=day, db_path=db_path,
    )
    pick = next(row for row in after_wave["picks"] if row["matchup"] == "曼联 vs 考文垂")
    assert pick["track_status"] == "early_only" and pick["special_case"] is True
    assert pick["kickoff_bjt"] == "2026-12-06T00:00:00+08:00"
    assert pick["early_score"] == 1.66 and pick["live_score"] is None
    assert pick["live_odds"] is None and pick["live_line"] is None
    assert pick["track_reason"] == "特殊赛况待结"


def test_rescheduled_finished_pick_waits_until_new_kickoff(tmp_path, monkeypatch):
    scheduler = importlib.import_module("app.local_auto_refresh")
    day = date(2026, 12, 5)
    snapshots = tmp_path / "snapshots"
    db_path = tmp_path / "fixtures.sqlite3"
    _fixture_db(db_path, [
        ("英超", "rescheduled", "2026-12-05T16:00:00+00:00", "曼联", "考文垂"),
    ])
    monkeypatch.setattr(scheduler, "DEFAULT_DB", db_path)
    monkeypatch.setattr(scheduler, "SNAPSHOTS", snapshots)
    _write_csv(snapshots / f"early_{day}.csv", [_source_row(
        match_id="5Dollar-rescheduled", fixture_id="rescheduled",
        kickoff_utc="2026-12-05T15:00:00+00:00",
    )])

    assert not scheduler._has_finished_picks(day, datetime(2026, 12, 6, 1, 45, tzinfo=BJT))
    assert scheduler._has_finished_picks(day, datetime(2026, 12, 6, 2, 30, tzinfo=BJT))


def _special_pick_feed(tmp_path, *, status="finished", now=None, settlement_unit=None):
    publisher = _publisher()
    day = date(2026, 12, 5)
    snapshots, picks_dir, db_path = tmp_path / "snapshots", tmp_path / "picks", tmp_path / "fixtures.sqlite3"
    _special_fixture_db(db_path, "rescheduled", "2026-12-05T17:00:00+00:00", status)
    early = _source_row(
        match_id="5Dollar-rescheduled", fixture_id="rescheduled", home_team="曼联", away_team="考文垂",
        kickoff_utc="2026-12-05T15:00:00+00:00", market_key="home_card_ft", market="全场主队牌数*",
        side_tag="under", cur_line="1.75", hk_odds="0.83", score="1.66",
    )
    live = {**early, "kickoff_utc": "2026-12-05T17:00:00+00:00", "hk_odds": "0.851", "score": "1.24",
            "raw_status": "cancelled"}
    _write_csv(snapshots / f"early_{day}.csv", [early])
    _write_csv(snapshots / f"live_{day}.csv", [live])
    _write_csv(snapshots / f"live_{day}_scores.csv", [live])
    if settlement_unit is not None:
        _write_csv(picks_dir / "v2_tables" / "v2_decisions.csv", [{
            "decision_id": "special-decision", "run_date": day.isoformat(), "match_id": "5Dollar-rescheduled",
            "market_key": "home_card_ft", "side_tag": "小", "market": "全场主队牌数",
            "role": "prod", "decision_type": "official_pick", "stake_units": "1", "exec_line": "1.75",
        }])
        _write_csv(picks_dir / "v2_tables" / "v2_settlements.csv", [{
            "decision_id": "special-decision", "unit": str(settlement_unit), "real_pnl_u": str(settlement_unit),
            "actual_value": "1", "actual_home_score": "0", "actual_away_score": "0",
        }])
    return publisher.build_feed(
        "live", now=now or datetime(2026, 12, 6, 2, tzinfo=BJT), snapshots=snapshots,
        picks_dir=picks_dir, target_day=day, db_path=db_path,
    )


@pytest.mark.parametrize(("unit", "expected_status", "expected_outcome"), [
    (1.0, "early_only", "win"), (0.5, "early_only", "half_win"),
    (-0.5, "cancelled", "half_loss"),
    (-1.0, "cancelled", "loss"), (0.0, "cancelled", "push"),
])
def test_rescheduled_settlements_keep_only_profitable_early_signal(tmp_path, unit, expected_status, expected_outcome):
    feed = _special_pick_feed(tmp_path, settlement_unit=unit)
    pick = next(row for row in feed["picks"] if row["matchup"] == "曼联 vs 考文垂")
    assert pick["special_case"] is True
    assert pick["track_status"] == expected_status and pick["outcome"] == expected_outcome
    assert pick["early_score"] == 1.66 and pick["live_score"] is None
    assert pick["live_odds"] is None and pick["live_line"] is None
    assert "临场评分" not in pick["track_reason"] and "临场" not in pick["track_reason"]
    assert pick["track_reason"] == ("特殊赛况" if unit > 0 else "特殊赛况撤回")


@pytest.mark.parametrize("status", ["postponed", "delayed", "rescheduled", "deferred", "suspended", "interrupted"])
def test_unresolved_special_fixture_keeps_early_signal(tmp_path, status):
    feed = _special_pick_feed(
        tmp_path, status=status, now=datetime(2026, 12, 6, 0, 50, tzinfo=BJT),
    )
    pick = next(row for row in feed["picks"] if row["matchup"] == "曼联 vs 考文垂")
    assert pick["special_case"] is True and pick["track_status"] == "early_only"
    assert pick["track_reason"] == "特殊赛况待结"
    assert pick["early_score"] == 1.66 and pick["live_score"] is None
    assert not any(key.startswith("_") for key in pick)


@pytest.mark.parametrize("status", ["abandoned", "cancelled", "canceled", "awarded"])
def test_terminal_special_fixture_without_valid_result_is_withdrawn(tmp_path, status):
    feed = _special_pick_feed(
        tmp_path, status=status, now=datetime(2026, 12, 6, 0, 50, tzinfo=BJT),
    )
    pick = next(row for row in feed["picks"] if row["matchup"] == "曼联 vs 考文垂")
    assert pick["track_status"] == "cancelled" and pick["outcome"] is None
    assert pick["track_reason"] == "特殊赛况撤回"
    assert pick["live_score"] is None


def test_long_postponement_without_result_is_withdrawn_after_settlement_window(tmp_path):
    feed = _special_pick_feed(
        tmp_path, status="postponed", now=datetime(2026, 12, 6, 4, 1, tzinfo=BJT),
    )
    pick = next(row for row in feed["picks"] if row["matchup"] == "曼联 vs 考文垂")
    assert pick["track_status"] == "cancelled" and pick["outcome"] is None
    assert pick["track_reason"] == "特殊赛况撤回"


def test_special_status_can_be_read_from_fixtures_table(tmp_path):
    publisher = _publisher()
    db_path = tmp_path / "fixtures.sqlite3"
    _special_fixture_db(db_path, "rescheduled", "2026-12-05T17:00:00+00:00", "")
    conn = sqlite3.connect(db_path)
    conn.execute("INSERT INTO fixtures (fixture_id, kickoff_utc, status) VALUES (?, ?, ?)",
                 ("rescheduled", "2026-12-05T17:00:00+00:00", "abandoned"))
    conn.commit()
    conn.close()
    assert publisher.latest_fixture_statuses(db_path)["rescheduled"] == "abandoned"


def test_board_has_reschedule_badge_markup():
    html = Path(__file__).resolve().parents[1] / "web_studio" / "index.html"
    source = html.read_text(encoding="utf-8")
    assert ".kickoff-change" in source and "#fee2e2" in source and "#b91c1c" in source
    assert "function kickoffMetaMarkup(p)" in source and "p.kickoff_changed" in source
    assert "kickoffMetaMarkup(p)" in source
    assert "new Date(p.kickoff_bjt||\"\")" in source
    assert "p.special_case" in source and "特殊赛况" in source
    assert 'scoreDeltaHtml(livePct,earlyPct,1)' in source
    assert 'class="delta flat"' in source and 'function rawToPct(val)' in source
    assert "后开始" in source and "小时" in source and "分钟" in source


def test_local_live_snapshot_filters_future_waves(monkeypatch, tmp_path):
    scheduler = importlib.import_module("app.local_auto_refresh")
    day = date(2026, 12, 5)
    snapshots = tmp_path / "snapshots"
    db_path = tmp_path / "fixtures.sqlite3"
    _fixture_db(db_path, [
        ("德甲", "due", "2026-12-05T14:30:00+00:00", "A", "B"),
        ("英超", "later", "2026-12-05T15:00:00+00:00", "C", "D"),
    ])

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            current = cls(2026, 12, 5, 22, 15, tzinfo=BJT)
            return current if tz is None else current.astimezone(tz)

    monkeypatch.setattr(scheduler, "datetime", FrozenDateTime)
    monkeypatch.setattr(scheduler, "DEFAULT_DB", db_path)
    monkeypatch.setattr(scheduler, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(scheduler, "PICKS_DIR", tmp_path / "reports")
    monkeypatch.setattr(scheduler, "_has_finished_picks", lambda *args: False)
    monkeypatch.setenv("SKIP_MODELSCOPE_UPLOAD", "true")

    def run(command, timeout):
        if "--csv-out" not in command:
            return
        output = Path(command[command.index("--csv-out") + 1])
        rows = [
            _source_row(match_id="5Dollar-due", kickoff_utc="2026-12-05T14:30:00+00:00"),
            _source_row(match_id="later", kickoff_utc="2026-12-05T15:00:00+00:00"),
        ]
        _write_csv(output, rows)
        _write_csv(output.with_name(f"{output.stem}_scores.csv"), rows)

    monkeypatch.setattr(scheduler, "run_command", run)
    scheduler.run_refresh("live", day)
    assert [row["match_id"] for row in _publisher().read_rows(snapshots / f"live_{day}.csv")] == ["5Dollar-due"]
    assert [row["match_id"] for row in _publisher().read_rows(snapshots / f"live_{day}_scores.csv")] == ["5Dollar-due"]


def test_local_live_keeps_due_scores_for_withdrawn_early_pick(monkeypatch, tmp_path):
    scheduler = importlib.import_module("app.local_auto_refresh")
    publisher = _publisher()
    day = date(2026, 12, 5)
    snapshots = tmp_path / "snapshots"
    db_path = tmp_path / "fixtures.sqlite3"
    _fixture_db(db_path, [
        ("英超", "selected", "2026-12-05T14:30:00+00:00", "甲队", "乙队"),
        ("英超", "withdrawn", "2026-12-05T14:30:00+00:00", "丙队", "丁队"),
        ("英超", "future", "2026-12-05T15:00:00+00:00", "戊队", "己队"),
    ])

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            current = cls(2026, 12, 5, 22, 15, tzinfo=BJT)
            return current if tz is None else current.astimezone(tz)

    monkeypatch.setattr(scheduler, "datetime", FrozenDateTime)
    monkeypatch.setattr(scheduler, "DEFAULT_DB", db_path)
    monkeypatch.setattr(scheduler, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(scheduler, "PICKS_DIR", tmp_path / "reports")
    monkeypatch.setattr(scheduler, "_has_finished_picks", lambda *args: False)
    monkeypatch.setenv("SKIP_MODELSCOPE_UPLOAD", "true")
    _write_csv(snapshots / f"early_{day}.csv", [
        _source_row(match_id="withdrawn", home_team="丙队", away_team="丁队",
                    kickoff_utc="2026-12-05T14:30:00+00:00", score="1.8"),
    ])

    def run(command, timeout):
        if "--csv-out" not in command:
            return
        output = Path(command[command.index("--csv-out") + 1])
        _write_csv(output, [_source_row(
            match_id="selected", kickoff_utc="2026-12-05T14:30:00+00:00",
        )])
        _write_csv(output.with_name(f"{output.stem}_scores.csv"), [
            {"match_id": match_id, "kickoff_utc": kickoff, "market_key": "total_ft",
             "side_tag": "over", "line": "2.5", "hk_odds": "0.82", "score": score}
            for match_id, kickoff, score in (
                ("selected", "2026-12-05T14:30:00+00:00", "1.9"),
                ("withdrawn", "2026-12-05T14:30:00+00:00", "0.9"),
                ("future", "2026-12-05T15:00:00+00:00", "2.1"),
            )
        ])

    monkeypatch.setattr(scheduler, "run_command", run)
    scheduler.run_refresh("live", day)

    live_scores = publisher.read_rows(snapshots / f"live_{day}_scores.csv")
    assert {row["match_id"] for row in live_scores} == {"selected", "withdrawn"}
    feed = publisher.build_feed(
        "live", now=FrozenDateTime(2026, 12, 5, 22, 15, tzinfo=BJT),
        snapshots=snapshots, picks_dir=tmp_path / "missing", target_day=day,
    )
    withdrawn = next(row for row in feed["picks"] if row["matchup"] == "丙队 vs 丁队")
    assert withdrawn["track_status"] == "cancelled"
    assert withdrawn["early_score"] == 1.8
    assert withdrawn["live_score"] == 0.9
    assert "已撤回" in withdrawn["track_reason"] or "未达入选门槛" in withdrawn["track_reason"]


def test_publish_attaches_settlements_and_schedule_daily_status(tmp_path):
    publisher = _publisher()
    day = date(2026, 12, 4)
    snapshots = tmp_path / "snapshots"
    picks_dir = tmp_path / "picks"
    db_path = tmp_path / "fixtures.sqlite3"
    _fixture_db(db_path, [
        ("英超", "f-1", "2026-12-04T14:00:00+00:00", "阿森纳", "曼联"),
        ("西甲", "f-2", "2026-12-04T19:00:00+00:00", "巴萨", "马竞"),
    ])
    _write_csv(snapshots / f"early_{day}.csv", [_source_row(match_id="m-1", score="1.88")])
    (snapshots / f"run_status_{day}.json").write_text(json.dumps({
        "sales_date": "2026-12-04",
        "early": {"status": "success", "at_bjt": "2026-12-04T19:02:00+08:00", "pick_count": 1, "error": None},
    }), encoding="utf-8")
    tables = picks_dir / "v2_tables"
    _write_csv(tables / "v2_decisions.csv", [{
        "decision_id": "d-1", "run_date": "2026-12-04", "match_id": "m-1",
        "market_key": "total_ft", "market": "全场进球", "side_tag": "over", "exec_line": "2.5",
    }])
    _write_csv(tables / "v2_settlements.csv", [{
        "decision_id": "d-1", "unit": "1.0", "real_pnl_u": "0.82", "actual_value": "4",
        "actual_home_score": "2", "actual_away_score": "1",
    }])

    feed = publisher.build_feed(
        "early", now=datetime(2026, 12, 4, 19, 10, tzinfo=BJT),
        snapshots=snapshots, picks_dir=picks_dir, target_day=day, db_path=db_path,
    )
    assert feed["picks"][0]["outcome"] == "win"
    assert feed["picks"][0]["actual_text"] == "⚽ 2:1"
    assert feed["daily_status"]["2026-12-04"]["early_state"] == "done_picks"
    assert feed["daily_status"]["2026-12-04"]["fixture_count"] == 2
    assert feed["daily_status"]["2026-12-04"]["live_waves_total"] == 2
    assert "19:02" in feed["daily_status"]["2026-12-04"]["summary_text"]
    assert feed["next_refresh"]["slot"] == "live"
    assert "21:45" in feed["next_refresh"]["label"]


def test_main_db_settlement_fallback_excludes_added_and_keeps_other_statuses(tmp_path, monkeypatch):
    publisher = _publisher()
    _exclude_added_policy(monkeypatch, publisher)
    day = date(2026, 12, 4)
    snapshots = tmp_path / "snapshots"
    picks_dir = tmp_path / "picks"
    db_path = tmp_path / "main.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE upcoming_fixtures (league TEXT, fixture_id TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT)")
    conn.execute("CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, status TEXT, home_goals INTEGER, away_goals INTEGER, home_corners INTEGER, away_corners INTEGER, home_yellows INTEGER, away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER, raw_json TEXT)")
    conn.execute("CREATE TABLE fixture_events (fixture_id INTEGER PRIMARY KEY, events_json TEXT, fetched_at TEXT)")
    cases = [("w", 2, 2), ("p", 1, 1), ("l", 2, 1), ("a", 3, 0),
             ("r", 3, 0), ("c", 3, 0)]
    for match_id, home, away in cases:
        conn.execute("INSERT INTO fixtures VALUES (?, 'finished', ?, ?, 5, 4, 2, 1, 0, 0, ?)",
                     (int(match_id.encode().hex(), 16), home, away, json.dumps({"goals": {"half_home": 1, "half_away": 0}})))
    conn.commit()
    conn.close()
    # Match IDs in the snapshots match the numeric main database fixture IDs.
    ids = {match_id: str(int(match_id.encode().hex(), 16)) for match_id, _, _ in cases}
    def pick(match_id, side="over", line="2.5", **extra):
        return _source_row(match_id=ids[match_id], side_tag=side, cur_line=line,
                           kickoff_utc="2026-12-04T12:00:00Z", **extra)
    early = [pick("w"), pick("p", line="2"), pick("l", side="under"),
             pick("r"), pick("c")]
    live = [pick("a", line="1.5"), pick("r", side="under")]
    _write_csv(snapshots / f"early_{day}.csv", early)
    _write_csv(snapshots / f"live_{day}.csv", live)
    _write_csv(snapshots / f"live_{day}_scores.csv", [{"match_id": ids["r"], "market_key": "total_ft",
                                                        "side_tag": "under", "line": "2.5", "score": "1.8"}])

    feed = publisher.build_feed(
        "live", now=datetime(2026, 12, 5, 12, tzinfo=BJT), snapshots=snapshots,
        picks_dir=picks_dir, target_day=day, db_path=db_path,
    )
    by_id = {row["matchup"].split(" vs ")[0]: row for row in feed["picks"]}
    assert by_id["主队"]["outcome"] in {"win", "push", "loss"}
    results = {row["outcome"] for row in feed["picks"]}
    assert results == {"win", "push", "loss"}
    assert not any(row["track_status"] == "added" for row in feed["picks"])
    assert any(row["track_status"] in ("reversed", "cancelled") and row["outcome"] == "win" for row in feed["picks"])
    assert all(row["actual_text"] for row in feed["picks"])


def test_changed_live_line_uses_main_db_settlement_instead_of_early_ledger_line(tmp_path):
    publisher = _publisher()
    day = date(2026, 12, 4)
    snapshots, picks_dir = tmp_path / "snapshots", tmp_path / "picks"
    db_path = tmp_path / "main.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE fixtures (fixture_id TEXT, status TEXT, home_goals INTEGER, away_goals INTEGER, home_corners INTEGER, away_corners INTEGER, home_yellows INTEGER, away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER, raw_json TEXT)")
    conn.execute("INSERT INTO fixtures VALUES ('line-match', 'finished', 2, 1, 0, 0, 0, 0, 0, 0, '{}')")
    conn.commit()
    conn.close()
    _write_csv(snapshots / f"early_{day}.csv", [_source_row(match_id="line-match", cur_line="2.5")])
    _write_csv(snapshots / f"live_{day}.csv", [_source_row(match_id="line-match", cur_line="3.5")])
    tables = picks_dir / "v2_tables"
    _write_csv(tables / "v2_decisions.csv", [{
        "decision_id": "early-line", "run_date": str(day), "match_id": "line-match",
        "market_key": "total_ft", "market": "全场进球", "side_tag": "over", "exec_line": "2.5",
    }])
    _write_csv(tables / "v2_settlements.csv", [
        {"decision_id": "early-line", "unit": "1", "outcome": "win", "actual_text": "早盘线结果"},
    ])

    feed = publisher.build_feed("live", now=datetime(2026, 12, 4, 21, 45, tzinfo=BJT),
                                snapshots=snapshots, picks_dir=picks_dir, target_day=day, db_path=db_path)
    pick = next(row for row in feed["picks"] if row["track_status"] == "line_shifted")
    assert pick["line"] == 3.5
    assert pick["outcome"] == "loss" and pick["actual_text"] == "⚽ 2:1"


def test_track_reason_omits_water_noise():
    publisher = _publisher()
    text = publisher._track_reason("line_shifted", 0.8, 0.8, 1.78, 1.84, 6.75, 7.0)
    assert text == "早临确认（升盘 0.25）：线 6.75→7, 分 1.780 → 1.840 (+0.060)"
    assert "水" not in text
    assert publisher._track_reason("cancelled", 0.8, 0.70, 1.55, 1.52) == "早盘 1.550 → 临场 1.520 (-0.030)，未达入选门槛，暂不关注"
    assert publisher._track_reason("cancelled", 0.8, 0.70, 1.85, 1.70) == "临场水位低于门槛，暂不关注"
    assert "建议暂避" not in publisher._track_reason("cancelled", 0.8, 0.8, 1.85, 1.2)


@pytest.mark.parametrize("line, outcome", [
    (1.5, "loss"), (1.75, "half_loss"), (2, "push"), (2.25, "half_win"), (2.5, "win"),
])
def test_board_card_quarter_lines(line, outcome):
    # 同一场主队 2 张牌，跨越相邻五档，主队小 1.75 只输半份。
    pick = {"_market_key": "home_card_ft", "_home_team": "主队", "_away_team": "客队",
            "side": "小", "line": line}
    stats = {"主队黄牌": 2, "客队黄牌": 2, "主队红牌": 0, "客队红牌": 0}
    assert _publisher()._settle_fixture_pick(pick, stats) == {"outcome": outcome, "actual_text": "🟨 2:2"}


def test_fixture_settlement_actual_text_uses_home_away_counts():
    publisher = _publisher()
    base = {"line": 2.5, "side": "大", "_home_team": "主队", "_away_team": "客队"}
    cases = [
        ("total_ft", {"主队全场进球": 2, "客队全场进球": 1}, "⚽ 2:1"),
        ("corner_line", {"主队全场角球": 5, "客队全场角球": 4}, "🚩 5:4"),
        ("card_line", {"主队黄牌": 2, "客队黄牌": 1, "主队红牌": 0, "客队红牌": 0}, "🟨 2:1"),
        ("home_card_ft", {"主队黄牌": 2, "客队黄牌": 1, "主队红牌": 0, "客队红牌": 0}, "🟨 2:1"),
        ("home_corner_ft", {"主队全场角球": 5, "客队全场角球": 4}, "🚩 5:4"),
        ("corner_line_half", {"主队半场角球": 2, "客队半场角球": 1}, "🚩半 2:1"),
    ]
    for market, stats, expected in cases:
        pick = {**base, "_market_key": market}
        result = publisher._settle_fixture_pick(pick, stats)
        assert result and result["actual_text"] == expected

    half_cards = {"_market_key": "card_line_half", **base}
    fixture = {"主队黄牌": 3, "客队黄牌": 2, "主队红牌": 0, "客队红牌": 0,
               "罚牌事件JSON": json.dumps([
                   {"主客": "主队", "类型": "黄牌", "时间分钟": 20},
                   {"主客": "客队", "类型": "黄牌", "时间分钟": 30},
                   {"主客": "主队", "类型": "黄牌", "时间分钟": 60},
                   {"主客": "客队", "类型": "黄牌", "时间分钟": 70},
                   {"主客": "主队", "类型": "黄牌", "时间分钟": 45},
               ])}
    assert publisher._settle_fixture_pick(half_cards, fixture)["actual_text"] == "🟨半 2:1"

    invalid_halves = [
        ({"_market_key": "total_line_half", **base}, {
            "主队全场进球": 2, "客队全场进球": 1, "主队半场进球": 3, "客队半场进球": 0,
        }),
        ({"_market_key": "corner_line_half", **base}, {
            "主队全场角球": 5, "客队全场角球": 4, "主队半场角球": 6, "客队半场角球": 1,
        }),
    ]
    for pick, stats in invalid_halves:
        assert publisher._settle_fixture_pick(pick, stats) is None


def test_upload_retries_and_uses_dataset_contract(monkeypatch, tmp_path):
    publisher = _publisher()
    path = tmp_path / "latest_picks.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("MODELSCOPE_TOKEN", "fake-token")
    monkeypatch.setenv("FEED_REPO_ID", "user/private-feed")
    calls = []

    class FakeApi:
        def get_dataset(self, **kwargs):
            assert kwargs == {"dataset_id": "user/private-feed", "token": "fake-token"}
            return {"Visibility": 1}

        def upload_file(self, **kwargs):
            calls.append(kwargs)
            if len(calls) < 3:
                raise RuntimeError("temporary")

    waits = []
    monkeypatch.setattr(publisher, "sleep", waits.append)
    publisher.upload_feed(path, api=FakeApi())
    assert len(calls) == 3
    assert calls[-1]["repo_type"] == "dataset"
    assert calls[-1]["path_in_repo"] == "latest_picks.json"
    assert waits == [1, 2]

    public_api = SimpleNamespace(get_dataset=lambda **kwargs: {"Visibility": 5},
                                 upload_file=lambda **kwargs: pytest.fail("不得上传到公开数据集"))
    with pytest.raises(ValueError, match="私有数据集"):
        publisher.upload_feed(path, api=public_api)


def test_studio_private_dataset_download_uses_fresh_directory(monkeypatch, tmp_path):
    studio = _studio()
    monkeypatch.delenv("LOCAL_FEED_PATH", raising=False)
    monkeypatch.setenv("MODELSCOPE_TOKEN", "mock-read-token")
    monkeypatch.setenv("FEED_REPO_ID", "user/private-feed")
    calls = []
    sdk = ModuleType("modelscope.hub.file_download")

    def download(**kwargs):
        calls.append(kwargs)
        path = Path(kwargs["local_dir"]) / "latest_picks.json"
        path.write_text(json.dumps({"schema_version": 1, "picks": [], "call": len(calls)}), encoding="utf-8")
        return str(path)

    sdk.dataset_file_download = download
    monkeypatch.setitem(sys.modules, sdk.__name__, sdk)
    cache = studio.FeedCache()
    assert cache.get()["call"] == cache.get()["call"] == 1
    assert cache.get(force=True)["call"] == 2
    assert calls[0]["local_dir"] != calls[1]["local_dir"]
    local = tmp_path / "local.json"
    local.write_text('{"schema_version": 1, "picks": [], "call": 3}', encoding="utf-8")
    monkeypatch.setenv("LOCAL_FEED_PATH", str(local))
    assert cache.get(force=True)["call"] == 3 and len(calls) == 2


def test_publish_optional_sources_and_daily_drawdown(tmp_path):
    publisher = _publisher()
    day = date(2026, 12, 4)
    (tmp_path / f"jingcai_picks_{day}.json").write_text(json.dumps({"picks": [_source_row()]}), encoding="utf-8")
    _write_csv(tmp_path / f"chuantou_picks_{day}.csv", [_source_row()])
    tables = tmp_path / "v2_tables"
    _write_csv(tables / "v2_decisions.csv", [
        {"decision_id": key, "role": role, "decision_type": "official_pick", "stake_units": stake, "run_date": sale}
        for key, role, stake, sale in [("a", "prod", 1, "2026-12-01"), ("b", "prod", 0.5, "2026-12-01"),
                                      ("c", "prod", 1.5, "2026-12-02"), ("d", "shadow", 1, "2026-12-02"),
                                      ("e", "prod", 1, "2026-10-31")]
    ])
    _write_csv(tables / "v2_settlements.csv", [
        {"decision_id": key, "unit": unit, "real_pnl_u": pnl}
        for key, unit, pnl in [("a", -1, -1), ("b", 1, 0.8), ("c", 0.5, 0.4), ("d", 1, 0.8), ("e", 1, 0.9)]
    ])
    feed = publisher.build_feed("manual", target_day=day, picks_dir=tmp_path, snapshots=tmp_path)
    assert {row["section"] for row in feed["picks"]} == {"jingcai", "chuantou"}
    assert feed["recent_summary"] is None and feed["recent_settled"] == []


def test_historical_voided_pick_stays_visible_but_is_excluded_from_statistics(tmp_path, monkeypatch):
    publisher = _publisher()
    day = date(2026, 12, 5)
    active_path = tmp_path / "active.json"
    active_path.write_text(json.dumps({"live_confirm_policy": "same_category_swap"}), encoding="utf-8")
    monkeypatch.setattr(publisher, "ACTIVE_PATH", active_path)

    snapshots = tmp_path / "snapshots"
    void_row = _source_row(
        match_id="5Dollar-2088545865", market_key="away_card_ft", market="全场大小牌*",
        side_tag="under", cur_line="2.25", kickoff_utc="2026-12-05T18:00:00+00:00",
        home_team="主队", away_team="客队", score="1.9",
    )
    _write_csv(snapshots / f"live_{day}.csv", [void_row])
    _write_csv(snapshots / "live_2026-12-06.csv", [
        {**void_row, "kickoff_utc": "2026-12-06T18:00:00+00:00", "raw_status": "added"},
    ])

    picks_dir = tmp_path / "picks"
    common_decision = {
        "run_date": day.isoformat(), "match_id": "5Dollar-2088545865", "pair_id": "2088545865_away_card_ft",
        "track": "live", "role": "prod", "decision_type": "official_pick", "stake_units": "1",
        "forecast_id": "forecast-under",
    }
    _write_csv(picks_dir / "v2_tables" / "v2_forecasts.csv", [
        {"forecast_id": "forecast-under", "side_tag": "under"},
    ])
    _write_csv(picks_dir / "v2_tables" / "v2_decisions.csv", [
        {**common_decision, "decision_id": "void-line-225", "exec_line": "2.25"},
        # 同场、同盘口类型、同方向的另一条线不属于这次作废范围。
        {**common_decision, "decision_id": "control-line-25", "exec_line": "2.5"},
    ])
    _write_csv(picks_dir / "v2_tables" / "v2_settlements.csv", [
        {"decision_id": "void-line-225", "unit": "1", "real_pnl_u": "0.8", "outcome": "win", "actual_text": "3 张"},
        {"decision_id": "control-line-25", "unit": "1", "real_pnl_u": "0.5", "outcome": "win", "actual_text": "3 张"},
    ])

    feed = publisher.build_feed(
        "manual", now=datetime(2026, 12, 6, 12, 0, tzinfo=BJT),
        picks_dir=picks_dir, snapshots=snapshots, target_day=date(2026, 12, 6),
    )
    assert [pick["sales_date"] for pick in feed["picks"]] == [day.isoformat()]
    voided = next(pick for pick in feed["picks"] if pick["sales_date"] == day.isoformat())
    assert voided["matchup"] == "主队 vs 客队"
    assert voided["line"] == 2.25 and voided["side"] == "小"
    assert voided["track_status"] == "added" and voided["stake_units"] is None
    assert voided["voided"] is True
    assert voided["void_reason"] == "网站 Bug：单轮误入作废"
    assert voided["outcome"] is None and voided["actual_text"] is None
    assert feed["daily_status"][day.isoformat()]["early_pick_count"] == 0
    assert feed["recent_summary"] is None
    assert feed["recent_settled"] == []
    assert feed["recent_equity_curve"] == []


def test_studio_marks_voided_picks_and_displays_the_reason():
    html = Path("web_studio/index.html").read_text(encoding="utf-8")
    assert "tbody tr.voided-pick td{position:relative;opacity:.72}" in html
    line_css = html.split("tbody tr.voided-pick td::after", 1)[1].split("}", 1)[0]
    assert "left:0;right:0;top:50%;height:2px;background:#94a3b8" in line_css
    assert "pointer-events:none;z-index:2" in line_css
    void_reason_css = html.split(".void-reason{", 1)[1].split("}", 1)[0]
    assert "white-space:nowrap" in void_reason_css
    assert 'title="${escapeHtml(p.void_reason||"网站 Bug：单轮误入作废")}">作废 · Bug单轮误入</span>' in html


def test_studio_counts_and_marks_swapped_picks_as_confirmed():
    html = Path("web_studio/index.html").read_text(encoding="utf-8")
    assert '["confirmed","line_shifted","swapped","added"]' in html
    assert '["confirmed","line_shifted","swapped","added","early_only","attenuated"]' in html
    assert 'swapped:0' in html
    assert 's==="swapped"?"同类换盘"' in html


def test_deploy_studio_uploads_only_allowlisted_files(tmp_path, monkeypatch):
    publisher = _publisher()
    monkeypatch.setattr(publisher, "load_env", lambda: None)
    studio_dir = tmp_path / "studio"
    studio_dir.mkdir()
    (studio_dir / "app.py").write_text("app", encoding="utf-8")
    (studio_dir / "index.html").write_text("<html></html>", encoding="utf-8")
    (studio_dir / "requirements.txt").write_text("deps", encoding="utf-8")
    (studio_dir / ".env").write_text("MODELSCOPE_TOKEN=must-not-upload", encoding="utf-8")
    (studio_dir / "secret.json").write_text("secret", encoding="utf-8")
    monkeypatch.setenv("MODELSCOPE_TOKEN", "mock-deploy-token")
    monkeypatch.setenv("STUDIO_REPO_ID", "user/studio")
    calls = []
    publisher.deploy_studio(studio_dir=studio_dir, api=SimpleNamespace(upload_file=lambda **kwargs: calls.append(kwargs)))
    assert {Path(c["path_or_fileobj"]).name for c in calls} == {"app.py", "index.html", "requirements.txt"}
    assert "must-not-upload" not in json.dumps(calls)
    monkeypatch.delenv("STUDIO_REPO_ID")
    with pytest.raises(ValueError, match="STUDIO_REPO_ID"):
        publisher.deploy_studio(studio_dir=studio_dir, api=SimpleNamespace(upload_file=lambda **kwargs: None))


def test_trigger_studio_deploy_posts_and_polls_until_running():
    publisher = _publisher()
    seen = []
    responses = iter([
        {"success": True, "data": {"status": "Building"}},
        {"success": True, "data": {"status": "Building", "runtime": {"status": "Starting"}}},
        {"success": True, "data": {"status": "Running", "runtime": {"status": "Running"}}},
    ])

    class _FakeResp:
        def __init__(self, payload):
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(self._payload).encode("utf-8")

    def fake_opener(req, timeout=15):
        seen.append((req.get_method(), req.full_url, req.get_header("Authorization")))
        return _FakeResp(next(responses))

    data = publisher.trigger_studio_deploy(
        "kenny12334/data_board", "secret-token-xyz", timeout_sec=5.0, poll_interval=0.0, opener=fake_opener,
    )
    assert data["status"] == "Running"
    assert seen[0] == ("POST", "https://www.modelscope.cn/openapi/v1/studios/kenny12334/data_board/deploy", "Bearer secret-token-xyz")
    assert seen[1][0] == "GET" and seen[-1][0] == "GET"

    # 构建失败立即抛错且不泄露密钥
    fail_resps = iter([
        {"success": True, "data": {"status": "Building"}},
        {"success": True, "data": {"status": "BuildFailed", "runtime": {"status": "Failed"}}},
    ])
    with pytest.raises(RuntimeError, match="BuildFailed") as exc_info:
        publisher.trigger_studio_deploy(
            "kenny12334/data_board", "secret-token-xyz", timeout_sec=5.0, poll_interval=0.0,
            opener=lambda req, timeout=15: _FakeResp(next(fail_resps)),
        )
    assert "secret-token-xyz" not in str(exc_info.value)


def _fixture_db(path: Path, rows: list[tuple]):
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE upcoming_fixtures (league TEXT, fixture_id TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT)")
    conn.executemany("INSERT INTO upcoming_fixtures VALUES (?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.close()


def _special_fixture_db(path: Path, fixture_id: str, kickoff_utc: str, status: str):
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE upcoming_fixtures (
        league TEXT, fixture_id TEXT, kickoff_utc TEXT, home_team TEXT, away_team TEXT,
        fetched_at TEXT, status TEXT
    )""")
    conn.execute("INSERT INTO upcoming_fixtures VALUES (?, ?, ?, ?, ?, ?, ?)",
                 ("英超", fixture_id, kickoff_utc, "曼联", "考文垂", "2026-12-05T15:40:00+00:00", status))
    conn.execute("""CREATE TABLE fixtures (
        fixture_id TEXT, kickoff_utc TEXT, status TEXT, home_goals INTEGER, away_goals INTEGER,
        home_corners INTEGER, away_corners INTEGER, home_yellows INTEGER, away_yellows INTEGER,
        home_reds INTEGER, away_reds INTEGER, raw_json TEXT
    )""")
    conn.commit()
    conn.close()


def test_dynamic_plan_t45_merge_without_cutoff(tmp_path):
    scheduler = importlib.import_module("app.local_auto_refresh")
    day = date(2026, 12, 4)
    db = tmp_path / "feed.sqlite3"
    _fixture_db(db, [
        ("英超", "1", "2026-12-04T12:00:00+00:00", "A", "B"),
        ("英超", "2", "2026-12-04T12:10:00+00:00", "C", "D"),
        ("英超", "3", "2026-12-04T12:30:00+00:00", "E", "F"),
    ])
    plan = scheduler.build_plan(db, day)
    assert plan[0]["at"] == datetime(2026, 12, 4, 18, 55, tzinfo=BJT)
    live = [job for job in plan if job["job_key"].startswith("live:") and job["fixtures"]]
    assert len(live) == 3
    assert live[0]["at"] == datetime(2026, 12, 4, 19, 40, tzinfo=BJT)
    assert live[0]["expires_at"] == datetime(2026, 12, 4, 20, tzinfo=BJT)


def test_local_live_schedule_includes_matches_before_early_window(tmp_path):
    scheduler = importlib.import_module("app.local_auto_refresh")
    cloud = importlib.import_module("app.cloud_scheduler")
    day = date(2026, 12, 4)
    db = tmp_path / "feed.sqlite3"
    _fixture_db(db, [("英超", "1", "2026-12-04T04:00:00+00:00", "A", "B")])
    local_wave = next(job for job in scheduler.build_plan(db, day) if job["fixtures"])
    assert local_wave["at"] == datetime(2026, 12, 4, 11, 40, tzinfo=BJT)
    assert not any(job["fixtures"] for job in cloud.build_plan(db, day))


def test_scheduler_uses_production_commands_and_publishes_snapshot(monkeypatch, tmp_path):
    scheduler = importlib.import_module("app.local_auto_refresh")
    day = date(2026, 12, 4)
    snapshots = tmp_path / "snapshots"
    calls = []

    def run(command, timeout):
        calls.append(command)
        assert timeout > 0
        if "--csv-out" in command:
            out_csv = Path(command[command.index("--csv-out") + 1])
            _write_csv(out_csv, [_source_row()])
            _write_csv(out_csv.with_name(f"{out_csv.stem}_scores.csv"), [_source_row(score="1.85")])

    monkeypatch.delenv("SKIP_MODELSCOPE_UPLOAD", raising=False)
    monkeypatch.setattr(scheduler, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(scheduler, "PICKS_DIR", tmp_path / "reports")
    monkeypatch.setattr(scheduler, "_has_finished_picks", lambda *args: False)
    monkeypatch.setattr(scheduler, "run_command", run)
    scheduler.run_refresh("early", day)
    scheduler.run_refresh("live", day)
    assert all(command[1] == "-B" for command in calls)
    assert calls[0][2] == calls[3][2] == "code/ingest/sync_presnap.py"
    assert calls[1][2:4] == calls[4][2:4] == ["-m", "model.pipelines.predict_daily"]
    assert calls[1][calls[1].index("--track") + 1] == "early"
    assert calls[4][calls[4].index("--track") + 1] == "live"
    assert "--record" in calls[1] and "--record" not in calls[4]
    assert calls[2][2:] == ["code/app/publish_to_modelscope.py", "--slot", "early", "--date", str(day), "--no-alert"]
    assert calls[5][4] == "live"
    assert (snapshots / f"early_{day}.csv").is_file() and (snapshots / f"live_{day}.csv").is_file()
    assert (snapshots / f"early_{day}_scores.csv").is_file() and (snapshots / f"live_{day}_scores.csv").is_file()
    run_status = json.loads((snapshots / f"run_status_{day}.json").read_text(encoding="utf-8"))
    assert run_status["sales_date"] == str(day)
    assert "jobs" not in run_status
    assert run_status["early"]["status"] == "success" and run_status["early"]["pick_count"] == 1
    assert run_status["live"]["status"] == "success" and run_status["live"]["waves_done"] == 1


def test_results_only_sync_skips_espn_and_odds(monkeypatch):
    sync = importlib.import_module("ingest.sync_big5")
    calls = []

    class FakeConnection:
        def __enter__(self): return self
        def __exit__(self, *args): return False

    monkeypatch.setattr(sync, "load_keys", lambda: None)
    monkeypatch.setenv("FIVEDOLLAR_API_KEY", "test")
    monkeypatch.setattr(sync, "connect", FakeConnection)
    monkeypatch.setattr(sync, "ensure_source_raw", lambda conn: calls.append("ensure"))
    monkeypatch.setattr(sync, "sync_fivedollar", lambda conn, key: calls.append("results"))
    monkeypatch.setattr(sync, "sync_espn", lambda *args, **kwargs: pytest.fail("results-only 不得同步 ESPN"))
    monkeypatch.setattr(sync, "sync_fivedollar_odds", lambda *args, **kwargs: pytest.fail("results-only 不得同步赔率"))
    sync.main(results_only=True)
    assert calls == ["ensure", "results"]


def test_local_settle_slot_and_finished_pick_sidecar(monkeypatch, tmp_path):
    scheduler = importlib.import_module("app.local_auto_refresh")
    day = date(2026, 12, 4)
    snapshots = tmp_path / "snapshots"
    monkeypatch.setattr(scheduler, "SNAPSHOTS", snapshots)
    _write_csv(snapshots / f"early_{day}.csv", [{"kickoff_utc": "2026-12-04T14:00:00Z"}])
    assert scheduler._has_finished_picks(day, datetime(2026, 12, 4, 17, tzinfo=timezone.utc))
    assert not scheduler._has_finished_picks(day, datetime(2026, 12, 4, 16, 29, tzinfo=timezone.utc))

    calls = []
    monkeypatch.setattr(scheduler, "_run_light_settle", lambda: calls.append("settle"))
    monkeypatch.setattr(scheduler, "PICKS_DIR", tmp_path / "reports")
    monkeypatch.setenv("SKIP_MODELSCOPE_UPLOAD", "true")
    monkeypatch.setattr(scheduler, "run_command", lambda command, timeout: calls.append(command))
    scheduler.run_refresh("settle", day)
    assert calls[0] == "settle"
    assert calls[1][2:] == ["code/app/publish_to_modelscope.py", "--slot", "manual", "--date", str(day), "--no-alert", "--local-only"]


def test_early_refresh_runs_finished_pick_settlement_without_blocking_publish(monkeypatch, tmp_path, capsys):
    scheduler = importlib.import_module("app.local_auto_refresh")
    day = date(2026, 12, 4)
    snapshots = tmp_path / "snapshots"
    calls = []
    monkeypatch.setattr(scheduler, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(scheduler, "PICKS_DIR", tmp_path / "reports")
    monkeypatch.delenv("SKIP_MODELSCOPE_UPLOAD", raising=False)
    def run(command, timeout):
        calls.append(command)
        if "--csv-out" in command:
            _write_csv(Path(command[command.index("--csv-out") + 1]), [_source_row()])
    monkeypatch.setattr(scheduler, "run_command", run)
    monkeypatch.setattr(scheduler, "_has_finished_picks", lambda *args: True)
    def fail_settle():
        calls.append("settle")
        raise OSError("offline")
    monkeypatch.setattr(scheduler, "_run_light_settle", fail_settle)
    scheduler.run_refresh("early", day)
    assert "settle" in calls
    assert calls[-1][2] == "code/app/publish_to_modelscope.py"
    assert "赛后顺带结算失败" in capsys.readouterr().err


def test_scheduler_dry_run_reads_only(monkeypatch, tmp_path, capsys):
    scheduler = importlib.import_module("app.local_auto_refresh")
    db = tmp_path / "feed.sqlite3"
    _fixture_db(db, [("英超", "1", "2026-12-04T12:00:00+00:00", "A", "B")])
    original = db.read_bytes()
    monkeypatch.setattr(scheduler, "DEFAULT_DB", db)
    monkeypatch.setattr(scheduler, "run_command", lambda *args: pytest.fail("干跑不应启动子进程"))
    assert scheduler.main(["--dry-run", "--date", "2026-12-04"]) == 0
    assert "19:40" in capsys.readouterr().out
    assert db.read_bytes() == original


def test_scheduler_timeout_reports_once_and_keeps_next_job(monkeypatch, tmp_path):
    scheduler = importlib.import_module("app.local_auto_refresh")
    now = datetime.now(BJT)
    day = scheduler.sales_date(now)
    jobs = [{"job_key": f"{slot}:{day}", "slot": slot, "trigger": slot,
             "at": now - timedelta(minutes=1), "expires_at": now + timedelta(minutes=1)}
            for slot in ("early", "live")]
    monkeypatch.setattr(scheduler, "build_plan", lambda *args: jobs)
    monkeypatch.setattr(scheduler, "STATE_PATH", tmp_path / "state.json")
    monkeypatch.setattr(scheduler, "SNAPSHOTS", tmp_path / "snapshots")
    alarms, stages = [], []

    def run(command, timeout):
        stages.append(command)
        if len(stages) == 1:
            raise subprocess.TimeoutExpired(command, timeout)
        if "--csv-out" in command:
            out_csv = Path(command[command.index("--csv-out") + 1])
            future_ko = (now + timedelta(hours=3)).astimezone(timezone.utc).isoformat()
            _write_csv(out_csv, [_source_row(kickoff_utc=future_ko)])
            _write_csv(out_csv.with_name(f"{out_csv.stem}_scores.csv"), [_source_row(kickoff_utc=future_ko)])

    monkeypatch.setattr(scheduler, "run_command", run)
    monkeypatch.setattr(scheduler, "report_failure", alarms.append)
    scheduler.refresh_due(tmp_path / "unused.sqlite3", day, now=now)
    scheduler.refresh_due(tmp_path / "unused.sqlite3", day, now=now)
    assert len(alarms) == 1 and "TimeoutExpired" in alarms[0]
    assert len(stages) == 7 and stages[-1][4] == "early"


def test_failed_wave_retries_until_kickoff_and_success_is_skipped(monkeypatch, tmp_path):
    scheduler = importlib.import_module("app.local_auto_refresh")
    now = datetime.now(BJT)
    day = scheduler.sales_date(now)
    job = {"job_key": f"live:{day}:wave", "slot": "live", "trigger": "T-20",
           "at": now - timedelta(minutes=1), "expires_at": now + timedelta(minutes=10)}
    sibling = {**job, "job_key": f"live:{day}:sibling"}
    monkeypatch.setattr(scheduler, "build_plan", lambda *args: [job, sibling])
    monkeypatch.setattr(scheduler, "STATE_PATH", tmp_path / "state.json")
    calls, alarms = [], []

    def run(slot, target_day):
        calls.append(slot)
        if len(calls) == 1:
            raise RuntimeError("temporary")

    monkeypatch.setattr(scheduler, "run_refresh", run)
    monkeypatch.setattr(scheduler, "report_failure", alarms.append)
    scheduler.refresh_due(tmp_path / "unused.sqlite3", day, now=now)
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))["jobs"]
    assert state[job["job_key"]]["status"] == state[sibling["job_key"]]["status"] == "failed"
    scheduler.refresh_due(tmp_path / "unused.sqlite3", day, now=now)
    scheduler.refresh_due(tmp_path / "unused.sqlite3", day, now=now)
    assert calls == ["live", "live"] and len(alarms) == 1
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))["jobs"]
    assert state[job["job_key"]]["status"] == state[sibling["job_key"]]["status"] == "success"

    expired = {**job, "job_key": f"live-expired:{day}", "expires_at": now - timedelta(seconds=1)}
    monkeypatch.setattr(scheduler, "build_plan", lambda *args: [expired])
    scheduler.refresh_due(tmp_path / "unused.sqlite3", day, now=now)
    assert calls == ["live", "live"]


def test_alert_degrades_without_webhook_and_posts_when_configured(monkeypatch):
    publisher = _publisher()
    monkeypatch.delenv("FEISHU_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("WXPUSHER_APP_TOKEN", raising=False)
    monkeypatch.delenv("WXPUSHER_UIDS", raising=False)
    assert publisher.post_alert("x") is False
    seen = {}

    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return b'{"code": 0}'

    def fake_urlopen(request, timeout=0):
        seen["url"] = request.full_url
        seen["body"] = request.data
        return Response()

    monkeypatch.setenv("FEISHU_WEBHOOK_URL", "https://example.invalid/hook")
    monkeypatch.setattr(publisher, "urlopen", fake_urlopen)
    assert publisher.post_alert("测试告警") is True
    assert "测试告警" in seen["body"].decode("utf-8")

    monkeypatch.delenv("FEISHU_WEBHOOK_URL")
    monkeypatch.setenv("WXPUSHER_APP_TOKEN", "mock-wx-token")
    monkeypatch.setenv("WXPUSHER_UIDS", "UID_one, UID_two")
    monkeypatch.setattr(Response, "read", lambda self: b'{"code": 1000}')
    assert publisher.post_alert("测试告警") is True
    assert json.loads(seen["body"])["uids"] == ["UID_one", "UID_two"]


def test_publisher_dry_run_and_local_only(tmp_path, monkeypatch):
    publisher = _publisher()
    out = tmp_path / "latest_picks.json"
    monkeypatch.setattr(publisher, "LOCAL_OUT", out)
    monkeypatch.setattr(publisher, "PICKS_DIR", tmp_path / "missing")
    monkeypatch.setattr(publisher, "SNAPSHOTS", tmp_path / "snapshots")
    monkeypatch.delenv("MODELSCOPE_TOKEN", raising=False)
    monkeypatch.delenv("FEED_REPO_ID", raising=False)
    assert publisher.main(["--slot", "manual", "--dry-run", "--local-out", str(out), "--no-alert"]) == 0
    assert publisher.main(["--slot", "manual", "--local-only", "--local-out", str(out), "--no-alert"]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["schema_version"] == 1
    assert isinstance(result["daily_status"], dict)


def test_publisher_rejects_dry_run_with_studio_deploy_before_side_effects(monkeypatch):
    publisher = _publisher()
    monkeypatch.setattr(publisher, "load_env", lambda: pytest.fail("冲突参数必须在读取配置前拒绝"))
    monkeypatch.setattr(publisher, "deploy_studio", lambda *args: pytest.fail("干跑不得触发创空间部署"))
    with pytest.raises(SystemExit) as error:
        publisher.main(["--dry-run", "--deploy-studio"])
    assert error.value.code == 2


def test_web_studio_board_route_and_gradio_mount(monkeypatch):
    """验证 /board 返回看板页面，且 mount_studio_app 以全屏 iframe 挂载到根路径。"""
    from fastapi.testclient import TestClient

    web_app = importlib.import_module("web_studio.app")
    cache = web_app.FeedCache(reader=lambda: {"schema_version": 1, "picks": []})
    client = TestClient(web_app.create_app(cache=cache, include_root=False))
    resp = client.get("/board")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "赛事数据统计看板" in resp.text

    recorded = {}

    class FakeBlocks:
        def __enter__(self): return self
        def __exit__(self, *args): return False

    fake_gr = ModuleType("gradio")
    fake_gr.Blocks = FakeBlocks
    fake_gr.HTML = lambda content: recorded.setdefault("html", content)

    def fake_mount(app, blocks, path):
        recorded["path"] = path
        return app

    fake_gr.mount_gradio_app = fake_mount
    monkeypatch.setitem(sys.modules, "gradio", fake_gr)
    app = web_app.create_app(cache=cache, include_root=False)
    mounted = web_app.mount_studio_app(app)
    assert mounted is app
    assert recorded["path"] == "/"
    assert '<iframe src="/board"' in recorded["html"]


def test_live_anomaly_alerts_on_missing_scores_and_predicted_lineup(monkeypatch, tmp_path):
    scheduler = importlib.import_module("app.local_auto_refresh")
    sent: list[tuple[str, str]] = []
    monkeypatch.setattr(scheduler, "send_alert_email", lambda s, b: sent.append((s, b)) or True)
    day = date(2026, 12, 6)
    as_of = datetime(2026, 12, 7, 0, 41, tzinfo=BJT)
    ko_utc = "2026-12-06T17:00:00+00:00"
    wave_times = {"2040165079": datetime(2026, 12, 7, 0, 40, tzinfo=BJT)}
    early_csv = tmp_path / "early_2026-12-06.csv"
    early_csv.write_text(
        "match_id,kickoff_utc,league,matchup\n5Dollar-2040165079,2026-12-06T17:00:00+00:00,意甲,尤文图斯 vs 乌迪内斯\n",
        encoding="utf-8-sig",
    )

    scheduler._alert_live_anomalies(day, as_of, wave_times, early_csv, [], [])
    assert len(sent) == 1 and "缺临场打分" in sent[0][0] and "尤文图斯 vs 乌迪内斯" in sent[0][1]

    sent.clear()
    fresh_scores = [{
        "match_id": "5Dollar-2040165079", "kickoff_utc": ko_utc, "league": "意甲",
        "home_team": "尤文图斯", "away_team": "乌迪内斯",
        "lineup_fallback": "predicted_lineup_live_ok", "lineup_source": "快照#2008(预测首发(11/11)/预测首发(11/11))",
    }]
    scheduler._alert_live_anomalies(day, as_of, wave_times, early_csv, fresh_scores, [])
    assert len(sent) == 1 and "降级使用预测首发" in sent[0][0] and "快照#2008" in sent[0][1]
    assert "尚未下发" not in sent[0][1] and "抓取异常" not in sent[0][1]
    sent.clear()
    warning = "ESPN 意甲 9001 summary 失败(ReadTimeout) Juventus vs Udinese"
    scheduler._alert_live_anomalies(day, as_of, wave_times, early_csv, fresh_scores, [], (warning,))
    assert len(sent) == 1 and warning in sent[0][1] and "快照#2008" in sent[0][1]


def test_s2_swap_excludes_same_market_reversal_and_non_official_live(tmp_path, monkeypatch):
    """S2 同类换盘不得吞掉同盘反向告警，也不得让临场 0.5u 参考单撤回早盘正式单。"""
    publisher = _publisher()
    day = date(2026, 12, 4)
    snapshots = tmp_path / "snapshots"
    active_path = tmp_path / "active.json"
    active_path.write_text(json.dumps({"live_confirm_policy": "same_category_swap"}), encoding="utf-8")
    monkeypatch.setattr(publisher, "ACTIVE_PATH", active_path)

    # 场景 1（rev）：早盘推全场大小牌小 3.5，临场同盘反向推大 3.5 -> 必须保留 reversed 状态而非被同类换盘覆盖。
    # 场景 2（ref-live）：早盘推全场大小牌小 3.5 正式单，临场同类但为 0.5u 参考单 -> 不得触发换盘把早盘撤回。
    _write_csv(snapshots / f"early_{day}.csv", [
        _source_row(match_id="rev", matchup="反向主 vs 反向客", market="全场大小牌*", market_key="card_line",
                    side_tag="under", cur_line="3.5", decision_type="official_pick"),
        _source_row(match_id="ref-live", matchup="参考主 vs 参考客", market="全场大小牌*", market_key="card_line",
                    side_tag="under", cur_line="3.5", decision_type="official_pick"),
    ])
    _write_csv(snapshots / f"live_{day}.csv", [
        _source_row(match_id="rev", matchup="反向主 vs 反向客", market="全场大小牌*", market_key="card_line",
                    side_tag="over", cur_line="3.5", decision_type="official_pick"),
        _source_row(match_id="ref-live", matchup="参考主 vs 参考客", market="客队罚牌小", market_key="away_card_ft",
                    side_tag="under", cur_line="1.5", decision_type="reference_pick", stake_units="0.5"),
    ])

    feed = publisher.build_feed(
        "live",
        now=datetime(2026, 12, 4, 21, 45, tzinfo=BJT),
        snapshots=snapshots,
        picks_dir=tmp_path / "missing",
        target_day=day,
    )
    assert not any(p["track_status"] == "swapped" for p in feed["picks"])
    rev_early = next(p for p in feed["picks"] if p["matchup"] == "反向主 vs 反向客" and p["side"] == "小")
    assert rev_early["track_status"] == "reversed", f"同盘反向被误判为换盘：{rev_early}"
    ref_early = next(p for p in feed["picks"] if p["matchup"] == "参考主 vs 参考客" and p["market_dim"] == "card")
    assert ref_early["track_reason"] != "临场同类换盘", f"临场参考单误触发同类换盘：{ref_early}"
    assert not any(p["matchup"] == "参考主 vs 参考客" and p["double_confirmed"] for p in feed["picks"])


def test_s2_filters_reference_before_track_merge_and_normalizes_match_prefix(tmp_path, monkeypatch):
    publisher = _publisher()
    day = date(2026, 12, 6)
    snapshots = tmp_path / "snapshots"
    active_path = tmp_path / "active.json"
    active_path.write_text(json.dumps({"live_confirm_policy": "same_category_swap"}), encoding="utf-8")
    monkeypatch.setattr(publisher, "ACTIVE_PATH", active_path)
    _write_csv(snapshots / f"early_{day}.csv", [
        _source_row(match_id="5Dollar-123", matchup="反向主 vs 反向客", market_key="total_ft",
                    side_tag="under", decision_type="official_pick", stake_units="1.0"),
        _source_row(match_id="456", matchup="同向主 vs 同向客", market_key="total_ft",
                    side_tag="under", decision_type="official_pick", stake_units="1.0"),
    ])
    _write_csv(snapshots / f"live_{day}.csv", [
        _source_row(match_id="123", matchup="反向主 vs 反向客", market_key="total_ft",
                    side_tag="over", decision_type="reference_pick", stake_units="0.5"),
        _source_row(match_id="456", matchup="同向主 vs 同向客", market_key="total_ft",
                    side_tag="under", decision_type="reference_pick", stake_units="0.5"),
    ])

    feed = publisher.build_feed(
        "live", now=datetime(2026, 12, 7, 2, tzinfo=BJT), snapshots=snapshots,
        picks_dir=tmp_path / "missing", target_day=day,
    )
    assert len(feed["picks"]) == 2
    assert all(pick["sales_date"] == str(day) and pick["side"] == "小" for pick in feed["picks"])
    # 0.5u 参考单被过滤后绝不能触发 reversed 或 confirmed；已到临场波次且有临场证据未过正式线则应正常撤回。
    assert all(pick["track_status"] == "cancelled" and not pick["double_confirmed"] for pick in feed["picks"])


def test_s2_official_pick_dropped_at_live_becomes_cancelled_with_live_score(tmp_path, monkeypatch):
    """复现 2026-12-06 线上故障：正式早盘单在 T-20 临场落选必须标 cancelled 且保留真实临场分，绝不可锁回 early_only。"""
    publisher = _publisher()
    day = date(2026, 12, 6)
    snapshots = tmp_path / "snapshots"
    active_path = tmp_path / "active.json"
    active_path.write_text(json.dumps({"live_confirm_policy": "same_category_swap"}), encoding="utf-8")
    monkeypatch.setattr(publisher, "ACTIVE_PATH", active_path)

    _write_csv(snapshots / f"early_{day}.csv", [
        _source_row(match_id="5Dollar-2040165079", fixture_id="2040165079", kickoff_utc="2026-12-06T17:00:00+00:00",
                    matchup="尤文图斯 vs 乌迪内斯", market_key="card_line", market="全场大小牌",
                    side_tag="under", line="3.0", score="1.814", decision_type="official_pick", stake_units="1.0"),
        _source_row(match_id="5Dollar-2407181887", fixture_id="2407181887", kickoff_utc="2026-12-06T19:45:00+00:00",
                    matchup="AC米兰 vs 帕尔马", market_key="away_card_ft", market="全场客队牌数*",
                    side_tag="under", line="1.5", score="1.995", decision_type="official_pick", stake_units="1.0"),
    ])
    _write_csv(snapshots / f"live_{day}.csv", [
        _source_row(match_id="5Dollar-2407181887", fixture_id="2407181887", kickoff_utc="2026-12-06T19:45:00+00:00",
                    matchup="AC米兰 vs 帕尔马", market_key="away_card_ft", market="全场客队牌数*",
                    side_tag="under", line="1.5", score="1.846", decision_type="official_pick", stake_units="1.0"),
    ])
    _write_csv(snapshots / f"live_{day}_scores.csv", [
        {"match_id": "5Dollar-2040165079", "kickoff_utc": "2026-12-06T17:00:00+00:00",
         "market_key": "card_line", "side_tag": "under", "line": "3.0", "hk_odds": "0.86", "score": "1.12"},
        {"match_id": "5Dollar-2407181887", "kickoff_utc": "2026-12-06T19:45:00+00:00",
         "market_key": "away_card_ft", "side_tag": "under", "line": "1.5", "hk_odds": "0.85", "score": "1.846"},
    ])

    feed = publisher.build_feed(
        "live", now=datetime(2026, 12, 7, 8, 30, tzinfo=BJT), snapshots=snapshots,
        picks_dir=tmp_path / "missing", target_day=day,
    )
    by_match = {p["matchup"]: p for p in feed["picks"]}
    assert by_match["尤文图斯 vs 乌迪内斯"]["track_status"] == "cancelled"
    assert by_match["尤文图斯 vs 乌迪内斯"]["live_score"] == pytest.approx(1.12, abs=1e-3)
    assert by_match["尤文图斯 vs 乌迪内斯"]["double_confirmed"] is False
    assert by_match["AC米兰 vs 帕尔马"]["track_status"] == "confirmed"
    assert by_match["AC米兰 vs 帕尔马"]["double_confirmed"] is True


def test_wave_progress_does_not_shrink_after_matches_leave_upcoming(tmp_path, monkeypatch):
    """比赛开球离开 upcoming_fixtures 后，波次进度应保留全天快照真实波次数，不缩水为 1/1。"""
    publisher = _publisher()
    day = date(2026, 12, 6)
    snapshots = tmp_path / "snapshots"
    kos = [
        "2026-12-06T13:00:00+00:00",
        "2026-12-06T14:00:00+00:00",
        "2026-12-06T17:00:00+00:00",
        "2026-12-06T19:45:00+00:00",
        "2026-12-06T20:00:00+00:00",
    ]
    _write_csv(snapshots / f"early_{day}.csv", [
        _source_row(match_id="5Dollar-1", kickoff_utc=kos[0], matchup="A vs B"),
    ])
    _write_csv(snapshots / f"early_{day}_scores.csv", [
        {"match_id": f"5Dollar-{i}", "kickoff_utc": ko, "market_key": "card_line", "side_tag": "under", "line": "3.5", "score": "1.5"}
        for i, ko in enumerate(kos, 1)
    ])
    _write_csv(snapshots / f"live_{day}.csv", [
        _source_row(match_id="5Dollar-1", kickoff_utc=kos[0], matchup="A vs B"),
    ])
    _write_csv(snapshots / f"live_{day}_scores.csv", [
        {"match_id": f"5Dollar-{i}", "kickoff_utc": ko, "market_key": "card_line", "side_tag": "under", "line": "3.5", "score": "1.5"}
        for i, ko in enumerate(kos, 1)
    ])
    (snapshots / f"run_status_{day}.json").write_text(json.dumps({
        "sales_date": str(day),
        "early": {"status": "success", "at_bjt": "2026-12-06T19:51:00+08:00", "pick_count": 1},
        "live": {"status": "success", "at_bjt": "2026-12-07T03:40:00+08:00", "pick_count": 1, "waves_done": 1},
    }), encoding="utf-8")
    # 模拟赛后 upcoming_fixtures 仅剩 1 波（甚至 0 波）
    monkeypatch.setattr(publisher, "schedule_overview", lambda *a, **k: {
        "sales_date": str(day), "fixture_count": 1, "live_waves_total": 1, "live_waves_past": 1,
        "live_waves": [{"kickoff_bjt": "2026-12-07T04:00:00+08:00", "at_bjt": "2026-12-07T03:40:00+08:00"}],
    })

    feed = publisher.build_feed(
        "live", now=datetime(2026, 12, 7, 8, 30, tzinfo=BJT), snapshots=snapshots,
        picks_dir=tmp_path / "missing", target_day=day,
    )
    st = feed["daily_status"][str(day)]
    assert st["live_waves_total"] == 5
    assert st["live_waves_done"] == 5


def test_rescheduled_fixture_keeps_original_sale_day_past_recent_window(tmp_path, monkeypatch):
    publisher = _publisher()
    sale_day = date(2026, 12, 1)
    target_day = date(2026, 12, 7)
    snapshots = tmp_path / "snapshots"
    db_path = tmp_path / "fixtures.sqlite3"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE fixtures (fixture_id INTEGER PRIMARY KEY, kickoff_utc TEXT, status TEXT, home_goals INTEGER, away_goals INTEGER, home_corners INTEGER, away_corners INTEGER, home_yellows INTEGER, away_yellows INTEGER, home_reds INTEGER, away_reds INTEGER, raw_json TEXT)")
    conn.execute("INSERT INTO fixtures VALUES (123, '2026-12-10T14:00:00+00:00', 'postponed', NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, '{}')")
    conn.commit()
    conn.close()
    _write_csv(snapshots / f"early_{sale_day}.csv", [_source_row(
        match_id="123", fixture_id="123", kickoff_utc="2026-12-01T14:00:00+00:00",
        matchup="延期主 vs 延期客",
    )])

    feed = publisher.build_feed(
        "early", now=datetime(2026, 12, 7, 12, tzinfo=BJT), snapshots=snapshots,
        picks_dir=tmp_path / "missing", target_day=target_day, db_path=db_path,
    )
    pick = next(pick for pick in feed["picks"] if pick["matchup"] == "延期主 vs 延期客")
    assert pick["sales_date"] == str(sale_day)
    assert pick["kickoff_changed"] is True
    assert pick["kickoff_bjt"] == "2026-12-10T22:00:00+08:00"


def test_live_snapshot_merge_preserves_unscored_pre_kickoff_matches(tmp_path, monkeypatch):
    """临场多波次合并时，本波因抖动未重新打分的未开球已确认场次必须保留，不可凭空擦除。"""
    scheduler = importlib.import_module("app.local_auto_refresh")
    day = date(2026, 12, 6)
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    live_csv = snapshots / f"live_{day}.csv"
    live_scores = snapshots / f"live_{day}_scores.csv"
    ko_unscored = "2026-12-06T20:00:00+00:00"  # 尚未开球，本波未返回打分（模拟接口抖动）
    ko_dropped = "2026-12-06T19:45:00+00:00"   # 尚未开球，本波有打分但不再入选
    ko_fresh = "2026-12-06T20:15:00+00:00"     # 本波新入选
    _write_csv(live_csv, [
        {"match_id": "5Dollar-101", "kickoff_utc": ko_unscored, "market_key": "card_line", "decision_type": "official_pick", "stake_units": "1.0"},
        {"match_id": "5Dollar-102", "kickoff_utc": ko_dropped, "market_key": "card_line", "decision_type": "official_pick", "stake_units": "1.0"},
    ])
    _write_csv(live_scores, [
        {"match_id": "5Dollar-101", "kickoff_utc": ko_unscored, "market_key": "card_line", "score": "1.95"},
        {"match_id": "5Dollar-102", "kickoff_utc": ko_dropped, "market_key": "card_line", "score": "1.90"},
    ])

    def fake_run_command(cmd, timeout=0):
        # 模拟 predict_daily 仅返回 102（打分变低落选）和 103（新入选），101 因接口抖动完全缺失
        if "--csv-out" in cmd:
            staged = Path(cmd[cmd.index("--csv-out") + 1])
            _write_csv(staged, [
                {"match_id": "5Dollar-103", "kickoff_utc": ko_fresh, "market_key": "card_line", "decision_type": "official_pick", "stake_units": "1.0"},
            ])
            _write_csv(staged.with_name(f"{staged.stem}_scores.csv"), [
                {"match_id": "5Dollar-102", "kickoff_utc": ko_dropped, "market_key": "card_line", "score": "1.20"},
                {"match_id": "5Dollar-103", "kickoff_utc": ko_fresh, "market_key": "card_line", "score": "1.92"},
            ])

    monkeypatch.setattr(scheduler, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(scheduler, "PICKS_DIR", tmp_path / "picks")
    monkeypatch.setattr(scheduler, "run_command", fake_run_command)
    monkeypatch.setattr(scheduler, "live_wave_times", lambda *a, **k: {})
    monkeypatch.setattr(scheduler, "due_for_live", lambda *a, **k: True)
    monkeypatch.setattr(scheduler, "_has_finished_picks", lambda *a, **k: False)
    monkeypatch.setattr(scheduler, "_alert_live_anomalies", lambda *a, **k: None)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 7, 3, 25, tzinfo=tz or BJT)

    monkeypatch.setattr(scheduler, "datetime", FixedDatetime)
    scheduler.run_refresh("live", day)

    merged_ids = {r["match_id"] for r in scheduler.read_rows(live_csv)}
    assert "5Dollar-101" in merged_ids, "本波未打分的未开球已确认场次不应被擦除"
    assert "5Dollar-102" not in merged_ids, "本波已重打分且落选的场次应被覆盖移除"
    assert "5Dollar-103" in merged_ids, "本波新入选场次应正常写入"


def test_s2_dropped_main_corner_falls_back_to_corner_solo_monotonically(tmp_path, monkeypatch):
    """旧 S2 模式下，三类角球因分高(>=1.80)进主推但缺早盘被拦时应按 corner_solo 承接；非角球仍拦截。"""
    publisher = _publisher()
    monkeypatch.setattr(publisher, "_live_confirm_policy", lambda: "same_category_swap")
    day = date(2026, 12, 7)
    snapshots = tmp_path / "snapshots"
    _write_csv(snapshots / f"live_{day}.csv", [
        _source_row(
            match_id="901", fixture_id="901", kickoff_utc="2026-12-07T14:00:00+00:00",
            matchup="角球主 vs 角球客", market="全场大小角", market_key="corner_line",
            side="小", line="9.5", score="1.81", signal_track="main",
            decision_type="official_pick", stake_units="1.0",
        ),
        _source_row(
            match_id="902", fixture_id="902", kickoff_utc="2026-12-07T14:00:00+00:00",
            matchup="牌盘主 vs 牌盘客", market="全场大小牌", market_key="card_line",
            side="小", line="4.5", score="1.85", signal_track="main",
            decision_type="official_pick", stake_units="1.0",
        ),
    ])
    feed = publisher.build_feed(
        "live", now=datetime(2026, 12, 7, 21, 50, tzinfo=BJT), snapshots=snapshots,
        picks_dir=tmp_path / "missing", target_day=day, db_path=tmp_path / "missing.sqlite3",
    )
    assert any(p["matchup"] == "角球主 vs 角球客" and p["signal_track"] == "corner_solo" and p["track_status"] == "added" for p in feed["picks"])
    assert not any(p["matchup"] == "牌盘主 vs 牌盘客" for p in feed["picks"])


def test_live_vip_disabled_at_publish_for_all_live_statuses(tmp_path, monkeypatch):
    """V3.4 纯双确认 VIP 仅放行同场同盘同向且早盘>=1.90 的 confirmed 单；换盘/新晋及旧 prob_head 模式一律锁 1.0u。"""
    publisher = _publisher()
    monkeypatch.setattr(publisher, "_live_confirm_policy", lambda: "route_b_layered")
    day = date(2026, 12, 7)
    snapshots = tmp_path / "snapshots"
    # 911/912/913 分别覆盖双确认(early=1.95>=1.90)、换盘、新晋临场。
    _write_csv(snapshots / f"early_{day}.csv", [
        _source_row(
            match_id="911", fixture_id="911", kickoff_utc="2026-12-07T14:00:00+00:00",
            matchup="共识A vs 共识B", market="全场大小牌", market_key="card_line",
            side="小", line="4.5", score="1.95", decision_type="official_pick", stake_units="1.0",
        ),
        _source_row(
            match_id="912", fixture_id="912", kickoff_utc="2026-12-07T14:00:00+00:00",
            matchup="换盘A vs 换盘B", market="全场大小牌", market_key="card_line",
            side="小", line="4.5", score="1.88", decision_type="official_pick", stake_units="1.0",
        ),
    ])
    _write_csv(snapshots / f"live_{day}.csv", [
        _source_row(
            match_id="911", fixture_id="911", kickoff_utc="2026-12-07T14:00:00+00:00",
            matchup="共识A vs 共识B", market="全场大小牌", market_key="card_line",
            side="小", line="4.5", score="2.05", decision_type="official_pick",
            board_score="93.5", is_vip="True", stake_units="1.5",
        ),
        _source_row(
            match_id="912", fixture_id="912", kickoff_utc="2026-12-07T14:00:00+00:00",
            matchup="换盘A vs 换盘B", market="全场客队牌数*", market_key="away_card_ft",
            side="小", line="2.5", score="2.01", decision_type="official_pick",
            board_score="92.0", is_vip="True", stake_units="1.5",
        ),
        _source_row(
            match_id="913", fixture_id="913", kickoff_utc="2026-12-07T14:00:00+00:00",
            matchup="新晋A vs 新晋B", market="全场大小角", market_key="corner_line",
            side="小", line="10.5", score="1.96", decision_type="official_pick",
            board_score="94.2", is_vip="True", stake_units="1.5",
        ),
    ])
    # 1) V3.4 early_live_consensus：仅 911 双确认且早盘>=1.90 保留 VIP 1.5u；912 换盘与 913 新晋锁 1.0u
    feed_v34 = publisher.build_feed(
        "live", now=datetime(2026, 12, 7, 21, 50, tzinfo=BJT), snapshots=snapshots,
        picks_dir=tmp_path / "missing", target_day=day, db_path=tmp_path / "missing.sqlite3",
    )
    by_ms = {(p["matchup"], p["track_status"]): p for p in feed_v34["picks"]}
    p_conf = by_ms[("共识A vs 共识B", "confirmed")]
    assert p_conf["is_vip"] is True and p_conf["stake_units"] == 1.5
    p_swap = by_ms[("换盘A vs 换盘B", "swapped")]
    assert p_swap["is_vip"] is False and p_swap["board_score"] == 89.0 and p_swap["stake_units"] == 1.0
    assert ("换盘A vs 换盘B", "cancelled") in by_ms
    p_new = by_ms[("新晋A vs 新晋B", "added")]
    assert p_new["is_vip"] is False and p_new["board_score"] == 89.0 and p_new["stake_units"] == 1.0

    # 2) 旧 prob_head 模式（LIVE_VIP_STAKING_ENABLED=False）：所有临场状态一律锁 1.0u / 89 分上限
    monkeypatch.setattr(publisher, "_vip_policy_and_min", lambda: ("prob_head", 1.90))
    feed = publisher.build_feed(
        "live", now=datetime(2026, 12, 7, 21, 50, tzinfo=BJT), snapshots=snapshots,
        picks_dir=tmp_path / "missing", target_day=day, db_path=tmp_path / "missing.sqlite3",
    )
    by_match_status = {(p["matchup"], p["track_status"]): p for p in feed["picks"]}
    p_conf_old = by_match_status[("共识A vs 共识B", "confirmed")]
    assert p_conf_old["is_vip"] is False and p_conf_old["board_score"] == 89.0 and p_conf_old["stake_units"] == 1.0
    p_swap_old = by_match_status[("换盘A vs 换盘B", "swapped")]
    assert p_swap_old["is_vip"] is False and p_swap_old["board_score"] == 89.0 and p_swap_old["stake_units"] == 1.0
    p_new_old = by_match_status[("新晋A vs 新晋B", "added")]
    assert p_new_old["is_vip"] is False and p_new_old["board_score"] == 89.0 and p_new_old["stake_units"] == 1.0


def test_live_vip_disabled_overrides_corner_boost_and_strips_internal_flag(tmp_path, monkeypatch):
    """已关闭临场重点时，跨庄角球加权也不能恢复徽章、加注或 90+。"""
    publisher = _publisher()
    monkeypatch.setattr(publisher, "_live_confirm_policy", lambda: "route_b_layered")
    day = date(2026, 12, 8)
    snapshots = tmp_path / "snapshots"
    _write_csv(snapshots / f"early_{day}.csv", [
        _source_row(
            match_id="920", fixture_id="920", kickoff_utc="2026-12-08T19:00:00+00:00",
            matchup="早盘A vs 早盘B", market="全场大小角", market_key="corner_line",
            side="小", line="10.5", score="1.90", decision_type="official_pick",
            board_score="91.0", is_vip="True", ext_vip_boost="True", stake_units="1.5",
        ),
    ])
    _write_csv(snapshots / f"live_{day}.csv", [
        _source_row(
            match_id="921", fixture_id="921", kickoff_utc="2026-12-08T14:00:00+00:00",
            matchup="跨庄角A vs 跨庄角B", market="全场大小角", market_key="corner_line",
            side="小", line="10.5", score="1.92", decision_type="official_pick",
            board_score="90.0", is_vip="True", ext_vip_boost="True", stake_units="1.5",
        ),
        _source_row(
            match_id="922", fixture_id="922", kickoff_utc="2026-12-08T14:00:00+00:00",
            matchup="普通新A vs 普通新B", market="全场大小角", market_key="corner_line",
            side="大", line="9.5", score="1.95", decision_type="official_pick",
            board_score="93.0", is_vip="True", ext_vip_boost="False", stake_units="1.5",
        ),
    ])
    feed = publisher.build_feed(
        "live", now=datetime(2026, 12, 8, 21, 50, tzinfo=BJT), snapshots=snapshots,
        picks_dir=tmp_path / "missing", target_day=day, db_path=tmp_path / "missing.sqlite3",
    )
    by_match = {p["matchup"]: p for p in feed["picks"]}
    p_boost = by_match["跨庄角A vs 跨庄角B"]
    assert p_boost["track_status"] == "added"
    assert p_boost["is_vip"] is False and p_boost["board_score"] == 89.0 and p_boost["stake_units"] == 1.0
    assert "_ext_vip_boost" not in p_boost and "ext_vip_boost" not in p_boost

    p_plain = by_match["普通新A vs 普通新B"]
    assert p_plain["track_status"] == "added"
    assert p_plain["is_vip"] is False and p_plain["board_score"] == 89.0 and p_plain["stake_units"] == 1.0
    assert "_ext_vip_boost" not in p_plain

    p_early = by_match["早盘A vs 早盘B"]
    assert p_early["track_status"] == "early_only"
    assert p_early["is_vip"] is False and p_early["board_score"] is None
    assert "_ext_vip_boost" not in p_early


def test_studio_html_has_no_sensitive_words_or_corner_solo_section():
    """魔搭前端严禁出现敏感营销词或多余独立角球区块，统一采用百分制动态评分与淡金重点高亮。"""
    html = (Path(__file__).resolve().parents[1] / "web_studio" / "index.html").read_text(encoding="utf-8")
    for forbidden in ("⭐ VIP", "今日主推", "临场角球", "扫描角球", "1.5u", "早盘原始模型分", "cornerSection", "临场反向 · 暂不关注"):
        assert forbidden not in html, f"前端仍残留敏感或废弃元素: {forbidden}"
    for required in ("临场多维", "★ 重点", "待复核", "当日暂无已撤回信号", "rgba(254,243,199,.38)", "function rawToPct"):
        assert required in html, f"前端缺少新版极简元素: {required}"

def test_zc_preview_and_full_history(tmp_path):
    db = tmp_path / "lot.sqlite3"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE zc_onsale_issues (draw_num TEXT, sale_end_time TEXT)")
        conn.execute("INSERT INTO zc_onsale_issues VALUES ('99999','2099-12-12 22:05:00')")
    for i in range(17):
        doc = dict(draw_num=str(26000+i), status="recommended", rj9_recommended=True,
                   sfc14_reason="missing_data", matches=[dict(fixture_id="101")], settlement=dict(all_finished=True, official=i!=16))
        (tmp_path / f"zc_issue_{26000+i}.json").write_text(json.dumps(doc), encoding="utf8")
    feed = _publisher()._load_addons_feed(tmp_path, date(2026,12,12), db)
    zc = feed["zc_lottery"]
    assert zc["next_preview"]["eta_bjt"] == "2099-12-12T19:05+08:00"
    assert len(zc["issues"]) == 17 and "matches" not in zc["issues"][3]
    assert zc["issues"][0]["sfc14_reason"] == "missing_data"
    assert "fixture_id" not in zc["issues"][0]["matches"][0]
    assert feed["addons_recap"]["zc_lottery"]["rj9_settled"] == 16


def test_zc_preview_never_repeats_any_issued_draw_property(tmp_path):
    """属性测试：对任意已出票集合 I 与在售集合 S，传足下期预告只能落入 S - I。"""
    onsale_all = [("26190", "2099-12-10 22:00:00"), ("26191", "2099-12-12 22:00:00"), ("26192", "2099-12-14 22:00:00")]
    issued_cases = [
        set(),
        {"26190"},
        {"26190", "26191"},
        {"26190", "26191", "26192"},
        {"26191"},
    ]
    for case_idx, issued in enumerate(issued_cases):
        case_dir = tmp_path / f"case_{case_idx}"
        case_dir.mkdir()
        db = case_dir / "lot.sqlite3"
        with sqlite3.connect(db) as conn:
            conn.execute("CREATE TABLE zc_onsale_issues (draw_num TEXT, sale_end_time TEXT)")
            conn.executemany("INSERT INTO zc_onsale_issues VALUES (?, ?)", onsale_all)
        for draw in issued:
            doc = dict(draw_num=draw, status="recommended", rj9_recommended=True, matches=[], settlement=dict(all_finished=False))
            (case_dir / f"zc_issue_{draw}.json").write_text(json.dumps(doc), encoding="utf8")
        feed = _publisher()._load_addons_feed(case_dir, date(2026, 12, 12), db)
        preview = feed["zc_lottery"]["next_preview"]
        remaining = {d for d, _ in onsale_all} - issued
        if not remaining:
            assert preview is None
        else:
            assert preview is not None
            assert preview["draw_num"] in remaining
            assert preview["draw_num"] not in issued


def test_quarter_line_settlement_equals_mean_of_adjacent_half_lines_property():
    """属性测试：任意四分之一盘口盈亏单位恒等于相邻两条半注盘口盈亏单位的均值。"""
    from core.settlement import SCORE_UNIT, settle

    for base_half in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5):
        for offset in (-0.25, 0.25):
            q_line = base_half + offset
            lo_line, hi_line = q_line - 0.25, q_line + 0.25
            for side in ("over", "under"):
                for actual in range(0, 9):
                    u_q = SCORE_UNIT[settle(actual, q_line, side)]
                    u_lo = SCORE_UNIT[settle(actual, lo_line, side)]
                    u_hi = SCORE_UNIT[settle(actual, hi_line, side)]
                    assert abs(u_q - 0.5 * (u_lo + u_hi)) < 1e-12


@pytest.mark.parametrize("hour,minute,allowed", [(19, 2, True), (19, 15, False)])
def test_early_recovery_uses_only_frozen_input_before_cutoff(tmp_path, monkeypatch, hour, minute, allowed):
    scheduler = importlib.import_module("app.local_auto_refresh")
    day = date(2026, 12, 12)
    stamp = datetime(2026, 12, day.day, hour, minute, tzinfo=BJT)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return stamp.astimezone(tz or BJT)

    snapshots, picks = tmp_path / "snapshots", tmp_path / "picks"
    snapshots.mkdir()
    picks.mkdir()
    db = tmp_path / "main.sqlite3"
    db.touch()
    anchor = datetime.combine(day, datetime.min.time(), BJT).replace(hour=18, minute=55)
    scheduler.state_write(snapshots / "audit" / "presnap.json", {
        "anchor": anchor.isoformat(), "finished": anchor.replace(minute=56).isoformat(),
    })
    calls = []

    def run(command, timeout):
        calls.append(command)
        assert "sync_presnap.py" not in command, "过 19:00 不得重新采集"
        if "--csv-out" in command:
            assert "--as-of-utc" in command and "--fetch-oddspapi" not in command
            staged = Path(command[command.index("--csv-out") + 1])
            _write_csv(staged, [_source_row()])

    monkeypatch.setattr(scheduler, "datetime", FixedDatetime)
    monkeypatch.setattr(scheduler, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(scheduler, "PICKS_DIR", picks)
    monkeypatch.setattr(scheduler, "DEFAULT_DB", db)
    monkeypatch.setattr(scheduler, "run_command", run)
    monkeypatch.setattr(scheduler, "_check_write_access", lambda *_: None)
    monkeypatch.setattr(scheduler, "_has_finished_picks", lambda *a: False)
    monkeypatch.setattr(scheduler, "_run_early_addons_best_effort", lambda *_: True)
    monkeypatch.setenv("CLOUD_MANAGES_FAILURE_ALERT", "1")
    if allowed:
        scheduler.run_refresh("early", day)
        assert any("--csv-out" in cmd for cmd in calls)
    else:
        with pytest.raises(RuntimeError, match="采集赛前快照失败"):
            scheduler.run_refresh("early", day)
        assert not any("predict_daily" in cmd or "sync_presnap.py" in cmd for cmd in calls)


def test_early_addons_publish_retry_reuses_computed_files_only(tmp_path, monkeypatch):
    scheduler = importlib.import_module("app.local_auto_refresh")
    day = date(2026, 12, 12)
    snapshots, picks = tmp_path / "snapshots", tmp_path / "picks"
    snapshots.mkdir()
    picks.mkdir()
    db = tmp_path / "main.sqlite3"
    db.touch()
    scheduler.state_write(snapshots / f"run_status_{day}.json", {
        "sales_date": str(day), "early": {"status": "success", "pick_count": 1},
    })
    scheduler.state_write(snapshots / f"addons_status_{day}.json", {"status": "failed", "attempts": 1})
    calls = []

    def run(command, timeout):
        calls.append(command)
        if any("predict_addons" in part for part in command):
            (snapshots / f"ww_win_dd_{day}.json").write_text("{}", encoding="utf-8")
            (snapshots / f"jc_parlay_{day}.json").write_text("{}", encoding="utf-8")
            return
        if any("publish_to_modelscope.py" in part for part in command) and len(
                [c for c in calls if any("publish_to_modelscope.py" in part for part in c)]) == 1:
            raise RuntimeError("第一次扩展发布失败")

    monkeypatch.setattr(scheduler, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(scheduler, "PICKS_DIR", picks)
    monkeypatch.setattr(scheduler, "DEFAULT_DB", db)
    monkeypatch.setattr(scheduler, "run_command", run)
    monkeypatch.setattr(scheduler, "_check_write_access", lambda *_: None)
    monkeypatch.setattr(scheduler, "send_alert_email", lambda *a: None)
    monkeypatch.setenv("CLOUD_RUN_ADDONS", "1")
    monkeypatch.setenv("CLOUD_MANAGES_FAILURE_ALERT", "1")
    monkeypatch.setenv("SKIP_MODELSCOPE_UPLOAD", "1")

    with pytest.raises(RuntimeError, match="扩展恢复发布失败"):
        scheduler.run_refresh("early", day)
    assert scheduler.state_read(snapshots / f"run_status_{day}.json")["early"]["status"] == "success"
    assert scheduler.state_read(snapshots / f"addons_status_{day}.json")["status"] == "pending_publish"
    scheduler.run_refresh("early", day)
    assert sum(any("predict_addons" in part for part in c) for c in calls) == 1
    assert not any(any("predict_daily" in part or "sync_presnap.py" in part for part in c) for c in calls)
    assert scheduler.state_read(snapshots / f"addons_status_{day}.json")["status"] == "ok"


def test_early_addons_missing_jc_data_still_publishes_ww_once(tmp_path, monkeypatch):
    scheduler = importlib.import_module("app.local_auto_refresh")
    day = date(2026, 12, 12)
    snapshots, picks = tmp_path / "snapshots", tmp_path / "picks"
    snapshots.mkdir()
    picks.mkdir()
    db = tmp_path / "main.sqlite3"
    db.touch()
    scheduler.state_write(snapshots / f"run_status_{day}.json", {"early": {"status": "success"}})
    scheduler.state_write(snapshots / f"addons_status_{day}.json", {"status": "failed", "attempts": 1})
    calls = []

    def run(command, timeout):
        calls.append(command)
        if any("predict_addons" in part for part in command):
            (snapshots / f"ww_win_dd_{day}.json").write_text("{}", encoding="utf-8")
            (snapshots / f"jc_parlay_{day}.json").write_text(json.dumps({"status": "missing_data"}), encoding="utf-8")

    monkeypatch.setattr(scheduler, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(scheduler, "PICKS_DIR", picks)
    monkeypatch.setattr(scheduler, "DEFAULT_DB", db)
    monkeypatch.setattr(scheduler, "_check_write_access", lambda *_: None)
    monkeypatch.setattr(scheduler, "run_command", run)
    monkeypatch.setattr(scheduler, "send_alert_email", lambda *a: None)
    monkeypatch.setenv("CLOUD_RUN_ADDONS", "1")
    monkeypatch.setenv("SKIP_MODELSCOPE_UPLOAD", "1")
    scheduler.run_refresh("early", day)
    marker = scheduler.state_read(snapshots / f"addons_status_{day}.json")
    assert marker["status"] == "ok" and marker["data_status"] == "missing_data"
    assert sum(any("predict_addons" in part for part in c) for c in calls) == 1
    assert sum(any("publish_to_modelscope.py" in part for part in c) for c in calls) == 1


def test_early_write_permission_fails_before_any_collection(tmp_path, monkeypatch):
    scheduler = importlib.import_module("app.local_auto_refresh")
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    calls = []
    monkeypatch.setattr(scheduler, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(scheduler, "run_command", lambda *a, **k: calls.append(a))
    monkeypatch.setattr(scheduler.os, "access", lambda *_: False)
    with pytest.raises(RuntimeError, match="PermissionError"):
        scheduler.run_refresh("early", date(2026, 12, 12))
    assert calls == []


def test_addon_recovery_permission_failure_preserves_early_success(tmp_path, monkeypatch):
    scheduler = importlib.import_module("app.local_auto_refresh")
    day = date(2026, 12, 12)
    snapshots, picks = tmp_path / "snapshots", tmp_path / "picks"
    snapshots.mkdir()
    picks.mkdir()
    db = tmp_path / "main.sqlite3"
    db.touch()
    run_status = snapshots / f"run_status_{day}.json"
    scheduler.state_write(run_status, {"early": {"status": "success", "pick_count": 1}})
    scheduler.state_write(snapshots / f"addons_status_{day}.json", {"status": "failed", "attempts": 1})
    monkeypatch.setattr(scheduler, "SNAPSHOTS", snapshots)
    monkeypatch.setattr(scheduler, "PICKS_DIR", picks)
    monkeypatch.setattr(scheduler, "DEFAULT_DB", db)
    monkeypatch.setattr(scheduler, "_check_write_access", lambda *_: (_ for _ in ()).throw(PermissionError("不可写")))
    monkeypatch.setattr(scheduler, "run_command", lambda *a, **k: pytest.fail("权限检查前不得启动子进程"))

    with pytest.raises(RuntimeError, match="PermissionError"):
        scheduler.run_refresh("early", day)
    assert scheduler.state_read(run_status)["early"]["status"] == "success"


def test_final_live_wave_finished_before_t15_marks_review_done(tmp_path, monkeypatch):
    """T-20 尾波在 T-15 之前完成全部场次复核时，看板立即切为今日复核已完成，不假挂复核中。"""
    publisher = _publisher()
    day = date(2026, 12, 15)
    snapshots = tmp_path / "snapshots"
    db_path = tmp_path / "fixtures.sqlite3"
    db_path.touch()
    # 04:00 尾波含 2 场，03:40 触发并于 03:42:25 发布完毕（早于 03:45 的 T-15 展示点）
    ko_utc = "2026-12-15T20:00:00+00:00"  # 2026-12-16 04:00 BJT
    ko_bjt = "2026-12-16T04:00:00+08:00"
    now = datetime(2026, 12, 16, 3, 42, 25, tzinfo=BJT)
    wave = {"kickoff_bjt": ko_bjt, "at_bjt": "2026-12-16T03:40:00+08:00", "fixture_count": 2, "leagues": ["英超", "西甲"]}
    monkeypatch.setattr(publisher, "schedule_overview", lambda path, sale_day, **kw: {
        "fixture_count": 2 if sale_day == day else 0,
        "live_waves": [wave] if sale_day == day else [],
    })
    _write_csv(snapshots / f"early_{day}_scores.csv", [
        {"match_id": "5Dollar-1001", "kickoff_utc": ko_utc},
        {"match_id": "5Dollar-1002", "kickoff_utc": ko_utc},
    ])
    # 先只写 1 场已复核：仍应保持 in_progress，防止半波误判完成
    _write_csv(snapshots / f"live_{day}_scores.csv", [
        {"match_id": "5Dollar-1001", "kickoff_utc": ko_utc},
    ])
    _write_csv(snapshots / f"live_{day}.csv", [
        _source_row(match_id="5Dollar-1001", kickoff_utc=ko_utc, score="1.95", decision_type="official_pick"),
    ])
    partial = publisher.build_feed(
        "live", now=now, picks_dir=tmp_path / "missing", snapshots=snapshots,
        target_day=day, db_path=db_path,
    )
    assert partial["daily_status"][day.isoformat()]["live_review_state"] == "in_progress"
    assert partial["corner_pending_count"] == 2

    # 2 场全部进入 live_scores 后：即使 now < ko - 15min，也应立刻标记 done
    _write_csv(snapshots / f"live_{day}_scores.csv", [
        {"match_id": "5Dollar-1001", "kickoff_utc": ko_utc},
        {"match_id": "5Dollar-1002", "kickoff_utc": ko_utc},
    ])
    done = publisher.build_feed(
        "live", now=now, picks_dir=tmp_path / "missing", snapshots=snapshots,
        target_day=day, db_path=db_path,
    )
    assert done["daily_status"][day.isoformat()]["live_review_state"] == "done"
    assert done["corner_pending_count"] == 0
    assert done["next_refresh"]["label"] == "今日复核已完成"


def test_suppressed_2026_12_14_picks_omitted_from_board_and_history(tmp_path):
    """2026-12-14 恢复早临双确认的尤文单展示，仅维持西班牙人单下架且不计入历史战绩。"""
    publisher = _publisher()
    day = date(2026, 12, 14)
    snapshots = tmp_path / "snapshots"
    _write_csv(snapshots / f"early_{day}.csv", [
        _source_row(
            match_id="5Dollar-1165840335", fixture_id="1165840335",
            kickoff_utc="2026-12-14T19:45:00+00:00", matchup="尤文图斯 vs 蒙扎",
            market="全场大小牌", market_key="card_line", side="小", line="3.0",
            score="2.561", decision_type="official_pick",
        ),
    ])
    _write_csv(snapshots / f"live_{day}.csv", [
        _source_row(
            match_id="5Dollar-1165840335", fixture_id="1165840335",
            kickoff_utc="2026-12-14T19:45:00+00:00", matchup="尤文图斯 vs 蒙扎",
            market="全场大小牌", market_key="card_line", side="小", line="3.0",
            score="2.228", decision_type="official_pick",
            is_vip="True", stake_units="1.5",
        ),
        _source_row(
            match_id="5Dollar-919144402", fixture_id="919144402",
            kickoff_utc="2026-12-14T20:00:00+00:00", matchup="西班牙人 vs 塞尔塔",
            market="全场客队角球*", market_key="away_corner_ft", side="小", line="4.0",
            score="1.936", decision_type="official_pick",
        ),
    ])
    feed = publisher.build_feed(
        "live", now=datetime(2026, 12, 15, 4, 50, tzinfo=BJT),
        picks_dir=tmp_path / "missing", snapshots=snapshots,
        target_day=day, db_path=tmp_path / "missing.sqlite3",
    )
    picks_14 = [p for p in feed["picks"] if p["sales_date"] == "2026-12-14"]
    assert len(picks_14) == 1
    assert picks_14[0]["matchup"] == "尤文图斯 vs 蒙扎"
    assert picks_14[0]["is_vip"] is True
    assert picks_14[0]["stake_units"] == 1.5
    assert feed["daily_status"]["2026-12-14"]["early_pick_count"] == 1
    assert feed["addons_recap"]["football_settled"] == []



def test_mobile_navigation_stays_visible():
    from pathlib import Path

    html = (Path(__file__).resolve().parents[1] / "web_studio/index.html").read_text(encoding="utf8")
    assert "nav-hidden" not in html
    assert "position:fixed;left:0;right:0;bottom:0" in html
    assert 'after(document.querySelector(".mobile-nav"))' in html
    assert "待补赛程" in html and "开球后 150 分钟首查" in html

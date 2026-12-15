"""P0 三组黄金回归夹具（只读调用现役生产函数，不改生产代码）。

覆盖：
1. bf52463 临场从 snapshots/refresh_xxx/ 临时子目录向上探测 early_DAY.csv 并归一化 5Dollar- 前缀 ID 命中双确认；
2. bf52463 已完整复核的尾波不误挂“复核中”，且被显式撤回/下架的单子不计入公开战绩统计；
3. V3.4 现役临场策略 A/A 边界：客队角球* >= 1.55 仅作空场补漏（0 抢占 >= 1.82 原单、不放宽半场主队角球*），
   以及早临纯双确认 1.5u 仅作用于同场同盘同向且不污染原始 unit 统计。
"""
from __future__ import annotations

import csv
from datetime import date, datetime, timedelta, timezone
import importlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.picks_common import split_daily_tiers
from model.pipelines import predict_daily
from scripts import eval_benchmark

BJT = timezone(timedelta(hours=8))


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
        "match_id": "5Dollar-1001",
        "market_key": "total_ft",
        "league": "英超",
        "home_team": "主队",
        "away_team": "客队",
        "kickoff_utc": "2026-12-15T20:00:00+00:00",
        "market": "全场进球",
        "side_tag": "over",
        "cur_line": "2.5",
        "hk_odds": "0.85",
        "signal_tier": "常规精选",
        "stake_units": "1.0",
        "decision_type": "official_pick",
    }
    row.update(overrides)
    return row


def test_golden_fixture_1_bf52463_tempdir_parent_early_and_5dollar_prefix(tmp_path: Path) -> None:
    """夹具 1：临场从 snapshots/refresh_xxx/ 向上探测 early_DAY.csv 并归一化 5Dollar- 前缀 ID 命中早临双确认。"""
    snapshots = tmp_path / "snapshots"
    refresh_dir = snapshots / "refresh_p0_bf52463"
    refresh_dir.mkdir(parents=True)
    day = date(2026, 12, 14)

    early_csv = snapshots / f"early_{day.isoformat()}.csv"
    pd.DataFrame(
        [
            {
                "match_id": "5Dollar-1165840335",
                "market": "全场大小牌",
                "market_key": "card_line",
                "side_tag": "under",
                "option": "全场大小牌小 3",
                "score": 2.561,
                "stake_units": 1.0,
                "decision_type": "official_pick",
                "price_origin": "observed",
            }
        ]
    ).to_csv(early_csv, index=False, encoding="utf-8-sig")

    live_frame = pd.DataFrame(
        [
            # 带 5Dollar- 前缀与不带前缀的同场同盘同向都应命中双确认
            {
                "match_id": "5Dollar-1165840335",
                "market": "全场大小牌",
                "market_key": "card_line",
                "side_tag": "under",
                "option": "全场大小牌小 3",
                "score": 2.228,
                "stake_units": 1.0,
            },
            {
                "match_id": "1165840335",
                "market": "全场大小牌",
                "market_key": "card_line",
                "side_tag": "under",
                "option": "全场大小牌小 3",
                "score": 2.050,
                "stake_units": 1.0,
            },
        ]
    )
    active = {
        "vip_policy": "early_live_consensus",
        "vip_consensus_early_min": 1.90,
        "vip_stake_units": 1.5,
        "early_drop_derived_corner": True,
    }
    predict_daily._apply_board_fields(
        (live_frame,),
        db_path=tmp_path / "unused.sqlite3",
        active=active,
        track_name="live",
        as_of=datetime(2026, 12, 14, 19, 40, tzinfo=timezone.utc),
        target_day=day,
        csv_out=refresh_dir / f"live_{day.isoformat()}.csv",
    )
    assert live_frame["is_vip"].tolist() == [True, True]
    assert live_frame["stake_units"].tolist() == pytest.approx([1.5, 1.5])


def test_golden_fixture_2_bf52463_final_wave_done_and_suppressed_excluded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """夹具 2：已完整复核尾波不误挂“复核中”，且被显式撤回/下架单子不计入公开展示与战绩统计。"""
    publisher = importlib.import_module("app.publish_to_modelscope")

    # Part A: 尾波全部场次进入 live_scores 后，即使早于 T-15 也立刻切为 done
    day_wave = date(2026, 12, 15)
    snaps_wave = tmp_path / "wave_snaps"
    db_wave = tmp_path / "wave.sqlite3"
    db_wave.touch()
    ko_utc = "2026-12-15T20:00:00+00:00"
    ko_bjt = "2026-12-16T04:00:00+08:00"
    now_before_t15 = datetime(2026, 12, 16, 3, 42, 0, tzinfo=BJT)
    wave = {"kickoff_bjt": ko_bjt, "at_bjt": "2026-12-16T03:40:00+08:00", "fixture_count": 2, "leagues": ["英超", "西甲"]}
    monkeypatch.setattr(
        publisher,
        "schedule_overview",
        lambda path, sale_day, **kw: {
            "fixture_count": 2 if sale_day == day_wave else 0,
            "live_waves": [wave] if sale_day == day_wave else [],
        },
    )
    _write_csv(
        snaps_wave / f"early_{day_wave}_scores.csv",
        [{"match_id": "5Dollar-2001", "kickoff_utc": ko_utc}, {"match_id": "5Dollar-2002", "kickoff_utc": ko_utc}],
    )
    _write_csv(
        snaps_wave / f"live_{day_wave}_scores.csv",
        [{"match_id": "5Dollar-2001", "kickoff_utc": ko_utc}, {"match_id": "5Dollar-2002", "kickoff_utc": ko_utc}],
    )
    _write_csv(
        snaps_wave / f"live_{day_wave}.csv",
        [_source_row(match_id="5Dollar-2001", kickoff_utc=ko_utc, score="1.95")],
    )
    feed_done = publisher.build_feed(
        "live",
        now=now_before_t15,
        picks_dir=tmp_path / "missing",
        snapshots=snaps_wave,
        target_day=day_wave,
        db_path=db_wave,
    )
    assert feed_done["daily_status"][day_wave.isoformat()]["live_review_state"] == "done"
    assert feed_done["corner_pending_count"] == 0
    assert feed_done["next_refresh"]["label"] == "今日复核已完成"

    # Part B: 被显式撤回/下架的单子（2026-12-14 5Dollar-919144402）既不展示也不计入战绩
    day_sup = date(2026, 12, 14)
    snaps_sup = tmp_path / "sup_snaps"
    _write_csv(
        snaps_sup / f"early_{day_sup}.csv",
        [
            _source_row(
                match_id="5Dollar-1165840335",
                fixture_id="1165840335",
                kickoff_utc="2026-12-14T19:45:00+00:00",
                matchup="尤文图斯 vs 蒙扎",
                market="全场大小牌",
                market_key="card_line",
                side="小",
                line="3.0",
                score="2.561",
            )
        ],
    )
    _write_csv(
        snaps_sup / f"live_{day_sup}.csv",
        [
            _source_row(
                match_id="5Dollar-1165840335",
                fixture_id="1165840335",
                kickoff_utc="2026-12-14T19:45:00+00:00",
                matchup="尤文图斯 vs 蒙扎",
                market="全场大小牌",
                market_key="card_line",
                side="小",
                line="3.0",
                score="2.228",
                is_vip="True",
                stake_units="1.5",
            ),
            _source_row(
                match_id="5Dollar-919144402",
                fixture_id="919144402",
                kickoff_utc="2026-12-14T20:00:00+00:00",
                matchup="西班牙人 vs 塞尔塔",
                market="全场客队角球*",
                market_key="away_corner_ft",
                side="小",
                line="4.0",
                score="1.936",
            ),
        ],
    )
    feed_sup = publisher.build_feed(
        "live",
        now=datetime(2026, 12, 15, 4, 50, tzinfo=BJT),
        picks_dir=tmp_path / "missing",
        snapshots=snaps_sup,
        target_day=day_sup,
        db_path=tmp_path / "missing.sqlite3",
    )
    picks_14 = [p for p in feed_sup["picks"] if p["sales_date"] == "2026-12-14"]
    assert len(picks_14) == 1
    assert picks_14[0]["matchup"] == "尤文图斯 vs 蒙扎"
    assert feed_sup["addons_recap"]["football_settled"] == []


def test_golden_fixture_3_v34_live_away_corner_fill_and_vip_unit_isolation(tmp_path: Path) -> None:
    """夹具 3：验证客角 >= 1.55 空场补漏（0 抢占、不放宽半场主角）及双确认 1.5u 不污染原始 unit 统计。"""
    thresholds = {"reference": 1.6, "regular": 1.82, "high_confidence": 2.0, "super_signal": 2.2}
    away_overrides = {"全场客队角球*": 1.55, "半场客队角球*": 1.55}

    m_orig = np.int64(3945872650)
    m_fill = np.int64(3945872651)
    m_home_half = np.int64(3945872652)

    candidates = pd.DataFrame(
        [
            # 场 1：同时有 >=1.82 原单和 >=1.55 客角 -> 严禁抢占，保留原单
            {"match_id": m_orig, "market": "全场大小球", "market_key": "goal_line", "side_tag": "over", "line": 2.5, "score": 1.88},
            {"match_id": m_orig, "market": "全场客队角球*", "market_key": "away_corner_ft", "side_tag": "under", "line": 4.5, "score": 1.72},
            # 场 2：无 >=1.82 原单，客角 1.62 -> 空场补漏进正式单
            {"match_id": m_fill, "market": "全场大小球", "market_key": "goal_line", "side_tag": "over", "line": 2.5, "score": 1.70},
            {"match_id": m_fill, "market": "全场客队角球*", "market_key": "away_corner_ft", "side_tag": "under", "line": 4.5, "score": 1.62},
            # 场 3：无 >=1.82 原单，半场主队角球* 1.75 -> 维持 >=1.82，不得被放宽
            {"match_id": m_home_half, "market": "半场主队角球*", "market_key": "home_corner_h1", "side_tag": "over", "line": 2.5, "score": 1.75},
        ]
    )
    core, refs, _ = split_daily_tiers(
        candidates,
        thresholds=thresholds,
        match_cap=1,
        market_regular_thresholds=away_overrides,
    )
    core_map = dict(zip(core["match_id"].tolist(), core["market"].tolist()))
    assert core_map == {m_orig: "全场大小球", m_fill: "全场客队角球*"}
    assert m_home_half not in core_map
    assert refs["match_id"].tolist() == [m_home_half]

    # 早临双确认 1.5u 仅作用于同场同盘同向，且原始 pure_unit 统计不受 stake_units=1.5 污染
    early_csv = tmp_path / "early_2026-12-14.csv"
    pd.DataFrame(
        [
            {
                "match_id": str(m_orig),
                "market": "全场大小球",
                "market_key": "goal_line",
                "side_tag": "over",
                "option": "大",
                "score": 1.95,
                "stake_units": 1.0,
                "decision_type": "official_pick",
                "price_origin": "observed",
            },
            {
                "match_id": str(m_fill),
                "market": "全场客队角球*",
                "market_key": "away_corner_ft",
                "side_tag": "over",  # 方向相反，不应触发双确认
                "option": "大",
                "score": 2.05,
                "stake_units": 1.0,
                "decision_type": "official_pick",
                "price_origin": "observed",
            },
        ]
    ).to_csv(early_csv, index=False, encoding="utf-8-sig")

    live_eval = pd.DataFrame(
        [
            {
                "match_id": m_orig,
                "kickoff_utc": "2026-12-14T19:00:00+00:00",
                "sales_day": "2026-12-14",
                "mcat": "goal",
                "market": "全场大小球",
                "market_key": "goal_line",
                "side_tag": "over",
                "option": "大",
                "score": 1.88,
                "hk_odds": 0.90,
                "unit": 1.0,
                "stake_units": 1.0,
            },
            {
                "match_id": m_fill,
                "kickoff_utc": "2026-12-14T20:00:00+00:00",
                "sales_day": "2026-12-14",
                "mcat": "corner",
                "market": "全场客队角球*",
                "market_key": "away_corner_ft",
                "side_tag": "under",
                "option": "小",
                "score": 1.62,
                "hk_odds": 0.85,
                "unit": -1.0,
                "stake_units": 1.0,
            },
        ]
    )
    active = {
        "vip_policy": "early_live_consensus",
        "vip_consensus_early_min": 1.90,
        "vip_stake_units": 1.5,
        "early_drop_derived_corner": True,
    }
    predict_daily._apply_board_fields(
        (live_eval,),
        db_path=tmp_path / "unused.sqlite3",
        active=active,
        track_name="live",
        as_of=datetime(2026, 12, 14, 18, 0, tzinfo=timezone.utc),
        target_day=date(2026, 12, 14),
        early_picks_path=early_csv,
    )
    assert live_eval["is_vip"].tolist() == [True, False]
    assert live_eval["stake_units"].tolist() == pytest.approx([1.5, 1.0])

    # 校验 eval_benchmark.risk_metrics 的纯 unit 仍为 1.0 + (-1.0) = 0.0，不被 1.5u 加注污染
    metrics = eval_benchmark.risk_metrics(live_eval, active_weeks=1)
    assert metrics["pure_unit"] == pytest.approx(0.0)
    assert metrics["picks"] == 2

"""V3.2 四组 S 级新特征（F09/F14/F08/F15）离线单测：验证比分状态切分、攻防求解与严格只读开盘。"""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import pytest
import numpy as np
import pandas as pd

from model.core.antisym import make_pair_diff
from model.features import v32_new_features as nf
from model.features import v2_loaders, v3_common


def test_parse_match_score_states_splits_lead_draw_trail_and_red_cutoff():
    events = [
        {"type": "corner", "minute": 10, "team": "home"},        # 0-0 平局主角
        {"type": "goal", "minute": 20, "team": "home"},          # 20分主领先 1-0
        {"type": "corner", "minute": 40, "team": "away"},        # 落后客队刷角
        {"type": "red_card", "minute": 60, "team": "away"},      # 60分红牌截断
        {"type": "corner", "minute": 80, "team": "home"},        # 红牌后必须忽略
    ]
    st = nf.parse_match_score_states(events, hg=1, ag=0, hc=2, ac=1, hy=0, ay=0, hr=0, ar=1)
    assert st["valid"] is True
    # 0..20 平局 20 分，20..60 主领先 40 分，60 分红牌截断
    assert st["home_t"] == [40.0, 20.0, 0.0]
    assert st["away_t"] == [0.0, 20.0, 40.0]
    assert st["home_ev"]["corner"] == [0.0, 1.0, 0.0]
    assert st["away_ev"]["corner"] == [0.0, 0.0, 1.0]


def test_attack_defense_params_recover_strong_attacker_and_weak_defender():
    # 构造合成双泊松数据：队0进攻强，队1防守弱
    records = []
    for _ in range(40):
        records.append((0, 0, 1, 9.0, 3.0, 1.0))
        records.append((0, 1, 0, 3.0, 8.0, 1.0))
        records.append((0, 2, 3, 5.0, 4.0, 1.0))
        records.append((0, 3, 2, 5.0, 4.0, 1.0))
    mu, eta, alpha, beta = nf._fit_attack_defense_params(records, n_teams=4, n_leagues=1, l2=2.0)
    assert alpha[0] > alpha[1] + 0.3
    assert beta[1] > beta[0] + 0.1


def test_extract_opening_multi_ignores_closing_and_inplay():
    payload = json.dumps({
        "1x2": {"opening": {"home": 2.0, "draw": 3.5, "away": 4.0}, "closing": {"home": 1.2, "draw": 6.0, "away": 12.0}},
        "goal_line": {"opening": {"line": 2.5, "over": 1.9, "under": 1.9}, "closing": {"line": 3.5, "over": 1.8, "under": 2.0}},
    })
    res = nf._extract_opening_multi(payload)
    assert abs(res["goal_line"][0] - 2.5) < 1e-6
    assert abs(sum(res["1x2"]) - 1.0) < 1e-6
    assert res["1x2"][0] < 0.6  # 确认未偷读 closing 1.2


def test_hcap_event_edge_preserves_line_after_pair_diff():
    # eff 已按各侧盘口约定带方向：主侧 -0.5，客侧 +0.5。
    rows = pd.DataFrame({"pair_id": [1, 1], "edge": [
        nf._hcap_event_edge(0.8, -0.5, 1.0),
        nf._hcap_event_edge(0.8, 0.5, -1.0),
    ]})
    diff = make_pair_diff(rows, ["edge"]).ravel()
    assert np.allclose(diff, [0.3, -0.3])
    assert diff[0] == -diff[1]


def test_early_red_card_cuts_exposure_and_ignores_later_events():
    events = [
        {"type": "red_card", "minute": 5, "team": "home"},
        {"type": "goal", "minute": 10, "team": "away"},
        {"type": "corner", "minute": 12, "team": "away"},
    ]
    st = nf.parse_match_score_states(events, hg=0, ag=1, hc=0, ac=1, hy=0, ay=0, hr=1, ar=0)
    assert st["valid"] is True
    assert sum(st["home_t"]) == 5.0
    assert sum(st["away_t"]) == 5.0
    assert sum(st["home_ev"]["goal"]) + sum(st["away_ev"]["goal"]) == 0.0
    assert sum(st["home_ev"]["corner"]) + sum(st["away_ev"]["corner"]) == 0.0
    zero_minute_red = nf.parse_match_score_states(
        [{"type": "red_card", "minute": 0, "team": "home"}],
        hg=0, ag=0, hc=0, ac=0, hy=0, ay=0, hr=1, ar=0,
    )
    assert zero_minute_red["valid"] is False


def test_official_score_mismatch_rejects_event_state_history():
    events = [{"type": "corner", "minute": minute, "team": team}
              for minute, team in ((5, "home"), (15, "home"), (25, "away"), (35, "away"))]
    st = nf.parse_match_score_states(events, hg=3, ag=0, hc=2, ac=2, hy=0, ay=0, hr=0, ar=0)
    assert st["valid"] is False
    assert sum(st["home_t"]) == 0.0
    assert sum(st["away_t"]) == 0.0
    missing_red = nf.parse_match_score_states(
        [{"type": "corner", "minute": 10, "team": "home"}],
        hg=0, ag=0, hc=1, ac=0, hy=0, ay=0, hr=0, ar=1,
    )
    assert missing_red["valid"] is False


def test_minutes_only_player_stats_remain_missing_in_history_means():
    rosters = []
    for side in ("home", "away"):
        rosters.append({
            "homeAway": side,
            "team": {"id": side},
            "roster": [{
                "starter": True,
                "athlete": {"id": f"{side}-{i}"},
                "stats": [{"name": "minutesPlayed", "value": 90}],
            } for i in range(8)],
        })
    parsed = {}
    v2_loaders._parse_espn_summary_obj("event-1", {"rosters": rosters}, parsed)
    xi = parsed["event-1"]
    assert xi["home"]["p_stats"]["home-0"] == (None, None)

    history = {pid: [(None, None)] for side in ("home", "away") for pid in xi[side]["starters"]}
    live = v3_common.compute_live_xi_sides(
        xi, player_hist_stats=history, league="L", home_team="H", away_team="A",
    )
    assert live["home"]["live_xi_foul_dir"] == 0.9
    assert live["home"]["live_xi_cards_dir"] == 0.18

    # 犯规与牌的缺失独立处理；某场缺牌不能把牌均值记成 0。
    partial_live = v3_common.compute_live_xi_sides(
        xi, player_hist_stats={"home-0": [(2.0, None), (None, 0.5)]},
        league="L", home_team="H", away_team="A",
    )
    assert partial_live["home"]["live_xi_foul_dir"] == 2.0
    assert partial_live["home"]["live_xi_cards_dir"] == 0.5


def _frozen_doc(cutoff="2026-01-01T00:00:00Z"):
    ns = pd.Timestamp(cutoff).value
    return {"fit_cutoff_utc": cutoff, "parameters": {
        "schema_ver": "f14_dev_frozen_v1", "cutoff_utc": cutoff, "cutoff_ns": ns,
        "max_ready_ns": ns - 1, "l2": 12, "half_life_days": 440, "buffer_sec": 9000,
        "lg_to_i": {str(nf.FIVEDOLLAR_LEAGUES["英超"]): 0}, "tm_to_i": {"101": 0},
        "team_name_to_id": {"A": "101"},
        "params_by_cat": {cat: [[.2], [.1], [.25], [-.05]] for cat in ("goal", "card", "corner")},
    }}


@pytest.mark.parametrize("bad", ["absent", "length", "inf", "index", "wrong_version", "late_ready", "exposure"])
def test_frozen_f14_invalid_rejected_before_db_lookup(tmp_path, bad):
    doc = _frozen_doc("2026-07-01T00:00:00Z") if bad == "exposure" else _frozen_doc()
    p = doc["parameters"]
    if bad == "absent":
        del p["params_by_cat"]["card"]
    elif bad == "length":
        p["params_by_cat"]["goal"][2].append(0)
    elif bad == "inf":
        p["params_by_cat"]["corner"][1][0] = float("inf")
    elif bad == "index":
        p["tm_to_i"]["101"] = 1
    elif bad == "wrong_version":
        p["schema_ver"] = "legacy"
    elif bad == "late_ready":
        p["max_ready_ns"] += 2
    if bad != "exposure":
        # 底层不能反向导入 verification；同一批反例应被 W1 验签合同与在线消费者双双拒收。
        from verification.v4_inference_bundle import _valid_f14
        with pytest.raises(ValueError):
            _valid_f14(json.dumps(doc).encode(), doc["fit_cutoff_utc"])
    with pytest.raises(ValueError):
        nf.compute_event_edge_features(pd.DataFrame(), db_path=tmp_path / "must_not_open",
                                       frozen_f14_bytes=json.dumps(doc).encode("utf-8-sig"))


def test_frozen_f14_cross_month_exposure_no_fit_or_mixed_cache_and_dynamic_f09(tmp_path, monkeypatch):
    from test_property_model_invariants import _event_db, _fixture, _target, _t

    db = tmp_path / "event.sqlite"
    _event_db(db)
    with closing(sqlite3.connect(db)) as conn, conn:
        # 旧支路已够 100 场拟合；真实 SQLite 大于缓存阈值。
        for i in range(101):
            _fixture(conn, i + 1, _t("2026-01-01") + pd.Timedelta(hours=3*i), score=1)
        _fixture(conn, 102, _t("2026-06-30 23:00"), score=5)
        conn.execute("CREATE TABLE padding(blob)")
        conn.execute("INSERT INTO padding VALUES(zeroblob(1048576))")
    assert db.stat().st_size >= 1024**2
    cache = tmp_path / "old.joblib"
    cache.write_bytes(b"untouched")
    monkeypatch.setattr(nf, "_EVENT_EDGE_CACHE_PATH", cache)
    def forbidden(*args, **kwargs):
        pytest.fail("冻结路径不应读取旧缓存、尝试缓存签名或重拟合")
    monkeypatch.setattr(nf, "event_history_digest", forbidden)
    monkeypatch.setattr(nf, "_fit_attack_defense_params", forbidden)
    times = [_t("2026-06-30 23:30"), _t("2026-07-01 02:00")]
    rows = pd.DataFrame([_target(1000+i, ts + pd.Timedelta(minutes=20), away="新队")
                         for i, ts in enumerate(times)])
    kw = dict(db_path=db, as_of_utc=dict(zip(rows.match_id, times)),
              frozen_f14_bytes=json.dumps(_frozen_doc()).encode("utf-8-sig"))
    normal = nf.compute_event_edge_features(rows, **kw)
    wide = nf.compute_event_edge_features(rows, s_tier_dtype="float64", **kw)
    assert normal.dtypes.eq("float32").all() and wide.dtypes.eq("float64").all()
    assert wide.to_numpy().tobytes() == normal.to_numpy().astype(np.float64).tobytes()
    assert normal.state_adj_event_edge[0] != normal.state_adj_event_edge[1]
    # A 由冻结别名映射；另一队不在冻结表中，攻防两项贡献均为 0。
    expected = np.float32(np.exp(.2+.1+.25) + np.exp(.2-.05) - 1.0 - 2.5)
    assert normal.ad_event_edge.tolist() == [expected, expected]
    assert cache.read_bytes() == b"untouched"
    with pytest.raises(ValueError, match="precede"):
        nf.compute_event_edge_features(rows, **{**kw, "as_of_utc": _t("2026-01-01")})
    with pytest.raises(ValueError, match="target fixture identity"):
        nf.compute_event_edge_features(rows.drop(columns="away_team"), **kw)
    with pytest.raises(ValueError, match="projection input"):
        nf.compute_event_edge_features(rows.assign(eff_line=np.nan), **kw)
    for asof in (None, {1000: times[0]}, "2026-07-01 00:00"):
        with pytest.raises(ValueError, match="as-of"):
            nf.compute_event_edge_features(rows, **{**kw, "as_of_utc": asof})
    with pytest.raises(ValueError, match="event_edge_only"):
        nf.build_s_tier_features(rows, event_edge_only=False, **kw)
    full = nf.build_s_tier_features(rows, **kw)
    pd.testing.assert_frame_equal(full.loc[:, nf.EVENT_EDGE_COLUMNS], normal, check_exact=True)
    bad = _frozen_doc()
    bad["parameters"]["params_by_cat"]["goal"][2][0] = 900.
    with pytest.raises(ValueError, match="overflow"):
        nf.compute_event_edge_features(rows, **{**kw, "frozen_f14_bytes": json.dumps(bad).encode()})

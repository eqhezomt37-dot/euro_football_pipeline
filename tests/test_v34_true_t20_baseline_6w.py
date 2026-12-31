"""V3.4 原生 T-20 六窗入口的轻量离线不变量测试。"""
import numpy as np
import pandas as pd
import pytest

from scripts import v34_true_t20_baseline_6w as t


def pair_rows(*, season="2023-24", quote_offset=0):
    """构造一场镜像让球盘，ID 刻意超过 Windows 有符号 32 位范围。"""
    kickoff = pd.Timestamp("2024-03-05 20:00", tz="UTC")
    decision = kickoff - pd.Timedelta(minutes=20)
    when = decision
    ready = kickoff + pd.Timedelta(minutes=150)
    common = dict(
        match_id=np.int64(4_000_000_123), market_key="asian_handicap", pair_id="p1",
        kind="hcap", mcat="hcap", is_half=0, _when=when, market="全场让球",
        line=0.25, price_origin="observed", quote_time=decision + pd.Timedelta(minutes=quote_offset),
        quote_timestamp=decision + pd.Timedelta(minutes=quote_offset),
        kickoff_utc=kickoff, decision_at=decision, _decision=decision,
        decision_as_of_utc=decision, live_cutoff_utc=decision,
        pool_tag="Real_Asian", hk_odds=0.9, opp_hk_odds=0.95,
        quote_timing=t.MODE, evidence_scope=t.MODE, legal_mask=1,
        season=season, unit=1.0, y_win=True, y_unb=True, y_push=False,
        label_available_at=ready, _ready=ready,
    )
    home = common | {"side_tag": "home", "line": 0.25, "hk_odds": 0.9, "opp_hk_odds": 0.95}
    away = common | {"side_tag": "away", "line": -0.25, "hk_odds": 0.95, "opp_hk_odds": 0.9,
                     "unit": -1.0, "y_win": False, "y_unb": False}
    return pd.DataFrame([home, away]).assign(match_id=lambda x: x.match_id.astype("int64"))


def test_validate_pairs_and_fit_domain_reject_bad_pair_or_clock():
    rows = pair_rows()
    assert rows.match_id.dtype == np.dtype("int64") and rows.match_id.min() > 2**31
    t.validate_pairs(rows, labels=True)
    t.fit_domain(rows, "dev")

    broken = rows.copy()
    broken.loc[1, "hk_odds"] += 0.01
    with pytest.raises(ValueError):
        t.validate_pairs(broken, labels=True)
    broken = rows.copy()
    broken.loc[1, "unit"] = 1.0
    with pytest.raises(ValueError):
        t.validate_pairs(broken, labels=True)
    with pytest.raises(ValueError):
        t.validate_pairs(rows.iloc[:1], labels=True)
    with pytest.raises(ValueError):
        t.validate_pairs(rows.assign(match_id=np.int32(7)), labels=True)
    with pytest.raises(ValueError):
        t.validate_pairs(rows.assign(match_id=np.int64(0)), labels=True)
    with pytest.raises(ValueError):
        t.fit_domain(pair_rows(quote_offset=1), "dev")
    with pytest.raises(ValueError):
        t.fit_domain(pair_rows(season="2026-27"), "dev")


def test_split_and_heads_keep_exposure_out_and_calibration_causal():
    start = pd.Timestamp("2023-11-01", tz="UTC")
    train_rows = []
    for i in range(1, 6):
        when = start - pd.Timedelta(days=30 - i)
        kickoff = when + pd.Timedelta(minutes=20)
        train_rows.append(dict(match_id=np.int64(5_000_000_000 + i), season="2023-24",
            _when=when, kickoff_utc=kickoff, _ready=when - pd.Timedelta(days=2),
            rel_round=i))
    valid_when = start + pd.Timedelta(days=4)
    train_rows.append(dict(match_id=np.int64(5_000_000_099), season="2023-24",
        _when=valid_when - pd.Timedelta(minutes=20), kickoff_utc=valid_when,
        _ready=valid_when + pd.Timedelta(days=2), rel_round=6))
    dev = pd.DataFrame(train_rows)
    train, valid, _ = t.split(dev, t.SIX[0])
    assert train.season.ne(t.EXPOSED).all()
    assert not set(train.match_id) & set(valid.match_id)
    head, tail = t.heads(train)
    assert train.loc[head, "_ready"].max() <= train.loc[tail, "_when"].min()

    exposed = pd.concat([dev, dev.iloc[[0]].assign(season=t.EXPOSED)], ignore_index=True)
    with pytest.raises(ValueError):
        t.split(exposed, t.SIX[0])


def test_load_rows_projects_only_non_goal_luck_to_zero(monkeypatch):
    rows = pair_rows().assign(mcat="corner", league="EPL", rel_round=6, is_star=0,
        team_played_min=5, confirmed_xi_at_cutoff=False, has_pitch_mask=False,
        has_live_xi_mask=False, has_ev11_mask=False, referee_valid=False,
        feature_missing_contract=t.NATIVE_NULLS)
    for feature in t.old.F:
        rows[feature] = 0.0
    other_feature = next(feature for feature in t.old.F if feature != "luck_overperf")
    rows["luck_overperf"] = np.nan
    rows[other_feature] = np.nan
    monkeypatch.setattr(t, "sha", lambda _path: "row-sha")
    monkeypatch.setattr(t, "read_json", lambda _path: {"rows": len(rows)})
    monkeypatch.setattr(t.pd, "read_parquet", lambda _path, columns: rows[columns].copy())
    monkeypatch.setattr(t, "finish_rows", lambda frame, _mode: frame.copy())

    loaded, stat = t.load_rows("dev", {"rows": "row-sha"})
    assert loaded.luck_overperf.eq(0).all()
    assert loaded[other_feature].isna().all()
    assert stat["non_goal_luck_nan_before"] == 2
    assert stat["nan_by_feature"][other_feature] == 2


def test_select_native_builds_both_pools_before_fixture_selection(monkeypatch):
    rows = pd.DataFrame([
        dict(match_id=np.int64(4_000_000_001), price_origin="observed", pool_tag="Real_Asian",
             kind="hcap", is_star=0, team_played_min=5, score_policy=1.0, pick="observed"),
        dict(match_id=np.int64(4_000_000_001), price_origin="model_derived", pool_tag="Derived_Star",
             kind="team_total", is_star=1, team_played_min=5, score_policy=2.0, pick="star"),
    ])
    seen = []
    monkeypatch.setattr("scripts.v4_push65_guard.rounds", lambda frame: pd.Series(6, index=frame.index))
    monkeypatch.setattr("scripts.v4_push65_guard.verify_scope",
                        lambda frame: frame.price_origin.eq("observed"))
    monkeypatch.setattr(t, "active_policy", lambda: object())

    def choose(pool, *, score_col, config):
        seen.append(set(pool.pick))
        return {"official": pool.loc[[pool[score_col].idxmax()]].copy()}

    monkeypatch.setattr(t, "run_big5_live_policy", choose)
    picked = t.select_native(rows)
    assert seen == [{"observed", "star"}, {"observed"}]
    assert picked.set_index("scope").pick.to_dict() == {"all": "star", "observed_only": "observed"}


def test_settle_is_zero_sum_and_windows_reject_invalid_or_duplicate():
    scored = pd.DataFrame([
        dict(match_id=np.int64(4_000_000_010), market_key="asian_handicap", side_tag="home",
             price_origin="observed", line=0.25, pair_id="p", hk_odds=0.9,
             decision_at=pd.Timestamp("2024-03-05 19:40", tz="UTC"),
             score_policy=1.0, score_raw=1.0),
        dict(match_id=np.int64(4_000_000_010), market_key="asian_handicap", side_tag="away",
             price_origin="observed", line=-0.25, pair_id="p", hk_odds=0.9,
             decision_at=pd.Timestamp("2024-03-05 19:40", tz="UTC"),
             score_policy=-1.0, score_raw=-1.0),
    ])
    labels = scored[t.KEY].copy()
    labels["unit"] = [1.0, -1.0]
    labels["label_available_at"] = pd.Timestamp("2024-03-05 22:30", tz="UTC")
    settled = t.settle(scored, labels)
    assert settled.pure_unit.sum() == 0
    assert settled.groupby("pair_id").unit.sum().eq(0).all()
    assert t.parse_windows(None) == [*t.SIX, t.FREEZE]
    with pytest.raises(ValueError):
        t.parse_windows("invalid")
    with pytest.raises(ValueError):
        t.parse_windows(f"{t.SIX[0]},{t.SIX[0]}")

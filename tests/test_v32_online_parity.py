"""V3.2 在线/离线 S 级历史事件特征同源验收。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from model.features import v32_new_features as nf
from model.pipelines.predict_daily import (
    _apply_min_season_round,
    _format_prematch_diagnostics,
    _select_track_deployment,
)

from test_ckpt_only_parity import fixture_db
from test_v4_inference_bundle_and_aa import setup_bundle

pytestmark = pytest.mark.slow


def test_event_feature_entry_rejects_missing_required_fields():
    # 明确在线入口的最小行合同，避免缺字段时静默生成全零特征。
    with np.testing.assert_raises_regex(ValueError, "缺少字段"):
        nf.compute_event_edge_features(pd.DataFrame({"match_id": [1]}))


def test_unscheduled_online_match_computes_nonzero_s_tier_features():
    """未写入 fixtures 表的线上未开赛场次，通过 league/home_team/away_team 映射后 3 项 S 级特征不应全为 0。"""
    if not nf.DB_PATH.exists():
        pytest.skip("缺少本地主库")
    online_row = pd.DataFrame([{
        "match_id": 999999991,
        "league": "英超",
        "kickoff_utc": "2026-12-07T20:00:00Z",
        "home_team": "阿森纳",
        "away_team": "切尔西",
        "mcat": "card",
        "kind": "total",
        "market_key": "card_line",
        "side_tag": "under",
        "is_half": 0,
        "line": 4.5,
        "eff_line": 4.5,
        "imp_1x2_h_prob": 0.50,
        "imp_1x2_d_prob": 0.25,
        "imp_1x2_gap": 0.25,
    }])
    res = nf.compute_event_edge_features(
        online_row,
        db_path=nf.DB_PATH,
        as_of_utc="2026-12-07T19:40:00Z",
    )
    vals = res.iloc[0].to_dict()
    assert any(abs(float(v)) > 1e-6 for v in vals.values()), f"未开赛场次 S 级特征仍全为 0：{vals}"


def test_early_and_live_track_select_the_matching_production_package():
    active = {
        "default_track": "early",
        "prod": "early-id",
        "prod_live": "live-id",
        "packages": {"prod": {"run_id": "early-run"}, "prod_live": {"run_id": "live-run"}},
    }
    early, early_track, _ = _select_track_deployment(active, "early")
    live, live_track, _ = _select_track_deployment(active, "live")
    assert early_track == "early"
    assert early["prod"] == "early-id"
    assert early["packages"]["prod"]["run_id"] == "early-run"
    assert live_track == "live"
    assert live["prod"] == "live-id"
    assert live["packages"]["prod"]["run_id"] == "live-run"
    assert active["prod"] == "early-id"  # live 路由不改写原始生产指针


def test_min_season_round_stops_only_the_first_four_rounds():
    scored = pd.DataFrame({
        "match_id": [1, 2, 3, 4, 5],
        "team_played_min": [0, 1, 2, 3, 4],
    })
    eligible = _apply_min_season_round(scored, 5)
    assert eligible["match_id"].tolist() == [5]
    assert scored["match_id"].tolist() == [1, 2, 3, 4, 5]  # scores 源表仍保留全部比赛


def test_prematch_diagnostics_reports_referee_and_water_skew():
    """赛前诊断日志应正确汇总主裁判命中率与牌盘水位偏斜分布，并兼容空字段。"""
    playable = [
        {"match_id": "1", "referee": "Michael Oliver"},
        {"match_id": "2", "ref_name": "Anthony Taylor"},
        {"match_id": "3", "referee": ""},
    ]
    scored = pd.DataFrame({
        "mcat": ["card", "card", "corner"],
        "mkt_water_skew": [0.02, -0.06, 0.50],
    })
    line = _format_prematch_diagnostics(playable, scored, "live")
    assert "裁判命中=2/3(66.7%)" in line
    assert "n=2" in line
    assert "|abs|p95=" in line
    empty_line = _format_prematch_diagnostics([], pd.DataFrame(), "early")
    assert "裁判命中=0/0(0.0%)" in empty_line and "无数据" in empty_line


def test_prematch_verified_f14_dtype_and_missing_output_fails_closed(tmp_path, fixture_db, setup_bundle, monkeypatch):
    import joblib
    from test_ckpt_only_parity import ODDS
    from test_v4_inference_bundle_and_aa import manifest, CODE, SOURCE
    from verification.v4_inference_bundle import verify_bundle_assets_stage1
    from model.features.v2_prematch import build_v2_prematch_rows

    db = fixture_db
    ckpt = tmp_path / "state.joblib"
    joblib.dump({}, ckpt)
    matches = [{"fixture_id": 1999, "match_id": "1999", "kickoff_utc": "2026-07-10T20:00:00Z",
                "league": "英超", "home": "A", "away": "B", "odds_json": ODDS}]
    opts = dict(as_of_utc=pd.Timestamp("2026-07-10T19:40:00Z"), db_path=db, ckpt_path=ckpt,
                use_context_cache=False, track="live", feature_version="v3")
    path, sha = manifest(tmp_path, setup_bundle[0])
    receipt = verify_bundle_assets_stage1(path, expected_sha256=sha, code_commit=CODE, source_data_sha256=SOURCE)
    raw = receipt["verified_bytes"]["feature_generators"]["F14"]
    (tmp_path / "F14.json").unlink()  # Stage-1 后不得重开文件或重新拟合。
    old = build_v2_prematch_rows(matches, **opts)
    assert not old.empty
    same = build_v2_prematch_rows(matches, frozen_f14_bytes=None, s_tier_dtype="float32", **opts)
    pd.testing.assert_frame_equal(old, same, check_exact=True)
    cols = list(nf.EVENT_EDGE_COLUMNS)
    a = build_v2_prematch_rows(matches, frozen_f14_bytes=raw, **opts)
    b = build_v2_prematch_rows(matches, frozen_f14_bytes=raw, s_tier_dtype="float64", **opts)
    assert a[cols].dtypes.eq("float32").all() and b[cols].dtypes.eq("float64").all()
    assert b[cols].to_numpy().tobytes() == a[cols].to_numpy().astype(np.float64).tobytes()
    assert not np.array_equal(old.ad_event_edge, b.ad_event_edge)
    with pytest.raises(ValueError, match="as-of"):
        build_v2_prematch_rows(matches, frozen_f14_bytes=raw, **{**opts, "as_of_utc": None})
    with pytest.raises(ValueError, match="zero fallback"):
        build_v2_prematch_rows(matches, include_event_edges=False, frozen_f14_bytes=raw, **opts)
    monkeypatch.setattr(nf, "compute_event_edge_features", lambda rows, **kw: pd.DataFrame(index=rows.index))
    with pytest.raises(ValueError, match="missing or non-finite"):
        build_v2_prematch_rows(matches, frozen_f14_bytes=raw, **opts)


def test_live_shadow_signed_release_to_real_54_column_inputs(tmp_path, fixture_db, monkeypatch):
    """真实走签署 Release→合成比赛/SQLite→冻结 F14→独立断言/54 列验证，而非传入成品表。"""
    import joblib
    import yaml
    from pathlib import Path
    from hashlib import sha256

    from app import v4_live_shadow as shadow
    from model.features.v2_prematch import build_v2_prematch_rows
    from test_ckpt_only_parity import ODDS
    from test_v4_candidate_bundle_versioning import build, CODE, SOURCE, MEMBERS

    root = Path(__file__).resolve().parents[1]
    names = yaml.safe_load((root / "configs/research_base_v1.yaml").read_text(encoding="utf-8"))["tracks"]["big5_live"]["full_features"]
    assert len(names) == 54
    release, _ = build(tmp_path, "live", feature_schema=[[c, "float64"] for c in names])
    at = "2026-07-10T19:40:00Z"
    snap = dict(lane="live", asof_utc=at, available_at_utc=at, snapshot_sha256="c"*64)
    ckpt = tmp_path / "state.joblib"
    joblib.dump({}, ckpt)
    matches = [dict(fixture_id=1999, match_id="1999", kickoff_utc="2026-07-10T20:00:00Z", league="英超",
                    home="A", away="B", odds_json=ODDS)]
    inputs = dict(db_path=fixture_db, ckpt_path=ckpt, kappa_profile="v31")
    auth = dict(release_id=release["sha256"], expected_members=[(n, sha256(f"live-{n}".encode()).hexdigest()) for n in MEMBERS],
                selector_bytes=b"synthetic candidate selector", code_commit=CODE, source_data_sha256=SOURCE,
                decision_at_utc=at, dynamic_causal_state=snap, realtime_decision_input=snap)
    before = build_v2_prematch_rows(matches, track="live", as_of_utc=pd.Timestamp(at), feature_version="v3",
                                    use_context_cache=False, **inputs)
    # 51 列从独立跑出的现役路径对照；3 列来自已冻结的合成比赛数值，不从待验表回填。
    cols = list(nf.EVENT_EDGE_COLUMNS)
    gold = {"goal_line": [0.2123197317123413, -0.001908333390019834, -0.5205251574516296],
            "corner_line": [0.8977401852607727, -0.015266667120158672, -4.0]}
    expected = before[names].astype("float64").copy()
    for i, row in before.iterrows():
        expected.loc[i, cols] = np.array(gold[row.market_key]) * (1 if row.side_tag == "over" else -1)

    def evidence(frame):
        for idx, row in frame.iterrows():
            yield idx, {k: dict(source_id="synthetic-parity-oracle", available_at=at,
                                value=None if pd.isna(v) else float(v)) for k, v in row.items()}

    def no_refit(*_, **__):
        pytest.fail("临场 Shadow 不得拟合 F14")
    monkeypatch.setattr(nf, "_fit_attack_defense_params", no_refit)
    path = tmp_path / release["path"]

    def run(obs, **args):
        return shadow.build_live_shadow_inputs(path, matches, evidence=obs, **{**inputs, **auth, **args})

    with pytest.raises(ValueError, match="T-20"):
        run([], decision_at_utc="2026-07-10T19:40:00.000000001Z")
    wrong = expected.copy()
    wrong.loc[0, cols[0]] += 1
    with pytest.raises(ValueError, match="evidence value"):
        run(evidence(wrong))

    raw_builder = shadow.build_v2_prematch_rows
    def remove_disk_copy(*args, **kwargs):
        (tmp_path / "live/F14").unlink()
        return raw_builder(*args, **kwargs)
    monkeypatch.setattr(shadow, "build_v2_prematch_rows", remove_disk_copy)
    result = run(evidence(expected))
    assert result["feature_receipt"]["rows"] == len(before) == 4
    assert result["assets"]["lane"] == "live"
    pd.testing.assert_frame_equal(result["features"], expected, check_exact=True)
    pd.testing.assert_frame_equal(result["opportunities"].drop(columns=cols), before.drop(columns=cols), check_exact=True)
    assert before[cols].dtypes.eq("float32").all() and result["features"][cols].dtypes.eq("float64").all()
    after = build_v2_prematch_rows(matches, track="live", as_of_utc=pd.Timestamp(at), feature_version="v3",
                                   use_context_cache=False, **inputs)
    pd.testing.assert_frame_equal(before, after, check_exact=True)

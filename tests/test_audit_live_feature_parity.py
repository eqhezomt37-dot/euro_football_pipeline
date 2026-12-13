"""特征分布审计的时点、异常告警与快照解析回归测试。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import audit_live_feature_parity as audit


def test_build_rows_uses_independent_early_and_live_cutoffs(monkeypatch):
    calls = []
    matches = [
        {"kickoff_utc": "2026-12-14T20:00:00+00:00", "odds_source": "赛前快照#1"},
        {"kickoff_utc": "2026-12-14T21:00:00+00:00", "odds_source": "赛前快照#2"},
    ]
    monkeypatch.setattr(audit, "load_v2_history_state", lambda _: {})
    monkeypatch.setattr(audit, "_collect_recent_sales_days", lambda *_: [(pd.Timestamp("2026-12-14").date(), pd.Timestamp("2026-12-14T21:00Z").to_pydatetime())])
    monkeypatch.setattr(audit, "_checkpoint_watermark", lambda: None)
    monkeypatch.setattr(audit, "discover_sales_day_matches", lambda *a, **kw: (calls.append(("discover", kw["as_of_utc"])) or matches))
    monkeypatch.setattr(audit, "build_v2_prematch_rows", lambda ms, **kw: (calls.append(("build", kw["as_of_utc"], len(ms))) or pd.DataFrame({"x": [1]})))
    audit._build_real_rows("early", 1, Path("db"))
    early_cutoffs = [c[1] for c in calls if c[0] == "build"]
    assert len(set(early_cutoffs)) == 1
    calls.clear()
    audit._build_real_rows("live", 1, Path("db"))
    live_cutoffs = [c[1] for c in calls if c[0] == "build"]
    assert len(live_cutoffs) == 2
    assert live_cutoffs[0] != live_cutoffs[1]


def test_fifa_zero_has_season_aware_status():
    live = pd.Series([0.0, 0.0])
    train = pd.Series([0.0, 1.0, -1.0])
    in_status, in_red, _, _ = audit._column_status("fifa_callups_dir", live, train, fifa_in_window=True)
    out_status, out_red, _, _ = audit._column_status("fifa_callups_dir", live, train, fifa_in_window=False)
    assert in_status == "RED(FIFA窗口期内全零)" and in_red
    assert out_status == "INFO(非窗口期)" and not out_red


def test_referee_fallback_checks_absolute_four_share():
    status, red, _, stats = audit._column_status("ref_cards_bayes", pd.Series([4.0, -4.0] * 4), pd.Series([0.0, 1.0] * 8))
    assert stats["l_sd"] > 3.9
    assert status == "RED(裁判兜底常数占比过高)" and red


def test_nan_rate_red_and_yellow():
    red_status, red, _, _ = audit._column_status("f", pd.Series([np.nan, np.nan]), pd.Series([1.0, 2.0]))
    yellow_status, _, yellow, _ = audit._column_status("g", pd.Series([1.0, np.nan, np.nan]), pd.Series([1.0] * 10))
    assert red_status == "RED(全NaN)" and red
    assert yellow_status == "YELLOW(缺失率骤升)" and yellow


def test_addons_json_parser_flags_all_zero_columns(tmp_path, monkeypatch, capsys):
    cols = ["tm_injury_lag1d_dir", "tm_fresh_injury_lag1d_dir", "tm_susp_lag1d_dir"]
    row = {"features": [0.0, 1.0, 0.0]}
    doc = {"feature_cols": cols, "rows": [row], "jc_inputs": []}
    (tmp_path / "early_2026-12-14.json").write_text(json.dumps(doc), encoding="utf-8")
    bundles = {key: {"feature_cols": cols, "mu": np.ones(3), "sd": np.ones(3)} for key in ("jc", "ww")}
    monkeypatch.setattr(audit, "_load_addon_bundles", lambda: (cols, bundles))
    monkeypatch.setattr(audit, "_audit_absence_freshness", lambda red, yellow: None)
    assert audit._run_json_audit("addons", 5, tmp_path) == 1
    assert "tm_injury_lag1d_dir: 全零" in capsys.readouterr().out


def test_addons_suppresses_training_zero_and_rare_event_noise(tmp_path, monkeypatch, capsys):
    cols = ["open_bm_spread", "open_line_shift_abs", "fifa_callups_dir", "sandwich_euro_dir", "new_coach_w5_dir"]
    rows = [{"features": [0.0] * len(cols), "kickoff_utc": "2026-12-14T20:00:00Z"} for _ in range(2)]
    doc = {"feature_cols": cols, "rows": rows}
    (tmp_path / "early_2026-12-14.json").write_text(json.dumps(doc), encoding="utf-8")
    bundles = {key: {"feature_cols": cols, "mu": np.zeros(len(cols)), "sd": np.ones(len(cols))} for key in ("jc", "ww")}
    monkeypatch.setattr(audit, "_load_addon_bundles", lambda: (cols, bundles))
    monkeypatch.setattr(audit, "_audit_absence_freshness", lambda red, yellow: None)
    assert audit._run_json_audit("addons", 5, tmp_path) == 0
    output = capsys.readouterr().out
    assert "open_bm_spread: INFO(训练底表恒零)" in output
    assert "fifa_callups_dir: INFO(非窗口期)" in output
    assert "sandwich_euro_dir: INFO(低频事件/小样本" in output
    assert "new_coach_w5_dir: INFO(低频事件/小样本" in output
    assert "RED=0 YELLOW=0" in output


def test_addons_fifa_callups_zero_is_red_inside_window(tmp_path, monkeypatch, capsys):
    cols = ["fifa_callups_dir"]
    rows = [{"features": [0.0], "kickoff_utc": "2026-11-25T20:00:00Z"}]
    (tmp_path / "early_2026-11-25.json").write_text(json.dumps({"feature_cols": cols, "rows": rows}), encoding="utf-8")
    bundles = {key: {"feature_cols": cols, "mu": np.zeros(1), "sd": np.ones(1)} for key in ("jc", "ww")}
    monkeypatch.setattr(audit, "_load_addon_bundles", lambda: (cols, bundles))
    monkeypatch.setattr(audit, "_audit_absence_freshness", lambda red, yellow: None)
    assert audit._run_json_audit("addons", 5, tmp_path) == 1
    assert "fifa_callups_dir: RED(FIFA窗口期内全零)" in capsys.readouterr().out


def test_zc_json_parser_flags_all_zero_columns(tmp_path, capsys):
    doc = {"features": [[0.0, 1.0, 0.0, 0.2, 0.0]], "quotes": [{"ww_h": 2.0, "ww_d": 3.0, "ww_a": 4.0, "club_elo_diff": 1.0}]}
    (tmp_path / "zc_2026-12-14.json").write_text(json.dumps(doc), encoding="utf-8")
    assert audit._run_json_audit("zc", 5, tmp_path) == 1
    output = capsys.readouterr().out
    assert "goal_line_gap: 全零" in output and "market_gap: 全零" in output

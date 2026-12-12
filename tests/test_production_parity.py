"""覆盖真实输入边界、同批采集与私有归档隔离。"""
import json
import sqlite3
from datetime import datetime, date

import pandas as pd
import pytest

from model.pipelines import predict_addons as z
from app import local_auto_refresh as refresh, publish_to_modelscope as pub
from scripts.audit_production_parity import verify


def test_skip_reference_is_fixed_three_doubles():
    probs = [(.66,.22,.12), (.52,.38,.1), None, (.55,.23,.22)]
    refs = z.zc_references(probs, None, [[] for _ in probs], "2x3")
    assert refs == [["3","1"], ["3","1"], [], ["3","1"]]
    assert sum(bool(row) for row in refs) == 3
    assert sum(len(row) for row in refs) == 6


def test_feature_contract():
    cols = list(z.WW_59_COLS)
    bundle = dict(feature_cols=cols)
    frame = pd.DataFrame([{**dict.fromkeys(cols, 0.), "team_played_min": 4}])
    assert z.addon_matrix(frame, bundle, bundle).shape == (1, 59)
    with pytest.raises(ValueError, match="字段"):
        z.addon_matrix(frame.drop(columns=cols[-1]), bundle, bundle)
    with pytest.raises(ValueError, match="顺序"):
        z.addon_matrix(frame, bundle, dict(feature_cols=cols[::-1]))
    with pytest.raises(ValueError, match="数量"):
        z.addon_matrix(frame.assign(team_played_min=None), bundle, bundle)


def test_current_quote_cannot_reuse_stale_or_future(tmp_path):
    path = tmp_path / "db"
    with sqlite3.connect(path) as conn:
        conn.executescript("""
        CREATE TABLE odds_snapshots(fixture_id TEXT, bookmaker, odds_json, collected_at);
        CREATE TABLE fixture_odds_multi(fixture_id INTEGER, bookmaker, odds_json, fetched_at);
        """)
        price = json.dumps({"1x2": {"home": 2, "draw": 3, "away": 4}})
        for fid, minute in enumerate((54, 55, 57)):
            for table in ("odds_snapshots", "fixture_odds_multi"):
                conn.execute(f"INSERT INTO {table} VALUES (?,?,?,?)",
                             (fid, "bet365", price, f"2026-12-11T10:{minute}:00+00:00"))
    out = z._load_latest_presnap_1x2(path, ["0","1","2"], "2026-12-11T10:56:00+00:00",
                                    since=datetime(2026,12,11,18,55,tzinfo=z.BJT))
    assert out == {"0": {}, "1": {"b365": (2,3,4)}, "2": {}}


def test_share_only_current_batch(tmp_path, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026,12,12,18,56,tzinfo=tz)
    monkeypatch.setattr(refresh, "datetime", Clock)
    monkeypatch.setattr(refresh, "SNAPSHOTS", tmp_path)
    calls = []
    monkeypatch.setattr(refresh, "run_command", lambda cmd, timeout: calls.append(cmd))
    for slot in ("zc", "early", "live"):
        refresh._collect_presnap(date(2026,12,12), slot)
    assert len(calls) == 2
    refresh._collect_presnap(date(2026,12,11), "early")
    assert len(calls) == 3


def test_failure_does_not_publish_partial_or_private_data(tmp_path):
    day = date(2026,12,12)
    (tmp_path / f"addons_status_{day}.json").write_text('{"status":"failed"}')
    (tmp_path / f"ww_win_dd_{day}.json").write_text('{"picks":[{"result":"won","pnl_u":2}]}')
    (tmp_path / "audit").mkdir()
    (tmp_path / "audit/zc_1.json").write_text('{"features":"secret"}')
    feed = pub._load_addons_feed(tmp_path, day, lottery_db=tmp_path/"none")
    assert feed["ww_win_dd"]["by_date"][str(day)] == {"status":"failed","picks":[]}
    assert feed["addons_recap"]["ww_win_dd"]["total"] == 0
    assert "secret" not in json.dumps(feed)


def test_replay_rejects_mismatched_bundle(tmp_path):
    path = tmp_path / "early.json"
    name = "jc_big5_lin_avg.joblib"
    (tmp_path/name).write_bytes(b"never load")
    path.write_text(json.dumps({"rows": [], "hashes": {name: "wrong"}}))
    with pytest.raises(ValueError, match="不匹配"):
        verify(path, tmp_path)


def test_canonical_team_key_merges_upstream_id_drift():
    """上游修改同一球队 5Dollar team_id 时，规范主键仍指向同一桶且不裂桶。"""
    from core.team_lookup import load_display_names
    from model.features.v32_new_features import _canonical_team_key

    disp = load_display_names()
    # 西甲毕尔巴鄂竞技（Athletic Club）历史新旧 5Dollar ID 均收口至同一规范主键
    k_old = _canonical_team_key("4212821298", 1293297733, "Athletic Club", disp)
    k_new = _canonical_team_key("4212821298", 908465535, "Athletic Club", disp)
    k_alt = _canonical_team_key("4212821298", 999999999, "Athletic Bilbao", disp)
    assert k_old == k_new == k_alt
    # 未知新队在同联赛换 ID 时同样收口至同一规范主键
    u1 = _canonical_team_key("4212821298", 1111, "Sample New FC", disp)
    u2 = _canonical_team_key("4212821298", 2222, "Sample New FC", disp)
    assert u1 == u2 and u1 != k_old

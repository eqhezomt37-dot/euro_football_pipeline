"""P2B 周边护栏的最小回归反例。"""
from __future__ import annotations

import json
import importlib.util
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from model.core.pools import filter_pool
from model.features import match_spine, v2_loaders


def _load_app_module(name: str):
    path = Path(__file__).resolve().parents[1] / "code" / "app" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"p2b_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pitch_referee_envelope_name():
    assert match_spine._pitch_referee_name('{"raw":{"data":{"referee":"Michael Oliver"}}}') == "Michael Oliver"
    assert match_spine._pitch_referee_name({"raw": {"referee": {"displayName": "Michael Oliver"}}}) == "Michael Oliver"
    assert match_spine._pitch_referee_name({"data": {"referee": {"fullName": "Michael Oliver"}}}) == "Michael Oliver"


def _signature_db():
    conn = sqlite3.connect(":memory:")
    conn.executescript("""
        CREATE TABLE fixtures(fixture_id INTEGER, raw_json TEXT);
        CREATE TABLE fixture_odds(fixture_id INTEGER, bet365_json TEXT);
        CREATE TABLE fixture_odds_multi(fixture_id INTEGER, odds_json TEXT);
        CREATE TABLE fixture_events(fixture_id INTEGER, events_json TEXT);
        CREATE TABLE web_odds_5d(fixture_id INTEGER, bet365_json TEXT, estimated_half_json TEXT,
            events_json TEXT, score_json TEXT, espn_id TEXT);
        CREATE TABLE lineup_snapshots(fixture_id INTEGER, source TEXT, league TEXT, collected_at TEXT, payload TEXT);
        CREATE TABLE titan_corner_odds(fivedollar_id INTEGER, bookmaker TEXT, corner_ah_close_line REAL,
            corner_ah_close_h REAL, corner_ah_close_a REAL);
        CREATE TABLE context_raw(match_id TEXT, source TEXT, kind TEXT, payload TEXT);
        CREATE TABLE source_raw(source_id TEXT, source TEXT, payload TEXT);
        CREATE TABLE pitch_raw(match_id TEXT, pitch_id TEXT, payload TEXT);
        INSERT INTO fixtures VALUES (10, '{}');
        INSERT INTO pitch_raw VALUES ('10', 'pitch-10', 'first');
        INSERT INTO source_raw VALUES ('10', '5Dollar', 'first');
    """)
    return conn


def test_match_signatures_include_pitch_and_fivedollar_payloads():
    conn = _signature_db()
    spine = pd.DataFrame([{"fixture_id": 10, "espn_event_id": None, "pitch_id": "pitch-10"}])
    before = v2_loaders._match_signatures(conn.cursor(), spine)[10]
    conn.execute("UPDATE pitch_raw SET payload='changed'")
    pitch_changed = v2_loaders._match_signatures(conn.cursor(), spine)[10]
    conn.execute("UPDATE source_raw SET payload='changed'")
    source_changed = v2_loaders._match_signatures(conn.cursor(), spine)[10]
    assert before != pitch_changed != source_changed


def test_all_20_pool_excludes_btts():
    frame = pd.DataFrame({"kind": ["hcap", "team_total", "btts"], "mcat": ["goal"] * 3,
                          "is_star": [0, 1, 0], "is_half": [0, 0, 0]})
    assert filter_pool(frame, "all_20")["kind"].tolist() == ["hcap", "team_total"]


def test_backtest_fits_only_selected_training_pool(monkeypatch, tmp_path):
    from model.pipelines import backtest

    spec = SimpleNamespace(name="fixture", default_pool="all_20", dataset_filename="unused", engine="v2")
    rows = pd.DataFrame({"season": ["2024-25"] * 3 + ["2025-26"], "match_id": [1, 1, 2, 3],
                         "kind": ["hcap", "team_total", "btts", "hcap"], "mcat": ["goal"] * 4,
                         "is_star": [0, 1, 0, 0], "is_half": [0] * 4, "hk_odds": [0.9] * 4})
    monkeypatch.setattr(backtest, "ensure_model_capability", lambda _: None)
    monkeypatch.setattr(backtest, "get_spec", lambda _: spec)
    monkeypatch.setattr(pd, "read_parquet", lambda _: rows)
    def fit(frame, **kwargs):
        assert "btts" not in frame["kind"].tolist()
        raise RuntimeError("stop after fit assertion")
    monkeypatch.setattr(backtest, "fit_v2_spec_bundle", fit)
    with pytest.raises(RuntimeError, match="stop after fit"):
        backtest.run_walk_forward("fixture", split="all", input_path=tmp_path / "unused")


def test_ref_scale_split_obeys_maturity_cut():
    """真实标尺切分必须剔除距 tail 最早开球不足 150 分钟成熟期的延迟补赛。"""
    from model.core import v2_engine

    kickoffs = pd.date_range("2024-01-01", periods=30, freq="D", tz="UTC").astype(str).tolist()
    kickoffs[23] = "2024-01-25T00:00:00+00:00"  # 补赛距 tail 最早开球仅 1 小时。
    frame = pd.DataFrame({"rel_round": list(range(1, 31)), "mcat": ["goal"] * 30,
                          "kickoff_utc": kickoffs, "decision_as_of_utc": [None] * 30,
                          "fixture_id": range(30), "kind": ["hcap"] * 30,
                          "is_star": [0] * 30, "is_half": [0] * 30})
    head, tail, _, _ = v2_engine._ref_scale_split(frame)
    head_ids = set(head["fixture_id"].tolist())
    assert 23 not in head_ids
    assert 22 in head_ids
    assert len(tail) > 0


@pytest.mark.parametrize(("fit_scales", "bundle_has_scales", "deployable"),
                         [(False, False, False), (True, True, True), (True, False, None)])
def test_train_marks_deployability(monkeypatch, tmp_path, fit_scales, bundle_has_scales, deployable):
    from model.pipelines import train

    spec = SimpleNamespace(name="fixture", version="v1", feature_set="v2_core", dataset_filename="v2.parquet",
                           default_pool="All", canonical_id="fixture", recipe_hash="recipe")
    monkeypatch.setattr(train, "ensure_model_capability", lambda _: None)
    monkeypatch.setattr(train, "get_spec", lambda _: spec)
    monkeypatch.setattr(pd, "read_parquet", lambda _: pd.DataFrame({"match_id": [1], "rel_round": [1]}))
    monkeypatch.setattr(train, "fit_v2_spec_bundle", lambda *a, **k: {"ref_scales": {"cal_rounds": [], "cal_rows": 1,
                    "view_family_sd": {}, "zpen_grp_sd": {}}} if fit_scales else {})
    if not bundle_has_scales:
        monkeypatch.setattr(train, "fit_v2_spec_bundle", lambda *a, **k: {})
    monkeypatch.setattr(train, "get_feature_set", lambda _: (["x"], {}))
    monkeypatch.setattr(train, "get_environment_lock_sha", lambda: "lock")
    saved = {}
    monkeypatch.setattr(train, "save_v2_model_package", lambda bundle, meta, path: saved.update(meta))
    monkeypatch.setattr(train, "generate_release_card", lambda *a, **k: tmp_path / "release.md")
    monkeypatch.setattr(train, "WEIGHTS_DIR", tmp_path)
    if deployable is None:
        with pytest.raises(ValueError, match="ref_scales"):
            train.run_train("fixture", tmp_path / "in.parquet", tmp_path / "out.joblib", fit_ref_scales=fit_scales,
                            releases_dir=tmp_path)
        assert not saved
    else:
        train.run_train("fixture", tmp_path / "in.parquet", tmp_path / "out.joblib", fit_ref_scales=fit_scales,
                        releases_dir=tmp_path)
        assert saved.get("deployable") is deployable


def test_strict_check_blocks_stale_model(monkeypatch):
    check_freshness = _load_app_module("check_freshness")

    monkeypatch.setattr(check_freshness, "load_schedule", lambda _: [])
    monkeypatch.setattr(check_freshness, "resolve_deployed_package", lambda _: {
        "meta": {"train_max_kickoff_utc": "2026-11-01T00:00:00Z"}})
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE odds_snapshots(source TEXT, league TEXT, fixture_id TEXT, kickoff_utc TEXT)")
    issues = check_freshness.run_strict_checks(conn, datetime(2026, 12, 2).date(),
            now=datetime(2026, 12, 2, tzinfo=timezone.utc), max_model_age_days=14, allow_empty_schedule=True)
    assert any("模型" in item and ("超龄" in detail or "时间" in detail) for item, detail, _ in issues)


def test_rollback_syncs_locked_package_and_fails_closed(tmp_path):
    from model.pipelines.monitor_v2 import rollback_deployment
    from model.registry import STANDARD_MODEL_IDS

    path = tmp_path / "active.json"
    target, previous = sorted(STANDARD_MODEL_IDS)[:2]
    payload = {"prod": previous, "rollback_target": target,
               "packages": {"prod": {"canonical_id": previous, "run_id": "new"},
                            "rollback_target": {"canonical_id": target, "run_id": "old"}}}
    path.write_text(json.dumps(payload), encoding="utf-8")
    result = rollback_deployment(path)
    assert result["prod"] == target
    assert result["packages"]["prod"] == payload["packages"]["rollback_target"]
    assert result.get("rolled_back_at_utc") and result.get("previous_prod") == previous
    payload["packages"].pop("rollback_target")
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="包"):
        rollback_deployment(path)


def test_cleanup_recognizes_joblib_manifest_pair(tmp_path):
    _candidates = _load_app_module("cleanup_runtime")._candidates

    base = tmp_path / "model" / "artifacts" / "cache" / "v2_nodes" / "fam" / "node"
    joblib, manifest = base.with_suffix(".joblib"), base.with_suffix(".manifest.json")
    for path in (joblib, manifest):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    found = _candidates(tmp_path, 0, max_node_cache_bytes=0)
    assert {joblib, manifest}.issubset(found)


def test_p0_guards_lock_artifacts_rollback_readonly_and_scheduler_track(tmp_path, monkeypatch):
    from app import cloud_scheduler
    from model.features import match_spine
    from model.pipelines import monitor_v2, train

    # 1. train.run_train 在读数据前拒绝覆盖 active.json 锁定的现役产物
    locked_target = tmp_path / "locked_pkg.joblib"
    locked_target.write_bytes(b"prod")
    monkeypatch.setattr(train, "locked_artifact_paths", lambda *_: {locked_target.resolve()})
    with pytest.raises(FileExistsError, match="锁定产物"):
        train.run_train("v32_early_clean", input_path=tmp_path / "missing.parquet", output_path=locked_target)

    # 2. rollback_deployment 若锁包校验失败则拒绝切换指针
    active_file = tmp_path / "active.json"
    from model.registry import STANDARD_MODEL_IDS
    target, previous = sorted(STANDARD_MODEL_IDS)[:2]
    bad_payload = {
        "prod": previous, "rollback_target": target,
        "packages": {
            "prod": {"canonical_id": previous, "package_path": "prod.joblib", "package_sha256": "0" * 64},
            "rollback_target": {"canonical_id": target, "package_path": "missing_rb.joblib", "package_sha256": "1" * 64},
        },
    }
    active_file.write_text(json.dumps(bad_payload), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="缺失"):
        monitor_v2.rollback_deployment(active_file)
    assert json.loads(active_file.read_text(encoding="utf-8"))["prod"] == previous

    # 3. open_readonly_db 禁止透传非 mode=ro 的 file: URI
    with pytest.raises(ValueError, match="mode=ro"):
        match_spine.open_readonly_db("file:test.sqlite3?mode=rw")

    # 4. cloud_scheduler 早盘回退命令显式传 --track early
    monkeypatch.delenv("CLOUD_PREDICT_COMMAND", raising=False)
    cmd = cloud_scheduler.command_for("early", datetime(2026, 12, 7).date(), {})
    assert "--track" in cmd and cmd[cmd.index("--track") + 1] == "early"


def test_readonly_modules_do_not_bypass_open_readonly_db():
    """纯只读生产模块必须统一通过 open_readonly_db 连接主库，禁止手写 sqlite3.connect。"""
    import ast

    readonly_files = (
        "code/app/publish_to_modelscope.py",
        "model/features/v2_schedule_reader.py",
        "model/features/v32_new_features.py",
        "model/features/v33_micro_features.py",
        "model/pipelines/monitor_v2.py",
        "model/pipelines/predict_daily.py",
    )
    root = Path(__file__).resolve().parents[1]
    violations = []
    for rel in readonly_files:
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "connect"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "sqlite3"
            ):
                violations.append(f"{rel}:{node.lineno}")
    assert not violations, f"发现绕过 open_readonly_db 的只读连接：{violations}"


def test_normalize_fixture_id_boundary_invariants():
    """比赛 ID 归一化须在空白、整数、缺失与 5Dollar- 前缀边界下保持一致且幂等。"""
    from core.common import normalize_fixture_id

    cases = {
        None: "",
        "": "",
        "   ": "",
        12345: "12345",
        "5Dollar-12345": "12345",
        "  5Dollar-12345  ": "12345",
        "5Dollar-": "",
    }
    for raw, expected in cases.items():
        norm = normalize_fixture_id(raw)
        assert norm == expected
        assert normalize_fixture_id(norm) == norm


def test_build_subprocess_env_enforces_nocache_and_single_thread():
    """子进程环境构造器必须强制注入无缓存与四项单线程变量，且保留业务变量。"""
    from core.common import build_subprocess_env

    env = build_subprocess_env({"OMP_NUM_THREADS": "16", "CUSTOM_KEY": "keep"})
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert env[key] == "1"
    assert env["CUSTOM_KEY"] == "keep"


def test_settlement_real_pnl_u_never_double_scales_across_stakes(tmp_path):
    """v2_settlements.real_pnl_u 恒存每 1u 基准盈亏，下游监控按 stake_units 单次缩放。"""
    import sqlite3
    import pandas as pd
    from app.predictions import record_v2_daily_bundle, settle_v2_decisions
    from model.pipelines.monitor_v2 import _metrics

    db = tmp_path / "stake_invariant.sqlite3"
    forecasts, quotes, decisions = [], [], []
    stakes = (0.5, 1.0, 1.5)
    for idx, stake in enumerate(stakes, 1):
        fid, qid, did = f"f{idx}", f"q{idx}", f"d{idx}"
        forecasts.append({
            "forecast_id": fid, "model_id": "m", "match_id": str(100 + idx), "pair_id": f"p{idx}",
            "market_key": "card_line", "mcat": "card", "kind": "total", "is_half": 0,
            "side_tag": "over", "line": 3.5, "score": 2.0, "track": "live", "as_of_utc": "2026-12-06T11:00:00Z",
        })
        quotes.append({
            "quote_id": qid, "forecast_id": fid, "match_id": str(100 + idx), "pair_id": f"p{idx}",
            "market_key": "card_line", "side_tag": "over", "snapshot_id": f"s{idx}",
            "bookmaker": "Bet365", "hk_odds": 0.80, "line": 3.5, "quote_time_utc": "2026-12-06T10:55:00Z",
        })
        decisions.append({
            "decision_id": did, "forecast_id": fid, "quote_id": qid, "match_id": str(100 + idx),
            "pair_id": f"p{idx}", "decision_type": "official_pick", "stake_units": stake,
            "exec_hk": 0.80, "exec_line": 3.5, "track": "live",
        })
    record_v2_daily_bundle(db, forecasts, quotes, decisions)
    results = pd.DataFrame([
        {"match_id": str(100 + idx), "status": "finished", "主队黄牌": 3, "客队黄牌": 2, "主队红牌": 0, "客队红牌": 0}
        for idx in range(1, 4)
    ])
    settle_v2_decisions(db, results)
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT d.stake_units, d.run_date, s.unit, s.real_pnl_u, f.as_of_utc AS kickoff_utc, d.match_id "
            "FROM v2_decisions d JOIN v2_settlements s ON s.decision_id=d.decision_id "
            "JOIN v2_forecasts f ON f.forecast_id=d.forecast_id ORDER BY d.decision_id"
        ).fetchall()
    finally:
        conn.close()
    assert [pytest.approx(float(r["real_pnl_u"])) for r in rows] == [0.80, 0.80, 0.80]
    summary = _metrics(rows, lookback_days=7)
    assert summary["net_u"] == pytest.approx(round(sum(0.80 * s for s in stakes), 3))
    assert summary["flat_roi_pct"] == pytest.approx(80.0)


def test_unified_settlement_ledger_and_board_parity_with_half_cards(tmp_path):
    """账本与看板共享 core.settlement：同场比赛含上半场两黄变红与下半场补牌时口径必须完全一致。"""
    import sqlite3
    from app.predictions import record_v2_daily_bundle, settle_v2_decisions
    from app.publish_to_modelscope import _settle_fixture_pick
    from core.settlement import id_filter_clauses, load_finished_fixtures

    # 前导零 ID 不可被误转为纯整数，避免与 TEXT 键错配
    clauses = id_filter_clauses("fixture_id", "INTEGER", ["091", "100"])
    assert clauses == [
        (" WHERE fixture_id IN (?)", (100,)),
        (" WHERE CAST(fixture_id AS TEXT) IN (?)", ("091",)),
    ]

    import json
    import pandas as pd
    db = tmp_path / "unified_settle.sqlite3"
    conn = sqlite3.connect(db)
    try:
        conn.executescript(
            """
            CREATE TABLE fixtures (
                fixture_id INTEGER PRIMARY KEY, status TEXT,
                home_goals INTEGER, away_goals INTEGER,
                home_corners INTEGER, away_corners INTEGER,
                home_yellows INTEGER, away_yellows INTEGER,
                home_reds INTEGER, away_reds INTEGER,
                raw_json TEXT
            );
            CREATE TABLE fixture_events (
                fixture_id INTEGER PRIMARY KEY, events_json TEXT
            );
            """
        )
        # 上半场主队 2 黄 + 1 两黄变红（合计有效 3 牌），下半场客队补 2 黄（全场有效 5 牌）
        raw_json = json.dumps({"goals": {"half_home": 1, "half_away": 0}, "corners": {"half_home": 2, "half_away": 2}})
        events_json = json.dumps(
            [
                {"type": "yellow_card", "minute": 18, "team": "home"},
                {"type": "yellow_card", "minute": 45, "team": "home"},
                {"type": "red_card", "minute": 45, "team": "home", "card_subtype": "second_yellow"},
                {"type": "yellow_card", "minute": 70, "team": "away"},
                {"type": "yellow_card", "minute": 82, "team": "away"},
            ]
        )
        conn.execute(
            "INSERT INTO fixtures VALUES (501, 'finished', 1, 0, 5, 4, 2, 2, 1, 0, ?)",
            (raw_json,),
        )
        conn.execute("INSERT INTO fixture_events VALUES (501, ?)", (events_json,))
        conn.commit()
    finally:
        conn.close()

    from core.common import open_readonly_db
    with open_readonly_db(db) as ro_conn:
        fixtures = load_finished_fixtures(ro_conn, {"501"})
    assert "501" in fixtures and len(json.loads(fixtures["501"]["罚牌事件JSON"])) == 5

    # 账本写入半场大 2.5 牌 + 全场大 4.5 牌，两笔均应按精确有效牌（半场 3.0 / 全场 5.0）判全赢
    forecasts = [
        {"forecast_id": "f_h", "model_id": "m", "match_id": "501", "pair_id": "p_h",
         "market_key": "card_line_half", "mcat": "card", "kind": "total", "is_half": 1,
         "side_tag": "over", "line": 2.5, "score": 2.0, "track": "live", "as_of_utc": "2026-12-06T11:00:00Z"},
        {"forecast_id": "f_f", "model_id": "m", "match_id": "501", "pair_id": "p_f",
         "market_key": "card_line", "mcat": "card", "kind": "total", "is_half": 0,
         "side_tag": "over", "line": 4.5, "score": 2.0, "track": "live", "as_of_utc": "2026-12-06T11:00:00Z"},
    ]
    quotes = [
        {"quote_id": "q_h", "forecast_id": "f_h", "match_id": "501", "pair_id": "p_h",
         "market_key": "card_line_half", "side_tag": "over", "snapshot_id": "s1",
         "bookmaker": "Bet365", "hk_odds": 0.90, "line": 2.5, "quote_time_utc": "2026-12-06T10:55:00Z"},
        {"quote_id": "q_f", "forecast_id": "f_f", "match_id": "501", "pair_id": "p_f",
         "market_key": "card_line", "side_tag": "over", "snapshot_id": "s2",
         "bookmaker": "Bet365", "hk_odds": 0.85, "line": 4.5, "quote_time_utc": "2026-12-06T10:55:00Z"},
    ]
    decisions = [
        {"decision_id": "d_h", "forecast_id": "f_h", "quote_id": "q_h", "match_id": "501", "pair_id": "p_h",
         "decision_type": "official_pick", "stake_units": 1.0, "exec_hk": 0.90, "exec_line": 2.5, "track": "live"},
        {"decision_id": "d_f", "forecast_id": "f_f", "quote_id": "q_f", "match_id": "501", "pair_id": "p_f",
         "decision_type": "official_pick", "stake_units": 1.0, "exec_hk": 0.85, "exec_line": 4.5, "track": "live"},
    ]
    record_v2_daily_bundle(db, forecasts, quotes, decisions)
    settle_v2_decisions(db, results_df=pd.DataFrame())

    conn = sqlite3.connect(db)
    try:
        ledger = dict(conn.execute("SELECT decision_id, unit FROM v2_settlements").fetchall())
    finally:
        conn.close()
    assert ledger == {"d_h": pytest.approx(1.0), "d_f": pytest.approx(1.0)}

    board_h = _settle_fixture_pick({"_market_key": "card_line_half", "side": "大", "line": 2.5}, fixtures["501"])
    board_f = _settle_fixture_pick({"_market_key": "card_line", "side": "大", "line": 4.5}, fixtures["501"])
    assert board_h == {"outcome": "win", "actual_text": "🟨半 3:0"}
    assert board_f == {"outcome": "win", "actual_text": "🟨 3:2"}


def test_deployment_module_is_single_source_of_truth(tmp_path):
    """model.registry.deployment 统一提供阈值、临场策略与轨道选择，避免多处硬编码漂移。"""
    import json
    from model.registry.deployment import (
        DEFAULT_THRESHOLDS,
        get_active_thresholds,
        get_live_confirm_policy,
        select_track_deployment,
    )

    payload = {
        "default_track": "early",
        "live_confirm_policy": "exclude_added",
        "prod": "prod-early",
        "prod_live": "prod-live",
        "shadow": "shadow-early",
        "packages": {
            "prod": {"canonical_id": "prod-early", "package_path": "e.joblib"},
            "prod_live": {"canonical_id": "prod-live", "package_path": "l.joblib"},
        },
        "thresholds": {"reference": 1.65, "regular": 1.85},
    }
    active_path = tmp_path / "active.json"
    active_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    th = get_active_thresholds(payload)
    assert th == {
        "reference": 1.65,
        "regular": 1.85,
        "high_confidence": DEFAULT_THRESHOLDS["high_confidence"],
        "super_signal": DEFAULT_THRESHOLDS["super_signal"],
    }
    assert get_active_thresholds({}) == DEFAULT_THRESHOLDS
    assert get_live_confirm_policy(active_path=active_path) == "exclude_added"
    assert get_live_confirm_policy(active={"live_confirm_policy": "invalid_mode"}) == "same_category_swap"

    selected, track_name, shadow_id = select_track_deployment(payload, "live")
    assert track_name == "live" and shadow_id is None
    assert selected["prod"] == "prod-live"
    assert selected["packages"]["prod"]["canonical_id"] == "prod-live"


def test_locked_package_corruption_never_mutates_active_pointer_property(tmp_path):
    """随机缺失、字节篡改或哈希错位下，锁包校验与回滚均须拒绝执行，且 active.json 字节内容零改动。"""
    import hashlib
    import random

    from model.registry import STANDARD_MODEL_IDS
    from model.registry.deployment import resolve_deployed_package, rollback_deployment

    rng = random.Random(20261213)
    target_id, prod_id = sorted(STANDARD_MODEL_IDS)[:2]
    orig_bytes = b"locked-model-package-binary-payload-v33" * 8
    orig_sha = hashlib.sha256(orig_bytes).hexdigest()

    for case_idx in range(12):
        case_dir = tmp_path / f"lock_case_{case_idx}"
        case_dir.mkdir(parents=True, exist_ok=True)
        rb_pkg = case_dir / "rollback.joblib"
        prod_pkg = case_dir / "prod.joblib"
        prod_pkg.write_bytes(orig_bytes)

        mode = ("missing", "empty", "flip_byte", "bad_sha")[case_idx % 4]
        expected_sha = orig_sha
        if mode == "missing":
            pass
        elif mode == "empty":
            rb_pkg.write_bytes(b"")
        elif mode == "flip_byte":
            mutated = bytearray(orig_bytes)
            pos = rng.randrange(len(mutated))
            mutated[pos] ^= 0xFF
            rb_pkg.write_bytes(bytes(mutated))
        else:
            rb_pkg.write_bytes(orig_bytes)
            pos = rng.randrange(len(orig_sha))
            alt = "0" if orig_sha[pos] != "0" else "1"
            expected_sha = orig_sha[:pos] + alt + orig_sha[pos + 1:]

        payload = {
            "prod": prod_id,
            "rollback_target": target_id,
            "packages": {
                "prod": {"canonical_id": prod_id, "package_path": str(prod_pkg), "package_sha256": orig_sha},
                "rollback_target": {"canonical_id": target_id, "package_path": str(rb_pkg), "package_sha256": expected_sha},
            },
        }
        active_file = case_dir / "active.json"
        raw_before = json.dumps(payload, ensure_ascii=False, indent=2)
        active_file.write_text(raw_before, encoding="utf-8")

        # 1) 回滚遇到损坏/缺失锁包必须抛错，且 active.json 原样不动
        with pytest.raises((FileNotFoundError, ValueError)):
            rollback_deployment(active_file, reason=f"test_{mode}")
        assert active_file.read_text(encoding="utf-8") == raw_before

        # 2) 直接解析损坏锁包同样必须报错拦截，严禁加载坏包
        with pytest.raises((FileNotFoundError, ValueError)):
            resolve_deployed_package("rollback_target", active=payload)

"""S0 基线封存、真实冻结包逐键 A/A 等价与 JC / WW 单线故障注入隔离测试。"""
from __future__ import annotations

from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

from app import local_auto_refresh as lar
from model.heads import (
    WW_55_COLS,
    build_single_bundle_prior,
    extract_addon_matrix,
    score_jc_probs,
    score_ww_probs,
)
from model.pipelines import predict_addons as pa
from scripts import exp


def _sha256_text(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_early_state() -> dict:
    """构造 2 场完整 55 列早盘客观状态快照（零数据库/外网依赖）。"""
    rng = np.random.default_rng(20261215)
    rows = []
    for idx, (fid, home, away, ah_line, hk_h, hk_a, gl_line) in enumerate(
        [
            (3100000001, "Arsenal", "Chelsea", -0.5, 0.92, 0.98, 2.5),
            (3100000002, "Bayern Munich", "Dortmund", -1.0, 0.88, 1.02, 3.0),
        ]
    ):
        rec = {col: float(rng.normal(0.0, 0.25)) for col in WW_55_COLS}
        rec.update(
            {
                "match_id": np.int64(fid),
                "fixture_id": np.int64(fid),
                "league": "英超" if idx == 0 else "德甲",
                "team_played_min": 12,
                "kickoff_utc": "2026-12-15T19:30:00+00:00",
                "home_team": home,
                "away_team": away,
                "line": ah_line,
                "hk_odds": hk_h,
                "opp_hk_odds": hk_a,
                "gl_line": gl_line,
                "gl_hk_odds": 0.90,
                "gl_opp_hk_odds": 0.95,
            }
        )
        rows.append(rec)
    ah = pd.DataFrame(rows)
    fids = [str(x) for x in ah["fixture_id"].tolist()]
    b36_arr = np.array([[1.90, 3.50, 4.10], [1.55, 4.30, 5.60]], dtype=float)
    pin_arr = np.array([[1.92, 3.55, 4.15], [1.57, 4.35, 5.70]], dtype=float)
    crn_arr = np.full((2, 3), np.nan, dtype=float)
    quotes = {
        fids[0]: {"b365": b36_arr[0], "pin": pin_arr[0], "b365_eh_h1_draw": 3.40, "b365_eh_a1_draw": 5.20},
        fids[1]: {"b365": b36_arr[1], "pin": pin_arr[1], "b365_eh_h1_draw": 3.60, "b365_eh_a1_draw": 6.80},
    }
    playable = [
        {
            "fixture_id": fids[0],
            "league": "英超",
            "home_team": "Arsenal",
            "away_team": "Chelsea",
            "kickoff_utc": "2026-12-15T19:30:00+00:00",
            "odds_collected_at": "2026-12-15T10:55:00+00:00",
        },
        {
            "fixture_id": fids[1],
            "league": "德甲",
            "home_team": "Bayern Munich",
            "away_team": "Dortmund",
            "kickoff_utc": "2026-12-15T19:30:00+00:00",
            "odds_collected_at": "2026-12-15T10:55:00+00:00",
        },
    ]
    return {
        "ah": ah,
        "fids": fids,
        "quotes": quotes,
        "playable": playable,
        "b36_arr": b36_arr,
        "pin_arr": pin_arr,
        "crn_arr": crn_arr,
        "ah_line": ah["line"].to_numpy(dtype=float),
        "ah_h_dec": ah["hk_odds"].to_numpy(dtype=float) + 1.0,
        "ah_a_dec": ah["opp_hk_odds"].to_numpy(dtype=float) + 1.0,
        "gl_line": ah["gl_line"].to_numpy(dtype=float),
        "gl_o_dec": ah["gl_hk_odds"].to_numpy(dtype=float) + 1.0,
        "gl_u_dec": ah["gl_opp_hk_odds"].to_numpy(dtype=float) + 1.0,
    }


def _copy_real_addon_bundles(dst_dir: Path) -> tuple[Path, Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    jc_src = pa.DEFAULT_ADDONS_DIR / "jc_big5_lin_avg.joblib"
    ww_src = pa.DEFAULT_ADDONS_DIR / "ww_win_dd_ens.joblib"
    if not (jc_src.is_file() and ww_src.is_file()):
        pytest.skip("本机缺少冻结扩展包，跳过真实包测试")
    jc_dst = dst_dir / jc_src.name
    ww_dst = dst_dir / ww_src.name
    shutil.copy2(jc_src, jc_dst)
    shutil.copy2(ww_src, ww_dst)
    return jc_dst, ww_dst


def test_real_frozen_bundles_heads_aa_exact_equivalence():
    """真实冻结 JC/WW 包：独立纯模型头 vs 旧双包入口 7 档概率最大误差必须 <= 1e-12。"""
    jc_path = pa.DEFAULT_ADDONS_DIR / "jc_big5_lin_avg.joblib"
    ww_path = pa.DEFAULT_ADDONS_DIR / "ww_win_dd_ens.joblib"
    if not (jc_path.is_file() and ww_path.is_file()):
        pytest.skip("本机缺少冻结扩展包")

    jc_bundle = pa.load_addon(jc_path, "jc_big5_2x1")
    ww_bundle = pa.load_addon(ww_path, "ww_win_dd")
    state = _make_synthetic_early_state()

    # 旧双包入口
    prior_pair, _, _ = pa._build_bundle_prior(
        state["b36_arr"], state["pin_arr"], state["crn_arr"],
        state["ah_line"], state["ah_h_dec"], state["ah_a_dec"],
        state["gl_line"], state["gl_o_dec"], state["gl_u_dec"],
        jc_bundle, ww_bundle,
    )
    X_pair = pa.addon_matrix(state["ah"], jc_bundle, ww_bundle)
    p7_jc_old, p7_ww_old = pa.predict_addon_probs(prior_pair, X_pair, jc_bundle, ww_bundle)

    # 新单包独立纯头
    prior_jc, _, _ = build_single_bundle_prior(
        state["b36_arr"], state["pin_arr"], state["crn_arr"],
        state["ah_line"], state["ah_h_dec"], state["ah_a_dec"],
        state["gl_line"], state["gl_o_dec"], state["gl_u_dec"],
        jc_bundle, prior_fn=pa.build_prior_v2,
    )
    prior_ww, _, _ = build_single_bundle_prior(
        state["b36_arr"], state["pin_arr"], state["crn_arr"],
        state["ah_line"], state["ah_h_dec"], state["ah_a_dec"],
        state["gl_line"], state["gl_o_dec"], state["gl_u_dec"],
        ww_bundle, prior_fn=pa.build_prior_v2,
    )
    X_jc = extract_addon_matrix(state["ah"], jc_bundle)
    X_ww = extract_addon_matrix(state["ah"], ww_bundle)
    p7_jc_new = score_jc_probs(prior_jc, X_jc, jc_bundle)
    p7_ww_new = score_ww_probs(prior_ww, X_ww, ww_bundle)

    assert np.max(np.abs(p7_jc_new - p7_jc_old)) <= 1e-12
    assert np.max(np.abs(p7_ww_new - p7_ww_old)) <= 1e-12
    assert np.allclose(p7_jc_new.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(p7_ww_new.sum(axis=1), 1.0, atol=1e-12)


def test_fault_injection_missing_jc_or_ww_bundle_zero_blast_radius(tmp_path, monkeypatch):
    """故障注入：缺 JC 包时 WW 输出与基线逐字节一致；缺 WW 包时 JC 照常产出且不擦除既有文件。"""
    state = _make_synthetic_early_state()
    target_day = date(2026, 12, 15)
    fixed_asof = datetime(2026, 12, 15, 19, 0, tzinfo=pa.BJT)

    # 仅 mock 数据源与包加载（验证真实隔离逻辑），不改策略与序列化。
    monkeypatch.setattr(pa, "_prepare_big5_early_state", lambda *a, **kw: state)
    monkeypatch.setattr(pa, "_load_onsale_batch", lambda *a, **kw: [])
    monkeypatch.setattr(pa, "_match_onsale_rows", lambda *a, **kw: ({}, []))
    real_load = pa.load_addon
    monkeypatch.setattr(pa, "load_addon", lambda p, key=None: real_load(p, None))

    # 1) 双包健康基线
    addons_ok = tmp_path / "addons_ok"
    _copy_real_addon_bundles(addons_ok)
    snap_ok = tmp_path / "snap_ok"
    res_ok = pa.run_early_addons(target_day, snapshots_dir=snap_ok, addons_dir=addons_ok, as_of=fixed_asof)
    assert res_ok["status"] == "ok"
    ww_base_sha = _sha256_text(snap_ok / "ww_win_dd_2026-12-15.json")
    jc_base_sha = _sha256_text(snap_ok / "jc_parlay_2026-12-15.json")

    # 2) 故障注入 A：删除 JC 包，且预先放入旧 jc 文件检验不被擦除
    addons_no_jc = tmp_path / "addons_no_jc"
    jc_f, _ = _copy_real_addon_bundles(addons_no_jc)
    jc_f.unlink()
    snap_no_jc = tmp_path / "snap_no_jc"
    snap_no_jc.mkdir(parents=True, exist_ok=True)
    preserved_jc = snap_no_jc / "jc_parlay_2026-12-15.json"
    preserved_jc.write_text('{"preserved": true}\n', encoding="utf-8")

    res_a = pa.run_early_addons(target_day, snapshots_dir=snap_no_jc, addons_dir=addons_no_jc, as_of=fixed_asof)
    assert res_a["status"] == "partial_failed"
    assert res_a["lanes"]["ww_win_dd"]["status"] == "ok"
    assert res_a["lanes"]["jc_big5_2x1"]["status"] == "failed"
    assert _sha256_text(snap_no_jc / "ww_win_dd_2026-12-15.json") == ww_base_sha
    assert preserved_jc.read_text(encoding="utf-8") == '{"preserved": true}\n'

    # 3) 故障注入 B：删除 WW 包，JC 照常产出且与基线逐字节一致
    addons_no_ww = tmp_path / "addons_no_ww"
    _, ww_f = _copy_real_addon_bundles(addons_no_ww)
    ww_f.unlink()
    snap_no_ww = tmp_path / "snap_no_ww"
    res_b = pa.run_early_addons(target_day, snapshots_dir=snap_no_ww, addons_dir=addons_no_ww, as_of=fixed_asof)
    assert res_b["status"] == "partial_failed"
    assert res_b["lanes"]["jc_big5_2x1"]["status"] != "failed"
    assert res_b["lanes"]["ww_win_dd"]["status"] == "failed"
    assert _sha256_text(snap_no_ww / "jc_parlay_2026-12-15.json") == jc_base_sha

    # 4) 故障注入 C：WW 写盘后 JC 匹配抛异常，WW 输出丝毫无损
    snap_jc_boom = tmp_path / "snap_jc_boom"
    monkeypatch.setattr(pa, "_load_onsale_batch", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("体彩接口故障")))
    res_c = pa.run_early_addons(target_day, snapshots_dir=snap_jc_boom, addons_dir=addons_ok, as_of=fixed_asof)
    assert res_c["status"] == "partial_failed"
    assert res_c["lanes"]["ww_win_dd"]["status"] == "ok"
    assert res_c["lanes"]["jc_big5_2x1"]["status"] == "failed"
    assert _sha256_text(snap_jc_boom / "ww_win_dd_2026-12-15.json") == ww_base_sha


def test_local_auto_refresh_independent_ww_and_jc_retries(tmp_path, monkeypatch):
    """local_auto_refresh 中 JC 失败时，WW 保持 computed 且后续重试不再重复跑 WW。"""
    monkeypatch.setenv("CLOUD_RUN_ADDONS", "1")
    monkeypatch.setattr(lar, "SNAPSHOTS", tmp_path)
    alerts: list[str] = []
    monkeypatch.setattr(lar, "send_alert_email", lambda subj, body: alerts.append(subj))

    calls: list[str] = []

    def fake_run(cmd, timeout=180):
        lane = cmd[cmd.index("--early-lane") + 1]
        calls.append(lane)
        if lane == "all":
            # 模拟进程内 WW 成功落盘、JC 独立失败
            (tmp_path / "ww_win_dd_2026-12-15.json").write_text('{"picks": []}\n', encoding="utf-8")
            return
        raise RuntimeError("JC 模拟失败")

    monkeypatch.setattr(lar, "run_command", fake_run)

    # 第 1 次：单进程 --early-lane all，WW 成功落盘，JC 未生成标 failed
    ok1 = lar._run_early_addons_best_effort(date(2026, 12, 15))
    assert ok1 is False
    assert calls == ["all"]
    assert json.loads((tmp_path / "addons_ww_status_2026-12-15.json").read_text(encoding="utf-8"))["status"] == "computed"
    assert json.loads((tmp_path / "addons_jc_status_2026-12-15.json").read_text(encoding="utf-8"))["status"] == "failed"

    # 第 2 次重试：仅精确重试 --early-lane jc，绝不重跑已成功的 WW
    ok2 = lar._run_early_addons_best_effort(date(2026, 12, 15))
    assert ok2 is False
    assert calls == ["all", "jc"]


def test_s0_freeze_verifies_real_bundles_and_rejects_tamper(tmp_path):
    """S0 封存函数必须实校验本机全部现役包 SHA-256，并在摘要被篡改时立即报错。"""
    freeze = exp.build_s0_freeze(root=ROOT)
    assert freeze["freeze_stage"] == "S0"
    for key in ("big5_early", "big5_live", "big5_rollback_v30", "jc_big5_2x1", "ww_win_dd", "zc_leadgen"):
        assert freeze["bundles"][key]["verified"] is True
        assert len(freeze["bundles"][key]["package_sha256"]) == 64

    # 篡改 active.json 中某包摘要必须抛出 ValueError
    tampered = json.loads((ROOT / "model" / "registry" / "deployments" / "active.json").read_text(encoding="utf-8-sig"))
    tampered["addons"]["jc_big5_2x1"]["package_sha256"] = "0" * 64
    bad_active = tmp_path / "bad_active.json"
    bad_active.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 不匹配"):
        exp.build_s0_freeze(root=ROOT, active_json_path=bad_active)

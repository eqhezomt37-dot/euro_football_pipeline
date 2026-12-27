"""M2 Champion Base 黄金账本基线锁定回归测试。

1. 始终校验官方证据报告与索引存在且关键锚点一致（云端无本地大底表也可通过）。
2. 若本机存在 `artifacts/m2_p{1,2,3}_parity/*.json` 真数据回执，则严格校验五线 P1 零误差与 P2 `0.000e+00` 不漂移。设置 NEXTGEN_REQUIRE_M2_RECEIPTS=1 时，不允许缺少任何真实回执。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs" / "nextgen" / "evidence" / "baseline" / "20261222_m2_champion_base_p1_p2_p3_verification.md"
EVIDENCE_INDEX = ROOT / "docs" / "nextgen" / "evidence" / "README.md"

GOLDEN_BIG5 = {
    "big5_early": {
        "picks": 714.0,
        "unbeaten_rate": 65.55,
        "pure_unit": 166.0,
        "pure_unit_dd": 9.0,
        "pnl_u": 91.531,
        "max_dd_u": 10.417,
    },
    "big5_live": {
        "picks": 1382.0,
        "unbeaten_rate": 64.54,
        "pure_unit": 287.5,
        "pure_unit_dd": 8.0,
        "pnl_u": 153.15,
        "max_dd_u": 10.01,
    },
}


def test_m2_verification_evidence_indexed() -> None:
    assert EVIDENCE.is_file(), "缺少 M2 五线 P1/P2/P3 真数据验收证据报告"
    body = EVIDENCE.read_text(encoding="utf-8-sig")
    for token in ("1,382", "64.54%", "+287.50u", "+153.15u", "0.000e+00", "63.95%", "+23,862.0", "M0.06"):
        assert token in body, f"M2 证据报告缺少关键锁死项: {token}"
    index_body = EVIDENCE_INDEX.read_text(encoding="utf-8-sig")
    assert "20261222_m2_champion_base_p1_p2_p3_verification.md" in index_body


def _verify_m2_receipts(root: Path, require: bool) -> None:
    p1_big5 = root / "artifacts" / "m2_p1_parity" / "big5_p1_summary.json"
    p1_addons = root / "artifacts" / "m2_p1_parity" / "addons_p1_summary.json"
    p2_big5 = root / "artifacts" / "m2_p2_parity" / "big5_p2_smoke_1w.json"
    p2_big5_full = root / "artifacts" / "m2_p2_parity" / "big5_p2_full_36w.json"
    p2_addons = root / "artifacts" / "m2_p2_parity" / "addons_zc_p2_parity.json"
    p3_audit = root / "artifacts" / "m2_p3_parity" / "p3_source_audit.json"

    receipts = (p1_big5, p1_addons, p2_big5, p2_big5_full, p2_addons, p3_audit)
    missing = [str(p.relative_to(root)) for p in receipts if not p.is_file()]
    if missing and len(missing) == len(receipts) and not require:
        pytest.skip("未提供本机 M2 回执，未验证黄金数值")
    assert not missing, f"缺少 M2 黄金验收回执：{missing}"

    data = json.loads(p1_big5.read_text(encoding="utf-8-sig"))
    for key, expected in GOLDEN_BIG5.items():
        metrics = data[key]["metrics"]
        for field, val in expected.items():
            assert abs(float(metrics[field]) - val) <= 1e-2, f"{key}.{field}: {metrics[field]} != {val}"
        assert metrics["reference_26_27"]["picks"] == 0

    data = json.loads(p1_addons.read_text(encoding="utf-8-sig"))
    assert data["ww_win_dd"]["dev_picks"] == 263
    assert abs(data["ww_win_dd"]["dev_pnl_u"] - 18.46) < 1e-6
    assert abs(data["ww_win_dd"]["v4_stability_dual"]["net_profitable_day_rate_pct"] - 63.95) < 1e-6
    assert data["jc_big5_2x1"]["dev_tickets"] == 85
    assert abs(data["jc_big5_2x1"]["dev_pnl_cny"] - 23862.0) < 1e-6
    assert data["zc_leadgen"]["rj9_1296"]["reselected_top50__all4_2023_2026"]["issues"] == 186
    assert data["zc_leadgen"]["sfc14_6144"]["reselected_top50__all4_2023_2026"]["issues"] == 101

    data = json.loads(p2_big5.read_text(encoding="utf-8-sig"))
    assert data["tracks"]["big5_early"]["max_abs_err"] == 0.0
    assert data["tracks"]["big5_live_j1"]["max_abs_err"] == 0.0

    # 校验 Big5 双轨全 36 窗（72 窗）完整 P2 重训复刻收据（Dev 31 窗与 2026-27 5 窗严格分账且零误差）。
    full_data = json.loads(p2_big5_full.read_text(encoding="utf-8-sig"))
    for track_key in ("big5_early", "big5_live_j1"):
        t = full_data["tracks"][track_key]
        assert t["total_windows"] == 36
        assert t["dev_windows"] == 31
        assert t["stress_2026_27_windows"] == 5
        assert t["all_36w_max_abs_err"] == 0.0
        assert t["all_zero_exact"] is True

    data = json.loads(p2_addons.read_text(encoding="utf-8-sig"))
    assert data["ww_jc_55f_full_dev"]["jc_lin_avg_max_abs_err"] == 0.0
    assert data["ww_jc_55f_full_dev"]["ww_ens_max_abs_err"] == 0.0
    assert data["zc_m1_full"]["m1_v2_lin120_max_abs_err"] == 0.0

    data = json.loads(p3_audit.read_text(encoding="utf-8-sig"))
    for ds in ("big5_early_ds", "big5_live_ds", "ww_jc_base_cache"):
        assert data["datasets"][ds]["has_negative_id"] is False
        assert data["datasets"][ds]["has_gt_int32_id"] is True


def test_m2_require_flag_rejects_missing_or_corrupt_receipts(tmp_path: Path) -> None:
    """显式要求 M2 回执时，缺失或损坏回执必须 fail-closed 报错。"""
    with pytest.raises(AssertionError, match="缺少 M2 黄金验收回执"):
        _verify_m2_receipts(tmp_path, require=True)


def test_local_m2_p1_p2_p3_receipts_if_present() -> None:
    _verify_m2_receipts(ROOT, require=os.getenv("NEXTGEN_REQUIRE_M2_RECEIPTS") == "1")


# 仅在未显式强制要求 M2 回执时归入 research 层；一旦设 NEXTGEN_REQUIRE_M2_RECEIPTS=1，默认 FULL 不得静默跳过。
if os.getenv("NEXTGEN_REQUIRE_M2_RECEIPTS") != "1":
    test_local_m2_p1_p2_p3_receipts_if_present = pytest.mark.research(test_local_m2_p1_p2_p3_receipts_if_present)

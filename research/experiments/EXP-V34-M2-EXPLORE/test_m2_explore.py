"""EXP-V34-M2-EXPLORE 轻量离线不变量单测：校验零泄漏切窗、ID 隔离、M2 不入五大测试集与标尺防污染。"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import run_m2_explore as mod


def _make_mock_frame(
    leagues: list[str],
    start_id: int,
    kickoffs: list[str],
    pool_tags: list[str],
    price_origins: list[str] | None = None,
) -> pd.DataFrame:
    if price_origins is None:
        price_origins = ["observed" if pt == "Real_Asian" else "model_derived" for pt in pool_tags]
    rows = []
    for i, (lg, ko, pt, po) in enumerate(zip(leagues, kickoffs, pool_tags, price_origins)):
        mid = np.int64(start_id + i)
        rows.append({
            "match_id": mid,
            "pair_id": f"{mid}|goal_line|2.5",
            "season": "2024-25",
            "league": lg,
            "kickoff_utc": ko,
            "label_available_at": ko,
            "team_played_min": 5,
            "pool_tag": pt,
            "price_origin": po,
            "mcat": "goal",
            "kind": "line",
            "is_half": 0,
            "side_tag": "over",
            "unit": 1.0,
        })
    df = pd.DataFrame(rows)
    df["match_id"] = df["match_id"].astype(np.int64)
    return df


def test_causal_window_no_leakage_and_league_isolation() -> None:
    """验证训练前缀严格早于窗口起点 150 分钟，且 M2 绝不进入五大验证集，大整数 match_id 不溢出。"""
    big_id = (1 << 31) + 12345  # 超过 int32 上限，防 Windows int32 静默溢出
    b5 = _make_mock_frame(
        ["英超", "西甲", "德甲"],
        big_id,
        ["2024-10-31T20:00:00+00:00", "2024-10-31T22:00:00+00:00", "2024-11-05T19:00:00+00:00"],
        ["Real_Asian", "Real_Asian", "Real_Asian"],
    )
    m2 = _make_mock_frame(
        ["荷甲", "英冠", "西乙", "葡超"],
        big_id + 1000,
        [
            "2024-10-20T18:00:00+00:00",
            "2024-10-20T18:00:00+00:00",
            "2024-10-20T18:00:00+00:00",
            "2024-11-06T18:00:00+00:00",
        ],
        ["Derived_Star", "Real_Asian", "Real_Asian", "Real_Asian"],
        ["model_derived", "observed", "model_derived", "observed"],
    )
    b5_ko, b5_rd = pd.to_datetime(b5["kickoff_utc"], utc=True), mod._ready_time(b5)
    m2_ko, m2_rd = pd.to_datetime(m2["kickoff_utc"], utc=True), mod._ready_time(m2)

    # A0：纯五大，且 M2 仅在验证集
    tr_b5, va_b5, tr_m2, va_m2 = mod.build_window_splits(b5, b5_ko, b5_rd, m2, m2_ko, m2_rd, "2024-11", "A0")
    assert len(tr_b5) == 1  # 22:00 + 150m = 11-01 00:30 > 11-01 00:00，必须被拦截！
    assert tr_b5["match_id"].iloc[0] == np.int64(big_id)
    assert tr_b5["match_id"].dtype == np.int64
    assert tr_m2.empty
    assert set(va_b5["league"]) <= mod.BIG5_LEAGUES
    assert set(va_m2["league"]) == {"葡超"}

    # A1：仅荷甲+葡超进训练前缀，五大验证集不含任何 M2
    tr_b5_1, va_b5_1, tr_m2_1, va_m2_1 = mod.build_window_splits(b5, b5_ko, b5_rd, m2, m2_ko, m2_rd, "2024-11", "A1")
    assert set(tr_m2_1["league"]) == {"荷甲"}
    assert set(va_b5_1["league"]) <= mod.BIG5_LEAGUES
    assert va_m2_1.empty

    # A2 & A2_w03：全 6 联赛且仅 Real_Asian & observed 纯真报价进训练前缀，剔除 Derived_Star 及半场主让角*（model_derived）
    for arm_name in ("A2", "A2_w03"):
        _, _, tr_m2_2, _ = mod.build_window_splits(b5, b5_ko, b5_rd, m2, m2_ko, m2_rd, "2024-11", arm_name)
        assert set(tr_m2_2["league"]) == {"英冠"}
        assert set(tr_m2_2["pool_tag"]) == {"Real_Asian"}
        assert set(tr_m2_2["price_origin"]) == {"observed"}


def test_a2_w03_exact_weight_shift_and_cal_split() -> None:
    """验证 A2_w03 的 rel_round 左移在 compute_time_weights 下精确等于 ×0.30，且不污染纯五大 20% 校准尾段。"""
    from model.core.antisym import compute_time_weights
    from model.core.v2_engine import _ref_scale_split

    shift = mod.m2_rel_round_shift(0.30, 0.991)
    r_b5 = np.arange(1.0, 21.0)
    r_m2 = r_b5 - shift
    ref_r = float(np.max(np.concatenate([r_b5, r_m2]))) + 1.0
    assert ref_r == 21.0
    sw = compute_time_weights(np.concatenate([r_b5, r_m2]), ref_round=ref_r, decay=0.991)
    assert np.allclose(sw[20:] / sw[:20], 0.30, atol=1e-12)

    # 验证纯五大独立 _ref_scale_split 始终留出精确 20% 尾段（4/20 轮）
    b5_df = pd.DataFrame({
        "rel_round": r_b5,
        "kickoff_utc": pd.date_range("2024-01-01", periods=20, freq="7D", tz="UTC").astype(str),
    })
    head_b5, tail_b5, rounds_b5, cut_b5 = _ref_scale_split(b5_df)
    assert len(rounds_b5) == 20 and len(tail_b5) == 4 and len(head_b5) <= 16
    assert (tail_b5["rel_round"] > cut_b5).all()

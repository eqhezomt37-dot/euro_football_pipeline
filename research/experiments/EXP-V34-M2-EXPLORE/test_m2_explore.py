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


def _make_mock_frame(leagues: list[str], start_id: int, kickoffs: list[str], pool_tags: list[str]) -> pd.DataFrame:
    rows = []
    for i, (lg, ko, pt) in enumerate(zip(leagues, kickoffs, pool_tags)):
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
        ["荷甲", "英冠", "葡超"],
        big_id + 1000,
        ["2024-10-20T18:00:00+00:00", "2024-10-20T18:00:00+00:00", "2024-11-06T18:00:00+00:00"],
        ["Derived_Star", "Real_Asian", "Real_Asian"],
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

    # A2：全 6 联赛但仅 Real_Asian 进训练前缀，剔除 Derived_Star
    _, _, tr_m2_2, _ = mod.build_window_splits(b5, b5_ko, b5_rd, m2, m2_ko, m2_rd, "2024-11", "A2")
    assert set(tr_m2_2["league"]) == {"英冠"}
    assert set(tr_m2_2["pool_tag"]) == {"Real_Asian"}

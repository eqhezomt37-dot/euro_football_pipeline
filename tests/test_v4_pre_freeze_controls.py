"""V4 冻结前轻量受控对照与 M3.06 T-20 运行器不变量测试。"""
from __future__ import annotations

import numpy as np

from v4.legacy.m3_pre_freeze_controls import _unit_to_3cls, _unit_to_5cls
from v4.legacy.m3_06_t20_runner import MARKET_MAP, _parse_utc


def test_unit_to_multiclass_buckets_exact() -> None:
    units = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)
    assert _unit_to_3cls(units).tolist() == [0, 0, 1, 2, 2]
    assert _unit_to_5cls(units).tolist() == [0, 1, 2, 3, 4]


def test_m306_market_map_and_utc_parse() -> None:
    assert set(MARKET_MAP.keys()) == {"asian", "goalline", "corner_asian", "corner", "cards_asian", "cards"}
    dt = _parse_utc("2024-08-24T11:30:00Z")
    assert dt.tzinfo is not None and dt.hour == 11 and dt.minute == 30

"""M3.07–M3.11 运行器不变量测试（纯合成，零主库依赖）。"""
from __future__ import annotations

import numpy as np

from v4.legacy.m3_07_09_zero_retrain_runner import _brier, _ece, _fit_platt, _fit_temperature
from v4.legacy.m3_10_real_ticket_runner import _dd


def test_platt_and_temperature_calibration_finite() -> None:
    rng = np.random.default_rng(42)
    p = np.clip(rng.uniform(0.2, 0.8, size=200), 1e-6, 1 - 1e-6)
    y = (rng.uniform(size=200) < p).astype(np.int64)
    a, b = _fit_platt(p, y)
    t = _fit_temperature(p, y)
    assert np.isfinite(a) and np.isfinite(b) and 0.2 <= t <= 5.0
    assert 0.0 <= _ece(p, y) <= 1.0
    assert 0.0 <= _brier(p, y) <= 1.0


def test_drawdown_helper_exact() -> None:
    assert _dd([10.0, -4.0, -3.0, 5.0, -10.0]) == 12.0
    assert _dd([]) == 0.0

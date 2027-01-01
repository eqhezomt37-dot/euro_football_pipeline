"""pytest 公共配置：禁用字节码缓存、限制底层线程数、自适应并行 worker，并兼容 Windows 临时目录权限。"""
from __future__ import annotations

import os
import sys

# 顶层无缓存与单线程护栏：必须在导入 numpy/scipy/lightgbm 等库前生效。
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"

import shutil
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "code")):
    if p not in sys.path:
        sys.path.insert(0, p)


_ALERT_ENV = ("ALERT_SMTP_USER", "ALERT_SMTP_PASS", "ALERT_EMAIL_TO")


def _no_smtp_connect(*args, **kwargs):
    raise RuntimeError("pytest blocked real SMTP connection")


def pytest_configure(config):
    # Install before collection. SMTP_SSL inherits SMTP.connect, including class aliases.
    import smtplib

    guard = pytest.MonkeyPatch()
    config.add_cleanup(guard.undo)
    guard.setattr(smtplib.SMTP, "connect", _no_smtp_connect)
    for key in _ALERT_ENV:
        guard.setenv(key, "")  # dotenv uses setdefault; absent keys would be refilled.


@pytest.fixture(autouse=True)
def _empty_alert_credentials(monkeypatch):
    for key in _ALERT_ENV:
        monkeypatch.setenv(key, "")


def pytest_xdist_auto_num_workers(config) -> int:
    """自适应 xdist worker 数：默认取 CPU 核心数一半并封顶 6，支持环境变量覆盖；`-n 0` 会跳过本钩子走严格串行。"""
    del config
    override = os.environ.get("PYTEST_WORKERS") or os.environ.get("PYTEST_XDIST_AUTO_NUM_WORKERS")
    if override and override.isdigit():
        return max(1, int(override))
    cpu = os.cpu_count() or 1
    return min(6, max(1, cpu // 2))


@pytest.fixture
def tmp_path() -> Path:
    """使用默认继承 ACL 创建临时目录，规避 Windows 下 mkdtemp(0o700) 导致的权限问题。"""
    base = ROOT / "data" / "runtime" / "_pytest_tmp"
    d = base / f"case_{uuid.uuid4().hex[:10]}"
    d.mkdir(parents=True, exist_ok=True)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)

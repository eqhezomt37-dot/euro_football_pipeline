"""pytest 公共配置：注入项目根目录与 code/ 路径，并兼容 Windows 临时目录权限。"""
from __future__ import annotations

import shutil
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "code")):
    if p not in sys.path:
        sys.path.insert(0, p)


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

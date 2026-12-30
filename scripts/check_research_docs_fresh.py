"""提交前轻量门禁：拦截“新正式评估回执已出锅，但 HANDOFF.md / FINDINGS.md 均未更新”的情况。"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ("docs/nextgen/HANDOFF.md", "docs/nextgen/FINDINGS.md")
RECENT_SEC = 7 * 86400
GRACE_SEC = 60.0


def _staged_files() -> set[str]:
    out = subprocess.check_output(
        ["git", "diff", "--cached", "--name-only"],
        cwd=ROOT,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    return {line.strip().replace("\\", "/") for line in out.splitlines() if line.strip()}


def main() -> int:
    if os.environ.get("SKIP_DOC_GATE") == "1":
        return 0
    art = ROOT / "artifacts"
    if not art.is_dir():
        return 0
    staged = _staged_files()
    if any(doc in staged for doc in DOCS):
        return 0
    doc_mtimes = [(ROOT / doc).stat().st_mtime for doc in DOCS if (ROOT / doc).is_file()]
    if not doc_mtimes:
        return 0
    latest_doc = max(doc_mtimes)
    cutoff = time.time() - RECENT_SEC
    unlogged = []
    for p in art.glob("**/evaluation/receipt.json"):
        mtime = p.stat().st_mtime
        if mtime >= cutoff and mtime > latest_doc + GRACE_SEC:
            unlogged.append(p.relative_to(ROOT).as_posix())
    if unlogged:
        print("[DOC-GATE] 检测到新正式评估回执尚未记入 HANDOFF.md / FINDINGS.md：", flush=True)
        for rel in sorted(unlogged):
            print(f"  - {rel}", flush=True)
        print("请补记 1 行待定线索或正式结论后提交（纯工程小修可设 SKIP_DOC_GATE=1 放行）。", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

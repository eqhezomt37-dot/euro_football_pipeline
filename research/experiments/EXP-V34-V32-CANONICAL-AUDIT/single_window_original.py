"""单窗试跑：当前原终盘底表的 J1 σ=0.008 同源验证。"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

import stage1_canonical as stage1
from model.core.raw_oof_store import RawOOFStore
import run_odds_shift_36w as base36


OUT = Path(__file__).resolve().parent / "outputs" / "single_window_original_summary.json"


def main() -> int:
    t0 = time.perf_counter()
    wids = sorted(RawOOFStore(base36.L0_RAW_DIR).list_windows(base36.L0_MODEL_NAME))
    stage1._init_worker()
    tr, va, raw = stage1._load_window(wids[0])
    print(f"[0/1] 原底表单窗 {wids[0]}：训练 {len(tr):,} 行 / 当前底表 OOF {len(va):,} 行", flush=True)
    result = stage1._run_task((0.008, wids[0], 42, 1, 1, False))
    atom = stage1.task_path(0.008, wids[0], 42)
    if not atom.is_file() or not atom.resolve().is_relative_to(stage1.OUT_DIR.resolve()):
        raise RuntimeError("原底表单窗原子结果未写入隔离目录")
    with np.load(atom) as payload:
        if len(payload["cal_rounds"]) == 0 or int(payload["fit_count"][0]) <= 0:
            raise RuntimeError("原底表单窗训练/校准切片为空")
    summary = {
        "window": wids[0], "seed": 42, "sigma": 0.008,
        "train_rows": int(len(tr)), "valid_rows": int(len(va)),
        "prior_oof_rows": int(len(raw)), "task_result": list(result),
        "output": str(atom.resolve().relative_to(stage1.ROOT.resolve())).replace("\\", "/"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[1/1] 原底表单窗通过；用时={summary['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

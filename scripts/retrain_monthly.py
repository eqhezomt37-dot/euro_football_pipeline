"""本机每月第一个周一统一一键重训 4 套模型底座（严禁在 ECS 2C2G 上运行）。

默认顺序：
1. 重建五大终盘底表、无泄漏早盘 19:00 底表与早盘规范键事件特征表（s_tier_early）
2. 外盘 V3.4 早盘 A 档（F1_tree75 + zpen0.30）与临场主轨（F0_eq6 + zpen0.15 + J1 σ=0.008）
3. 竞彩 JC-V3.3 (lin_avg_06_12_20) + 外盘 ww 胜/双平 (V2_ens_l2_120) + 传统足彩非五大 5 特征温度底座
4. 打印产物 SHA-256 与同步深圳 ECS 一键命令（不做无人值守自动覆盖线上生产权重）。
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BJT = timezone(timedelta(hours=8))


def _run(cmd: list[str], label: str) -> None:
    print(f"[retrain] 开始：{label} -> {' '.join(cmd)}", flush=True)
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    print(f"[retrain] 完成：{label}", flush=True)


def build_commands(
    stamp: str,
    *,
    addons_only: bool = False,
    skip_dataset_rebuild: bool = False,
) -> list[tuple[str, list[str]]]:
    py = [sys.executable, "-B", "-u"]
    cmds: list[tuple[str, list[str]]] = []
    if not addons_only:
        if not skip_dataset_rebuild:
            cmds.append((
                "重建五大终盘底表 (V3 零κ泊松)",
                [*py, "-m", "model.features.build_big5_v2", "--feature-version", "v3", "--kappa-profile", "poisson"],
            ))
            cmds.append((
                "重建无泄漏五大早盘 19:00 底表",
                [*py, "-m", "model.features.early1900_builder"],
            ))
            cmds.append((
                "重建早盘规范键事件特征表 (s_tier_early)",
                [*py, "-m", "model.features.v32_new_features", "--track", "early"],
            ))
        cmds.append((
            "外盘 V3.4 早盘 A 档主轨",
            [*py, "-m", "model.pipelines.train", "--config", "big5.closing_proxy_early.multi.v34_clean-v3.4.0",
             "--kappa-profile", "poisson", "--run-id", f"prod-v34-early-{stamp}"],
        ))
        cmds.append((
            "外盘 V3.4 临场主轨",
            [*py, "-m", "model.pipelines.train", "--config", "big5.closing_proxy_live.multi.v34_clean-v3.4.0",
             "--kappa-profile", "poisson", "--run-id", f"prod-v34-live-{stamp}-j1"],
        ))
    cmds.append((
        "三大新增底座（JC-V3.3 / ww胜双平 / 传足引流）",
        [*py, "-m", "model.pipelines.predict_addons", "--train-all", "--refresh-inputs"],
    ))
    return cmds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--addons-only", action="store_true", help="仅快速重训三大新增底座（耗时取决于历史报价量）")
    ap.add_argument("--skip-dataset-rebuild", action="store_true", help="跳过终盘与早盘 19:00 底表重建（仅刚手动刷完底表时使用）")
    ap.add_argument("--dry-run", action="store_true", help="只打印重训命令，不实际执行")
    args = ap.parse_args(argv)

    stamp = datetime.now(BJT).strftime("%Y%m%d")
    cmds = build_commands(stamp, addons_only=args.addons_only, skip_dataset_rebuild=args.skip_dataset_rebuild)
    if args.dry_run:
        for label, cmd in cmds:
            print(f"[DRY-RUN] {label}: {' '.join(cmd)}")
        return 0
    for label, cmd in cmds:
        _run(cmd, label)
    active = json.loads((ROOT / "model/registry/deployments/active.json").read_text(encoding="utf-8"))
    print("\n[retrain] 当前 active.json addons 指纹：")
    print(json.dumps(active.get("addons") or {}, ensure_ascii=False, indent=2))
    print("\n[retrain] 验收无退化后，请按 docs/线上运维与排障手册.md §3.2 同步产物至 ECS 并 chown football:football。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

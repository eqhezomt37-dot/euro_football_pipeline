"""python -B -m v4 doctor | assets [--verify-hashes] | screen --track early|live_j1|both --run-id NAME"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from v4.contracts import digest_json, read_frozen_active, read_json, validate_plan

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "v4/plans/architecture_screen.json"
ACTIVE = ROOT / "model/registry/deployments/active.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("doctor", "assets", "screen"))
    parser.add_argument("--track", choices=("early", "live_j1", "both"), default="both")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--asset-root", type=Path, default=ROOT,
                        help="assets/screen: 冻结底表、RawOOF 与锁包所在目录")
    parser.add_argument("--verify-hashes", action="store_true", help="assets: 读取资产字节校验 SHA-256")
    args = parser.parse_args()
    asset_root = args.asset_root.expanduser().resolve()
    if args.verify_hashes and args.command != "assets":
        parser.error("--verify-hashes is only valid for assets")
    plan = read_json(args.plan)
    arms = validate_plan(plan)
    # 只允许排版、换行和编码 BOM 不同；实际配置内容仍须严格匹配冻结基线。
    try:
        active, active_raw_sha = read_frozen_active(ACTIVE, plan["active_semantic_sha256"])
    except ValueError as exc:
        raise SystemExit(f"BLOCKED: {exc}") from exc
    products = read_json(ROOT / "v4/products.json")
    if products.get("mode") != "offline_only" or len(products.get("products", {})) != 5:
        raise SystemExit("BLOCKED: unexpected product catalog")
    if args.command == "doctor":
        print(json.dumps({"status": "CONFIG_OK_ONLY", "plan_sha256": digest_json(plan),
                          "active_semantic_sha256": plan["active_semantic_sha256"],
                          "active_raw_sha256": active_raw_sha, "arms": [a.id for a in arms],
                          "products": products["products"],
                          "note": "Does not check local model data or execute tests."},
                         indent=2, ensure_ascii=False))
        return
    tracks = ("early", "live_j1") if args.track == "both" else (args.track,)
    if args.command == "assets":
        from v4.assets import inspect_assets
        report = inspect_assets(asset_root, active, tracks, plan["expected_windows"], verify_hashes=args.verify_hashes)
        report["active_semantic_sha256"] = plan["active_semantic_sha256"]
        report["active_raw_sha256"] = active_raw_sha
        report["plan_sha256"] = digest_json(plan)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["status"] == "BLOCKED":
            raise SystemExit(2)
        return
    if not args.run_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.run_id):
        parser.error("screen requires a unique --run-id")
    from v4.replay import screen
    results = [screen(track, arms, plan, active, asset_root=asset_root) for track in tracks]
    try:
        _, active_raw_sha_end = read_frozen_active(ACTIVE, plan["active_semantic_sha256"])
    except ValueError as exc:
        raise SystemExit(f"BLOCKED: active configuration changed during replay: {exc}") from exc
    root = ROOT / "output" / "v4"
    target = root / args.run_id
    if not target.resolve().is_relative_to(root.resolve()):
        raise SystemExit("invalid output path")
    target.mkdir(parents=True, exist_ok=False)
    report = {"status": "SCREEN_ONLY_NOT_PROMOTABLE", "plan": plan,
              "plan_sha256": digest_json(plan),
              "active_identity": {"semantic_sha256": plan["active_semantic_sha256"],
                                  "raw_sha256_at_start": active_raw_sha,
                                  "raw_sha256_at_end": active_raw_sha_end},
              "tracks": results}
    (target / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                         encoding="utf-8")
    lines = ["# V4 Architecture Screen", "", "**SCREEN_ONLY — not a release verdict.**",
             "", "Equal-K is a diagnostic; fixed old policy is not a fair adaptation.",
             "The 2026-27 reference has already been exposed; do not tune on it.", ""]
    for row in results:
        lines += [f"## {row['track']}", "", "| Arm | Dev IC | Equal-K N / nonloss / pure u | Old policy N / nonloss / pure u / DD |",
                  "|---|---:|---:|---:|"]
        for arm in row["arms"]:
            a, b = arm["bare_equal_k"], arm["old_policy_diagnostic"]
            lines.append(f"| {arm['arm']} | {arm['dev_rank_ic']} | {a['picks']} / {a['unbeaten_rate']}% / {a['pure_unit']} | "
                         f"{b['picks']} / {b['unbeaten_rate']}% / {b['pure_unit']} / {b['pure_unit_dd']} |")
        lines += ["", "Limitations: " + "; ".join(row["limitations"]), ""]
    (target / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"SCREEN_ONLY report: {target}")


if __name__ == "__main__":
    main()

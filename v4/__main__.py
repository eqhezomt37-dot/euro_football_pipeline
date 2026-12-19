"""python -B -m v4 doctor | assets [--verify-hashes] | screen --track early|live_j1|both --run-id NAME"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from v4.contracts import digest_file, digest_json, read_frozen_active, read_json, validate_plan
from v4.manifest import build_run_manifest, write_run_manifest

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "v4/plans/architecture_screen.json"
ACTIVE = ROOT / "model/registry/deployments/active.json"
OUTPUT_ROOT = ROOT / "output/v4"


def _code_identity():
    """记录执行时 HEAD；工作区任意变化都保守标记 dirty。"""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                              capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, check=True,
                               capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "HEAD_UNAVAILABLE_DIRTY_OR_UNKNOWN"
    return f"{head}{'+DIRTY' if dirty else ''}"


def _versions(code_sha, plan_sha, active_sha, receipt=None):
    """填充可证明的 M1.07 身份；未知字段明确标为 N/A。"""
    return {
        "code_sha": code_sha,
        "data_schema": "N/A",
        "data_snapshot": receipt.get("data_snapshot_sha", "N/A") if receipt else "N/A",
        "feature_definition": "N/A",
        "feature_set": "N/A",
        "model_recipe": "N/A",
        "model_artifact": "N/A",
        "fusion_calibration": "N/A",
        "policy": active_sha,
        "evaluation_protocol": plan_sha,
        "product_recipe": "V4 architecture screen",
        "release": "N/A",
    }


def _manifest(run_id, track, status, code_sha, plan_sha, plan_semantic_sha, active_sha,
              plan_path, active_path, products_path, *, receipt=None, error=None,
              output_artifacts=None):
    artifacts = {
        str(plan_path): plan_sha,
        str(active_path): active_sha,
        str(products_path): digest_file(products_path),
    }
    resources = {"track": track, "error": error,
                 "seed_policy": "seed=0; screen replay uses no RNG"}
    artifacts.update(output_artifacts or {})
    if receipt:
        resources["replay_receipt"] = receipt
    return build_run_manifest(
        run_id=f"{run_id}-{track}", research_level="L1", product_id="architecture_screen",
        clock="offline_replay", seed=0, environment={"python": __import__("sys").version,
                                                        "platform": __import__("platform").platform()},
        status=status, versions=_versions(code_sha, plan_semantic_sha, active_sha, receipt), artifacts=artifacts,
        resources=resources,
    )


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
    # 先独占 run-id，避免重复或并发调用触碰 replay 资产。
    root = OUTPUT_ROOT.resolve()
    target = root / args.run_id
    if not target.resolve().is_relative_to(root):
        raise SystemExit("invalid output path")
    target.mkdir(parents=True, exist_ok=False)
    plan_sha = digest_json(plan)
    plan_raw_sha = digest_file(args.plan)
    active_path_sha = active_raw_sha
    products_path = ROOT / "v4/products.json"
    code_sha = _code_identity()
    results = []
    started_tracks = {}
    interrupted = None
    config_blocked = None
    active_raw_sha_end = active_raw_sha
    for track in tracks:
        track_dir = target / track
        track_dir.mkdir()
        started_tracks[track] = track_dir
        write_run_manifest(_manifest(args.run_id, track, "RUNNING", code_sha, plan_raw_sha, plan_sha,
                                     active_path_sha, args.plan.expanduser().resolve(),
                                     ACTIVE.resolve(), products_path.resolve()),
                           track_dir / "manifest.start.json")
        if config_blocked:
            status, receipt = "BLOCKED", None
            row = {"track": track, "run_status": status, "error": config_blocked}
        else:
            try:
                from v4.replay import screen
                row = screen(track, arms, plan, active, asset_root=asset_root)
                status = "COMPLETED"
                receipt = row.get("receipts")
                row["run_status"] = status
            except KeyboardInterrupt as exc:
                status, receipt = "CANCELLED", None
                row = {"track": track, "run_status": status, "error": "KeyboardInterrupt"}
                interrupted = exc
            except Exception as exc:
                status, receipt = "FAILED", None
                row = {"track": track, "run_status": status,
                       "error": f"{type(exc).__name__}: {exc}"}
            if interrupted is None:
                try:
                    _, active_raw_sha_end = read_frozen_active(ACTIVE, plan["active_semantic_sha256"])
                except ValueError as exc:
                    config_blocked = f"active configuration changed during replay: {exc}"
                    active_raw_sha_end = "UNKNOWN_CHANGED"
                    status = "BLOCKED"
                    row["run_status"] = status
                    row["error"] = config_blocked
        results.append(row)
        row["_terminal_status"] = status
        row["_receipt"] = receipt
        if interrupted is not None:
            break
    output_error = None
    try:
        report = {"status": "SCREEN_ONLY_NOT_PROMOTABLE", "plan": plan,
                  "plan_sha256": digest_json(plan),
                  "active_identity": {"semantic_sha256": plan["active_semantic_sha256"],
                                      "raw_sha256_at_start": active_raw_sha,
                                      "raw_sha256_at_end": active_raw_sha_end},
                  "tracks": [{k: v for k, v in row.items() if not k.startswith("_")} for row in results]}
        (target / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        lines = ["# V4 Architecture Screen", "", "**SCREEN_ONLY — not a release verdict.**",
                 "", "Equal-K is a diagnostic; fixed old policy is not a fair adaptation.",
                 "The 2026-27 reference has already been exposed; do not tune on it.", ""]
        for row in results:
            lines += [f"## {row['track']}", ""]
            if row.get("run_status") != "COMPLETED":
                lines += [f"Track status: {row['run_status']}. {row.get('error', '')}", ""]
                continue
            lines += ["| Arm | Dev IC | Equal-K N / nonloss / pure u | Old policy N / nonloss / pure u / DD |",
                      "|---|---:|---:|---:|"]
            for arm in row["arms"]:
                a, b = arm["bare_equal_k"], arm["old_policy_diagnostic"]
                lines.append(f"| {arm['arm']} | {arm['dev_rank_ic']} | {a['picks']} / {a['unbeaten_rate']}% / {a['pure_unit']} | "
                             f"{b['picks']} / {b['unbeaten_rate']}% / {b['pure_unit']} / {b['pure_unit_dd']} |")
            lines += ["", "Limitations: " + "; ".join(row["limitations"]), ""]
        (target / "report.md").write_text("\n".join(lines), encoding="utf-8")
    except Exception as exc:
        output_error = f"output write failed: {type(exc).__name__}: {exc}"
        for row in results:
            if row["_terminal_status"] == "COMPLETED":
                row["_terminal_status"] = "FAILED"
                row["run_status"] = "FAILED"
                row["error"] = output_error
    for row in results:
        output_artifacts = {str(path.resolve()): digest_file(path)
                            for path in (target / "summary.json", target / "report.md") if path.is_file()}
        write_run_manifest(_manifest(
            args.run_id, row["track"], row["_terminal_status"], code_sha, plan_raw_sha, plan_sha,
            active_path_sha, args.plan.expanduser().resolve(), ACTIVE.resolve(), products_path.resolve(),
            receipt=row["_receipt"], error=row.get("error"), output_artifacts=output_artifacts,
        ), started_tracks[row["track"]] / "manifest.terminal.json")
    if output_error:
        print(f"SCREEN_ONLY receipt: {target}; {output_error}")
    else:
        print(f"SCREEN_ONLY report: {target}")
    if interrupted is not None:
        raise interrupted
    if any(row.get("run_status") != "COMPLETED" for row in results):
        raise SystemExit(2)


if __name__ == "__main__":
    main()

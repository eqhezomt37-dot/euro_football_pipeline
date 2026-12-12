"""安全清理过期运行日志、scratch 与可重建缓存。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from model.core.cache_store import file_sha256


def verify_referenced_artifacts(root: Path) -> list[str]:
    """校验正式 run manifest 中登记的文件存在且内容哈希一致。"""
    errors = []
    run_root = root / "model" / "artifacts" / "runs"
    for manifest_path in run_root.glob("*/artifacts_manifest.json"):
        try:
            records = json.loads(manifest_path.read_text(encoding="utf-8")).get("artifacts", [])
        except (OSError, json.JSONDecodeError):
            continue
        for item in records:
            uri = item.get("uri", "")
            if not uri.startswith("model/artifacts/runs/"):
                continue
            target = root / Path(uri)
            if not target.is_file() or file_sha256(target) != item.get("sha256"):
                errors.append(f"正式产物缺失或哈希不符：{target}")
    # 研究结果若保存了保险箱路径，确认对应文件仍在。
    for result_path in (root / "research" / "experiments").glob("*/result.json"):
        try:
            data = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for value in _strings(data):
            marker = "model/artifacts/runs/"
            if marker in value:
                target = root / value[value.index(marker):].replace("\\\\", "/")
                if not target.is_file():
                    errors.append(f"研究结果引用的正式产物缺失：{target}")
    active_path = root / "model" / "registry" / "deployments" / "active.json"
    if active_path.is_file():
        try:
            active = json.loads(active_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"active.json 读取失败：{exc}")
        else:
            if isinstance(active, dict):
                packages = active.get("packages") or {}
                for role, entry in (packages.items() if isinstance(packages, dict) else ()):
                    rel = entry.get("package_path") if isinstance(entry, dict) else None
                    if not rel:
                        continue
                    target = (root / str(rel)).resolve()
                    expected_sha = str(entry.get("package_sha256") or "")
                    if not target.is_file() or (expected_sha and file_sha256(target) != expected_sha):
                        errors.append(f"active.json 锁定模型包缺失或哈希不符（{role}）：{target}")
                prob_head = active.get("prob_head_path")
                if prob_head:
                    head_target = (root / str(prob_head)).resolve()
                    if not head_target.is_file():
                        errors.append(f"active.json 锁定概率头缺失：{head_target}")
    return errors


def _strings(value):
    """递归读取研究 JSON 中的显式路径字符串。"""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _active_lease_paths(root: Path) -> set[Path]:
    """读取缓存租约并收集被保护的目录或文件。"""
    protected = set()
    lease_dir = root / "model" / "artifacts" / "cache" / ".leases"
    if lease_dir.is_dir():
        protected.add(lease_dir.resolve())
        for lease in lease_dir.glob("*.lease.json"):
            protected.add(lease.resolve())
            try:
                protected.update(Path(item).resolve() for item in json.loads(lease.read_text(encoding="utf-8")).get("target_paths", []))
            except (OSError, json.JSONDecodeError):
                protected.add(lease.resolve())
    # 研究结果中仍显式引用的缓存产物暂时保留，避免历史证据断链。
    for result_path in (root / "research" / "experiments").glob("*/result.json"):
        try:
            data = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for value in _strings(data):
            marker = "model/artifacts/cache/"
            if marker in value:
                protected.add((root / value[value.index(marker):].replace("\\\\", "/")).resolve())
    return protected


def _is_protected(path: Path, root: Path) -> bool:
    """显式保护真实数据、权重、历史研究与预测产物。"""
    relative = path.relative_to(root).as_posix().lower()
    parts = relative.split("/")
    name = parts[-1]
    return (
        relative.startswith("data/europe_football.sqlite3")
        or relative.startswith("data/reference/")
        or relative.startswith("model/artifacts/weights/")
        or relative == "model/artifacts/runs" or relative.startswith("model/artifacts/runs/")
        or relative == "model/registry" or relative.startswith("model/registry/")
        or relative == "model/artifacts/cache/.leases" or relative.startswith("model/artifacts/cache/.leases/")
        or relative == "model/artifacts/cache/builder_ckpt"
        or relative.startswith("model/artifacts/cache/builder_ckpt/")
        or "research" in parts
        or "predictions" in parts
        or name.startswith("prediction")
    )


def _candidates(root: Path, cutoff: float, max_node_cache_bytes: int | None = None) -> list[Path]:
    # 候选目录固定为可重建区域，清理逻辑不会遍历整个仓库。
    runtime = root / "data" / "runtime"
    cache_roots = [root / "model" / "artifacts" / "cache"]
    scratch_roots = [runtime / "scratch", runtime / "_pytest_tmp"]
    candidates = []
    if runtime.exists():
        for path in runtime.glob("*.log"):
            if path.is_file() and path.stat().st_mtime < cutoff:
                candidates.append(path)
        for pattern in ("*.tmp", "*.temp"):
            for path in runtime.glob(pattern):
                if path.is_file() and path.stat().st_mtime < cutoff:
                    candidates.append(path)
    node_root = root / "model" / "artifacts" / "cache" / "v2_nodes"
    paired_nodes: list[tuple[float, int, tuple[Path, ...]]] = []
    if node_root.is_dir():
        for joblib_path in node_root.rglob("*.joblib"):
            manifests = [path for path in (joblib_path.with_suffix(".manifest.json"),
                                            joblib_path.with_suffix(".json")) if path.is_file()]
            if not manifests:
                continue
            pair = (joblib_path, *manifests)
            newest = max(path.stat().st_mtime for path in pair)
            size = sum(path.stat().st_size for path in pair)
            paired_nodes.append((newest, size, pair))
            # 同时识别当前 manifest 和旧 JSON；没有配套清单的孤立权重保持原样。
        if max_node_cache_bytes is not None and sum(size for _, size, _ in paired_nodes) > max_node_cache_bytes:
            total = sum(size for _, size, _ in paired_nodes)
            for _, size, pair in sorted(paired_nodes):
                if total <= max_node_cache_bytes:
                    break
                candidates.extend(pair)
                total -= size
        else:
            for mtime, _, pair in paired_nodes:
                if all(path.stat().st_mtime < cutoff for path in pair):
                    candidates.extend(pair)

    for directory in (*cache_roots, *scratch_roots):
        if directory.exists():
            for path in directory.rglob("*"):
                if (path.is_file() and path.stat().st_mtime < cutoff
                        and not (node_root in path.parents or path == node_root)):
                    candidates.append(path)
    leased = _active_lease_paths(root)
    def is_leased(path: Path) -> bool:
        resolved = path.resolve()
        return any(resolved == item or item in resolved.parents or resolved in item.parents for item in leased)
    return sorted(path for path in set(candidates) if not _is_protected(path, root) and not is_leased(path))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2], help="仓库根目录")
    parser.add_argument("--keep-days", type=int, default=14)
    parser.add_argument("--max-node-cache-gb", type=float, default=None,
                        help="可选 v2_nodes 容量上限；超限时按最旧完整文件对预览或清理")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true", help="仅预览（默认）")
    action.add_argument("--apply", action="store_true", help="执行删除")
    args = parser.parse_args(argv)
    if args.keep_days < 0:
        parser.error("--keep-days 必须大于或等于 0")
    if args.max_node_cache_gb is not None and args.max_node_cache_gb < 0:
        parser.error("--max-node-cache-gb 必须大于或等于 0")
    root = args.root.resolve()
    reference_errors = verify_referenced_artifacts(root)
    if reference_errors:
        raise RuntimeError("清理前正式引用完整性校验失败：" + "；".join(reference_errors))
    cutoff = (datetime.now().astimezone() - timedelta(days=args.keep_days)).timestamp()
    max_bytes = int(args.max_node_cache_gb * 1024 ** 3) if args.max_node_cache_gb is not None else None
    candidates = _candidates(root, cutoff, max_bytes)
    total_bytes = sum(path.stat().st_size for path in candidates)
    for path in candidates:
        print(f"{'删除' if args.apply else '预览'}：{path}")
        if args.apply:
            path.unlink()
    if args.apply:
        reference_errors = verify_referenced_artifacts(root)
        if reference_errors:
            raise RuntimeError("清理后正式引用完整性校验失败：" + "；".join(reference_errors))
        for directory in (root / "data" / "runtime" / "scratch", root / "data" / "runtime" / "_pytest_tmp", root / "model" / "artifacts" / "cache"):
            if directory.exists():
                for child in sorted(directory.rglob("*"), reverse=True):
                    if child.is_dir() and not _is_protected(child, root) and not any(child.iterdir()):
                        child.rmdir()
    print(f"共找到 {len(candidates)} 个待清理文件，合计 {total_bytes:,} 字节。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

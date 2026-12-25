"""只读资产预检：不加载 Parquet/joblib、不访问主库、不训练。"""
from __future__ import annotations

from pathlib import Path
import re

from infrastructure.contracts import digest_file, read_json


_RAW_PARTS = ("valid_raw", "cal_tail_raw")

# 冻结双轨的资产身份由预检和逐窗回放共用，禁止回退到旧底表。
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DATASETS_DIR = _PROJECT_ROOT / "model" / "artifacts" / "datasets"
EARLY_OOF_DIR = _PROJECT_ROOT / "research/experiments/EXP-V33-CLEAN-REBASE/raw_oof_early"
EARLY_NAME = "CLEAN_EARLY_1900"
EARLY_DS = _DATASETS_DIR / "big5_v32_early1900_dataset.parquet"
J1_OOF_DIR = _PROJECT_ROOT / "research/experiments/EXP-V33-ODDS-SHIFT/raw_oof_j1"
J1_NAME = "J1_CLOSING_on_CLOSING"
J1_DS = _DATASETS_DIR / "big5_v32_dataset.parquet"


def baseline_oof_paths(track: str, root: Path = _PROJECT_ROOT) -> tuple[Path, str, Path]:
    """按相同相对路径访问不同独立工作树；不允许回退退役底表。"""
    root = Path(root).expanduser().resolve()
    if track == "early":
        directory, name, dataset = EARLY_OOF_DIR, EARLY_NAME, EARLY_DS
    elif track == "live_j1":
        directory, name, dataset = J1_OOF_DIR, J1_NAME, J1_DS
    else:
        raise ValueError(f"unsupported frozen baseline track: {track}")
    return root / directory.relative_to(_PROJECT_ROOT), name, root / dataset.relative_to(_PROJECT_ROOT)


def _file_receipt(root: Path, path: Path, verify: bool, expected: str | None = None) -> dict:
    row = {"path": path.relative_to(root).as_posix(), "status": "PRESENT_ONLY"}
    if expected is not None:
        row["expected_sha256"] = expected
    if not path.is_file():
        return {**row, "status": "MISSING"}
    try:
        row["bytes"] = path.stat().st_size
        if not row["bytes"]:
            return {**row, "status": "INVALID", "error": "empty file"}
        if verify:
            row["sha256"] = digest_file(path)
            row["status"] = "HASHED" if expected is None else (
                "HASH_OK" if row["sha256"] == expected else "HASH_MISMATCH"
            )
    except OSError as exc:
        return {**row, "status": "INVALID", "error": str(exc)}
    return row


def _ok(row: dict) -> bool:
    return row["status"] in ("PRESENT_ONLY", "HASHED", "HASH_OK")


def validate_window_metadata(meta: dict, model_name: str, window: str) -> None:
    """两种收据的共同结构门禁；不打开文件，也不代替 replay 的逐窗验字节。"""
    if (meta.get("schema_ver") != 2 or not meta.get("generation_id")
            or meta.get("window_id") != window or meta.get("model_name") != model_name):
        raise ValueError(f"{model_name}/{window}: wrong metadata identity or generation")
    if not meta.get("components") or not meta.get("train_cutoff_utc"):
        raise ValueError("missing components or cutoff")
    for key, minimum in (("valid_row_count", 0), ("cal_row_count", 1)):
        if type(meta.get(key)) is not int or meta[key] < minimum:
            raise ValueError(f"invalid {key}")
    for key in ("data_snapshot_sha", "protocol_sha"):
        if not isinstance(meta.get(key), str) or not meta[key]:
            raise ValueError("missing data/protocol identity")
    for part in _RAW_PARTS:
        key = part + "_sha256"
        if not isinstance(meta.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", meta[key]):
            raise ValueError(f"missing or invalid {key}")


def _inspect_track(root: Path, track: str, expected_windows: int, verify: bool) -> dict:
    oof_dir, name, dataset = baseline_oof_paths(track, root)
    model_dir = oof_dir / name
    ds = _file_receipt(root, dataset, verify)
    windows = []
    errors = []
    identities = set()
    # 与 RawOOFStore.list_windows 一致，以正式 metadata 为窗口凭证；另报未提交的 raw 文件。
    if model_dir.is_dir():
        try:
            directories = sorted(model_dir.iterdir())
        except OSError as exc:
            directories = []
            errors.append(f"cannot list RawOOF directory: {exc}")
        for directory in directories:
            if not directory.is_dir():
                continue
            meta_path = directory / "metadata.json"
            if not meta_path.is_file():
                if any((directory / f"{part}.parquet").exists() for part in _RAW_PARTS):
                    errors.append(f"{directory.name}: raw files without metadata")
                continue
            item = {"window": directory.name, "files": []}
            windows.append(item)
            try:
                meta = read_json(meta_path)
                validate_window_metadata(meta, name, directory.name)
                if not {"views", "cal_rounds", "fit_count"}.issubset(meta):
                    raise ValueError("incomplete schema v2 window metadata")
                pair = (meta["data_snapshot_sha"], meta["protocol_sha"])
                identities.add(pair)
                item.update({"data_snapshot_sha": pair[0], "protocol_sha": pair[1],
                             "train_cutoff_utc": meta["train_cutoff_utc"],
                             "valid_rows": meta["valid_row_count"], "cal_rows": meta["cal_row_count"]})
                for n in _RAW_PARTS:
                    expected = meta[n + "_sha256"]
                    receipt = _file_receipt(root, directory / (n + ".parquet"), verify, expected)
                    item["files"].append(receipt)
                    if not _ok(receipt):
                        errors.append(f"{directory.name}: {n} {receipt['status']}")
            except (ValueError, OSError) as exc:
                errors.append(f"{directory.name}: {exc}")
    if not _ok(ds):
        errors.append(f"dataset {ds['status']}")
    if not model_dir.is_dir():
        errors.append("RawOOF directory missing")
    if len(windows) != expected_windows:
        errors.append(f"expected {expected_windows} windows, found {len(windows)}")
    if len(identities) > 1:
        errors.append("mixed data/protocol identities")
    return {"track": track, "dataset": ds, "raw_oof": model_dir.relative_to(root).as_posix(),
            "expected_windows": expected_windows, "window_count": len(windows),
            "windows": windows, "errors": errors}


def _inspect_packages(root: Path, active: dict, verify: bool) -> list[dict]:
    result = []
    # 只读取冻结 active 中既有锁包路径与哈希，绝不加载 pickle/joblib。
    for section, names in (
        ("packages", ("prod", "prod_live", "rollback_target")),
        ("addons", ("ww_win_dd", "jc_big5_2x1", "zc_leadgen")),
    ):
        for role in names:
            entry = active.get(section, {}).get(role, {})
            relative = Path(str(entry.get("package_path") or ""))
            expected = entry.get("package_sha256")
            if (relative == Path(".") or relative.is_absolute() or ".." in relative.parts
                    or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected)):
                result.append({"role": role, "status": "INVALID", "error": "missing or invalid package lock"})
                continue
            result.append({"role": role, **_file_receipt(root, root / relative, verify, expected)})
    return result


def inspect_assets(root: Path, active: dict, tracks: tuple[str, ...], expected_windows: int,
                   *, verify_hashes: bool = False) -> dict:
    """仅证明预检范围；真实 Parquet 行数/数值及独立实单 A/A 仍由后续验收负责。"""
    # 资产根可位于另一工作树；解析后统一作为只读路径基准。
    root = Path(root).expanduser().resolve()
    track_rows = [_inspect_track(root, track, expected_windows, verify_hashes) for track in tracks]
    packages = _inspect_packages(root, active, verify_hashes)
    blocked = any(row["errors"] for row in track_rows) or any(not _ok(row) for row in packages)
    return {"status": "BLOCKED" if blocked else (
                "HASH_PRECHECK_ONLY" if verify_hashes else "PRESENCE_PRECHECK_ONLY"),
            "verify_hashes": verify_hashes, "tracks": track_rows, "packages": packages,
            "note": "Dataset hashes are receipts, not pinned identities. No model deserialization, "
                    "Parquet read, training, database access, or A/A validation."}

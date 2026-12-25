"""V4 配置与正式运行收据的内容身份。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import TYPE_CHECKING, Any, Mapping

import yaml

if TYPE_CHECKING:
    import pandas as pd

from infrastructure.contracts import digest_file, digest_json, season_is_exposed

# 只登记晋级收据的格式，历史实验执行器不参与清单加载。
CHECKS = (
    "01 初筛与决赛预算",
    "02 完整双 seed",
    "03 稳定邻域",
    "04 产品主尺 / 覆盖",
    "05 Dev 与压测隔离",
    "06 分层回执",
)


@dataclass(frozen=True)
class Finding:
    check: str
    verdict: str
    detail: str


@dataclass(frozen=True)
class Decision:
    product: str
    candidate: str
    verdict: str
    findings: tuple[Finding, ...]


# D36 的 V01–V12 是互相独立的身份维度；未知/不适用必须显式写 N/A。
VERSION_FIELDS = (
    "code_sha", "data_schema", "data_snapshot", "feature_definition",
    "feature_set", "model_recipe", "model_artifact", "fusion_calibration",
    "policy", "evaluation_protocol", "product_recipe", "release",
)
RESEARCH_LEVELS = frozenset(("L0", "L1", "L2", "L3", "L4"))
RUN_STATUSES = frozenset(("RUNNING", "COMPLETED", "FAILED", "BLOCKED", "CANCELLED"))
ACCOUNTING_MODES = frozenset(("historical_parity", "causal_fixed", "read_only_stress"))
_LEGACY_MODE = "legacy_unspecified"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _check_yaml_duplicates(node: yaml.Node) -> None:
    """在安全构造 YAML 前检查每个映射的重复键（包括嵌套映射）。"""
    if isinstance(node, yaml.MappingNode):
        seen = set()
        for key, value in node.value:
            identity = (key.tag, getattr(key, "value", None))
            if identity in seen:
                raise ValueError(f"duplicate YAML key: {getattr(key, 'value', key)}")
            seen.add(identity)
            _check_yaml_duplicates(key)
            _check_yaml_duplicates(value)
    elif isinstance(node, yaml.SequenceNode):
        for child in node.value:
            _check_yaml_duplicates(child)


def _check_finite(value: Any) -> None:
    """拒绝 YAML 的 .nan/.inf，避免非 JSON 数值进入身份计算。"""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite YAML number")
    if isinstance(value, dict):
        for key, item in value.items():
            _check_finite(key)
            _check_finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _check_finite(item)


def load_strict_yaml(path: str | Path) -> tuple[Any, str]:
    """安全读取 YAML，并返回内容及规范 JSON 语义 SHA-256。"""
    raw = Path(path).read_text(encoding="utf-8-sig")
    # compose 同样使用 SafeLoader，可在 safe_load 构造前检查重复键。
    node = yaml.compose(raw, Loader=yaml.SafeLoader)
    if node is not None:
        _check_yaml_duplicates(node)
    value = yaml.safe_load(raw)
    _check_finite(value)
    try:
        semantic_sha = digest_json(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"YAML is not finite JSON data: {exc}") from exc
    return value, semantic_sha


@dataclass(frozen=True)
class RunManifest:
    """正式运行的冻结身份、执行状态与可复现资产引用。"""

    run_id: str
    research_level: str
    product_id: str
    clock: str
    seed: int
    environment: Mapping[str, Any]
    status: str
    versions: Mapping[str, str]
    artifacts: Mapping[str, str]
    resources: Mapping[str, Any]
    tuning_seasons: tuple[str, ...] = ()
    manifest_sha256: str = ""
    accounting_mode: str = _LEGACY_MODE
    artifact_stage: str = "unreviewed"
    finalist_gate: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        """提供可序列化副本；tuple 转为 JSON 数组。"""
        result = asdict(self)
        result["tuning_seasons"] = list(self.tuning_seasons)
        return result


def _identity_payload(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in manifest.items() if key != "manifest_sha256"}


def _require_finalist_gate(value: Mapping[str, Any]) -> None:
    """只接受本产品、本候选的六项 PASS 收据；单个状态字符串不算证据。"""
    if value["research_level"] in {"L0", "L1"}:
        raise ValueError("L0/L1 screening runs cannot be promoted")
    if value["status"] != "COMPLETED":
        raise ValueError("only COMPLETED runs can be promoted")
    if any(season_is_exposed(season) for season in value.get("tuning_seasons", ())):
        raise ValueError("26/27 exposed tuning season cannot be used for promotion")
    if value["accounting_mode"] not in {"historical_parity", "causal_fixed"}:
        raise ValueError("finalist_gate requires an explicit non-stress accounting_mode")
    gate = value["finalist_gate"]
    if (not isinstance(gate, Mapping) or gate.get("verdict") != "PASS"
            or gate.get("product") != value["product_id"]
            or gate.get("candidate") != value["versions"]["model_recipe"]):
        raise ValueError("missing or mismatched PASS finalist_gate")
    rows = gate.get("findings")
    if (not isinstance(rows, (list, tuple)) or not rows
            or any(not isinstance(row, Mapping) or row.get("verdict") != "PASS"
                   or row.get("check") not in CHECKS for row in rows)
            or {row["check"] for row in rows} != set(CHECKS)):
        raise ValueError("finalist_gate requires all six passing checks")


def _validate_fields(manifest: Mapping[str, Any], *, require_sha: bool) -> None:
    required = RunManifest.__dataclass_fields__.keys() - {"tuning_seasons"}
    missing = required - set(manifest)
    unknown = set(manifest) - required - {"tuning_seasons"}
    if unknown:
        raise ValueError(f"unknown manifest fields: {sorted(unknown)}")
    if missing:
        raise ValueError(f"missing manifest fields: {sorted(missing)}")
    for field in ("run_id", "product_id", "clock"):
        if not isinstance(manifest[field], str) or not manifest[field].strip():
            raise ValueError(f"invalid {field}")
    if manifest["research_level"] not in RESEARCH_LEVELS:
        raise ValueError("invalid research_level")
    if manifest["status"] not in RUN_STATUSES:
        raise ValueError("invalid status")
    if isinstance(manifest["seed"], bool) or not isinstance(manifest["seed"], int):
        raise ValueError("seed must be an integer")
    for field in ("environment", "resources"):
        if not isinstance(manifest[field], Mapping):
            raise ValueError(f"{field} must be an object")
    # resources 是执行开销，不得在扩展字典里再塞第二份晋级状态/账本。
    if {"accounting_mode", "artifact_stage", "frozen", "promoted", "finalist_gate"} & manifest["resources"].keys():
        raise ValueError("reserved lifecycle fields in resources")
    versions = manifest["versions"]
    if not isinstance(versions, Mapping) or set(versions) != set(VERSION_FIELDS):
        raise ValueError("versions must contain exactly all V01–V12 fields")
    if any(not isinstance(value, str) or not value.strip() for value in versions.values()):
        raise ValueError("version identities must be non-empty strings; use N/A when not applicable")
    artifacts = manifest["artifacts"]
    if not isinstance(artifacts, Mapping):
        raise ValueError("artifacts must map paths to SHA-256 values")
    for path, sha in artifacts.items():
        if not isinstance(path, str) or not path.strip() or not isinstance(sha, str) or not _SHA256.fullmatch(sha):
            raise ValueError("each artifact must map a path to a lowercase SHA-256")
    seasons = manifest.get("tuning_seasons", ())
    if not isinstance(seasons, (list, tuple)) or any(not isinstance(item, str) for item in seasons):
        raise ValueError("tuning_seasons must be a list of season strings")
    if manifest["accounting_mode"] not in (*ACCOUNTING_MODES, _LEGACY_MODE):
        raise ValueError("invalid accounting_mode")
    if manifest["artifact_stage"] not in ("unreviewed", "frozen", "promoted"):
        raise ValueError("invalid artifact_stage")
    if manifest["artifact_stage"] != "unreviewed":
        if not artifacts:
            raise ValueError("marked artifact requires artifact bytes identity")
        _require_finalist_gate(manifest)
    if require_sha and not _SHA256.fullmatch(manifest["manifest_sha256"] or ""):
        raise ValueError("manifest_sha256 must be a lowercase SHA-256")


def build_run_manifest(*, run_id: str, research_level: str, product_id: str, clock: str,
                       seed: int, environment: Mapping[str, Any], status: str,
                       versions: Mapping[str, str], artifacts: Mapping[str, str],
                       resources: Mapping[str, Any], tuning_seasons=(),
                       accounting_mode: str = _LEGACY_MODE, artifact_stage: str = "unreviewed",
                       finalist_gate: Decision | None = None) -> RunManifest:
    """校验运行字段并计算不含自身哈希的规范语义身份。"""
    if finalist_gate is not None and not isinstance(finalist_gate, Decision):
        raise ValueError("finalist_gate must be a Decision from assess_finalist")
    result = RunManifest(run_id, research_level, product_id, clock, seed, dict(environment),
                         status, dict(versions), dict(artifacts), dict(resources),
                         tuple(tuning_seasons), "", accounting_mode, artifact_stage,
                         asdict(finalist_gate) if finalist_gate is not None else None)
    # 一次深拷贝同时隔离输入和计算指纹；tuple 与 list 表示同一个 JSON 数组。
    payload = asdict(result)
    _validate_fields(payload, require_sha=False)
    payload["manifest_sha256"] = digest_json(_identity_payload(payload))
    return RunManifest(**payload)


def build_experiment_manifest(*, accounting_mode: str, **kwargs: Any) -> RunManifest:
    """新实验与复刻必走显式账本；老调用的未声明收据不能冒充其中任何一个账本。"""
    if accounting_mode not in ACCOUNTING_MODES:
        raise ValueError("experiment manifest requires explicit accounting_mode")
    return build_run_manifest(accounting_mode=accounting_mode, **kwargs)


def validate_run_manifest(manifest: RunManifest | Mapping[str, Any]) -> dict[str, Any]:
    """校验收据字段及其规范语义哈希，返回字典副本。"""
    value = manifest.to_dict() if isinstance(manifest, RunManifest) else dict(manifest)
    _validate_fields(value, require_sha=True)
    expected = digest_json(_identity_payload(value))
    if value["manifest_sha256"] != expected:
        raise ValueError("manifest semantic SHA-256 mismatch")
    return value


def validate_artifact_bytes(path: Path, expected_sha: str) -> None:
    """对比预期字节身份；存在性不能证明可复用。"""
    if (not isinstance(expected_sha, str) or not _SHA256.fullmatch(expected_sha)
            or not path.is_file() or digest_file(path) != expected_sha):
        raise ValueError(f"missing or changed artifact: {path}")


def verify_oof_receipt_bytes_and_scope(
    path: Path, receipt_path: Path, *, allow_legacy: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """验真 OOF 字节，再读取候选行并核对回执签发的范围。"""
    import pandas as pd

    if not receipt_path.is_file() or not path.is_file():
        raise ValueError(f"missing OOF parquet or receipt: {path.name}")
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f"invalid OOF receipt JSON: {receipt_path.name}") from exc
    if not isinstance(receipt, dict):
        raise ValueError(f"invalid OOF receipt: {receipt_path.name}")
    status = receipt.get("status", "DONE" if allow_legacy else None)
    # 旧六格无 status/rows，部分历史复用回执标记为 SKIPPED_REUSE。
    if status != "DONE" and not (allow_legacy and status == "SKIPPED_REUSE"):
        raise ValueError(f"OOF receipt is not DONE: {path.name}")
    identity = receipt.get("identity")
    if not isinstance(identity, dict) or any(
        not isinstance(identity.get(key), str) or not identity[key].strip()
        for key in ("track", "data_sha256", "config_sha256")
    ):
        raise ValueError(f"incomplete OOF receipt identity: {path.name}")
    seeds = identity.get("seeds")
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or seed < 0 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError(f"invalid OOF receipt seeds: {path.name}")
    validate_artifact_bytes(path, receipt.get("oof_sha256"))
    frame = pd.read_parquet(path)
    rows = receipt.get("rows", len(frame) if allow_legacy else None)
    if (type(rows) is not int or rows != len(frame) or frame.empty
            or "window_id" not in frame or frame.window_id.isna().any()
            or sorted(frame.window_id.unique()) != identity.get("windows")):
        raise ValueError(f"receipt rows/windows mismatch: {path.name}")
    return frame, receipt


def validate_reuse_manifest(manifest: Mapping[str, Any], expected: RunManifest,
                            outputs: Mapping[Path, str]) -> dict[str, Any]:
    """只接受指定运行/轨道、干净代码和同输入的已完成筛选收据。"""
    value = validate_run_manifest(manifest)
    start = expected.to_dict()
    for key in ("run_id", "research_level", "product_id", "clock", "seed", "environment", "accounting_mode", "artifact_stage"):
        if value[key] != start[key]:
            raise ValueError(f"reuse manifest identity mismatch: {key}")
    if value["status"] != "COMPLETED" or value["resources"].get("track") != start["resources"]["track"]:
        raise ValueError("reuse requires a COMPLETED receipt for the requested track")
    if not re.fullmatch(r"[0-9a-f]{40}", start["versions"]["code_sha"]):
        raise ValueError("reuse requires a clean and known code SHA")
    # data_snapshot 来自已消费窗口，随后由 replay 逐窗重验；未知版本维度也必须一致。
    for key in VERSION_FIELDS:
        if key != "data_snapshot" and value["versions"][key] != start["versions"][key]:
            raise ValueError(f"stale reuse version: {key}")
    expected_artifacts = dict(start["artifacts"])
    expected_artifacts.update({str(path): sha for path, sha in outputs.items()})
    if value["artifacts"] != expected_artifacts:
        raise ValueError("stale reuse artifact paths or SHA-256")
    return value


def write_run_manifest(manifest: RunManifest | Mapping[str, Any], path: str | Path) -> Path:
    """原子创建冻结 JSON 收据；目标已存在时绝不覆盖。"""
    value = validate_run_manifest(manifest)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as stream:
            temp_name = stream.name
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        # 同目录硬链接提供原子且不可覆盖的创建语义。
        os.link(temp_name, target)
    except FileExistsError as exc:
        raise FileExistsError(f"frozen manifest already exists: {target}") from exc
    finally:
        if temp_name is not None:
            Path(temp_name).unlink(missing_ok=True)
    return target


def validate_promotion_eligibility(manifest: RunManifest | Mapping[str, Any]) -> dict[str, Any]:
    """D15 正式晋级门禁：快筛、暴露赛季、身份或状态不完整均拒绝。"""
    value = validate_run_manifest(manifest)
    _require_finalist_gate(value)
    return value

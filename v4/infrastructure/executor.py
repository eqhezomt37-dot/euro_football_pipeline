"""V4 离线研究执行骨架：冻结逐窗身份，训练与下游回执分离。"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath
import re
import tempfile
from types import MappingProxyType
from typing import Callable, Mapping

from v4.data.clock import fixture_int64, guard_research_season, utc_time, validate_research_role
from v4.infrastructure.contracts import digest_file, digest_json, read_json
from v4.infrastructure.manifest import (
    RunManifest, build_run_manifest, validate_artifact_bytes, validate_run_manifest,
    write_run_manifest,
)

_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_SHA = re.compile(r"[0-9a-f]{64}")
_FIT_VERSIONS = ("data_schema", "feature_definition", "feature_set", "model_recipe")
_FIT_ROLES = {"model", "raw_oof", "cal_tail"}


class WindowStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    SKIPPED_REUSE = "SKIPPED_REUSE"


def _name(value: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("expected a lowercase run, window or role identifier")
    return value


@dataclass(frozen=True)
class FixtureScope:
    """按实际消费场次声明 UTC 开球与赛季；哈希只认证声明，不证明源表完备。"""

    fixture_id: int
    kickoff_at: datetime
    season: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "fixture_id", fixture_int64(self.fixture_id))
        object.__setattr__(self, "kickoff_at", utc_time(self.kickoff_at, "kickoff_at"))
        if not isinstance(self.season, str) or not self.season:
            raise ValueError("fixture scope requires a season identity")

    def identity(self) -> tuple[int, str, str]:
        # 仅在 JSON 边界转换；运算时仍用显式 Int64。
        return int(self.fixture_id), self.kickoff_at.isoformat(), self.season


@dataclass(frozen=True)
class WindowSpec:
    """fit_inputs 是拟合和生成 RawOOF/标尺尾部实际消费的冻结文件。"""

    window_id: str
    fit_inputs: Mapping[str, str]
    evaluation_inputs: Mapping[str, str] = field(default_factory=dict)
    fit_fixtures: tuple[FixtureScope, ...] = ()
    evaluation_fixtures: tuple[FixtureScope, ...] = ()

    def __post_init__(self) -> None:
        _name(self.window_id)
        for attr in ("fit_fixtures", "evaluation_fixtures"):
            rows = tuple(getattr(self, attr))
            if not all(isinstance(row, FixtureScope) for row in rows):
                raise ValueError("expected FixtureScope declarations")
            if len({row.fixture_id for row in rows}) != len(rows):
                raise ValueError("duplicate fixture in window scope")
            object.__setattr__(self, attr, rows)
        for attr in ("fit_inputs", "evaluation_inputs"):
            files = dict(getattr(self, attr))
            if attr == "fit_inputs" and not files:
                raise ValueError("fit_inputs requires frozen file identities")
            for name, sha in files.items():
                if (not isinstance(name, str) or not Path(name).is_absolute()
                        or not isinstance(sha, str) or not _SHA.fullmatch(sha)):
                    raise ValueError("input artifacts must use absolute paths and SHA-256")
            object.__setattr__(self, attr, MappingProxyType(files))


@dataclass(frozen=True)
class ResearchPlan:
    """L0–L4 只声明研究等级；逐窗完成不代表通过真实晋级/发布门禁。"""

    manifest: RunManifest
    windows: tuple[WindowSpec, ...]
    fit_code_sha256: str  # 拟合、预测原始分数、生成标尺尾部的代码内容身份。
    role: str = "train"
    # 只读压测只能取已有的、账本标记明确的历史拟合缓存，不能新生成。
    frozen_fit_accounting_mode: str | None = None


@dataclass(frozen=True)
class WindowResult:
    window_id: str
    status: WindowStatus
    fit_reused: bool
    manifest: Path


OutputFiles = Mapping[str, str]  # 角色 → 本次输出目录内的相对文件名
Fit = Callable[[WindowSpec, int, Path], OutputFiles]
Evaluate = Callable[[WindowSpec, int, Mapping[str, Path], Path], OutputFiles]


def _read_plan(plan: ResearchPlan):
    base = validate_run_manifest(plan.manifest)
    _name(base["run_id"])
    if base["status"] != "RUNNING":
        raise ValueError("research declaration must be RUNNING")
    # tuning_seasons 始终是选择用的数据；只读角色也不能把暴露季列在其中。
    validate_research_role(plan.role)  # 在任何回调前检验角色
    for season in base["tuning_seasons"]:
        guard_research_season(role="select_params", season=season)
    if "accounting_mode" in base and ((base["accounting_mode"] == "read_only_stress") != (plan.role == "read_only_stress")):
        raise ValueError("read_only_stress accounting requires read_only_stress role")
    if plan.role == "read_only_stress" and "accounting_mode" in base and plan.frozen_fit_accounting_mode is None:
        raise ValueError("read_only_stress requires frozen fit accounting mode")
    if plan.frozen_fit_accounting_mode is not None and (
        plan.role != "read_only_stress" or plan.frozen_fit_accounting_mode not in
        {"historical_parity", "causal_fixed", "legacy_unspecified"}
    ):
        raise ValueError("invalid read_only_stress frozen fit accounting mode")
    if not isinstance(plan.fit_code_sha256, str) or not _SHA.fullmatch(plan.fit_code_sha256):
        raise ValueError("fit_code_sha256 must identify the fit implementation")
    if any(base["versions"][name] == "N/A" for name in _FIT_VERSIONS):
        raise ValueError("fit dependencies cannot be N/A")
    windows = tuple(plan.windows)
    for w in windows:
        for row in w.fit_fixtures:
            guard_research_season(role="train", season=row.season, fixture_at=row.kickoff_at)
        for row in w.evaluation_fixtures:
            guard_research_season(role=plan.role, season=row.season, fixture_at=row.kickoff_at)
        if {r.fixture_id for r in w.fit_fixtures} & {r.fixture_id for r in w.evaluation_fixtures}:
            raise ValueError("same fixture appears in executor fit and evaluation scopes")
        # 已声明正式账本/新逐场清单时，不能缺一侧再退回旧季名豁免。
        formal = base.get("accounting_mode") not in {None, "legacy_unspecified"}
        if not (w.fit_fixtures and w.evaluation_fixtures) and (
            formal or w.fit_fixtures or w.evaluation_fixtures or not base["tuning_seasons"]
        ):
            raise ValueError("declare both fixture scopes or legacy tuning seasons")
        if plan.role == "read_only_stress" and not w.evaluation_fixtures:
            raise ValueError("read_only_stress requires explicit evaluation fixture scope")
    ids = [_name(window.window_id) for window in windows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("the ordered window plan must be nonempty and unique")
    # 不按目录数量猜视窗身份；同 run_id 禁止替换、调序或缩减声明。
    fingerprint = digest_json({
        "manifest_sha256": base["manifest_sha256"], "fit_code_sha256": plan.fit_code_sha256,
        "role": plan.role, "frozen_fit_accounting_mode": plan.frozen_fit_accounting_mode,
        "windows": [(w.window_id, dict(w.fit_inputs), dict(w.evaluation_inputs),
                     [r.identity() for r in w.fit_fixtures], [r.identity() for r in w.evaluation_fixtures])
                    for w in windows],
    })
    return base, windows, fingerprint


def _fit_key(plan: ResearchPlan, base: dict, spec: WindowSpec) -> str:
    # 用逐窗实际字节依赖而非全局轮次/策略。上游更换有效集特征时要换 fit_inputs。
    return digest_json({
        "fit_code_sha256": plan.fit_code_sha256, "environment": base["environment"],
        "product_id": base["product_id"], "clock": base["clock"], "seed": base["seed"],
        "versions": {k: base["versions"][k] for k in _FIT_VERSIONS},
        "window": spec.window_id, "fit_inputs": dict(spec.fit_inputs),
        "fit_fixtures": [r.identity() for r in spec.fit_fixtures],
        "accounting_mode": plan.frozen_fit_accounting_mode or base.get("accounting_mode"),
        "legacy_fit_seasons": list(base["tuning_seasons"]) if not spec.fit_fixtures else [],
    })


def _make_manifest(base: dict, status: str, resources: dict, artifacts=None) -> RunManifest:
    return build_run_manifest(
        run_id=base["run_id"], research_level=base["research_level"],
        product_id=base["product_id"], clock=base["clock"], seed=base["seed"],
        environment=base["environment"], versions=base["versions"], status=status,
        tuning_seasons=base["tuning_seasons"], artifacts=artifacts or {}, resources=resources,
        **({"accounting_mode": base["accounting_mode"]} if "accounting_mode" in base else {}),
    )


def _check_manifest(path: Path, base: dict, identity: dict) -> dict:
    value = validate_run_manifest(read_json(path))
    keys = ("run_id", "research_level", "product_id", "clock", "seed", "environment",
            "versions", "tuning_seasons")
    if (value.get("accounting_mode") != base.get("accounting_mode")
            or any(value[key] != base[key] for key in keys)
            or any(value["resources"].get(k) != v for k, v in identity.items())):
        raise ValueError(f"manifest identity mismatch: {path}")
    return value


def _input_bytes(files: Mapping[str, str]) -> None:
    for name, sha in files.items():
        validate_artifact_bytes(Path(name), sha)


def _output_paths(directory: Path, files: OutputFiles) -> dict[str, Path]:
    if (not isinstance(files, Mapping) or not files
            or any(not isinstance(name, str) for name in files.values())
            or len(set(files.values())) != len(files)):
        raise ValueError("outputs require distinct named files")
    paths = {}
    for role, name in files.items():
        _name(role)
        key = PurePosixPath(name)
        if (not key.parts or key.is_absolute() or ".." in key.parts
                or "\\" in name or ":" in name or key.as_posix() != name):
            raise ValueError("output path must be canonical and relative")
        path = directory.joinpath(*key.parts)
        if path.resolve() != path or not path.is_file():
            raise ValueError(f"missing or noncanonical output: {name}")
        paths[role] = path
    return paths


def _output_hashes(directory: Path, files: OutputFiles) -> dict[str, str]:
    return {files[role]: digest_file(path) for role, path in _output_paths(directory, files).items()}


def _verified_outputs(directory: Path, receipt: dict) -> dict[str, Path]:
    files = receipt["resources"].get("outputs")
    paths = _output_paths(directory, files)
    if set(receipt["artifacts"]) != set(files.values()):
        raise ValueError("receipt artifacts do not match output roles")
    for role, path in paths.items():
        validate_artifact_bytes(path, receipt["artifacts"][files[role]])
    return paths


def _cache_base(base: dict, key: str, fit_code: str) -> dict:
    # 缓存是零发布资格的内部回执，只绑定生成这一资产的依赖。
    versions = {
        name: base["versions"][name] if name in _FIT_VERSIONS else "N/A"
        for name in base["versions"]
    }
    versions.update(code_sha=fit_code, data_snapshot=key)
    return dict(base, run_id=f"fit-{key}", research_level="L0", tuning_seasons=[], versions=versions)


def _fit_files(root: Path, base: dict, spec: WindowSpec, key: str, fit_code: str,
               fit: Fit | None) -> tuple[dict[str, Path], bool, str]:
    folder = root / "fits" / key
    identity = {"scope": "window-fit", "window_id": spec.window_id, "fit_key": key}
    cache_base = _cache_base(base, key, fit_code)
    reused = folder.exists()
    if not reused:
        if fit is None:
            raise ValueError("zero-fit replay requires a matching frozen fit cache")
        folder.parent.mkdir(parents=True, exist_ok=True)
        # 未完成的拟合只可能留下 staging，不会被读作正式缓存。
        with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".fit-") as temp:
            staging = Path(temp)
            out = staging / "files"
            out.mkdir()
            files = dict(fit(spec, base["seed"], out))
            if set(files) != _FIT_ROLES:
                raise ValueError("fit requires model, raw_oof and cal_tail")
            _input_bytes(spec.fit_inputs)
            hashes = _output_hashes(out, files)
            write_run_manifest(_make_manifest(cache_base, "COMPLETED", {**identity, "outputs": files}, hashes),
                               staging / "manifest.json")
            staging.rename(folder)
    receipt = _check_manifest(folder / "manifest.json", cache_base, identity)
    paths = _verified_outputs(folder / "files", receipt)
    if receipt["status"] != "COMPLETED" or set(paths) != _FIT_ROLES:
        raise ValueError("incomplete frozen fit cache")
    return paths, reused, receipt["manifest_sha256"]


def _history(folder: Path, base: dict, identity: dict):
    attempts = sorted(folder.iterdir()) if folder.exists() else []
    done = None
    state = WindowStatus.PENDING
    for number, attempt in enumerate(attempts, 1):
        if attempt.name != f"{number:06d}" or not attempt.is_dir():
            raise ValueError("invalid attempt ordering")
        ref = dict(identity, attempt=number)
        start, end = attempt / "start.json", attempt / "terminal.json"
        if start.exists():
            _check_manifest(start, base, dict(ref, window_status=WindowStatus.RUNNING))
        elif end.exists() or any(attempt.iterdir()):
            raise ValueError("attempt artifacts lack a start receipt")
        if not end.exists():
            if number != len(attempts):
                raise ValueError("unfinished attempt cannot have a successor")
            state = WindowStatus.RUNNING
            break
        record = _check_manifest(end, base, ref)
        state = WindowStatus(record["resources"]["window_status"])
        if state is WindowStatus.DONE and done is None and record["status"] == "COMPLETED":
            _verified_outputs(attempt / "files", record)
            fit_sha = record["resources"].get("fit_manifest_sha256")
            if not isinstance(fit_sha, str) or not _SHA.fullmatch(fit_sha):
                raise ValueError("completed window lacks its frozen fit receipt")
            done = (number, record["manifest_sha256"], fit_sha)
        elif state is WindowStatus.SKIPPED_REUSE and done is not None and record["status"] == "COMPLETED":
            if (record["artifacts"] or record["resources"].get("source") != list(done[:2])
                    or record["resources"].get("fit_manifest_sha256") != done[2]):
                raise ValueError("reuse receipt does not reference the original completed attempt")
        elif state is not WindowStatus.FAILED or record["status"] not in {"FAILED", "CANCELLED"}:
            raise ValueError("invalid terminal window status")
    return len(attempts), state, done


def run_windows(root: Path, plan: ResearchPlan, *, fit: Fit | None, evaluate: Evaluate) -> tuple[WindowResult, ...]:
    """单写者执行；失败立即停止，重启只补未完成窗。fit=None 禁止自动训练。"""
    root = Path(root).resolve()
    base, windows, plan_sha = _read_plan(plan)
    if plan.role == "read_only_stress" and fit is not None:
        raise ValueError("read_only_stress forbids fitting; supply fit=None and a frozen cache")
    fit_base = base if plan.frozen_fit_accounting_mode is None else dict(
        base, accounting_mode=plan.frozen_fit_accounting_mode)
    run = root / "runs" / f"run-{base['run_id']}"
    declaration = run / "plan.json"
    declared = {
        "scope": "ordered-window-plan", "plan_sha256": plan_sha,
        "window_order": [window.window_id for window in windows],
    }
    if declaration.exists():
        _check_manifest(declaration, base, declared)
    else:
        write_run_manifest(_make_manifest(base, "RUNNING", declared), declaration)
    _input_bytes(base["artifacts"])

    results = []
    for spec in windows:
        _input_bytes(spec.fit_inputs)
        _input_bytes(spec.evaluation_inputs)
        key = _fit_key(plan, base, spec)
        identity = {"scope": "window", "plan_sha256": plan_sha, "window_id": spec.window_id, "fit_key": key}
        folder = run / f"window-{spec.window_id}"
        number, state, done = _history(folder, base, identity)
        if state is WindowStatus.RUNNING:
            # SIGKILL 无法写终态；重启记下中断，再创建新尝试。不读取残缺输出。
            old = folder / f"{number:06d}"
            old_info = dict(identity, attempt=number)
            if not (old / "start.json").exists():
                write_run_manifest(_make_manifest(base, "RUNNING", dict(old_info, window_status=WindowStatus.RUNNING)),
                                   old / "start.json")
            write_run_manifest(_make_manifest(base, "CANCELLED", dict(old_info, window_status=WindowStatus.FAILED,
                                                                       error="interrupted before terminal receipt")),
                               old / "terminal.json")
        attempt = folder / f"{number + 1:06d}"
        details = dict(identity, attempt=number + 1)
        start, end = attempt / "start.json", attempt / "terminal.json"
        write_run_manifest(_make_manifest(base, "RUNNING", dict(details, window_status=WindowStatus.RUNNING)), start)
        try:
            assets, fit_reused, fit_sha = _fit_files(
                root, fit_base, spec, key, plan.fit_code_sha256, None if done else fit,
            )
            details["fit_manifest_sha256"] = fit_sha
            if done:
                if fit_sha != done[2]:
                    raise ValueError("completed window's fit receipt changed")
                state, outputs = WindowStatus.SKIPPED_REUSE, {}
                details["source"] = list(done[:2])
            else:
                with tempfile.TemporaryDirectory(dir=attempt, prefix=".eval-") as temp:
                    staging = Path(temp)
                    files = dict(evaluate(spec, base["seed"], MappingProxyType(assets), staging))
                    outputs = _output_hashes(staging, files)
                    # 不让回调就地改动输入或上游缓存之后仍得到 DONE。
                    _input_bytes(spec.fit_inputs)
                    _input_bytes(spec.evaluation_inputs)
                    _input_bytes(base["artifacts"])
                    _, _, observed_sha = _fit_files(root, fit_base, spec, key, plan.fit_code_sha256, None)
                    if observed_sha != fit_sha:
                        raise ValueError("fit receipt changed during evaluation")
                    staging.rename(attempt / "files")
                details["outputs"] = files
                state = WindowStatus.DONE
            write_run_manifest(_make_manifest(base, "COMPLETED", dict(details, window_status=state, fit_reused=fit_reused),
                                               outputs), end)
        except (Exception, KeyboardInterrupt) as exc:
            status = "CANCELLED" if isinstance(exc, KeyboardInterrupt) else "FAILED"
            write_run_manifest(_make_manifest(base, status, dict(details, window_status=WindowStatus.FAILED,
                                                                 error=f"{type(exc).__name__}: {exc}")), end)
            raise
        results.append(WindowResult(spec.window_id, state, fit_reused, end))
    return tuple(results)


def window_states(root: Path, plan: ResearchPlan) -> dict[str, WindowStatus]:
    """只读查看精确计划的检查点；未开始窗口为 PENDING。"""
    root = Path(root).resolve()
    base, windows, plan_sha = _read_plan(plan)
    run = root / "runs" / f"run-{base['run_id']}"
    declaration = run / "plan.json"
    if not declaration.exists():
        return dict.fromkeys((spec.window_id for spec in windows), WindowStatus.PENDING)
    _check_manifest(declaration, base, {
        "scope": "ordered-window-plan", "plan_sha256": plan_sha,
        "window_order": [spec.window_id for spec in windows],
    })
    return {
        spec.window_id: _history(run / f"window-{spec.window_id}", base, {
            "scope": "window", "plan_sha256": plan_sha, "window_id": spec.window_id,
            "fit_key": _fit_key(plan, base, spec),
        })[1]
        for spec in windows
    }

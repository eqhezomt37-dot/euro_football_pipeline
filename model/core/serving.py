"""V2.4 模型序列化打包与常驻内存低开销推理接口。"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import time
from typing import Any, Mapping
import uuid

import joblib
import numpy as np
import pandas as pd

from model.core.cache_store import file_sha256
from model.core.v2_engine import predict_v2_bundle

_IDENTITY_FIELDS = (
    "config_name", "canonical_id", "recipe_hash", "feature_schema_id",
    "data_snapshot_id", "train_max_kickoff_utc", "train_max_rel_round",
    "environment_lock_sha", "run_id",
)


def get_environment_lock_sha(lock_path: Path | str | None = None) -> str:
    """返回环境锁文件哈希；锁文件缺失时以核心运行库版本指纹回退。"""
    path = Path(lock_path) if lock_path is not None else Path(__file__).resolve().parents[2] / "requirements.lock.txt"
    if path.is_file():
        return file_sha256(path)
    packages = ("pandas", "numpy", "scipy", "scikit-learn", "lightgbm", "xgboost")
    versions = []
    for name in packages:
        try:
            versions.append(f"{name}=={version(name)}")
        except PackageNotFoundError:
            versions.append(f"{name}==missing")
    return hashlib.sha256("\n".join(versions).encode("utf-8")).hexdigest()


def save_v2_model_package(
    bundle: Mapping[str, Any],
    meta: Mapping[str, Any],
    out_path: Path | str,
    compress: int = 3,
) -> Path:
    """将完整 V2 视图模型包及训练元数据（data_fp/feature_set/cutoff_round）原子序列化落盘。"""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    package_meta = dict(meta)
    # 新训练合同要求身份字段成组出现；旧的轻量测试包仍可沿用 v1 兼容结构。
    if "config_name" in package_meta and any(key not in package_meta for key in _IDENTITY_FIELDS):
        missing = sorted(set(_IDENTITY_FIELDS) - set(package_meta))
        raise ValueError(f"V2 模型包身份字段不完整: {missing}")
    saved_at_utc = datetime.now(timezone.utc).isoformat()
    bundle_bytes_io = io.BytesIO()
    joblib.dump(dict(bundle), bundle_bytes_io, compress=0)
    bundle_bytes = bundle_bytes_io.getvalue()
    schema_ver = "v2_serving_pkg_v2"
    header_bytes = _package_header(schema_ver, saved_at_utc, package_meta)
    content_sha = hashlib.sha256(header_bytes + b"\n" + bundle_bytes).hexdigest()
    payload = {
        "schema_ver": schema_ver,
        "package_id": uuid.uuid4().hex,
        "saved_at_utc": saved_at_utc,
        "meta": package_meta,
        "content_sha256": content_sha,
        "bundle_bytes": bundle_bytes,
    }
    tmp = target.with_name(f".{target.stem}.{os.getpid()}.tmp")
    joblib.dump(payload, tmp, compress=int(compress))
    os.replace(tmp, target)
    return target


def load_v2_model_package(pkg_path: Path | str) -> dict[str, Any]:
    """加载模型包并校验结构、内容摘要及训练身份元数据。"""
    pkg = joblib.load(Path(pkg_path))
    if not isinstance(pkg, dict) or pkg.get("schema_ver") != "v2_serving_pkg_v2":
        raise ValueError(f"无效的 V2 模型包结构: {pkg_path}")
    if not isinstance(pkg.get("meta"), dict):
        raise ValueError(f"无效的 V2 模型包结构: {pkg_path}")
    bundle_bytes = pkg.get("bundle_bytes")
    if not isinstance(bundle_bytes, bytes):
        raise ValueError(f"V2 模型包内容校验失败: {pkg_path}")
    header_bytes = _package_header(pkg["schema_ver"], pkg.get("saved_at_utc"), pkg["meta"])
    actual = hashlib.sha256(header_bytes + b"\n" + bundle_bytes).hexdigest()
    if not isinstance(pkg.get("package_id"), str) or not pkg["package_id"] or pkg.get("content_sha256") != actual:
        raise ValueError(f"V2 模型包内容校验失败: {pkg_path}")
    try:
        pkg["bundle"] = joblib.load(io.BytesIO(bundle_bytes))
    except Exception as exc:
        raise ValueError(f"V2 模型包内容校验失败: {pkg_path}") from exc
    if not isinstance(pkg.get("bundle"), dict):
        raise ValueError(f"无效的 V2 模型包结构: {pkg_path}")
    meta = pkg["meta"]
    if "config_name" in meta and any(key not in meta for key in _IDENTITY_FIELDS):
        raise ValueError(f"V2 模型包身份字段不完整: {pkg_path}")
    if meta.get("run_id") and meta.get("data_snapshot_id") != meta.get("data_fp"):
        raise ValueError(f"V2 模型包数据快照身份不匹配: {pkg_path}")
    if meta.get("config_name") and pkg["bundle"].get("spec_name") not in (None, meta["config_name"]):
        raise ValueError(f"V2 模型包配方身份不匹配: {pkg_path}")
    for field in ("train_max_kickoff_utc", "train_max_rel_round"):
        bundled_value = pkg["bundle"].get(field)
        if meta.get(field) is not None and bundled_value is not None and meta[field] != bundled_value:
            raise ValueError(f"V2 模型包训练截止身份不匹配 ({field}): {pkg_path}")
    return pkg


def _package_header(schema_ver: str, saved_at_utc: str, meta: Mapping[str, Any]) -> bytes:
    return json.dumps(
        {"schema_ver": schema_ver, "saved_at_utc": saved_at_utc, "meta": _json_safe(dict(meta))},
        sort_keys=True, ensure_ascii=False,
    ).encode("utf-8")


def _json_safe(value: Any) -> Any:
    """将元数据中的非字符串字典键规范化，满足标准 JSON 对象键约束。"""
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


class V2ResidentPredictor:
    """常驻内存 V2 推理引擎：避免重复反序列化模型包，提供毫秒级批量打分。"""

    def __init__(self, pkg_path: Path | str | None = None) -> None:
        self._pkg_path: Path | None = None
        self._pkg_sha256: str | None = None
        self._pkg: dict[str, Any] | None = None
        self._last_load_ms: float = 0.0
        if pkg_path is not None:
            self.load(pkg_path)

    def load(self, pkg_path: Path | str) -> dict[str, Any]:
        p = Path(pkg_path)
        t0 = time.perf_counter()
        current_sha256 = file_sha256(p)
        t_sha = time.perf_counter()
        if self._pkg is None or self._pkg_path != p or self._pkg_sha256 != current_sha256:
            self._pkg = load_v2_model_package(p)
            self._pkg_path = p
            self._pkg_sha256 = current_sha256
            t_done = time.perf_counter()
            self._last_load_ms = (t_done - t0) * 1000.0
            print(
                f"[v2_serving] 模型包加载完成：{p.name} 总计={t_done - t0:.2f}s"
                f"（哈希={t_sha - t0:.2f}s，校验与反序列化={t_done - t_sha:.2f}s）",
                flush=True,
            )
        return self._pkg["meta"]

    @property
    def meta(self) -> dict[str, Any]:
        if self._pkg is None:
            raise RuntimeError("尚未加载模型包，请先调用 load()")
        return dict(self._pkg["meta"])

    def predict_batch(
        self,
        df_batch: pd.DataFrame,
        check_cutoff: bool = True,
        decision_as_of_utc: Any = None,
        maturity_minutes: int = 150,
        return_bundle: bool = False,
    ) -> tuple[np.ndarray | dict[str, np.ndarray], dict[str, float]]:
        """对一批候选项执行打分，返回 (scores 或分数组合字典, timing_stats)。"""
        if self._pkg is None:
            raise RuntimeError("尚未加载模型包，请先调用 load()")
        t0 = time.perf_counter()
        meta = self._pkg["meta"]
        # 相对轮次仅用于旧包显式 cutoff_round；跨赛季 V2 的硬边界只看 UTC 时间。
        cutoff_rr = meta.get("cutoff_round")
        if check_cutoff and cutoff_rr is not None and "rel_round" in df_batch.columns and len(df_batch) > 0:
            min_rr = float(df_batch["rel_round"].min())
            if min_rr < float(cutoff_rr):
                raise ValueError(
                    f"推理批次存在早于训练截止点 cutoff_round={cutoff_rr} 的样本 (min_rel_round={min_rr})，拒绝泄露打分"
                )
        # 轮次不足以区分同轮先后；以 UTC 时间戳逐场校验，训练终点本身也禁止回测打分。
        train_max = meta.get("train_max_kickoff_utc") or self._pkg["bundle"].get("train_max_kickoff_utc")
        if check_cutoff and train_max and len(df_batch):
            if "kickoff_utc" not in df_batch:
                raise ValueError("模型包存在训练 UTC 截止点，但推理批次缺少 kickoff_utc，拒绝泄露打分")
            train_cutoff = pd.to_datetime(train_max, utc=True, errors="raise")
            target_times = pd.to_datetime(df_batch["kickoff_utc"], utc=True, errors="raise")
            if target_times.isna().any():
                raise ValueError("推理批次 kickoff_utc 存在无效时间戳，拒绝泄露打分")
            if (target_times <= train_cutoff).any():
                earliest = target_times.min().isoformat()
                raise ValueError(
                    f"推理批次存在 kickoff_utc <= train_max_kickoff_utc={train_cutoff.isoformat()} 的样本 "
                    f"(min_kickoff_utc={earliest})，拒绝泄露打分"
                )
            train_mature = train_cutoff + pd.Timedelta(minutes=maturity_minutes)
            available_at = meta.get("train_max_available_at_utc")
            if available_at is not None and not pd.isna(available_at):
                train_mature = max(train_mature, pd.to_datetime(available_at, utc=True, errors="raise"))
            if (target_times < train_mature).any():
                raise ValueError(
                    f"推理批次开球时间早于训练数据完赛成熟时刻 {train_mature.isoformat()}，"
                    f"未满 {maturity_minutes} 分钟完赛成熟隔离，拒绝泄露打分"
                )
            decision_times = decision_as_of_utc
            if decision_times is None and "decision_as_of_utc" in df_batch:
                decision_times = df_batch["decision_as_of_utc"]
                decision_times = decision_times[
                    decision_times.notna() & decision_times.astype(str).str.strip().ne("")
                ]
            if decision_times is not None:
                if isinstance(decision_times, pd.Series):
                    decision_times = decision_times[decision_times.notna()]
                    if decision_times.empty:
                        decision_times = None
                if decision_times is not None:
                    parsed_decisions = pd.to_datetime(decision_times, utc=True, errors="raise")
                    parsed_decisions = pd.Series(parsed_decisions).dropna()
                    if not parsed_decisions.empty and (parsed_decisions < train_mature).any():
                        raise ValueError(
                            f"决策时间早于训练数据完赛成熟时刻 {train_mature.isoformat()}，拒绝泄露打分"
                        )
        bundle = self._pkg["bundle"]
        batch_in = df_batch
        # V3.3 C1 推理一致性：先执行与训练一致的非进球 luck_overperf 置零与冻结前缀中心化，不修改调用方原表。
        zero_nongoal_luck = bool(bundle.get("zero_nongoal_luck"))
        centerer = bundle.get("canonical_centerer")
        if zero_nongoal_luck or centerer is not None:
            batch_in = df_batch.copy()
            if zero_nongoal_luck and "luck_overperf" in batch_in.columns and "mcat" in batch_in.columns:
                batch_in.loc[batch_in["mcat"].astype(str).ne("goal"), "luck_overperf"] = 0.0
            if centerer is not None:
                batch_in = centerer.transform(batch_in)
        if "components" in bundle:
            from model.core.v2_engine import predict_v2_spec_bundle
            scores = predict_v2_spec_bundle(bundle, batch_in, return_bundle=return_bundle)
        else:
            scores = predict_v2_bundle(bundle, batch_in, return_bundle=return_bundle)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return scores, {"n_rows": float(len(df_batch)), "elapsed_ms": elapsed_ms}

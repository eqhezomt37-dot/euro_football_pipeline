"""内容寻址持久化缓存与实验断点续跑存储层。

设计目标：
  1. 严格依赖指纹（data_fp / feature_ver / cols / cutoff_round / seed / 超参）保证零陈旧缓存误命中；
  2. 原子落盘（同目录 .tmp + os.replace），防止中断写入半截损坏缓存文件；
  3. 读取损坏时自动删除并回退 None，不影响主流程；
  4. CheckpointStore 支持按 (experiment_id, task_key) 保存与恢复窗口/阶段结果，支持中断续跑。
"""
from __future__ import annotations

import hashlib
import ctypes
import importlib.metadata
import importlib
import json
import logging
import os
import pickle
import platform
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from model.pipelines.paths import CACHE_DIR

logger = logging.getLogger(__name__)


def _is_pid_alive(pid: int) -> bool:
    """只读探测锁所有者是否仍运行；Windows 使用进程查询句柄，不发送信号。"""
    if pid <= 0:
        return False
    if os.name == "nt":
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = (ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong))
        kernel32.GetExitCodeProcess.restype = ctypes.c_int
        kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)
        kernel32.CloseHandle.restype = ctypes.c_int
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # ERROR_ACCESS_DENIED 仍表示进程存在
        try:
            exit_code = ctypes.c_ulong()
            return bool(kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)) and exit_code.value == 259)
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except (ProcessLookupError, OSError):
        return False


def compute_code_fingerprint(paths_or_modules) -> str:
    """按稳定路径顺序计算源码内容指纹；模块对象和模块名会解析为其源文件。"""
    values = [paths_or_modules] if isinstance(paths_or_modules, (str, Path)) or hasattr(paths_or_modules, "__file__") else list(paths_or_modules)
    digest = hashlib.sha256()
    for value in sorted(values, key=lambda item: str(item)):
        if isinstance(value, str) and "." in value and not Path(value).exists():
            try:
                value = importlib.import_module(value)
            except ImportError:
                pass
        path = Path(getattr(value, "__file__", value)).resolve()
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256(path).encode("ascii") if path.is_file() else b"missing")
    return digest.hexdigest()


def compute_files_fingerprint(paths) -> dict[str, str]:
    """返回指定文件的稳定 SHA-256 映射，缺失文件用 missing 标记。"""
    values = [paths] if isinstance(paths, (str, Path)) else list(paths)
    return {str(Path(path)): file_sha256(Path(path)) if Path(path).is_file() else "missing" for path in sorted(values, key=str)}


def compute_runtime_env_fingerprint(lock_path=None) -> dict[str, str]:
    """记录运行时关键依赖版本及可选 lock 文件内容哈希。"""
    versions = {name: "missing" for name in ("pandas", "numpy", "scipy", "scikit-learn", "lightgbm", "xgboost", "pyarrow")}
    for name in versions:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    result = {"python": platform.python_version(), **versions}
    if lock_path is None:
        lock_path = Path(__file__).resolve().parents[2] / "requirements.lock.txt"
    lock = Path(lock_path)
    result["requirements_lock_sha256"] = file_sha256(lock) if lock.is_file() else "missing"
    return result


def build_cache_dependency_payload(data_fingerprint, *, extra_params=None, code_files=None, ref_files=None) -> dict[str, Any]:
    """将数据、代码、参数、参考文件及运行环境集中纳入缓存键依赖。"""
    core_dir = Path(__file__).resolve().parent
    default_code = [core_dir / name for name in ("cache_store.py", "v2_engine.py", "antisym.py", "feature_sets.py")]
    return {
        "data": _normalize_json_value(data_fingerprint),
        "code_sha256": compute_code_fingerprint(code_files if code_files is not None else default_code),
        "params": _normalize_json_value(extra_params or {}),
        "references": compute_files_fingerprint(ref_files or []),
        "runtime": compute_runtime_env_fingerprint(),
    }


class CacheLease:
    """缓存读写期间登记轻量租约，供清理器跳过活跃目标。"""

    def __init__(self, cache_root, lease_id: str, target_paths=()):
        self.cache_root = Path(cache_root)
        if not lease_id or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for ch in lease_id):
            raise ValueError("lease_id 仅允许字母、数字、下划线和连字符")
        self.lease_path = self.cache_root / ".leases" / f"{lease_id}.lease.json"
        self.target_paths = [str(Path(path).resolve()) for path in target_paths]

    def __enter__(self):
        self.lease_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"pid": os.getpid(), "created_at_utc": datetime.now(timezone.utc).isoformat(), "target_paths": self.target_paths}
        tmp = self.lease_path.with_name(f".{self.lease_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.lease_path)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.lease_path.unlink(missing_ok=True)


def promote_artifact_to_run(src_path, run_id: str, *, role: str, runs_root=None, relative_name=None) -> dict[str, Any]:
    """原子提升正式证据至不可清理 run 目录，并拒绝覆盖不同内容的同名产物。"""
    source = Path(src_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    if str(run_id) in {".", ".."} or not str(run_id) or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_ ." for ch in str(run_id)):
        raise ValueError("run_id 仅允许字母、数字、空格、点、下划线和连字符")
    root = Path(runs_root) if runs_root is not None else Path(__file__).resolve().parents[1] / "artifacts" / "runs"
    run_dir = root / str(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    name = Path(relative_name).name if relative_name else source.name
    if name in {"", ".", ".."}:
        raise ValueError("正式产物文件名无效")
    target = run_dir / name
    digest = file_sha256(source)
    if target.exists() and file_sha256(target) != digest:
        raise FileExistsError(f"正式产物已存在且内容不同：{target}")
    if not target.exists():
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            shutil.copyfile(source, tmp)
            # 同目录硬链接提供原子“仅当不存在时创建”，并发提升也不会覆盖不同正式文件。
            os.link(tmp, target)
        except FileExistsError:
            if file_sha256(target) != digest:
                raise FileExistsError(f"正式产物已存在且内容不同：{target}")
        finally:
            tmp.unlink(missing_ok=True)
    manifest_path = run_dir / "artifacts_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"schema_ver": 1, "artifacts": []}
    uri = f"model/artifacts/runs/{str(run_id)}/{name}"
    record = {"role": role, "uri": uri, "sha256": digest, "size": target.stat().st_size, "promoted_at_utc": datetime.now(timezone.utc).isoformat()}
    existing = next((item for item in manifest["artifacts"] if item.get("uri") == uri), None)
    if existing and existing.get("sha256") != digest:
        raise FileExistsError(f"manifest 中同名正式产物哈希不同：{uri}")
    if not existing:
        manifest["artifacts"].append(record)
    tmp_manifest = manifest_path.with_name(f".{manifest_path.name}.{os.getpid()}.tmp")
    tmp_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_manifest, manifest_path)
    return record


def _normalize_json_value(val: Any) -> Any:
    """将常见 Python/NumPy 对象递归规范化为可稳定 JSON 序列化的结构。"""
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, Mapping):
        return {str(k): _normalize_json_value(v) for k, v in sorted(val.items(), key=lambda x: str(x[0]))}
    if isinstance(val, (list, tuple)):
        return [_normalize_json_value(v) for v in val]
    if isinstance(val, set):
        return sorted(_normalize_json_value(v) for v in val)
    if hasattr(val, "item"):
        return val.item()
    return str(val)


def compute_df_fingerprint(df: pd.DataFrame) -> dict[str, Any]:
    """计算兼容基础元信息且覆盖列类型、行序与全部单元格的内容指纹。"""
    cols_sha = hashlib.sha256("|".join(map(str, df.columns)).encode("utf-8")).hexdigest()[:16]
    dtypes_sha = hashlib.sha256("|".join(map(str, df.dtypes)).encode("utf-8")).hexdigest()[:16]
    values = pd.util.hash_pandas_object(df, index=False, categorize=True).to_numpy(dtype="uint64", copy=False)
    fp: dict[str, Any] = {
        "n_rows": int(len(df)),
        "n_matches": int(df["match_id"].nunique()) if "match_id" in df.columns else -1,
        "cols_sha": cols_sha,
        "dtypes_sha": dtypes_sha,
        "data_sha": hashlib.sha256(values.tobytes()).hexdigest(),
        "fingerprint_ver": "df_content_v2",
        "code_ver": "cache_store_content_v2",
        "python_ver": platform.python_version(),
        "pandas_ver": pd.__version__,
        "numpy_ver": np.__version__,
    }
    if "rel_round" in df.columns:
        fp["min_rel_round"] = int(df["rel_round"].min())
        fp["max_rel_round"] = int(df["rel_round"].max())
    if "kickoff_utc" in df.columns:
        fp["min_kickoff"] = str(df["kickoff_utc"].min())
        fp["max_kickoff"] = str(df["kickoff_utc"].max())
    return fp


def make_cache_key(namespace: str, payload: Mapping[str, Any]) -> str:
    """将依赖载荷规范化 JSON 后生成 24 位 SHA-256 内容寻址键。"""
    norm = _normalize_json_value(payload)
    raw = json.dumps({"ns": namespace, "payload": norm}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class CacheStore:
    """基于 joblib 的内容寻址持久化对象缓存（支持并发安全原子写）。"""

    def __init__(self, root_dir: Path | str | None = None, compress: int = 0, enabled: bool = True,
                 memory_limit_mb: float = 256.0, memory_limit_entries: int = 256) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else CACHE_DIR
        self.compress = int(compress)
        self.enabled = bool(enabled)
        self.memory_limit_bytes = max(0, int(memory_limit_mb * 1024 * 1024))
        self.memory_limit_entries = max(0, int(memory_limit_entries))
        self._l1: OrderedDict[tuple[str, str], tuple[Any, int, tuple[int, int]]] = OrderedDict()
        self._l1_bytes = 0
        self._lock = threading.RLock()
        self._flight_locks: dict[str, threading.Lock] = {}
        self._stats = {"hits_l1": 0, "hits_l2": 0, "misses": 0, "writes": 0,
                       "corrupt_fallbacks": 0, "singleflight_waits": 0, "write_errors": 0,
                       "miss_reasons": {}}
        if self.enabled:
            self.root_dir.mkdir(parents=True, exist_ok=True)

    def _entry_path(self, namespace: str, key: str) -> Path:
        ns_dir = self.root_dir / namespace
        return ns_dir / f"{key}.joblib"

    def get(self, namespace: str, payload: Mapping[str, Any]) -> Any | None:
        if not self.enabled:
            return None
        key = make_cache_key(namespace, payload)
        cache_key = (namespace, key)
        with self._lock:
            if cache_key in self._l1:
                value, size, manifest_sig = self._l1.pop(cache_key)
                manifest_path = self._entry_path(namespace, key).with_suffix(".manifest.json")
                try:
                    stat = manifest_path.stat()
                    current_sig = (stat.st_mtime_ns, stat.st_size)
                except OSError:
                    current_sig = None
                if current_sig == manifest_sig:
                    self._l1[cache_key] = (value, size, manifest_sig)
                    self._stats["hits_l1"] += 1
                    return value
                self._l1_bytes -= size
        path = self._entry_path(namespace, key)
        if not path.exists():
            self._miss("not_found")
            return None
        try:
            manifest_path = path.with_suffix(".manifest.json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest != {"schema_ver": 2, "key": key, "sha256": file_sha256(path)}:
                self._corrupt("manifest_mismatch")
                return None
            entry = joblib.load(path)
            if not isinstance(entry, dict) or entry.get("manifest") != {"key": key, "schema_ver": 2}:
                self._corrupt("entry_mismatch")
                return None
            with self._lock:
                self._stats["hits_l2"] += 1
                self._remember(cache_key, entry["value"])
            return entry["value"]
        except Exception:
            self._corrupt("read_error")
            try:
                path.unlink(missing_ok=True)
            except Exception:
                pass
            return None

    def set(self, namespace: str, payload: Mapping[str, Any], obj: Any) -> Path | None:
        if not self.enabled:
            return None
        key = make_cache_key(namespace, payload)
        path = self._entry_path(namespace, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # 并行回测窗口可能同时填充同一内容键，临时名同时包含线程 ID 避免写入互相覆盖。
        tmp = path.with_name(f".{key}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp")
        manifest_path = path.with_suffix(".manifest.json")
        manifest_tmp = manifest_path.with_name(f".{manifest_path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp")
        try:
            joblib.dump({"manifest": {"key": key, "schema_ver": 2}, "value": obj}, tmp, compress=self.compress)
            check = joblib.load(tmp)
            if not isinstance(check, dict) or check.get("manifest") != {"key": key, "schema_ver": 2}:
                raise IOError("缓存临时文件校验失败")
            digest = file_sha256(tmp)
            os.replace(tmp, path)
            manifest_tmp.write_text(json.dumps({"schema_ver": 2, "key": key, "sha256": digest}), encoding="utf-8")
            os.replace(manifest_tmp, manifest_path)
            with self._lock:
                self._stats["writes"] += 1
                self._remember((namespace, key), obj)
            return path
        except Exception:
            with self._lock:
                self._stats["write_errors"] += 1
            logger.warning("缓存写入失败：%s", path, exc_info=True)
            try:
                tmp.unlink(missing_ok=True)
                manifest_tmp.unlink(missing_ok=True)
            except Exception:
                pass
            return None

    def _remember(self, key, value):
        if not self.memory_limit_bytes or not self.memory_limit_entries:
            return
        try:
            size = len(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
        except Exception:
            return
        if size > self.memory_limit_bytes:
            return
        path = self._entry_path(*key)
        try:
            stat = path.with_suffix(".manifest.json").stat()
            manifest_sig = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            return
        old = self._l1.pop(key, None)
        if old:
            self._l1_bytes -= old[1]
        self._l1[key] = (value, size, manifest_sig)
        self._l1_bytes += size
        while self._l1 and (self._l1_bytes > self.memory_limit_bytes or len(self._l1) > self.memory_limit_entries):
            _, (_, removed, _) = self._l1.popitem(last=False)
            self._l1_bytes -= removed

    def _miss(self, reason):
        with self._lock:
            self._stats["misses"] += 1
            self._stats["miss_reasons"][reason] = self._stats["miss_reasons"].get(reason, 0) + 1

    def _corrupt(self, reason):
        with self._lock:
            self._stats["corrupt_fallbacks"] += 1
        self._miss(reason)

    def stats(self):
        with self._lock:
            return {**self._stats, "miss_reasons": dict(self._stats["miss_reasons"]),
                    "l1_entries": len(self._l1), "l1_bytes": self._l1_bytes}

    def get_or_compute(self, namespace: str, key_payload: Mapping[str, Any], compute_fn):
        if not self.enabled:
            return compute_fn()
        key = make_cache_key(namespace, key_payload)
        lock_path = self._entry_path(namespace, key).with_suffix(".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            thread_lock = self._flight_locks.setdefault(str(lock_path), threading.Lock())
        if thread_lock.locked():
            with self._lock:
                self._stats["singleflight_waits"] += 1
        with thread_lock:
            lock_fd = None
            while lock_fd is None:
                try:
                    lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                    os.write(lock_fd, f"{os.getpid()} {time.time()}".encode())
                except FileExistsError:
                    try:
                        stat = lock_path.stat()
                        if time.time() - stat.st_mtime > 300:
                            content = lock_path.read_text(encoding="utf-8").split()
                            try:
                                owner_alive = _is_pid_alive(int(content[0]))
                            except (ValueError, IndexError):
                                owner_alive = False
                            if not owner_alive:
                                current = lock_path.stat()
                                if (current.st_mtime_ns, current.st_size) == (stat.st_mtime_ns, stat.st_size):
                                    lock_path.unlink(missing_ok=True)
                                    continue
                    except FileNotFoundError:
                        continue
                    with self._lock:
                        self._stats["singleflight_waits"] += 1
                    time.sleep(0.05)
            try:
                cached = self.get(namespace, key_payload)
                if cached is not None:
                    return cached
                value = compute_fn()
                self.set(namespace, key_payload, value)
                return value
            finally:
                os.close(lock_fd)
                lock_path.unlink(missing_ok=True)


class CheckpointStore:
    """实验级断点续跑存储（按 experiment_id / task_key 存取 Parquet 与 JSON）。"""

    def __init__(self, experiment_id: str, root_dir: Path | str | None = None, enabled: bool = True) -> None:
        self.experiment_id = str(experiment_id)
        base = Path(root_dir) if root_dir is not None else (CACHE_DIR / "checkpoints")
        self.exp_dir = base / self.experiment_id
        self.enabled = bool(enabled)
        self._write_lock = threading.RLock()
        if self.enabled:
            self.exp_dir.mkdir(parents=True, exist_ok=True)

    def _safe_name(self, task_key: str) -> str:
        return "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in str(task_key))

    def parquet_path(self, task_key: str) -> Path:
        return self.exp_dir / f"{self._safe_name(task_key)}.parquet"

    def json_path(self, task_key: str) -> Path:
        return self.exp_dir / f"{self._safe_name(task_key)}.json"

    def has_parquet(self, task_key: str) -> bool:
        return self.enabled and self.parquet_path(task_key).exists()

    def load_parquet(self, task_key: str) -> pd.DataFrame | None:
        if not self.enabled:
            return None
        p = self.parquet_path(task_key)
        if not p.exists():
            return None
        try:
            manifest = self.load_json(f"{task_key}.manifest")
            if not manifest or manifest.get("schema_ver") != 2 or manifest.get("sha256") != file_sha256(p):
                return None
            return pd.read_parquet(p)
        except Exception:
            p.unlink(missing_ok=True)
            return None

    def save_parquet(self, task_key: str, df: pd.DataFrame) -> Path | None:
        with self._write_lock:
            return self._save_parquet(task_key, df)

    def _save_parquet(self, task_key: str, df: pd.DataFrame) -> Path | None:
        if not self.enabled:
            return None
        p = self.parquet_path(task_key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.stem}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, p)
        self.save_json(f"{task_key}.manifest", {"schema_ver": 2, "sha256": file_sha256(p)})
        return p

    def load_json(self, task_key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        p = self.json_path(task_key)
        if not p.exists():
            return None
        try:
            manifest_path = p.with_suffix(".manifest.json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest != {"schema_ver": 2, "sha256": file_sha256(p)}:
                return None
            data = json.loads(p.read_text(encoding="utf-8"))
            if task_key.endswith(".manifest"):
                return data
            if not isinstance(data, dict) or data.get("_manifest", {}).get("schema_ver") != 2:
                return None
            return data.get("payload")
        except Exception:
            p.unlink(missing_ok=True)
            return None

    def save_json(self, task_key: str, data: Mapping[str, Any]) -> Path | None:
        with self._write_lock:
            return self._save_json(task_key, data)

    def _save_json(self, task_key: str, data: Mapping[str, Any]) -> Path | None:
        if not self.enabled:
            return None
        p = self.json_path(task_key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f".{p.stem}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
        value = _normalize_json_value(data)
        if not task_key.endswith(".manifest"):
            value = {"_manifest": {"schema_ver": 2}, "payload": value}
        manifest_path = p.with_suffix(".manifest.json")
        manifest_tmp = manifest_path.with_name(f".{manifest_path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
            _replace_checkpoint(tmp, p)
            manifest_tmp.write_text(json.dumps({"schema_ver": 2, "sha256": file_sha256(p)}), encoding="utf-8")
            _replace_checkpoint(manifest_tmp, manifest_path)
        finally:
            tmp.unlink(missing_ok=True)
            manifest_tmp.unlink(missing_ok=True)
        return p


def _replace_checkpoint(source: Path, target: Path) -> None:
    """Windows 暂时占用目标时做有界重试，保留原子替换。"""
    for attempt in range(4):
        try:
            os.replace(source, target)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == 3:
                raise
            time.sleep(0.01 * (attempt + 1))


def file_sha256(path: Path) -> str:
    """分块计算文件 SHA-256，避免一次读入大产物。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

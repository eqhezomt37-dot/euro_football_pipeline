"""V2 计算节点的严格内容身份与角色隔离执行上下文。"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import pandas as pd

DETERMINISTIC_FAMILIES = frozenset({"lin_reg", "cls_bin", "cls_bt"})
STOCHASTIC_FAMILIES = frozenset({"krr_nys", "lgb_reg", "xgb_reg", "lgb_cls"})
_ROLES = frozenset({"main_train", "cal_head", "cal_tail", "valid"})


def _hash_payload(payload: Any) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _array_hash(arr: np.ndarray) -> str:
    arr = np.asarray(arr)
    digest = hashlib.sha256()
    digest.update(json.dumps({"shape": arr.shape, "dtype": arr.dtype.str}, separators=(",", ":")).encode())
    if arr.dtype.hasobject:
        digest.update(json.dumps(arr.tolist(), ensure_ascii=False, default=str, separators=(",", ":")).encode("utf-8"))
    else:
        digest.update(np.ascontiguousarray(arr).tobytes())
    return digest.hexdigest()


def array_content_sha256(arr: np.ndarray) -> str:
    """计算包含 shape、dtype 和原始值字节的数组 SHA-256。"""
    return _array_hash(arr)


def frame_slice_identity(df: pd.DataFrame, cols: Sequence[str], *, role: str) -> str:
    """按指定消费列、类型、行序生成 DataFrame 切片身份。"""
    selected = list(cols)
    return _hash_payload({"role": role, "columns": selected,
                          "dtypes": [str(df[c].dtype) for c in selected],
                          "values": [array_content_sha256(df[c].to_numpy()) for c in selected],
                          "rows": len(df)})


def effective_seed_for_family(fam: str, seed: int) -> int | str:
    return "deterministic" if fam in DETERMINISTIC_FAMILIES else int(seed)


def build_family_fit_key(*, X_tr: np.ndarray, X_s: np.ndarray, fam: str,
                         y_tr: np.ndarray | None = None, y_win: np.ndarray | None = None,
                         y_unb: np.ndarray | None = None, dec_mask: np.ndarray | None = None,
                         sw: np.ndarray | None = None, ratio: float | None = None,
                         seed: int = 0, backend: str = "sklearn", hyperparams: Mapping[str, Any] | None = None,
                         code_hash: str = "", runtime_hash: str = "") -> str:
    arrays = {k: (array_content_sha256(v) if v is not None else None) for k, v in
              (("y_tr", y_tr), ("y_win", y_win), ("y_unb", y_unb), ("dec_mask", dec_mask), ("sw", sw))}
    return _hash_payload({"X_tr": array_content_sha256(X_tr), "X_s": array_content_sha256(X_s), "labels": arrays,
                          "ratio": ratio, "fam": fam, "effective_seed": effective_seed_for_family(fam, seed),
                          "backend": backend, "hyperparams": hyperparams or {}, "code_hash": code_hash,
                          "runtime_hash": runtime_hash})


def engine_code_fingerprint() -> str:
    """仅指纹核心计算源码，不包含 Markdown 等文档。"""
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.glob("*.py")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


@dataclass
class ExecutionContext:
    """绑定数据切片与角色的局部节点缓存，防止跨窗口误复用。"""
    role: Literal["main_train", "cal_head", "cal_tail", "valid"]
    input_identity: str
    tr: dict = field(default_factory=dict)
    tr_groups: dict = field(default_factory=dict)
    tr_subsets: dict = field(default_factory=dict)
    tr_prep: dict = field(default_factory=dict)
    nys_cache: dict = field(default_factory=dict)
    va_cache: dict = field(default_factory=dict)
    va_groups: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.role not in _ROLES:
            raise ValueError(f"无效执行角色: {self.role}")

    def assert_matches(self, role: str, input_identity: str) -> None:
        if role != self.role or input_identity != self.input_identity:
            raise ValueError("ExecutionContext 角色或输入切片身份不匹配")

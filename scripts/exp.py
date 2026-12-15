"""P0 最小实验契约 CLI 与纯函数校验器（validate / card / replay-check）。

仅依赖 Python 标准库与仓库既有依赖，不引入 YAML 等新三方包；
提供训练前硬拦截、真报价双字段资格检查、逐窗标尺出处检查、
不可变五列决策卡原子写盘，以及只读现役基准 A/A 等价回放自检。
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

# 数值库导入前固定单线程，并禁止 Python 字节码缓存。
for _thread_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_var] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "code") not in sys.path:
    sys.path.insert(0, str(ROOT / "code"))

ALLOWED_LANES = ("big5_live", "big5_early", "ww_win_dd", "jc_big5_2x1", "zc_leadgen")
ALLOWED_CUTOFF_PROTOCOLS = (
    "closing_proxy_j1",
    "early_1900_causal",
    "live_t20_asof",
    "jc_1900_causal",
    "zc_t3h_causal",
)
ALLOWED_WINDOW_CADENCES = ("monthly", "fixed_monthly_anchors")
ALLOWED_SCALE_MODES = ("self_calibrated", "proxy")
ALLOWED_CARD_RESULTS = (
    "PASS",
    "REJECT",
    "REJECT_EVIDENCE_INVALID",
    "REJECT_MODEL",
    "INCONCLUSIVE",
    "POLICY_MISMATCH",
    "DATA_DRIFT",
    "INVALID",
)
COMPARISON_SLOTS = ("bare", "incumbent", "legacy_transfer", "fair_adapt", "loo")
MAX_WORKERS = 6

# 五条运行线各自冻结的北极星与默认硬护栏（按 2026-12-15 源码深审 §7.1；不设全站总分）
LANE_METRIC_PROFILES: dict[str, dict[str, Any]] = {
    "big5_live": {
        "primary_metric": "unbeaten_rate",
        "min_unbeaten_delta_pp": -0.20,
        "max_dd_delta": 1.0,
        "max_streak_delta": 1,
        "require_pure_unit_non_worse": True,
        "min_roi_pct": 0.0,
    },
    "big5_early": {
        "primary_metric": "unbeaten_rate",
        "min_unbeaten_delta_pp": -0.30,
        "max_dd_delta": 0.5,
        "max_streak_delta": 0,
        "require_pure_unit_non_worse": False,
        "min_roi_pct": 0.0,
    },
    "ww_win_dd": {
        "primary_metric": "hit_rate",
        "min_hit_delta_pp": -0.30,
        "max_streak_delta": 1,
        "min_roi_pct": 0.0,
    },
    "jc_big5_2x1": {
        "primary_metric": "net_profit_cny",
        "min_net_profit_delta_cny": 0.0,
        "max_dd_delta_cny": 0.0,
    },
    "zc_leadgen": {
        "primary_metric": "golden_hit_rate",
        "min_golden_hit_delta_pp": 0.0,
        "max_miss_streak_delta": 0,
        "max_cost_per_hit_delta_cny": 0.0,
    },
}

_REQUIRED_MANIFEST_FIELDS = (
    "experiment_id",
    "base_commit",
    "lane",
    "dataset",
    "feature_contract",
    "windows_spec",
    "locked_k",
    "fit_id",
    "eval_id",
    "policy_id",
    "baseline_ref",
    "candidate_ref",
    "seed",
    "resources",
    "scale_mode",
    "open_season_used",
)


def sha256_file(path: Path) -> str:
    """分块计算文件 SHA-256 十六进制指纹。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_valid_ref(value: Any) -> bool:
    if _is_non_empty_str(value):
        return True
    if isinstance(value, Mapping):
        return _is_non_empty_str(value.get("id")) or _is_non_empty_str(value.get("ref"))
    return False


def _resolve_repo_path(raw_path: str, root: Path) -> Path:
    candidate = Path(raw_path)
    return candidate if candidate.is_absolute() else (root / candidate)


def load_manifest(path: Path) -> dict[str, Any]:
    """读取 UTF-8 / UTF-8-SIG JSON manifest。"""
    text = Path(path).read_text(encoding="utf-8-sig")
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError(f"manifest 根节点必须是 JSON 对象：{path}")
    return data


def _read_parquet_columns(path: Path) -> list[str]:
    """仅读取 Parquet Schema 列名，避免全量加载大底表。"""
    import pyarrow.parquet as pq

    return list(pq.ParquetFile(path).schema.names)


def validate_manifest(
    manifest: Mapping[str, Any],
    *,
    root: Path = ROOT,
    check_dataset_file: bool = True,
) -> list[str]:
    """训练前事前契约校验；返回违规明细列表（空列表表示通过）。"""
    errors: list[str] = []

    for field in _REQUIRED_MANIFEST_FIELDS:
        if field not in manifest or manifest[field] is None:
            errors.append(f"缺少必填字段：{field}")

    if not _is_non_empty_str(manifest.get("experiment_id")):
        errors.append("experiment_id 必须为非空字符串")
    if not _is_non_empty_str(manifest.get("base_commit")):
        errors.append("base_commit 必须为非空字符串")

    lane = manifest.get("lane")
    if lane not in ALLOWED_LANES:
        errors.append(f"lane 非法（{lane!r}），仅允许：{', '.join(ALLOWED_LANES)}")

    for id_field in ("fit_id", "eval_id", "policy_id"):
        if not _is_non_empty_str(manifest.get(id_field)):
            errors.append(f"{id_field} 必须为非空字符串")

    for ref_field in ("baseline_ref", "candidate_ref"):
        if not _is_valid_ref(manifest.get(ref_field)):
            errors.append(f"{ref_field} 必须为非空字符串或含 id 字段的对象")

    seed = manifest.get("seed")
    if isinstance(seed, bool) or not (
        isinstance(seed, int)
        or (isinstance(seed, list) and len(seed) > 0 and all(isinstance(s, int) and not isinstance(s, bool) for s in seed))
    ):
        errors.append("seed 必须为整数或非空整数列表")

    scale_mode = manifest.get("scale_mode")
    if scale_mode not in ALLOWED_SCALE_MODES:
        errors.append(f"scale_mode 非法（{scale_mode!r}），仅允许：{', '.join(ALLOWED_SCALE_MODES)}")

    open_season_used = manifest.get("open_season_used")
    if open_season_used is not False:
        errors.append("open_season_used 必须显式为 false（严禁开放季参与训练或调参）")

    # 硬件与本机多进程防卡机护栏：workers <= 6, inner_threads == 1, native_bin_cache == False
    resources = manifest.get("resources")
    if not isinstance(resources, Mapping):
        errors.append("resources 必须为对象")
    else:
        workers = resources.get("workers")
        if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1 or workers > MAX_WORKERS:
            errors.append(f"resources.workers 必须为 1..{MAX_WORKERS} 的整数，当前：{workers!r}")
        if resources.get("inner_threads") != 1 or isinstance(resources.get("inner_threads"), bool):
            errors.append(f"resources.inner_threads 必须固定为 1，当前：{resources.get('inner_threads')!r}")
        if resources.get("native_bin_cache") is not False:
            errors.append("resources.native_bin_cache 必须固定为 false")

    # 窗口协议：禁止用 quarterly 代理 monthly
    windows_spec = manifest.get("windows_spec")
    if not isinstance(windows_spec, Mapping):
        errors.append("windows_spec 必须为对象")
    else:
        cadence = windows_spec.get("cadence")
        if cadence == "quarterly":
            errors.append("windows_spec.cadence 禁止使用 quarterly 代理 monthly")
        elif cadence not in ALLOWED_WINDOW_CADENCES:
            errors.append(
                f"windows_spec.cadence 非法（{cadence!r}），仅允许：{', '.join(ALLOWED_WINDOW_CADENCES)}"
            )
        anchors = windows_spec.get("anchors_or_count")
        valid_anchors = (
            (isinstance(anchors, int) and not isinstance(anchors, bool) and anchors > 0)
            or (isinstance(anchors, list) and len(anchors) > 0 and all(_is_non_empty_str(a) for a in anchors))
        )
        if not valid_anchors:
            errors.append("windows_spec.anchors_or_count 必须为正整数或非空窗口 ID 列表")

    # 固定 K 锁：禁止运行时动态改 K
    locked_k = manifest.get("locked_k")
    if not isinstance(locked_k, Mapping):
        errors.append("locked_k 必须为对象")
    else:
        if not _is_non_empty_str(locked_k.get("id")):
            errors.append("locked_k.id 必须为非空字符串")
        if locked_k.get("dynamic") is True or locked_k.get("allow_runtime_override") is True:
            errors.append("locked_k 禁止启用运行时动态改 K")
        quotas = locked_k.get("quotas")
        if not isinstance(quotas, Mapping) or len(quotas) == 0:
            errors.append("locked_k.quotas 必须为非空按季/轨配额字典")
        else:
            for key, val in quotas.items():
                if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                    errors.append(f"locked_k.quotas[{key!r}] 必须为正整数，当前：{val!r}")

    # 特征契约校验
    feature_contract = manifest.get("feature_contract")
    required_columns: list[str] = []
    if not isinstance(feature_contract, Mapping):
        errors.append("feature_contract 必须为对象")
    else:
        if not _is_non_empty_str(feature_contract.get("contract_id")):
            errors.append("feature_contract.contract_id 必须为非空字符串")
        cols = feature_contract.get("required_columns")
        if not isinstance(cols, list) or len(cols) == 0 or not all(_is_non_empty_str(c) for c in cols):
            errors.append("feature_contract.required_columns 必须为非空字符串列表")
        else:
            required_columns = list(cols)

    # 数据集路径、SHA-256、cutoff_protocol 与必填列存在性校验
    dataset = manifest.get("dataset")
    if not isinstance(dataset, Mapping):
        errors.append("dataset 必须为对象")
    else:
        ds_raw_path = dataset.get("path")
        ds_sha = dataset.get("sha256")
        cutoff = dataset.get("cutoff_protocol")
        if not _is_non_empty_str(ds_raw_path):
            errors.append("dataset.path 必须为非空字符串")
        if not _is_non_empty_str(ds_sha) or len(str(ds_sha).strip()) != 64:
            errors.append("dataset.sha256 必须为 64 位十六进制 SHA-256")
        if cutoff not in ALLOWED_CUTOFF_PROTOCOLS:
            errors.append(
                f"dataset.cutoff_protocol 非法（{cutoff!r}），仅允许：{', '.join(ALLOWED_CUTOFF_PROTOCOLS)}"
            )

        if check_dataset_file and _is_non_empty_str(ds_raw_path):
            ds_path = _resolve_repo_path(str(ds_raw_path), root)
            if not ds_path.is_file():
                errors.append(f"dataset.path 文件不存在：{ds_path}")
            else:
                actual_sha = sha256_file(ds_path)
                if _is_non_empty_str(ds_sha) and actual_sha.lower() != str(ds_sha).strip().lower():
                    errors.append(
                        f"dataset.sha256 不匹配：manifest={ds_sha}，实测={actual_sha}"
                    )
                if ds_path.suffix.lower() == ".parquet" and required_columns:
                    actual_cols = set(_read_parquet_columns(ds_path))
                    missing_cols = [col for col in required_columns if col not in actual_cols]
                    if missing_cols:
                        errors.append(f"dataset 缺少 feature_contract 必填列：{missing_cols}")

    return errors


def check_observed_quote_eligibility(df: pd.DataFrame) -> dict[str, Any]:
    """真报价双字段资格检查：同时校验 pool_tag / price_origin / is_star / kind，拦截半场主让角*混入。"""
    required = ("pool_tag", "price_origin", "is_star", "kind")
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"真报价资格检查缺少必填列：{missing}")

    pool_tag = df["pool_tag"].fillna("").astype(str)
    price_origin = df["price_origin"].fillna("").astype(str)
    is_star = pd.to_numeric(df["is_star"], errors="coerce").fillna(-1).astype(np.int64)
    kind = df["kind"].fillna("").astype(str)
    market_key = (
        df["market_key"].fillna("").astype(str)
        if "market_key" in df.columns
        else pd.Series("", index=df.index)
    )
    mcat = df["mcat"].fillna("").astype(str) if "mcat" in df.columns else pd.Series("", index=df.index)
    is_half = (
        pd.to_numeric(df["is_half"], errors="coerce").fillna(0).astype(np.int64)
        if "is_half" in df.columns
        else pd.Series(np.zeros(len(df), dtype=np.int64), index=df.index)
    )

    is_corner_asian_half = market_key.eq("corner_asian_half") | (
        mcat.eq("corner") & kind.eq("hcap") & is_half.eq(1)
    )
    eligible_mask = (
        pool_tag.eq("Real_Asian")
        & price_origin.eq("observed")
        & is_star.eq(0)
        & kind.isin(("total", "hcap"))
        & (~is_corner_asian_half)
    )

    violations: list[dict[str, Any]] = []
    bad_idx = np.flatnonzero(~eligible_mask.to_numpy(dtype=bool))
    for pos in bad_idx:
        reasons: list[str] = []
        if bool(is_corner_asian_half.iloc[pos]):
            reasons.append("corner_asian_half_model_derived_leak")
        if price_origin.iloc[pos] != "observed":
            reasons.append(f"price_origin={price_origin.iloc[pos]}")
        if pool_tag.iloc[pos] != "Real_Asian":
            reasons.append(f"pool_tag={pool_tag.iloc[pos]}")
        if int(is_star.iloc[pos]) != 0:
            reasons.append(f"is_star={int(is_star.iloc[pos])}")
        if kind.iloc[pos] not in ("total", "hcap"):
            reasons.append(f"kind={kind.iloc[pos]}")
        violations.append(
            {
                "row_index": int(pos),
                "market_key": str(market_key.iloc[pos]),
                "pool_tag": str(pool_tag.iloc[pos]),
                "price_origin": str(price_origin.iloc[pos]),
                "is_star": int(is_star.iloc[pos]),
                "kind": str(kind.iloc[pos]),
                "reasons": reasons,
            }
        )

    return {
        "ok": len(violations) == 0,
        "total_rows": int(len(df)),
        "eligible_rows": int(eligible_mask.sum()),
        "ineligible_rows": int(len(violations)),
        "eligible_mask": eligible_mask.to_numpy(dtype=bool),
        "violations": violations,
    }


def validate_window_ref_origins(
    window_records: Sequence[Mapping[str, Any]],
    *,
    min_valid_n: int = 200,
    expected_window_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """逐窗标尺出处、有效样本量与精确窗口集合校验；拦截缺月补重复月凑数、跨域混用标尺与样本不足。"""
    if not window_records:
        return {
            "status": "INVALID",
            "ok": False,
            "reasons": ["window_records 为空，缺少逐窗标尺记录"],
            "window_count": 0,
            "unique_window_count": 0,
            "min_valid_n": int(min_valid_n),
            "ref_origins": [],
        }

    required_keys = ("window_id", "ref_origin", "valid_n", "row_keys_hash", "scale_mode")
    invalid_reasons: list[str] = []
    inconclusive_reasons: list[str] = []
    ref_origins: list[str] = []
    seen_window_ids: set[str] = set()
    duplicate_window_ids: list[str] = []

    for idx, rec in enumerate(window_records):
        win_label = str(rec.get("window_id") or f"index={idx}").strip()
        missing = [k for k in required_keys if k not in rec or rec[k] is None or rec[k] == ""]
        if missing:
            invalid_reasons.append(f"窗口 {win_label} 缺少必填标尺字段：{missing}")
            continue

        if win_label in seen_window_ids:
            duplicate_window_ids.append(win_label)
        else:
            seen_window_ids.add(win_label)

        scale_mode = rec["scale_mode"]
        if scale_mode not in ALLOWED_SCALE_MODES:
            invalid_reasons.append(f"窗口 {win_label} scale_mode 非法：{scale_mode!r}")

        ref_origin = str(rec["ref_origin"]).strip()
        ref_origins.append(ref_origin)
        if "mixed" in ref_origin.lower():
            invalid_reasons.append(f"窗口 {win_label} 禁止使用混域标尺 ref_origin={ref_origin!r}")

        valid_n = rec["valid_n"]
        if isinstance(valid_n, bool) or not isinstance(valid_n, int) or valid_n < 0:
            invalid_reasons.append(f"窗口 {win_label} valid_n 非法：{valid_n!r}")
        elif valid_n < int(min_valid_n):
            inconclusive_reasons.append(
                f"窗口 {win_label} 有效校准样本不足（valid_n={valid_n} < {int(min_valid_n)}）"
            )

    if duplicate_window_ids:
        invalid_reasons.append(
            f"检测到重复 window_id（禁止缺月后复制相邻月凑数）：{sorted(set(duplicate_window_ids))}"
        )

    if expected_window_ids is not None:
        expected_set = {str(w).strip() for w in expected_window_ids if str(w).strip()}
        missing_wins = sorted(expected_set - seen_window_ids)
        extra_wins = sorted(seen_window_ids - expected_set)
        if missing_wins:
            invalid_reasons.append(f"缺少预注册窗口：{missing_wins}")
        if extra_wins:
            invalid_reasons.append(f"存在未预注册窗口：{extra_wins}")

    unique_origins = sorted(set(ref_origins))
    if len(unique_origins) > 1:
        invalid_reasons.append(
            f"检测到跨训练域混用标尺 ref_origin：{unique_origins}"
        )

    if invalid_reasons:
        status = "INVALID"
    elif inconclusive_reasons:
        status = "INCONCLUSIVE"
    else:
        status = "PASS"

    return {
        "status": status,
        "ok": status == "PASS",
        "reasons": [*invalid_reasons, *inconclusive_reasons],
        "window_count": len(window_records),
        "unique_window_count": len(seen_window_ids),
        "min_valid_n": int(min_valid_n),
        "ref_origins": unique_origins,
    }


def _stable_json_hash(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _as_float(mapping: Mapping[str, Any], key: str) -> float | None:
    val = mapping.get(key)
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def evaluate_verdict(
    manifest: Mapping[str, Any],
    evidence_receipts: Mapping[str, Any] | None,
    *,
    require_l3: bool = True,
) -> dict[str, Any]:
    """按五线独立北极星与证据闸门自动推导唯一判词；严禁直接信任外部填入的 PASS。"""
    lane = str(manifest.get("lane") or "")
    exp_id = str(manifest.get("experiment_id") or "UNKNOWN")
    profile = LANE_METRIC_PROFILES.get(lane)
    receipts = dict(evidence_receipts or {})
    blockers: list[str] = []

    # 1. 证据完整性与防伪造闸门（优先级最高）
    if profile is None:
        blockers.append(f"未知产品线 lane={lane!r}")
    if manifest.get("open_season_used") is not False:
        blockers.append("open_season_used 不为 false，违反 26/27 开放季禁用红线")
    if receipts.get("evidence_valid") is False:
        blockers.append("收据显式标记 evidence_valid=false")

    evidence = receipts.get("evidence") if isinstance(receipts.get("evidence"), Mapping) else {}
    if require_l3 and not _is_non_empty_str(evidence.get("l3")):
        blockers.append("缺少完整 L3 实证收据（evidence.l3 为空），禁止发出 PASS")

    window_records = receipts.get("window_records")
    expected_wins = receipts.get("expected_window_ids")
    win_summary = "n/a"
    if isinstance(window_records, Sequence) and not isinstance(window_records, (str, bytes)):
        w_check = validate_window_ref_origins(
            window_records,
            min_valid_n=int(receipts.get("min_valid_n", 200)),
            expected_window_ids=expected_wins if isinstance(expected_wins, Sequence) else None,
        )
        win_summary = f"{w_check['unique_window_count']}/{len(expected_wins) if isinstance(expected_wins, Sequence) else w_check['window_count']}"
        if not w_check["ok"]:
            blockers.extend(w_check["reasons"])
    else:
        blockers.append("缺少逐窗标尺收据 window_records")

    comparisons = receipts.get("comparisons") if isinstance(receipts.get("comparisons"), Mapping) else {}
    bare = comparisons.get("bare") if isinstance(comparisons.get("bare"), Mapping) else None
    incumbent = comparisons.get("incumbent") if isinstance(comparisons.get("incumbent"), Mapping) else None
    fair_adapt = comparisons.get("fair_adapt") if isinstance(comparisons.get("fair_adapt"), Mapping) else None
    if bare is None or incumbent is None or fair_adapt is None:
        blockers.append("缺少五列对决核心收据（bare / incumbent / fair_adapt 不可为空）")

    if blockers:
        summary = f"REJECT_EVIDENCE_INVALID | {lane} | id={exp_id} | windows={win_summary} | 原因: {blockers[0]} | 动作: 保留现役"
        return {"result": "REJECT_EVIDENCE_INVALID", "blockers": blockers, "one_line_summary": summary}

    assert bare is not None and incumbent is not None and fair_adapt is not None and profile is not None

    # 2. 纯模型本体闸门（固定 K 仅作排序诊断，不作配额）
    model_blockers: list[str] = []
    if bare.get("passed") is False:
        model_blockers.append(str(bare.get("reason") or "纯模型裸分未通过预注册门槛"))
    bare_ll_delta = _as_float(bare, "delta_logloss")
    if bare_ll_delta is not None and bare_ll_delta > 0.001:
        model_blockers.append(f"纯模型 LogLoss 恶化（Δ={bare_ll_delta:+.5f}）")
    bare_unb_delta = _as_float(bare, "delta_unbeaten_pp")
    if bare_unb_delta is not None and bare_unb_delta < -0.50:
        model_blockers.append(f"纯模型排序诊断不败率显著下降（Δ={bare_unb_delta:+.2f}pp）")

    if model_blockers:
        summary = f"REJECT_MODEL | {lane} | id={exp_id} | windows={win_summary} | 原因: {model_blockers[0]} | 动作: 保留现役"
        return {"result": "REJECT_MODEL", "blockers": model_blockers, "one_line_summary": summary}

    # 3. 分产品线自然出单北极星与硬护栏闸门（fair_adapt vs incumbent；必填风险字段缺失一律 fail-closed）
    missing_receipts: list[str] = []
    policy_blockers: list[str] = []
    if lane in ("big5_live", "big5_early"):
        inc_unb = _as_float(incumbent, "unbeaten_rate")
        cand_unb = _as_float(fair_adapt, "unbeaten_rate")
        inc_dd = _as_float(incumbent, "pure_unit_dd")
        cand_dd = _as_float(fair_adapt, "pure_unit_dd")
        inc_st = _as_float(incumbent, "max_losing_streak")
        cand_st = _as_float(fair_adapt, "max_losing_streak")
        inc_pu = _as_float(incumbent, "pure_unit")
        cand_pu = _as_float(fair_adapt, "pure_unit")
        cand_roi = _as_float(fair_adapt, "roi_pct")

        for field_name, val in (
            ("incumbent.unbeaten_rate", inc_unb),
            ("fair_adapt.unbeaten_rate", cand_unb),
            ("incumbent.pure_unit_dd", inc_dd),
            ("fair_adapt.pure_unit_dd", cand_dd),
            ("incumbent.max_losing_streak", inc_st),
            ("fair_adapt.max_losing_streak", cand_st),
            ("incumbent.pure_unit", inc_pu),
            ("fair_adapt.pure_unit", cand_pu),
            ("fair_adapt.roi_pct", cand_roi),
        ):
            if val is None:
                missing_receipts.append(f"缺少必填风控收据字段 {field_name}")

        if not missing_receipts:
            assert inc_unb is not None and cand_unb is not None and inc_dd is not None and cand_dd is not None
            assert inc_st is not None and cand_st is not None and inc_pu is not None and cand_pu is not None
            assert cand_roi is not None
            if (cand_unb - inc_unb) < float(profile["min_unbeaten_delta_pp"]):
                policy_blockers.append(
                    f"自然出单不败率跌破非劣界（{inc_unb:.2f}% → {cand_unb:.2f}%，禁止靠多出单换纯 unit）"
                )
            if (cand_dd - inc_dd) > float(profile["max_dd_delta"]):
                policy_blockers.append(f"纯 unit 日级回撤超护栏（{inc_dd:.2f} → {cand_dd:.2f}）")
            if (cand_st - inc_st) > float(profile["max_streak_delta"]):
                policy_blockers.append(f"最长连黑单超护栏（{int(inc_st)} → {int(cand_st)}）")
            if profile.get("require_pure_unit_non_worse") and cand_pu < inc_pu:
                policy_blockers.append(f"累计纯 unit 低于现役（{inc_pu:+.1f} → {cand_pu:+.1f}）")
            if cand_roi < float(profile["min_roi_pct"]):
                policy_blockers.append(f"实盘港水 ROI 跌破护栏（{cand_roi:+.2f}%）")
            added_unb = _as_float(fair_adapt, "added_unbeaten_rate")
            if added_unb is not None and added_unb < 55.0:
                policy_blockers.append(f"自然新增单质量低于底线（{added_unb:.2f}% < 55.0%）")

    elif lane == "ww_win_dd":
        inc_hit = _as_float(incumbent, "hit_rate")
        cand_hit = _as_float(fair_adapt, "hit_rate")
        inc_st = _as_float(incumbent, "max_losing_streak")
        cand_st = _as_float(fair_adapt, "max_losing_streak")
        for field_name, val in (
            ("incumbent.hit_rate", inc_hit),
            ("fair_adapt.hit_rate", cand_hit),
            ("incumbent.max_losing_streak", inc_st),
            ("fair_adapt.max_losing_streak", cand_st),
        ):
            if val is None:
                missing_receipts.append(f"缺少必填收据字段 {field_name}")
        if not missing_receipts:
            assert inc_hit is not None and cand_hit is not None and inc_st is not None and cand_st is not None
            if (cand_hit - inc_hit) < float(profile["min_hit_delta_pp"]):
                policy_blockers.append(f"WW 命中率跌破非劣界（{inc_hit:.2f}% → {cand_hit:.2f}%）")
            if (cand_st - inc_st) > float(profile["max_streak_delta"]):
                policy_blockers.append(f"WW 最长连不中超护栏（{int(inc_st)} → {int(cand_st)}）")

    elif lane == "jc_big5_2x1":
        inc_net = _as_float(incumbent, "net_profit_cny")
        cand_net = _as_float(fair_adapt, "net_profit_cny")
        inc_dd = _as_float(incumbent, "daily_dd_cny")
        cand_dd = _as_float(fair_adapt, "daily_dd_cny")
        for field_name, val in (
            ("incumbent.net_profit_cny", inc_net),
            ("fair_adapt.net_profit_cny", cand_net),
            ("incumbent.daily_dd_cny", inc_dd),
            ("fair_adapt.daily_dd_cny", cand_dd),
        ):
            if val is None:
                missing_receipts.append(f"缺少必填收据字段 {field_name}")
        if not missing_receipts:
            assert inc_net is not None and cand_net is not None and inc_dd is not None and cand_dd is not None
            if (cand_net - inc_net) < float(profile["min_net_profit_delta_cny"]):
                policy_blockers.append(f"竞彩 ¥1,000 模拟净收益低于现役（{inc_net:+.0f} → {cand_net:+.0f} 元）")
            if (cand_dd - inc_dd) > float(profile["max_dd_delta_cny"]):
                policy_blockers.append(f"竞彩日级回撤超护栏（{inc_dd:.0f} → {cand_dd:.0f} 元）")

    elif lane == "zc_leadgen":
        inc_gh = _as_float(incumbent, "golden_hit_rate")
        cand_gh = _as_float(fair_adapt, "golden_hit_rate")
        inc_miss = _as_float(incumbent, "max_miss_streak")
        cand_miss = _as_float(fair_adapt, "max_miss_streak")
        for field_name, val in (
            ("incumbent.golden_hit_rate", inc_gh),
            ("fair_adapt.golden_hit_rate", cand_gh),
            ("incumbent.max_miss_streak", inc_miss),
            ("fair_adapt.max_miss_streak", cand_miss),
        ):
            if val is None:
                missing_receipts.append(f"缺少必填收据字段 {field_name}")
        if not missing_receipts:
            assert inc_gh is not None and cand_gh is not None and inc_miss is not None and cand_miss is not None
            if (cand_gh - inc_gh) < float(profile["min_golden_hit_delta_pp"]):
                policy_blockers.append(f"传足黄金期中奖率低于现役（{inc_gh:.2f}% → {cand_gh:.2f}%）")
            if (cand_miss - inc_miss) > float(profile["max_miss_streak_delta"]):
                policy_blockers.append(f"传足最长连不中超护栏（{int(inc_miss)} → {int(cand_miss)}）")

    if missing_receipts:
        summary = f"REJECT_EVIDENCE_INVALID | {lane} | id={exp_id} | windows={win_summary} | 原因: {missing_receipts[0]} | 动作: 保留现役"
        return {"result": "REJECT_EVIDENCE_INVALID", "blockers": missing_receipts, "one_line_summary": summary}

    if policy_blockers:
        summary = f"POLICY_MISMATCH | {lane} | id={exp_id} | windows={win_summary} | 失败: {policy_blockers[0]} | 动作: 保留现役"
        return {"result": "POLICY_MISMATCH", "blockers": policy_blockers, "one_line_summary": summary}

    summary = f"PASS | {lane} | id={exp_id} | windows={win_summary} | 主指标={profile['primary_metric']} 通过 | 动作: 进入影子审批"
    return {"result": "PASS", "blockers": [], "one_line_summary": summary}


def build_decision_card(
    manifest: Mapping[str, Any],
    *,
    run_id: str,
    metrics: Mapping[str, Any] | None = None,
    require_l3: bool = True,
) -> dict[str, Any]:
    """按重构审计 §2.2 与源码深审 §2.2 生成不可变五列对决决策卡；判词由真自动裁决器推导，禁外部伪造 PASS。"""
    if not _is_non_empty_str(run_id):
        raise ValueError("run_id 必须为非空字符串")

    metrics_obj = dict(metrics or {})
    raw_comparisons = metrics_obj.get("comparisons")
    comparisons: dict[str, Any] = {}
    if isinstance(raw_comparisons, Mapping):
        for slot in COMPARISON_SLOTS:
            comparisons[slot] = raw_comparisons.get(slot)
    else:
        for slot in COMPARISON_SLOTS:
            comparisons[slot] = None

    raw_evidence = metrics_obj.get("evidence")
    evidence = {
        "l1": raw_evidence.get("l1") if isinstance(raw_evidence, Mapping) else None,
        "l2": raw_evidence.get("l2") if isinstance(raw_evidence, Mapping) else None,
        "l3": raw_evidence.get("l3") if isinstance(raw_evidence, Mapping) else None,
        "shadow": raw_evidence.get("shadow") if isinstance(raw_evidence, Mapping) else None,
    }

    verdict = evaluate_verdict(manifest, metrics_obj, require_l3=require_l3)
    result = verdict["result"]
    blockers = list(verdict["blockers"])
    one_line_summary = verdict["one_line_summary"]

    candidate_budget = int(
        (metrics_obj.get("policy_search") or {}).get("candidate_budget", 8)
        if isinstance(metrics_obj.get("policy_search"), Mapping)
        else 8
    )

    dataset = manifest.get("dataset") or {}
    windows_spec = manifest.get("windows_spec") or {}
    locked_k = manifest.get("locked_k") or {}
    feature_contract = manifest.get("feature_contract") or {}
    lane = str(manifest["lane"])

    promotion_eligible = bool(result == "PASS" and len(blockers) == 0)

    return {
        "schema_version": "p0.decision_card.v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": str(manifest["experiment_id"]),
        "run_id": str(run_id),
        "base_commit": str(manifest["base_commit"]),
        "lane": lane,
        "lane_metric_profile": dict(LANE_METRIC_PROFILES.get(lane) or {}),
        "data": {
            "snapshot": str(dataset.get("sha256", "")),
            "universe": _stable_json_hash(
                {
                    "lane": lane,
                    "cutoff_protocol": dataset.get("cutoff_protocol"),
                    "feature_contract_id": feature_contract.get("contract_id"),
                }
            ),
            "windows": _stable_json_hash(windows_spec),
            "locked_k": dict(locked_k),
        },
        "identities": {
            "fit_id": str(manifest["fit_id"]),
            "eval_id": str(manifest["eval_id"]),
            "policy_id": str(manifest["policy_id"]),
        },
        "comparisons": comparisons,
        "policy_search": {
            "candidate_budget": candidate_budget,
            "validation": "nested_forward",
            "open_season_used": False,
        },
        "evidence": evidence,
        "result": result,
        "blockers": blockers,
        "one_line_summary": one_line_summary,
        "promotion": {
            "eligible": promotion_eligible,
            "approval_required": True,
        },
    }


def write_decision_card(card: Mapping[str, Any], out_path: Path) -> Path:
    """真正 no-clobber 原子创建不可变决策卡；并发写入同一路径时仅一方成功、赢家字节永不被覆写。"""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(card, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    try:
        fd = os.open(str(target), flags, 0o644)
    except FileExistsError as exc:
        raise FileExistsError(f"决策卡目标已存在，拒绝覆写：{target}") from exc
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        if target.exists():
            target.unlink(missing_ok=True)
        raise
    return target


def run_replay_check(
    manifest: Mapping[str, Any],
    *,
    root: Path = ROOT,
) -> dict[str, Any]:
    """只读 A/A 等价自检：复用 eval_benchmark 回放现役基准 OOF 并核对 15 列与客角 1.55 补漏边界。"""
    from scripts import eval_benchmark as eb

    ds_cfg = manifest.get("dataset") or {}
    ds_path = _resolve_repo_path(str(ds_cfg.get("path", "")), root)
    if not ds_path.is_file():
        return {
            "status": "SKIPPED",
            "reason": f"本机缺少大底表 Parquet，优雅跳过只读回放：{ds_path}",
        }

    replay_cfg = manifest.get("replay") if isinstance(manifest.get("replay"), Mapping) else {}
    oof_dir = (
        _resolve_repo_path(str(replay_cfg["oof_dir"]), root)
        if _is_non_empty_str(replay_cfg.get("oof_dir"))
        else eb.J1_OOF_DIR
    )
    oof_arm = str(replay_cfg.get("oof_arm") or eb.J1_NAME)
    arm_dir = oof_dir / oof_arm
    if not arm_dir.is_dir():
        return {
            "status": "SKIPPED",
            "reason": f"本机缺少现役基准 OOF 目录，优雅跳过只读回放：{arm_dir}",
        }

    # 优先使用 manifest 内冻结策略快照，未提供时才只读现役 active.json 作基线对比。
    if isinstance(manifest.get("policy"), Mapping):
        active = dict(manifest["policy"])
    else:
        active = json.loads((root / "model/registry/deployments/active.json").read_text(encoding="utf-8"))
    track = str(replay_cfg.get("track") or "live_j1")
    score_col = str(replay_cfg.get("score_col") or "score_zpen_015")
    watchlist = set(active.get("watchlist_only_markets") or [])
    market_thresholds = dict(active.get("live_market_regular_thresholds") or {})

    # 1. 复用 eval_benchmark.replay_oof 加载 36 窗 OOF（内部自动校验 zpen 线性缓存误差 <= 1e-12）
    oof = eb.replay_oof(oof_dir, oof_arm, ds_path, track=track)
    eligible = eb._eligible_pool(oof, active)
    active_weeks, season_weeks, _ = eb._week_context(eligible)

    # 2. 路径 A：经生产 split_daily_tiers 原始入口
    from core.picks_common import split_daily_tiers

    prod_in = eligible.copy()
    prod_in["score"] = pd.to_numeric(prod_in[score_col], errors="coerce")
    if watchlist:
        prod_in = prod_in.loc[~prod_in.get("market", pd.Series("", index=prod_in.index)).isin(watchlist)].copy()
    picks_prod_path, _, _ = split_daily_tiers(
        prod_in,
        thresholds=active.get("thresholds"),
        watchlist_top_n=int(active.get("daily_watchlist_top_n", 2)),
        match_cap=int(active.get("max_picks_per_match", 1)),
        market_regular_thresholds=market_thresholds,
    )
    # 3. 路径 B：经唯一纯 selector 契约（eval_benchmark.select_picks）做逐键 A/A 比对
    picks_fast_path = eb.select_picks(
        oof,
        active,
        score_col=score_col,
        watchlist=watchlist,
        market_regular_thresholds=market_thresholds,
    )

    keys_prod = sorted(eb._bet_keys(picks_prod_path).tolist())
    keys_fast = sorted(eb._bet_keys(picks_fast_path).tolist())
    keys_exact_match = keys_prod == keys_fast

    metrics_prod = eb.evaluate(picks_prod_path, active_weeks, season_weeks)
    metrics_fast = eb.evaluate(picks_fast_path, active_weeks, season_weeks)
    core_fields = (
        "picks",
        "unbeaten_rate",
        "win_rate_no_push",
        "pure_unit",
        "pure_unit_dd",
        "pnl_u",
        "max_dd_u",
        "roi_pct",
        "max_losing_streak",
        "max_losing_days",
    )
    metrics_match = all(metrics_prod[k] == metrics_fast[k] for k in core_fields) and (
        metrics_prod["reference_26_27"]["pure_unit"] == metrics_fast["reference_26_27"]["pure_unit"]
    )

    # 4. 核对客角 >= 1.55 空场补漏：0 抢占原有 >= 1.82 正式单，且新增单全部为客队角球*空场补漏
    picks_no_fill = eb.select_picks(
        oof,
        active,
        score_col=score_col,
        watchlist=watchlist,
        market_regular_thresholds=None,
    )
    base_keys = set(eb._bet_keys(picks_no_fill).tolist())
    fill_keys = set(keys_prod)
    preempted = sorted(base_keys - fill_keys)
    added_keys = fill_keys - base_keys
    added_rows = picks_prod_path.loc[eb._bet_keys(picks_prod_path).isin(added_keys)]
    allowed_fill_markets = set(market_thresholds.keys())
    added_markets_valid = set(added_rows["market"].astype(str).tolist()).issubset(allowed_fill_markets)
    base_match_ids = set(pd.to_numeric(picks_no_fill["match_id"], errors="raise").astype(np.int64).tolist())
    added_match_ids = set(pd.to_numeric(added_rows["match_id"], errors="raise").astype(np.int64).tolist())
    empty_match_only = len(base_match_ids & added_match_ids) == 0

    all_ok = keys_exact_match and metrics_match and len(preempted) == 0 and added_markets_valid and empty_match_only
    return {
        "status": "PASS" if all_ok else "FAIL",
        "track": track,
        "oof_arm": oof_arm,
        "zpen_max_abs_error": float(eb.ZPEN_MAX_ABS_ERROR.get(track, 0.0)),
        "keys_exact_match": keys_exact_match,
        "metrics_exact_match": metrics_match,
        "bet_keys_sha256": _stable_json_hash(keys_prod),
        "away_corner_fill_audit": {
            "base_picks_ge_182": int(len(picks_no_fill)),
            "with_fill_picks": int(len(picks_prod_path)),
            "added_fill_picks": int(len(added_rows)),
            "preempted_count": int(len(preempted)),
            "added_markets_valid": added_markets_valid,
            "empty_match_only": empty_match_only,
        },
        "core_15col_summary": {
            **{k: metrics_prod[k] for k in core_fields},
            "pure_unit_2026_27": metrics_prod["reference_26_27"]["pure_unit"],
        },
    }


def build_s0_freeze(
    *,
    root: Path = ROOT,
    active_json_path: Path | None = None,
) -> dict[str, Any]:
    """构建 S0 五线现役基线不可变封存清单，并严格校验所有现役模型包真实 SHA-256。"""
    import sqlite3
    import subprocess

    active_path = active_json_path or (root / "model" / "registry" / "deployments" / "active.json")
    active = json.loads(active_path.read_text(encoding="utf-8-sig"))

    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        git_sha = "UNKNOWN"

    # 校验全部五线现役包 + 回滚包真实文件摘要与 active.json 声明一致。
    bundle_checks: dict[str, dict[str, Any]] = {}
    package_entries = [
        ("big5_early", active.get("packages", {}).get("prod", {})),
        ("big5_live", active.get("packages", {}).get("prod_live", {})),
        ("big5_rollback_v30", active.get("packages", {}).get("rollback_target", {})),
        ("jc_big5_2x1", active.get("addons", {}).get("jc_big5_2x1", {})),
        ("ww_win_dd", active.get("addons", {}).get("ww_win_dd", {})),
        ("zc_leadgen", active.get("addons", {}).get("zc_leadgen", {})),
    ]
    for lane_key, meta in package_entries:
        rel = str(meta.get("package_path") or "")
        expected = str(meta.get("package_sha256") or "")
        if not rel or not expected:
            raise ValueError(f"S0 封存失败：{lane_key} 在 active.json 中缺少 package_path 或 package_sha256")
        fpath = _resolve_repo_path(rel, root)
        if not fpath.is_file():
            raise FileNotFoundError(f"S0 封存失败：{lane_key} 模型包文件缺失：{fpath}")
        actual = sha256_file(fpath)
        if actual.lower() != expected.lower():
            raise ValueError(f"S0 封存失败：{lane_key} SHA-256 不匹配（声明={expected}，实际={actual}）")
        bundle_checks[lane_key] = {
            "package_path": rel,
            "package_sha256": actual,
            "size_bytes": int(fpath.stat().st_size),
            "verified": True,
        }

    # 封存五大双轨现役底表摘要（存在时精确记录 SHA-256）。
    datasets_info: dict[str, Any] = {}
    for ds_name, rel in (
        ("big5_live_j1", "model/artifacts/datasets/big5_v32_dataset.parquet"),
        ("big5_early_1900", "model/artifacts/datasets/big5_v32_early1900_dataset.parquet"),
    ):
        ds_path = root / rel
        if ds_path.is_file():
            datasets_info[ds_name] = {
                "path": rel,
                "sha256": sha256_file(ds_path),
                "size_bytes": int(ds_path.stat().st_size),
            }

    # 只读记录 SQLite 主库与体彩库状态（仅元信息与赛季计数，不修改库）。
    db_info: dict[str, Any] = {}
    main_db = root / "data" / "europe_football.sqlite3"
    if main_db.is_file():
        con = sqlite3.connect(f"file:{main_db.as_posix()}?mode=ro", uri=True)
        try:
            seasons = {
                str(r[0]): int(r[1])
                for r in con.execute("SELECT season, COUNT(*) FROM fixtures GROUP BY season ORDER BY season").fetchall()
            }
        finally:
            con.close()
        db_info["main_db"] = {
            "path": "data/europe_football.sqlite3",
            "size_bytes": int(main_db.stat().st_size),
            "fixtures_by_season": seasons,
        }
    lot_db = root / "data" / "jingcai_lottery.sqlite3"
    if lot_db.is_file():
        db_info["lottery_db"] = {
            "path": "data/jingcai_lottery.sqlite3",
            "size_bytes": int(lot_db.stat().st_size),
        }

    return {
        "schema_version": "1.0",
        "freeze_stage": "S0",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_sha,
        "active_json_sha256": sha256_file(active_path),
        "active_policy_snapshot": {
            "pool": active.get("pool"),
            "min_hk": active.get("min_hk"),
            "min_season_round": active.get("min_season_round"),
            "max_picks_per_match": active.get("max_picks_per_match"),
            "watchlist_only_markets": active.get("watchlist_only_markets"),
            "track_thresholds": active.get("track_thresholds"),
            "live_market_regular_thresholds": active.get("live_market_regular_thresholds"),
            "early_drop_derived_corner": active.get("early_drop_derived_corner"),
            "vip_policy": active.get("vip_policy"),
            "vip_consensus_early_min": active.get("vip_consensus_early_min"),
            "vip_stake_units": active.get("vip_stake_units"),
        },
        "bundles": bundle_checks,
        "datasets": datasets_info,
        "databases": db_info,
    }


def _cmd_freeze(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    payload = build_s0_freeze(root=ROOT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite:
        tmp = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, out_path)
        written = out_path
    else:
        written = write_decision_card(payload, out_path)
    print(json.dumps({
        "command": "freeze",
        "ok": True,
        "out": str(written),
        "git_commit": payload["git_commit"],
        "verified_bundles": sorted(payload["bundles"].keys()),
    }, ensure_ascii=False, indent=2))
    return 0


def _cmd_explore(args: argparse.Namespace) -> int:
    """在冻结 OOF Parquet 上执行 ADR-006 自由探索模式（仅发现线索，严禁碰 26/27）。"""
    from model.policy import run_free_explore

    df = pd.read_parquet(Path(args.oof))
    watchlist = frozenset(m.strip() for m in str(args.watchlist).split(",") if m.strip()) if args.watchlist else frozenset()
    res = run_free_explore(df, score_col=args.score_col, watchlist_markets=watchlist, top_n=int(args.top_n))
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def _cmd_adapt(args: argparse.Namespace) -> int:
    """按权威产品线执行 A/B 严格等预算嵌套前向策略适配（不支持 lane 硬阻断，默认隔离 26/27）。"""
    from model.policy.auto_adapt import (
        format_human_verdict_card,
        resolve_lane_policy_spec,
        run_nested_policy_adapt,
    )

    active_path = ROOT / "model/registry/deployments/active.json"
    active_cfg = json.loads(active_path.read_text(encoding="utf-8-sig")) if active_path.is_file() else {}
    try:
        p0, grid, default_wl = resolve_lane_policy_spec(args.lane, active_cfg)
    except ValueError as exc:
        print(json.dumps({"command": "adapt", "ok": False, "lane": args.lane, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 1

    df = pd.read_parquet(Path(args.oof))
    watchlist = (
        frozenset(m.strip() for m in str(args.watchlist).split(",") if m.strip())
        if args.watchlist
        else default_wl
    )
    adapt = run_nested_policy_adapt(
        df,
        score_a_col=args.score_a_col,
        score_b_col=args.score_b_col,
        grid=grid,
        p0=p0,
        watchlist_markets=watchlist,
        lane=args.lane,
        include_ref_2627=bool(getattr(args, "unlock_ref_2627", False)),
    )
    a_s, b_s = adapt["A_star"], adapt["B_star"]
    profile = LANE_METRIC_PROFILES[args.lane]
    roi_ok = b_s["hk_roi"] is not None and b_s["hk_roi"] >= float(profile.get("min_roi_pct", 0.0))
    pu_ok = (not profile.get("require_pure_unit_non_worse", False)) or (b_s["pure_unit"] >= a_s["pure_unit"])
    verdict = "DEV_ONLY" if (
        b_s["unbeaten_rate"] - a_s["unbeaten_rate"] >= float(profile["min_unbeaten_delta_pp"])
        and b_s["pure_unit_max_dd"] - a_s["pure_unit_max_dd"] <= float(profile["max_dd_delta"])
        and b_s["max_loss_streak"] - a_s["max_loss_streak"] <= int(profile["max_streak_delta"])
        and pu_ok
        and roi_ok
        and (b_s["unbeaten_rate"] - a_s["unbeaten_rate"] >= 0.30 or b_s["pure_unit"] > a_s["pure_unit"])
    ) else "REJECT_POLICY"
    action = "进入 2–4 周影子验证" if verdict == "DEV_ONLY" else "保留现役 V3.4，不晋级"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_file = out_dir / f"{args.exp_id}_adapt_full.json"
    archive_file.write_text(json.dumps(adapt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    card_text = format_human_verdict_card(
        exp_id=args.exp_id,
        lane=args.lane,
        verdict=verdict,
        next_action=action,
        base_commit=args.base_commit,
        adapt_result=adapt,
        archive_path=str(archive_file),
    )
    (out_dir / f"{args.exp_id}_decision_card.txt").write_text(card_text + "\n", encoding="utf-8")
    print(card_text)
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest_opt or args.manifest)
    manifest = load_manifest(manifest_path)
    errors = validate_manifest(manifest, root=ROOT, check_dataset_file=not args.skip_dataset_check)
    summary = {
        "command": "validate",
        "manifest": str(manifest_path),
        "experiment_id": manifest.get("experiment_id"),
        "lane": manifest.get("lane"),
        "base_commit": manifest.get("base_commit"),
        "ok": len(errors) == 0,
        "errors": errors,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


def _cmd_card(args: argparse.Namespace) -> int:
    manifest = load_manifest(Path(args.manifest))
    errors = validate_manifest(manifest, root=ROOT, check_dataset_file=not args.skip_dataset_check)
    if errors:
        print(json.dumps({"command": "card", "ok": False, "errors": errors}, ensure_ascii=False, indent=2))
        return 1
    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8-sig")) if args.metrics else None
    card = build_decision_card(manifest, run_id=args.run_id, metrics=metrics)
    written = write_decision_card(card, Path(args.out))
    print(json.dumps({"command": "card", "ok": True, "out": str(written), "result": card["result"]}, ensure_ascii=False, indent=2))
    return 0


def _cmd_replay_check(args: argparse.Namespace) -> int:
    manifest_path = Path(args.manifest_opt or args.manifest)
    manifest = load_manifest(manifest_path)
    errors = validate_manifest(manifest, root=ROOT, check_dataset_file=False)
    if errors:
        print(json.dumps({"command": "replay-check", "ok": False, "errors": errors}, ensure_ascii=False, indent=2))
        return 1
    result = run_replay_check(manifest, root=ROOT)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] in ("PASS", "SKIPPED") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="P0 最小实验契约 CLI（validate / card / replay-check）")
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="训练前事前契约校验")
    p_val.add_argument("manifest", nargs="?", help="manifest JSON 路径")
    p_val.add_argument("--manifest", dest="manifest_opt", default=None, help="manifest JSON 路径（可选命名参数形式）")
    p_val.add_argument("--skip-dataset-check", action="store_true", help="跳过本地底表文件存在性与 SHA-256 校验")
    p_val.set_defaults(func=_cmd_validate)

    p_card = sub.add_parser("card", help="生成不可变五列对决决策卡（拒绝覆写已存在文件）")
    p_card.add_argument("--manifest", required=True, help="manifest JSON 路径")
    p_card.add_argument("--run-id", required=True, help="本次运行唯一 run_id")
    p_card.add_argument("--out", required=True, help="输出决策卡 JSON 路径")
    p_card.add_argument("--metrics", default=None, help="可选指标汇总 JSON 路径")
    p_card.add_argument("--skip-dataset-check", action="store_true", help="跳过本地底表文件存在性与 SHA-256 校验")
    p_card.set_defaults(func=_cmd_card)

    p_rep = sub.add_parser("replay-check", help="只读 A/A 等价回放自检")
    p_rep.add_argument("manifest", nargs="?", help="manifest JSON 路径")
    p_rep.add_argument("--manifest", dest="manifest_opt", default=None, help="manifest JSON 路径（可选命名参数形式）")
    p_rep.set_defaults(func=_cmd_replay_check)

    p_frz = sub.add_parser("freeze", help="生成并校验 S0 五线现役基线不可变封存清单")
    p_frz.add_argument("--out", default=str(ROOT / "research" / "manifests" / "s0_baseline_freeze.json"), help="输出封存 JSON 路径")
    p_frz.add_argument("--overwrite", action="store_true", help="显式允许覆盖既有 S0 封存清单")
    p_frz.set_defaults(func=_cmd_freeze)

    p_exp = sub.add_parser("explore", help="ADR-006 自由探索模式（放开全 20 池与 cap 快速扫盘，不直接晋级）")
    p_exp.add_argument("--oof", required=True, help="候选 OOF Parquet 路径")
    p_exp.add_argument("--score-col", default="score", help="评分列名")
    p_exp.add_argument("--watchlist", default="", help="逗号分隔观察名单玩法名")
    p_exp.add_argument("--top-n", type=int, default=10, help="展示前 N 组合")
    p_exp.set_defaults(func=_cmd_explore)

    p_adp = sub.add_parser("adapt", help="A/B 等预算嵌套前向策略适配并输出 <=8 行极简裁决单")
    p_adp.add_argument("--exp-id", required=True, help="实验编号")
    p_adp.add_argument("--lane", default="big5_live", choices=ALLOWED_LANES, help="产品线")
    p_adp.add_argument("--oof", required=True, help="包含 A/B 双评分列的 OOF Parquet 路径")
    p_adp.add_argument("--score-a-col", default="score_a", help="基准 A 评分列")
    p_adp.add_argument("--score-b-col", default="score_b", help="候选 B 评分列")
    p_adp.add_argument("--watchlist", default="", help="逗号分隔观察名单玩法名")
    p_adp.add_argument("--base-commit", default="HEAD", help="基线提交 SHA")
    p_adp.add_argument("--out-dir", default=str(ROOT / "research" / "runs"), help="大表静默归档目录")
    p_adp.add_argument("--unlock-ref-2627", action="store_true", help="仅在 Dev 决策冻结后显式解锁 26/27 只读压力参考")
    p_adp.set_defaults(func=_cmd_adapt)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("validate", "replay-check") and not (args.manifest_opt or args.manifest):
        parser.error(f"{args.command} 需要提供 manifest JSON 路径")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

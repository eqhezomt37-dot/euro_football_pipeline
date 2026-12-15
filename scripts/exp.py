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
import tempfile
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
ALLOWED_CARD_RESULTS = ("PASS", "REJECT", "INCONCLUSIVE", "POLICY_MISMATCH", "DATA_DRIFT", "INVALID")
COMPARISON_SLOTS = ("bare", "incumbent", "legacy_transfer", "fair_adapt", "loo")
MAX_WORKERS = 6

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
) -> dict[str, Any]:
    """逐窗标尺出处与有效样本量校验；拦截缺字段、跨域混用标尺与样本不足。"""
    if not window_records:
        return {
            "status": "INVALID",
            "ok": False,
            "reasons": ["window_records 为空，缺少逐窗标尺记录"],
            "window_count": 0,
            "min_valid_n": int(min_valid_n),
            "ref_origins": [],
        }

    required_keys = ("window_id", "ref_origin", "valid_n", "row_keys_hash", "scale_mode")
    invalid_reasons: list[str] = []
    inconclusive_reasons: list[str] = []
    ref_origins: list[str] = []

    for idx, rec in enumerate(window_records):
        win_label = str(rec.get("window_id") or f"index={idx}")
        missing = [k for k in required_keys if k not in rec or rec[k] is None or rec[k] == ""]
        if missing:
            invalid_reasons.append(f"窗口 {win_label} 缺少必填标尺字段：{missing}")
            continue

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
        "min_valid_n": int(min_valid_n),
        "ref_origins": unique_origins,
    }


def _stable_json_hash(payload: Any) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_decision_card(
    manifest: Mapping[str, Any],
    *,
    run_id: str,
    metrics: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """按重构审计 §2.2 生成不可变五列对决决策卡 JSON 结构。"""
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

    result = str(metrics_obj.get("result") or "INCONCLUSIVE")
    if result not in ALLOWED_CARD_RESULTS:
        raise ValueError(f"决策卡 result 非法：{result!r}，仅允许：{ALLOWED_CARD_RESULTS}")

    blockers = list(metrics_obj.get("blockers") or [])
    candidate_budget = int(
        (metrics_obj.get("policy_search") or {}).get("candidate_budget", 8)
        if isinstance(metrics_obj.get("policy_search"), Mapping)
        else 8
    )

    dataset = manifest.get("dataset") or {}
    windows_spec = manifest.get("windows_spec") or {}
    locked_k = manifest.get("locked_k") or {}
    feature_contract = manifest.get("feature_contract") or {}

    promotion_eligible = bool(result == "PASS" and len(blockers) == 0)
    if isinstance(metrics_obj.get("promotion"), Mapping) and "eligible" in metrics_obj["promotion"]:
        promotion_eligible = bool(metrics_obj["promotion"]["eligible"]) and result == "PASS" and len(blockers) == 0

    return {
        "schema_version": "p0.decision_card.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": str(manifest["experiment_id"]),
        "run_id": str(run_id),
        "base_commit": str(manifest["base_commit"]),
        "lane": str(manifest["lane"]),
        "data": {
            "snapshot": str(dataset.get("sha256", "")),
            "universe": _stable_json_hash(
                {
                    "lane": manifest.get("lane"),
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
        "promotion": {
            "eligible": promotion_eligible,
            "approval_required": True,
        },
    }


def write_decision_card(card: Mapping[str, Any], out_path: Path) -> Path:
    """原子写盘不可变决策卡；目标文件已存在时拒绝覆写，防止多窗口互相踩踏。"""
    target = Path(out_path)
    if target.exists():
        raise FileExistsError(f"决策卡目标已存在，拒绝覆写：{target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(card, ensure_ascii=False, indent=2) + "\n"
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if target.exists():
            raise FileExistsError(f"决策卡并发写冲突，目标已存在：{target}")
        os.replace(temp_name, target)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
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

    active = json.loads((root / "model/registry/deployments/active.json").read_text(encoding="utf-8"))
    track = str(replay_cfg.get("track") or "live_j1")
    score_col = str(replay_cfg.get("score_col") or "score_zpen_015")
    watchlist = set(active.get("watchlist_only_markets") or [])
    market_thresholds = dict(active.get("live_market_regular_thresholds") or {})

    # 1. 复用 eval_benchmark.replay_oof 加载 36 窗 OOF（内部自动校验 zpen 线性缓存误差 <= 1e-12）
    oof = eb.replay_oof(oof_dir, oof_arm, ds_path, track=track)
    eligible = eb._eligible_pool(oof, active)
    active_weeks, season_weeks, _ = eb._week_context(eligible)

    # 2. 路径 A：经 eval_benchmark.select_picks（split_daily_tiers 现役生产选单入口）
    picks_prod_path = eb.select_picks(
        oof,
        active,
        score_col=score_col,
        watchlist=watchlist,
        market_regular_thresholds=market_thresholds,
    )
    # 3. 路径 B：经 eval_benchmark._select_variants（向量化批量评估入口）做 A/A 逐键比对
    picks_fast_path = eb._select_variants(
        eligible,
        active,
        [("aa_check", score_col, frozenset(watchlist))],
        prepared=True,
        market_regular_thresholds=market_thresholds,
    )["aa_check"]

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

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("validate", "replay-check") and not (args.manifest_opt or args.manifest):
        parser.error(f"{args.command} 需要提供 manifest JSON 路径")
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

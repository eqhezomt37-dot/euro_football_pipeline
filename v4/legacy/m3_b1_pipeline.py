"""M3.01 B1 单窗串联器；所有业务判定复用 V4 已登记协议和模块。"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Mapping, Sequence

import polars as pl

from v4.prediction.engine import Engine, FittedRun, Snapshot
from v4.infrastructure.executor import ResearchPlan, WindowResult, run_windows, window_states
from v4.data.features.features_asof import truncate_history
from v4.legacy.m3_protocol import DEV_SEASONS, STRESS_SEASON, load_protocol, protocol_semantic_sha256
from v4.data.polars_ops import normalize_ids
from v4.prediction.sample_recipe import Sample, SampleRecipe, prepare_fold


@dataclass(frozen=True)
class AdmissionResult:
    """保留真实报价准入、行数與缺失掩码摘要，Null 不会被填成 0。"""

    rows: pl.DataFrame
    summary: tuple[Mapping[str, object], ...]
    protocol_sha256: str


def read_frozen_parquet(path: str | Path) -> pl.DataFrame:
    """用 Polars 读取冻结资产，ID 显式规范为 Int64。"""
    frame = pl.read_parquet(path)
    if "match_id" not in frame.columns:
        raise ValueError("冻结样本缺少 match_id")
    return normalize_ids(frame, "match_id")


def admit_legal_quotes(frame: pl.DataFrame, *, features: Sequence[str], product: str,
                       cutoff_utc=None) -> AdmissionResult:
    """按两张冻结底表中可核验的盘口、来源与时钟字段派生 legal_quote。"""
    protocol_document = load_protocol()
    protocol = protocol_document["protocol"]
    required = {"league", "market", "hk_odds", "line", "quote_bookmaker", "price_origin", *features}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"准入缺少真实字段：{sorted(missing)}")
    if product not in {"big5_early", "big5_live"}:
        raise ValueError("M3.01 smoke supports only the two Big5 tracks")
    quote_ok = (pl.col("hk_odds").is_finite() & (pl.col("hk_odds") > 0)
                & pl.col("line").is_finite()
                & pl.col("quote_bookmaker").is_not_null()
                & (pl.col("quote_bookmaker").str.strip_chars().str.len_chars() > 0)
                & pl.col("price_origin").is_not_null()
                & ~pl.col("price_origin").str.to_lowercase().is_in(("synthetic", "derived", "model_derived", "合成", "推导")))
    if product == "big5_early":
        clock_column = "quote_time" if "quote_time" in frame.columns else "decision_as_of_utc"
        if clock_column not in frame.columns:
            raise ValueError("Early 缺少报价时钟证据")
        if cutoff_utc is None:
            if "cutoff_1900_utc" in frame.columns:
                quote_ok &= pl.col(clock_column) <= pl.col("cutoff_1900_utc")
            elif "decision_as_of_utc" in frame.columns:
                quote_ok &= pl.col(clock_column) <= pl.col("decision_as_of_utc")
            else:
                raise ValueError("Early 缺少 19:00 截止时间")
        else:
            quote_ok &= pl.col(clock_column) <= pl.lit(cutoff_utc)
    selected = frame.with_columns(quote_ok.fill_null(False).alias("legal_quote")).filter(pl.col("legal_quote"))
    summary = tuple(
        {
            "league": row["league"], "market": row["market"],
            "legal_quote_rows": int(row["len"]),
            "missing_masks": {name: int(row[name]) for name in features},
        }
        for row in selected.group_by("league", "market", maintain_order=True).agg(
            pl.len().alias("len"),
            *[(pl.col(name).is_null() | (pl.col(name).is_nan() if frame.schema[name].is_float() else pl.lit(False))).sum().alias(name)
              for name in features],
        ).to_dicts()
    )
    return AdmissionResult(selected, summary, protocol_semantic_sha256(protocol_document))


def guard_fit_seasons(seasons: Sequence[str], *, role: str) -> None:
    """训练和 Dev 选参均拒绝 2026-27；仅 stress_read 可读该赛季。"""
    if role not in {"train", "dev_selection", "stress_read"}:
        raise ValueError("unknown season role")
    if role != "stress_read" and STRESS_SEASON in seasons:
        raise ValueError("2026-27 禁止进入训练或 Dev 选参")
    if role == "dev_selection" and any(season not in DEV_SEASONS for season in seasons):
        raise ValueError("Dev 选参季节不在预注册范围")


def mature_labels(frame: pl.DataFrame, *, cutoff_utc, source: str = "floor_150min_proxy") -> pl.DataFrame:
    """严格验证已登记的 150 分钟成熟代理，不将更晚标签混入该截止。"""
    if source != "floor_150min_proxy":
        raise ValueError("Step A 只登记 floor_150min_proxy 标签来源")
    required = {"kickoff_utc", "label_available_at"}
    if not required.issubset(frame.columns):
        raise ValueError("缺少 kickoff_utc 或 label_available_at")
    parsed = frame.with_columns(
        pl.col("kickoff_utc").str.to_datetime(time_zone="UTC", strict=True).alias("_kickoff"),
        pl.col("label_available_at").str.to_datetime(time_zone="UTC", strict=True).alias("_label_ready"),
    ).with_columns(
        (pl.col("_kickoff") + pl.duration(minutes=150)).alias("_proxy_ready")
    )
    if parsed.filter(pl.col("_label_ready") != pl.col("_proxy_ready")).height:
        raise ValueError("label_available_at 不等于 kickoff_utc + 150min proxy")
    return parsed.filter(pl.col("_label_ready") < pl.lit(cutoff_utc)).drop("_kickoff", "_label_ready", "_proxy_ready")


def prepare_b1_fold(train: Sequence[Sample], validation: Sequence[Sample], *,
                    recipe: SampleRecipe, registry) -> tuple:
    """在调用原始 prepare_fold 前执行开放季硬门禁。"""
    guard_fit_seasons([row.season for row in train], role="train")
    guard_fit_seasons([row.season for row in validation], role="dev_selection")
    return prepare_fold(train, validation, recipe=recipe, registry=registry)


def fit_and_verify(engine: Engine, recipe, train: Snapshot, cal_tail: Snapshot,
                   directory: str | Path) -> dict:
    """固定配方拟合、保存原生 JSON，重载后逐 adapter 精确核对分数。"""
    fitted = engine.fit(recipe, train, cal_tail,
                        expected_train_sha=train.sha256, expected_tail_sha=cal_tail.sha256)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    files = fitted.save_artifacts(root)
    checks = {}
    for (view_name, family_name), metadata in files.items():
        name = f"{view_name}__{family_name}.json"
        path = root / name
        predictor = next(model for key, _view, model in fitted._models if key == (view_name, family_name))
        from v4.prediction.model_adapters import load_deterministic_artifact
        reloaded = load_deterministic_artifact(path)
        before, after = predictor(tuple(row.values for row in cal_tail.rows)), reloaded(tuple(row.values for row in cal_tail.rows))
        error = max(abs(float(a[0]) - float(b[0])) for a, b in zip(before, after, strict=True))
        if error != 0.0:
            raise ValueError("artifact reload score mismatch")
        checks[name] = {"fit_sha": fitted.fit_sha, "artifact_sha256": sha256(path.read_bytes()).hexdigest(),
                        "reload_max_abs_error": error, "adapter": family_name}
    return {"fitted": fitted, "artifacts": checks}


def evaluation_card(product: str, opportunities, *, directory: str | Path,
                    top_k: int = 10) -> dict:
    """用 M3 正式双账卡生成 JSON 与 Markdown 诊断文件。"""
    from v4.legacy.m3_eval_cards import build_eval_card, render_eval_card

    card = build_eval_card(product, opportunities, top_k=top_k)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    (root / "eval_card.json").write_text(render_eval_card(card), encoding="utf-8")
    (root / "eval_card.md").write_text(render_eval_card(card, format="markdown"), encoding="utf-8")
    return card


def truncate_asof_history(fixtures: pl.DataFrame, decision_at):
    """保留 features_asof 的 150 分钟硬下界及显式成熟来源标签。"""
    return truncate_history(fixtures, decision_at)


def common_valid_fixtures(left: pl.DataFrame, right: pl.DataFrame, *, id_column: str = "match_id") -> tuple[pl.DataFrame, pl.DataFrame]:
    """双臂只保留双方均有效的比赛，禁止用各自分母比较。"""
    if id_column not in left.columns or id_column not in right.columns:
        raise ValueError(f"共同分母缺少 {id_column}")
    lhs, rhs = normalize_ids(left, id_column), normalize_ids(right, id_column)
    shared = lhs.select(id_column).unique().join(rhs.select(id_column).unique(), on=id_column, how="inner")
    return lhs.join(shared, on=id_column, how="semi"), rhs.join(shared, on=id_column, how="semi")


def execute_b1_windows(root: str | Path, plan: ResearchPlan, *, fit, evaluate) -> tuple[tuple[WindowResult, ...], dict]:
    """将 B1 单窗拟合与评估回调交由 executor 管理收据及断点续跑。"""
    results = run_windows(Path(root), plan, fit=fit, evaluate=evaluate)
    return results, window_states(Path(root), plan)

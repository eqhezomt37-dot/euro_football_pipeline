"""统一模型训练与冻结权重导出入口。

用法示例（在项目根目录执行）：
  python -B -m model.pipelines.train --config v25_early_clean
  python -B -m model.pipelines.train --config v25_early_clean --max-rel-round 2
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import uuid

import pandas as pd

from model.configs import get_spec, list_specs
from model.registry import ensure_model_capability
from model.registry.deployment import locked_artifact_paths
from model.registry.release_card import generate_release_card
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.v2_engine import fit_v2_spec_bundle
from model.core.feature_sets import get_feature_set
from model.core.pools import filter_pool
from model.core.serving import get_environment_lock_sha, save_v2_model_package
from model.pipelines.paths import ARTIFACTS_DIR, WEIGHTS_DIR, dataset_path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _training_rows(df: pd.DataFrame, default_pool: str) -> pd.DataFrame:
    """训练池 all_20 仅由真实亚洲盘与单队推导盘组成。"""
    if default_pool == "all_20":
        return pd.concat(
            [filter_pool(df, "Real_Asian"), filter_pool(df, "Derived_Star")],
            ignore_index=True,
        )
    return df


_F2_SIDECAR_KEY = ("match_id", "market_key", "side_tag", "line")
_DEFAULT_LIVE_F2_SIDECAR = PROJECT_ROOT / "research/experiments/EXP-V33-FAST-LAB/v33_micro_sidecar_live.parquet"
_DEFAULT_CLOSING_F2_SIDECAR = PROJECT_ROOT / "research/experiments/EXP-V33-ODDS-SHIFT/v33_micro_sidecar_closing.parquet"
_J1_CLOSING_RAW_OOF = PROJECT_ROOT / "research/experiments/EXP-V33-ODDS-SHIFT/raw_oof_j1"
_PURE_CLOSING_RAW_OOF = PROJECT_ROOT / "research/experiments/EXP-V33-ODDS-SHIFT/raw_oof"


def _attach_live_f2(frame: pd.DataFrame, sidecar: Path) -> pd.DataFrame:
    """按唯一合同键合并临场 F2 旁路特征，缺失或重复直接 fail-closed。"""
    import numpy as np

    sc = pd.read_parquet(sidecar, columns=[*_F2_SIDECAR_KEY, "foul_supply_demand_edge"], use_threads=False)
    if sc.duplicated(list(_F2_SIDECAR_KEY)).any():
        raise ValueError("F2 sidecar 在模型合同键上重复，拒绝概率头合并")
    sc["match_id"] = pd.to_numeric(sc["match_id"], errors="raise").astype(np.int64)
    out = frame.merge(sc, on=list(_F2_SIDECAR_KEY), how="left", validate="one_to_one")
    if out["foul_supply_demand_edge"].isna().any():
        raise ValueError("F2 sidecar 未覆盖 H0+F2 概率头候选，拒绝静默填零")
    out["foul_supply_demand_edge"] = pd.to_numeric(out["foul_supply_demand_edge"], errors="coerce").fillna(0.0)
    return out


def _save_live_h0_f2(
    target_path: Path | None = None,
    *,
    cutoff_utc: str | None = None,
    base_canonical_id: str = "big5.closing_proxy_live.multi.v32_clean-v3.2.0",
) -> Path:
    """基于 36 窗 OOF 与同合同 F2 sidecar 更新独立轻量头（V3.3 优先使用终盘 36 窗双 seed OOF）。"""
    from model.core.settlement_probability_head import SettlementProbabilityHead
    from model.pipelines.paths import DATASETS_DIR, PROJECT_ROOT

    is_v33 = "v33_clean" in str(base_canonical_id)
    use_j1_oof = is_v33 and (_J1_CLOSING_RAW_OOF / "J1_CLOSING_on_CLOSING").is_dir()
    use_pure_closing_oof = is_v33 and (not use_j1_oof) and (_PURE_CLOSING_RAW_OOF / "CLOSING_on_CLOSING").is_dir()
    use_closing_base = use_j1_oof or use_pure_closing_oof

    dataset = DATASETS_DIR / ("big5_v32_dataset.parquet" if use_closing_base else "big5_v32_live_t20_train_clean.parquet")
    sidecar = _DEFAULT_CLOSING_F2_SIDECAR if use_closing_base else _DEFAULT_LIVE_F2_SIDECAR
    if not sidecar.is_file():
        from model.features.v33_micro_features import build_track_sidecar
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        build_track_sidecar("live", dataset_path=dataset, out_path=sidecar)

    import importlib.util
    prob_path = PROJECT_ROOT / "research/experiments/EXP-V33-PROB-HEAD/run_v33_prob_lab.py"
    spec = importlib.util.spec_from_file_location("v33_prob_lab_for_training", prob_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载严格因果 OOF 重放流程：{prob_path}")
    probability_lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(probability_lab)

    if use_closing_base:
        import numpy as np
        from model.core.raw_oof_store import RawOOFStore
        shift_path = PROJECT_ROOT / "research/experiments/EXP-V33-ODDS-SHIFT/run_odds_shift_36w.py"
        shift_spec = importlib.util.spec_from_file_location("odds_shift_36w_for_training", shift_path)
        if shift_spec is None or shift_spec.loader is None:
            raise ImportError(f"无法加载终盘 36 窗 OOF 重放模块：{shift_path}")
        shift_mod = importlib.util.module_from_spec(shift_spec)
        shift_spec.loader.exec_module(shift_mod)
        oof_dir = _J1_CLOSING_RAW_OOF if use_j1_oof else _PURE_CLOSING_RAW_OOF
        arm_name = "J1_CLOSING_on_CLOSING" if use_j1_oof else "CLOSING_on_CLOSING"
        oof_store = RawOOFStore(oof_dir)
        wids = sorted(oof_store.list_windows(arm_name))
        ds_meta = pd.read_parquet(
            dataset, columns=["match_id", "team_played_min", "league", "is_half", "label_available_at"],
            use_threads=False,
        )
        ds_meta["match_id"] = pd.to_numeric(ds_meta["match_id"], errors="raise").astype(np.int64)
        ds_meta = ds_meta.drop_duplicates("match_id")
        frame = shift_mod._replay_arm(oof_store, arm_name, wids, ds_meta)
        # 补齐概率头严格因果拟合所需的 decision_as_of_utc（T-20）与 ready_at 字段（开球 + 150 分钟与 label_available_at 取晚）。
        ko_utc = pd.to_datetime(frame["kickoff_utc"], format="mixed", utc=True)
        frame["decision_as_of_utc"] = ko_utc - pd.Timedelta(minutes=20)
        ready = ko_utc + pd.Timedelta(minutes=150)
        extra_meta = [c for c in ("league", "is_half", "label_available_at") if c in ds_meta.columns and c not in frame.columns]
        if extra_meta:
            frame = frame.merge(ds_meta[["match_id", *extra_meta]], on="match_id", how="left", validate="many_to_one")
        elif "label_available_at" in ds_meta.columns:
            frame = frame.merge(ds_meta[["match_id", "label_available_at"]], on="match_id", how="left", suffixes=("", "_ds"))
        la_col = "label_available_at_ds" if "label_available_at_ds" in frame.columns else ("label_available_at" if "label_available_at" in frame.columns else None)
        if la_col:
            la = pd.to_datetime(frame[la_col], format="mixed", utc=True, errors="coerce")
            ready = pd.to_datetime(np.where(la.notna() & (la > ready), la, ready), utc=True)
        frame["ready_at"] = ready
        source_label = f"{arm_name} 36-window RawOOFStore (42+2024)"
    elif is_v33:
        import numpy as np
        from model.core.raw_oof_store import RawOOFStore
        exp_path = PROJECT_ROOT / "research/experiments/EXP-V33-C0-C1/run_c0_c1_experiment.py"
        exp_spec = importlib.util.spec_from_file_location("c0_c1_exp_for_training", exp_path)
        if exp_spec is None or exp_spec.loader is None:
            raise ImportError(f"无法加载 C1 双 seed 重放模块：{exp_path}")
        exp_mod = importlib.util.module_from_spec(exp_spec)
        exp_spec.loader.exec_module(exp_mod)
        l0_store = RawOOFStore(exp_mod.L0_RAW)
        exp_store = RawOOFStore(exp_mod.EXP_RAW_DIR)
        wids = l0_store.list_windows("V32_clean_base_live")
        ds_meta = pd.read_parquet(
            dataset, columns=[*exp_mod.KEY, "team_played_min", "league", "is_half", "label_available_at"],
            use_threads=False,
        )
        ds_meta["match_id"] = pd.to_numeric(ds_meta["match_id"], errors="raise").astype(np.int64)
        ds_meta = ds_meta.drop_duplicates(list(exp_mod.KEY))
        frame = exp_mod._replay_2seed_merged(
            exp_store, "C1_live_s42", "C1_live_s2024", ds_meta,
            fallback_full_mname="C1_live", window_ids=wids,
        )
        source_label = "C1_2seed 36-window RawOOFStore (42+2024)"
    else:
        raw = PROJECT_ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V32_clean_base/raw_oof"
        oof = PROJECT_ROOT / "research/experiments/EXP-V33-F2-F5-L3-PK/V32_clean_base/oof.parquet"
        frame = probability_lab._load_track_with_raw_odd(
            raw, "V32_clean_base_live", oof, dataset, "live",
        )
        source_label = "V32_clean_base 36-window RawOOFStore"
    live_pool = filter_pool(frame, "excl_corner_hcap")
    live_pool = live_pool.loc[pd.to_numeric(live_pool["round_no"], errors="coerce").ge(5)].copy()
    with_f2 = _attach_live_f2(live_pool, sidecar)
    # 概率头统一使用严格奇对称的 score_raw_odd，避免 zpen 破坏对偶侧取负还原契约。
    with_f2["z"] = pd.to_numeric(with_f2["score_raw_odd"], errors="coerce")
    validation = probability_lab.run_monthly_prob_head(
        with_f2, extra_cols=("foul_supply_demand_edge",),
    )
    validation_metrics = probability_lab._calibration_metrics(validation)
    validation_non_cold = int((~validation["cold_start"].astype(bool) & validation["p_unb"].notna()).sum())
    cutoff = pd.to_datetime(cutoff_utc, utc=True) if cutoff_utc else pd.Timestamp.now(tz="UTC")
    head = SettlementProbabilityHead(min_matches=200, c=0.1)
    head.fit_prefix(with_f2, cutoff=cutoff, extra_cols=("foul_supply_demand_edge",))
    if not head.enabled:
        raise ValueError(f"H0+F2 有效历史比赛不足：{head.training_matches}")
    from model.features.v33_micro_features import F2_CACHE_SCHEMA_VER
    max_ready = pd.to_datetime(with_f2["ready_at"], utc=True).max()
    default_name = "h0_f2_live_v33.joblib" if is_v33 else "h0_f2_live.joblib"
    artifact = Path(target_path) if target_path is not None else PROJECT_ROOT / f"model/artifacts/prob_heads/{default_name}"
    head.save(artifact, {
        "track": "live", "source": source_label,
        "base_canonical_id": str(base_canonical_id),
        "base_score_definition": SettlementProbabilityHead.SCORE_DEF_RAW_ODD,
        "f2_semantics_ver": F2_CACHE_SCHEMA_VER,
        "feature": "foul_supply_demand_edge", "training_rows": int(len(with_f2)),
        "matched_rows": int(with_f2["foul_supply_demand_edge"].notna().sum()),
        "unique_contracts": int(with_f2[["match_id", "market_key", "side_tag", "line"]].drop_duplicates().shape[0]),
        "unmatched_rows": 0,
        "training_matches": head.training_matches, "non_cold_start": not head.cold_start,
        "validation_non_cold_rows": validation_non_cold,
        "cutoff_utc": cutoff.isoformat(),
        "max_label_ready_utc": max_ready.isoformat() if pd.notna(max_ready) else None,
        "causal_oof_validation": validation_metrics,
    })
    return artifact


def run_train(
    config_name: str,
    input_path: Path | None = None,
    output_path: Path | None = None,
    max_rel_round: int | None = None,
    fit_ref_scales: bool = True,
    max_kickoff_utc: str | None = None,
    run_id: str | None = None,
    runs_dir: Path | None = None,
    releases_dir: Path | None = None,
    kappa_profile: str = "default",
) -> Path:
    # 直接调用 API 时也先拦截原型/计划配方，避免读取数据后才失败。
    ensure_model_capability(config_name)
    spec = get_spec(config_name)
    in_file = Path(input_path) if input_path else dataset_path(spec.dataset_filename)
    resolved_run_id = run_id or uuid.uuid4().hex
    if output_path is not None:
        out_file = Path(output_path)
    else:
        run_root = Path(runs_dir) if runs_dir else ARTIFACTS_DIR / "runs"
        out_file = run_root / resolved_run_id / "model_package.joblib"
        if out_file.exists():
            raise FileExistsError(f"V2 运行目录不可覆盖: {out_file}")
    locked = locked_artifact_paths(PROJECT_ROOT)
    if out_file.resolve() in locked:
        raise FileExistsError(f"拒绝覆盖 active.json 已锁定产物：{out_file}")

    df: pd.DataFrame = pd.read_parquet(in_file)
    training_pool = getattr(spec, "default_pool", "real_9")
    df = _training_rows(df, training_pool)
    # 构表会保留赛前候选行；监督训练只使用赛果与回报标签均已结算的样本。
    label_cols = [column for column in ("unit", "y_win", "y_unb", "y_push") if column in df]
    if label_cols:
        df = df.dropna(subset=label_cols).copy()

    if max_rel_round is not None:
        df = df[df["rel_round"] <= max_rel_round].copy()
    if max_kickoff_utc is not None:
        cutoff_ts = pd.to_datetime(max_kickoff_utc, utc=True)
        df = df[pd.to_datetime(df["kickoff_utc"], utc=True) <= cutoff_ts].copy()

    # V3.3 C1 去偏预处理：仅在配方显式开启时生效，并随模型包冻结下发供 serving 推理复用。
    df_fit = df
    centerer: CanonicalPrefixCenterer | None = None
    if getattr(spec, "zero_nongoal_luck", False):
        df_fit = df_fit.copy()
        if "luck_overperf" in df_fit.columns and "mcat" in df_fit.columns:
            df_fit.loc[df_fit["mcat"].astype(str).ne("goal"), "luck_overperf"] = 0.0
    if getattr(spec, "use_canonical_centerer", False):
        centerer = CanonicalPrefixCenterer().fit(df_fit)
        df_fit = centerer.transform(df_fit)

    print(
        f"[TRAIN] config={spec.name} ({spec.version})\n"
        f"        dataset={in_file} | rows={len(df_fit):,}, matches={df_fit['match_id'].nunique()}, "
        f"max_rel_round={df_fit['rel_round'].max()} | fit_ref_scales={fit_ref_scales} | "
        f"zero_nongoal_luck={getattr(spec, 'zero_nongoal_luck', False)} | "
        f"canonical_centerer={centerer is not None}",
        flush=True,
    )
    bundle = fit_v2_spec_bundle(df_fit, spec=spec, fit_ref_scales=fit_ref_scales)
    if getattr(spec, "zero_nongoal_luck", False):
        bundle["zero_nongoal_luck"] = True
    if centerer is not None:
        bundle["canonical_centerer"] = centerer
    # Parquet 的来源引用列可能含 ndarray；指纹副本转成稳定字符串，不改训练用原表。
    fingerprint_df = df.copy()
    for column in fingerprint_df.select_dtypes(include="object").columns:
        if fingerprint_df[column].map(lambda value: hasattr(value, "tolist")).any():
            fingerprint_df[column] = fingerprint_df[column].map(
                lambda value: repr(value.tolist()) if hasattr(value, "tolist") else value
            )
    data_fp = hashlib.sha256(
        pd.util.hash_pandas_object(fingerprint_df, index=True).values.tobytes()
    ).hexdigest()
    bundle_meta = {
        "config_name": spec.name, "version": spec.version, "feature_set": spec.feature_set,
        "feature_version": "v3" if "v3" in spec.dataset_filename.lower() or spec.name.startswith("v3") else "v2",
        "kappa_profile": str(kappa_profile),
        "training_pool": training_pool,
        "zero_nongoal_luck": bool(getattr(spec, "zero_nongoal_luck", False)),
        "use_canonical_centerer": bool(getattr(spec, "use_canonical_centerer", False)),
        "skew_jitter_sigma": float(getattr(spec, "skew_jitter_sigma", 0.0) or 0.0),
        "train_max_kickoff_utc": str(df["kickoff_utc"].max()) if "kickoff_utc" in df and len(df) else None,
        "train_max_rel_round": float(df["rel_round"].max()) if len(df) else None,
        "ref_scales": bundle.get("ref_scales") or [c["bundle"].get("ref_scales") for c in bundle.get("components", [])],
        "data_fp": data_fp,
    }
    refs = bundle_meta["ref_scales"]
    has_ref_scales = bool(refs) and (all(bool(item) for item in refs) if isinstance(refs, list) else True)
    if fit_ref_scales and not has_ref_scales:
        raise ValueError("正式模型包缺少有效 ref_scales，拒绝保存为可部署包")
    bundle_meta["deployable"] = bool(fit_ref_scales and has_ref_scales)
    bundle["meta"] = bundle_meta
    if fit_ref_scales and bundle.get("ref_scales"):
        rs = bundle["ref_scales"]
        print(
            f"        ref_scales calibrated on OOS rounds={rs['cal_rounds']} "
            f"(rows={rs['cal_rows']:,}, view_models={len(rs.get('view_family_sd') or rs.get('view_model_sd', {}))}, "
            f"zpen_groups={len(rs['zpen_grp_sd'])})",
            flush=True,
        )
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    feature_cols, _ = get_feature_set(spec.feature_set)
    bundle_meta.update({
        "canonical_id": spec.canonical_id,
        "recipe_hash": spec.recipe_hash,
        "feature_schema_id": hashlib.sha256("\n".join(feature_cols).encode("utf-8")).hexdigest(),
        "data_snapshot_id": data_fp,
        "environment_lock_sha": get_environment_lock_sha(),
        "run_id": resolved_run_id,
    })
    save_v2_model_package(bundle, bundle_meta, out_file)
    if "live" in str(spec.dataset_filename).lower() or getattr(spec, "track", "") == "live":
        head_filename = "h0_f2_live_v33.joblib" if "v33_clean" in str(spec.canonical_id) else "h0_f2_live.joblib"
        default_head = (PROJECT_ROOT / f"model/artifacts/prob_heads/{head_filename}").resolve()
        staged_head = (
            out_file.with_name(f"h0_f2_live_{resolved_run_id}.joblib")
            if (output_path is not None or runs_dir is not None or default_head in locked)
            else default_head
        )
        h0_f2_path = _save_live_h0_f2(
            staged_head,
            cutoff_utc=bundle_meta.get("train_max_kickoff_utc"),
            base_canonical_id=spec.canonical_id,
        )
        print(f"[H0+F2] 轻量临场概率头已更新 -> {h0_f2_path}", flush=True)
    resolved_releases_dir = (
        Path(releases_dir) if releases_dir is not None
        else (Path(runs_dir).parent / "releases" if runs_dir is not None
              else (out_file.parent / "releases" if output_path is not None
                    else PROJECT_ROOT / "model" / "registry" / "releases"))
    )
    card_path = generate_release_card(
        bundle_meta,
        releases_root=resolved_releases_dir,
        model_package_path=out_file,
    )
    print(f"[CARD] 中文发布卡已生成 -> {card_path}")
    print(f"[DONE] 冻结模型已保存 -> {out_file}")
    return out_file


def main() -> int:
    parser = argparse.ArgumentParser(description="训练并导出五大联赛冻结模型权重")
    parser.add_argument(
        "--config",
        default="v25_early_clean",
        choices=sorted(set(list_specs()) | {get_spec(name).canonical_id for name in list_specs()}),
        help="模型配方短名或注册表长 ID",
    )
    parser.add_argument("--input", default=None, help="自定义输入特征 .pkl 或 .parquet 路径")
    parser.add_argument("--output", default=None, help="自定义输出模型权重 .pkl 路径")
    parser.add_argument(
        "--max-rel-round",
        type=int,
        default=None,
        help="可选截断最大训练相对轮次（如仅用 <=2 做样本外演练）",
    )
    parser.add_argument(
        "--no-ref-scales",
        action="store_true",
        help="跳过 OOS 参考尺度校准（仅用于极速调试；每日小场次预测依赖该标尺）",
    )
    parser.add_argument("--max-kickoff-utc", default=None, help="可选训练开球 UTC 截止时间")
    parser.add_argument("--run-id", default=None, help="可选 V2 不可变训练运行 ID")
    parser.add_argument("--runs-dir", default=None, help="可选 V2 训练运行目录根路径")
    parser.add_argument(
        "--kappa-profile",
        default="default",
        choices=("default", "poisson"),
        help="写入模型包元数据的定价口径标识（V3.2 零-κ 泊松传 poisson）",
    )
    args = parser.parse_args()
    try:
        # CLI 参数解析后立即检查生命周期，向用户报告可读的拒绝原因。
        ensure_model_capability(args.config)
    except ValueError as exc:
        parser.error(str(exc))
    run_train(
        config_name=args.config,
        input_path=Path(args.input) if args.input else None,
        output_path=Path(args.output) if args.output else None,
        max_rel_round=args.max_rel_round,
        max_kickoff_utc=args.max_kickoff_utc,
        fit_ref_scales=not args.no_ref_scales,
        run_id=args.run_id,
        runs_dir=Path(args.runs_dir) if args.runs_dir else None,
        kappa_profile=args.kappa_profile,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

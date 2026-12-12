"""统一模型推理打分与 Top-K 盘口推荐输出入口。

用法示例（在项目根目录执行）：
  python -B -m model.pipelines.predict --config v25_early_clean --rel-round 4 --top-k 8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from model.configs import get_spec, list_specs
from model.registry import ensure_model_capability
from model.core.pools import select_top_picks
from model.pipelines.paths import dataset_path


def run_predict(
    config_name: str,
    input_path: Path | None = None,
    model_path: Path | None = None,
    rel_round: int | None = None,
    pool_name: str | None = None,
    top_k: int = 8,
    save_csv: Path | None = None,
    check_cutoff: bool = True,
) -> pd.DataFrame:
    ensure_model_capability(config_name)
    spec = get_spec(config_name)
    in_file = Path(input_path) if input_path else dataset_path(spec.dataset_filename)
    if model_path:
        mdl_file = Path(model_path)
    else:
        from model.pipelines.predict_daily import _find_v2_package

        mdl_file = _find_v2_package(spec.canonical_id)
    use_pool = pool_name or spec.default_pool

    df: pd.DataFrame = pd.read_parquet(in_file)

    if rel_round is not None:
        df = df[df["rel_round"] == rel_round].copy()

    from model.core.serving import V2ResidentPredictor

    predictor = V2ResidentPredictor(mdl_file)
    scores, _ = predictor.predict_batch(df, check_cutoff=check_cutoff)
    scored = df.copy()
    scored["score"] = scores
    picks = select_top_picks(scored, score_col="score", pool_name=use_pool, top_k=top_k, per_match=True)

    print(
        f"\n[PREDICT] config={spec.name} | pool={use_pool} | "
        f"batch_rows={len(scored):,}, matches={scored['match_id'].nunique()} | Top-{len(picks)}"
    )
    print("-" * 116)
    print(f"  {'#':>2s} | {'日期':10s} | {'联赛':4s} | {'对阵':24s} | {'盘口选项':18s} | {'评分':>6s} | {'节奏提示':>7s} | {'赛果':4s}")
    print("-" * 116)
    for idx, r in picks.iterrows():
        dt = str(r.get("kickoff_utc", ""))[:10]
        lg = str(r.get("league", ""))
        mu = str(r.get("matchup", ""))[:24]
        opt = f"{r.get('market', '')} {r.get('option', '')}".strip()[:18]
        sc = float(r["score"])
        th = float(r.get("tempo_risk_hint", 0.0))
        oc = str(r.get("outcome", "-"))
        print(f"  {idx+1:2d} | {dt:10s} | {lg:4s} | {mu:24s} | {opt:18s} | {sc:+6.3f} | {th:+7.2f} | {oc}")
    print("-" * 116)

    if save_csv is not None:
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(save_csv, index=False, encoding="utf-8-sig")
        print(f"[SAVED] 全量打分表已导出 -> {save_csv}")
    return picks


def main() -> int:
    parser = argparse.ArgumentParser(description="加载冻结模型并对目标轮次/待开赛盘口打分")
    parser.add_argument("--config", default="v25_early_clean", choices=list_specs(), help="V2 模型配方名称")
    parser.add_argument("--input", default=None, help="输入特征 .pkl 或 .parquet 路径")
    parser.add_argument("--model", default=None, help="冻结模型权重或 V2 模型包路径")
    parser.add_argument("--rel-round", type=int, default=None, help="过滤指定相对轮次")
    parser.add_argument(
        "--pool",
        default=None,
        choices=[
            "PoolB_real_excl_card_hcap", "PoolB_totals_only", "PoolA_excl_card_hcap", "PoolA_clean",
            "Real_Asian", "Real_Executable", "Real_Totals_Only", "BTTS_Pool", "Derived_Star",
            "Real_Asian_excl_card_hcap", "All",
        ],
        help="选单池（默认按配方配置）",
    )
    parser.add_argument("--top-k", type=int, default=8, help="每批精选 Top-K 场数")
    parser.add_argument("--save-csv", default=None, help="可选：导出全量打分表 CSV 路径")
    parser.add_argument("--no-check-cutoff", action="store_true", help="离线演示时显式关闭训练时间截止检查")
    args = parser.parse_args()

    try:
        ensure_model_capability(args.config)
    except ValueError as exc:
        parser.error(str(exc))

    run_predict(
        config_name=args.config,
        input_path=Path(args.input) if args.input else None,
        model_path=Path(args.model) if args.model else None,
        rel_round=args.rel_round,
        pool_name=args.pool,
        top_k=args.top_k,
        save_csv=Path(args.save_csv) if args.save_csv else None,
        check_cutoff=not args.no_check_cutoff,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

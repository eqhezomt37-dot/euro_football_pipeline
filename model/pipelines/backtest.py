"""严格零泄露 Walk-Forward 滚动回测与蒙特卡洛检验入口。

用法示例（在项目根目录执行）：
  python -B -m model.pipelines.backtest --config v25_early_clean --split holdout
  python -B -m model.pipelines.backtest --config v25_early_clean --split all --mc-sim 10000
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from model.configs import get_spec, list_specs
from model.registry import ensure_model_capability
from model.core.evaluation import evaluate_scores, format_eval_summary, mc_permutation_test
from model.core.pools import apply_execution_policy, filter_pool
from model.core.v2_engine import fit_v2_spec_bundle, predict_v2_spec_bundle
from model.pipelines.paths import dataset_path

# 按赛季切分，避免误把跨赛季全局 rel_round 桶当成外部 Holdout。
V2_SEASON_WINDOWS: dict[str, tuple[str, ...] | None] = {
    "dev": ("2023-24", "2024-25", "2025-26"),
    "holdout": ("2026-27",),
    "all": None,
}


def run_walk_forward(
    config_name: str,
    split: str = "holdout",
    input_path: Path | None = None,
    mc_sim: int = 0,
    save_csv: Path | None = None,
    evaluation_protocol_id: str | None = None,
) -> pd.DataFrame:
    # 直接调用 API 时也先拦截原型/计划配方，避免读取数据后才失败。
    ensure_model_capability(config_name)
    spec = get_spec(config_name)
    in_file = Path(input_path) if input_path else dataset_path(spec.dataset_filename)
    protocol = evaluation_protocol_id or "v2_season_walkforward"
    expected_protocol = "v2_season_walkforward"
    if protocol != expected_protocol:
        raise ValueError(f"{spec.engine} 配方必须使用评估协议 {expected_protocol}")
    if split not in V2_SEASON_WINDOWS:
        raise ValueError(f"V2 split 仅支持 {tuple(V2_SEASON_WINDOWS)}")
    df = pd.read_parquet(in_file)

    print(
        f"[BACKTEST] config={spec.name} | protocol={protocol} | split={split} "
        f"{V2_SEASON_WINDOWS[split]} | dataset={in_file.name}",
        flush=True,
    )
    parts = []
    selected_seasons = V2_SEASON_WINDOWS[split]
    seasons = sorted(df["season"].dropna().astype(str).unique())
    eval_seasons = selected_seasons if selected_seasons is not None else tuple(seasons)
    for season in eval_seasons:
        va = df[df["season"].astype(str) == season].copy()
        tr = df[df["season"].astype(str) < season].copy()
        if len(tr) == 0 or len(va) == 0:
            continue
        pool = getattr(spec, "default_pool", None)
        if pool == "all_20" or pool in {"Real_Asian", "Real_Executable", "Real_Asian_excl_card_hcap",
                                        "Real_Totals_Only", "Derived_Star", "BTTS_Pool"}:
            tr = filter_pool(tr, pool)
        elif "kind" in tr:
            tr = tr[tr["kind"] != "btts"].copy()
        bundle = fit_v2_spec_bundle(tr, spec=spec)
        scored = va.copy()
        scored["score"] = predict_v2_spec_bundle(bundle, va)
        parts.append(scored)
        print(f"  - season={season}: train={len(tr):,}, val={len(va):,} ({va['match_id'].nunique()} 场)", flush=True)
    if split == "holdout":
        print("  [NOTE] 2026-27 是已打开描述性外部评估集，并非全新未见盲测。", flush=True)

    oof = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    pools = (spec.default_pool,)
    for pool in pools:
        eval_rows = apply_execution_policy(oof, min_hk=None, mode="orig_main")
        sub = filter_pool(eval_rows, pool)
        ev = evaluate_scores(sub, score_col="score")
        print(f"\n[{pool} | n={ev['n_rows']:,}, matches={ev['n_matches']}]")
        print(" ", format_eval_summary(spec.name, ev))
        if mc_sim > 0:
            for k in (5, 8, 12):
                mc = mc_permutation_test(sub, "score", k_per_round=k, n_sim=mc_sim)
                print(
                    f"    MC({mc_sim}) R@{k}: Unb={mc['obs_unb_pct']:.1f}%(p={mc['p_unb']:.4f}) | "
                    f"Win={mc['obs_win_pct']:.1f}%(p={mc['p_win']:.4f}) | "
                    f"Unit={mc['obs_unit']:+.3f}(p={mc['p_unit']:.4f})"
                )

    if save_csv is not None:
        save_csv.parent.mkdir(parents=True, exist_ok=True)
        oof.to_csv(save_csv, index=False, encoding="utf-8-sig")
        print(f"\n[SAVED] Walk-Forward 预测明细已保存 -> {save_csv}")
    return oof


def main() -> int:
    parser = argparse.ArgumentParser(description="五大联赛模型严格 Walk-Forward 滚动回测")
    parser.add_argument("--config", default="v25_early_clean", choices=list_specs(), help="V2 模型配方名称")
    parser.add_argument("--split", default="holdout", choices=sorted(V2_SEASON_WINDOWS), help="按赛季切分评估窗口")
    parser.add_argument("--evaluation-protocol-id", default=None, choices=["v2_season_walkforward"], help="显式指定 V2 赛季滚动评估协议")
    parser.add_argument("--input", default=None, help="自定义输入特征 .parquet 路径")
    parser.add_argument("--mc-sim", type=int, default=0, help="蒙特卡洛置换次数（0 表示跳过）")
    parser.add_argument("--save-csv", default=None, help="可选：保存 OOF 预测明细 CSV")
    args = parser.parse_args()
    try:
        # CLI 参数解析后立即检查生命周期，向用户报告可读的拒绝原因。
        ensure_model_capability(args.config)
    except ValueError as exc:
        parser.error(str(exc))

    run_walk_forward(
        config_name=args.config,
        split=args.split,
        input_path=Path(args.input) if args.input else None,
        mc_sim=args.mc_sim,
        save_csv=Path(args.save_csv) if args.save_csv else None,
        evaluation_protocol_id=args.evaluation_protocol_id,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

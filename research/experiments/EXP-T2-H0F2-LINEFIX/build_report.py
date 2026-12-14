"""从离线 36 窗结果生成 EXP-T2-H0F2-LINEFIX/report.md。"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "PYTHONDONTWRITEBYTECODE"):
    os.environ[_key] = "1"

import importlib.util
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("linefix_experiment", OUT / "run_linefix_experiment.py")
linefix = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(linefix)


def pct(value: float) -> str:
    return "—" if pd.isna(value) else f"{value * 100:.2f}%"


def num(value: float, digits: int = 4) -> str:
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def main() -> None:
    pred = pd.read_parquet(OUT / "predictions_oof.parquet")
    pred = pred.loc[pred["season"].isin(("2024-25", "2025-26", "2026-27"))].copy()
    metadata = json.loads((OUT / "run_metadata.json").read_text(encoding="utf-8"))
    cal = pd.read_csv(OUT / "calibration_metrics.csv")
    ledger = pd.read_csv(OUT / "vip_ledger.csv")
    state = pd.read_csv(OUT / "state_calibration_metrics.csv")

    cal_rows = []
    for (variant, support), group in pred.groupby(["variant", "support_type"], sort=True):
        m = linefix.metrics(group)
        cal_rows.append((variant, support, m))
    cal_table = [
        "| 模型 | 支撑类型 | n | 预测 p_unb | 真实 p_unb | 真实去走胜率 | ECE | Brier | LogLoss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"baseline": "基线", "fix_a": "Fix-A", "fix_b": "Fix-B"}
    support_labels = {"win_half": "赢半", "lose_half": "输半", "integer": "整盘", "half": "半盘"}
    for variant, support, m in cal_rows:
        cal_table.append(
            f"| {labels[variant]} | {support_labels[support]} | {m['n']:,} | {pct(m['p_mean'])} | "
            f"{pct(m['unb_rate'])} | {pct(m['no_push_win_rate'])} | {pct(m['ece10'])} | "
            f"{num(m['brier'])} | {num(m['logloss'])} |"
        )

    season_cal_table = [
        "| 赛季 | 模型 | n | p_unb 均值 | 真实 p_unb | ECE | Brier | LogLoss |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in cal.loc[(cal["support"] == "all") & cal["season"].isin(("2024-25", "2025-26", "2026-27"))].itertuples(index=False):
        season_cal_table.append(
            f"| {row.season} | {labels[row.variant]} | {int(row.n):,} | {pct(row.p_mean)} | "
            f"{pct(row.unb_rate)} | {pct(row.ece10)} | {num(row.brier)} | {num(row.logloss)} |"
        )

    ledger_table = [
        "| 模型 | 赛季 | 注数 | VIP 注数 / 占比 | VIP 命中率（含走） | VIP 去走命中率 | 平注 ROI | VIP ROI | 平注 PnL | VIP PnL | 平注 DD | VIP DD | 加注增量 PnL |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ledger.itertuples(index=False):
        ledger_table.append(
            f"| {labels[row.variant]} | {row.season} | {int(row.n):,} | {int(row.vip_n):,} / {pct(row.vip_share)} | "
            f"{pct(row.vip_hit)} | {pct(row.vip_no_push_hit)} | {pct(row.flat_roi)} | {pct(row.vip_roi)} | "
            f"{row.flat_pnl:+,.2f}u | {row.vip_pnl:+,.2f}u | {row.flat_dd:,.2f}u | {row.vip_dd:,.2f}u | {row.vip_increment_u:+,.2f}u |"
        )

    unit_table = [
        "| 模型 | 赛季 | 平注纯 unit | VIP 纯 unit | 平注纯 unit DD | VIP 纯 unit DD |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in ledger.itertuples(index=False):
        unit_table.append(
            f"| {labels[row.variant]} | {row.season} | {row.flat_unit:+,.2f}u | {row.vip_unit:+,.2f}u | "
            f"{row.flat_unit_dd:,.2f}u | {row.vip_unit_dd:,.2f}u |"
        )

    mix_table = [
        "| 模型 | 赛季 | 赢半 | 输半 | 整盘 | 半盘 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in ledger.itertuples(index=False):
        counts = [int(getattr(row, f"vip_count_{key}")) for key in ("win_half", "lose_half", "integer", "half")]
        denom = max(int(row.vip_n), 1)
        cells = [f"{count:,}（{count / denom:.1%}）" for count in counts]
        mix_table.append(f"| {labels[row.variant]} | {row.season} | " + " | ".join(cells) + " |")

    state_base = state.loc[(state["variant"] == "baseline") & state["support"].isin(("win_half", "lose_half", "integer", "half", "all"))]
    state_table = [
        "| 支撑类型 | 状态概率 | n | 预测均值 | 实际率 | ECE | Brier | LogLoss |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    state_labels = {"boundary_r": "边界概率 r（push / quarter 半结算）", "half_settlement": "赢半或输半概率"}
    for row in state_base.itertuples(index=False):
        state_table.append(
            f"| {support_labels.get(row.support, '全体')} | {state_labels[row.state_target]} | {int(row.n):,} | "
            f"{pct(row.p_mean)} | {pct(row.target_rate)} | {pct(row.ece10)} | {num(row.brier)} | {num(row.logloss)} |"
        )

    base = metadata["baseline_reference_helper"]
    artifact = metadata["metadata"]["causal_oof_validation"]
    f2_rows = metadata["f2_matched_rows"]
    output = f"""# EXP-T2-H0F2-LINEFIX：H0+F2 支撑类型修复

## 结论

Fix-A/Fix-B 在新鲜因果重放样本上降低整体 Brier 与 LogLoss，且明显收窄赢半、输半两类的概率尾差；Fix-B 相对 Fix-A 只有很小增益。两种修复的 VIP 1.5u 加注增量在 2024-25 至 2026-27 合计仍为负，因此本实验不支持重新启用 VIP 加注。修复可作为后续候选继续验证，不能据此直接晋级。

有一项阻断基线“100% 复现”的审计差异：现役附件记录的 OOF Brier/LogLoss 与项目共用因果重放函数在同一 RawOOF / sidecar 上重算结果不一致。该差异已保留，暂不能把实验结果称为与附件登记指标完全等价。

## 数据与严格因果口径

- 现役附件：`h0_f2_live_v33_closing_j1.joblib`；36 窗来源为 `J1_CLOSING_on_CLOSING` RawOOFStore（seed 42 + 2024），底座分数口径 `score_raw_odd`，概率头 `min_matches=200, C=0.1`。
- 重放范围：36 个原始窗口；按 `excl_corner_hcap` 与 `round_no >= 5` 后为 {metadata['pool_rows']:,} 行、{metadata['matches']:,} 场，32 个窗口有有效合同行。2023-24 有 {metadata['season_rows']['2023-24']:,} 行，2024-25 有 {metadata['season_rows']['2024-25']:,} 行，2025-26 有 {metadata['season_rows']['2025-26']:,} 行，2026-27 有 {metadata['season_rows']['2026-27']:,} 行。
- F2：复用 closing sidecar，并严格按训练流程的 `(match_id, market_key, side_tag, line)` 一对一合并；覆盖 {f2_rows:,}/{metadata['pool_rows']:,} 行，未填零、未读写主库。该 sidecar 的构造依据见 `model/features/v33_micro_features.py::build_f2_features` 与 `model/pipelines/train.py::_attach_live_f2`。
- 每窗使用该窗最早 `decision_as_of_utc` 作 cutoff，训练条件为 `decision_as_of_utc < cutoff` 且 `ready_at <= cutoff`；标签 ready 时间为 `max(kickoff + 150min, label_available_at)`。没有随机切分或未来标签。
- 盘口支撑按实际 side 统计：`over 2.25=输半`、`under 2.25=赢半`、`over 2.75=赢半`、`under 2.75=输半`。概率头内部把 under/away 映射到 canonical over/home，修复特征随同 canonical 盘口一起映射；输出和分组仍按真实 side 计算。
- 校准目标：`p_unb` 对 `unit >= 0` 的真实不败率计算 ECE（10 个等宽箱）、Brier、LogLoss；另列去走胜率 `unit > 0 | unit < 0`，整盘的 `p_unb` 本身包含走盘概率，不与去走胜率混作同一目标。所有概率表均只计非冷启动样本。2026-27 是开放参考季，只作描述。
- VIP 账本在同一候选集合上逐行结算：平注全体 1u；VIP 条件固定为 `p_unb >= 0.66 & ev >= 0`，VIP 行 1.5u、其余 1u。赢全/赢半按港水折算，输全/输半按 `unit`，ROI=`PnL/stake`；最大回撤按北京时间销售日（12:00 切日）聚合后计算。OOF 保留双边合同，因此该账本是概率候选全量对照，不代表最终去重推单清单。
- 本次只评估 live closing 轨道，没有 Early/Live 同单比较、S2 选单或水门扫描；VIP 阈值固定按任务要求，没有用这些 OOF 结果再寻优。

## 方案对照

- **基线**：原 `t_model` 特征 `(cat_goal, cat_corner, cat_card, z, foul_supply_demand_edge)`。
- **Fix-A**：在基线上加入四类 canonical 支撑 one-hot 与配对 canonical `hk_odds`；预测时对偶映射只作用于方向特征，港水和类别保持正值/同类，实际下注侧港水单独用于 EV。
- **Fix-B**：Fix-A 加四类支撑 one-hot × canonical `z` 交互；没有扫描其他阶数或挑阈值。
- `r_model` 不变，保持现役标准化和逻辑回归拟合路径。`r` / 半结算概率诊断见下表。

## 按盘口支撑类型校准（2024-25 至 2026-27）

下表的“真实 p_unb”是包含走盘的实测目标；“真实去走胜率”是去除走盘后的胜率。

{chr(10).join(cal_table)}

同一模型按赛季的全体校准结果：

{chr(10).join(season_cal_table)}

Fix-A 与 Fix-B 的整体 Brier/LogLoss 优于当前重放基线，增益在 2026-27 开放参考季也仍存在；但赢半和输半两类的均值从基线“赢半高估、输半低估”转为相反方向的轻度偏差。Fix-B 的总体改进较 Fix-A 很小。

## `r` 与半结算概率诊断

`p_push` / quarter 的半结算概率由现役 `r_model` 编码；half-line 没有可达边界，`r=0`。修复只改 `t_model`，所以这组预测在三个方案中完全相同。

{chr(10).join(state_table)}

全体样本的边界 `r` ECE 为 {pct(float(state_base.loc[(state_base['support']=='all') & (state_base['state_target']=='boundary_r'),'ece10'].iloc[0]))}，赢半/输半状态概率 ECE 为 {pct(float(state_base.loc[(state_base['support']=='all') & (state_base['state_target']=='half_settlement'),'ece10'].iloc[0]))}。现有 `r` 子模型未显示需要本实验同时改动的明显校准缺口。

## VIP 账本

`VIP 命中率（含走）` 按 VIP 行中 `unit > 0` 计算，`VIP 去走命中率` 排除走盘。PnL 和回撤单位均为 u。

{chr(10).join(ledger_table)}

纯 unit 双口径：

{chr(10).join(unit_table)}

VIP 在四种支撑类型中的分布（注数及该方案 VIP 占比）：

{chr(10).join(mix_table)}

Fix-A 合计 VIP {int(ledger.loc[(ledger['variant']=='fix_a') & (ledger['season']=='combined'),'vip_n'].iloc[0]):,} 单，四类分布明显偏向整盘；Fix-B 也以整盘为主，半盘几乎没有 VIP。三方案在三个季节的 VIP 加注增量合计均为负。账面 VIP ROI 虽略好于平注，但额外 0.5u 仓位的净 PnL 为负；这不构成正增量证据。

## 基线对拍审计

样本数与附件记录相同，但数值没有复现：

| 指标 | 当前 36 窗重放 | 附件登记 | 差值（重放 - 登记） |
|---|---:|---:|---:|
| n | {base['n']:,} | {artifact['n']:,} | {base['n']-artifact['n']:+,} |
| Brier | {base['brier_unb']:.5f} | {artifact['brier_unb']:.5f} | {base['brier_unb']-artifact['brier_unb']:+.5f} |
| LogLoss | {base['logloss_unb']:.5f} | {artifact['logloss_unb']:.5f} | {base['logloss_unb']-artifact['logloss_unb']:+.5f} |
| State NLL | {base['state_nll']:.5f} | {artifact['state_nll']:.5f} | {base['state_nll']-artifact['state_nll']:+.5f} |
| 平均 p_unb | {base['mean_p_unb']:.2f}% | {artifact['mean_p_unb']:.2f}% | 同显示精度 |

目前已核实 RawOOF 窗数、样本量、F2 合同键 100% 覆盖、决策/ready 时间条件和 base scorer；仍需解释附件登记的 Brier/LogLoss/State NLL 差异（分别高出 0.00084 / 0.00175 / 0.00282）。报告保留当前重放与修复版的同样本比较，不宣称已完成附件元数据的逐值复现。

## 运行时间与加速边界

实验脚本只读取一次数据集元信息、一次 closing sidecar 和每窗一次 RawOOF；支撑 one-hot 依据唯一盘口组合预计算并用 NumPy 映射，回撤用销售日分组累加。线程环境固定为 `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`，使用 `python -B -u` 且禁写字节码。

最终有效运行耗时 62.9 秒，其中 Fix-A/Fix-B 的 32 个有效月窗合计 29.9 秒。严格按每窗历史前缀重训 LogisticRegression 是数值口径的一部分，不能通过复用单次全量拟合变成秒级而仍声称等价；本次未达到 100x/秒级目标。继续提速需先证明增量拟合/暖启动对每窗概率和 VIP 决策逐位或数值等价后才能替换。

## 判定

**VIP 1.5u 加注不值得在后续版本重新启用。** Fix-A/B 的校准改善值得保留为候选模型实验，但三季组合中额外仓位的增量 PnL 仍为负，且 VIP 支撑类型分布不均衡。鉴于现役附件登记指标与重放不一致，后续晋级前应先查清基线差异，并在相同因果样本上复核 Fix-A/B。

## 产物

- `run_linefix_experiment.py`：主实验及逐窗进度。
- `predictions_oof.parquet`：逐行、逐变体、逐窗预测与结算结果。
- `calibration_metrics.csv`：逐季及支撑类型校准统计。
- `state_calibration_metrics.csv`：边界/半结算状态校准统计。
- `vip_ledger.csv`：逐季与合计 VIP 账本。
- `run_metadata.json`：训练范围、因果规则和基线对拍结果。
- `run.log`：运行进度和审计提示。
"""
    (OUT / "report.md").write_text(output, encoding="utf-8")
    print(f"报告已写入 {OUT / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()

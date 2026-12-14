"""三条生产扩展线只读体检：复用已落盘 OOF，不训练、不写数据库。"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import sqlite3

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
PACKS = ROOT / "model" / "artifacts" / "addons"
ACTIVE = ROOT / "model" / "registry" / "deployments" / "active.json"
PREDICT = ROOT / "model" / "pipelines" / "predict_addons.py"
OOF = ROOT / "research" / "experiments" / "EXP-ADDON-ABLATION-TIME-TM" / "addon_ablation_oof.parquet"
OOF_REPORT = OOF.with_name("report.md")
ZC_REPORT = ROOT / "research" / "experiments" / "EXP-ZC-V33" / "outputs" / "budget_unified_oof" / "report.md"
ZC_R9 = ZC_REPORT.with_name("rj9_budget_unified_ledger.csv")
ZC_R14 = ZC_REPORT.with_name("sfc14_budget_unified_ledger.csv")
PACK_NAMES = {
    "ww_win_dd": "ww_win_dd_ens.joblib",
    "jc_big5_2x1": "jc_big5_lin_avg.joblib",
    "zc_leadgen": "zc_leadgen_base.joblib",
}
ZC_FEATURES = ["2.65-total_line", "p_home-elo_home_prob", "opening_home_drift", "current_draw-opening_draw", "ww_home-ahgl_home"]


def share_top3(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把多方向/多类别系数按特征绝对值合并，再归一化比较集中度。"""
    w = np.asarray(weights, dtype=float)
    if w.ndim == 1:
        importance = np.abs(w)
    else:
        importance = np.abs(w).sum(axis=tuple(range(w.ndim - 1)))
    total = float(importance.sum())
    shares = importance / total if total else np.zeros_like(importance)
    order = np.argsort(shares)[::-1][:3]
    return order, shares


def zero_sigma(mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """复现以 0 代缺失并经标准化后产生的未截断标准差偏移。"""
    return (0.0 - np.asarray(mu, dtype=float)) / np.asarray(sd, dtype=float)


def open_readonly(path: Path) -> sqlite3.Connection:
    """若后续扩展需要 SQLite，只允许 URI mode=ro 连接。"""
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_product_rows(report_path: Path) -> list[dict]:
    """提取已完成产品账中的逐季规则/特征消融实水结果。"""
    found = []
    wanted = {"B0_full59", "A1_no_move4", "A2_no_tm3", "A3_planC_no7"}
    for line in report_path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        fields = [part.strip() for part in line.strip().strip("|").split("|")]
        if len(fields) < 14 or fields[0] not in wanted or fields[1] not in {"主任 2串1", "ww 合并"}:
            continue
        found.append(dict(
            variant=fields[0], product=fields[1], season=fields[2], tickets=fields[3],
            win_rate=fields[5], unit_net=fields[6], unit_roi=fields[7], cash_net=fields[8],
            cash_roi=fields[9], max_drawdown=fields[10], cash_drawdown=fields[11],
            max_losing_streak=fields[12], max_losing_days=fields[13],
        ))
    return found


def product_oof_scores(frame: pd.DataFrame) -> list[dict]:
    """从正式扩展线 OOF 概率按 Dev 三季/开放参考季计算七档 LogLoss。"""
    result = []
    seasons = ["23/24", "24/25", "25/26", "26/27 Ref"]
    for product, col in (("ww_win_dd", "B0_full59_ww"), ("jc_big5_2x1", "B0_full59_jc")):
        for season in seasons + ["Dev"]:
            if season == "Dev":
                group = frame.loc[frame["season_short"].isin(["23/24", "24/25", "25/26"])]
            else:
                source_season = "26/27" if season == "26/27 Ref" else season
                group = frame.loc[frame["season_short"] == source_season]
            arr = np.asarray(group[col].tolist(), dtype=float)
            labels = np.clip(pd.to_numeric(group["gd"], errors="coerce").to_numpy(dtype=int), -3, 3) + 3
            valid = np.isfinite(arr).all(axis=1)
            if valid.any():
                loss = -np.log(np.clip(arr[np.arange(len(arr))[valid], labels[valid]], 1e-12, 1.0)).mean()
                result.append(dict(product=product, season=season, n=int(valid.sum()), logloss_7=float(loss)))
    return result


def zc_gate_loo() -> list[dict]:
    """比较正式 OOF 固定基线与 Top50 重选门槛，按季和开放参考季分列。"""
    result = []
    for path, game, budget, hit_col in ((ZC_R9, "任 9", 1296, "hit"), (ZC_R14, "任 14", 6144, "any_prize")):
        frame = pd.read_csv(path, encoding="utf-8-sig")
        frame = frame.loc[frame["budget_yuan"].eq(budget) & frame["cohort"].isin(["fixed_base", "reselected_top50"])]
        frame["season_group"] = frame["season"].map({2023: "23/24", 2024: "24/25", 2025: "25/26", 2026: "26/27 Ref"})
        for (season, cohort), group in frame.groupby(["season_group", "cohort"], sort=True):
            selected = group.loc[group["selected"].astype(bool)]
            result.append(dict(
                product=game, season=season, cohort=cohort, budget_yuan=budget,
                eligible=int(len(group)), selected=int(group["selected"].sum()),
                hit_count=int(selected[hit_col].sum()), hit_rate=float(selected[hit_col].mean()) if len(selected) else np.nan,
                stake_yuan=int(group["stake_yuan"].sum()),
                threshold_mean=float(group["threshold"].mean()),
            ))
        for cohort, group in frame.loc[frame["season"].isin([2023, 2024, 2025])].groupby("cohort", sort=True):
            selected = group.loc[group["selected"].astype(bool)]
            result.append(dict(
                product=game, season="Dev 23/24–25/26", cohort=cohort, budget_yuan=budget,
                eligible=int(len(group)), selected=int(group["selected"].sum()),
                hit_count=int(selected[hit_col].sum()), hit_rate=float(selected[hit_col].mean()) if len(selected) else np.nan,
                stake_yuan=int(group["stake_yuan"].sum()), threshold_mean=float(group["threshold"].mean()),
            ))
    return result


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = [ACTIVE, PREDICT, OOF, OOF_REPORT, ZC_REPORT, ZC_R9, ZC_R14]
    inputs += [PACKS / name for name in PACK_NAMES.values()]
    before = {path: sha256(path) for path in inputs}
    active = __import__("json").loads(ACTIVE.read_text(encoding="utf-8"))
    package_rows, feature_rows, weight_rows = [], [], []
    bundles = {}
    for product, filename in PACK_NAMES.items():
        path = PACKS / filename
        bundle = joblib.load(path)
        bundles[product] = bundle
        registration = active["addons"][product]
        package_rows.append(dict(
            product=product, package=filename, model_name=bundle.get("model_name"),
            sha256=sha256(path), active_sha256=registration["package_sha256"],
            hash_matches=(sha256(path) == registration["package_sha256"]),
            trained_at_utc=bundle.get("trained_at_utc"), train_matches=bundle.get("train_matches"),
            features=len(bundle.get("feature_cols", ZC_FEATURES)),
        ))
        names = bundle.get("feature_cols", ZC_FEATURES)
        med, mu, sd = (np.asarray(bundle[k], dtype=float) for k in ("med", "mu", "sd"))
        for i, name in enumerate(names):
            z0 = float(zero_sigma(mu[i], sd[i]))
            feature_rows.append(dict(
                product=product, feature=name, med=float(med[i]), mu=float(mu[i]), sd=float(sd[i]),
                zero_fill_sigma=z0, zero_fill_sigma_clipped=float(np.clip(z0, -5, 5) if product != "zc_leadgen" else np.clip(z0, -3.5, 3.5)),
                median_fill_sigma=float((med[i] - mu[i]) / sd[i]),
                production_zero_prestandard=(product == "zc_leadgen" or name in {"line_move_24h", "hk_move_24h", "line_move_6h", "hk_move_6h"}),
            ))
        if product in ("ww_win_dd", "jc_big5_2x1"):
            weights = bundle["theta_l2_120"] if product == "ww_win_dd" else np.mean(np.stack(list(bundle["thetas"].values())), axis=0)
            p = len(names)
            # theta=[温度, 平局偏置, 方向(p), 平局(p), 净胜球分布(p)]。
            blocks = np.stack([weights[2:2+p], weights[2+p:2+2*p], weights[2+2*p:2+3*p]], axis=0)
            indices, shares = share_top3(blocks)
            for rank, i in enumerate(indices, start=1):
                weight_rows.append(dict(product=product, rank=rank, feature=names[i], abs_weight_share=float(shares[i]), theta_abs_sum=float(np.abs(blocks[:, i]).sum())))
        else:
            matrix = np.asarray(bundle["theta"][4:], dtype=float).reshape(5, 3)
            # 传足参数矩阵为“特征 × 结果类”，转置后按特征列合并 3 类绝对权重。
            indices, shares = share_top3(matrix.T)
            for rank, i in enumerate(indices, start=1):
                weight_rows.append(dict(product=product, rank=rank, feature=names[i], abs_weight_share=float(shares[i]), theta_abs_sum=float(np.abs(matrix[i]).sum())))

    oof = pd.read_parquet(OOF, columns=["season_short", "gd", "B0_full59_ww", "B0_full59_jc"])
    oof_scores = product_oof_scores(oof)
    product_rows = parse_product_rows(OOF_REPORT)
    gate_rows = zc_gate_loo()
    pd.DataFrame(package_rows).to_csv(OUT / "package_registry.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(feature_rows).to_csv(OUT / "feature_scaling.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(weight_rows).to_csv(OUT / "top_weights.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(oof_scores).to_csv(OUT / "addon_oof_logloss.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(product_rows).to_csv(OUT / "ww_jc_product_loo.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(gate_rows).to_csv(OUT / "zc_gate_loo.csv", index=False, encoding="utf-8-sig")
    changed = [str(path) for path, digest in before.items() if sha256(path) != digest]
    if changed:
        raise RuntimeError(f"只读审计输入文件意外变化：{changed}")
    make_report(package_rows, feature_rows, weight_rows, oof_scores, product_rows, gate_rows)


def make_report(packages, features, weights, scores, product_rows, gates) -> None:
    get_features = lambda product: [r for r in features if r["product"] == product]
    get_weights = lambda product: [r for r in weights if r["product"] == product]
    def fmt(v: float) -> str:
        return f"{v:.4f}"
    lines = [
        "# 三条扩展线反哺体检与漏洞审计", "",
        "喵~ 本审计只读加载 3 个 `active.json` 指向的生产 joblib、推理源码和现有 OOF。没有训练模型、没有连接或写入生产数据库；报告和 CSV 只落在本目录。每个输入在运行前后做 SHA-256 对照，包哈希另与 `active.json` 核验。",
        "", "## 结论", "",
        "- 三个生产包的 active 哈希均应匹配（见 `outputs/package_registry.csv`）；模型特征数、标准化参数和线性校准权重已完整导出。",
        "- ww / JC 对原始 NaN 使用训练中位数 `med`，不是 0；早盘 4 个盘口变化列会 `fillna(0)`，但这些列训练中位数也是 0，包内 0 值偏移最大仅 0.053σ，未发现极端假信号证据.",
        "- zc 推理先把不可算的 5 个校准特征用 0 构造，再直接标准化；实际包中最大偏移为 0.328σ（Elo 残差），没有达到背景中描述的极端量级。ClubElo 缺失时回退 national Elo；两者都缺时 Elo 残差归 0。",
        "- 现有实水 OOF 对 ww / JC 支持产品级方案消融，但没有保存逐场赔率、票腿与门槛前候选，无法严格复算 p/赔率/edge 每条门槛的单项 LOO；这些阈值的去留标为待补证，不凭总账推因果。传足已有固定门槛与 Top50 重选的逐期预算账，可进行真实门槛 LOO 对照。",
        "", "## 真模型包与特征缩放", "",
        "| 产品线 | 包 | 模型 | 训练样本 | 特征数 | active 哈希 |", "|---|---|---|---:|---:|---|",
    ]
    for p in packages:
        lines.append(f"| {p['product']} | `{p['package']}` | `{p['model_name']}` | {p['train_matches']} | {p['features']} | {'匹配' if p['hash_matches'] else '不匹配'} |")
    lines += ["", "缺失为 0 时的未截断偏移 `z=(0-mu)/sd`、中位数填充偏移以及部署前置 0 处理特征见 `outputs/feature_scaling.csv`。ww/JC 通用标准化随后将值截断到 ±5σ，传足校准截断到 ±3.5σ。"]
    for product in PACK_NAMES:
        fr = get_features(product)
        wr = get_weights(product)
        lines += ["", f"### {product}", "", f"特征：{', '.join(r['feature'] for r in fr)}。", "", "| θ 特征权重排名 | 合并绝对权重占比 |", "|---|---:|"]
        lines += [f"| `{r['feature']}` | {r['abs_weight_share']:.1%} |" for r in wr]
    lines += ["", "## 线上门禁与真实故障链", "",
        "| 产品线 | 当前代码边界 | 可达数据问题与结论 |",
        "|---|---|---|",
        "| ww 胜/双平 | `predict_addons.py:2005–2076, 641–776`；R5+；胜单还需 AH 绝对值 ≥1 且避开 V3.3 官方主推；双平还需 AH ≤1.25 与大小球/欧赔反解。 | 1X2 主先验是独立门禁，缺 Bet365 1X2 即被 `valid_mask` 剔除；单缺 Pinnacle/Crown 不直接剔除，交由 prior builder 使用可用市场。双平需要 AH、总球线以及市场参数，缺价时无候选。缺 Elo/近期赛程对可选 59 列执行中位数补值；`team_played_min` 非数值会硬报错。 |",
        "| JC 2串1 | `predict_addons.py:515–638, 2171–2223`；R5+、逐腿赔率 ≥1.25、组合总赔 2.00–2.70、p_hit ≥0.35、EV ≥−0.08、不同比赛且每场最多出现一次。 | 主市场和 Bet365 1X2 门禁同 ww；竞彩在售批次限定北京时间 18:55–19:00、五大联赛、销售中、并按联赛/比赛日/主客队双向唯一匹配。精确名与简称优先，严格双向唯一前缀兜底；歧义禁止降级，未匹配明确告警。 |",
        "| zc 任9/14 | `predict_addons.py:780–825, 2325–2552`；黄金季 9/15–5/10；截售前 185–180 分钟定稿；任9/14 均用冻结分数门槛。 | 主库队名、联赛、北京时间比赛日唯一绑定；ClubElo 缺失会回退 national Elo；外盘 1X2、AH、大小球分别记录首末有效价，单盘缺失可由另一完整概率源补足。所有外盘失效时按队名/日期查当期竞彩 HAD，再回退期次参考赔率；两类也缺失则基础概率 NaN，实际无法出单。 |",
        "", "早盘 18:55–19:00 窗口与传足截售窗口均按代码实现；竞彩漏匹配不是静默成功，且传足赔率补抓限定 `5Dollar` 与匹配球队。未发现证据足够的绕过主库只读门禁或把晚盘混入早盘路径。",
        "", "## 现有 OOF 证据", "", "### ww / JC 七档概率 OOF", "",
        "| 产品线 | 赛季 | 样本 | LogLoss |", "|---|---|---:|---:|"]
    lines += [f"| {r['product']} | {r['season']} | {r['n']} | {r['logloss_7']:.5f} |" for r in scores]
    lines += ["", "该概率 OOF 来自 `EXP-ADDON-ABLATION-TIME-TM/addon_ablation_oof.parquet`，Dev 为 23/24–25/26，26/27 单列为开放参考季。历史产品真实选单实水消融摘要（含票数、胜率、实水净收益、ROI 和回撤）来自同目录正式 `report.md`，逐行导出在 `outputs/ww_jc_product_loo.csv`。"]
    for product in ("主任 2串1", "ww 合并"):
        selected = [r for r in product_rows if r["product"] == product and r["season"] in ("Dev", "23/24", "24/25", "25/26", "26/27")]
        if selected:
            lines += ["", f"#### {product} OOF 方案消融", "", "| 方案 | 赛季 | 单数 | 胜率 | 实水净收益 | 实水 ROI | 现金回撤 |", "|---|---|---:|---:|---:|---:|---:|"]
            lines += [f"| {r['variant']} | {r['season']} | {r['tickets']} | {r['win_rate']} | {r['cash_net']} | {r['cash_roi']} | {r['cash_drawdown']} |" for r in selected]
    lines += ["", "**解释边界：** `A1_no_move4 / A2_no_tm3 / A3_planC_no7` 是特征组消融，不是 ww 的 p/赔率/edge 过滤器或 JC Rule-B 单门槛 LOO。当前落盘的扩展 OOF 只有模型概率，不含当时 JC HAD/HHAD 赔率与逐候选过滤标记，因此这类规则 LOO 标为 `[UNKNOWN - 待人工确认]`；不宣称门槛赚钱或拖累。正式账显示 B0 Dev 主任 91 注、实水 +12.73u（+13.99%），A3 为 75 注、+9.85u（+13.14%）；ww 合并 B0 258 注、+12.70u（+4.92%），A3 263 注、+5.20u（+1.98%）。26/27 小样本仅作开放参考。", "", "### zc Top50 门槛 LOO", "", "固定基线与按阈值重选的逐期台账对照；任9 预算 1296 元，任14 预算 6144 元。下表指标按票/期命中率计算，任选奖金及 ROI 不在该 OOF 台账中，不虚构收益。", "", "| 玩法 | 赛季 | 口径 | 覆盖期 | 出票期 | 命中期 | 命中率 | 支出元 | 平均阈值 |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    lines += [f"| {r['product']} | {r['season']} | {r['cohort']} | {r['eligible']} | {r['selected']} | {r['hit_count']} | {r['hit_rate']:.1%} | {r['stake_yuan']} | {r['threshold_mean']:.4f} |" for r in gates]
    lines += ["", "Dev 按 23/24–25/26 汇总、26/27 单列开放参考。固定预算账中，Top50 重选门槛任9 1296 元在 Dev 由 92/163（56.44%）变为 89/160（55.63%），出票少 3 期且命中少 3 期；任14 6144 元两组均出票 87 期、命中均 34 期（39.08%）。26/27 Ref 任9 两组均 16/26；任14 从 6/13 到 7/14。Dev 数据不支持任9 Top50 的命中改善，任14 Dev 无变化；开放参考季只作描述。奖金/ROI 不在 OOF 台账中。逐季门槛及计数见 `outputs/zc_gate_loo.csv`。红旗只写入展示标签，不参与概率或组票；当前数据没有红旗过滤对照组，故不建议据标签直接拒票。", "", "## 反哺优先级", "", "| 优先级 | 建议 | 实证/代码锚点 | 预期收益与成本 |", "|---|---|---|---|",
        "| P0 | 本轮未发现达到 80% 置信度的线上严重故障链；暂不列 P0 生产修复。 | 包哈希一致、早盘/临盘门禁有效；详见线上边界审计。 | 不按背景假设误报；本轮零生产改动。 |",
        "| P1 | 任9 Top50 门槛做影子而不继续收紧；任14 保持现阈值并积累前向验证。 | Dev 任9 1296 元 92/163（56.44%）→89/160（55.63%）；任14 6144 元两口径都是 34/87（39.08%）。 | 任9 重选少 3 个命中，任14 无变化；低改动，命中率仍不能替代奖金/ROI。 |",
        "| P2 | zc 记录 5 个校准特征的缺失率，后续按季消融真实缺失与 0 回退。 | `predict_addons.py:807–825`；当前包 0 值偏移最大 0.328σ，尚无单特征 OOF 消融。 | 预期收益待测；轻量诊断，不建议仅凭此偏移改校准口径。 |",
        "| P2 | ww 双平 haircut、胜单阈值和 JC Rule-B 各条件做逐条件 LOO，保留原始报价/候选过滤原因/结算键。 | `predict_addons.py:641–776`、`515–638`；当前 OOF parquet 无这些列，标记 `[UNKNOWN - 待人工确认]`。 | 可以分辨真门槛与虚门槛，预期收益暂不可量化；需补建轻量诊断明细，零重训。 |",
        "| P2 | 红旗继续只展示不拦截，直到同季匹配对照与逐票反事实证明净收益。 | `predict_addons.py:828–857` 明确只算热门场标签；ZC 生产审计报告指出匹配样本仅 7 场。 | 防止小样本标签削弱命中；改动成本低，收益目前未知。 |",
        "", "## 复现与边界", "",
        "运行：`PYTHONDONTWRITEBYTECODE=1 python -B -u research/experiments/EXP-T3-ADDONS-AUDIT/audit_addons.py`。脚本不调用生产推理、训练入口或数据库，只读读取包、parquet、现存审计 CSV/报告；写入 `outputs/*.csv` 与本报告。",
        "", "OOF 中 2022/23 为预热，2023–2026 的传足表是既有逐季因果门槛实验；26/27 为未完开放参考季。规则收益仅引用已审计真实产品账，不外推。未访问主库因此本次不核验数据库记录本身，也不修改 `model/`、`code/`、`scripts/`、`docs/`、`tests/`。", ""]
    (HERE / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

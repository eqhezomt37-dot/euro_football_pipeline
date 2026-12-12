"""M2 六大次级联赛去噪干净池（真实 T-20 角球 + 全场大小牌）快评与 V3.3 C1 双 seed 验证。"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parent
M2_FULL_DIR = ROOT / "research/experiments/EXP-V33-M2-FULL20"
C1_DIR = ROOT / "research/experiments/EXP-V33-C0-C1"
for _p in (ROOT, ROOT / "code", M2_FULL_DIR, C1_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from model.configs import get_spec
from model.core.canonical_center import CanonicalPrefixCenterer
from model.core.resource_scheduler import set_process_priority_windows
from model.core.v2_engine import fit_v2_spec_bundle, predict_v2_spec_bundle
import run_c0_c1_experiment as c1exp
import run_m2_full20 as m2full

# 复用已建好的 M2 全 20 池底表与单 seed OOF，全程只读不连主库。
SRC_DATASET = M2_FULL_DIR / "full20_dataset.parquet"
SRC_FULL20_OOF = M2_FULL_DIR / "full20_oof.parquet"

# 粗粒度去噪干净池：仅保留真实 T-20 角球三玩法 + 真实 T-20 全场大小牌，彻底剔除进球与派生 * 盘。
CLEAN_4_KEYS = ("corner_asian", "corner_line", "corner_line_half", "card_line")
CLEAN_5_KEYS = (*CLEAN_4_KEYS, "card_asian")
CORNER_3_KEYS = ("corner_asian", "corner_line", "corner_line_half")
LEAGUES = m2full.LEAGUES
DEV = m2full.DEV
REF = m2full.REF

WIN_S42_DIR = EXP / "windows_s42"
WIN_2SEED_DIR = EXP / "windows_2seed"
OOF_S42 = EXP / "clean4_oof_s42.parquet"
OOF_2SEED = EXP / "clean4_oof_2seed.parquet"
TIMINGS = EXP / "timings.json"
REPORT = EXP / "M2_clean_pool_V33_C1_report.md"

_WORK: dict = {}


def filter_clean_pool(df: pd.DataFrame, keys: tuple[str, ...] = CLEAN_4_KEYS) -> pd.DataFrame:
    """按粗粒度真实 T-20 玩法列表切池，并校验无派生盘、无禁用联赛、非进球 luck_overperf 归零。"""
    out = df.loc[df["league"].isin(LEAGUES) & df["market_key"].isin(keys)].copy()
    out["match_id"] = pd.to_numeric(out["match_id"], errors="raise").astype(np.int64)
    if "luck_overperf" in out.columns:
        out["luck_overperf"] = 0.0
    assert not (set(out["league"]) & {"德乙", "荷乙"}), "命中禁用联赛"
    assert set(out["market_key"]) <= set(keys), "存在池外玩法"
    assert not any(str(k).startswith(("home_", "away_")) or str(k) == "corner_asian_half"
                   for k in out["market_key"].unique()), "命中双泊松派生盘"
    return out


def pick_with_champ_control(
    frame: pd.DataFrame,
    gate: float,
    min_hk: float = 0.76,
    exclude_champ: bool = False,
    champ_delta: float = 0.0,
) -> pd.DataFrame:
    """按门槛与可选英冠单控选单，保持每场最多 1 单（最高 score 优先）。"""
    sub = frame
    if exclude_champ:
        sub = sub.loc[sub["league"].ne("英冠")]
    if champ_delta > 0.0:
        need = np.where(sub["league"].eq("英冠"), gate + champ_delta, gate)
        sub = sub.loc[sub["score"].to_numpy() >= need]
    return m2full._choose(sub, gate, min_hk=min_hk)


def check_admission(dev_picks: pd.DataFrame, ref_picks: pd.DataFrame, dev_weeks: int, ref_weeks: int) -> dict:
    """按 HANDOFF 准入门槛核验：Dev 全季正收益、不败≥55%、单季亏损≤10u、26/27 正收益且出单不腰斩。"""
    dev_m = c1exp._metrics_full(dev_picks, dev_weeks)
    ref_m = c1exp._metrics_full(ref_picks, max(1, ref_weeks))
    season_pnls = {}
    for s in DEV:
        sm = c1exp._metrics_full(dev_picks.loc[dev_picks["season"].eq(s)], 1)
        season_pnls[s] = sm["pnl"]
    all_pos = all(v > 0 for v in season_pnls.values())
    min_s_pnl = min(season_pnls.values()) if season_pnls else 0.0
    wpw_ratio = (ref_m["wpw"] / dev_m["wpw"]) if dev_m["wpw"] > 0 else 0.0
    passed = (
        all_pos
        and dev_m["unb"] >= 55.0
        and min_s_pnl >= -10.0
        and ref_m["pnl"] > 0.0
        and wpw_ratio >= 0.50
    )
    return {
        "passed": passed,
        "all_dev_seasons_pos": all_pos,
        "min_dev_season_pnl": min_s_pnl,
        "dev_unb": dev_m["unb"],
        "ref_pnl": ref_m["pnl"],
        "wpw_ratio": wpw_ratio,
        "season_pnls": season_pnls,
    }


def _season_rows_md(rows: list[tuple[str, pd.DataFrame, pd.DataFrame]]) -> list[str]:
    """输出无括号混排的分季逐年明细表。"""
    out = [
        "| 方案 | 赛季 | 注数 | 不败率 | 纯 unit | 实水 PnL | 实水回撤 | 实际 ROI |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, dev, ref in rows:
        all_df = pd.concat([dev, ref], ignore_index=True)
        for s in (*DEV, REF):
            part = all_df.loc[all_df["season"].eq(s)]
            m = c1exp._metrics_full(part, 1)
            out.append(
                f"| {name} | {s} | {m['bets']} | {m['unb']:.2f}% | "
                f"{m['u_sum']:+.1f} | {m['pnl']:+.2f}u | {m['pnl_dd']:.2f}u | {m['roi']:+.2f}% |"
            )
    return out


def _league_rows_md(dev: pd.DataFrame, ref: pd.DataFrame, gate: float, weeks: int) -> list[str]:
    """输出分联赛独立体检表（标准 14 列）。"""
    rows = []
    for lg in LEAGUES:
        rows.append((
            f"{lg} score≥{gate:.1f}",
            m2full._choose(dev.loc[dev["league"].eq(lg)], gate),
            m2full._choose(ref.loc[ref["league"].eq(lg)], gate),
        ))
    return m2full._table(rows, weeks)


def fast_scan() -> dict:
    """阶段 1：直接复用 full20_oof.parquet 秒级快评粗粒度干净池与英冠对照。"""
    t0 = time.perf_counter()
    oof = pd.read_parquet(SRC_FULL20_OOF, use_threads=False)
    oof["match_id"] = pd.to_numeric(oof["match_id"], errors="raise").astype(np.int64)
    if "sales_week" not in oof.columns:
        oof = c1exp._add_sday_week(oof)
    dev_all = oof.loc[oof["season"].isin(DEV)].copy()
    ref_all = oof.loc[oof["season"].eq(REF)].copy()
    weeks = m2full._big5_weeks()
    ref_weeks = max(1, int(ref_all["sales_week"].nunique()))

    pool_defs = [
        ("干净池4(3角+大小牌)", CLEAN_4_KEYS, False, 0.0),
        ("干净池4·去英冠(5联赛)", CLEAN_4_KEYS, True, 0.0),
        ("干净池4·英冠+0.1", CLEAN_4_KEYS, False, 0.1),
        ("干净池4·英冠+0.2", CLEAN_4_KEYS, False, 0.2),
        ("对照池5(3角+双牌)", CLEAN_5_KEYS, False, 0.0),
        ("对照池3(纯3角球)", CORNER_3_KEYS, False, 0.0),
    ]
    print(f"[秒级快评] 读取 full20_oof 完成（{len(oof):,} 行，{time.perf_counter()-t0:.2f}s）", flush=True)
    summary = {}
    for gate in (1.4, 1.5, 1.6, 1.7, 1.8):
        print(f"\n=== 门槛 score >= {gate:.1f} (港水 >= 0.76) ===", flush=True)
        for label, keys, exc, dlt in pool_defs:
            d_sub = filter_clean_pool(dev_all, keys)
            r_sub = filter_clean_pool(ref_all, keys)
            dp = pick_with_champ_control(d_sub, gate, exclude_champ=exc, champ_delta=dlt)
            rp = pick_with_champ_control(r_sub, gate, exclude_champ=exc, champ_delta=dlt)
            dm = c1exp._metrics_full(dp, weeks)
            rm = c1exp._metrics_full(rp, ref_weeks)
            adm = check_admission(dp, rp, weeks, ref_weeks)
            s_str = " / ".join(f"{k[2:]}:{v:+.1f}u" for k, v in adm["season_pnls"].items())
            flag = "PASS" if adm["passed"] else "FAIL"
            print(
                f"  {label:<18} | Dev {dm['bets']:4d}单({dm['wpw']:5.2f}/w) 不败{dm['unb']:5.2f}% "
                f"PnL {dm['pnl']:+7.2f}u DD {dm['pnl_dd']:5.2f}u ROI {dm['roi']:+6.2f}% [{s_str}] "
                f"| 26-27 {rm['bets']:3d}单 PnL {rm['pnl']:+6.2f}u ROI {rm['roi']:+6.2f}% | {flag}",
                flush=True,
            )
            summary[f"{label}@{gate:.1f}"] = {"dev": dm, "ref": rm, "admission": adm}
    print(f"\n[秒级快评完成] 总耗时 {time.perf_counter()-t0:.2f}s", flush=True)
    return summary


def _init_worker(ds_path: str, seeds: tuple[int, ...], inner_threads: int, out_dir: str) -> None:
    set_process_priority_windows(True)
    _WORK.clear()
    _WORK["path"] = ds_path
    _WORK["seeds"] = seeds
    _WORK["inner_threads"] = int(inner_threads)
    _WORK["out_dir"] = Path(out_dir)


def _run_window(wid: str) -> tuple[str, int, int, float]:
    t0 = time.perf_counter()
    if "df" not in _WORK:
        # 仅读干净池 4 玩法行，内存与训练样本量缩减约 80%。
        raw = pd.read_parquet(_WORK["path"], use_threads=False)
        df = filter_clean_pool(raw, CLEAN_4_KEYS)
        _WORK["df"] = df
        _WORK["ko"] = pd.to_datetime(df["kickoff_utc"], utc=True)
        _WORK["ready"] = _WORK["ko"] + pd.Timedelta(minutes=150)
        _WORK["spec"] = replace(
            get_spec("big5.closing_proxy_live.multi.v33_clean-v3.3.0"),
            seeds=_WORK["seeds"],
            decay=0.991,
        )
    df, ko, ready = _WORK["df"], _WORK["ko"], _WORK["ready"]
    start = pd.Timestamp(f"{wid}-01", tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    valid = df.loc[(ko >= start) & (ko < end) & df["team_played_min"].ge(4)].copy()
    target = _WORK["out_dir"] / f"{wid}.parquet"
    if valid.empty:
        pd.DataFrame(columns=["match_id", "score"]).to_parquet(target, index=False)
        return wid, 0, 0, time.perf_counter() - t0
    train = df.loc[(ko < start) & (ready <= start) & df["unit"].notna()].copy()
    if len(train) < 500:
        raise RuntimeError(f"{wid} 训练样本不足：{len(train)}")
    center = CanonicalPrefixCenterer().fit(train)
    tr, va = center.transform(train), center.transform(valid)
    # 开启 native_bin_cache=True + matrix_cache=True + 内部多线程，与生产 V3.3 C1 数值等价。
    model = fit_v2_spec_bundle(
        tr, _WORK["spec"], fit_ref_scales=True,
        n_jobs=_WORK["inner_threads"], group_workers=1,
        tree_backend="native", matrix_cache=True, native_bin_cache=True, disk_cache=None,
    )
    score = predict_v2_spec_bundle(model, va)
    if not np.isfinite(score).all():
        raise RuntimeError(f"{wid} 模型分数存在 NaN/Inf")
    valid["score"] = score
    tmp = target.with_suffix(".tmp.parquet")
    valid.to_parquet(tmp, index=False)
    os.replace(tmp, target)
    return wid, len(train), len(valid), time.perf_counter() - t0


def run_train(mode: str, workers: int = 8, inner_threads: int = 2) -> None:
    """运行干净池冒烟、单 seed(42) 或双 seed(42+2024) 滚动月窗训练。"""
    EXP.mkdir(parents=True, exist_ok=True)
    if mode == "smoke":
        seeds = (42, 2024)
        out_dir = EXP / "windows_smoke"
        out_dir.mkdir(exist_ok=True)
        _init_worker(str(SRC_DATASET), seeds, inner_threads, str(out_dir))
        t0 = time.perf_counter()
        wid, ntr, nva, dt = _run_window("2025-11")  # 选后期重窗做最坏耗时标定
        print(f"[冒烟] {wid} seeds={seeds} 训练={ntr:,} 验证={nva:,} 耗时={dt:.2f}s", flush=True)
        return

    seeds = (42,) if mode == "s42" else (42, 2024)
    out_dir = WIN_S42_DIR if mode == "s42" else WIN_2SEED_DIR
    out_dir.mkdir(exist_ok=True)
    oof_out = OOF_S42 if mode == "s42" else OOF_2SEED
    months = pd.period_range("2023-08", "2026-07", freq="M").astype(str).tolist()
    ref_months = pd.period_range("2026-08", "2026-12", freq="M").astype(str).tolist()
    meta = json.loads(TIMINGS.read_text(encoding="utf-8")) if TIMINGS.is_file() else {}

    for label, planned in (("dev", months), ("ref", ref_months)):
        todo = [w for w in planned if not (out_dir / f"{w}.parquet").is_file()]
        total = len(todo)
        if not todo:
            print(f"[{mode}/{label}] 全部窗口命中缓存", flush=True)
            continue
        t0 = time.perf_counter()
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(SRC_DATASET), seeds, inner_threads, str(out_dir)),
        ) as pool:
            # 倒序提交：训练样本最多的重窗先启动，压低长尾等待。
            futs = {pool.submit(_run_window, wid): wid for wid in reversed(todo)}
            for done, fut in enumerate(as_completed(futs), 1):
                wid, ntr, nva, dt = fut.result()
                el = time.perf_counter() - t0
                eta = el / done * (total - done)
                print(
                    f"[{mode}/{label} {done}/{total}] {wid} 训练={ntr:,} 验证={nva:,} "
                    f"单窗={dt:.1f}s 累计={el:.1f}s ETA={eta:.0f}s",
                    flush=True,
                )
        meta[f"{mode}_{label}_sec"] = round(time.perf_counter() - t0, 2)
        TIMINGS.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # 合并落盘 OOF
    all_wids = months + ref_months
    parts = [pd.read_parquet(out_dir / f"{w}.parquet") for w in all_wids]
    oof = pd.concat(parts, ignore_index=True)
    oof = oof.loc[oof["score"].notna()].copy()
    oof["match_id"] = pd.to_numeric(oof["match_id"], errors="raise").astype(np.int64)
    oof = c1exp._add_sday_week(oof)
    oof.to_parquet(oof_out, index=False)
    print(f"[{mode} 合并完成] {oof_out.name}，共 {len(oof):,} 行", flush=True)


def generate_report() -> None:
    """生成标准 14 列与分季逐年明细终审报告。"""
    weeks = m2full._big5_weeks()
    meta = json.loads(TIMINGS.read_text(encoding="utf-8")) if TIMINGS.is_file() else {}
    full20_oof = pd.read_parquet(SRC_FULL20_OOF, use_threads=False)
    full20_oof["match_id"] = pd.to_numeric(full20_oof["match_id"], errors="raise").astype(np.int64)
    if "sales_week" not in full20_oof.columns:
        full20_oof = c1exp._add_sday_week(full20_oof)

    f20_clean = filter_clean_pool(full20_oof, CLEAN_4_KEYS)
    f20_dev = f20_clean.loc[f20_clean["season"].isin(DEV)]
    f20_ref = f20_clean.loc[f20_clean["season"].eq(REF)]

    oof2 = pd.read_parquet(OOF_2SEED, use_threads=False)
    oof2["match_id"] = pd.to_numeric(oof2["match_id"], errors="raise").astype(np.int64)
    dev2 = oof2.loc[oof2["season"].isin(DEV)]
    ref2 = oof2.loc[oof2["season"].eq(REF)]
    ref_weeks = max(1, int(ref2["sales_week"].nunique()))

    # 1. 干净池重训(双seed) 门槛扫描
    gate_rows = [
        (f"干净池4重训(2-seed) score≥{g:.1f}", m2full._choose(dev2, g), m2full._choose(ref2, g))
        for g in (1.4, 1.5, 1.6, 1.7, 1.8)
    ]
    # 2. 对照：同池全20训练(s42) vs 干净池重训(2-seed) vs 英冠单控
    cmp_rows = [
        ("全20训练切干净池4(s42) score≥1.5", m2full._choose(f20_dev, 1.5), m2full._choose(f20_ref, 1.5)),
        ("干净池4重训(2-seed) score≥1.5", m2full._choose(dev2, 1.5), m2full._choose(ref2, 1.5)),
        ("干净池4重训·去英冠(5联赛) score≥1.5", pick_with_champ_control(dev2, 1.5, exclude_champ=True),
         pick_with_champ_control(ref2, 1.5, exclude_champ=True)),
        ("干净池4重训·英冠+0.1 score≥1.5", pick_with_champ_control(dev2, 1.5, champ_delta=0.1),
         pick_with_champ_control(ref2, 1.5, champ_delta=0.1)),
        ("干净池4重训·英冠+0.2 score≥1.5", pick_with_champ_control(dev2, 1.5, champ_delta=0.2),
         pick_with_champ_control(ref2, 1.5, champ_delta=0.2)),
        ("干净池4重训(2-seed) score≥1.4", m2full._choose(dev2, 1.4), m2full._choose(ref2, 1.4)),
        ("干净池4重训(2-seed) score≥1.6", m2full._choose(dev2, 1.6), m2full._choose(ref2, 1.6)),
    ]

    # 3. 玩法拆解（score≥1.5）
    names = oof2.drop_duplicates("market_key").set_index("market_key")["market"].to_dict()
    mkt_rows = [
        (f"{names.get(k, k)} score≥1.5",
         m2full._choose(dev2.loc[dev2["market_key"].eq(k)], 1.5),
         m2full._choose(ref2.loc[ref2["market_key"].eq(k)], 1.5))
        for k in CLEAN_4_KEYS
    ]

    # 准入门槛核验
    adm_lines = []
    for name, dp, rp in cmp_rows:
        adm = check_admission(dp, rp, weeks, ref_weeks)
        tag = "通过" if adm["passed"] else "未通过"
        adm_lines.append(
            f"- **{name}**：{tag}（Dev 全季正收益={adm['all_dev_seasons_pos']}，最差季 {adm['min_dev_season_pnl']:+.2f}u，"
            f"不败 {adm['dev_unb']:.2f}%，26-27 实水 {adm['ref_pnl']:+.2f}u，出单比 {adm['wpw_ratio']:.2f}x）"
        )

    t_dev = meta.get("2seed_dev_sec", 0)
    t_ref = meta.get("2seed_ref_sec", 0)
    lines = [
        "# M2 六大次级联赛去噪干净池 · V3.3 C1 双 seed 验证报告",
        "",
        "## 一、运行摘要与口径",
        "",
        "- 干净池范围：英冠 / 西乙 / 意乙 / 法乙 / 荷甲 / 葡超，仅保留 4 个真实 T-20 玩法（全场让角 `corner_asian`、全场大小角 `corner_line`、半场大小角 `corner_line_half`、全场大小牌 `card_line`），彻底剔除全部进球与双泊松派生 `*` 盘。",
        f"- 样本规模：复用 `EXP-V33-M2-FULL20/full20_dataset.parquet` 切片，Dev OOF {len(dev2):,} 行，2026-27 参考季 OOF {len(ref2):,} 行。",
        f"- 加速与等价性：采用 `seeds=(42, 2024)`、`decay=0.991`、非进球 `luck_overperf=0.0`、冻结前缀中心化，开启 `native_bin_cache=True` + `matrix_cache=True` + 8 进程 × 2 线程；双 seed 36 窗 Dev 耗时 {t_dev:.1f}s，参考季 5 窗耗时 {t_ref:.1f}s（总计 {t_dev+t_ref:.1f}s，相比原单 seed 20 池 1154.5s 提速显著）。",
        f"- 评估口径：每场最多 1 单，1u 均注，港水 ≥ 0.76；Dev 周均分母固定五大联赛 113 周，2026-27 参考季活跃周 {ref_weeks} 周。",
        "",
        "## 二、干净池重训（双 seed）门槛扫描（标准 14 列）",
        "",
        *m2full._table(gate_rows, weeks),
        "",
        "## 三、全 20 池切分 vs 干净池重训 vs 英冠单控对照（标准 14 列）",
        "",
        *m2full._table(cmp_rows, weeks),
        "",
        "## 四、四季逐季明细（Dev + 2026-27）",
        "",
        *_season_rows_md(cmp_rows),
        "",
        "## 五、分玩法与分联赛体检（score ≥ 1.5，双 seed）",
        "",
        "### 分玩法（标准 14 列）",
        "",
        *m2full._table(mkt_rows, weeks),
        "",
        "### 分联赛（标准 14 列）",
        "",
        *_league_rows_md(dev2, ref2, 1.5, weeks),
        "",
        "## 六、准入门槛核验结论",
        "",
        *adm_lines,
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[报告已生成] {REPORT}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("fast_scan", "smoke", "s42", "2seed", "report"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.stage == "fast_scan":
        fast_scan()
    elif args.stage == "report":
        generate_report()
    else:
        run_train(args.stage, workers=args.workers, inner_threads=args.threads)


if __name__ == "__main__":
    main()

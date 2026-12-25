"""离线 M3 夜间批量评价。只读各格回执/OOF，分产品出成绩，不训练、不选参。

python -B scripts/eval_m3_batch_contract.py --c1-dir C1 --batch-dirs A B C D \
    --data-dir FROZEN_PACK --out-dir REPORT
旧六格 C1 缺失的字段只能用同指纹冻结数据一对一补齐；没证据的项目显示 BLOCKED。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from infrastructure.eval_protocol import binary_log_loss_rows, paired_block_bootstrap, probability_diagnostics
from products.policy import (Big5EarlyPolicy, Big5LivePolicy, apply_zpen,
                             run_big5_early_policy, run_big5_live_policy)
from products.settlement import settlement_pnl
from scripts import kaggle_m3_six_cell_map as frozen

KEY = frozen.KEY
GROUP = ["mcat", "kind", "is_half"]
MASS = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
STATES = np.array([-1., -.5, 0., .5, 1.])
SEEDS = ["raw_score_seed_42", "raw_score_seed_2024"]
SLICES = ("pool_tag", "is_star", "price_origin", "season", "league", "mcat")
LANES = ("big5_early", "big5_live")
META = ["pool_tag", "mcat", "kind", "is_half", "league", "price_origin", "season_round",
        "market_name", "label_available_at", "is_star", "unit", "hk_odds", "y_unb", "kickoff_utc"]
BOUNDARY = "冻结核心选单策略因果回放（products/policy.py + active.json 观察名单），不是完整生产实盘回放。"
CONFIG = ROOT / "configs/research_base_v1.yaml"
ACTIVE = ROOT / "model/registry/deployments/active.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def blocked(reason):
    return {"status": "BLOCKED", "reason": str(reason)}


def _utc(s):
    # 旧六格与批量版均输出 UTC；按相同时间轴读取。
    return pd.to_datetime(s, utc=True, format="mixed", errors="raise")


def validate_mass(p):
    """校验五态基础概率质量，并返回诊断使用的最大行和偏差。"""
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("五态概率含非有限值或超出 [0, 1]")
    error = float(np.abs(p.sum(axis=1) - 1).max(initial=0))
    if error > 1e-10:
        raise ValueError(f"五态概率行和与 1 的最大偏差 {error:.6g} 超标")
    return error


def normalize(frame, lane, target):
    f = frame.copy().reset_index(drop=True)
    if lane not in LANES or target not in {"UNB", "WIN", "5STATE", "UNIT", "WATER"}:
        raise ValueError("unknown lane/target")
    if f.empty or f.columns.duplicated().any() or f[KEY].isna().any().any() or f.duplicated(KEY).any():
        raise ValueError("empty OOF, null or duplicate opportunity keys")
    if f.match_id.dtype != np.dtype("int64") or f.match_id.min() <= 0:
        raise ValueError("expected positive int64 match_id")
    if not (f.market.isin(frozen.ALL20).all() and f.side.isin(["over", "under", "home", "away"]).all()
            and np.isfinite(f.line.to_numpy(dtype=float)).all()):
        raise ValueError("illegal market/side/line")
    for canonical, alias in zip(("market", "side"), ("market_key", "side_tag")):
        if alias in f and not f[canonical].eq(f[alias]).all():
            raise ValueError(f"conflicting {alias}")
        f[alias] = f[canonical]
    if not f.season.isin(("2023-24", "2024-25", "2025-26")).all():
        raise ValueError("non-Dev/2026-27 stress-only")
    kick = _utc(f.kickoff_utc)
    if (kick.isna().any() or not (kick.dt.year - kick.dt.month.lt(7)).eq(f.season.str[:4].astype("int64")).all()
            or not (f.season + "_" + kick.dt.strftime("%Y-%m")).eq(f.window_id).all()
            or not kick.groupby(f.match_id).nunique().eq(1).all()):
        raise ValueError("kickoff/season/window identity mismatch")
    f["kickoff_utc"] = kick
    day = (kick.dt.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")
    decision = ((kick - pd.Timedelta(hours=4)).dt.floor("D") + pd.Timedelta(hours=11)
                if lane == "big5_early" else kick - pd.Timedelta(minutes=20))
    if ((decision > kick).any() or ("decision_at" in f and not _utc(f.decision_at).eq(decision).all())
            or ("sales_day" in f and not f.sales_day.astype(str).eq(day).all())):
        raise ValueError("decision/sales-day clock mismatch")
    f["sales_day"], f["decision_at"] = day, decision
    floor = kick + pd.Timedelta(minutes=150)
    if "label_available_at" in f:
        pub = _utc(f.label_available_at)
        if pub.isna().any() or (pub < kick).any():
            raise ValueError("missing/impossible label publication time")
        ready = pub.where(pub > floor, floor)
        if "ready_at" in f and not _utc(f.ready_at).eq(ready).all():
            raise ValueError("ready_at disagrees with publication/floor")
        f["ready_at"] = ready
    elif "ready_at" in f:
        f["ready_at"] = _utc(f.ready_at)
        if f.ready_at.isna().any() or (f.ready_at < floor).any():
            raise ValueError("invalid maturity evidence")
    if (not f.unit.isin(STATES).all() or not f.y_unb.eq(f.unit.ge(0)).all()
            or not np.isfinite(f.hk_odds).all() or not (f.hk_odds > 0).all()):
        raise ValueError("invalid settlement, price or y_unb")
    if "raw_score" not in f and target == "UNB":
        f["raw_score"] = f["prob_unb"]
        for col in SEEDS:
            f[col] = f[col.replace("raw_score", "prob_unb")]
    seed = f[SEEDS].to_numpy(dtype=np.float64)
    if (not np.isfinite(seed).all() or not np.isfinite(f.raw_score).all()
            or not np.allclose(seed.mean(axis=1), f.raw_score, atol=1e-12, rtol=0)
            or not np.allclose(seed.std(axis=1), f.seed_std, atol=1e-12, rtol=0)):
        raise ValueError("seed mean/std disagrees with raw_score/seed_std")
    if target in ("UNB", "5STATE", "WIN") and ((seed < 0) | (seed > 1)).any():
        raise ValueError("probability outside [0,1]")
    if target in ("UNB", "5STATE"):
        if not np.allclose(f.prob_unb, f.raw_score, atol=1e-12, rtol=0):
            raise ValueError("raw_score disagrees with prob_unb")
    elif "prob_unb" in f:
        raise ValueError("non-UNB output declares prob_unb")
    if target == "5STATE":
        p = f[MASS].to_numpy(dtype=float)
        # 共享概率校验，保留批量合同原有的拒收原因。
        try:
            validate_mass(p)
        except ValueError:
            raise ValueError("invalid five-state probability mass") from None
        if not np.allclose(p[:, 2:].sum(axis=1), f.raw_score, atol=1e-12, rtol=0):
            raise ValueError("invalid five-state probability mass")
    for col, allowed in {"is_star": (0, 1), "is_half": (0, 1), "mcat": ("goal", "corner", "card"),
                          "pool_tag": ("Real_Asian", "Derived_Star"),
                          "price_origin": ("observed", "model_derived")}.items():
        if col in f and not f[col].isin(allowed).all():
            raise ValueError(f"invalid {col}")
    f["_pnl"] = settlement_pnl(f.unit.to_numpy(), f.hk_odds.to_numpy())
    return f


def native_metrics(f, target):
    y = f.y_unb if target != "WIN" else f.unit.gt(0)
    if target in ("UNB", "WIN", "5STATE"):
        metrics = probability_diagnostics(f.raw_score, y)
        prefix = "win" if target == "WIN" else "unb"
        result = {f"{prefix}_{key}": metrics[key] for key in ("log_loss", "brier", "ece")
                  if key != "ece" or target != "WIN"}
        if target == "5STATE":
            cls = np.searchsorted(STATES, f.unit)
            result["multiclass_log_loss"] = float(-np.log(np.clip(
                f[MASS].to_numpy()[np.arange(len(f)), cls], 1e-15, 1)).mean())
        return result
    error = f.raw_score - (f.unit if target == "UNIT" else f["_pnl"])
    return {"rmse": float(np.sqrt(np.mean(error**2))), "mae": float(np.mean(abs(error)))}


def rank_ic(x, y):
    # 常数列没有可辨别的秩，不伪报 0。
    return float(x.rank().corr(y.rank())) if x.nunique() > 1 and y.nunique() > 1 else None


def picks(f, col="raw_score", frac=.25):
    best = frozen.best_per_fixture(f, col, ("match_id", "market_key", "side_tag", "line"))
    n = (len(best) + 3) // 4 if frac == .25 else max(1, round(len(best) * frac))
    return best.iloc[:n]


def ledger(f):
    return {"rows": len(f), "fixtures": int(f.match_id.nunique()),
            "unbeaten": float(f.y_unb.mean()) if len(f) else None, "units": float(f.unit.sum()),
            "water_pnl": float(f["_pnl"].sum()), "roi": float(f["_pnl"].mean()) if len(f) else None}


def ranking(f):
    return {"all": ledger(f), "top25": ledger(picks(f)), "rank_ic_unb": rank_ic(f.raw_score, f.y_unb),
            "rank_ic_unit": rank_ic(f.raw_score, f.unit)}


def standardized_scores(f, target, *, offline=False):
    """固定当前窗尺度：整窗结束且全部样本在严格截点前成熟才入历史。"""
    raw = f.raw_score.to_numpy(dtype=float)
    if target in ("UNB", "WIN", "5STATE"):
        p = np.clip(raw, 1e-6, 1 - 1e-6)
        raw = np.log(p / (1 - p))
    work = f.assign(_input=raw)
    grouped = work.groupby(["window_id", *GROUP], observed=True, sort=False)["_input"]
    if offline:
        return ((work._input - grouped.transform("mean")) /
                grouped.transform("std", ddof=0).clip(lower=1e-6)), []
    result = pd.Series(np.nan, index=f.index, dtype=np.float64)
    quiet, history = [], []
    for k, cur in work.groupby("window_id", sort=True, observed=True):
        start = pd.Timestamp(k.split("_")[-1] + "-01", tz="UTC")
        cutoff = min(start, cur.decision_at.min())
        if "window_cutoff_utc" in cur and not _utc(cur.window_cutoff_utc).eq(cutoff).all():
            raise ValueError("window_cutoff_utc disagrees with earliest decision")
        # 只按已结束的「整窗」纳入；相邻月若有晚场/迟报，不偷取该窗的一部分。
        available = [stats for end, ready, stats in history if end <= cutoff and ready < cutoff]
        if available:
            s = pd.concat(available)
            g = s.groupby(level=list(range(len(GROUP))), observed=True)
            count = g["n"].sum()
            mean = (s["n"] * s["mu"]).groupby(level=list(range(len(GROUP)))).sum() / count
            # 组内 M2 + 组间 M2，比 E[x²]-E[x]² 在大刻度时稳定。
            var = ((s["m2"] + s.n * (s.mu - mean.reindex(s.index).to_numpy())**2)
                   .groupby(level=list(range(len(GROUP)))).sum() / count)
            scale = pd.DataFrame({"mu": mean, "sd": np.sqrt(var).clip(lower=1e-6)})
            fitted = cur[GROUP].join(scale, on=GROUP)
            result.loc[cur.index] = (cur._input - fitted.mu) / fitted.sd
        else:
            quiet.append(str(k))
        groups = cur.groupby(GROUP, observed=True)["_input"]
        stats = groups.agg(n="size", mu="mean", var=lambda x: x.var(ddof=0))
        stats["m2"] = stats.n * stats["var"]
        history.append((start + pd.offsets.MonthBegin(1), cur.ready_at.max(), stats))
    return result, quiet


def policy(f, lane, target, watch, *, offline=False):
    needed = [*GROUP, "season_round", "market_name", "price_origin", "pool_tag", "is_star"]
    if not offline:
        needed.append("ready_at")
    missing = [c for c in needed if c not in f or f[c].isna().any()]
    if missing:
        return blocked("缺少 " + ",".join(missing))
    if f.market_name.astype(str).str.strip().eq("").any() or f.market_name.isin(frozen.ALL20).any():
        return blocked("冻结名单需要原始显示玩法名 market_name")
    scores, warmup = standardized_scores(f, target, offline=offline)
    # 未知组使同场竞争空间不完整，整场不计入，不把稀疏历史当 0。
    usable = scores.notna().groupby(f.match_id).transform("all")
    work = f.loc[usable].copy()
    work["score"] = scores.loc[usable]
    work["round_no"] = pd.to_numeric(work.season_round, errors="raise")
    work["market"] = work["market_name"]
    result = {"status": "DIAGNOSTIC_ONLY" if offline else "OK",
              "bridge": ("logit" if target in ("WIN", "UNB", "5STATE") else "raw_regression") + "_group_zscore",
              "warmup_windows": warmup, "excluded_rows": int((~usable).sum()), "usable_rows": len(work)}
    if work.empty:
        result.update(blocked("无先前完整成熟窗口或可用分组"))
        return result
    cls, apply_policy = ((Big5EarlyPolicy, run_big5_early_policy) if lane == "big5_early"
                         else (Big5LivePolicy, run_big5_live_policy))
    cfg = cls(watchlist_markets=watch)
    # 在同一决策时点内做 zpen。用 (时点, mcat) 当临时分组键与逐时点调用完全等价；
    # 下游恢复真实 mcat、传 score_policy，冻结代码不会重复扣罚。
    batched = work.assign(mcat=list(zip(work.decision_at, work.mcat)))
    work["score_policy"] = apply_zpen(batched, "score", cfg.zpen_gamma)["score"]
    stages = apply_policy(work, score_col="score_policy", config=cfg)
    eligible = stages["eligible"]
    result.update(official=ledger(stages["official"]), eligible=ledger(eligible),
                  equal_coverage_top15=ledger(picks(eligible, "score_policy", .15)))
    return result


def summarize(f, lane, target, watch):
    out = {"target_type": target, "native": native_metrics(f, target), **ranking(f)}
    splits = {}
    for dim in SLICES:
        if dim not in f or f[dim].isna().any():
            splits[dim] = blocked(f"缺少 {dim}，不从其他字段猜测")
        else:
            splits[dim] = {str(v): ranking(g) for v, g in f.groupby(dim, observed=True, sort=True)}
    chosen = [picks(f, col) for col in SEEDS]
    topkeys = [set(t[KEY].itertuples(index=False, name=None)) for t in chosen]
    out["by"] = splits
    out["seed_consistency"] = {"rank_correlation": rank_ic(f[SEEDS[0]], f[SEEDS[1]]),
                               "mean_std": float(f.seed_std.mean()),
                               "top25_key_overlap": len(topkeys[0] & topkeys[1]) / len(topkeys[0]),
                               "top25_by_seed": {str(s): ledger(c) for s, c in zip((42, 2024), chosen)}}
    out["causal_policy"] = policy(f, lane, target, watch)
    out["offline_zscore_diag_DIAGNOSTIC_ONLY"] = policy(f, lane, target, watch, offline=True)
    return out


def _aligned(a, b):
    a, b = (x.set_index(["window_id", *KEY]).sort_index() for x in (a, b))
    if not a.index.equals(b.index):
        raise ValueError("不同窗口/候选分母：拒绝用交集比较")
    for col in ["sales_day", "season", "kickoff_utc", "unit", "hk_odds", "y_unb", *SLICES, *GROUP]:
        if col in a and col in b and not a[col].eq(b[col]).all():
            raise ValueError(f"同键 {col} 不同")
    return a.reset_index(), b.reset_index()


def paired(f, ref, target):
    """跨目标也有定义：同一机会空间内，按场比较 Top25 策略的贡献，而非比较不同标签的 LL。"""
    a, b = _aligned(ref, f)
    output = {}
    day = a.drop_duplicates("match_id").set_index("match_id").sales_day
    ta, tb = (picks(x).set_index("match_id") for x in (a, b))
    for val, metric in [("unit", "units"), ("_pnl", "water_pnl"), ("y_unb", "unbeaten_picks")]:
        # 同场只记一次；没被策略选中是 0 贡献，绝不当作输票或改写实际标签。
        output["top25_" + metric + "_per_common_fixture"] = paired_block_bootstrap(
            day, ta[val].reindex(day.index, fill_value=0), tb[val].reindex(day.index, fill_value=0),
            n_resamples=2000, seed=42)
    if target in ("UNB", "5STATE"):
        y = a.y_unb.to_numpy(dtype=float)
        loss_a, loss_b = (binary_log_loss_rows(x.prob_unb.to_numpy(dtype=float), y) for x in (a, b))
        output["unb_log_loss"] = paired_block_bootstrap(a.sales_day, loss_a, loss_b, n_resamples=2000, seed=42)
        output["unb_brier"] = paired_block_bootstrap(a.sales_day, (a.prob_unb-y)**2,
                                                   (b.prob_unb-y)**2, n_resamples=2000, seed=42)
    return {"status": "OK", "n_fixture": len(day), "n_candidate": len(a), "delta_candidate_minus_C1": output}


def hydrate(oof, data_dir, lane, identity, cfg):
    """仅补缺列，旧六格 C1 的中文 market 显示名不能由规范 key 猜测。"""
    need = [c for c in META if c not in oof]
    if not need or data_dir is None:
        return oof
    path = data_dir / cfg["tracks"][lane]["data_file"]
    if frozen.file_sha(path) != identity["data_sha256"]:
        raise ValueError("冻结数据指纹与 OOF 不符")
    import pyarrow.parquet as pq
    names = set(pq.ParquetFile(path).schema_arrow.names)
    fields = set(META) | {"match_id", "market", "market_key", "side_tag", "line", "opening_covered"}
    raw = pd.read_parquet(path, columns=sorted((fields - {"market_name"}) & names))
    if lane == "big5_early":
        raw = raw.loc[raw.opening_covered.eq(True)]
    raw = raw.rename(columns={"market": "market_name", "market_key": "market", "side_tag": "side"})
    if raw.match_id.dtype != np.dtype("int64") or raw[KEY].isna().any().any() or raw.duplicated(KEY).any():
        raise ValueError("冻结元数据键无效/重复")
    merged = oof.merge(raw, on=KEY, how="left", indicator=True, validate="one_to_one", suffixes=("", "_pack"))
    if not merged["_merge"].eq("both").all():
        raise ValueError("冻结元数据缺少完全相同的候选键")
    for c in set(oof) & set(raw) - set(KEY):
        left, right = merged[c], merged[c + "_pack"]
        if c in ("kickoff_utc", "label_available_at"):
            left, right = _utc(left), _utc(right)
        if not left.eq(right).all():
            raise ValueError(f"同键冻结证据冲突: {c}")
    return merged[[*oof, *(c for c in need if c in raw)]]


def _scope(identity):
    return {k: identity.get(k) for k in ("track", "data_sha256", "config_sha256", "windows", "seeds",
                                          "maturity_evidence", "clock", "verify_sha256")}


def load_cell(path, lane, exp, cfg, data_dir):
    r = read_json(path)
    ident = r["identity"]
    if r.get("status", "DONE") not in ("DONE", "SKIPPED_REUSE"):
        raise ValueError(r.get("error") or r["status"])
    if ident["track"] != lane or ident["seeds"] != [42, 2024] or not ident.get("data_sha256"):
        raise ValueError("回执身份不符")
    if ident["config_sha256"] != frozen.semantic(cfg):
        raise ValueError("不是冻结的 v1 配置")
    if ident.get("verify_sha256", True) and ident["data_sha256"] != cfg["tracks"][lane]["data_sha256"]:
        raise ValueError("与已验证的冻结底表指纹不同")
    if exp == "C1" and (ident.get("cell", "C1") != "C1"
                        or ident.get("model", "lightgbm") != "lightgbm"
                        or ident.get("features", "Full") != "Full"):
        raise ValueError("C1 只能是冻结的 LightGBM Full")
    target = r.get("target_type", ident.get("target_type", "UNB" if exp == "C1" else None))
    expected_target = {"T01_WIN": "WIN", "T02_UNIT": "UNIT", "T03_5STATE": "5STATE", "T04_WATER": "WATER"}.get(exp, "UNB")
    if target != expected_target or ident.get("target_type", target) != target:
        raise ValueError("实验与回执目标语义冲突")
    pq = path.with_name(path.name.removesuffix(".receipt.json") + ".parquet")
    if r["oof_sha256"] != frozen.file_sha(pq):
        raise ValueError("OOF SHA256 与回执不一致")
    f = normalize(hydrate(pd.read_parquet(pq), data_dir, lane, ident, cfg), lane, target)
    windows = sorted(f.window_id.unique())
    if windows != ident["windows"]:
        raise ValueError("OOF 窗口清单不匹配")
    smoke = ident.get("smoke_windows", 0)
    if len(windows) != (smoke or cfg["windowing"]["dev_window_count"]):
        raise ValueError("正式/冒烟窗口数不匹配")
    return f, ident, target


def evaluate(dirs, *, data_dir=None, active=ACTIVE, config=CONFIG):
    cfg, watch = frozen.load_config(config), read_json(active)["watchlist_only_markets"]
    if not isinstance(watch, list) or not watch or not all(isinstance(x, str) and x.strip() for x in watch):
        raise ValueError("现役观察名单缺失")
    paths, statuses, unfinished = {}, {}, []
    for folder in dict.fromkeys(Path(d).resolve() for d in dirs):
        if not folder.is_dir():
            raise ValueError(f"输入目录不存在: {folder}")
        for p in sorted(folder.glob("batch_summary_*.json")):
            summary = read_json(p)
            remaining = summary.get("total", len(summary["experiments"])) - len(summary["experiments"])
            if remaining > 0:
                unfinished.append({"summary": p.name, "remaining": remaining})
            for name, row in summary["experiments"].items():
                k = (row["track"], row["exp_id"])
                if name != "_".join(k) or k[0] not in LANES:
                    raise ValueError("summary 实验身份错误")
                if k in statuses and statuses[k].get("status") != row.get("status"):
                    if not {statuses[k].get("status"), row.get("status")} <= {"DONE", "SKIPPED_REUSE"}:
                        raise ValueError(f"相互冲突的状态回执: {name}")
                statuses[k] = row
        for p in sorted(folder.glob("*.receipt.json")):
            ident = read_json(p)["identity"]
            exp = ident.get("exp_id", ident.get("cell"))
            lane = ident.get("track")
            if lane not in LANES or not exp or ("exp_id" not in ident and exp != "C1"):
                continue  # 六格其他五格不是本轮实验。
            paths.setdefault((lane, exp), []).append(p)
    keys = sorted(paths.keys() | statuses.keys(), key=lambda k: (k[0], k[1] != "C1", k[1]))
    if not keys:
        raise ValueError("未找到 C1 或夜间实验")
    tracks = {lane: {} for lane in LANES}
    refs, total_sec, timed = {}, 0., 0
    total_items = len(keys)
    eval_start = time.perf_counter()
    print(f"[0/{total_items}] 开始评价 {total_items} 项实验", flush=True)
    for idx, (lane, exp) in enumerate(keys, 1):
        item_start = time.perf_counter()
        k = (lane, exp)
        status = statuses.get(k, {})
        try:
            if status.get("status", "DONE") not in ("DONE", "SKIPPED_REUSE"):
                raise ValueError(status.get("error") or status["status"])
            if not paths.get(k):
                raise ValueError("缺实验回执/OOF")
            selected_path = paths[k][0]
            first, ident, target = load_cell(selected_path, lane, exp, cfg, data_dir)
            for dup in paths[k][1:]:
                other, oid, ot = load_cell(dup, lane, exp, cfg, data_dir)
                if _scope(ident) != _scope(oid) or target != ot:
                    raise ValueError("多目录同名实验身份冲突")
                a, b = _aligned(first, other)
                common = [c for c in dict.fromkeys(["raw_score", *SEEDS, *MASS, *META, "ready_at"]) if c in a and c in b]
                if not a[common].eq(b[common]).all().all():
                    raise ValueError("同名实验逐键分数/元数据不一致")
                if len(other.columns) > len(first.columns):
                    first, ident, selected_path = other, oid, dup
            metrics = summarize(first, lane, target, frozenset(watch))
            metrics["window_count"] = len(ident["windows"])
            metrics["input_identity"] = {**_scope(ident), "smoke_windows": ident.get("smoke_windows", 0),
                                         "oof_sha256": read_json(selected_path)["oof_sha256"]}
            if exp == "C1":
                refs[lane] = (first, ident)
            elif lane not in refs or _scope(ident) != _scope(refs[lane][1]):
                metrics["paired_vs_C1"] = blocked("缺同轨、同输入指纹和同窗 C1")
            else:
                try:
                    metrics["paired_vs_C1"] = paired(first, refs[lane][0], target)
                except ValueError as exc:
                    metrics["paired_vs_C1"] = blocked(exc)
            row = {"status": "DONE", **metrics}
        except (ValueError, KeyError, TypeError, OSError) as exc:
            row = {"status": "FAILED", "error": str(exc)}
        elapsed = status.get("elapsed_sec")
        if elapsed is None and paths.get(k):
            elapsed = read_json(paths[k][0]).get("elapsed_sec")
        row["elapsed_sec"] = elapsed
        if elapsed is not None:
            total_sec += float(elapsed)
            timed += 1
        tracks[lane][exp] = row
        step_sec = time.perf_counter() - item_start
        elapsed_wall = time.perf_counter() - eval_start
        eta_sec = (elapsed_wall / idx) * (total_items - idx)
        print(
            f"[{idx}/{total_items}] {lane} {exp} {row['status']} | 本步 {step_sec:.1f}s | 预计剩余 {eta_sec:.1f}s",
            flush=True,
        )
    failures = sum(row["status"] == "FAILED" for cells in tracks.values() for row in cells.values())
    return {"scope": BOUNDARY, "active_watchlist_sha256": frozen.file_sha(active),
            "incomplete_summaries": unfinished, "experiments": len(keys), "completed": len(keys)-failures,
            "failed": failures, "elapsed_task_seconds": total_sec, "experiments_with_timing": timed,
            "tracks": tracks}


def markdown(report):
    fmt = lambda v: "—" if v is None else f"{v:.4g}"
    lines = ["# M3 夜间研究看板", report["scope"],
             f"实验 {report['experiments']}；完成 {report['completed']}；失败 {report['failed']}；"
             f"任务累计耗时 {report['elapsed_task_seconds']:.1f}s（有计时 {report['experiments_with_timing']} 项，非并行墙钟）。",
             "Top25 按每场最高分再取全池前四分之一；ROI 为一注一单位下的净收益率。"
             "真实 observed 与理论 model_derived 各自记账。"]
    if report["incomplete_summaries"]:
        lines.append("未收齐的运行清单（不计入已完成）：" + str(report["incomplete_summaries"]))
    for lane, cells in report["tracks"].items():
        lines += [f"\n## {lane}", "| 实验 | 状态 | 原生指标 | Rank IC (不败/纯单位) | Top25 不败 / 纯单位 / 实水 | "
                  "因果选单 / 等覆盖Top15 | 整月标尺 DIAGNOSTIC_ONLY | 双种子Top25重合 | 对C1每场实水差95% CI |",
                  "|---|---|---|---|---|---|---|---|---|"]
        details = []
        for name, row in cells.items():
            if row["status"] != "DONE":
                lines.append(f"| {name} | FAILED: {row['error']} | | | | | | | |")
                continue
            causal = row["causal_policy"]
            ci = row.get("paired_vs_C1", {})
            delta = ci.get("delta_candidate_minus_C1", {}).get("top25_water_pnl_per_common_fixture", {})
            ci_text = (f"[{fmt(delta['ci_low'])}, {fmt(delta['ci_high'])}]" if delta
                       else ci.get("reason", "基准"))
            top = row["top25"]
            d = row["offline_zscore_diag_DIAGNOSTIC_ONLY"]
            lines.append(f"| {name} | DONE ({row['window_count']} 窗) | "
                         + ", ".join(f"{k}={fmt(v)}" for k,v in row["native"].items())
                         + f" | {fmt(row['rank_ic_unb'])}/{fmt(row['rank_ic_unit'])} | "
                         + "/".join(fmt(top[k]) for k in ("unbeaten", "units", "water_pnl"))
                         + " | " + (f"{causal['official']['rows']} / {causal['equal_coverage_top15']['rows']}"
                                    if "official" in causal else "BLOCKED: " + causal["reason"])
                         + " | " + (str(d["official"]["rows"]) if "official" in d else "BLOCKED: "+d["reason"])
                         + f" | {fmt(row['seed_consistency']['top25_key_overlap'])} | {ci_text} |")
            for dim, groups in row["by"].items():
                if groups.get("status") == "BLOCKED":
                    details.append(f"| {name} | {dim} | BLOCKED | {groups['reason']} | | | | |")
                else:
                    for v, group in groups.items():
                        all_, t = group["all"], group["top25"]
                        details.append(f"| {name} | {dim} | {v} | {all_['rows']} | {fmt(all_['water_pnl'])} | "
                                       f"{fmt(all_['roi'])} | {t['rows']} | {fmt(t['unbeaten'])} / "
                                       f"{fmt(t['units'])} / {fmt(t['water_pnl'])} / {fmt(t['roi'])} |")
        if details:
            lines += ["", "| 实验 | 切面 | 值 | 全池行数 | 实水 | ROI | Top25数 | Top25 不败/纯单位/实水/ROI |",
                      "|---|---|---|---:|---:|---:|---:|---|", *details]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c1-dir", type=Path)
    parser.add_argument("--batch-dirs", "--batch-dir", type=Path, nargs="+", action="extend", required=True)
    parser.add_argument("--data-dir", type=Path, help="旧六格缺列时可选；必须是同身份冻结脱敏包")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--active", type=Path, default=ACTIVE)
    args = parser.parse_args(argv)
    report = evaluate([*([args.c1_dir] if args.c1_dir else []), *args.batch_dirs],
                      data_dir=args.data_dir, active=args.active)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "m3_batch_eval.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8-sig")
    (args.out_dir / "m3_batch_board.md").write_text(markdown(report), encoding="utf-8-sig")
    print(f"实验 {report['experiments']}，完成 {report['completed']}，失败 {report['failed']}", flush=True)
    return 1 if report["failed"] or report["incomplete_summaries"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

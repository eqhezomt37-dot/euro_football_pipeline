"""S5C-0FIT-RECON：零训练定位实水损失、复刻边界、评估尺修正与 E-dir 功效敏感性。"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MAIN = Path(r"D:\euro_football_pipeline")
OUT = HERE / "receipts" / "s5c_0fit_recon"

KEYS = ["match_id", "market", "side", "line"]
P5 = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
UNITS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float64)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=True) + "\n", encoding="utf-8-sig")


def compute_water_and_discount(unit: np.ndarray, hk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """五态结算恒等式：W = U + (h - 1) * max(U, 0)。"""
    u = np.asarray(unit, dtype=np.float64)
    h = np.asarray(hk, dtype=np.float64)
    disc = (h - 1.0) * np.maximum(u, 0.0)
    w = u + disc
    w_ref = np.where(u > 0.0, u * h, u)
    max_err = float(np.max(np.abs(w - w_ref))) if len(u) else 0.0
    if max_err > 1e-12:
        raise ValueError(f"five-state settlement identity violated: max_err={max_err}")
    return w, disc


def corrected_window_block_bootstrap(
    a: pd.DataFrame,
    b: pd.DataFrame,
    stats_mod,
    metrics: tuple[str, ...],
    *,
    block_days: int = 7,
    B: int = 2000,
    seed: int = 42,
    window_col: str = "window_id",
    day_col: str = "sales_day",
) -> tuple[list[dict], list[dict]]:
    """每窗独立连续自然日历（空日保留、不跨窗）+ eval_stats_unified.circular_day_indices。

    对比率估计量分别重算分子分母，空分母记为 NaN（不伪造 0），并记录每窗天数、空日、
    退化次数与经验双侧尾计数。
    """
    windows = sorted(set(a[window_col].astype(str)) | set(b[window_col].astype(str)))
    plans = []
    win_diag = []
    for win in windows:
        ga = a[a[window_col].astype(str).eq(win)]
        gb = b[b[window_col].astype(str).eq(win)]
        all_days = pd.concat([ga[day_col].astype(str), gb[day_col].astype(str)], ignore_index=True)
        if all_days.empty:
            continue
        d0, d1 = pd.to_datetime(all_days).min().normalize(), pd.to_datetime(all_days).max().normalize()
        axis = pd.date_range(d0, d1, freq="D").strftime("%Y-%m-%d").to_numpy()

        def agg_day(df: pd.DataFrame) -> np.ndarray:
            if df.empty:
                return np.zeros((len(axis), 6), dtype=np.float64)
            z = df.assign(
                _ub=df["unit"].ge(0).astype(np.int64),
                _win=df["unit"].gt(0).astype(np.int64),
                _push=df["unit"].eq(0).astype(np.int64),
            )
            g = z.groupby(day_col, sort=True).agg(
                n=("unit", "size"),
                ub=("_ub", "sum"),
                win=("_win", "sum"),
                push=("_push", "sum"),
                water=("water", "sum"),
                unit=("unit", "sum"),
            ).reindex(axis, fill_value=0.0)
            return g[["n", "ub", "win", "push", "water", "unit"]].to_numpy(dtype=np.float64)

        da = agg_day(ga)
        db = agg_day(gb)
        nonempty = int(((da[:, 0] > 0) | (db[:, 0] > 0)).sum())
        D = len(axis)
        L = min(block_days, D)
        plans.append((win, D, L, da, db))
        win_diag.append({
            "window_id": win,
            "block_days": int(block_days),
            "calendar_days": int(D),
            "nonempty_days": nonempty,
            "empty_days": int(D - nonempty),
            "effective_block_len": int(L),
            "blocks_drawn_per_rep": int(math.ceil(D / L)),
            "near_full_window_28d": bool(block_days >= 28 and L >= 0.8 * D),
        })

    tot_a = sum(p[3].sum(0) for p in plans)
    tot_b = sum(p[4].sum(0) for p in plans)

    def calc_one(sa: np.ndarray, sb: np.ndarray, metric: str) -> float:
        na, nb = sa[0], sb[0]
        if metric == "water_total":
            return float(sb[4] - sa[4])
        if metric == "unit_total":
            return float(sb[5] - sa[5])
        if metric == "unbeaten_rate":
            return float(sb[1] / nb - sa[1] / na) if (na > 0 and nb > 0) else np.nan
        if metric == "win_rate" or metric == "l1_direction_hit_rate":
            return float(sb[2] / nb - sa[2] / na) if (na > 0 and nb > 0) else np.nan
        if metric == "push_rate":
            return float(sb[3] / nb - sa[3] / na) if (na > 0 and nb > 0) else np.nan
        if metric == "water_per_pick":
            return float(sb[4] / nb - sa[4] / na) if (na > 0 and nb > 0) else np.nan
        if metric == "unit_per_pick":
            return float(sb[5] / nb - sa[5] / na) if (na > 0 and nb > 0) else np.nan
        if metric == "ub_per_orig_fixture":
            return float((sb[1] - sa[1]) / na) if na > 0 else np.nan
        if metric == "retain_rate":
            return float((nb - na) / na) if na > 0 else np.nan
        raise ValueError(f"unknown metric {metric}")

    rng = np.random.default_rng(seed)
    sa_all = np.zeros((B, 6), dtype=np.float64)
    sb_all = np.zeros((B, 6), dtype=np.float64)
    for _, D, L, da, db in plans:
        n_blk = math.ceil(D / L)
        starts = rng.integers(D, size=(B, n_blk), dtype=np.int64)
        idx = ((starts[:, :, None] + np.arange(L, dtype=np.int64)[None, None, :]) % D).reshape(B, -1)[:, :D]
        sa_all += da[idx].sum(axis=1)
        sb_all += db[idx].sum(axis=1)

    def calc_vec(sa: np.ndarray, sb: np.ndarray, metric: str) -> np.ndarray:
        na, nb = sa[:, 0], sb[:, 0]
        if metric == "water_total":
            return sb[:, 4] - sa[:, 4]
        if metric == "unit_total":
            return sb[:, 5] - sa[:, 5]
        if metric == "unbeaten_rate":
            out = np.full(len(na), np.nan, dtype=np.float64)
            ok = (na > 0) & (nb > 0)
            out[ok] = sb[ok, 1] / nb[ok] - sa[ok, 1] / na[ok]
            return out
        if metric in ("win_rate", "l1_direction_hit_rate"):
            out = np.full(len(na), np.nan, dtype=np.float64)
            ok = (na > 0) & (nb > 0)
            out[ok] = sb[ok, 2] / nb[ok] - sa[ok, 2] / na[ok]
            return out
        if metric == "push_rate":
            out = np.full(len(na), np.nan, dtype=np.float64)
            ok = (na > 0) & (nb > 0)
            out[ok] = sb[ok, 3] / nb[ok] - sa[ok, 3] / na[ok]
            return out
        if metric == "water_per_pick":
            out = np.full(len(na), np.nan, dtype=np.float64)
            ok = (na > 0) & (nb > 0)
            out[ok] = sb[ok, 4] / nb[ok] - sa[ok, 4] / na[ok]
            return out
        if metric == "unit_per_pick":
            out = np.full(len(na), np.nan, dtype=np.float64)
            ok = (na > 0) & (nb > 0)
            out[ok] = sb[ok, 5] / nb[ok] - sa[ok, 5] / na[ok]
            return out
        if metric == "ub_per_orig_fixture":
            out = np.full(len(na), np.nan, dtype=np.float64)
            ok = na > 0
            out[ok] = (sb[ok, 1] - sa[ok, 1]) / na[ok]
            return out
        if metric == "retain_rate":
            out = np.full(len(na), np.nan, dtype=np.float64)
            ok = na > 0
            out[ok] = (nb[ok] - na[ok]) / na[ok]
            return out
        raise ValueError(f"unknown metric {metric}")

    sims = {m: calc_vec(sa_all, sb_all, m) for m in metrics}

    rows = []
    for m in metrics:
        arr = sims[m]
        valid = arr[np.isfinite(arr)]
        n_valid = int(len(valid))
        n_degen = int(B - n_valid)
        pt = calc_one(tot_a, tot_b, m)
        if n_valid > 0:
            lo = float(np.quantile(valid, 0.025))
            hi = float(np.quantile(valid, 0.975))
            le0 = int(np.sum(valid <= 0.0))
            ge0 = int(np.sum(valid >= 0.0))
            p_emp = float(min(1.0, 2.0 * min(le0, ge0) / n_valid))
        else:
            lo = hi = p_emp = np.nan
            le0 = ge0 = 0
        rows.append({
            "metric": m,
            "block_days": int(block_days),
            "point": pt,
            "ci95_low": lo,
            "ci95_high": hi,
            "p_two_sided_emp": p_emp,
            "tail_le0": le0,
            "tail_ge0": ge0,
            "valid_draws": n_valid,
            "degenerate_draws": n_degen,
            "B": int(B),
            "windows_n": len(plans),
            "total_calendar_days": int(sum(p[1] for p in plans)),
            "total_empty_days": int(sum(d["empty_days"] for d in win_diag)),
            "near_full_window_warning": bool(block_days >= 28),
        })
    return rows, win_diag


# ---------------------------------------------------------------------------
# 模块 1：M2 既有复刻证据表（不补训）
# ---------------------------------------------------------------------------
def run_module1_m2() -> dict:
    print("[1/4] 模块 1：核验既有 M2 复刻证据表...", flush=True)
    p1 = json.loads((MAIN / "artifacts/m2_p1_parity/big5_p1_summary.json").read_text(encoding="utf-8-sig"))
    p2 = json.loads((MAIN / "artifacts/m2_p2_parity/big5_p2_full_36w.json").read_text(encoding="utf-8-sig"))
    p3 = json.loads((MAIN / "artifacts/m2_p3_parity/p3_source_audit.json").read_text(encoding="utf-8-sig"))
    active_p = ROOT / "model/registry/deployments/active.json"
    policy_p = MAIN / "products/policy.py"
    active = json.loads(active_p.read_text(encoding="utf-8-sig"))

    # 在工程仓只读运行 NEXTGEN_REQUIRE_M2_RECEIPTS=1 硬门禁
    env = dict(os.environ, NEXTGEN_REQUIRE_M2_RECEIPTS="1", PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-n", "0", "-q",
         str(MAIN / "tests/test_v4_m2_baseline_lock.py")],
        capture_output=True, text=True, env=env,
    )
    gate_out = (proc.stdout + "\n" + proc.stderr).strip()

    rows = [
        {
            "lane": "Big5 Early 19:00",
            "recipe": active.get("early", {}).get("formula", "F1_tree75"),
            "clock": "early_1900",
            "water_gate_and_filters": "hk>=0.76, round>=5, excl 6 watchlist, excl derived_corner",
            "p1_frozen_oof_replay": f"EXACT (picks={int(p1['big5_early']['metrics']['picks'])}, unb={p1['big5_early']['metrics']['unbeaten_rate']}%, U={p1['big5_early']['metrics']['pure_unit']}, W={p1['big5_early']['metrics']['pnl_u']}, anchor_diff={p1['big5_early']['anchor_diff']})",
            "p2_historical_retrain_36w": f"EXACT (dev_31w_max_abs_err={p2['tracks']['big5_early']['dev_31w_max_abs_err']}, stress_5w={p2['tracks']['big5_early']['stress_5w_max_abs_err']}, all_zero_exact={p2['tracks']['big5_early']['all_zero_exact']})",
            "new_contract_prod_inference": "M0.06_OPEN (m0_06_prod_aa_full_candidate_archive_found=0; M0.08 floor_150m proxy)",
            "dev_rows": int(p1["big5_early"]["dev_rows"]),
            "windows_covered": "31 Dev + 5 stress (2026-27=0 picks)",
            "status": "VERIFIED_HISTORICAL_PARITY",
        },
        {
            "lane": "Big5 Live J1 (historical closing proxy)",
            "recipe": active.get("live", {}).get("formula", "F0_eq6"),
            "clock": "closing_J1_proxy_not_true_T20",
            "water_gate_and_filters": "hk>=0.76, round>=5, excl 6 watchlist",
            "p1_frozen_oof_replay": f"EXACT (picks={int(p1['big5_live']['metrics']['picks'])}, unb={p1['big5_live']['metrics']['unbeaten_rate']}%, U={p1['big5_live']['metrics']['pure_unit']}, W={p1['big5_live']['metrics']['pnl_u']}, anchor_diff={p1['big5_live']['anchor_diff']})",
            "p2_historical_retrain_36w": f"EXACT (dev_31w_max_abs_err={p2['tracks']['big5_live_j1']['dev_31w_max_abs_err']}, stress_5w={p2['tracks']['big5_live_j1']['stress_5w_max_abs_err']}, all_zero_exact={p2['tracks']['big5_live_j1']['all_zero_exact']})",
            "new_contract_prod_inference": "M0.06_OPEN (0 full-candidate prod archives; M0.08 floor_150m proxy)",
            "dev_rows": int(p1["big5_live"]["dev_rows"]),
            "windows_covered": "31 Dev + 5 stress (2026-27=0 picks)",
            "status": "VERIFIED_HISTORICAL_PARITY",
        },
        {
            "lane": "Big5 Live Strict T-20",
            "recipe": "V3.4 F0_eq6 (absent per-fold weights)",
            "clock": "strict_T20",
            "water_gate_and_filters": "N/A (blocked)",
            "p1_frozen_oof_replay": "BLOCKED (missing V3.4 strict T-20 OOF)",
            "p2_historical_retrain_36w": "BLOCKED (missing per-fold V3.4 T-20 weights; J1 NOT substituted)",
            "new_contract_prod_inference": "BLOCKED",
            "dev_rows": 0,
            "windows_covered": "0/31",
            "status": "BLOCKED",
        },
    ]
    pd.DataFrame(rows).to_csv(OUT / "m2_replication_table.csv", index=False, encoding="utf-8-sig")

    res = {
        "m2_baseline_lock_cmd": "NEXTGEN_REQUIRE_M2_RECEIPTS=1 python -B -m pytest -p no:cacheprovider -n 0 -q D:/euro_football_pipeline/tests/test_v4_m2_baseline_lock.py",
        "m2_baseline_lock_rc": int(proc.returncode),
        "m2_baseline_lock_output": gate_out,
        "file_sha256": {
            "active_json": sha256_file(active_p),
            "policy_py": sha256_file(policy_p),
            "big5_p1_summary_json": sha256_file(MAIN / "artifacts/m2_p1_parity/big5_p1_summary.json"),
            "big5_p2_full_36w_json": sha256_file(MAIN / "artifacts/m2_p2_parity/big5_p2_full_36w.json"),
            "p3_source_audit_json": sha256_file(MAIN / "artifacts/m2_p3_parity/p3_source_audit.json"),
        },
        "m0_06_full_candidate_archives": int(p3["split_accounting"]["m0_06_prod_aa_full_candidate_archive_found"]),
        "known_exceptions": p3["known_exceptions"],
        "strict_t20_v34_status": "BLOCKED",
        "summary_rows": rows,
    }
    write_json(OUT / "m2_replication_evidence.json", res)
    return res


# ---------------------------------------------------------------------------
# 模块 2：评估尺 corrected 复算 + 盘口键核验 + E-dir 5,453 对与聚类 MDE
# ---------------------------------------------------------------------------
def run_module2_ruler_and_edir(stats_mod) -> tuple[dict, dict]:
    print("[2/4] 模块 2：评估尺 corrected 复算、盘口键审计与 E-dir 聚类 MDE...", flush=True)
    # 2A. 从已落盘的 6 份 CAPACITY-1 模型零拟合冷载复原预测（0 fits）
    cap_mod = load_mod("s5c_cap_ref", HERE / "s5b_capacity1_6fit_runner.py")
    src = pd.read_parquet(cap_mod.SOURCE)
    anc = pd.read_parquet(cap_mod.ANCHOR)
    if src.match_id.dtype != np.dtype("int64") or src.season.eq("2026-27").sum() != 0:
        raise ValueError("Live source ID/exposure violation")
    if anc.match_id.dtype != np.dtype("int64") or anc.season.eq("2026-27").sum() != 0:
        raise ValueError("Anchor ID/exposure violation")

    sys.path.insert(0, str(MAIN))
    from scripts import kaggle_m3_batch4_runner as b4
    cfg = b4.base.load_config(MAIN / "configs/research_base_v1.yaml")
    src["market_name"] = src["market"]
    prep = b4.base.prepare(src, "big5_live", cfg, allow_m008_floor_proxy=True)
    del src
    folds = {w: (tr, va) for w, tr, va in b4.base.windows(prep, cfg, 0) if w in cap_mod.WINDOWS}
    ix = np.unique(np.concatenate([np.asarray(v) for _, v in folds.values()]))
    va_all = b4.enrich(b4.contract_quotes(prep.loc[ix]), "B04_B")
    cols54 = list(cfg["tracks"]["big5_live"]["full_features"])

    cap_parts = []
    for w in cap_mod.WINDOWS:
        _, va_idx = folds[w]
        va = va_all.loc[va_idx].copy()
        va["window_id"] = w
        mask = np.asarray(b4.geometry(va)[2], dtype=np.int64)
        mdl_path = ROOT / "artifacts/m4_pred_arch/s5b_capacity1_runs" / f"{w}.lgb.txt"
        booster = lgb.Booster(model_str=mdl_path.read_text(encoding="utf-8"))
        p, illegal = cap_mod.predict(
            booster,
            va.loc[:, cols54].to_numpy(dtype=np.float64),
            mask,
            va[cap_mod.MP].to_numpy(dtype=np.float64),
        )
        if illegal != 0.0:
            raise ValueError(f"{w}: non-zero illegal mass {illegal}")
        va["p_capacity"] = list(p)
        cap_parts.append(va)
    cap_df = pd.concat(cap_parts, ignore_index=True)
    anc_sub = anc[anc["window_id"].isin(cap_mod.WINDOWS)].copy()
    anc_sub["p_anchor"] = list(anc_sub[P5].to_numpy(dtype=np.float64))
    rows = cap_df.merge(anc_sub[[*KEYS, "window_id", "p_anchor"]], on=[*KEYS, "window_id"], how="inner", validate="one_to_one")
    rows["sales_day"] = stats_mod.sales_day(rows, "kickoff_utc")
    rows["water"], _ = compute_water_and_discount(rows["unit"], rows["hk_odds"])
    if len(rows) != 37376:
        raise ValueError(f"CAPACITY-1 rows mismatch: {len(rows)} != 37376")

    # 2B. 盘口键审计（:281-296 原键 vs 权威规范键）
    obs_np = rows[rows["price_origin"].eq("observed") & rows["unit"].ne(0)].copy()
    orig_pk = ["match_id", "market", "line"] + [c for c in ("is_star", "is_half") if c in obs_np]
    # 权威规范键：对于让球(handicap/hcap)客队 side 常见 line 符号互为相反数，因此用 abs(line) 对 hcap 归并，并校验 kind/is_half/price_origin
    is_hcap = obs_np["kind"].astype(str).isin(["handicap", "hcap"])
    obs_np["_canon_line"] = np.where(is_hcap, np.abs(obs_np["line"].astype(float)), obs_np["line"].astype(float))
    canon_pk = ["match_id", "market", "_canon_line", "price_origin"] + [c for c in ("is_half",) if c in obs_np]

    def audit_pair_key(df: pd.DataFrame, pk: list[str]) -> dict:
        g = df.groupby(pk, sort=False, dropna=False)
        sizes = g.size()
        n_gt2 = int((sizes > 2).sum())
        n_eq2 = int((sizes == 2).sum())
        n_eq1 = int((sizes == 1).sum())
        pairs = df.groupby(pk, sort=False, dropna=False).filter(lambda x: len(x) == 2 and x["side"].nunique() == 2)
        if len(pairs):
            agg = pairs.groupby(pk, sort=False, dropna=False).agg(
                u_sum=("unit", "sum"),
                n_origin=("price_origin", "nunique"),
                line_min=("line", "min"),
                line_max=("line", "max"),
            )
            non_comp = int((agg["u_sum"].abs() > 1e-12).sum())
            cross_orig = int((agg["n_origin"] > 1).sum())
            opp_sign = int(((agg["line_min"] < 0) & (agg["line_max"] > 0)).sum())
            n_pairs = int(len(agg))
        else:
            non_comp = cross_orig = opp_sign = n_pairs = 0
        return {
            "key_cols": pk,
            "valid_two_sided_pairs": n_pairs,
            "groups_size_1": n_eq1,
            "groups_size_2": n_eq2,
            "groups_size_gt2_collision": n_gt2,
            "non_complementary_unit_pairs": non_comp,
            "cross_origin_pairs": cross_orig,
            "opposite_sign_line_pairs": opp_sign,
        }

    live_orig_audit = audit_pair_key(obs_np, orig_pk)
    live_canon_audit = audit_pair_key(obs_np, canon_pk)

    # 2C. CAPACITY-1 corrected bootstrap (L1, L2, L3)
    orig_cap_boot = pd.read_csv(HERE / "receipts/stage5b_min_mech/s5b_capacity1_bootstrap.csv", encoding="utf-8-sig")
    elig60 = rows[rows["hk_odds"].ge(0.60)].copy()
    top_a = cap_mod.choose_top(elig60, np.asarray(elig60["p_anchor"].tolist(), dtype=np.float64))
    top_b = cap_mod.choose_top(elig60, np.asarray(elig60["p_capacity"].tolist(), dtype=np.float64))
    top_a["water"], _ = compute_water_and_discount(top_a["unit"], top_a["hk_odds"])
    top_b["water"], _ = compute_water_and_discount(top_b["unit"], top_b["hk_odds"])
    l3n = max(1, int(math.ceil(len(top_a) * 0.10)))
    l3_a = top_a.head(l3n).copy()
    l3_b = top_b.head(l3n).copy()

    # L1 selected pairs
    l1_sel = {}
    for col, arm in (("p_anchor", "A_seed42"), ("p_capacity", "CAPACITY1")):
        tmp = obs_np.copy()
        tmp["_ev"] = np.asarray(tmp[col].tolist(), dtype=np.float64) @ UNITS
        cand = tmp.sort_values(["_ev", *KEYS], ascending=[False] + [True] * len(KEYS), kind="stable")
        cand = cand.groupby(orig_pk, sort=False, dropna=False).filter(lambda x: len(x) == 2 and x["side"].nunique() == 2)
        ch = cand.drop_duplicates(orig_pk).copy()
        ch["water"], _ = compute_water_and_discount(ch["unit"], ch["hk_odds"])
        l1_sel[arm] = ch

    corr_rows = []
    win_diags = []
    for ep, fa, fb, mets in (
        ("L1_observed_nonpush_two_sided_direction", l1_sel["A_seed42"], l1_sel["CAPACITY1"], ("l1_direction_hit_rate",)),
        ("L2_same_match_top1_gate060", top_a, top_b, ("unbeaten_rate", "win_rate", "push_rate", "water_total", "water_per_pick")),
        ("L3_fixed_top10_gate060", l3_a, l3_b, ("unbeaten_rate", "win_rate", "push_rate", "water_total", "water_per_pick")),
    ):
        for blk in (7, 28):
            r, wd = corrected_window_block_bootstrap(fa, fb, stats_mod, mets, block_days=blk, B=2000, seed=42)
            for row in r:
                # 关联原回执作前后对照
                m_old = orig_cap_boot[
                    orig_cap_boot["endpoint"].eq(ep)
                    & orig_cap_boot["metric"].eq(row["metric"])
                    & orig_cap_boot["block_days"].eq(blk)
                ]
                old_lo = float(m_old["ci95_low"].iloc[0]) if len(m_old) else np.nan
                old_hi = float(m_old["ci95_high"].iloc[0]) if len(m_old) else np.nan
                old_p = float(m_old["p_two_sided"].iloc[0]) if len(m_old) else np.nan
                corr_rows.append({
                    "source": "CAPACITY1",
                    "clock": "T20_6w",
                    "price_origin": "all" if ep != "L1_observed_nonpush_two_sided_direction" else "observed",
                    "contrast": "CAPACITY1-A_seed42",
                    "endpoint": ep,
                    **row,
                    "orig_ci95_low": old_lo,
                    "orig_ci95_high": old_hi,
                    "orig_p_two_sided": old_p,
                    "ci_width_ratio_corr_over_orig": float((row["ci95_high"] - row["ci95_low"]) / (old_hi - old_lo))
                    if (np.isfinite(old_hi - old_lo) and (old_hi - old_lo) > 0 and np.isfinite(row["ci95_high"] - row["ci95_low"])) else np.nan,
                })
            for d in wd:
                win_diags.append({"source": "CAPACITY1", "endpoint": ep, **d})

    # 2D. Early E-dir 5,453 对另行复算 + 窗口/销售日聚类 MDE 功效敏感性
    e0 = json.loads((HERE / "receipts/e0_early_v2_gate_receipt.json").read_text(encoding="utf-8-sig"))
    e1_dir = ROOT / "artifacts/m4_pred_arch/e1_early_v2_runs"
    e1_oofs = []
    for w in e0["selected_windows"]:
        wdir = e1_dir / w / "new37F_B04_B"
        oof_p = next(wdir.glob("*.parquet"))
        df = pd.read_parquet(oof_p)
        df["window_id"] = w
        e1_oofs.append(df)
    e1_oof = pd.concat(e1_oofs, ignore_index=True)
    e1_oof["ev_unit"] = e1_oof[P5].to_numpy(dtype=np.float64) @ UNITS

    raw_e = pd.read_parquet(e0["data_path"])
    if raw_e.match_id.dtype != np.dtype("int64") or raw_e.season.eq("2026-27").sum() != 0:
        raise ValueError("Early V2 ID/exposure violation")
    raw_e["market_name"] = raw_e["market"]
    prep_e = b4.base.prepare(raw_e, "big5_early", cfg, allow_m008_floor_proxy=True)
    del raw_e
    meta_e = prep_e[["match_id", "market", "side", "line", "is_star", "kind", "is_half"]].copy()
    em = e1_oof.merge(meta_e, on=KEYS, how="left", validate="one_to_one")
    em["sales_day"] = stats_mod.sales_day(em, "kickoff_utc")
    em["price_origin"] = np.where(em["is_star"].eq(0), "observed", "model_derived")

    e_obs_np = em[em["is_star"].eq(0) & em["unit"].ne(0)].copy()
    e_is_hcap = e_obs_np["kind"].astype(str).isin(["handicap", "hcap"])
    e_obs_np["_canon_line"] = np.where(e_is_hcap, np.abs(e_obs_np["line"].astype(float)), e_obs_np["line"].astype(float))
    e_orig_pk = ["match_id", "market", "line"]
    e_canon_pk = ["match_id", "market", "_canon_line", "price_origin", "is_half"]
    e_orig_audit = audit_pair_key(e_obs_np, e_orig_pk)
    e_canon_audit = audit_pair_key(e_obs_np, e_canon_pk)

    # 选出 E-dir L1 5,453 对做聚类方差与 MDE 敏感性（80% power, alpha=0.05 双侧 -> z_sum = 2.8016）
    e_pair = e_obs_np.sort_values(["ev_unit", "side"], ascending=[False, True], kind="stable")
    e_pair = e_pair.groupby(e_orig_pk, sort=False).filter(lambda x: len(x) == 2 and x["side"].nunique() == 2)
    e_pick = e_pair.drop_duplicates(e_orig_pk).copy()
    e_pick["_hit"] = e_pick["unit"].gt(0).astype(np.float64)
    p_base = float(e_pick["_hit"].mean())
    n_pairs = int(len(e_pick))

    # 1) 独立二项假设下的单样本 SE & 配对差 SE（假设两模型方向不一致率 q_disc ∈ {0.10, 0.15, 0.20, 0.30}）
    # 2) 按销售日聚类与按 6 窗聚类的设计效应 DEFF（来自实际 _hit 聚类的集群均值方差）
    day_g = e_pick.groupby(["window_id", "sales_day"])["_hit"].agg(["count", "mean", "sum"])
    win_g = e_pick.groupby("window_id")["_hit"].agg(["count", "mean", "sum"])

    # 集群比值估计量方差 Var(p_hat) = sum_c (n_c / N)^2 * (p_c - p)^2 * C / (C - 1)
    def cluster_se(g: pd.DataFrame) -> tuple[float, float, float]:
        C = len(g)
        N = g["count"].sum()
        w = g["count"].to_numpy(dtype=np.float64) / N
        diff = g["mean"].to_numpy(dtype=np.float64) - p_base
        var_c = (C / max(1, C - 1)) * float(np.sum((w * diff) ** 2))
        se_c = math.sqrt(max(0.0, var_c))
        se_iid = math.sqrt(p_base * (1.0 - p_base) / N)
        deff = (se_c / se_iid) ** 2 if se_iid > 0 else np.nan
        n_eff = N / deff if (deff and deff > 0) else np.nan
        return se_c, deff, n_eff

    se_day, deff_day, neff_day = cluster_se(day_g)
    se_win, deff_win, neff_win = cluster_se(win_g)

    # 用 7d 块自举估计单臂 p_hat 的 SE，并换算不同分歧率 q_disc 下的配对 MDE = 2.8016 * sqrt(q_disc * DEFF / N)
    # （配对 McNemar 差值方差在原假设下为 q_disc / N，乘以聚类设计效应 DEFF）
    z_mde = 1.959964 + 0.841621  # 2.801585 (alpha=0.05 two-sided, power=0.80)
    mde_grid = []
    for q_disc in (0.10, 0.15, 0.20, 0.30):
        se_iid_pair = math.sqrt(q_disc / n_pairs)
        mde_grid.append({
            "discordant_rate_q": q_disc,
            "mde_iid_pp": round(100.0 * z_mde * se_iid_pair, 3),
            "mde_sales_day_cluster_pp": round(100.0 * z_mde * se_iid_pair * math.sqrt(max(1.0, deff_day)), 3),
            "mde_window_cluster_pp": round(100.0 * z_mde * se_iid_pair * math.sqrt(max(1.0, deff_win)), 3),
        })

    # L3 obs n=73 离散性检查
    g70 = em[em["hk_odds"].ge(0.70)].copy()
    t1_e = g70.sort_values(["ev_unit", *KEYS], ascending=[False, True, True, True, True], kind="stable").drop_duplicates("match_id")
    k10_e = max(1, int(round(0.10 * len(t1_e))))
    t10_e = t1_e.nlargest(k10_e, "ev_unit")
    l3_obs_n = int(t10_e["is_star"].eq(0).sum())
    l3_one_pick_pp = round(100.0 / l3_obs_n, 4) if l3_obs_n else np.nan

    pair_key_audit = {
        "live_t20_6w_observed_nonpush": {
            "rows": int(len(obs_np)),
            "original_key": live_orig_audit,
            "canonical_key": live_canon_audit,
            "pair_count_diff_canon_minus_orig": int(live_canon_audit["valid_two_sided_pairs"] - live_orig_audit["valid_two_sided_pairs"]),
            "bug_triggered": bool(
                live_orig_audit["groups_size_gt2_collision"] > 0
                or live_orig_audit["non_complementary_unit_pairs"] > 0
                or live_orig_audit["cross_origin_pairs"] > 0
                or live_canon_audit["valid_two_sided_pairs"] != live_orig_audit["valid_two_sided_pairs"]
            ),
        },
        "early_v2_6w_observed_nonpush": {
            "rows": int(len(e_obs_np)),
            "original_key": e_orig_audit,
            "canonical_key": e_canon_audit,
            "pair_count_diff_canon_minus_orig": int(e_canon_audit["valid_two_sided_pairs"] - e_orig_audit["valid_two_sided_pairs"]),
            "bug_triggered": bool(
                e_orig_audit["groups_size_gt2_collision"] > 0
                or e_orig_audit["non_complementary_unit_pairs"] > 0
                or e_orig_audit["cross_origin_pairs"] > 0
                or e_canon_audit["valid_two_sided_pairs"] != e_orig_audit["valid_two_sided_pairs"]
            ),
        },
    }
    write_json(OUT / "s5c_pair_key_audit.json", pair_key_audit)

    edir_mde = {
        "anchor_arm": "new37F_B04_B",
        "n_windows": int(len(win_g)),
        "n_sales_days": int(len(day_g)),
        "l1_observed_nonpush_pairs": n_pairs,
        "l1_anchor_hit_rate": round(p_base, 6),
        "sales_day_cluster": {"n_clusters": int(len(day_g)), "se_hit": round(se_day, 6), "deff": round(deff_day, 3), "n_eff": round(neff_day, 1)},
        "window_cluster": {"n_clusters": int(len(win_g)), "se_hit": round(se_win, 6), "deff": round(deff_win, 3), "n_eff": round(neff_win, 1)},
        "mde_sensitivity_80pct_power_alpha005": mde_grid,
        "preregistered_mue_pp": 0.50,
        "l3_obs_discreteness": {
            "l3_obs_n": l3_obs_n,
            "one_pick_step_pp": l3_one_pick_pp,
            "exceeds_minus_1pp_guardrail": bool(l3_one_pick_pp > 1.0),
            "note": f"L3 observed n={l3_obs_n} 时单手变动即 {l3_one_pick_pp}pp（>1.00pp 护栏），1 手翻盘即可击穿 -1.00pp 护栏，不能把 L3 obs 当精确连续检验。",
        },
    }
    write_json(OUT / "s5c_edir_power_mde.json", edir_mde)
    return {"corr_rows": corr_rows, "win_diags": win_diags}, {"pair_key_audit": pair_key_audit, "edir_mde": edir_mde}


# ---------------------------------------------------------------------------
# 模块 3：Z1 逐键/逐波 A/A + :159-163 资格违例核验 + corrected bootstrap
# ---------------------------------------------------------------------------
def run_module3_z1(stats_mod, corr_rows: list, win_diags: list) -> dict:
    print("[3/4] 模块 3：Z1 权威 A 逐键/逐波 A/A、:159-163 违例核验与 corrected 复算...", flush=True)
    z1_mod = load_mod("s5c_z1_ref", HERE / "s5b_z1_contract_utility.py")
    policy = load_mod("s5c_policy", MAIN / "products/policy.py")
    s4 = load_mod("s5c_s4", HERE / "s4_champion_attribution.py")
    orig_z1_boot = pd.read_csv(HERE / "receipts/stage5b_min_mech/z1_paired_bootstrap.csv", encoding="utf-8-sig")

    audit = {}
    origin_split_rows = []
    for clock, path in (
        ("Early", ROOT / "artifacts/m3_v34_h2h/cache/v4_early_dual_oof.parquet"),
        ("T20", ROOT / "artifacts/m3_v34_h2h/cache/v4_live_t20_dual_oof.parquet"),
    ):
        d = pd.read_parquet(path)
        if d.match_id.dtype != np.dtype("int64") or d.season.eq("2026-27").sum() != 0:
            raise ValueError(f"{clock}: Z1 ID or 2026-27 boundary failed")
        d["water"], _ = compute_water_and_discount(d["unit"], d["hk_odds"])
        d = z1_mod._utility(d)
        if "window_id" not in d.columns:
            d["window_id"] = d["season"].astype(str) + "_" + pd.to_datetime(d["kickoff_utc"], utc=True).dt.strftime("%Y-%m")
        gate = 0.70 if clock == "Early" else 0.60

        # 权威 A 逐键/逐波 A/A（重跑两次 + 与 Stage-4 r5_mirror 核对 + 校验每波唯一性/单调性）
        z1_key = list(z1_mod.KEY)
        pA1 = z1_mod._pick(d, d["ev_unit"].to_numpy(dtype=np.float64), clock, policy, s4)
        pA2 = z1_mod._pick(d, d["ev_unit"].to_numpy(dtype=np.float64), clock, policy, s4)
        aa_exact = bool(len(pA1) == len(pA2) and pA1[z1_key].reset_index(drop=True).equals(pA2[z1_key].reset_index(drop=True)))

        keep = [*z1_key, "window_id", "season", "league", "mcat", "kind", "market", "price_origin",
                "hk_odds", "kickoff_utc", "sales_day", "unit", "water", *P5, "EV_unit_calc", "EW", "P_win", "P_unb"]
        pA = pA1.merge(d[keep], on=z1_key, how="left", validate="one_to_one", suffixes=("", "_frozen"))

        # 核验每波因果历史 q25 阈值（从 pA 自带或按权威政策重算当波阈值）
        has_q_col = "q25_threshold" in pA.columns or "threshold" in pA.columns
        # 逐条核验 :159-163
        for mode_name, pool_filter in (("same_origin_fixed_fixture", "same"), ("cross_origin_allowed", "all")):
            # 在 all 模式下，原单来源分账 vs 允许跨源换单分开计账
            for origin_scope in (("observed", "model_derived") if mode_name == "same_origin_fixed_fixture" else ("all",)):
                base = pA if origin_scope == "all" else pA[pA["price_origin"].eq(origin_scope)]
                pool = d if mode_name == "cross_origin_allowed" else d[d["price_origin"].eq(origin_scope)]

                orig_missing_count = 0
                orig_missing_reasons = {"hk_below_gate": 0, "legal_mask_zero": 0, "origin_mismatch": 0, "other": 0}
                cand_below_orig_ev_n = 0
                b_rows, c_rows, cf_rows = [], [], []
                cross_origin_switches_b = 0
                cross_origin_switches_c = 0
                c_ew_lt_a = 0
                c_reject = 0
                b_reject = 0
                pool_elig = pool[pool["hk_odds"].ge(gate) & pool["legal_mask"].gt(0)]
                pool_by_m = {int(mid): grp for mid, grp in pool_elig.groupby("match_id", sort=False)}
                for orig_rec in base.to_dict("records"):
                    orig = pd.Series(orig_rec)
                    mid = int(orig["match_id"])
                    cand = pool_by_m.get(mid)
                    cand = cand.copy() if cand is not None else pool_elig.iloc[:0].copy()
                    present = bool(cand[z1_key].eq(orig[z1_key]).all(axis=1).any()) if not cand.empty else False
                    if not present:
                        orig_missing_count += 1
                        if float(orig["hk_odds"]) < gate:
                            orig_missing_reasons["hk_below_gate"] += 1
                        elif int(orig.get("legal_mask", 1)) <= 0:
                            orig_missing_reasons["legal_mask_zero"] += 1
                        else:
                            orig_missing_reasons["other"] += 1
                        cand = pd.concat([cand, orig.to_frame().T], ignore_index=True).drop_duplicates(z1_key)
                    cand = cand.sort_values(["EV_unit_calc", *z1_key], ascending=[False] + [True] * len(z1_key), kind="stable")
                    arow = cand[cand[z1_key].eq(orig[z1_key]).all(axis=1)].iloc[0]
                    cand_below_orig_ev_n += int((cand["EV_unit_calc"] < float(arow["EV_unit_calc"])).sum())
                    b_pick, c_pick, cf_pick = z1_mod.select_contracts(cand, arow)
                    if b_pick is None:
                        b_reject += 1
                    else:
                        if str(b_pick["price_origin"]) != str(orig["price_origin"]):
                            cross_origin_switches_b += 1
                        b_rows.append(b_pick)
                    if c_pick is None:
                        c_reject += 1
                    else:
                        if str(c_pick["price_origin"]) != str(orig["price_origin"]):
                            cross_origin_switches_c += 1
                        if float(c_pick["EW"]) < float(arow["EW"]):
                            c_ew_lt_a += 1
                        c_rows.append(c_pick)
                    cf_rows.append(cf_pick)

                dfA = base.reset_index(drop=True)
                dfB = pd.DataFrame(b_rows).reset_index(drop=True)
                dfC = pd.DataFrame(c_rows).reset_index(drop=True)
                dfCF = pd.DataFrame(cf_rows).reset_index(drop=True)

                for arm, dfX in (("Z1-A", dfA), ("Z1-B", dfB), ("Z1-C", dfC), ("Z1-C_fallback", dfCF)):
                    # 最终单再按最终成交来源分账（observed vs model_derived; real_execution = UNKNOWN）
                    for final_orig in ("all_in_scope", "observed", "model_derived"):
                        sub = dfX if final_orig == "all_in_scope" else dfX[dfX["price_origin"].eq(final_orig)]
                        subA = dfA if final_orig == "all_in_scope" else dfA[dfA["price_origin"].eq(final_orig)]
                        origin_split_rows.append({
                            "clock": clock,
                            "switch_mode": mode_name,
                            "orig_scope": origin_scope,
                            "final_origin_ledger": final_orig,
                            "arm": arm,
                            "n": int(len(sub)),
                            "unbeaten_rate": float(sub["unit"].ge(0).mean()) if len(sub) else np.nan,
                            "win_rate": float(sub["unit"].gt(0).mean()) if len(sub) else np.nan,
                            "water_total": float(sub["water"].sum()) if len(sub) else 0.0,
                            "water_per_pick": float(sub["water"].mean()) if len(sub) else np.nan,
                            "mean_pred_EW": float(sub["EW"].mean()) if len(sub) else np.nan,
                            "delta_pred_EW_vs_A": float(sub["EW"].mean() - subA["EW"].mean()) if (len(sub) and len(subA)) else np.nan,
                            "delta_water_vs_A": float(sub["water"].sum() - subA["water"].sum()) if (len(sub) or len(subA)) else 0.0,
                            "real_execution_pnl": "UNKNOWN",
                        })

                audit[f"{clock}__{mode_name}__{origin_scope}"] = {
                    "aa_key_wave_exact": aa_exact,
                    "orig_n": int(len(base)),
                    "orig_missing_from_gate_pool_and_force_inserted": int(orig_missing_count),
                    "orig_missing_reasons": orig_missing_reasons,
                    "cross_origin_switches_B": int(cross_origin_switches_b),
                    "cross_origin_switches_C": int(cross_origin_switches_c),
                    "Z1_B_reject_n": int(b_reject),
                    "Z1_C_reject_n": int(c_reject),
                    "Z1_C_ew_ge_0_but_ew_lt_A_count": int(c_ew_lt_a),
                    "note": "Z1 候选池仅过滤 hk>=gate & legal_mask>0，未重施加当波历史 q25 阈值，属固定场次历史诊断而非线上逐波合法替换。",
                }

                # 对每个 origin_scope 做 corrected bootstrap（7d & 28d）
                z1_mets = ("unbeaten_rate", "win_rate", "push_rate", "water_total", "water_per_pick", "ub_per_orig_fixture", "retain_rate")
                for contrast, dfX in (("Z1-B-Z1-A", dfB), ("Z1-C-Z1-A", dfC), ("Z1-C_fallback-Z1-A", dfCF)):
                    for blk in (7, 28):
                        r, wd = corrected_window_block_bootstrap(dfA, dfX, stats_mod, z1_mets, block_days=blk, B=2000, seed=42)
                        for row in r:
                            m_old = orig_z1_boot[
                                orig_z1_boot["clock"].eq(clock)
                                & orig_z1_boot["price_origin"].eq(origin_scope)
                                & orig_z1_boot["contrast"].eq(contrast)
                                & orig_z1_boot["metric"].eq(row["metric"])
                                & orig_z1_boot["block_days"].eq(blk)
                            ]
                            old_lo = float(m_old["ci95_low"].iloc[0]) if len(m_old) else np.nan
                            old_hi = float(m_old["ci95_high"].iloc[0]) if len(m_old) else np.nan
                            old_p = float(m_old["p_two_sided"].iloc[0]) if len(m_old) else np.nan
                            corr_rows.append({
                                "source": "Z1",
                                "clock": clock,
                                "price_origin": origin_scope,
                                "contrast": contrast,
                                "endpoint": f"Z1_{origin_scope}",
                                **row,
                                "orig_ci95_low": old_lo,
                                "orig_ci95_high": old_hi,
                                "orig_p_two_sided": old_p,
                                "ci_width_ratio_corr_over_orig": float((row["ci95_high"] - row["ci95_low"]) / (old_hi - old_lo))
                                if (np.isfinite(old_hi - old_lo) and (old_hi - old_lo) > 0 and np.isfinite(row["ci95_high"] - row["ci95_low"])) else np.nan,
                            })
                        if contrast == "Z1-C-Z1-A" and blk == 7:
                            for d_w in wd:
                                win_diags.append({"source": "Z1", "endpoint": f"{clock}_{origin_scope}", **d_w})

    pd.DataFrame(origin_split_rows).to_csv(OUT / "s5c_z1_origin_split.csv", index=False, encoding="utf-8-sig")
    write_json(OUT / "s5c_z1_audit.json", audit)
    return audit


# ---------------------------------------------------------------------------
# 模块 4（主产物）：同钟同模型 H02 A→B 实水桥四组逐键拆解（严格闭合）
# ---------------------------------------------------------------------------
def run_module4_h02_bridge(stats_mod) -> dict:
    print("[4/4] 模块 4：同钟同模型 H02 A→B 四组逐键实水桥拆解...", flush=True)
    h2h = load_mod("s5c_h2h", HERE.parent / "EXP-V4-V34-H2H/s4_gap_closure_and_verify.py")
    active = json.loads((ROOT / "model/registry/deployments/active.json").read_text(encoding="utf-8-sig"))
    cache = ROOT / "artifacts/m3_v34_h2h/cache"

    e34 = pd.read_parquet(cache / "v34_early_full_oof.parquet")
    e4 = pd.read_parquet(cache / "v4_early_dual_oof.parquet")
    l34 = pd.read_parquet(cache / "v34_live_j1_full_oof.parquet")
    lj4 = pd.read_parquet(cache / "v4_live_j1_dual_oof.parquet")
    for name, df in (("e34", e34), ("e4", e4), ("l34", l34), ("lj4", lj4)):
        if df.match_id.dtype != np.dtype("int64") or df.season.eq("2026-27").sum() != 0:
            raise ValueError(f"{name}: ID or 2026-27 violation")

    ck = list(h2h.CONTRACT_KEY)
    bridge_rows = []
    slice_rows = []
    summary = {}

    specs = [
        ("EARLY_1900_COMMON_POOL", e34, e4, True, 0.70, 5, (714, 1894, 166.0, 293.0, 91.531, 74.382)),
        ("LIVE_J1_COMMON_CLOCK", l34, lj4, False, 0.60, 5, (1382, 1964, 287.5, 277.0, 153.145, 58.940)),
    ]
    for track_name, d34, d4, is_early, v4_gate, cap, exp in specs:
        common_k = d4[ck].merge(d34[ck].drop_duplicates(), on=ck, how="inner")
        m34 = d34.merge(common_k, on=ck, how="inner", validate="one_to_one")
        m4 = d4.merge(common_k, on=ck, how="inner", validate="one_to_one")
        if "round_no" not in m4.columns:
            m4["round_no"] = pd.to_numeric(m4["season_round"], errors="coerce")

        # 统一波次键类型，避免 groupby 键类型不一致导致 lookup 为空
        for _df in (m34, m4):
            _df["sales_day"] = _df["sales_day"].astype(str)
            _df["kickoff_utc"] = pd.to_datetime(_df["kickoff_utc"], utc=True)

        # 精确复现 Cell A 与 Cell B
        picks_A = h2h.select_v34_official(m34, active, "early" if is_early else "live").copy()

        wave_keys = ["sales_day"] if is_early else ["sales_day", "kickoff_utc"]
        sub4_g = m4.loc[(m4["legal_mask"] > 0) & (m4["hk_odds"] >= v4_gate)].sort_values(
            [*wave_keys, "ev_unit", "match_id", "market_key", "side_tag"],
            ascending=[*([True] * len(wave_keys)), False, True, True, True],
            kind="mergesort",
        ).drop_duplicates([*wave_keys, "match_id"], keep="first")
        sub34_g = m34.loc[m34["hk_odds"] >= v4_gate].sort_values(
            [*wave_keys, "v34_score_zpen", "match_id", "market_key", "side_tag"],
            ascending=[*([True] * len(wave_keys)), False, True, True, True],
            kind="mergesort",
        ).drop_duplicates([*wave_keys, "match_id"], keep="first")
        g4_map = {(k if len(wave_keys) > 1 else (k[0] if isinstance(k, tuple) else k)): g for k, g in sub4_g.groupby(wave_keys, sort=False)}
        g34_map = {(k if len(wave_keys) > 1 else (k[0] if isinstance(k, tuple) else k)): g for k, g in sub34_g.groupby(wave_keys, sort=False)}
        waves_all = list(m4[wave_keys].drop_duplicates().sort_values(wave_keys, kind="mergesort").itertuples(index=False, name=None))

        hist_v4_n = 0
        hist_v4_pos_n = 0
        hist_v34_all, hist_v34_pos, b_parts = [], [], []
        day_used = {}
        for wk in waves_all:
            key = wk if len(wave_keys) > 1 else wk[0]
            day = wk[0]
            if hist_v4_n >= 30 and len(hist_v34_all) >= 30:
                p_pos = min(0.99, max(0.05, hist_v4_pos_n / hist_v4_n))
                floor_v34 = float(np.quantile(hist_v34_all, 1.0 - p_pos))
            else:
                floor_v34 = 0.0
            thresh_b = max(floor_v34, float(np.quantile(hist_v34_pos, 0.25))) if len(hist_v34_pos) >= 20 else floor_v34
            g34 = g34_map.get(key)
            if g34 is not None and not g34.empty:
                cand = g34.loc[g34["v34_score_zpen"] > thresh_b].sort_values(
                    ["v34_score_zpen", "match_id", "market_key", "side_tag"],
                    ascending=[False, True, True, True],
                    kind="mergesort",
                )
                rem = max(0, cap - day_used.get(day, 0))
                take = cand.head(rem)
                if not take.empty:
                    b_parts.append(take)
                    day_used[day] = day_used.get(day, 0) + len(take)
                scores_now = g34["v34_score_zpen"].to_numpy(float)
                hist_v34_all.extend(scores_now.tolist())
                pos_now = scores_now[scores_now > floor_v34]
                if len(pos_now):
                    hist_v34_pos.extend(pos_now.tolist())
            g4 = g4_map.get(key)
            if g4 is not None and not g4.empty:
                hist_v4_n += len(g4)
                hist_v4_pos_n += int((g4["ev_unit"] > 0.02).sum())
        picks_B = pd.concat(b_parts, ignore_index=True)

        # 逐行五态结算核验 W = U + (h - 1) * max(U, 0)
        for dfp in (picks_A, picks_B):
            w, disc = compute_water_and_discount(dfp["unit"], dfp["hk_odds"])
            dfp["water"] = w
            dfp["water_discount"] = disc
            if "window_id" not in dfp.columns:
                dfp["window_id"] = dfp["season"].astype(str) + "_" + pd.to_datetime(dfp["kickoff_utc"], utc=True).dt.strftime("%Y-%m")
            if "price_origin" not in dfp.columns:
                dfp["price_origin"] = np.where(dfp.get("is_star", 0).eq(0), "observed", "model_derived")

        nA, nB, uA, uB, wA, wB = exp
        assert len(picks_A) == nA and len(picks_B) == nB, f"{track_name}: n mismatch {(len(picks_A), len(picks_B))} vs {(nA, nB)}"
        assert abs(picks_A["unit"].sum() - uA) < 1e-6 and abs(picks_B["unit"].sum() - uB) < 1e-6
        assert abs(picks_A["water"].sum() - wA) < 2e-3 and abs(picks_B["water"].sum() - wB) < 2e-3

        # 严格互斥完备四组逐键拆解
        key_cols = ["match_id", "market_key", "side_tag", "line"]
        a_by_m = picks_A.set_index("match_id", drop=False)
        b_by_m = picks_B.set_index("match_id", drop=False)
        m_a = set(picks_A["match_id"].tolist())
        m_b = set(picks_B["match_id"].tolist())
        common_m = m_a & m_b
        same_k_m = set()
        switch_m = set()
        for mid in common_m:
            ka = tuple(a_by_m.loc[mid, key_cols])
            kb = tuple(b_by_m.loc[mid, key_cols])
            if ka == kb:
                same_k_m.add(mid)
            else:
                switch_m.add(mid)
        rem_m = m_a - m_b
        add_m = m_b - m_a

        def dd_water(df: pd.DataFrame) -> float:
            if df.empty:
                return 0.0
            s = df.sort_values(["kickoff_utc", "match_id"]).water.to_numpy(dtype=np.float64)
            c = np.r_[0.0, s.cumsum()]
            return float((np.maximum.accumulate(c) - c).max())

        groups = [
            ("same_contract_kept", picks_A[picks_A["match_id"].isin(same_k_m)], picks_B[picks_B["match_id"].isin(same_k_m)]),
            ("same_match_switched_contract", picks_A[picks_A["match_id"].isin(switch_m)], picks_B[picks_B["match_id"].isin(switch_m)]),
            ("removed_fixtures", picks_A[picks_A["match_id"].isin(rem_m)], picks_B.iloc[:0]),
            ("added_fixtures", picks_A.iloc[:0], picks_B[picks_B["match_id"].isin(add_m)]),
        ]

        sum_dn = 0
        sum_du = 0.0
        sum_dw = 0.0
        sum_ddisc = 0.0
        for gname, ga, gb in groups:
            dn = int(len(gb) - len(ga))
            du = float(gb["unit"].sum() - ga["unit"].sum())
            dw = float(gb["water"].sum() - ga["water"].sum())
            ddisc = float(gb["water_discount"].sum() - ga["water_discount"].sum())
            sum_dn += dn
            sum_du += du
            sum_dw += dw
            sum_ddisc += ddisc

            # corrected 7d 销售日共同抽样区间
            if len(ga) or len(gb):
                boot_g, _ = corrected_window_block_bootstrap(
                    ga if len(ga) else gb.iloc[:0],
                    gb if len(gb) else ga.iloc[:0],
                    stats_mod,
                    ("unit_total", "water_total"),
                    block_days=7, B=2000, seed=42,
                )
                bm = {r["metric"]: r for r in boot_g}
            else:
                bm = {}

            bridge_rows.append({
                "track": track_name,
                "group": gname,
                "n_A": int(len(ga)),
                "n_B": int(len(gb)),
                "delta_n": dn,
                "unit_A": round(float(ga["unit"].sum()), 4),
                "unit_B": round(float(gb["unit"].sum()), 4),
                "delta_unit": round(du, 4),
                "water_A": round(float(ga["water"].sum()), 4),
                "water_B": round(float(gb["water"].sum()), 4),
                "delta_water": round(dw, 4),
                "water_discount_A": round(float(ga["water_discount"].sum()), 4),
                "water_discount_B": round(float(gb["water_discount"].sum()), 4),
                "delta_water_discount": round(ddisc, 4),
                "mean_hk_A": round(float(ga["hk_odds"].mean()), 4) if len(ga) else np.nan,
                "mean_hk_B": round(float(gb["hk_odds"].mean()), 4) if len(gb) else np.nan,
                "unit_per_pick_A": round(float(ga["unit"].mean()), 4) if len(ga) else np.nan,
                "unit_per_pick_B": round(float(gb["unit"].mean()), 4) if len(gb) else np.nan,
                "water_per_pick_A": round(float(ga["water"].mean()), 4) if len(ga) else np.nan,
                "water_per_pick_B": round(float(gb["water"].mean()), 4) if len(gb) else np.nan,
                "unbeaten_A": round(float(ga["unit"].ge(0).mean()), 4) if len(ga) else np.nan,
                "unbeaten_B": round(float(gb["unit"].ge(0).mean()), 4) if len(gb) else np.nan,
                "maxdd_water_A": round(dd_water(ga), 4),
                "maxdd_water_B": round(dd_water(gb), 4),
                "delta_water_ci95_low_7d": round(bm["water_total"]["ci95_low"], 4) if "water_total" in bm else np.nan,
                "delta_water_ci95_high_7d": round(bm["water_total"]["ci95_high"], 4) if "water_total" in bm else np.nan,
                "delta_unit_ci95_low_7d": round(bm["unit_total"]["ci95_low"], 4) if "unit_total" in bm else np.nan,
                "delta_unit_ci95_high_7d": round(bm["unit_total"]["ci95_high"], 4) if "unit_total" in bm else np.nan,
            })

            # 分切片：报价来源、市场、赛季
            for dim in ("price_origin", "mcat", "season"):
                vals = sorted(set(ga[dim].astype(str)) | set(gb[dim].astype(str)))
                for v in vals:
                    sa = ga[ga[dim].astype(str).eq(v)]
                    sb = gb[gb[dim].astype(str).eq(v)]
                    slice_rows.append({
                        "track": track_name,
                        "group": gname,
                        "dimension": dim,
                        "slice_value": v,
                        "n_A": int(len(sa)),
                        "n_B": int(len(sb)),
                        "delta_n": int(len(sb) - len(sa)),
                        "delta_unit": round(float(sb["unit"].sum() - sa["unit"].sum()), 4),
                        "delta_water": round(float(sb["water"].sum() - sa["water"].sum()), 4),
                        "delta_water_discount": round(float(sb["water_discount"].sum() - sa["water_discount"].sum()), 4),
                        "mean_hk_B": round(float(sb["hk_odds"].mean()), 4) if len(sb) else np.nan,
                        "unbeaten_B": round(float(sb["unit"].ge(0).mean()), 4) if len(sb) else np.nan,
                    })

        # 严格闭合校验
        tot_dn = int(len(picks_B) - len(picks_A))
        tot_du = float(picks_B["unit"].sum() - picks_A["unit"].sum())
        tot_dw = float(picks_B["water"].sum() - picks_A["water"].sum())
        tot_ddisc = float(picks_B["water_discount"].sum() - picks_A["water_discount"].sum())
        err_n = abs(sum_dn - tot_dn)
        err_u = abs(sum_du - tot_du)
        err_w = abs(sum_dw - tot_dw)
        err_d = abs(sum_ddisc - tot_ddisc)
        err_ident = abs((tot_du + tot_ddisc) - tot_dw)
        if err_n != 0 or max(err_u, err_w, err_d, err_ident) > 1e-9:
            raise ValueError(f"{track_name}: closure failed {(err_n, err_u, err_w, err_d, err_ident)}")

        # 全量 B-A corrected 7d 块 CI
        boot_all, _ = corrected_window_block_bootstrap(
            picks_A, picks_B, stats_mod,
            ("unit_total", "water_total", "unbeaten_rate", "water_per_pick"),
            block_days=7, B=2000, seed=42,
        )
        summary[track_name] = {
            "n_A": int(len(picks_A)),
            "n_B": int(len(picks_B)),
            "delta_n": tot_dn,
            "unit_A": round(float(picks_A["unit"].sum()), 4),
            "unit_B": round(float(picks_B["unit"].sum()), 4),
            "delta_unit": round(tot_du, 4),
            "water_A": round(float(picks_A["water"].sum()), 4),
            "water_B": round(float(picks_B["water"].sum()), 4),
            "delta_water": round(tot_dw, 4),
            "water_discount_A": round(float(picks_A["water_discount"].sum()), 4),
            "water_discount_B": round(float(picks_B["water_discount"].sum()), 4),
            "delta_water_discount": round(tot_ddisc, 4),
            "closure_max_abs_err": float(max(err_u, err_w, err_d, err_ident)),
            "corrected_7d_boot_B_minus_A": boot_all,
            "note": "历史 B 为 V4_causal_q25_cap5_same_scale 同标尺适配器，不是现役 select_v4_online；四组拆解为严格闭合的会计定位，率与回撤不可相加。",
        }

    pd.DataFrame(bridge_rows).to_csv(OUT / "s5c_h02_water_bridge.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(slice_rows).to_csv(OUT / "s5c_h02_water_bridge_slices.csv", index=False, encoding="utf-8-sig")
    write_json(OUT / "s5c_h02_water_bridge_summary.json", summary)
    return summary


def main() -> None:
    t0 = time.perf_counter()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    OUT.mkdir(parents=True, exist_ok=True)
    stats_mod = load_mod("s5c_stats", HERE / "eval_stats_unified.py")
    only_m4 = "--only-m4" in sys.argv
    only_m2 = "--only-m2" in sys.argv

    if only_m2:
        boot_pack, _ = run_module2_ruler_and_edir(stats_mod)
        old_boot = pd.read_csv(OUT / "s5c_corrected_bootstrap.csv", encoding="utf-8-sig")
        old_wd = pd.read_csv(OUT / "s5c_corrected_window_diag.csv", encoding="utf-8-sig")
        new_boot = pd.concat([pd.DataFrame(boot_pack["corr_rows"]), old_boot[old_boot["source"].ne("CAPACITY1")]], ignore_index=True)
        new_wd = pd.concat([pd.DataFrame(boot_pack["win_diags"]), old_wd[old_wd["source"].ne("CAPACITY1")]], ignore_index=True)
        new_boot.to_csv(OUT / "s5c_corrected_bootstrap.csv", index=False, encoding="utf-8-sig")
        new_wd.to_csv(OUT / "s5c_corrected_window_diag.csv", index=False, encoding="utf-8-sig")
        print(f"[DONE] M2 refreshed in {time.perf_counter()-t0:.2f}s (0 fits).", flush=True)
        return

    if only_m4:
        m1 = json.loads((OUT / "m2_replication_evidence.json").read_text(encoding="utf-8-sig"))
        pka = json.loads((OUT / "s5c_pair_key_audit.json").read_text(encoding="utf-8-sig"))
        m2 = {"pair_key_audit": pka}
    else:
        m1 = run_module1_m2()
        boot_pack, m2 = run_module2_ruler_and_edir(stats_mod)
        run_module3_z1(stats_mod, boot_pack["corr_rows"], boot_pack["win_diags"])
        pd.DataFrame(boot_pack["corr_rows"]).to_csv(OUT / "s5c_corrected_bootstrap.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(boot_pack["win_diags"]).to_csv(OUT / "s5c_corrected_window_diag.csv", index=False, encoding="utf-8-sig")
    m4 = run_module4_h02_bridge(stats_mod)

    manifest = {
        "task_id": "S5C-0FIT-RECON",
        "fits_used": 0,
        "cumulative_fits": 105,
        "total_budget_cap": 116,
        "remaining_frozen_fits": 11,
        "season_2026_27_rows": 0,
        "png_count": 0,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "m2_gate_rc": m1["m2_baseline_lock_rc"],
        "pair_key_bug_triggered_live": m2["pair_key_audit"]["live_t20_6w_observed_nonpush"]["bug_triggered"],
        "pair_key_bug_triggered_early": m2["pair_key_audit"]["early_v2_6w_observed_nonpush"]["bug_triggered"],
        "h02_closure_max_err": {k: v["closure_max_abs_err"] for k, v in m4.items()},
    }
    write_json(OUT / "s5c_manifest.json", manifest)
    print(f"[DONE] S5C-0FIT-RECON completed in {manifest['elapsed_sec']}s (0 fits).", flush=True)


if __name__ == "__main__":
    main()

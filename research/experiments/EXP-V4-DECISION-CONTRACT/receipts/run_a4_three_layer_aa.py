"""V4 A4：31 窗 OOF 三层逐行 A/A 与 Release 冷加载确定性回执。"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
OUT = ROOT / "artifacts/v4_decision_contract"
TRACK_F = ROOT / "artifacts/m3_strategy_conv/track_f/candidate_live"
POLICY_PATH = ROOT / "products/policy.py"
MODEL_ID = "ed9d32191043b758ff4095827ec6e4bae999a5fd1f71060aa7ec16f84d291040"
DEV_SEASONS = ["2023-24", "2024-25", "2025-26"]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


DEFAULT_RELEASE_TAG = "w2_contract_v4"


def write_new(path: Path, value: dict | bytes) -> str:
    """先写完整临时文件再原子占位；即使两个签发进程同时进入也不覆盖先到者。"""
    raw = value if isinstance(value, bytes) else json.dumps(
        value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            name = Path(tmp.name)
            try:
                tmp.write(raw)
            except BaseException:
                tmp.close()
                name.unlink(missing_ok=True)
                raise
        try:
            try:
                os.link(name, path)
            except FileExistsError:
                pass  # 并发签发完成；下方逐字节校验。
        finally:
            name.unlink()
    if path.is_symlink() or path.read_bytes() != raw:
        raise FileExistsError(f"refusing to replace different versioned asset: {path}")
    return hashlib.sha256(raw).hexdigest()


def version_directory(output_dir: Path, release_tag: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", release_tag) or release_tag.lower() == "v3_contract":
        raise ValueError("release-tag must be a new, single-component version")
    root = output_dir.resolve()
    dest = root / release_tag
    if dest.is_symlink() or dest.resolve().is_relative_to(TRACK_F.resolve()) or TRACK_F.resolve().is_relative_to(dest.resolve()):
        raise ValueError("new release must be separate from frozen model assets")
    return dest


def freeze_releases(version: Path, release_tag: str) -> dict:
    if version_directory(version.parent, release_tag) != version.resolve():
        raise ValueError("release directory must match release-tag")
    selector_bytes = POLICY_PATH.read_bytes()
    implementation_sha = hashlib.sha256(selector_bytes).hexdigest()
    model_path = TRACK_F / "model_manifest.json"
    model_bytes = model_path.read_bytes()
    if hashlib.sha256(model_bytes).hexdigest() != MODEL_ID:
        raise ValueError("shared model_asset_id does not match frozen model manifest")
    # Loader 禁止 ../ 或外部符号链接：只镜像清单点名的原始字节，不重序列化权重。
    a = json.loads(model_bytes)["frozen_learned_assets"]
    refs = [*a["model_weights"].values(), *a["feature_generators"].values(),
            *(a[k]["asset"] for k in ("learned_prior", "calibrator") if a[k]["enabled"])]
    for ref in refs:
        name = Path(ref["path"])
        if name.is_absolute() or ".." in name.parts or not (TRACK_F / name).resolve().is_relative_to(TRACK_F.resolve()):
            raise ValueError("external frozen asset path")
        dest = version / name
        if dest.resolve() != version.resolve() / name:
            raise ValueError("symlink in versioned asset path")
        blob = (TRACK_F / name).read_bytes()
        if hashlib.sha256(blob).hexdigest() != ref["sha256"]:
            raise ValueError(f"frozen asset digest mismatch: {name}")
        write_new(dest, blob)
    write_new(version / model_path.name, model_bytes)
    write_new(version / "selector.py", selector_bytes)
    binding = {
        "model_recipe_id": "track-f-live-model-20261226",
        "feature_contract_id": "track-f-live-feature-schema-v1",
        "prior_contract_id": "track-f-live-hist-freq-prior-v1",
        "score_semantics": "EV_unit",
        "oof_source_id": "track-s-live-dual-eq-dev-oof-2023-24_2025-26",
        "clock_and_pool_id": "live-t20-all20-legal-v1",
    }
    assets = {}
    for policy_id, cap in (("P19", 5), ("P11", 3)):
        recipe_name = f"recipe_live_{policy_id.lower()}_g060_{release_tag}.json"
        release_name = f"release_live_{policy_id.lower()}_g060_{release_tag}.json"
        recipe = {
            "lane": "live", "model_asset_id": MODEL_ID,
            "strategy": {
                "schema_version": "v2_decision_contract", "policy_id": policy_id,
                "pool_rule_id": "ALL20_LEGAL", "history_scope": "expanding",
                "history_lookback_windows": None, "history_unit": "wave_fixture_best",
                "history_ev_floor": 0.02, "history_maturity": "mature_only",
                "history_water_min": 0.60, "exec_water_min": 0.60,
                "ev_min": 0.02, "ev_comparison": ">", "q_quantile": 0.25,
                "q_comparison": ">=", "cap": cap, "hard_cap": cap,
                "warmup_action": "ev_only", "score_semantics": "EV_unit",
                "budget_clock": "live_t_minus_20",
                "tie_break": [["ev_unit", "desc"], ["match_id", "asc"],
                              ["opportunity_key", "asc"]],
                "history_binding": dict(binding), "implementation_sha256": implementation_sha,
            },
        }
        recipe_sha = write_new(version / recipe_name, recipe)
        release = {"lane": "live", "model": {"path": model_path.name, "sha256": MODEL_ID},
                   "recipe": {"path": recipe_name, "sha256": recipe_sha}}
        release_sha = write_new(version / release_name, release)
        assets[policy_id] = {"recipe_path": recipe_name,
                             "recipe_sha256": recipe_sha,
                             "release_path": release_name,
                             "release_sha256": release_sha, "implementation_sha256": implementation_sha,
                             "model_asset_id": MODEL_ID, "cap": cap}
    return assets


def ordered_keys(frame: pd.DataFrame, track: str) -> list[tuple]:
    if frame.empty:
        return []
    wave = "kickoff_utc" if track == "live" else "sales_day"
    return list(frame.sort_values(["sales_day", wave, "ev_unit", "match_id", "opportunity_key"],
                                  ascending=[True, True, False, True, True], kind="mergesort")
                [["match_id", "opportunity_key"]].itertuples(index=False, name=None))


def public_candidates(frame: pd.DataFrame) -> pd.DataFrame:
    keep = ["match_id", "opportunity_key", "ev_unit", "kickoff_utc", "decision_at",
            "label_available_at", "hk_odds", "legal_mask_b", "legal_mask_c", "season",
            "sales_day", "unit", "water", "p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
    out = frame.copy()
    out["eligible"] = True
    out["match_id"] = out["match_id"].astype("int64")
    return out[keep + ["eligible"]].copy()


def compare_case(a1, policy, frame, track, *, exec_gate, hist_gate, cap, release_kwargs=None) -> dict:
    candidate_input = public_candidates(frame)
    mode = "live_wave" if track == "live" else "early_batch"
    canonical = policy._online_pool(candidate_input, mode)
    valid_identity = canonical[["match_id", "opportunity_key", "decision_at"]].drop_duplicates()
    study_frame = frame.merge(valid_identity, on=["match_id", "opportunity_key", "decision_at"],
                              how="inner", validate="one_to_one")
    wave_q, trajectory = a1.compute_wave_thresholds(
        study_frame, track=track, hist_gate=hist_gate, history_unit="wave_fixture_best",
        history_ev_floor=0.02, maturity="mature_only", q=0.25,
    )
    reference = a1.run_selection(study_frame, track=track, exec_gate=exec_gate, wave_q=wave_q,
                                 cap=cap, ev_min=0.02, q_cmp=">=")
    kwargs = dict(mode="live_wave" if track == "live" else "early_batch", cap=cap, hard_cap=cap,
                  ev_min=0.02, history_scope="expanding", history_unit="wave_fixture_best",
                  history_ev_floor=0.02, history_maturity="mature_only", history_water_min=hist_gate,
                  exec_water_min=exec_gate, q_quantile=0.25, q_comparison=">=",
                  pool_rule_id="ALL20_LEGAL", warmup_action="ev_only")
    if release_kwargs is not None:
        kwargs = dict(release_kwargs)
    selected, receipt = policy.select_v4_online(candidate_input, **kwargs)
    ref_keys, got_keys = ordered_keys(reference, track), ordered_keys(selected, track)
    key_equal = ref_keys == got_keys
    receipt_by_wave = {}
    for row in receipt["waves"]:
        wave_id = (row["sales_day"], row["decision_at"] + pd.Timedelta(minutes=20)) if track == "live" else (row["sales_day"], None)
        receipt_by_wave[wave_id] = row
    threshold_diffs, history_n_diffs, history_unique_diffs = [], [], []
    trajectory_rows = list(trajectory.itertuples(index=False))
    receipt_rows = receipt["waves"]
    for expected, actual in zip(trajectory_rows, receipt_rows):
        expected_q = None if pd.isna(expected.q_val) else float(expected.q_val)
        got_q = actual["q_threshold"]
        threshold_diffs.append(0.0 if expected_q is None and got_q is None else
                               float("inf") if expected_q is None or got_q is None else abs(expected_q - float(got_q)))
        history_n_diffs.append(int(expected.hist_n != actual["history_n"]))
        history_unique_diffs.append(int(expected.hist_unique_matches != actual["history_unique_matches"]))
    max_unit_diff = 0.0
    max_probability_diff = 0.0
    max_ev_diff = 0.0
    max_water_diff = 0.0
    if key_equal and len(selected):
        expected = reference.set_index(["match_id", "opportunity_key"]).sort_index()
        actual = selected.set_index(["match_id", "opportunity_key"]).sort_index()
        max_unit_diff = float(np.max(np.abs(expected.unit.to_numpy(float) - actual.unit.to_numpy(float))))
        max_ev_diff = float(np.max(np.abs(expected.ev_unit.to_numpy(float) - actual.ev_unit.to_numpy(float))))
        max_water_diff = float(np.max(np.abs(expected.water.to_numpy(float) - actual.water.to_numpy(float))))
        pcols = ["p_loss", "p_half_loss", "p_push", "p_half_win", "p_win"]
        max_probability_diff = float(np.max(np.abs(expected[pcols].to_numpy(float) - actual[pcols].to_numpy(float))))
    water_delta = float(reference.water.sum() - selected.water.sum()) if key_equal else None
    return {"track": track, "exec_water_min": exec_gate, "history_water_min": hist_gate,
            "cap": cap, "waves_research": len(wave_q), "waves_operator": len(receipt["waves"]),
            "raw_rows": int(len(frame)), "canonical_eligible_rows": int(len(study_frame)),
            "canonical_rejected_rows": int(len(frame) - len(study_frame)),
            "n_research": int(len(reference)), "n_operator": int(len(selected)),
            "selected_keys_equal": key_equal, "selected_key_mismatch_n": len(set(ref_keys) ^ set(got_keys)),
            "max_q_threshold_abs_diff": float(max(threshold_diffs, default=0.0)),
            "history_n_mismatch_waves": int(sum(history_n_diffs)),
            "history_unique_mismatch_waves": int(sum(history_unique_diffs)),
            "max_probability_abs_diff": max_probability_diff, "max_ev_unit_abs_diff": max_ev_diff,
            "max_unit_abs_diff": max_unit_diff, "max_water_abs_diff": max_water_diff,
            "water_sum_diff": water_delta,
            "history_receipts": receipt["waves"], "selected": selected,
            "reference": reference}


def load_release(path: Path, *, release_sha: str, cap: int, strategy_sha: str):
    from verification.v4_inference_bundle import verify_candidate_lane_stage1, strategy_recipe_to_online_kwargs
    model_bytes = (path.parent / "model_manifest.json").read_bytes()
    if hashlib.sha256(model_bytes).hexdigest() != MODEL_ID:
        raise ValueError("unexpected frozen model manifest")
    model_manifest = json.loads(model_bytes)
    weights = model_manifest["frozen_learned_assets"]["model_weights"]
    expected = [(key, value["sha256"]) for key, value in weights.items()]
    provenance = model_manifest["frozen_learned_assets"]["provenance"]
    snap = {"lane": "live", "snapshot_sha256": "a" * 64,
            "asof_utc": "2026-12-01T10:50:00Z", "available_at_utc": "2026-12-01T10:55:00Z"}
    # A4 只证明资产身份和回放确定性；固定回放上下文不是独立的 Stage 2 特征来源。
    loaded = verify_candidate_lane_stage1(
        path, release_id=release_sha, lane="live", expected_members=expected,
        selector_bytes=(path.parent / "selector.py").read_bytes(), code_commit=provenance["code_commit"],
        source_data_sha256=provenance["source_data_sha256"],
        decision_at_utc="2026-12-01T11:00:00Z", dynamic_causal_state=snap,
        realtime_decision_input=dict(snap, snapshot_sha256="b" * 64),
    )
    kwargs = strategy_recipe_to_online_kwargs(loaded["strategy"])
    if (loaded["model_asset_id"] != MODEL_ID or kwargs["cap"] != cap
            or loaded["strategy"]["implementation_sha256"] != strategy_sha):
        raise ValueError("new Release strategy did not bind expected cap / implementation")
    return loaded, kwargs


def cold_weight_aa(loaded, frame, fit):
    """复用原 A/A 同口径末 30 销售日，冷加载 10 个成员并跑完整版本化 Release 选单。"""
    import lightgbm as lgb
    import xgboost as xgb
    from verification.v4_inference_bundle import strategy_recipe_to_online_kwargs
    from products.settlement import settlement_pnl

    base = fit.b4
    pack_dir = ROOT / "artifacts/m3_final_val/t20_pack"
    cfg = fit.base.load_config(pack_dir / "research_base_v1.yaml")
    track_cfg = cfg["tracks"]["big5_live"]
    src_path, _ = base.load_clean_manifest(pack_dir / "manifest.json", "big5_live", track_cfg)
    src_sha = sha256(src_path)
    print("[A4 B1/3] 按原 A/A 同口径准备末 30 销售日特征…", flush=True)
    raw, _ = base._track_plan(src_path, src_sha, "big5_live", json.dumps(cfg), True, 0, True)
    raw = raw.loc[raw.season.astype(str).isin(DEV_SEASONS)
                  & (pd.to_datetime(raw.kickoff_utc, utc=True, format="mixed")
                     < pd.Timestamp("2026-07-01", tz="UTC"))].copy()
    raw["match_id"] = raw["match_id"].astype(np.int64)
    raw = base.contract_quotes(raw)
    cached = base.market_features(raw)
    enriched = base.enrich(raw, "B04_B_5state_init_score", cached)
    kickoff = pd.to_datetime(enriched.kickoff_utc, utc=True, format="mixed")
    enriched["sales_day"] = (kickoff.dt.tz_convert("Asia/Shanghai") - pd.Timedelta(hours=12)).dt.strftime("%Y-%m-%d")
    last_days = sorted(enriched.sales_day.unique())[-30:]
    enriched = enriched.loc[enriched.sales_day.isin(last_days)].copy().reset_index(drop=True)
    columns = list(track_cfg["full_features"])
    matrix = np.ascontiguousarray(enriched[columns].astype(np.float64).to_numpy())
    mask = base.geometry(enriched)[2]
    print(f"[A4 B2/3] 末 30 日特征就绪 {len(enriched):,} 行 / {len(last_days)} 日；计算 10 个权重成员…", flush=True)
    prior = json.loads(loaded["verified_bytes"]["learned_prior"].decode("utf-8"))["legal_mask_priors"]
    lgb_margin = fit._margin_theory(enriched, mask)
    xgb_margin = fit._margin_hist_prior(mask, prior)
    dmatrix = xgb.DMatrix(matrix, base_margin=xgb_margin, nthread=1, feature_names=columns)
    # 不接受跨运行预测缓存作为本次冷加载 A/A 的证据。
    warm_b = np.zeros((len(enriched), 5), dtype=np.float64)
    warm_c = np.zeros_like(warm_b)
    cold_b = np.zeros_like(warm_b)
    cold_c = np.zeros_like(warm_b)
    seeds = (42, 2024, 7, 100, 2025)
    for i, seed in enumerate(seeds, 1):
        key_b, key_c = f"b04b_lgbm_seed_{seed}", f"b04c_xgb_seed_{seed}"
        warm_lgb = lgb.Booster(model_str=(TRACK_F / f"{key_b}.txt").read_text(encoding="utf-8"))
        warm_xgb = xgb.Booster(); warm_xgb.load_model(bytearray((TRACK_F / f"{key_c}.json").read_bytes()))
        cold_lgb = lgb.Booster(model_str=loaded["verified_bytes"]["model_weights"][key_b].decode("utf-8"))
        cold_xgb = xgb.Booster(); cold_xgb.load_model(bytearray(loaded["verified_bytes"]["model_weights"][key_c]))
        for model, target, margin in ((warm_lgb, warm_b, lgb_margin), (cold_lgb, cold_b, lgb_margin)):
            raw_margin = np.asarray(model.predict(matrix, raw_score=True, num_threads=1), dtype=np.float64) + margin
            target += base._restrict(fit.softmax(raw_margin, axis=1), mask)
        for model, target in ((warm_xgb, warm_c), (cold_xgb, cold_c)):
            raw_margin = np.asarray(model.predict(dmatrix, output_margin=True), dtype=np.float64)
            target += base._restrict(fit.softmax(raw_margin, axis=1), mask)
        print(f"[A4 B2/3] 完成 {i}/5 seed 对", flush=True)
    warm_dual = 0.5 * (warm_b + warm_c) / len(seeds)
    cold_dual = 0.5 * (cold_b + cold_c) / len(seeds)
    max_prob_diff = float(np.max(np.abs(warm_dual - cold_dual)))
    odds = enriched.hk_odds.to_numpy(dtype=np.float64)
    payoff = np.column_stack((-np.ones(len(odds)), -np.full(len(odds), 0.5), np.zeros(len(odds)),
                              0.5 * odds, odds))
    warm_ev = np.sum(warm_dual * payoff, axis=1)
    cold_ev = np.sum(cold_dual * payoff, axis=1)
    max_ev_diff = float(np.max(np.abs(warm_ev - cold_ev)))
    if max_prob_diff > 1e-12 or max_ev_diff > 1e-12:
        raise AssertionError(f"cold model drift: p={max_prob_diff}, ev={max_ev_diff}")
    scored = enriched[["match_id", "market_key", "side_tag", "line", "is_half", "is_star",
                       "kickoff_utc", "label_available_at", "hk_odds", "unit"]].copy()
    scored["decision_at"] = pd.to_datetime(scored.kickoff_utc, utc=True) - pd.Timedelta(minutes=20)
    scored["match_id"] = scored["match_id"].astype("int64")
    scored["opportunity_key"] = [f"{int(m):012d}|{mk}|{st}|{float(ln):.4f}"
                                 for m, mk, st, ln in zip(scored.match_id, scored.market_key,
                                                         scored.side_tag, scored.line)]
    scored["legal_mask_b"] = mask.astype("int64")
    scored["legal_mask_c"] = mask.astype("int64")
    scored["p_loss"], scored["p_half_loss"], scored["p_push"], scored["p_half_win"], scored["p_win"] = cold_dual.T
    scored["ev_unit"] = cold_ev
    scored["water"] = settlement_pnl(scored.unit.to_numpy(float), scored.hk_odds.to_numpy(float))
    scored["eligible"] = True
    import products.policy as policy
    online_kwargs = strategy_recipe_to_online_kwargs(loaded["strategy"])
    warm_candidates = scored.copy()
    warm_candidates["ev_unit"] = warm_ev
    warm_picks, warm_receipt = policy.select_v4_online(warm_candidates, **online_kwargs)
    cold_picks, cold_receipt = policy.select_v4_online(scored, **online_kwargs)
    warm_keys = ordered_keys(warm_picks, "live")
    cold_keys = ordered_keys(cold_picks, "live")
    wave_fields = ("history_n", "history_unique_matches", "history_keys_sha256", "q_threshold",
                   "rejected_counts", "cap", "remaining_before", "remaining_after", "selected_keys")
    warm_wave_signature = [tuple((key, row[key]) for key in wave_fields) for row in warm_receipt["waves"]]
    cold_wave_signature = [tuple((key, row[key]) for key in wave_fields) for row in cold_receipt["waves"]]
    if warm_keys != cold_keys:
        raise AssertionError("warm vs cold full selection key drift")
    max_unit_diff = float(np.max(np.abs(warm_picks.unit.to_numpy(float) - cold_picks.unit.to_numpy(float)))) if len(cold_picks) else 0.0
    if (len(warm_picks) != len(cold_picks) or max_unit_diff != 0.0
            or warm_wave_signature != cold_wave_signature):
        raise AssertionError("warm vs cold full selection receipt drift")
    print("[A4 B3/3] 10-model 冷加载概率、EV 与末 30 日完整选单零漂移。", flush=True)
    return {"status": "PASS_ZERO_DRIFT", "sample_sales_days": len(last_days),
            "historical_window_weight_roster_complete": False,
            "historical_window_weight_note": "31 窗历史 OOF 逐窗模型权重不齐；本层为既有 10-model Live 冻结权重确定性 A/A，不代表逐窗 OOF 模型复现。",
            "model_members": 10, "rows": int(len(enriched)), "max_abs_probability_diff": max_prob_diff,
            "max_abs_ev_unit_diff": max_ev_diff, "illegal_probability_mass": 0.0,
            "warm_selected_n": int(len(warm_picks)), "cold_selected_n": int(len(cold_picks)),
            "selected_keys_equal": True, "max_abs_unit_diff": max_unit_diff,
            "history_receipt_wave_count": len(cold_receipt["waves"])}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-tag", default=DEFAULT_RELEASE_TAG)
    parser.add_argument("--output-dir", type=Path, default=OUT / "versions",
                        help="版本根目录；Release、模型镜像及回执写入其下的独立 release-tag 子目录")
    args = parser.parse_args(argv)
    version = version_directory(args.output_dir, args.release_tag)
    started = time.perf_counter()
    assets = freeze_releases(version, args.release_tag)
    a1 = import_file("a1_a2_contract_study_for_a4", OUT / "run_a1_a2_contract_study.py")
    policy = import_file("v4_policy_for_a4", POLICY_PATH)
    print("[A4 A1/4] 读取冻结 31 窗 Dev OOF…", flush=True)
    frames = {}
    for track in ("live", "early"):
        df, _, _ = a1.load_track_s().read_track(a1.SPECS[track], track)
        df = a1.attach_keys_and_mcat(df.loc[df.season.isin(DEV_SEASONS)].copy())
        frames[track] = df
        print(f"[A4 A1/4] {track}: {len(df):,} 行 / {df.match_id.nunique():,} 场", flush=True)

    checks = []
    for name, track, exec_gate, hist_gate, cap in (
        ("early_g070", "early", .70, .70, 5),
        ("live_g060", "live", .60, .60, 5),
        ("live_g076_locked_g060_q25", "live", .76, .60, 5),
    ):
        record = compare_case(a1, policy, frames[track], track, exec_gate=exec_gate,
                              hist_gate=hist_gate, cap=cap)
        record["case"] = name
        checks.append(record)
        if (not record["selected_keys_equal"] or record["max_q_threshold_abs_diff"] > 1e-12
                or record["waves_research"] != record["waves_operator"]):
            raise AssertionError(f"Layer A row-level drift: {name}: {record}")
        print(f"[A4 A2/4] {name}: rows={record['n_research']}, waves={record['waves_operator']}, keys/q PASS", flush=True)

    print("[A4 A3/4] 通过 Release Loader 验签新 P19 / P11 配方…", flush=True)
    loaded_p19, kwargs_p19 = load_release(version / assets["P19"]["release_path"],
                                          release_sha=assets["P19"]["release_sha256"],
                                          cap=5, strategy_sha=assets["P19"]["implementation_sha256"])
    loaded_p11, kwargs_p11 = load_release(version / assets["P11"]["release_path"],
                                          release_sha=assets["P11"]["release_sha256"],
                                          cap=3, strategy_sha=assets["P11"]["implementation_sha256"])
    release_case = compare_case(a1, policy, frames["live"], "live", exec_gate=.60,
                                hist_gate=.60, cap=5, release_kwargs=kwargs_p19)
    release_case["case"] = f"live_g060_{args.release_tag}_release_loader"
    checks.append(release_case)
    if (not release_case["selected_keys_equal"] or release_case["max_q_threshold_abs_diff"] > 1e-12
            or release_case["waves_research"] != release_case["waves_operator"]):
        raise AssertionError("Release Loader layer A drift")
    direct_live = next(r for r in checks if r["case"] == "live_g060")
    receipt_diffs = []
    direct_receipts = {(r["sales_day"], r["decision_at"]): r for r in direct_live["history_receipts"]}
    release_receipts = {(r["sales_day"], r["decision_at"]): r for r in release_case["history_receipts"]}
    for key in direct_receipts:
        left, right = direct_receipts[key], release_receipts[key]
        receipt_diffs.append({"history_n_diff": int(left["history_n"] != right["history_n"]),
                              "sha_diff": int(left["history_keys_sha256"] != right["history_keys_sha256"]),
                              "q_diff": abs((left["q_threshold"] or 0.0) - (right["q_threshold"] or 0.0)),
                              "reject_diff": int(left["rejected_counts"] != right["rejected_counts"]),
                              "capacity_diff": int((left["cap"], left["remaining_before"], left["remaining_after"],
                                                    left["selected_keys"]) !=
                                                   (right["cap"], right["remaining_before"], right["remaining_after"],
                                                    right["selected_keys"]))})
    if any(x["history_n_diff"] or x["sha_diff"] or x["q_diff"] > 1e-12
           or x["reject_diff"] or x["capacity_diff"] for x in receipt_diffs):
        raise AssertionError("direct selector vs Release Loader receipt drift")
    decoupled = policy.select_v4_online(public_candidates(frames["live"]), **dict(kwargs_p19, exec_water_min=.76))
    locked_receipts = {(r["sales_day"], r["decision_at"]): r for r in decoupled[1]["waves"]}
    decouple_diffs = []
    for key, left in direct_receipts.items():
        right = locked_receipts[key]
        decouple_diffs.append({"history_n_diff": int(left["history_n"] != right["history_n"]),
                               "sha_diff": int(left["history_keys_sha256"] != right["history_keys_sha256"]),
                               "q_diff": abs((left["q_threshold"] or 0.0) - (right["q_threshold"] or 0.0))})
    if len(decouple_diffs) != 3190:
        raise AssertionError(f"expected 3,190 live waves, got {len(decouple_diffs)}")
    if any(x["history_n_diff"] or x["sha_diff"] or x["q_diff"] > 0 for x in decouple_diffs):
        raise AssertionError("history / execution water decoupling failed")
    print(f"[A4 A3/4] Live Release 3,190-wave water decoupling: {len(decouple_diffs)} wave receipts identical", flush=True)

    fit = import_file("track_f_fit_for_a4", ROOT / "artifacts/m3_strategy_conv/track_f/fit_and_pack_candidate_bundle.py")
    layer_b = cold_weight_aa(loaded_p19, frames["live"], fit)
    summary = {
        "protocol": "A4 three-layer row-level A/A", "dev_seasons": DEV_SEASONS,
        "dev_window_count": 31, "release_tag": args.release_tag,
        "stage2_independent_feature_observations": "NOT_EVALUATED",
        "release_assets": assets,
        "layer_a": {"status": "PASS_ZERO_DRIFT", "cases": [
            {k: v for k, v in record.items() if k not in ("history_receipts", "selected", "reference")}
            for record in checks],
            "release_direct_receipt_diff_n": len(receipt_diffs),
            "release_direct_history_n_diff_total": sum(x["history_n_diff"] for x in receipt_diffs),
            "release_direct_history_sha_diff_total": sum(x["sha_diff"] for x in receipt_diffs),
            "release_direct_max_q_diff": max((x["q_diff"] for x in receipt_diffs), default=0.0),
            "release_direct_rejection_diff_waves": sum(x["reject_diff"] for x in receipt_diffs),
            "release_direct_capacity_or_order_diff_waves": sum(x["capacity_diff"] for x in receipt_diffs),
            "water_decoupling_wave_count": len(decouple_diffs),
            "water_decoupling_history_n_diff_total": sum(x["history_n_diff"] for x in decouple_diffs),
            "water_decoupling_history_sha_diff_total": sum(x["sha_diff"] for x in decouple_diffs),
            "water_decoupling_max_q_diff": max((x["q_diff"] for x in decouple_diffs), default=0.0)},
        "layer_b": layer_b,
        "notes": ["31 窗逐窗模型权重 roster 不齐；层次 B 明确是既有 10-model Live 冻结权重冷加载确定性 A/A，不代表完整逐窗模型权重复现。"],
    }
    path = version / "a4_three_layer_aa_summary.json"
    write_new(path, json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8-sig"))
    print(f"[A4 完成] {time.perf_counter() - started:.2f}s; A={summary['layer_a']['status']}; B={layer_b['status']}; {path}", flush=True)


if __name__ == "__main__":
    main()

"""只读复算指定的私有早盘或传足快照，不依赖当前主库，不发布。"""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from infrastructure.contracts import digest_file
from model.heads import WW_55_COLS, score_jc_probs, score_ww_probs
from model.pipelines.paths import ARTIFACTS_DIR
from prediction.model_adapters import zc_calibrate
from products.policy import (
    build_jc_parlays_rule_b,
    select_ww_win_dd_v2,
    solve_rj9_multi_rects,
    solve_sfc14_rect1,
    zc_references,
)

DEFAULT_ADDONS_DIR = ARTIFACTS_DIR / "addons"


def verify(path, packages):
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    # 先核验包指纹，再加载指定目录的固定文件名，绝不从快照拼接可执行路径。
    def bundle(name):
        file = packages / name
        if digest_file(file) != doc["hashes"][name]:
            raise ValueError(f"冻结包不匹配：{name}")
        return joblib.load(file)

    if "rows" in doc:
        rows = doc["rows"]
        jc = bundle("jc_big5_lin_avg.joblib")
        ww = bundle("ww_win_dd_ens.joblib")
        if doc["feature_cols"] != list(jc["feature_cols"]) or doc["feature_cols"] != list(ww["feature_cols"]):
            raise ValueError("早盘特征列顺序与冻结包不一致")
        if packages.resolve() == DEFAULT_ADDONS_DIR.resolve() and doc["feature_cols"] != WW_55_COLS:
            raise ValueError("早盘特征列顺序与现役合同不一致")
        if not rows:
            if doc["jc"]["parlays"] or doc["ww"]["picks"]:
                raise ValueError("空赛程存在推荐")
            return 0
        prior = np.array([r["prior7"] for r in rows], float)
        features = np.array([r["features"] for r in rows], np.float32)
        pj = score_jc_probs(prior, features, jc)
        pw = score_ww_probs(prior, features, ww)
        for key, probs in (("p7_jc", pj), ("p7_ww", pw)):
            np.testing.assert_allclose(probs, [r[key] for r in rows], atol=1e-10, rtol=0)
        by_id = {r["match_id"]: p for r, p in zip(rows, pj)}
        parlay = build_jc_parlays_rule_b([dict(r, p7=by_id[r["match_id"]].tolist()) for r in doc["jc_inputs"]])
        main_ids = set(doc.get("main_ids") or [])
        picks = select_ww_win_dd_v2([dict(r, p7=p.tolist()) for r, p in zip(rows, pw)],
                                      v33_early_main_ids=main_ids or None)
        if parlay != doc["jc"]["parlays"] or picks != doc["ww"]["picks"]:
            raise ValueError("早盘推荐不一致")
        return len(rows)

    pack = bundle("zc_leadgen_base.joblib")
    p = zc_calibrate(np.array(doc["base"], float), np.array(doc["features"], float), pack)
    expected = np.array([row if row is not None else [np.nan]*3 for row in doc["probs"]], float)
    np.testing.assert_allclose(p, expected, atol=1e-10, rtol=0, equal_nan=True)
    probs = [tuple(row) if np.isfinite(row).all() else None for row in p]
    # 兼容旧 1024/4096 冻结包与新 1296/6144 冻结包，严格按包内 rule 复算。
    zc_rule = pack.get("rule") or {}
    rj9_budget = int(zc_rule.get("rj9_budget", 1024))
    rj9_max_slips = int(zc_rule.get("rj9_max_slips", 4))
    sfc14_budget = int(zc_rule.get("sfc14_budget", 4096))
    r9 = solve_rj9_multi_rects(probs, budget_yuan=rj9_budget, max_slips=rj9_max_slips)
    r14 = solve_sfc14_rect1(probs, budget_yuan=sfc14_budget)
    decision = doc["decision"]
    for plan, key, threshold in ((r9, "rj9", "rj9_top50_threshold"), (r14, "sfc14", "sfc14_top50_threshold")):
        issued = bool(plan and plan["p_pred"] >= pack[threshold])
        if issued != decision[key+"_recommended"] or (issued and plan != decision[key]):
            raise ValueError(f"{key} 定稿不一致")
    if decision["ref_selections"] is not None:
        rule = decision.get("reference_strategy", "A")
        refs = zc_references(probs, r9, [m["red_flags"] for m in decision["matches"]], rule) if r9 else [[] for _ in probs]
        if refs != decision["ref_selections"]:
            raise ValueError("传足参考方向不一致")
    return sum(row is not None for row in probs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="+", type=Path)
    parser.add_argument("--packages", type=Path, default=DEFAULT_ADDONS_DIR)
    args = parser.parse_args()
    for path in args.snapshots:
        print(path.name, verify(path, args.packages), "场复算一致", flush=True)

"""M3.11 五线最终决赛冻结聚合器（零重训，只读聚合 M3.06–M3.10 冻结产物）。"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from legacy.m3_05_expanded_and_history_runner import _dump

OUT_PATH = ROOT / "output/nextgen/m3_11_finalist/m3_11_freeze_card.json"
INPUTS = {
    "m3_06": ROOT / "output/nextgen/m3_06_t20/m3_06_t20_compare_summary.json",
    "m3_07": ROOT / "output/nextgen/m3_07_09_zero_retrain/m3_07_calibration_summary.json",
    "m3_08": ROOT / "output/nextgen/m3_07_09_zero_retrain/m3_08_policy_summary.json",
    "m3_09": ROOT / "output/nextgen/m3_07_09_zero_retrain/m3_09_early_live_summary.json",
    "m3_10": ROOT / "output/nextgen/m3_10_real_tickets/m3_10_real_tickets_summary.json",
    "expanded": ROOT / "output/nextgen/pre_freeze_controls/check4_expanded_ctrl_summary.json",
}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_freeze_card() -> dict[str, Any]:
    missing = [k for k, p in INPUTS.items() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"M3.11 缺少上游冻结产物：{missing}")
    data = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in INPUTS.items()}
    digests = {k: _file_sha256(p) for k, p in INPUTS.items()}

    m7, m8, m9, m10 = data["m3_07"], data["m3_08"], data["m3_09"], data["m3_10"]

    def _mean_addon(prod: str, arm: str, keys: tuple[str, ...], sub: str | None = None) -> dict[str, float]:
        out = {}
        for k in keys:
            vals = []
            for s in ("37", "101"):
                node = m10[prod][arm][s]["dev"]
                if sub:
                    node = node[sub]
                vals.append(float(node[k]))
            out[k] = round(sum(vals) / len(vals), 5)
        return out

    card = {
        "stage": "M3.11_FINALIST_FREEZE",
        "fit_count": 0,
        "input_sha256": digests,
        "locked_global_recipe": {
            "target": "TGT_UNB (unit >= 0.0)",
            "features_early": "SLIM_NO_SCHED_COACH_HIST_REF (17f)",
            "features_live": "SLIM_NO_SCHED_COACH_HIST_REF (30f)",
            "arch_big5": "A4_STD_LGBM_XGB (shared all-market)",
            "t20_route": "real_t20 (when observed) + j0/j3 (no uniform j1)",
            "early_live_linkage": "EL0_LIVE_ONLY (independent Early & Live)",
            "stress_2627_isolation": "READ_ONLY_STRICT",
        },
        "products": {
            "big5_early": {
                "recommended": "H_36M_NONE_1M + CAL0_EQUAL (rank) / CAL1_PLATT (prob) + HK_GE_080 (real-water guard)",
                "m3_07_candidates": {
                    a: m7["tracks"]["early"]["H_36M_NONE_1M"][a]["mean_dev"]
                    for a in ("CAL0_EQUAL", "CAL1_PLATT", "BLEND_DUAL_TREE", "BLEND_LGBM_ONLY")
                },
                "m3_08_policy": m8["tracks"]["early"]["H_36M_NONE_1M"]["CAL0_EQUAL"],
            },
            "big5_live": {
                "finalist_pool": {
                    hist: {
                        "CAL0_EQUAL": m7["tracks"]["live"][hist]["CAL0_EQUAL"]["mean_dev"],
                        "CAL1_PLATT": m7["tracks"]["live"][hist]["CAL1_PLATT"]["mean_dev"],
                        "BLEND_TREE75": m7["tracks"]["live"][hist]["BLEND_TREE75"]["mean_dev"],
                        "policy_cal0_hk080": m8["tracks"]["live"][hist]["CAL0_EQUAL"]["HK_GE_080"]["dev_nested_overall"],
                        "policy_platt_no_gate": m8["tracks"]["live"][hist]["CAL1_PLATT"]["NO_WATER_GATE"]["dev_nested_overall"],
                    }
                    for hist in ("H_36M_NONE_1M", "H_24M_NONE_1M", "H_36M_NONE_3M")
                },
                "m3_09_linkage_verdict": "EL0_LIVE_ONLY (EL1/EL2/EL3 all FAIL on all 3 history arms)",
            },
            "ww_win_dd": {
                arm: _mean_addon("ww_win_dd", arm, ("tickets", "hit_rate", "winning_active_day_rate", "net_units", "daily_max_drawdown"))
                for arm in ("B1_LOGIT_C05", "A1_LOGIT_C01", "A4_BLEND_LIN_LGBM")
            },
            "jc_big5_2x1": {
                arm: _mean_addon("jc_big5_2x1", arm, ("tickets", "hit_rate", "net_return_yuan", "roi", "max_drawdown_yuan"))
                for arm in ("B1_LOGIT_C05", "A1_LOGIT_C01", "A4_BLEND_LIN_LGBM")
            },
            "zc_leadgen": {
                "rj9": {
                    arm: _mean_addon("zc_leadgen", arm, ("hits", "hit_rate", "longest_no_win_streak", "net_yuan", "net_cap50k_yuan"), sub="rj9")
                    for arm in ("B1_LOGIT_C05", "A1_LOGIT_C01", "A4_BLEND_LIN_LGBM")
                },
                "sfc14": {
                    arm: _mean_addon("zc_leadgen", arm, ("hits", "hit_rate", "longest_no_win_streak", "net_yuan", "net_cap50k_yuan"), sub="sfc14")
                    for arm in ("B1_LOGIT_C05", "A1_LOGIT_C01", "A4_BLEND_LIN_LGBM")
                },
            },
        },
        "expanded_tier1_locked": {
            "early/non_big5_secondary": {"recipe": "BASE", **data["expanded"]["groups"]["early/non_big5_secondary"]["arms"]["BASE"]["dev"]["overall"]},
            "live/non_big5_secondary": {"recipe": "ADD_MASK_PLUS_LEAGUE_OH", **data["expanded"]["groups"]["live/non_big5_secondary"]["arms"]["ADD_MASK_PLUS_LEAGUE_OH"]["dev"]["overall"]},
            "early/cup": {"recipe": "BASE", **data["expanded"]["groups"]["early/cup"]["arms"]["BASE"]["dev"]["overall"]},
            "live/cup": {"recipe": "BASE", **data["expanded"]["groups"]["live/cup"]["arms"]["BASE"]["dev"]["overall"]},
            "early/uefa": {"recipe": "BASE", **data["expanded"]["groups"]["early/uefa"]["arms"]["BASE"]["dev"]["overall"]},
            "live/uefa": {"recipe": "BASE", **data["expanded"]["groups"]["live/uefa"]["arms"]["BASE"]["dev"]["overall"]},
        },
    }
    _dump(OUT_PATH, card)
    return card


def main() -> None:
    card = build_freeze_card()
    print(f"M3.11 决赛冻结卡已生成：{OUT_PATH}（上游 SHA 校验 {len(card['input_sha256'])} 项）", flush=True)


if __name__ == "__main__":
    main()

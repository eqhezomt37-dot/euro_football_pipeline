"""S1 结算黄金网格、S2 配方与来源贯通。"""
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from core import settlement as core
from products import settlement as product
from scripts import v4_clean_rebuild_6w as clean, v4_rebuild_diagnostics as diag
from scripts import v4_recipes as recipes


def outcome(fn, *args):
    try:
        return fn(*args)
    except Exception as exc:
        return type(exc), str(exc)


def test_settlement_grid():
    # 059c6af 两份独立实现的输出与异常摘要相同，防止共享函数同步漂移。
    digest = hashlib.sha256()
    count = 0
    for name in ("settle", "settle_theoretical"):
        for value in range(-10, 11):
            for i in range(-64, 65):
                for side in ("over", "under"):
                    args = value, i / 8, side
                    result = outcome(getattr(core, name), *args)
                    assert result == outcome(getattr(product, name), *args), (name, args)
                    if isinstance(result, tuple):
                        result = result[0].__name__ + ":" + result[1]
                    digest.update((result + "\n").encode())
                    count += 1
    assert count == 10836
    assert digest.hexdigest() == "fb7b52c1f23c66eb2fe866b90ba9607e58580c8475aefbc4910f1415010a3626"


def test_standalone_core_import():
    # 模拟仅 code/ 可见的直接脚本入口，隔离 pytest 注入的仓库路径。
    subprocess.run([sys.executable, "-B", "-c",
                    "from core.settlement import settle; assert settle(2, 2.25) == '半输'"],
                   cwd=clean.ROOT / "code", env=dict(os.environ, PYTHONPATH=""), check=True)


def test_registry_and_receipts():
    locked = recipes.V4_LOCKED_51F_31W
    anchor = recipes.V4_REBUILD_6W[clean.ARMS[0]]
    assert locked["heads"] == [[["goal", "corner", "card"], 36], [["card"], 36]]
    assert locked["card_override"]["model"] == "C_resid_reg_xgb"
    assert anchor["card_override"] is None and anchor["heads"] == [[["goal", "corner"], 48], [["card"], 36]]
    assert recipes.FEATURES_51 == [c for c in clean.LIVE if c not in clean.old.DROP]
    assert recipes.META == clean.dual.META
    assert recipes.DUAL == {family: prior for prior, family in clean.dual.MEMBERS}
    assert "water_edge_eff" not in recipes.V4_DIAGNOSTICS["R0_market_only"]["features"]
    source = {"files": {"rows.parquet": "test"}, "schema": clean.STRICT}
    for spec in [locked, *recipes.V4_REBUILD_6W.values(), *recipes.V4_DIAGNOSTICS.values()]:
        assert spec["features"] and spec["provenance"] == recipes.PROVENANCE_COLS
        assert set(spec["priors"]) >= {"lightgbm", "xgboost"}
        assert spec["seeds"] == list(clean.old.SEEDS)
        assert spec["policy"] == dict(ev_gt=.10, hk_min=.70, days=60, quantile=.70, cap=.30)
        assert {m for markets, months in spec["heads"] if months > 0 for m in markets} == set(diag.MARKETS)
    for arm in (*clean.ARMS, *diag.ARMS):
        if arm in clean.ARMS:
            ident = clean.identity(arm, "test", False, True, source, clean.LIVE + list(clean.DYNAMIC))
            hashes = ident["dependencies"]
        else:
            ident = diag.identity(arm, 1., False, "test", source, "strict", False)
            hashes = ident["code"]
        assert hashes["v4_recipes.py"] == clean.dual.code_sha(recipes.__file__)
        assert json.loads(json.dumps(ident)) == ident
        assert ident["recipe"]["priors"] == ident["priors"]
    assert clean.prior_recipe(clean.ARMS[2]) == dict(recipes.DUAL, catboost=clean.THEORY)
    assert clean.prior_recipe(clean.ARMS[3]) == dict.fromkeys(recipes.DUAL, clean.EMPIRICAL)
    assert clean.prior_recipe(clean.ARMS[4]) == dict.fromkeys(["lightgbm", "xgboost", "catboost"], "none")


def test_provenance_through_selection():
    # 同一波次分别放入真 tick、整场含代理、非 tick 三组双边报价。
    t = pd.Timestamp("2024-11-04T10:00Z")
    rows = []
    for j in range(3):
        for side in ("over", "under"):
            rows.append(dict(match_id=np.int64(2**31+j), market_key="goal_ft", kind="total",
                line=2.5, side_tag=side, mcat="goal", is_half=False, is_star=False,
                opportunity_key=f"{j}-{side}", season="2024-25", sales_day="2024-11-04",
                decision_at=t, kickoff_utc=t+pd.Timedelta(minutes=20), label_available_at=t+pd.Timedelta(hours=3),
                eligible=True, legal_mask=17, hk_odds=.8, unit=1., pure_unit=1., pnl_w=.8, hit=True,
                unbeaten=True, team_played_min=8, price_origin="observed", quote_bookmaker="Bet365",
                has_crown_parent=False, has_titan_close_parent=j==1, fixture_uses_close_proxy=j==1,
                quote_price_kind="titan_close_backfill" if j==2 else "observed_tick",
                referee_valid=j!=2, evidence_scope="test", partition="evaluation"))
    z = pd.DataFrame(rows)
    p = np.tile([[.2, 0., 0., 0., .8], [.8, 0., 0., 0., .2]], (3, 1))
    pkt = diag.packet_meta(z)
    pkt[diag.P] = p
    replay = diag.gate.replay_frame(pkt, p)
    fields = [c for c in recipes.PROVENANCE_COLS if c in z]
    pd.testing.assert_frame_equal(replay[fields], z[fields])
    pool, selected = diag.replay(pkt, "observed_only")
    assert pool.match_id.tolist() == [2**31, 2**31]
    packet = z[[c for c in clean.META if c in z]].copy()
    packet["base_hk"] = packet.hk_odds
    packet[["base_"+c for c in clean.P]] = p
    for picks in (selected, clean.policy_packet(packet)["observed_only"]):
        assert picks.match_id.tolist() == [2**31]
        pd.testing.assert_frame_equal(picks[fields].reset_index(drop=True), z[fields].iloc[:1])

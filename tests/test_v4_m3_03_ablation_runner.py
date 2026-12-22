"""历史删族配方不再固化成现役宽度；保留缩放、独立模型和家族约束。"""
import json
import polars as pl
import pytest

from legacy.m3_03_feature_ablation import fit_fold_scaler, transform_fold, register_ablation_group
from test_v4_research_base import cells


def test_missing_mask_scaler_uses_train_rows_only(tmp_path, monkeypatch):
    # 用 oracle 自身完整冻结规范构造历史输入并通过真实加载器；不动现役草案或放松协议。
    from legacy import m3_03_feature_ablation as oracle, m3_protocol
    archived = tmp_path / "frozen_protocol.json"
    archived.write_text(json.dumps(m3_protocol._SCHEMA),encoding="utf-8")
    monkeypatch.setattr(oracle, "load_protocol", lambda: m3_protocol.load_protocol(archived))
    fold = pl.DataFrame({
        "fixture_id": pl.Series([11, 12, 13], dtype=pl.Int64),
        "season": ["2023-24", "2023-24", "2024-25"],
        "phase": ["train", "train", "val"],
        "signal": [1.0, 3.0, 1000.0],
    })
    scaler = fit_fold_scaler(fold.filter(pl.col("phase") == "train"), ("signal",))
    assert scaler.scales[0].center == 2.0
    transformed = transform_fold(fold.filter(pl.col("phase") == "val"), scaler)
    assert transformed["signal"][0] == 998.0
    assert transformed["signal__missing"][0] is False



@pytest.mark.parametrize("lane",["big5_early","big5_live"])
def test_full_xgb_control_is_one_model_without_changing_other_cells(lane):
    grid=cells(product_id=lane)
    (control,) = [c for c in grid if c.feature_set=="Full" and c.model=="xgboost"]
    assert sum(c.model=="xgboost" for c in grid)==2
    assert len({c.cell_sha256 for c in grid}) == len(grid) == 6
    assert all(c.scope_sha256 == control.scope_sha256 for c in grid)


def test_feature_family_drops_are_disjoint_and_explicit():
    names=("signal","ref","odds","coach")
    families={name:(name,) for name in names}
    arms=(("B1",None),("no_ref","ref"),("no_odds","odds"),("no_coach","coach"))
    group=register_ablation_group("screen",product="big5_live",baseline_features=names,
                                  family_features=families,arms=arms)
    assert group.arms[0].features == names
    for arm in group.arms[1:]:
        assert tuple(x for x in names if x!=arm.drop_family) == arm.features
    with pytest.raises(ValueError):
        register_ablation_group("bad",product="big5_live",baseline_features=names,
                                family_features={**families,"ref":("odds",)},arms=arms)


@pytest.mark.parametrize("track,expected", [("early",(43,34,24,17)),("live",(54,45,37,30))])
def test_historical_full_to_slim_family_identity(track, expected):
    """只锁历史 parity 配方；Research Base 仍独立对比 Full / Slim，绝不默认选胜者。"""
    from model.core.feature_sets import get_feature_set
    from dataprep.features.unified_feature_builder import FEATURES
    core,domains=get_feature_set(f"V3_3_{track.upper()}_CLEAN")
    full=set(core).union(*domains.values())
    sched_coach=set("rest_days_dir games_7d_dir games_14d_dir fifa_callups_dir fifa_starters_dir fifa_longhaul_dir fifa_mins_dir new_coach_w5_dir continuity_w_dir".split())
    hist=set("margin_mean margin_sharpe margin_r3 tgt_margin_sharpe line_adv tgt_unit_mean is_max100 r3_unit_min".split())
    if track=="early":
        hist.update(("tgt_margin_mean","tgt_vs_hist_gap"))
    ref=set("ref_cards_bayes ref_cards_r5 ref_home_bias_dir ref_fouls_bayes card_ref_inter ref_mkt_unit card_clash_edge".split())
    slim=list(FEATURES[track])
    stages=[full,full-sched_coach,full-sched_coach-hist,full-sched_coach-hist-ref]
    assert tuple(map(len,stages))==expected and stages[-1]==set(slim)
    assert len(set(slim))==len(slim) and all(b<a for a,b in zip(stages,stages[1:]))


def test_market_slice_top_quarter_uses_own_rows():
    from infrastructure.eval_protocol import score_diagnostics
    rows={"goals":([.9,.8,.2,.1],[1,0,0,1]),"corners":([.1,.2,.3,.4],[1,1,1,0]),
          "cards":([.5,.4,.3,.2],[1,1,0,0])}
    assert {m:score_diagnostics(p,y,[len(y)//4])["top_k_mean"][1] for m,(p,y) in rows.items()}=={
        "goals":1.,"corners":0.,"cards":1.}

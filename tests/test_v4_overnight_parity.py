"""研究行保留用于训练；可售标记须和冻结 cutover 在当前波、成熟历史一致。"""
import numpy as np
import pandas as pd
import pytest

from products.policy import _FIVE_P, _LiveReplay, mirror_five_state
from scripts.v4_rebuild_sale_eligibility import prepare_sale_pool
from verification.live_cutover import decide, recipe


def _pair(day, fid, market, referee, ev, eligible=True):
    at = pd.Timestamp(day + "T12:00Z")
    rows = []
    for side, score in (("over", ev), ("under", -ev)):
        rows.append(dict(match_id=np.int64(fid), mcat=market, market_key=market+"_line",
                         kind="total", side_tag=side, is_star=0, price_origin="observed",
                         line=2.5, hk_odds=.9, legal_mask=17, unit=1. if side=="over" else -1.,
                         eligible=eligible, referee_valid=referee, team_played_min=6, ev_unit=score,
                         decision_at=at, kickoff_utc=at+pd.Timedelta(minutes=20),
                         label_available_at=at+pd.Timedelta(minutes=170),
                         **dict(zip(_FIVE_P, [(1-score)/2, 0., 0., 0., (1+score)/2]))))
    return rows


def test_research_and_frozen_selection_match_without_deleting_training_rows():
    # 高分无裁判牌既不能占本场首选，也不能抬高历史阈值；上游已拒绝的另一场不得复活。
    fid = 3_000_000_001
    older = _pair("2026-09-05", fid, "card", "0", .93)
    current = (_pair("2026-09-08", fid+1, "card", "0", .84)
               + _pair("2026-09-08", fid+1, "goal", "0", .29)
               + _pair("2026-09-08", fid+2, "card", "1", .9, eligible=False))
    raw = pd.DataFrame(older + current, index=[12, 16, 22, 33, 44, 55, 66, 77])
    checked = prepare_sale_pool(raw)
    assert len(checked) == len(raw) and checked.match_id.dtype == np.dtype("int64")
    assert checked.unit.tolist() == raw.unit.tolist()
    assert checked.eligible.tolist() == [False]*4 + [True]*2 + [False]*2
    no_source_flag = prepare_sale_pool(raw.drop(columns="eligible"))
    assert no_source_flag.eligible.tolist()[-2:] == [True, True]
    # 冻结线上、向量重放使用同一阈值设定和已成熟历史；以原始机会另算权威线上结果。
    rid, cfg = recipe()
    at = raw.decision_at.max()
    online = raw.assign(model_recipe_id=rid, opportunity_key=checked.opportunity_key.to_numpy())
    real, meta = decide(online[online.decision_at.eq(at)], pd.DataFrame(),
                        online[online.decision_at.lt(at)], [], dict(release=rid, cfg=cfg), at)
    mirror = mirror_five_state(checked)
    sel = cfg["selection"]
    replay = _LiveReplay(mirror, ev_floor=sel["ev_min"], water_min=sel["exec_water_min"])
    key = (sel["history_days"], sel["q_quantile"], None)
    picks, _ = replay.run([key], cap_mode=sel["cap_mode"], cap_ratio=sel["cap_ratio"])[key]
    assert meta["waves"][0]["q_threshold"] is None
    assert list(zip(picks.match_id, picks.opportunity_key)) == list(zip(real.match_id, real.opportunity_key))
    assert list(zip(real.match_id, real.market_key)) == [(fid+1, "goal_line")]


@pytest.mark.parametrize("bad", ["absent", None, False, "unknown"])
def test_undeclared_or_unknown_referee_is_not_a_sellable_legacy_default(bad):
    data = pd.DataFrame(_pair("2026-09-08", 3_000_000_001, "card", "1", .4))
    if bad == "absent":
        data = data.drop(columns="referee_valid")
    else:
        data = data.assign(referee_valid=bad)
    with pytest.raises(ValueError, match="referee eligibility"):
        prepare_sale_pool(data)


def test_nullable_source_eligibility_cannot_be_silently_laundered():
    data = pd.DataFrame(_pair("2026-09-08", 3_000_000_001, "goal", "1", .4))
    data["eligible"] = pd.Series([True, pd.NA], dtype="boolean")
    with pytest.raises(ValueError, match="non-boolean eligibility"):
        prepare_sale_pool(data)
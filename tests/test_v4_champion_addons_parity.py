"""离线合成对照；不读取真实底表或模型包。"""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json

import numpy as np
import pytest

from model.heads.goal_margin import WW_55_COLS
from bases.addons_parity import (
    WW, JC, MatchResult, OfficialTicketCash, compare_p2, export_55f, replay_p2, rescore_p1, settle_selected, summarize,
)

D = datetime(2025, 10, 11, 11, tzinfo=timezone.utc)
LATER = D + timedelta(days=1)
MID = 2**53 + 7
P = [.01, .01, .01, .04, .20, .30, .43]


def recipes():
    out = {}
    for p, clock, head, cols, target, n in [
            ("big5_early", "early_1900", "big5_early", ["a"], "y_unb", 2),
            ("big5_live", "live_t20", "big5_live", ["b"], "y_unb", 2),
            (WW, "early_1900", "ww_ensemble_55f", WW_55_COLS, "goal_margin", 7),
            (JC, "early_1900", "jc_linear_55f", WW_55_COLS, "goal_margin", 7),
            ("zc_leadgen", "sale_end_minus_180m", "zc_linear_5f", list("abcde"), "1x2", 3)]:
        out[p] = dict(clock=clock, model_id=p, predictor=head, feature_cols=list(cols),
                      key_dtypes={"match_id":"int64"}, target=target, n_classes=n,
                      bundle_sha256=("b" if p == JC else "a") * 64)
    return out


def sample(product):
    lane = "ww" if product == WW else "jc"
    archive = dict(hash=recipes()[product]["bundle_sha256"], as_of=D.isoformat(),
                   feature_cols=list(WW_55_COLS), rows=[], jc_inputs=[])
    archive[lane] = {}
    batch = []
    for i in range(2):
        row = dict(match_id=str(MID+i), league="英超", round_no=6, features=[None]+[.5]*54,
                   prior7=P.copy(), p7=P.copy(), kickoff_bjt="2025-10-11T22:00:00+08:00",
                   kickoff_utc="2025-10-11T14:00:00+00:00", ah_line=-1.5, b365_h=1.50,
                   b365_a=4.25, b365_d=3.75, odds_collected_at=(D-timedelta(minutes=2)).isoformat())
        row["p7_"+lane] = P.copy()
        archive["rows"].append(row)
        q = dict(match_num_str=str(i+1), sell_status="1", league_abbr="英超", match_date="2025-10-11",
                 snapshot_time_bjt="2025-10-11 18:57:00", had_h=1.50)
        batch.append(q)
        archive["jc_inputs"].append({**row, **q})
    return archive, batch


@pytest.mark.parametrize("p", [WW, JC])
def test_independent_ordered_55f_export(p):
    a, _ = sample(p)
    blob, receipt = export_55f(a, recipes(), p)
    assert sha256(blob).hexdigest() == receipt["table_sha256"] and receipt["n_classes"] == 7
    assert json.loads(blob)["rows"][0]["match_id"] == MID
    assert export_55f(a, recipes(), p)[0] == blob
    a["rows"][0]["features"][1] = 1.
    assert export_55f(a, recipes(), p)[0] != blob
    for mutate in ("16f", "swapped", "duplicate_id", "wrong_bundle", "bad_prob"):
        bad = deepcopy(a)
        if mutate == "16f": bad["feature_cols"] = WW_55_COLS[:16]
        if mutate == "swapped": bad["feature_cols"].reverse()
        if mutate == "duplicate_id": bad["rows"][1]["match_id"] = str(MID)
        if mutate == "wrong_bundle": bad["hash"] = "8"*64
        if mutate == "bad_prob": bad["rows"][0]["p7"] = [0.]*7
        with pytest.raises(ValueError): export_55f(bad, recipes(), p)


def test_actual_jc_head_replay_and_keyed_disagreement():
    a, _ = sample(JC)
    theta = np.zeros(2+55*3)
    theta[0] = 1
    bundle = dict(feature_cols=WW_55_COLS, med=np.zeros(55), sd=np.ones(55), mu=np.zeros(55),
                  thetas={"test":theta})
    def check():
        return rescore_p1(a, recipes(), JC, bundle=bundle, bundle_bytes_sha256=a["hash"])
    assert check()["differing_ids"] == []
    a["rows"][1]["prior7"] = list(reversed(P))
    assert check()["differing_ids"] == [np.int64(MID+1)]


def test_ww_archive_selection_and_changed_key():
    a, _ = sample(WW)
    _, tickets = replay_p2(a, recipes(), WW)
    assert [t["match_id"] for t in tickets] == [MID, MID+1]
    assert all(isinstance(t["match_id"], np.int64) and t["option"]=="win_home" for t in tickets)
    assert not any(compare_p2(WW, tickets, tickets).values())
    t2 = deepcopy(tickets)
    t2[0]["prob"] -= .01
    assert compare_p2(WW, tickets, t2)["changed"] == [((MID, "win_home"),)]
    a["rows"][0]["odds_collected_at"] = LATER
    with pytest.raises(ValueError): replay_p2(a, recipes(), WW)


@pytest.mark.parametrize("opt,score,hit", [
    ("dd_home", (2,1), True), ("dd_home", (1,2), False), ("dd_home", (0,0), True),
    ("dd_away", (1,2), True), ("dd_away", (2,1), False), ("win_away", (0,1), True)])
def test_true_ww_double_draw_and_unknown_cash(opt, score, hit):
    r = settle_selected(WW, dict(match_id=MID, option=opt), ticket_id=123, season="2025-26",
                        results={MID:MatchResult(MID,LATER,score)}, decision_at=D, as_of=LATER,
                        ww_stake_cents=10000)
    assert r["hit"] is hit and r["cash_status"]=="UNKNOWN" and r["net_cents"] is None
    s = summarize(WW,[r])
    assert s["hit_day_rate"] == float(hit) and s["net_profitable_day_rate"] is None


def test_ww_daily_financial_win_is_not_any_hit():
    rows = []
    for i, score, outcome, gross in [(0,(1,0),"won",15000),(1,(0,0),"lost",0)]:
        cash = OfficialTicketCash(123+i,f"receipt:{i}",LATER,outcome,gross)
        rows.append(settle_selected(WW,dict(match_id=MID+i, option="win_home"), ticket_id=123+i,
                    season="2025-26", results={MID+i:MatchResult(MID+i,LATER,score)},
                    decision_at=D, as_of=LATER, ww_stake_cents=10000,cash=cash))
    s = summarize(WW,rows)
    assert s["hit_day_rate"] == 1 and s["net_profitable_day_rate"] == 0
    assert s["max_day_drawdown_cents"] == 5000


def test_jc_rule_b_r5_had_ticket_accounting():
    a, batch = sample(JC)
    _, tickets = replay_p2(a,recipes(),JC,sporttery_batch=batch)
    assert len(tickets) == 1
    t = tickets[0]
    assert t["combined_odds"] == 2.25 and all(l["option"] == "had_h" for l in t["legs"])
    assert t["legs"][0]["match_id"].dtype == np.int64
    args = dict(ticket_id=242, season="2025-26", decision_at=D, as_of=LATER,
                results={j:MatchResult(j,LATER,(1,0)) for j in (MID,MID+1)})
    r = settle_selected(JC,t,**args)
    assert r["quoted_gross_cents"] == 225000 and r["cash_status"]=="UNKNOWN"
    cash = OfficialTicketCash(242,"official:242",LATER,"won",225000)
    r = settle_selected(JC,t,**args,cash=cash)
    s = summarize(JC,[r])
    assert r["stake_cents"] == 100000 and s["daily_net_cents"] == {"2025-10-11":125000}
    args["results"][MID] = MatchResult(MID,LATER,cancelled=True)
    assert settle_selected(JC,t,**args)["net_cents"] is None
    with pytest.raises(ValueError): settle_selected(JC,dict(legs=[t["legs"][0]]*2),**args)
    a["rows"][0]["round_no"] = 4
    assert not replay_p2(a,recipes(),JC,sporttery_batch=batch)[1]


@pytest.mark.parametrize("bad",["late","wrong_sp","after_cutoff","no_batch","fractional_line","duplicate_no"])
def test_jc_rejects_bad_provenance(bad):
    a, q = sample(JC)
    if bad == "late": q[0]["snapshot_time_bjt"] = "2025-10-12 10:00:00"
    if bad == "wrong_sp": q[0]["had_h"] = 1.7
    if bad == "after_cutoff": a["as_of"] = "2025-10-11T10:56:00+00:00"
    if bad == "no_batch": q = []
    if bad == "duplicate_no": q[0]["match_num_str"] = q[1]["match_num_str"]
    if bad == "fractional_line": q[0]["hhad_goal_line"] = a["jc_inputs"][0]["hhad_goal_line"] = -1.25
    with pytest.raises(ValueError): replay_p2(a,recipes(),JC,sporttery_batch=q)


def test_hhad_requires_real_price_and_adjusted_score():
    a, q = sample(JC)
    for saved, price in zip(a["jc_inputs"], q):
        for d in (saved,price):
            d.update(had_h=None,hhad_h=1.5,hhad_goal_line=-1)
    ticket = replay_p2(a,recipes(),JC,sporttery_batch=q)[1][0]
    assert [l["option"] for l in ticket["legs"]] == ["hhad_h"]*2
    r = settle_selected(JC,ticket,ticket_id=7,season="2025-26",decision_at=D,as_of=LATER,
                        results={j:MatchResult(j,LATER,(1,0)) for j in (MID,MID+1)},
                        cash=OfficialTicketCash(7,"official",LATER,"lost",0))
    assert r["hit"] is False and r["net_cents"] == -100000


def test_missing_ww_stake_not_a_free_unit():
    r = settle_selected(WW, dict(match_id=MID, option="dd_home"), ticket_id=8, season="2025-26",
                        decision_at=D,as_of=LATER,results={MID:MatchResult(MID,LATER,(2,1))})
    assert r["hit"] and r["stake_cents"] is None and r["cash_status"] == "UNKNOWN"


def test_native_ww_selector_true_double_ping_not_single_draw():
    a, _ = sample(WW)
    for r in a["rows"]:
        r.update(ah_line=-.25, lh_mkt=1.4, la_mkt=1.2, b365_eh_h1_draw=4.0,
                 p7=[.02,.03,.04,.40,.40,.07,.04])
        r["p7_ww"] = r["p7"]
    t = replay_p2(a,recipes(),WW)[1]
    assert len(t)==2 and all(s["option"]=="dd_home" and s["prob"]==.8 for s in t)


def test_jc_refuses_shared_bundle_and_swapped_ticket_predictions():
    a, q = sample(JC)
    rec = recipes()
    rec[WW]["bundle_sha256"] = a["hash"]
    with pytest.raises(ValueError): export_55f(a,rec,JC)
    a["jc_inputs"][0]["p7_jc"] = list(reversed(P))
    with pytest.raises(ValueError): replay_p2(a,recipes(),JC,sporttery_batch=q)


@pytest.mark.parametrize("score", [(0, 0), (1, 0), (0, 2), None])
def test_core_ticket_receipts_match_archived_oracle(score):
    from dataclasses import asdict
    from bases import addons_parity as core
    from legacy import m3_10_real_ticket_contract as archived

    result = MatchResult(MID, LATER, score, cancelled=score is None)
    common = dict(ticket_id=MID, season="2025-26", decision_at=D, as_of=LATER)
    ww = dict(**common, leg=core.Leg(MID, "dd_home"), result=result, stake_cents=10000)
    jc = dict(**common, legs=(core.Leg(MID, "had_h"), core.Leg(MID+1, "had_a")),
              results=(result, MatchResult(MID+1, LATER, (0, 1))))
    assert asdict(core.settle_ww(**ww)) == asdict(archived.settle_ww(**ww))
    assert asdict(core.settle_jc(**jc)) == asdict(archived.settle_jc(**jc))


def test_jc_same_frozen_components_do_not_depend_on_iteration_order():
    """同一双平腿的两档报价互换序列位置，不是票面或报价身份发生变化。"""
    from dataclasses import replace
    from decimal import Decimal
    from bases.addons_parity import Quote

    def leg(mid, option, markets):
        return dict(match_id=mid, option=option, prob=.75, odds=1.5,
                    frozen_quotes=tuple(Quote(f"{mid}:{k}", mid, k, Decimal("1.50"), D) for k in markets))

    expected = [dict(legs=[leg(MID, "double_draw", ("had_d", "hhad_d")),
                           leg(MID+1, "had_h", ("had_h",))], p_hit=.5, ev=.2, combined_odds=2.25)]
    actual = deepcopy(expected)
    target = actual[0]["legs"][0]
    quotes = target["frozen_quotes"][::-1]
    target["frozen_quotes"] = quotes
    assert not any(compare_p2(JC, expected, actual).values())
    target["frozen_quotes"] = (replace(quotes[0], receipt_id="another-tick"), quotes[1])
    assert compare_p2(JC, expected, actual)["changed"]

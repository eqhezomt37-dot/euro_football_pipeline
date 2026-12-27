"""跨包决策红线。在内存里走真实入口；不能用合成测试替代生产回放。"""
import ast
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import os
import sqlite3
import subprocess
import sys

import numpy as np
import pandas as pd
import polars as pl
import pytest

from bases.addons_parity import JC, compare_p2, replay_p2
from bases.zc_parity import reconcile
from dataprep.all20_pool import ALL_20_MARKETS, build_all20_pool, water_ledgers
from dataprep.clock import DecisionContext, DecisionRun, ScheduleVersion, guard_research_season
from dataprep.odds import V31_WATER_KAPPAS, effective_line
from dataprep.features import unified_feature_builder as builder
from dataprep.features.features_asof import build_asof_features, truncate_history
from dataprep.features.features_asof_batch import build_asof_features_batch
from infrastructure.contracts import validate_product_recipes
from prediction import model_adapters
from products.settlement import settle_contract_unit, settlement_pnl

# 复用合成输入构造器，而不调用另一测试冒充独立验收。
from test_v4_all20_pool import row, frame
import test_v4_champion_addons_parity as jc_data
import test_v4_champion_zc_parity as zc_data
from test_v4_features_asof_batch import _fixture, _frame, START
from test_v4_m1_market_recipe_contracts import recipes
from test_v4_m1_static_contracts import LAYERS, ROOT, scan_source
from test_v4_unified_feature_builder import smoke_pair, _tiny_feature_case


def test_market_pool_and_actual_water_keep_the_origin():
    assert len(ALL_20_MARKETS) == 20 and "btts" not in ALL_20_MARKETS
    with pytest.raises(ValueError):
        build_all20_pool(frame(row("btts")))
    p = build_all20_pool(frame(row("away_card_ft"),row("goal_line")))
    original = p.with_columns(pl.lit("HW").alias("settlement"))
    totals = water_ledgers(original)
    assert totals["real_quote"] == totals["derived_star"] == {"rows":2,"hk_units":Decimal(".865")}
    assert totals["total"]["hk_units"] == Decimal("1.73")
    with pytest.raises(ValueError):
        water_ledgers(original.drop("price_source"))


@pytest.mark.parametrize("role", ["fit","calibrate","select_params","promote"])
@pytest.mark.parametrize("alias", ["2026-27","26/27","2026/2027","26-2027"])
def test_exposed_season_cannot_be_relabelled(alias, role):
    with pytest.raises(ValueError, match="stress-only"):
        guard_research_season(season=alias,role=role,fixture_at=datetime(2025,10,1,tzinfo=timezone.utc))


@pytest.mark.parametrize("line,unit,cash", [(1.5,1.,.8),(1.75,.5,.4),(2.,0.,0.),(2.25,-.5,-.5),(2.5,-1.,-1.)])
def test_regular_time_and_hk_are_separate_ledgers(line, unit, cash):
    facts={"actual_home_score":1,"actual_away_score":1,"extra_time_home_score":4,"penalty_away_score":5}
    decision={"mcat":"goal","kind":"total","side_tag":"over","is_half":False,"exec_line":line,"hk_odds":.8}
    pure = settle_contract_unit(facts,decision,decision)[0]
    assert pure == unit and settlement_pnl(np.array([pure]),np.array([.8])).item() == cash


@pytest.mark.parametrize("lane,patch", [
    ("big5_early", {"clock":"live_t20"}), ("big5_live", {"model_id":"frozen:big5_early"}),
    ("ww_win_dd", {"n_classes":3}), ("jc_big5_2x1", {"predictor":"ww_ensemble_55f"}),
    ("zc_leadgen", {"feature_cols":list("abcd")}),
])
def test_five_recipes_cannot_substitute_for_one_another(lane,patch):
    bundle=recipes()
    validate_product_recipes(bundle)
    bundle[lane].update(patch)
    with pytest.raises(ValueError):
        validate_product_recipes(bundle)


def test_no_new_history_execution_or_unapproved_runtime_edges():
    files=[ROOT/"football_cli.py",*(p for name in LAYERS for p in (ROOT/name).rglob("*.py"))]
    for p in [*ROOT.glob("m3_*.py"),*(ROOT/"legacy").rglob("m3_*.py")]:
        slot=p.stem.split("_")[1]
        assert not slot.isdecimal() or int(slot)<13, p
    # 基线仍有四处旧导入桥。按路径与调用表达式精确计数，只能删除、不能复制/扩展。
    from collections import Counter
    allowed=Counter({
        ("dataprep/backfill_fixtures.py","sys.path.insert(0, str(CODE_DIR))"):1,
        ("dataprep/odds.py","sys.path.insert(0, str(shared_code))"):1,
        ("dataprep/features/unified_feature_builder.py","sys.path.insert(0, str(ROOT))"):1,
        ("dataprep/features/unified_feature_builder.py","sys.path.insert(0, str(ROOT / 'code'))"):1,
    })
    seen=Counter()
    for p in files:
        src=p.read_text(encoding="utf-8-sig")
        tree=ast.parse(src)
        assert not scan_source(src), p
        for n in ast.walk(tree):
            if isinstance(n,(ast.Import,ast.ImportFrom)):
                imports = ([n.module or ""] if isinstance(n,ast.ImportFrom) else [a.name for a in n.names])
                assert all(name.partition(".")[0]!="legacy" for name in imports),(p,n.lineno)
            if not isinstance(n,ast.Call):
                continue
            f=ast.unparse(n.func)
            if f.startswith("sys.path.") and f.rsplit(".",1)[1] in {"insert","append","extend"}:
                seen[(p.relative_to(ROOT).as_posix(),ast.unparse(n))]+=1
            dtypes=([n.args[0]] if f.endswith(".astype") and n.args else [])+[k.value for k in n.keywords if k.arg=="dtype"]
            assert all(ast.unparse(dtype) not in ("int","'int'") for dtype in dtypes),(p,n.lineno)
    assert not seen-allowed,seen-allowed


def test_cli_caps_threads_and_adapters_use_the_same_seed(monkeypatch):
    names=("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS")
    code=f'import football_cli,os; print(tuple(os.environ[n] for n in {names!r}))'
    proc=subprocess.run([sys.executable,"-B","-c",code],cwd=ROOT,env={**os.environ,**dict.fromkeys(names,"4")},
                        capture_output=True,text=True,check=True)
    assert proc.stdout.strip()==str(("1",)*4)
    # 检查实际估计器参数；不依赖树模型运行速度。
    # CatBoost 是可选依赖；用记录型替身验证构造参数，不把此项报告为真实拟合。
    from types import SimpleNamespace
    class CatProbe:
        def __init__(self, **params):
            self.params = params
        def fit(self, *args, **kwargs):
            return self
        def get_params(self):
            return self.params
    monkeypatch.setitem(sys.modules, "catboost", SimpleNamespace(CatBoostRegressor=CatProbe))
    for adapter,seed_key,thread_key in ((model_adapters.LogisticAdapter(),"random_state","n_jobs"),
                                        (model_adapters.LightGBMAdapter(),"random_state","n_jobs"),
                                        (model_adapters.XGBoostAdapter(),"random_state","n_jobs"),
                                        (model_adapters.CatBoostAdapter(),"random_seed","thread_count")):
        fake_x=[[0.],[1.],[.1],[.9]]
        a=adapter.fit(fake_x,[0,1,0,1],[1.]*4,seed=73)
        assert a.estimator.get_params()[seed_key]==73
        assert a.estimator.get_params()[thread_key]==1


def test_label_key_pass_is_not_feature_parity(smoke_pair):
    actual,frozen=smoke_pair
    tolerances=dict.fromkeys(builder.FEATURES["early"],0.)
    ids=actual.match_id
    assert builder._compare_frozen(actual,"early",ids,feature_tolerances=tolerances)["status"]=="FEATURE_PARITY"
    name=next(iter(tolerances))
    for changed in (1.,np.nan):
        moved=actual.copy()
        moved.loc[0,name]=changed
        assert builder._compare_frozen(moved,"early",ids)["status"]=="LABEL_KEY_PASS"
        with pytest.raises(ValueError):
            builder._compare_frozen(moved,"early",ids,feature_tolerances=tolerances)


@pytest.mark.parametrize("reverse",[False,True])
def test_same_tick_without_main_line_evidence_is_not_chosen_by_order(reverse):
    matches=pd.DataFrame([dict(match_id=np.int64(2**32-1),kickoff_utc="2024-01-01T13:00:00Z")])
    ticks=[dict(line=line,over=1.9,under=1.8,recorded_at="2024-01-01T12:00:00Z") for line in (2.25,2.5)]
    with sqlite3.connect(":memory:") as conn:
        conn.execute("create table fixture_odds_history (fixture_id integer,market text,bookmaker text,ticks_json text,is_complete integer)")
        conn.execute("insert into fixture_odds_history values (?,?,'bet365',?,1)",(2**32-1,"goalline",json.dumps(ticks[::-1] if reverse else ticks)))
        with pytest.raises(ValueError):
            builder._quotes(conn,matches,"live")


def test_row_maturity_source_is_selected_not_inferred_from_column():
    fixtures=_frame([_fixture(1,-200,"A","B",end=-197),_fixture(2,-70,"B","A"),
                     _fixture(3,4,"A","C",status="scheduled")])
    hist,src=truncate_history(fixtures,START)
    assert dict(hist.select("fixture_id","history_ready_source").iter_rows())=={1:"explicit_end_ts",2:"floor_150min_proxy"}
    assert src=="floor_150min_proxy"
    single=build_asof_features(fixtures,target_fixture_id=3,decision_at=START)
    batch=build_asof_features_batch(fixtures,requests=[(3,START)])[0]
    assert single["label_ready_source"]==batch["label_ready_source"]=="floor_150min_proxy"


def test_frozen_t20_uses_schedule_and_every_source_clock():
    conn,matches,_=_tiny_feature_case()
    conn.close()
    matches=matches.assign(raw_json="{}",label_ready_at="2024-01-01T20:00:00Z",is_stress_2627=False)
    early="2023-12-31T12:00:00Z"; cutoff="2024-01-01T11:40:00Z"; late="2024-01-01T11:40:01Z"
    s=dict(schedule_id="f1",kickoff_at="2024-01-01T12:00:00Z",available_at=early,source_at=early)
    rec=dict(match_id=int(matches.iloc[-1].match_id),market_raw="goalline",direction="over",line=2.5,hk_odds=.9,
             bookmaker="book",quote_id="tick",price_source="real_quote",recorded_at=cutoff,available_at=cutoff,
             schedule=s,features={f:dict(value=None,source_id="record",available_at=early) for f in builder.FEATURES["live"]})
    got=builder._strict_live_table(matches,[rec])
    assert got["quote_source"].item()=="real_t20"
    assert pd.Timestamp(got["cutoff_utc"].item())==pd.Timestamp(cutoff)
    assert got[list(builder.FEATURES["live"])].isna().all().all()
    for field in ("quote","feature","schedule"):
        bad=deepcopy(rec)
        if field=="feature": next(iter(bad["features"].values()))["available_at"]=late
        elif field=="schedule": bad["schedule"]["available_at"]=late
        else: bad["available_at"]=late
        with pytest.raises(ValueError):
            builder._strict_live_table(matches,[bad])


def test_jc_quote_identity_drift_or_missing_not_equal_to_verified():
    archive,batch=jc_data.sample(JC)
    _,tickets=replay_p2(archive,jc_data.recipes(),JC,sporttery_batch=batch)
    assert not any(compare_p2(JC,tickets,tickets).values())
    changed=deepcopy(tickets)
    leg=changed[0]["legs"][0]; quote,*rest=leg["frozen_quotes"]
    leg["frozen_quotes"]=(replace(quote,receipt_id=quote.receipt_id+"-other"),*rest)
    assert compare_p2(JC,tickets,changed)["changed"]
    del leg["frozen_quotes"]
    assert compare_p2(JC,tickets,changed)["identity_unverified"]


def test_zc_scope_bound_to_official_season_not_fixture_dates():
    for season,scope in [("2025-26","DEV"),("2026-27","STRESS_ONLY")]:
        issue=replace(zc_data.issue(),official_season=season)
        manifest=issue.export()["manifest"]
        assert manifest["official_season"]==season and manifest["scope"]==scope
        rows=zc_data.settle(zc_data.plan(issue),zc_data.official(issue),season=season)
        assert {(r["official_season"],r["scope"]) for r in rows}=={(season,scope)}
        assert reconcile(rows,[{k:v for k,v in r.items() if k!="scope"} for r in rows])["status"]!="MATCH"
    with pytest.raises(ValueError):
        zc_data.settle(zc_data.plan(issue),zc_data.official(issue),season="2025-26")


def test_coverage_counts_all_ordered_zero_bins_against_independent_row_scan():
    domains=("big5","non_big5","cup","uefa","national")
    table=pd.DataFrame([("big5",builder.SEASONS[-1],"goal_line")]*2+
                       [("cup",builder.SEASONS[0],"corner_line"),("cup",None,"corner_line")],
                       columns=["domain","season","market"])
    got=builder._coverage_counts(table,domains)
    market_order=("1x2","asian_handicap","goal_line","corner_line","corner_asian","card_line",
                  "card_asian","asian_handicap_half","goal_line_half","corner_line_half")
    expected=[(d,s,m,sum((dom,season,market)==(d,s,m) for dom,season,market in table.itertuples(index=False,name=None)))
              for d in domains for s in builder.SEASONS for m in market_order]
    assert len(expected)==400
    assert [(d,s,m,n) for d,seasons in got.items() for s,mks in seasons.items() for m,n in mks.items()]==expected


def test_history_means_keep_source_order_and_last_five():
    home=[(1e16,-1.),(1.,3.),(-1e16,10.),(2.,2.),(.1,.2),(.3,.7)]
    away=list(reversed(home))
    got=builder._history_means(home,away)
    for actual,rows in zip(got,(home,away,home[-5:],away[-5:]),strict=True):
        np.testing.assert_array_equal(actual,np.mean(rows,axis=0))
    assert builder._history_means([],away) is None

# E1：冻结学习参数，而不是把新赛季的已知世界冻结在 Dev 结束日。
_E1_AT = datetime(2026, 9, 15, 12, tzinfo=timezone.utc)
_E1_ID = np.int64(4_267_814_230)


def _e1_history(kickoff, end):
    # 历史比赛与被预测比赛隔日；大 ID 明确走有符号 int64。
    return pl.DataFrame({
        "fixture_id": [_E1_ID - 1, _E1_ID], "status": ["finished", "scheduled"],
        "kickoff_utc": [kickoff, _E1_AT + timedelta(days=3)], "actual_end_at": [end, None],
        "home_team": ["A", "A"], "away_team": ["B", "B"],
    }, schema_overrides={"fixture_id": pl.Int64})


@pytest.fixture
def e1_live():
    kickoff = _E1_AT + timedelta(minutes=20)
    previous = _E1_AT - timedelta(days=1)
    schedule = ScheduleVersion(_E1_ID, "frozen", kickoff, previous, previous)
    context = DecisionContext("big5_live", "live_t20", _E1_ID, _E1_AT, "tick", schedule)
    matches = pd.DataFrame([dict(match_id=_E1_ID, league_id=np.int64(8), league="英超", domain="big5",
                                 season="2026-27", is_stress_2627=True, raw_json="{}",
                                 label_ready_at=(kickoff + timedelta(minutes=150)).isoformat(),
                                 hg=2, ag=1, hc=4, ac=2, hy=0, ay=0, hr=0, ar=0)])
    record = dict(match_id=int(_E1_ID), market_raw="goalline", direction="over", line=2.5, hk_odds=.9,
                  bookmaker="book", quote_id="tick", price_source="real_quote",
                  recorded_at=_E1_AT.isoformat(), available_at=_E1_AT.isoformat(),
                  schedule=dict(schedule_id=schedule.schedule_id, kickoff_at=kickoff.isoformat(),
                                source_at=previous.isoformat(), available_at=previous.isoformat()),
                  features={key: dict(source_id=key, value=None, available_at=previous.isoformat())
                            for key in builder.FEATURES["live"]})
    return context, matches, record


def test_stress_mature_state_updates_rolling_features():
    kickoff = _E1_AT - timedelta(days=2)
    rows = _e1_history(kickoff, kickoff + timedelta(hours=2))
    guard_research_season(role="read_only_stress", season="2026-27", fixture_at=_E1_AT)
    events = pl.DataFrame({"fixture_id": [_E1_ID - 1], "home_team": ["A"], "away_team": ["B"],
                           "h_g90": [3.], "a_g90": [1.]}, schema_overrides={"fixture_id": pl.Int64})
    before, after = [build_asof_features(rows, target_fixture_id=_E1_ID, decision_at=t, event_metrics=events)
                     for t in (kickoff - timedelta(minutes=1), _E1_AT)]
    assert before["history_fixture_ids"] == [] and before["has_ev11_mask"] == 0.
    assert after["history_fixture_ids"] == [_E1_ID - 1] and after["has_ev11_mask"] == 1.
    assert after["ev11_rate_edge"] == after["ev11_r5_edge"] == 2.
    assert after["label_ready_source"] == "explicit_end_ts"


def test_stress_future_result_never_enters_features():
    # 事后表已有完赛记录；预测时等价于根本没有这一场。
    kickoff = _E1_AT + timedelta(days=1)
    rows = _e1_history(kickoff, kickoff + timedelta(hours=2))
    with_future = build_asof_features(rows, target_fixture_id=_E1_ID, decision_at=_E1_AT)
    target_only = rows.filter(pl.col("fixture_id") == _E1_ID)
    assert with_future["history_fixture_ids"] == []
    assert with_future == build_asof_features(target_only, target_fixture_id=_E1_ID, decision_at=_E1_AT)


def test_stress_finished_but_unavailable_rejected(e1_live):
    # 完赛状态不代替显式结束时钟或 150 分钟地板。
    for kick_minutes, end_minutes in ((-300, 1), (-149, -35)):
        rows = _e1_history(_E1_AT + timedelta(minutes=kick_minutes), _E1_AT + timedelta(minutes=end_minutes))
        history, _ = truncate_history(rows, _E1_AT)
        assert history.is_empty()
        assert build_asof_features(rows, target_fixture_id=_E1_ID, decision_at=_E1_AT)["history_fixture_ids"] == []
    # 实际到达时间由逐特征快照核验，不能用早已完赛代替已收到。
    _, matches, record = e1_live
    record["features"]["ev11_rate_edge"].update(value=1., available_at=(_E1_AT + timedelta(seconds=1)).isoformat())
    with pytest.raises(ValueError, match="future feature evidence: ev11_rate_edge"):
        builder._strict_live_table(matches, [record])


def test_stress_frozen_dev_parameters_allow_forward_features():
    guard_research_season(role="read_only_stress", fixture_at=_E1_AT, season="2026-27")
    # 22/23–25/26 冻结的大小球系数 2.42 不随当前赛季报价重估。
    params = V31_WATER_KAPPAS.copy()
    for over, under, expected in ((1.8, 2.2, 2.621), (2.2, 1.8, 2.379)):
        assert effective_line(2.5, over, under, "goal_line", kappas=V31_WATER_KAPPAS) == pytest.approx(expected)
    assert V31_WATER_KAPPAS == params


@pytest.mark.parametrize("role", ["fit", "train", "calibrate"])
def test_stress_learning_forbidden(role):
    with pytest.raises(ValueError, match="stress-only"):
        guard_research_season(role=role, season="2026-27", fixture_at=_E1_AT)


@pytest.mark.parametrize("role", ["tune", "select_params", "promote"])
def test_stress_performance_feedback_forbidden(role):
    with pytest.raises(ValueError, match="stress-only"):
        guard_research_season(role=role, season="2026-27", fixture_at=_E1_AT)


def test_late_execution_keeps_planned_inputs(e1_live):
    context, matches, record = e1_live
    run = DecisionRun(context, executed_at=_E1_AT + timedelta(minutes=5))
    got = builder._strict_live_table(matches, [record])
    assert pd.Timestamp(got["cutoff_utc"].item()) == run.context.decision_at == context.kickoff_at - timedelta(minutes=20)
    assert run.context.decision_at < run.executed_at < context.kickoff_at
    assert got["quote_source"].item() == "real_t20" and got["is_stress_2627"].item()
    record["available_at"] = run.executed_at.isoformat()
    with pytest.raises(ValueError, match="quote identity, price or availability"):
        builder._strict_live_table(matches, [record])


def test_late_execution_cannot_relabel_historical_t20(e1_live):
    context, _, _ = e1_live
    with pytest.raises(ValueError, match="exceeds frozen schedule's true T-20"):
        replace(context, decision_at=_E1_AT + timedelta(seconds=1))


# 同一个事前已知赛程，检验候选到达前缀，而不把全日排序当成因果算法。
@pytest.mark.parametrize("density", [False, True], ids=["fixed_cap", "frozen_schedule"])
def test_live_published_prefix_survives_future_scores_and_added_fixtures(density):
    from test_v4_policy import ONLINE_AT, online, online_row

    early = [online_row(20, 0, .25), online_row(21, 0, .1)]
    middle = [online_row(30, 60, .30)]
    later = [online_row(40, 150, .40), online_row(41, 150, .50)]
    opts = {"cap": 2, "hard_cap": 2}
    if density:
        plan = [ONLINE_AT + pd.Timedelta(minutes=m) for m in (0, 0, 60, 150, 150)]
        opts.update(schedule={"2025-02-01": plan}, density_per_slot=2, dynamic_quality=True)
    reference, ref_meta = online(early, **opts)
    assert reference["opportunity_key"].tolist() == ["pick-20", "pick-21"]
    for future in (middle, middle + later, [dict(r, ev_unit=99999.) for r in middle + later]):
        actual, meta = online(early + future, **opts)
        assert actual["opportunity_key"].tolist() == reference["opportunity_key"].tolist()
        pd.testing.assert_frame_equal(actual.reset_index(drop=True), reference.reset_index(drop=True))
        assert not meta["is_hindsight_oracle"]
        assert meta["waves"][0]["threshold"] == ref_meta["waves"][0]["threshold"]


def test_live_one_per_fixture_irrevocable_across_waves_and_bjt_noon():
    from test_v4_policy import online, online_row

    # UTC 03:58/03:59/04:00 是北京 11:58/11:59/12:00。
    # 同一冻结开球时点的候选，先到波次胜出后不可被后到的同场高分顶替。
    rows = [online_row(5, -481, .5, "best", decision_at=pd.Timestamp("2025-02-01T03:58Z")),
            online_row(5, -481, .4, "peer", decision_at=pd.Timestamp("2025-02-01T03:58Z")),
            online_row(5, -481, .9, "late", decision_at=pd.Timestamp("2025-02-01T03:59Z")),
            online_row(6, -481, .7, "other", decision_at=pd.Timestamp("2025-02-01T03:59Z")),
            online_row(7, -480, .3, "new-day", decision_at=pd.Timestamp("2025-02-01T04:00Z"))]
    picks, _ = online(rows, cap=2)
    assert picks["opportunity_key"].tolist() == ["best", "other", "new-day"]
    assert [str(x)[:10] for x in picks["sales_day"]] == ["2025-01-31", "2025-01-31", "2025-02-01"]
    one, _ = online(rows, cap=1)
    assert one["opportunity_key"].tolist() == ["best", "new-day"]


def test_prior_positive_q25_uses_strict_maturity_cutoff_not_future_or_ineligible_ev():
    from test_v4_policy import ONLINE_AT, online, online_row

    past = ONLINE_AT - pd.Timedelta(minutes=1)
    hist = [online_row(1, -1440, .2, label_available_at=past),
            online_row(2, -1440, .6, label_available_at=past),
            online_row(3, -1440, .99, label_available_at=ONLINE_AT),
            online_row(4, -1440, .98, label_available_at=ONLINE_AT + pd.Timedelta(hours=1)),
            online_row(5, -1440, .01, eligible=False, label_available_at=past),
            online_row(6, -1440, -.1, label_available_at=past)]
    current = [online_row(7, 0, .35)]
    for high in (.98, 10000.):
        hist[3]["ev_unit"] = high
        picked, info = online(current, history=pd.DataFrame(hist))
        assert picked["match_id"].tolist() == [7]
        assert info["waves"][0]["q25"] == pytest.approx(.30)  # [.2,.6]
    diagnostics, info = online(current, history=pd.DataFrame(hist), history_maturity="prior_waves",
                               history_ev_floor=0.0)
    assert info["waves"][0]["q25"] == pytest.approx(.50)  # [.2,.6,.99,10000]
    assert diagnostics.empty


def test_history_reference_is_invariant_to_future_labels_results_and_input_order():
    from test_v4_policy import ONLINE_AT, online, online_row

    ready = ONLINE_AT - pd.Timedelta(minutes=1)
    prior = [online_row(80 + i, -500, score, label_available_at=ready, opportunity_key=f"h{i}")
             for i, score in enumerate((.2, .4, .6, .8))]
    current = [online_row(1, 0, .7), online_row(2, 60, .9)]
    future = [online_row(90, 180, .99, label_available_at=ONLINE_AT + pd.Timedelta(days=10),
                         actual_result="home")]
    base, base_meta = online(current, history=pd.DataFrame(prior))
    expanded, expanded_meta = online(current, history=pd.DataFrame(prior + future))
    shuffled, shuffled_meta = online(current[::-1], history=pd.DataFrame(prior[::-1]))
    assert base["opportunity_key"].tolist() == expanded["opportunity_key"].tolist()
    assert base["opportunity_key"].tolist() == shuffled["opportunity_key"].tolist()
    for other in (expanded_meta, shuffled_meta):
        assert [w["history_keys_sha256"] for w in other["waves"]] == [
            w["history_keys_sha256"] for w in base_meta["waves"]]
        assert [w["q_threshold"] for w in other["waves"]] == [
            w["q_threshold"] for w in base_meta["waves"]]


def test_empty_cold_start_and_schedule_statuses_never_fabricate_a_pick():
    from test_v4_policy import ONLINE_AT, online, online_row

    assert online([])[0].empty
    cols = [online_row(1, 0, .99, status="cancelled"), online_row(2, 0, .99, status="postponed"),
            online_row(3, 60, .01, status="rescheduled"), online_row(4, 60, .02, status="scheduled")]
    got, _ = online(cols, cap=4, ev_min=.02)
    assert got.empty  # 即使容量充足，也不填满空位
    rows = [online_row(3, 60, .4, status="rescheduled", decision_at=ONLINE_AT + pd.Timedelta(minutes=60)),
            online_row(4, 60, .9, status="scheduled", decision_at=ONLINE_AT + pd.Timedelta(minutes=61))]
    selected, meta = online(rows, ev_min=.02)
    assert selected["match_id"].tolist() == [3]  # 原赛程迟到不能伪装成严格 T-20
    assert meta["waves"][0]["q25"] is None and meta["waves"][0]["threshold"] == pytest.approx(.02)


def test_hindsight_oracle_requires_explicit_opt_in_and_can_replace_first_wave():
    from test_v4_policy import online, online_row

    rows = [online_row(1, 0, .12), online_row(2, 60, .99)]
    live, ordinary = online(rows, cap=1)
    oracle, diagnostic = online(rows, cap=1, oracle_hindsight=True)
    assert (live["match_id"].tolist(), oracle["match_id"].tolist()) == ([1], [2])
    assert ordinary["is_hindsight_oracle"] is False and diagnostic["is_hindsight_oracle"] is True


def test_live_only_released_snapshot_and_strictly_earlier_mature_wave_can_contribute():
    from test_v4_policy import ONLINE_AT, online, online_row

    # 同一候选重复投递不占额、不改变历史分位。修订行晚到 1 秒，不能回写本波。
    first = online_row(1, 0, .6, available_at=ONLINE_AT,
                       label_available_at=ONLINE_AT + pd.Timedelta(hours=3))
    pending = online_row(3, 180, .99, status="rescheduled",
                         available_at=ONLINE_AT + pd.Timedelta(hours=3, seconds=1))
    rows = [first, first.copy(), pending,
            online_row(2, 180, .35, available_at=ONLINE_AT + pd.Timedelta(hours=3)),
            online_row(4, 240, .4, available_at=ONLINE_AT + pd.Timedelta(hours=4))]
    picks, meta = online(rows, cap=4)
    assert picks["match_id"].tolist() == [1, 2]
    assert [w["q25"] for w in meta["waves"]] == [None, None, .6]


def test_live_q25_label_arrival_cannot_bypass_150_minute_maturity_floor():
    from test_v4_policy import ONLINE_AT, online, online_row

    # 历史赛程 T+20 开球、T+120 比分可得，但业务成熟地板仍为 T+170。
    hist = pd.DataFrame([online_row(1, 0, .6, label_available_at=ONLINE_AT + pd.Timedelta(minutes=120)),
                         online_row(2, 0, 100., label_available_at=ONLINE_AT)])
    for minute in (169, 170, 171):
        picks, meta = online([online_row(3, minute, .4)], history=hist)
        expected = None if minute <= 170 else .6
        assert meta["waves"][0]["q25"] == expected
        assert picks.empty == (minute > 170)


def test_live_q50_hard8_uses_only_mature_history_and_never_replaces_issued_picks():
    from test_v4_policy import ONLINE_AT, online, online_row

    past = ONLINE_AT - pd.Timedelta(minutes=1)
    # .99 在首波恰到截点，仅可影响后波；未观测到成熟时间的记录永不入样。
    history = pd.DataFrame([online_row(90 + i, -1440, ev, label_available_at=ready)
                            for i, (ev, ready) in enumerate(((.25, past), (.75, past),
                                                            (.99, ONLINE_AT), (999., pd.NaT)))])
    opts = dict(history=history, q_quantile=.5, cap=8, hard_cap=8)
    first = [online_row(i, 0, .5) for i in range(1, 10)]
    prefix, before = online(first, **opts)
    picks, meta = online(first + [online_row(10, 60, 1000.)], **opts)
    assert prefix.match_id.tolist() == list(range(1, 9))
    pd.testing.assert_frame_equal(picks, prefix, check_exact=True)
    assert meta["waves"][0] == before["waves"][0]
    assert [w["q_threshold"] for w in meta["waves"]] == [.5, .75]
    assert meta["q_threshold"] == .75 and meta["waves"][1]["remaining_before"] == 0


def test_early_capacity_is_one_planned_batch_with_one_actual_cutoff():
    from test_v4_policy import online, online_row

    planned = pd.Timestamp("2025-02-01T11:00Z")
    at = planned - pd.Timedelta(minutes=5)
    rows = [online_row(1, 0, .3, decision_at=at), online_row(2, 60, .9, decision_at=at)]
    picks, meta = online(rows, mode="early_batch", cap=1)
    assert picks.match_id.tolist() == [2]
    (wave,) = meta["waves"]
    assert (wave["batch_id"], wave["decision_at"]) == (planned, at)
    # 分散的 18:55 与 18:59 不能作为两个不可撤销批次提前用完一个名额。
    later = dict(rows[1], decision_at=planned - pd.Timedelta(minutes=1))
    for candidates, history in (([rows[0], later], None), ([rows[0]], pd.DataFrame([later]))):
        with pytest.raises(ValueError, match="one decision_at"):
            online(candidates, mode="early_batch", cap=1, history=history)
    # 即使业务批次锚在 19:00，也绝不消费 18:55 之后才到达的高分。
    late_input = dict(rows[1], available_at=at + pd.Timedelta(seconds=1))
    on_time = dict(rows[0], available_at=at)
    assert online([on_time, late_input], mode="early_batch", cap=1)[0].match_id.tolist() == [1]


def test_early_actual_cutoff_cannot_move_capacity_across_bjt_noon():
    from test_v4_policy import online, online_row

    noon = pd.Timestamp("2025-02-01T04:00Z")
    row = online_row(2, 0, .9, decision_at=noon)
    _, info = online([row], mode="early_batch")
    assert info["waves"][0]["sales_day"] == "2025-02-01"
    with pytest.raises(ValueError, match="sales_day"):
        online([dict(row, decision_at=noon - pd.Timedelta(seconds=1))], mode="early_batch")


def test_empty_external_and_self_rolling_history_need_no_identity():
    from test_v4_policy import ONLINE_AT, online, online_row

    past = online_row(10, -1440, .4, label_available_at=ONLINE_AT - pd.Timedelta(minutes=1))
    rows = [past, online_row(20, 0, .5)]
    for row in rows:
        del row["model_id"]
    self_picks, self_meta = online(rows, history=None, model_id=None, warmup_action="no_action")
    empty_picks, empty_meta = online(rows, history=pd.DataFrame(), model_id=None, warmup_action="no_action")
    assert self_picks.match_id.tolist() == [20]
    assert [w["history_n"] for w in self_meta["waves"]] == [0, 1]
    pd.testing.assert_frame_equal(empty_picks, self_picks, check_exact=True)
    assert empty_meta == self_meta

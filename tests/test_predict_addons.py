"""首波三大新增产品线核心业务规则与不变量离线单测。"""
from __future__ import annotations

from datetime import date
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.pipelines import predict_addons as mod


def test_jc_parlays_rule_b_no_single_draw_and_cap1():
    cands = [
        {
            "match_id": "101", "round_no": 4, "league": "英超",  # 前 4 轮必须停推
            "home_team": "A", "away_team": "B", "kickoff_bjt": "2026-12-12T20:00",
            "p7": [0.02, 0.05, 0.08, 0.15, 0.25, 0.25, 0.20],
            "had_h": 1.60, "had_d": 3.80, "had_a": 5.00, "hhad_goal_line": "-1", "hhad_h": 2.60, "hhad_d": 3.50, "hhad_a": 2.20,
        },
        {
            "match_id": "201", "round_no": 12, "league": "英超",
            "home_team": "主1", "away_team": "客1", "kickoff_bjt": "2026-12-12T20:30",
            "p7": [0.02, 0.05, 0.08, 0.22, 0.30, 0.20, 0.13],
            "had_h": 1.55, "had_d": 3.90, "had_a": 5.20, "hhad_goal_line": "-1", "hhad_h": 2.55, "hhad_d": 3.40, "hhad_a": 2.25,
        },
        {
            "match_id": "202", "round_no": 12, "league": "西甲",
            "home_team": "主2", "away_team": "客2", "kickoff_bjt": "2026-12-12T23:00",
            "p7": [0.03, 0.05, 0.09, 0.20, 0.28, 0.21, 0.14],
            "had_h": 1.52, "had_d": 4.00, "had_a": 5.50, "hhad_goal_line": "-1", "hhad_h": 2.50, "hhad_d": 3.50, "hhad_a": 2.30,
        },
        {
            "match_id": "203", "round_no": 12, "league": "意甲",
            "home_team": "主3", "away_team": "客3", "kickoff_bjt": "2026-12-13T01:00",
            "p7": [0.03, 0.05, 0.09, 0.20, 0.28, 0.21, 0.14],
            "had_h": 1.20, "had_d": 5.00, "had_a": 9.00, "hhad_goal_line": "-1", "hhad_h": 1.70, "hhad_d": 3.80, "hhad_a": 3.50,
        },
    ]
    parlays = mod.build_jc_parlays_rule_b(cands)
    assert len(parlays) >= 1
    used_ids = set()
    for p in parlays:
        assert 2.00 <= p["combined_odds"] <= 2.70
        assert p["p_hit"] >= 0.35 and p["ev"] >= -0.08
        for leg in p["legs"]:
            assert leg["match_id"] != "101"  # R4 停推
            assert leg["odds"] >= 1.25  # 1.20 必须被拒
            assert leg["option"] not in ("had_d", "hhad_d")  # 绝无单平
            assert leg["match_id"] not in used_ids  # cap = 1 零复场
            used_ids.add(leg["match_id"])


def test_ww_win_dd_dedup_and_b365_haircut_guard():
    cands = [
        # 场 301：V3.3 早盘已主推，胜单必须被去重，但双平不去重
        {
            "match_id": "301", "round_no": 10, "league": "英超",
            "home_team": "曼城", "away_team": "切尔西", "kickoff_bjt": "2026-12-12T23:00",
            "ah_line": -1.0, "lh_mkt": 1.85, "la_mkt": 0.95,
            "b365_h": 1.55, "b365_d": 4.20, "b365_a": 5.20,
            "p7": [0.02, 0.04, 0.06, 0.28, 0.36, 0.16, 0.08],  # p_win=0.60, p_dd_h=0.64
        },
        # 场 302：未在 V3.3 早盘主推中，胜单正常入选
        {
            "match_id": "302", "round_no": 10, "league": "德甲",
            "home_team": "拜仁", "away_team": "对手", "kickoff_bjt": "2026-12-12T22:30",
            "ah_line": -1.25, "lh_mkt": 2.40, "la_mkt": 0.70,
            "b365_h": 1.48, "b365_d": 4.50, "b365_a": 6.00,
            "p7": [0.01, 0.03, 0.05, 0.18, 0.23, 0.25, 0.25],  # p_win=0.73
        },
        # 场 303：双平实盘欧让极低，触发 -0.06 折价保护闸门被拦截
        {
            "match_id": "303", "round_no": 10, "league": "西甲",
            "home_team": "主", "away_team": "客", "kickoff_bjt": "2026-12-12T23:00",
            "ah_line": -0.75, "lh_mkt": 1.65, "la_mkt": 0.95,
            "b365_h": 1.75, "b365_d": 3.60, "b365_a": 4.50,
            "b365_eh_h1_draw": 2.40,  # 明显低于估算导致折价超 -0.06
            "p7": [0.03, 0.05, 0.08, 0.30, 0.35, 0.13, 0.06],
        },
    ]
    # 默认不拦截早盘重叠场胜单；显式传入 v33_early_main_ids 仅用于历史快照复算
    picks_default = mod.select_ww_win_dd_v2(cands)
    by_id_default = {p["match_id"]: p for p in picks_default}
    assert by_id_default["301"]["kind"] == "双平"
    assert by_id_default["302"]["kind"] == "胜负" and by_id_default["302"]["option"] == "win_home"
    assert "303" not in by_id_default

    # 302 在早盘重叠时：默认保留胜单，仅显式传去重集才拦截（防未来误回退硬去重）
    picks_no_dedup = mod.select_ww_win_dd_v2([cands[1]])
    assert len(picks_no_dedup) == 1 and picks_no_dedup[0]["kind"] == "胜负"
    picks_legacy = mod.select_ww_win_dd_v2(cands, v33_early_main_ids={"301", "302"})
    by_id = {p["match_id"]: p for p in picks_legacy}
    assert by_id["301"]["kind"] == "双平"
    assert by_id["301"]["odds_source"] == "bet365_eh_calibrated"
    assert "302" not in by_id
    assert "303" not in by_id


def test_tm_absences_json_roundtrip_idempotent(tmp_path):
    """验证 TM 伤停快照 JSON 导出/导入单事务幂等，不重复堆行。"""
    import sqlite3
    from ingest import sync_absences_tm as sat

    src_db = tmp_path / "src.sqlite3"
    dst_db = tmp_path / "dst.sqlite3"
    out_json = tmp_path / "delta.json"
    with sqlite3.connect(src_db) as c:
        sat.ensure_table(c)
        sat.save_snapshot(
            c, "2026-12-14", "英超", "injury",
            [{"tm_player_id": "1001", "player_name": "P1", "club_name": "Arsenal", "tm_club_id": "11"}],
            {"11": "team_ars"}, {}, "2026-12-14T14:00:00Z",
        )
        payload = sat.export_latest_json(c, out_json, leagues=["英超"])
    assert payload["snapshot_date"] == "2026-12-14" and len(payload["rows"]) == 1

    with sqlite3.connect(dst_db) as c:
        sat.ensure_table(c)
        s1 = sat.import_absences_json(c, out_json)
        s2 = sat.import_absences_json(c, out_json)
        cnt = c.execute("SELECT COUNT(*) FROM tm_absences_snapshot").fetchone()[0]
    assert s1["rows"] == 1 and s2["rows"] == 1 and cnt == 1


def test_zc_window_solvers_red_flags_and_prize_eval():
    assert mod.in_zc_golden_window(date(2026, 9, 15)) is True
    assert mod.in_zc_golden_window(date(2026, 5, 10)) is True
    assert mod.in_zc_golden_window(date(2026, 5, 11)) is False
    assert mod.in_zc_golden_window(date(2026, 9, 14)) is False

    # 红灯标签只对热门场 (>=55%) 生效
    flags = mod.compute_zc_red_flags((0.62, 0.22, 0.16), tot_line=2.25, elo_diff=-50.0)
    assert "低大小球闷战(<=2.25)" in flags
    assert mod.compute_zc_red_flags((0.45, 0.30, 0.25), tot_line=2.0) == []

    probs14 = [(0.65, 0.20, 0.15)] * 9 + [(0.40, 0.32, 0.28)] * 5
    rj9 = mod.solve_rj9_multi_rects(probs14, budget_yuan=1024, max_slips=4)
    sfc14 = mod.solve_sfc14_rect1(probs14, budget_yuan=4096)
    assert rj9 is not None and rj9["stake_yuan"] <= 1024 and 1 <= rj9["slip_count"] <= 4
    assert sfc14 is not None and sfc14["stake_yuan"] <= 4096 and len(sfc14["selections"]) == 14

    # 核算命中：全部命中首选项 + 取消场 *
    res14 = ["3"] * 13 + ["*"]
    ev = mod.evaluate_zc_hits(res14, rj9, sfc14, rj9_amount=1500.0, sfc_first_amount=100000.0, sfc_second_amount=2000.0)
    assert ev["all_finished"] is True
    assert ev["rj9_hits"] >= 1 and ev["rj9_payout_yuan"] >= 1500.0
    assert ev["sfc_first_hits"] >= 1 and ev["sfc_payout_yuan"] >= 100000.0

def test_zc_slip_probabilities():
    # 从票面独立枚举，验证单票完整覆盖与整套去重概率，包含缺盘跨场和单票回退。
    from itertools import product
    from math import prod

    probs = [(0.63, 0.22, 0.15), None] + [(0.56, 0.27, 0.17)] * 12
    for budget in (2, 1024):
        plan = mod.solve_rj9_multi_rects(probs, budget_yuan=budget)
        indices = plan["selected_indices"]
        assert 1 not in indices and len(indices) == 9
        assert (plan["slip_count"] > 1) == (budget == 1024)
        combined = {}
        for slip in plan["slips"]:
            outcomes = {row: prod(probs[i][mod.ZC_OPTS.index(code)] for i, code in zip(indices, row))
                        for row in product(*slip["selections"])}
            assert len(outcomes) == slip["bets"]
            assert round(sum(outcomes.values()), 4) == slip["p_pred"]
            combined.update(outcomes)
        assert round(sum(combined.values()), 4) == plan["p_pred"]
        assert sum(s["stake_yuan"] for s in plan["slips"]) == plan["stake_yuan"] <= budget


def test_zc_scores_and_official_override(tmp_path, monkeypatch):
    import json
    import sqlite3
    from ingest.sync_sporttery_zc import init_zc_tables

    now = mod.datetime.now(mod.BJT)
    ko = now - mod.timedelta(minutes=155)
    match = dict(match_num=1, match_name="英超", start_time=ko.date().isoformat(),
                 home_team="富勒姆", home_team_all="富勒姆", away_team="布伦特福德", away_team_all="布伦特福德")
    fx = ("英超", 42, ko.isoformat(), "Fulham", "Brentford")
    mod.bind_zc_fixtures([match], [fx, ("英超", 43, *fx[2:])])
    assert "fixture_id" not in match
    mod.bind_zc_fixtures([match], [fx, fx])
    assert match["fixture_id"] == "42"
    for status in ("scheduled", "aet", "pen", "postponed"):
        mod.update_zc_score(match, dict(id=42, status=status, goals=dict(home=0, away=0)))
        assert not match.get("result")
    db = tmp_path / "lot.sqlite3"
    with sqlite3.connect(db) as conn:
        init_zc_tables(conn)
    path = tmp_path / "zc_issue_26183.json"
    path.write_text(json.dumps(dict(draw_num="26183", status="recommended", rj9=None,
        sfc14=dict(selections=[["3"]] * 14), matches=[match]+[dict(match_num=i, result="3") for i in range(2,15)])), encoding="utf8")
    other = tmp_path / f"jc_parlay_{now.date()}.json"
    other.write_text('{"parlays":[{"result":"won"}]}', encoding="utf8")
    monkeypatch.setattr(mod, "load_keys", lambda: None)
    class FakeClient:
        def get(self, url):
            assert url == "/fixtures/42"
            return {"data": dict(id=42, status="finished", goals=dict(home=2, away=0))}
    monkeypatch.setattr(mod, "Client", lambda *a, **kw: FakeClient())
    mod.settle_addons(lottery_db=db, snapshots_dir=tmp_path, check_zc=True)
    doc = json.loads(path.read_text(encoding="utf8"))
    assert doc["matches"][0]["full_score"] == "2:0"
    assert doc["settlement"]["official"] is False and doc["settlement"]["sfc_first_hits"] == 1
    assert json.loads(other.read_text())["parlays"][0]["result"] == "won"
    with sqlite3.connect(db) as conn:
        conn.executemany("INSERT INTO zc_issue_matches (draw_num,match_num,result,full_score) VALUES ('26183',?,?,?)",
                         [(1,"0","0:1")]+[(i,"3","1:0") for i in range(2,15)])
    mod.settle_zc(db, tmp_path)
    doc = json.loads(path.read_text(encoding="utf8"))
    assert doc["settlement"]["official"] and doc["matches"][0]["result"] == "0"
    assert doc["settlement"]["sfc_second_hits"] == 1 and doc["settlement"]["sfc_payout_yuan"] is None
    assert mod.evaluate_zc_hits(["3"]*14, None, None)["prize_tier_label"] == "本期轮空"

def test_zc_issue_uses_pre_cutoff_markets_and_elo(tmp_path, monkeypatch):
    """只有俱乐部场次时也要保留初盘，不能用未来赔率或当日 Elo。"""
    import json
    import sqlite3
    import pytest
    import numpy as np
    import pandas as pd
    from ingest.sync_sporttery_zc import init_zc_tables

    lot, main = tmp_path / "lot.db", tmp_path / "main.db"
    with sqlite3.connect(lot) as c:
        init_zc_tables(c)
        c.execute("INSERT INTO zc_onsale_issues(draw_num,sale_end_time,fetched_at) VALUES "
                  "('26182','2026-12-11 22:00:00','2026-12-11 12:00:00')")
        c.executemany("INSERT INTO zc_onsale_matches(draw_num,match_num,match_name,start_time,home_team,away_team) "
                      "VALUES ('26182',?,'英超','2026-12-12',?,?)",
                      [(1, "富勒姆", "布伦特福德")] + [(i, f"主{i}", f"客{i}") for i in range(2, 15)])
    with sqlite3.connect(main) as c:
        c.executescript("""
            CREATE TABLE upcoming_fixtures(league,fixture_id,kickoff_utc,home_team,away_team);
            INSERT INTO upcoming_fixtures VALUES ('英超',42,'2026-12-11T20:00:00+00:00','Fulham','Brentford');
            CREATE TABLE odds_snapshots(fixture_id,bookmaker,kickoff_utc,collected_at,odds_json);
            CREATE TABLE elo_club_ratings(snapshot_date,club,elo);
            INSERT INTO elo_club_ratings VALUES ('2026-12-10','Fulham',1600),('2026-12-10','Brentford',1550),
                                                 ('2026-12-11','Fulham',1900);
            CREATE TABLE elo_national_teams(team_code,team_name,aliases);
            INSERT INTO elo_national_teams VALUES ('ENG','England','');
            CREATE TABLE elo_national_matches(match_date,team1_code,team2_code,team1_elo_pre,team2_elo_pre,is_neutral);
            INSERT INTO elo_national_matches VALUES ('2026-10-01','ENG','FRA',1800,1750,0);
        """)
        initial = {"1x2":dict(home=2.1,draw=3.1,away=3.6),
                   "asian_handicap":dict(line=-0.25,home=1.9,away=1.95),
                   "goal_line":dict(line=2.5,over=1.92,under=1.98)}
        c.executemany("INSERT INTO odds_snapshots VALUES (42,'Bet365','2026-12-11T20:00:00+00:00',?,?)",
                      [("2026-12-11T10:"+t+":00+00:00",json.dumps(raw)) for t,raw in [
                          ("20",initial),("54",{"1x2":dict(home=2.,draw=3.3,away=3.7)}),
                          ("56",{"1x2":dict(home=5.,draw=3.,away=1.4)})]])
        c.execute("CREATE TABLE fixture_odds_history(fixture_id,bookmaker,market,is_complete,ticks_json)")
        ticks = [dict(recorded_at=f"2026-12-11T10:{minute}:00Z",home=h,draw=3.2,away=3.5)
                 for minute,h in [(52,2.1),(55,2.0),(56,1.5)]]
        c.execute("INSERT INTO fixture_odds_history VALUES (42,'bet365','1x2',1,?)",(json.dumps(ticks),))
    history = pd.DataFrame([dict(main_fixture_id=42,main_home="Fulham",main_away="Brentford",domain="M1",
                                 sale_end_time="2026-12-11 22:00:00",kickoff_utc=pd.Timestamp("2026-12-11T20:00:00Z"))])
    with mod.open_readonly_db(main) as conn:
        hist = mod.zc_history(conn,history).iloc[0]
    assert hist.ww_open_h==2.1 and hist.ww_h==2.0 and hist.club_elo_diff==50
    bundle = dict(med=np.zeros(5),mu=np.zeros(5),sd=np.ones(5),theta=np.r_[1.,0.,0.,0.,np.tile([.3,-.2,.1],5)])
    mod.joblib.dump(bundle,tmp_path / "zc_leadgen_base.joblib")
    monkeypatch.setattr(mod,"fetch_zc_extra_odds",lambda *a,**kw: pytest.fail("历史回放不应联网"))
    doc = mod.run_zc_issue("26182",main_db=main,lottery_db=lot,addons_dir=tmp_path,snapshots_dir=tmp_path,
                           jc_onsale_json=tmp_path / "missing.json",as_of=mod.datetime(2026,12,11,18,55,tzinfo=mod.BJT))
    row = dict(club_elo_diff=50,national_elo_diff=np.nan)
    for prefix,prices in [("ww_",[2.,3.3,3.7]),("ww_open_",[2.1,3.1,3.6])]:
        row.update(zip([prefix+k for k in "h d a ah_line ah_h ah_a total_line total_o total_u".split()],
                       prices+[-.25,1.9,1.95,2.5,1.92,1.98]))
    base,features,*_ = mod.zc_features(pd.DataFrame([row]))
    expected = mod.zc_calibrate(base,features,bundle)[0]
    assert doc["matches"][0]["fixture_id"]=="42"
    np.testing.assert_allclose(doc["matches"][0]["probs"],expected,atol=.000051)
    assert len(doc["matches"])==14 and all(m["probs"] is None for m in doc["matches"][1:])
    assert doc["rj9_reason"]==doc["sfc14_reason"]=="missing_data" and doc["status"]=="skipped_chaotic" and doc["ref_selections"] is None and doc["reference_strategy"] is None; assert (mod._norm_cn_team("伊普斯"), mod._norm_cn_team("布伦特"), mod._norm_cn_team("诺丁汉"), mod._norm_cn_team("拉科")) == ("伊普斯维奇", "布伦特福德", "诺丁汉森林", "拉科鲁尼亚")


def test_sporttery_short_name_and_prefix_fallback():
    """验证体彩简称统一走球队别名表，且同日唯一前缀兜底只匹配长度 >= 2 的严格前缀。"""
    assert mod._norm_cn_team("伯恩茅", league="英超") == "伯恩茅斯"
    assert mod._norm_cn_team("佛罗伦", league="意甲") == "佛罗伦萨"
    assert mod._norm_cn_team("勒  沃", league="德甲") == "勒沃库森"
    assert mod._is_unique_prefix_match("伊普斯", "伊普斯维奇") is True
    assert mod._is_unique_prefix_match("伊", "伊普斯维奇") is False
    assert mod._is_unique_prefix_match("伊", "伊") is False
    assert mod._is_unique_prefix_match("阿森纳", "切尔西") is False


def test_onsale_match_requires_same_league_day_and_bidirectional_uniqueness():
    """即使存在精确名，异联赛、异日和双向歧义也不能自动绑定。"""
    stamp = "2026-12-12 18:56:00"
    row = dict(league="英超", kickoff_bjt="2026-12-12T20:00:00+08:00",
               home_team="伊普斯维奇", away_team="布伦特福德")
    base = dict(snapshot_time_bjt=stamp, sell_status="1", match_date="2026-12-12",
                home_team="伊普斯", home_team_all="伊普斯维奇",
                away_team="布伦特", away_team_all="布伦特福德", league_abbr="英超")
    resolved, unmatched = mod._match_onsale_rows([row], [base], date(2026, 12, 12),
                                                  mod.datetime(2026, 12, 12, 18, 57, tzinfo=mod.BJT))
    assert resolved == {0: base} and unmatched == []

    # 精确候选优先，不因另一个可能构成前缀的在售队名而被拒绝。
    prefix_conflict = {**base, "home_team_all": "伊普斯维奇青年队", "home_team": "伊普斯"}
    resolved, unmatched = mod._match_onsale_rows([row], [base, prefix_conflict], date(2026, 12, 12),
                                                  mod.datetime(2026, 12, 12, 18, 57, tzinfo=mod.BJT))
    assert resolved == {0: base} and unmatched == [prefix_conflict]

    # 体彩简称即使只有一个字符，也由简称精确阶段处理，不走前缀兜底。
    short_exact = {**base, "home_team_all": "未映射主队全名", "home_team": "甲",
                   "away_team_all": "未映射客队全名", "away_team": "乙"}
    short_row = {**row, "home_team": "甲", "away_team": "乙"}
    resolved, unmatched = mod._match_onsale_rows([short_row], [short_exact], date(2026, 12, 12),
                                                  mod.datetime(2026, 12, 12, 18, 57, tzinfo=mod.BJT))
    assert resolved == {0: short_exact} and unmatched == []

    # 销售日批次可以覆盖次日 00:00 后开球，按比赛日对齐体彩日期。
    after_midnight = {**base, "match_date": "2026-12-13"}
    midnight_row = {**row, "kickoff_bjt": "2026-12-13T00:30:00+08:00"}
    resolved, unmatched = mod._match_onsale_rows([midnight_row], [after_midnight], date(2026, 12, 12),
                                                  mod.datetime(2026, 12, 12, 18, 57, tzinfo=mod.BJT))
    assert resolved == {0: after_midnight} and unmatched == []

    # 同一在售场也能匹配到另一条模型记录时，双向不唯一，不能靠列表顺序选中。
    duplicate_row = {**row, "home_team": "伊普斯", "away_team": "布伦特"}
    resolved, unmatched = mod._match_onsale_rows([row, duplicate_row], [base], date(2026, 12, 12),
                                                  mod.datetime(2026, 12, 12, 18, 57, tzinfo=mod.BJT))
    assert resolved == {} and unmatched == [base]

    other_league = {**base, "league_abbr": "西甲"}
    other_day = {**base, "match_date": "2026-12-13"}
    resolved, unmatched = mod._match_onsale_rows([row], [other_league, other_day], date(2026, 12, 12),
                                                  mod.datetime(2026, 12, 12, 18, 57, tzinfo=mod.BJT))
    assert resolved == {} and unmatched == [other_league, other_day]

    empty_team = {**base, "home_team": "", "home_team_all": ""}
    resolved, unmatched = mod._match_onsale_rows([row], [empty_team], date(2026, 12, 12),
                                                  mod.datetime(2026, 12, 12, 18, 57, tzinfo=mod.BJT))
    assert resolved == {} and unmatched == [empty_team]


def test_early_onsale_batch_reads_sales_day_db_not_late_latest(tmp_path):
    """晚盘 latest 被覆盖后，复算仍固定读取数据库里的早盘批次。"""
    import json
    import sqlite3

    db = tmp_path / "lottery.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE jc_onsale_snapshots (snapshot_time_bjt TEXT, match_id INTEGER, sell_status TEXT, league_abbr TEXT, match_date TEXT, home_team TEXT, away_team TEXT)")
        conn.executemany("INSERT INTO jc_onsale_snapshots VALUES (?,?,?,?,?,?,?)", [
            ("2026-12-12 18:55:00", 1, "1", "英超", "2026-12-12", "早", "盘"),
            ("2026-12-12 18:56:37", 2, "1", "英超", "2026-12-12", "锚", "点"),
        ])
    latest = tmp_path / "sporttery_onsale_latest.json"
    latest.write_text(json.dumps({"snapshot_time_bjt": "2026-12-12 19:29:00", "matches": []}), encoding="utf-8")
    batch = mod._load_onsale_batch(date(2026, 12, 12), mod.datetime(2026, 12, 12, 22, tzinfo=mod.BJT), db, latest)
    assert len(batch) == 1 and batch[0]["match_id"] == 1
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO jc_onsale_snapshots VALUES ('2026-12-12 18:56:01',3,'1','英超','2026-12-12','新','批次')")
    repeated = mod._load_onsale_batch(date(2026, 12, 12), mod.datetime(2026, 12, 12, 23, tzinfo=mod.BJT), db, latest)
    assert len(repeated) == 1 and repeated[0]["match_id"] == 1


def test_zc_solvers_invariant_across_float_and_numpy_scalars():
    """跨 Python float / np.float64 / np.float32(转float64) 数值类型，任 9 与任 14 组票结果必须完全一致。"""
    import numpy as np

    # 刻意包含多组概率和在浮点下偏离 1.0 ±1e-16 且存在多场 k=3 平局的 14 场概率。
    raw = [
        (0.4123456789012345, 0.3123456789012345, 0.2753086421975310),
        (0.5234567890123456, 0.2634567890123456, 0.2130864219753088),
        (0.3511111111111111, 0.3322222222222222, 0.3166666666666667),
        (0.3511111111111111, 0.3322222222222222, 0.3166666666666667),
        (0.6180339887498949, 0.2180339887498949, 0.1639320225002102),
        (0.4876543210987654, 0.2876543210987654, 0.2246913578024692),
        (0.3400000000000000, 0.3300000000000000, 0.3300000000000000),
        (0.3400000000000000, 0.3300000000000000, 0.3300000000000000),
        (0.5555555555555556, 0.2555555555555556, 0.1888888888888888),
        (0.4444444444444444, 0.3000000000000000, 0.2555555555555556),
        (0.3712345678901234, 0.3212345678901234, 0.3075308642197532),
        (0.3612345678901234, 0.3212345678901234, 0.3175308642197532),
        (0.5900000000000001, 0.2300000000000000, 0.1799999999999999),
        (0.4700000000000001, 0.2900000000000000, 0.2399999999999999),
    ]
    probs_py = [tuple(float(v) for v in row) for row in raw]
    probs_np64 = [tuple(np.float64(v) for v in row) for row in raw]

    assert mod.solve_rj9_rect1(probs_py, 1024) == mod.solve_rj9_rect1(probs_np64, 1024)
    assert mod.solve_rj9_multi_rects(probs_py, 1024) == mod.solve_rj9_multi_rects(probs_np64, 1024)
    assert mod.solve_sfc14_rect1(probs_py, 4096) == mod.solve_sfc14_rect1(probs_np64, 4096)

    # 同值 float32 提升至 float64 与 Python float 对比也应完全一致。
    raw32 = [tuple(np.float32(v) for v in row) for row in raw]
    probs_32_py = [tuple(float(v) for v in row) for row in raw32]
    probs_32_np64 = [tuple(np.float64(v) for v in row) for row in raw32]
    assert mod.solve_rj9_multi_rects(probs_32_py, 1024) == mod.solve_rj9_multi_rects(probs_32_np64, 1024)
    assert mod.solve_sfc14_rect1(probs_32_py, 4096) == mod.solve_sfc14_rect1(probs_32_np64, 4096)
    # 新默认预算 1296 / 6144 下跨数值类型同样必须完全一致。
    assert mod.solve_rj9_rect1(probs_py) == mod.solve_rj9_rect1(probs_np64)
    assert mod.solve_rj9_multi_rects(probs_py) == mod.solve_rj9_multi_rects(probs_np64)
    assert mod.solve_sfc14_rect1(probs_py) == mod.solve_sfc14_rect1(probs_np64)
    assert mod.solve_rj9_multi_rects(probs_32_py) == mod.solve_rj9_multi_rects(probs_32_np64)
    assert mod.solve_sfc14_rect1(probs_32_py) == mod.solve_sfc14_rect1(probs_32_np64)


def test_zc_oof_thresholds_no_in_sample_or_future_leakage():
    """传足黄金季门槛估算必须严格按赛季因果滚动，不发生样本内校准或未来期次泄漏。"""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(2026)
    rows = []
    p_base_list = []
    x_list = []
    y_list = []
    known_list = []

    # 构造 3 个赛季（2022/23 首季训练、2023/24 与 2024/25 滚动 OOF），每季 3 期（每期 14 场）。
    specs = [
        ("22101", "2022-10-10 22:00:00", "2022-10-12 10:00:00"),
        ("22102", "2022-11-10 22:00:00", "2022-11-12 10:00:00"),
        ("22103", "2023-03-10 22:00:00", "2023-03-12 10:00:00"),
        # 该期虽然截售在 2022/23 季，但开奖晚于 2023-07-01，不得进入 2023/24 训练集。
        ("22104", "2023-05-05 22:00:00", "2023-07-05 10:00:00"),
        ("23101", "2023-10-10 22:00:00", "2023-10-12 10:00:00"),
        ("23102", "2023-11-10 22:00:00", "2023-11-12 10:00:00"),
        ("23103", "2024-03-10 22:00:00", "2024-03-12 10:00:00"),
        ("24101", "2024-10-10 22:00:00", "2024-10-12 10:00:00"),
        ("24102", "2024-11-10 22:00:00", "2024-11-12 10:00:00"),
        ("24103", "2025-03-10 22:00:00", "2025-03-12 10:00:00"),
    ]
    for dn, sale_t, known_t in specs:
        for mn in range(1, 15):
            rows.append({"draw_num": dn, "match_num": mn, "sale_end_time": sale_t})
            known_list.append(known_t)
            raw_p = rng.uniform(0.15, 0.75, size=3)
            raw_p = raw_p / raw_p.sum()
            p_base_list.append(raw_p)
            x_list.append(rng.normal(0.0, 1.0, size=5))
            y_list.append(int(rng.integers(0, 3)))

    df = pd.DataFrame(rows)
    p_base = np.asarray(p_base_list, dtype=np.float64)
    X = np.asarray(x_list, dtype=np.float64)
    ok = np.ones(len(df), dtype=bool)
    y = np.asarray(y_list, dtype=int)
    known = pd.Series(known_list)

    rj9_base, sfc14_base = mod.compute_zc_oof_thresholds(df, p_base, X, ok, y, draw_known_dt=known)
    # 2023/24 (3 期) + 2024/25 (3 期) 共 6 期 OOF；2022/23 首季无历史训练集不计入 OOF。
    assert len(rj9_base) == 6 and len(sfc14_base) == 6

    # 1. 翻转 2024/25（未来季）与 2023/24（当季）全部标签，2023/24 的前 3 期 OOF 必须逐位不变。
    y_mut = y.copy()
    mask_23_24 = df["draw_num"].str.startswith(("23", "24")).to_numpy()
    y_mut[mask_23_24] = (y_mut[mask_23_24] + 1) % 3
    rj9_mut, sfc14_mut = mod.compute_zc_oof_thresholds(df, p_base, X, ok, y_mut, draw_known_dt=known)
    assert rj9_mut[:3] == rj9_base[:3]
    assert sfc14_mut[:3] == sfc14_base[:3]

    # 2. 翻转延迟开奖期 22104（known_dt 晚于 2023-07-01）的标签，2023/24 的前 3 期 OOF 仍须逐位不变。
    y_delay = y.copy()
    mask_22104 = (df["draw_num"] == "22104").to_numpy()
    y_delay[mask_22104] = (y_delay[mask_22104] + 2) % 3
    rj9_delay, sfc14_delay = mod.compute_zc_oof_thresholds(df, p_base, X, ok, y_delay, draw_known_dt=known)
    assert rj9_delay[:3] == rj9_base[:3]
    assert sfc14_delay[:3] == sfc14_base[:3]


def test_zc_default_budgets_are_1296_and_6144():
    """验证传足默认预算已统一升级为任 9 1296 元（最多 4 票）与任 14 6144 元（1 票）。"""
    import inspect

    assert inspect.signature(mod.solve_rj9_rect1).parameters["budget_yuan"].default == 1296
    assert inspect.signature(mod.solve_rj9_multi_rects).parameters["budget_yuan"].default == 1296
    assert inspect.signature(mod.solve_rj9_multi_rects).parameters["max_slips"].default == 4
    assert inspect.signature(mod.solve_sfc14_rect1).parameters["budget_yuan"].default == 6144
    sig_oof = inspect.signature(mod.compute_zc_oof_thresholds).parameters
    assert sig_oof["rj9_budget"].default == 1296
    assert sig_oof["rj9_max_slips"].default == 4
    assert sig_oof["sfc14_budget"].default == 6144
    sig_train = inspect.signature(mod.train_zc_addon_bundle).parameters
    assert sig_train["rj9_budget"].default == 1296
    assert sig_train["rj9_max_slips"].default == 4
    assert sig_train["sfc14_budget"].default == 6144

    # 均衡 14 场下，新默认预算可充分利用超过旧 1024/4096 的空间且不超新上限。
    probs14 = [(0.42, 0.31, 0.27)] * 14
    r9 = mod.solve_rj9_multi_rects(probs14)
    r14 = mod.solve_sfc14_rect1(probs14)
    assert r9 is not None and 1024 < r9["stake_yuan"] <= 1296 and 1 <= r9["slip_count"] <= 4
    assert r14 is not None and 4096 < r14["stake_yuan"] <= 6144 and len(r14["selections"]) == 14


def test_big5_addons_share_1900_to_next_noon_window(monkeypatch, tmp_path):
    import pytest
    from datetime import datetime
    import model.features.v2_prematch as prematch
    import model.pipelines.predict_daily as daily

    matches = [
        {"fixture_id": "before", "league": "英超", "kickoff_utc": "2026-12-12T10:59:00Z"},
        {"fixture_id": "start", "league": "英超", "kickoff_utc": "2026-12-12T11:00:00Z"},
        {"fixture_id": "last", "league": "法甲", "kickoff_utc": "2026-12-13T03:59:00Z"},
        {"fixture_id": "noon", "league": "西甲", "kickoff_utc": "2026-12-13T04:00:00Z"},
        {"fixture_id": "other", "league": "荷甲", "kickoff_utc": "2026-12-12T15:00:00Z"},
    ]
    monkeypatch.setattr(daily, "load_v2_history_state", lambda root: {})
    monkeypatch.setattr(daily, "_discover_v2_sales_day_matches", lambda *args, **kwargs: matches)
    seen = []
    monkeypatch.setattr(prematch, "evaluate_match_preflight_gate",
                        lambda rows, **kwargs: (seen.extend(rows) or [], []))
    with pytest.raises(ValueError, match="没有通过赛前数据检查"):
        mod._predict_big5_probs_for_day(
            date(2026, 12, 12), db_path=tmp_path / "db.sqlite3", jc_bundle={}, ww_bundle={},
            as_of=datetime(2026, 12, 12, 19, tzinfo=mod.BJT),
        )
    assert [row["fixture_id"] for row in seen] == ["start", "last"]


def test_zc_issue_and_audit_parity_respect_bundle_rule(tmp_path, monkeypatch):
    """run_zc_issue 与 audit_production_parity.py 对旧 1024/4096 包与新 1296/6144 包均按包内 rule 精确复算。"""
    import sqlite3
    import numpy as np
    from ingest.sync_sporttery_zc import init_zc_tables
    from scripts import audit_production_parity as audit_mod

    lot = tmp_path / "lot.db"
    with sqlite3.connect(lot) as c:
        init_zc_tables(c)
        c.execute(
            "INSERT INTO zc_onsale_issues(draw_num,sale_begin_time,sale_end_time,estimate_draw_time,fetched_at) "
            "VALUES ('26185','2026-12-10 20:00:00','2026-12-13 22:00:00','2026-12-14 10:00:00','2026-12-13 18:50:00')"
        )
        c.executemany(
            "INSERT INTO zc_onsale_matches(draw_num,match_num,match_name,start_time,home_team,away_team,ref_h,ref_d,ref_a) "
            "VALUES ('26185',?,'英超','2026-12-13',?,?,2.20,3.30,3.20)",
            [(i, f"主队{i}", f"客队{i}") for i in range(1, 15)],
        )

    monkeypatch.setattr(mod, "fetch_zc_extra_odds", lambda *a, **kw: {})
    as_of = mod.datetime(2026, 12, 13, 18, 55, tzinfo=mod.BJT)

    cases = [
        ("old_1024_4096", {"rj9_budget": 1024, "rj9_max_slips": 4, "sfc14_budget": 4096, "top_frac": 0.50}, 1024, 4096),
        ("new_1296_6144", {"rj9_budget": 1296, "rj9_max_slips": 4, "sfc14_budget": 6144, "top_frac": 0.50}, 1296, 6144),
    ]
    for tag, rule, exp_r9, exp_r14 in cases:
        pkg_dir = tmp_path / f"pkg_{tag}"
        snap_dir = tmp_path / f"snap_{tag}"
        pkg_dir.mkdir(parents=True, exist_ok=True)
        bundle = {
            "med": np.zeros(5),
            "mu": np.zeros(5),
            "sd": np.ones(5),
            "theta": np.concatenate(([1.0], np.zeros(18))),
            "rj9_top50_threshold": 0.01,
            "sfc14_top50_threshold": 0.0001,
            "rule": rule,
        }
        mod.joblib.dump(bundle, pkg_dir / "zc_leadgen_base.joblib")

        doc = mod.run_zc_issue(
            "26185",
            main_db=tmp_path / "missing_main.db",
            lottery_db=lot,
            addons_dir=pkg_dir,
            snapshots_dir=snap_dir,
            jc_onsale_json=tmp_path / "missing_jc.json",
            as_of=as_of,
        )
        assert doc["rj9_recommended"] is True and doc["sfc14_recommended"] is True
        assert doc["rj9"]["stake_yuan"] <= exp_r9
        assert doc["sfc14"]["stake_yuan"] <= exp_r14
        if exp_r9 == 1296:
            assert doc["rj9"]["stake_yuan"] > 1024
            assert doc["sfc14"]["stake_yuan"] > 4096
        # 审计复算脚本必须按包内 rule 100% 复算通过
        audit_path = snap_dir / "audit" / "zc_26185.json"
        assert audit_mod.verify(audit_path, pkg_dir) == 14


def test_jc_onsale_matching_and_batch_permutation_invariants_property(tmp_path):
    """随机打乱输入顺序、夹带空白与注入重复/未来批次时，竞彩队名匹配与早盘冻结批次必须完全不变。"""
    import json
    import random
    import sqlite3

    rng = random.Random(20261213)
    sale_day = date(2026, 12, 12)
    as_of = mod.datetime(2026, 12, 12, 18, 57, tzinfo=mod.BJT)
    stamp = "2026-12-12 18:56:00"

    base_models = [
        dict(uid="m1", league="英超", kickoff_bjt="2026-12-12T20:00:00+08:00", home_team="伊普斯维奇", away_team="布伦特福德"),
        dict(uid="m2", league="意甲", kickoff_bjt="2026-12-12T22:00:00+08:00", home_team="佛罗伦萨", away_team="博洛尼亚"),
        dict(uid="m3", league="德甲", kickoff_bjt="2026-12-13T01:30:00+08:00", home_team="勒沃库森", away_team="多特蒙德"),
        dict(uid="m_dup1", league="西甲", kickoff_bjt="2026-12-12T23:00:00+08:00", home_team="塞维利亚", away_team="巴列卡诺"),
        dict(uid="m_dup2", league="西甲", kickoff_bjt="2026-12-12T23:00:00+08:00", home_team="塞维利亚", away_team="巴列卡诺"),
    ]
    base_onsale = [
        dict(oid="o1", snapshot_time_bjt=stamp, sell_status="1", match_date="2026-12-12",
             home_team="伊普斯", home_team_all="伊普斯维奇", away_team="布伦特", away_team_all="布伦特福德", league_abbr="英超"),
        dict(oid="o2", snapshot_time_bjt=stamp, sell_status="1", match_date="2026-12-12",
             home_team="佛罗伦", home_team_all="佛罗伦萨", away_team="博洛尼亚", away_team_all="博洛尼亚", league_abbr="意甲"),
        dict(oid="o3", snapshot_time_bjt=stamp, sell_status="1", match_date="2026-12-13",
             home_team="勒  沃", home_team_all="勒沃库森", away_team="多特蒙德", away_team_all="多特蒙德", league_abbr="德甲"),
        dict(oid="o_dup", snapshot_time_bjt=stamp, sell_status="1", match_date="2026-12-12",
             home_team="塞维利亚", home_team_all="塞维利亚", away_team="巴列卡诺", away_team_all="巴列卡诺", league_abbr="西甲"),
        dict(oid="o_other_lg", snapshot_time_bjt=stamp, sell_status="1", match_date="2026-12-12",
             home_team="伊普斯", home_team_all="伊普斯维奇", away_team="布伦特", away_team_all="布伦特福德", league_abbr="法甲"),
    ]
    expected_map = {"m1": "o1", "m2": "o2", "m3": "o3"}
    expected_unmatched = {"o_dup", "o_other_lg"}

    # 1) 20 次随机打乱模型列表与在售列表顺序，匹配语义映射与未匹配集合恒等不变
    for _ in range(20):
        m_perm = [dict(r) for r in base_models]
        o_perm = [dict(r) for r in base_onsale]
        rng.shuffle(m_perm)
        rng.shuffle(o_perm)
        resolved, unmatched = mod._match_onsale_rows(m_perm, o_perm, sale_day, as_of)
        got_map = {m_perm[idx]["uid"]: row["oid"] for idx, row in resolved.items()}
        got_unmatched = {row["oid"] for row in unmatched}
        assert got_map == expected_map
        assert got_unmatched == expected_unmatched

    # 2) 随机打乱数据库写入顺序并持续注入未来批次，冻结早盘批次 ID 集合恒等不变
    latest = tmp_path / "sporttery_onsale_latest.json"
    latest.write_text(json.dumps({"snapshot_time_bjt": "2026-12-12 20:10:00", "matches": []}), encoding="utf-8")
    snapshot_rows = [
        ("2026-12-12 18:55:00", 101, "1", "英超", "2026-12-12", "阿森纳", "切尔西"),
        ("2026-12-12 18:55:00", 102, "1", "德甲", "2026-12-12", "拜仁", "多特"),
        ("2026-12-12 18:56:15", 201, "1", "英超", "2026-12-12", "后补A", "后补B"),
        ("2026-12-12 19:05:00", 301, "1", "西甲", "2026-12-12", "未来A", "未来B"),
    ]
    for trial in range(10):
        db = tmp_path / f"lot_perm_{trial}.db"
        rows_perm = list(snapshot_rows)
        rng.shuffle(rows_perm)
        with sqlite3.connect(db) as conn:
            conn.execute(
                "CREATE TABLE jc_onsale_snapshots (snapshot_time_bjt TEXT, match_id INTEGER, "
                "sell_status TEXT, league_abbr TEXT, match_date TEXT, home_team TEXT, away_team TEXT)"
            )
            conn.executemany("INSERT INTO jc_onsale_snapshots VALUES (?,?,?,?,?,?,?)", rows_perm)
        batch = mod._load_onsale_batch(sale_day, mod.datetime(2026, 12, 12, 22, tzinfo=mod.BJT), db, latest)
        assert {int(item["match_id"]) for item in batch} == {101, 102}


def test_tm_absences_health_checks_batches_zero_rows_and_staleness(tmp_path):
    """不变量校验：TM 伤停健康检查以 (league, absence_type) 10 批为准，允许 ok=0 行，抓出缺批与超 7 天过期。"""
    import sqlite3
    from ingest import sync_absences_tm as tm

    db = tmp_path / "tm_health.db"
    conn = sqlite3.connect(db)
    try:
        tm.ensure_table(conn)
        # 1) 10 批全齐且新鲜（其中 1 批 row_count=0 且 status='ok' 视为正常无停赛）
        for lg in tm.BIG5_TM_LEAGUES:
            for atype in ("injury", "suspension"):
                rc = 0 if (lg == "法甲" and atype == "suspension") else 12
                tm.record_run(conn, "2026-12-14", "2026-12-14T09:15:00Z", lg, atype, "ok", rc)
        h_ok = tm.check_absences_health(conn, as_of_date="2026-12-15", max_age_days=7)
        assert h_ok["ok"] is True
        assert h_ok["fresh_ok_batches"] == 10
        assert h_ok["missing_batches"] == []
        assert h_ok["stale_batches"] == []

        # 2) 单批超 7 天过期且另 1 批缺失（失败状态不计入 ok）
        conn.execute(
            "DELETE FROM tm_absences_runs WHERE league='德甲' AND absence_type='injury'"
        )
        tm.record_run(conn, "2026-12-14", "2026-12-14T09:15:00Z", "德甲", "injury", "failed", None)
        conn.execute(
            "UPDATE tm_absences_runs SET snapshot_date='2026-12-04' WHERE league='意甲' AND absence_type='suspension'"
        )
        conn.commit()
        h_bad = tm.check_absences_health(conn, as_of_date="2026-12-15", max_age_days=7)
        assert h_bad["ok"] is False
        assert h_bad["missing_batches"] == ["德甲/injury"]
        assert len(h_bad["stale_batches"]) == 1
        assert h_bad["stale_batches"][0]["batch"] == "意甲/suspension"
        assert h_bad["stale_batches"][0]["age_days"] == 11
    finally:
        conn.close()


def test_fetch_zc_extra_odds_cup_date_fallback_and_bet365_only(monkeypatch):
    calls = []

    class FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        def get(self, path, **params):
            calls.append((path, dict(params)))
            if path == "/leagues/1992465581/fixtures" and "season" in params:
                raise RuntimeError('HTTP 404: {"code":"season_not_found","message":"addressed by date"}')
            if path == "/leagues/1992465581/fixtures" and "start_time" in params:
                return {
                    "data": [
                        {
                            "id": 2066606697,
                            "kickoff_utc": "2026-12-16T19:45:00+00:00",
                            "teams": {"home": {"name": "Crystal Palace"}, "away": {"name": "Sunderland"}},
                        }
                    ]
                }
            if path == "/fixtures/2066606697/odds":
                assert params.get("bookmakers") == "bet365"
                return {
                    "data": {
                        "fixture_id": 2066606697, "bookmakers": [{"slug": "bet365", "odds": {"fulltime_result": {"home": 2.1, "draw": 3.4, "away": 3.4}}}],
                        "odds": {
                            "bet365": {
                                "fulltime_result": {"home": 2.1, "draw": 3.4, "away": 3.4}
                            }
                        },
                    }
                }
            raise AssertionError(f"unexpected call: {path} {params}")

    monkeypatch.setattr(mod, "load_keys", lambda: None)
    monkeypatch.setenv("FIVEDOLLAR_API_KEY", "test_key")
    monkeypatch.setattr(mod, "Client", FakeClient)
    fixtures = []
    out = mod.fetch_zc_extra_odds(
        [
            {
                "match_name": "英联赛杯",
                "start_time": "2026-12-17 03:45:00",
                "home_team": "水晶宫",
                "home_team_all": "水晶宫",
                "away_team": "桑德兰",
                "away_team_all": "桑德兰",
            }
        ],
        fixtures=fixtures,
    )
    assert len(out) == 1
    assert any(p == "/leagues/1992465581/fixtures" and "start_time" in kw and "season" not in kw for p, kw in calls)
    assert any(p == "/fixtures/2066606697/odds" and kw.get("bookmakers") == "bet365" for p, kw in calls)
    assert len(fixtures) == 1


def test_zc_schedule_repair_and_shared_score(tmp_path, monkeypatch):
    """跨期同场只抓一次，已入库的五大赛果直接共用。"""
    import json
    import sqlite3
    from ingest.sync_sporttery_zc import init_zc_tables

    db = tmp_path / "lot.sqlite3"
    with sqlite3.connect(db) as conn:
        init_zc_tables(conn)
    now = mod.datetime.now(mod.BJT)
    kickoff = (now - mod.timedelta(hours=6)).isoformat()
    calls = []

    class Client:
        def get(self, url):
            calls.append(url)
            return {"data": dict(id=3080329803, status="finished", kickoff_utc=kickoff,
                                 goals=dict(home=1, away=0))}

    monkeypatch.setattr(mod, "load_keys", lambda: None)
    monkeypatch.setattr(mod, "Client", lambda *args, **kwargs: Client())
    for issue in ("26184", "26185"):
        matches = [dict(match_num=1, fixture_id="3080329803"),
                   dict(match_num=2, fixture_id="42", kickoff_bjt=kickoff)]
        matches.extend(dict(match_num=i, result="3") for i in range(3, 15))
        (tmp_path / f"zc_issue_{issue}.json").write_text(
            json.dumps(dict(draw_num=issue, matches=matches)), encoding="utf8")
    assert mod.settle_zc(db, tmp_path, check_zc=True, scores={"42": (2, 2)}) == 2
    assert calls == ["/fixtures/3080329803"]
    doc = json.loads((tmp_path / "zc_issue_26185.json").read_text(encoding="utf8"))
    assert doc["matches"][0]["kickoff_bjt"] == kickoff
    assert [m["result"] for m in doc["matches"][:2]] == ["3", "1"]

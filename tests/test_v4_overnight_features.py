"""原生 V4 按原始采集时点解释退出首发；单队盘只消费该侧主帅。"""
from contextlib import closing
import json
import sqlite3

import joblib
import numpy as np
import pandas as pd
import pytest

from model.features import build_big5_v2 as history, v2_prematch as online
from model.features.v4_missing_contract import (
    NATIVE_NULLS, TAG, absence_snapshots, build_online, observed_xi_absences,
)
from test_ckpt_only_parity import fixture_db


QUOTES = {"goal_line": {"closing": {"line": 2.5, "over": 1.9, "under": 1.9}},
          "asian_handicap": {"closing": {"line": -.5, "home": 1.9, "away": 1.9}}}
DAY = "2025-01-15"
KO = pd.Timestamp(DAY + "T20:00Z")
CUT = KO - pd.Timedelta(minutes=20)


def test_actual_batch_clock_latest_success_expiry_and_independent_absence_types():
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE TABLE tm_absences_snapshot (league, absence_type, snapshot_date, fetched_at, tm_player_id, until_date);
            CREATE TABLE tm_absences_runs (league, absence_type, snapshot_date, fetched_at, row_count, status);
        """)
        def batch(kind, time, members, *, status="ok", count=None, day=DAY, league="英超"):
            key = (league, kind, day, time)
            db.execute("INSERT INTO tm_absences_runs VALUES (?,?,?,?,?,?)", (*key, len(members) if count is None else count, status))
            db.executemany("INSERT INTO tm_absences_snapshot VALUES (?,?,?,?,?,?)", [(*key, p, until) for p, until in members])
        batch("injury", DAY+"T19:00Z", [("1", None), ("2", "2025-01-14")])
        batch("suspension", DAY+"T19:30Z", [("3", DAY)])
        batch("injury", DAY+"T19:39Z", [], status="failed")
        batch("injury", DAY+"T19:39:30Z", [("3", DAY)], count=2)  # 缺一行，不把旧完整库存覆盖掉
        batch("injury", DAY+"T19:40Z", [])  # 刚好截点的成功零人批次，覆盖同日早批
        batch("injury", DAY+"T19:41Z", [("1", DAY)])
        batch("injury", "2025-01-10T00:00Z", [("4", None), ("5", DAY)], day="2025-01-10", league="西甲")
        indexed = absence_snapshots(db)
    def excluded(time, lg="英超"):
        ids = {str(i) for i in range(1, 6)}
        return observed_xi_absences(indexed, lg, pd.Timestamp(time), KO, [[ids]], {p:p for p in ids})
    assert excluded(DAY+"T18:59Z") == set()
    assert excluded(DAY+"T19:39:31Z") == {"1", "3"}
    assert excluded(CUT) == {"3"}
    assert excluded(DAY+"T19:41Z") == {"1", "3"}
    assert excluded(CUT, "西甲") == {"5"}


def test_real_builders_native_vs_frozen_coach_and_late_archive(fixture_db, tmp_path, monkeypatch):
    csv = tmp_path / "fifa.csv"
    csv.write_text("球队,赛季,窗口结束日期\nArsenal,2024-25,2024-07-01\n", encoding="utf-8-sig")
    monkeypatch.setattr(online, "FIFA_CSV", csv)
    with closing(sqlite3.connect(fixture_db)) as db, db:
        db.execute("INSERT INTO tm_clubs VALUES('1','Arsenal','英超')")
        db.execute("INSERT INTO tm_coach_tenures VALUES ('1','A','Coach','2024-10-01','2026-03-01')")
        db.execute("INSERT INTO tm_player_absences_history VALUES('tm-1','injury','2025-01-03','2025-02-03')")
        db.execute("UPDATE player_links SET espn_athlete_id='100' WHERE tm_player_id='tm-1'")
    h_prev = {str(i) for i in range(100,111)}
    h_now = (h_prev - {"100"}) | {"111"}
    a_now = {str(i) for i in range(201,212)}
    def roster(home):
        return {k:dict(starters=sorted(x), p_stats={}, gk=sorted(x)[0], formation="4-3-3",
                       _explicit_gk=True)
                for k, x in (("home",home),("away",a_now))}
    monkeypatch.setattr(history, "_load_espn_lineups", lambda cur, eids, **_: {"old":roster(h_prev), "current":roster(h_now)})
    class Source:
        xi = {}
        fifa_csv = csv
        def __init__(self, native):
            self.feature_missing_contract = NATIVE_NULLS if native else None
        def spine(self, all_matches):
            base = all_matches.loc[all_matches.fixture_id.eq(1001)].copy()
            prior = base.assign(fixture_id=1999, espn_event_id="old", kickoff_utc="2025-01-05T20:00:00+00:00", kickoff_date="2025-01-05")
            result = pd.concat([prior,base.assign(espn_event_id="current")], ignore_index=True)
            return result.assign(effective_as_of_utc=pd.to_datetime(result.kickoff_utc,utc=True)-pd.Timedelta(minutes=20))
        def load(self, db, spine):
            return {int(fid): QUOTES for fid in spine.fixture_id}
        def finalize(self, raw, db):
            return raw
    def replay(native):
        return history.build_big5_v2_dataset(db_path=fixture_db, out_path=tmp_path/"unused.parquet",
            checkpoint_dir=tmp_path/"hist", feature_version="v3",water_kappas="poisson", t20_replay=Source(native))
    normalize = lambda x: online.translate_name(x, league="英超") or x
    ckpt = tmp_path/"blank.joblib"
    home, away = normalize("Arsenal"), normalize("Chelsea")
    joblib.dump(dict(team_recent_xi={("英超",home):[h_prev],("英超",away):[a_now]},
                     team_prev_core_xi={("英超",home):h_prev,("英超",away):a_now}),ckpt)
    m=dict(fixture_id=1001,match_id=1001,kickoff_utc=KO.isoformat(),league="英超",home="Arsenal",away="Chelsea",
           home_xi=sorted(h_now),away_xi=sorted(a_now),lineup_status="confirmed",odds_json=QUOTES)
    # 当前原生合同以独立采集原件为证；正文、门将及命名空间必须与消费的名单一致。
    native_id = "40123450"
    m.update(home_gk=min(h_now), away_gk=min(a_now), lineup_provider="ESPN",
             lineup_snapshot_id=7, lineup_fixture_id=native_id, lineup_collected_at=CUT.isoformat(),
             lineup_mapping_status="canonical_espn", espn_match_id=native_id)
    payload = dict(match_id=native_id, home_team={"name":"Arsenal"}, away_team={"name":"Chelsea"})
    for side, ids in (("home",h_now), ("away",a_now)):
        payload[side] = {"confirmed":True, "starters":[
            {"player_id":i, "position_id":11 if i == min(ids) else 1} for i in sorted(ids)]}
    with closing(sqlite3.connect(fixture_db)) as db, db:
        db.execute("""CREATE TABLE lineup_snapshots
            (id INTEGER PRIMARY KEY, source, league, fixture_id, kickoff_utc, collected_at, payload)""")
        db.execute("INSERT INTO lineup_snapshots VALUES (?,?,?,?,?,?,?)",
                   (7, "ESPN", "英超", native_id, KO.isoformat(), CUT.isoformat(), json.dumps(payload)))
    opts=dict(as_of_utc=CUT,db_path=fixture_db,ckpt_path=ckpt,use_context_cache=False,include_event_edges=False)
    f = online.build_v2_prematch_rows([m],track="live", feature_version="v3",kappa_profile="poisson",
                                       strict_v4_quotes=True,**opts)
    n = build_online([m],track="live",verified_model_metadata={TAG:NATIVE_NULLS},**opts)
    h, old_h = replay(True), replay(False)
    def values(rows,mk,col):
        sub=rows.loc[rows.match_id.astype(str).eq("1001") & rows.market_key.eq(mk)].set_index("side_tag")
        return sub.loc[["over","under"],col].to_numpy(float)
    for new,old in [(n,f),(h,old_h)]:
        np.testing.assert_array_equal(values(new,"home_goal_ft","live_unexpected_out_dir"),[1.,-1.])
        np.testing.assert_array_equal(values(old,"home_goal_ft","live_unexpected_out_dir"),[0.,0.])
        np.testing.assert_array_equal(values(new,"away_goal_ft","live_unexpected_out_dir"),[0.,0.])
        np.testing.assert_array_equal(values(new,"home_goal_ft","new_coach_w5_dir"),[1.,-1.])
        assert np.isnan(values(new,"away_goal_ft","new_coach_w5_dir")).all()
        assert np.isnan(values(new,"goal_line","new_coach_w5_dir")).all()
    assert np.isnan(values(old_h,"home_goal_ft","new_coach_w5_dir")).all()  # 兼容重建的 0×NaN 旧行为不变
    np.testing.assert_array_equal(values(f,"away_goal_ft","new_coach_w5_dir"),[0.,0.])  # 旧在线未知主帅为零
    np.testing.assert_allclose(values(n,"home_goal_ft","continuity_w_dir"),[.35,-.35])
    assert np.isnan(values(n,"away_goal_ft","continuity_w_dir")).all()

"""Unified historical quote source: real clocks, isolated opening proxies and actual build path."""
from contextlib import closing
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from core.unified_quotes import EARLY, T20, read_quotes, quote_rows, read_titan_quotes
from model.features import build_big5_v2 as historical, early1900_builder as early
from scripts import v4_t20_quote_source as live
from test_ckpt_only_parity import fixture_db

FID = 4_267_814_228
CUT = pd.Timestamp("2025-10-01T11:00:00Z")
KO = "2025-10-01T15:00:00Z"


def tick(line=-.5, stamp=CUT):
    return dict(recorded_at=stamp.isoformat(), bookmaker="Bet365", line=line, home=1.87, away=1.94)


def db_fixture():
    c = sqlite3.connect(":memory:")
    c.executescript("""
        CREATE TABLE fixtures(fixture_id integer, kickoff_utc text);
        CREATE TABLE fixture_odds_history(fixture_id integer, market text, bookmaker text,
            ticks_json text, is_complete integer, fetched_at text);
        CREATE TABLE titan_corner_odds(fivedollar_id text, bookmaker text,
            corner_ah_open_line real, corner_ah_open_h real, corner_ah_open_a real,
            corner_ah_close_line real, corner_ah_close_h real, corner_ah_close_a real);
    """)
    c.executemany("insert into fixtures values(?,?)", [(FID+i, KO) for i in range(4)])
    c.executemany("insert into titan_corner_odds values(?,?,?,?,?,?,?,?)", [
        (str(FID), "36*", 2.25, .81, .99, -1.25, .91, .82),  # never replace observed
        (str(FID+1), "Crow*", 1.0, .81, .99, -2.0, .91, .88),
        (str(FID+1), "36*", 1.25, .90, .94, -2.5, .85, .99),
        (str(FID+2), "36*", None, None, None, -1.75, .91, .93),  # close-only
        (str(FID+3), "36*", 0.75, -0.5, .94, -2., .91, .93),  # invalid open
    ])
    c.execute("insert into fixture_odds_history values(?, 'corner_asian', 'bet365', ?, 1, null)",
              (FID, json.dumps([tick(), tick(-3., CUT+pd.Timedelta(seconds=1))])))
    c.execute("insert into fixture_odds_history values(?, 'corner_asian', 'bet365', ?, 1, null)",
              (FID+1, json.dumps([tick(-3., CUT+pd.Timedelta(seconds=1))])))
    for fid in (FID, FID+1):
        c.execute("insert into fixture_odds_history values(?, 'corner', 'bet365', ?, 1, null)",
                  (fid, json.dumps([dict(recorded_at=CUT.isoformat(), line=9.5, over=1.9, under=1.94)])))
    c.commit()
    c.execute("pragma query_only=1")
    return c


def test_explicit_early_proxy_never_changes_observed_or_forges_time():
    with closing(db_fixture()) as c:
        cuts = {FID+i: CUT for i in range(4)}
        a, counts, _ = read_quotes(c, cuts, mode=EARLY)
        b, counts2, _ = read_quotes(c, cuts, mode=EARLY, allow_open_proxy=True)
        assert counts == {"observed": 3} and counts2 == {"observed": 3, "open_proxy": 1}
        assert b[FID] == a[FID] and b[FID+1]["corner_line"] == a[FID+1]["corner_line"]
        assert b[FID]["corner_asian"].recorded_at == CUT
        x = b[FID+1]["corner_asian"]
        assert x.recorded_at is None and x.price_kind == "open_proxy" and x.price_source == "titan_corner_odds"
        assert x.values == {"line": -1.25, "home": 1.9, "away": 1.94} and x.bookmaker == "36*"
        assert not b[FID+2] and not b[FID+3]
        assert c.row_factory is None
        z = quote_rows(b)
        assert z.match_id.dtype == np.dtype("int64")
        assert z.loc[z.price_kind.eq("open_proxy"), "recorded_at"].isna().all()
        for mode, opts in ((T20, {"allow_open_proxy": True}), (EARLY, {"allow_open_proxy": 1}),
                           ("implicit", {})):
            with pytest.raises(ValueError):
                read_quotes(c,cuts,mode=mode,**opts)
        with pytest.raises(ValueError, match="19:00"):
            read_quotes(c,{FID: CUT-pd.Timedelta(minutes=1)},mode=EARLY)


def test_proxy_cannot_manufacture_early_fixture_eligibility():
    with closing(db_fixture()) as c:
        c.execute("pragma query_only=0")
        c.execute("update fixtures set kickoff_utc='2025-10-01T10:00:00Z' where fixture_id=?", (FID+1,))
        c.commit()
        c.execute("pragma query_only=1")
        result, _, _ = read_quotes(c,{FID+1:CUT},mode=EARLY,allow_open_proxy=True)
        assert "corner_asian" not in result[FID+1]


def test_proxy_does_not_modify_observed_features_or_derived_bookkeeping():
    with closing(db_fixture()) as c:
        m=pd.DataFrame({"match_id": [FID, FID+1, FID+2], "cutoff_1900_utc": [CUT, CUT, pd.NaT]})
        base=early._opening_source(c,m)
        expanded=early._opening_source(c,m,allow_open_proxy=True)
    assert set(expanded.match_id) == {FID,FID+1}
    keys=["match_id","market_key","side_tag"]
    a=early._opening_lookup(base,native_nulls=True).set_index(keys).sort_index()
    b=early._opening_lookup(expanded,native_nulls=True).set_index(keys).sort_index()
    pd.testing.assert_frame_equal(a,b.loc[a.index], check_dtype=False, check_exact=True)
    new=b.loc[~b.index.isin(a.index)]
    assert new.price_kind.eq("open_proxy").all() and new.price_origin.eq("open_proxy").all()
    assert new.recorded_at.isna().all()
    assert new.loc[(FID+1,"corner_asian","home"), "opening_line"] == -1.25
    assert new.loc[(FID+1,"corner_asian","away"), "opening_line"] == 1.25
    assert new.loc[(FID+1,"corner_asian","home"), "opening_hk"] == pytest.approx(.9)
    assert set(new.index.get_level_values("market_key")) >= {"corner_asian","home_corner_ft","away_corner_ft"}
    for x in new.itertuples():
        assert "UNKNOWN" in x.source_quote_ids[0] and len(x.source_quote_ids) == len(x.source_bookmaker)
    assert not new.price_source.eq("fixture_odds_history").any()
    assert new.loc[(FID+1,"home_corner_ft","over"), "price_source"] == "derived_from_titan_open_proxy"


def test_t20_uses_existing_strict_values_and_receipts():
    with closing(db_fixture()) as c:
        cuts={FID:CUT+pd.Timedelta(minutes=20),FID+1:CUT}
        q, stats, audit = live.read_quotes(c,cuts)
        normal, counters, evidence=read_quotes(c,cuts,mode=T20)
        assert q[FID]["corner_asian"][1]["line"] == -3.
        assert "corner_asian" not in q[FID+1]
        assert stats == counters and evidence == audit
        assert normal[FID]["corner_asian"].price_kind == "observed"


def test_titan_legacy_slot_unchanged():
    with closing(db_fixture()) as c:
        old_open=read_titan_quotes(c,[FID+1,FID+2],slot="open",strict=False)
        old_close=read_titan_quotes(c,[FID+1,FID+2],slot="close",strict=False)
        assert old_open[FID+1] == (-1.25,1.90,1.94,"36*",0.0)
        assert FID+2 not in old_open
        assert old_close[FID+2] == (1.75,1+.91,1+.93,"36*",0.0)


def test_actual_early_builder_and_parquet_keep_proxy_separate(fixture_db,tmp_path):
    with closing(sqlite3.connect(fixture_db)) as c, c:
        c.execute("delete from fixtures where fixture_id<>1001")
        c.execute("create table fixture_odds_history(fixture_id integer,market text,bookmaker text,ticks_json text,is_complete integer,fetched_at text)")
        ko=pd.Timestamp(c.execute("select kickoff_utc from fixtures where fixture_id=1001").fetchone()[0])
        cut=(ko-pd.Timedelta(hours=4)).floor("D")+pd.Timedelta(hours=11)
        c.execute("insert into fixture_odds_history values(1001,'corner','bet365',?,1,null)",
                  (json.dumps([dict(recorded_at=cut.isoformat(),line=9.5,over=1.92,under=1.96)]),))
        cols={x[1] for x in c.execute("pragma table_info(titan_corner_odds)")}
        for f in ("corner_ah_open_line","corner_ah_open_h","corner_ah_open_a"):
            if f not in cols: c.execute(f"alter table titan_corner_odds add column {f} REAL")
        c.execute("insert into titan_corner_odds(fivedollar_id,bookmaker,corner_ah_open_line,corner_ah_open_h,corner_ah_open_a,corner_ah_close_line,corner_ah_close_h,corner_ah_close_a) values('1001','36*',1.25,.9,.94,1.5,.85,.99)")
    base=historical.build_big5_v2_dataset(db_path=fixture_db,out_path=tmp_path/"base.parquet",
                                        checkpoint_dir=tmp_path/"ckpt",feature_version="v3",water_kappas="poisson")
    before=early.build_early1900_dataset(base,None,fixture_db)
    output=tmp_path/"early_open_proxy.parquet"
    got=early.build_early1900_dataset(base,output,fixture_db,allow_open_proxy=True)
    readback=pd.read_parquet(output)
    corner=got[got.market_key.eq("corner_asian")]
    assert len(corner)==2 and corner.opening_covered.all() and corner.price_kind.eq("open_proxy").all()
    assert readback.loc[readback.price_kind.eq("open_proxy"),"quote_time"].isna().all()
    assert corner.quote_timing.eq("open_proxy").all() and corner.price_source.eq("titan_corner_odds").all()
    assert corner.quote_time.isna().all() and corner.unit.notna().all()
    assert got.quote_contract.eq("early.open_proxy.v1").all()
    assert not before.loc[before.market_key.eq("corner_asian"),"opening_covered"].any()
    strict_cols=["line","eff_line","hk_odds","unit","quote_time","price_origin","xm_hcap_cor_dir"]
    idx=before.opening_covered
    pd.testing.assert_frame_equal(before.loc[idx,strict_cols],got.loc[idx,strict_cols],check_exact=True)
    with pytest.raises(ValueError,match="proxy study output"):
        early.build_early1900_dataset(got,None,fixture_db)
    with pytest.raises(ValueError,match="missing base opportunity"):
        early.build_early1900_dataset(base.loc[base.market_key.ne("corner_asian")],None,fixture_db,allow_open_proxy=True)

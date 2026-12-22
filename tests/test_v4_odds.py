"""V4 角球赔率来源、阶段与单位不变量。"""
import json
import sqlite3
import struct
from tempfile import TemporaryDirectory
import unittest

import polars as pl

from dataprep.odds import standardize_corner_quotes


def primary_row(fixture_id=4_100_000_001, **markets):
    payload = {
        "corner_asian": {"opening": None, "closing": None},
        "corner_line": {"opening": None, "closing": None},
        "corner_line_half": {"opening": None, "closing": None},
    }
    payload.update(markets)
    return {"fixture_id": fixture_id, "bet365_json": json.dumps(payload)}


def titan_row(fixture_id=4_100_000_001, raw_quotes=None):
    return {
        "fivedollar_id": str(fixture_id),
        "raw_json": json.dumps(raw_quotes or {}, ensure_ascii=False),
    }


class V4OddsTest(unittest.TestCase):
    def test_output_uses_int64_fixture_id_and_empty_frame_has_schema(self):
        result = standardize_corner_quotes([], [])
        self.assertEqual(result.schema["fixture_id"], pl.Int64)
        self.assertEqual(result.height, 0)

    def test_primary_market_phase_wins_and_titan_fills_only_missing_phase(self):
        primary = primary_row(
            corner_asian={"opening": {"line": -1.0, "home": 1.9, "away": 2.0}, "closing": None}
        )
        titan = titan_row(raw_quotes={"ah": [{
            "bookmaker": "36*", "open_line": 1.0, "open_h": 0.9, "open_a": 0.95,
            "close_line": 1.5, "close_h": 0.85, "close_a": 1.0,
        }]})
        result = standardize_corner_quotes([primary], [titan])
        self.assertEqual(result.height, 2)
        opened = result.filter(pl.col("phase") == "open").row(0, named=True)
        closed = result.filter(pl.col("phase") == "close").row(0, named=True)
        self.assertEqual((opened["source"], opened["bookmaker"], opened["line"]), ("5dollar", "Bet365", -1.0))
        self.assertEqual((closed["source"], closed["bookmaker"], closed["line"]), ("titan", "36*", -1.5))

    def test_decimal_quote_bytes_and_payload_validation(self):
        # 非常规 JSON 写法不可改变 float64 原字节（尤其是 -0.0 和末位精度）。
        raw = '{"corner_line":{"opening":{"line":-0.0,"over":"1.9000000000000001","under":2e0}}}'
        result = standardize_corner_quotes([{"fixture_id": 4_100_000_001, "bet365_json": raw}], [])
        quote = result.row(0, named=True)
        for key, value in (("line", -0.), ("raw_line", -0.), ("raw_price_a", 1.9000000000000001),
                           ("price_a_decimal", 1.9000000000000001), ("price_b_decimal", 2.)):
            self.assertEqual(struct.pack(">d", quote[key]), struct.pack(">d", value), key)
        with self.assertRaises(ValueError):
            standardize_corner_quotes([{"fixture_id": 1, "bet365_json": raw.encode()}], [])

    def test_titan_same_book_case_variant_rejected_even_if_values_differ(self):
        rows = [{"bookmaker": name, "close_line": line, "close_h": 0.94, "close_a": 0.83}
                for name, line in (("CROW*", 2.5), ("crow*", 2.75))]
        for order in (rows, rows[::-1]):
            with self.assertRaisesRegex(ValueError, "duplicate Titan"):
                standardize_corner_quotes([], [titan_row(raw_quotes={"ou": order})])

    def test_titan_half_total_open_and_close_uses_each_raw_bookmaker_row(self):
        raw = {"half_ou": [
            {"bookmaker": "36*", "open_line": 5.0, "open_h": 0.8, "open_a": 0.9,
             "close_line": 4.75, "close_h": 0.85, "close_a": 0.95},
            {"bookmaker": "Crow*", "open_line": 5.5, "open_h": 0.75, "open_a": 1.0,
             "close_line": 5.0, "close_h": 0.7, "close_a": 0.9},
        ]}
        result = standardize_corner_quotes([], [titan_row(raw_quotes=raw)])
        self.assertEqual(result.height, 2)
        self.assertEqual(set(result.get_column("phase")), {"open", "close"})
        self.assertEqual(set(result.get_column("bookmaker")), {"36*"})
        self.assertEqual(result.filter(pl.col("phase") == "open").item(0, "price_a_decimal"), 1.8)
        self.assertFalse(any(result.get_column("decision_snapshot_eligible")))

    def test_titan_corner_totals_convert_hong_kong_water_and_retain_raw_values(self):
        raw = {"ou": [{
            "bookmaker": "36*", "open_line": 9.5, "open_h": 0.93, "open_a": 0.88,
            "close_line": 10.0, "close_h": 1.0, "close_a": 0.8,
        }]}
        result = standardize_corner_quotes([], [titan_row(raw_quotes=raw)])
        opened = result.filter(pl.col("phase") == "open").row(0, named=True)
        self.assertEqual((opened["line"], opened["raw_line"]), (9.5, 9.5))
        self.assertAlmostEqual(opened["price_a_decimal"], 1.93)
        self.assertAlmostEqual(opened["raw_price_a"], 0.93)
        self.assertEqual(opened["raw_price_format"], "hong_kong")

    def test_missing_or_invalid_primary_prices_allow_titan_fallback(self):
        primary = primary_row(corner_line={
            "opening": {"line": 9.5, "over": 1.95, "under": None},
            "closing": {"line": 9.5, "over": 1.0, "under": 2.0},
        })
        titan = titan_row(raw_quotes={"ou": [{
            "bookmaker": "Crow*", "open_line": 9.5, "open_h": 0.9, "open_a": 0.95,
            "close_line": 10.0, "close_h": 0.9, "close_a": 0.95,
        }]})
        result = standardize_corner_quotes([primary], [titan])
        self.assertEqual(result.height, 2)
        self.assertEqual(set(result.get_column("source")), {"titan"})

    def test_titan_uses_fixed_bookmaker_priority_and_labels_fallback_company(self):
        titan = titan_row(raw_quotes={"ah": [
            {"bookmaker": "36*", "open_line": 1.0, "open_h": 0.9, "open_a": 0.9},
            {"bookmaker": "Crow*", "open_line": 1.5, "open_h": 0.8, "open_a": 1.1},
        ]})
        result = standardize_corner_quotes([], [titan])
        self.assertEqual(result.height, 1)
        self.assertEqual(result.item(0, "bookmaker"), "36*")
        self.assertEqual(result.item(0, "line"), -1.0)
        crown_only = titan_row(fixture_id=4_100_000_002, raw_quotes={"ah": [
            {"bookmaker": "Crow*", "open_line": 1.5, "open_h": 0.8, "open_a": 1.1},
        ]})
        fallback = standardize_corner_quotes([], [crown_only])
        self.assertEqual(fallback.item(0, "bookmaker"), "Crow*")

    def test_invalid_int64_and_duplicate_source_rows_fail_closed(self):
        with self.assertRaises(ValueError):
            standardize_corner_quotes([primary_row(fixture_id=1 << 63)], [])
        primary = primary_row(corner_asian={"opening": {"line": -1, "home": 1.9, "away": 2.0}})
        with self.assertRaisesRegex(ValueError, "duplicate primary"):
            standardize_corner_quotes([primary, primary], [])
        titan = titan_row(raw_quotes={"ah": [{
            "bookmaker": "36*", "open_line": 1.0, "open_h": 0.9, "open_a": 0.9,
        }]})
        with self.assertRaisesRegex(ValueError, "duplicate Titan"):
            standardize_corner_quotes([], [titan, titan])

    def test_outcome_prices_must_be_finite_and_greater_than_one_decimal(self):
        primary = primary_row(corner_line={"opening": {"line": 9.5, "over": float("nan"), "under": 2.0}})
        titan = titan_row(raw_quotes={"ou": [{
            "bookmaker": "36*", "open_line": 9.5, "open_h": float("nan"), "open_a": 0.0,
        }]})
        self.assertEqual(standardize_corner_quotes([primary], [titan]).height, 0)

    def test_export_reads_one_big5_season_and_refuses_to_overwrite(self):
        from dataprep.odds import export_corner_overlay

        with TemporaryDirectory() as tmp:
            database = f"{tmp}/source.sqlite3"
            output = f"{tmp}/corner_overlay.parquet"
            conn = sqlite3.connect(database)
            conn.executescript("""
                CREATE TABLE fixtures (
                    fixture_id INTEGER PRIMARY KEY, season TEXT, league_id INTEGER, status TEXT
                );
                CREATE TABLE fixture_odds (fixture_id INTEGER PRIMARY KEY, bet365_json TEXT);
                CREATE TABLE titan_corner_odds (fivedollar_id TEXT, raw_json TEXT);
            """)
            conn.execute(
                "INSERT INTO fixtures VALUES (4100000001, '25/26', 4160026622, 'finished')"
            )
            conn.execute(
                "INSERT INTO fixture_odds VALUES (?, ?)",
                (4_100_000_001, json.dumps({"corner_line": {
                    "opening": {"line": 9.5, "over": 1.9, "under": 2.0}, "closing": None,
                }})),
            )
            conn.commit()
            conn.close()

            result = export_corner_overlay(database, output, "25/26", "英超")
            self.assertEqual(result.height, 1)
            self.assertEqual(pl.read_parquet(output).item(0, "fixture_id"), 4_100_000_001)
            with self.assertRaisesRegex(FileExistsError, "refusing to overwrite"):
                export_corner_overlay(database, output, "25/26", "英超")
            excluded = export_corner_overlay(
                database, f"{tmp}/excluded.parquet", "25/26", "英超",
                exclude_fixture_ids=(4_100_000_001,),
            )
            self.assertEqual(excluded.height, 0)
            with self.assertRaisesRegex(ValueError, "Big5"):
                export_corner_overlay(database, f"{tmp}/bad.parquet", "25/26", "英冠")

    def test_export_collapses_registered_duplicate_source_id_to_canonical_fixture(self):
        from dataprep.odds import export_corner_overlay

        with TemporaryDirectory() as tmp:
            database = f"{tmp}/source.sqlite3"
            output = f"{tmp}/corner_overlay.parquet"
            conn = sqlite3.connect(database)
            conn.executescript("""
                CREATE TABLE fixtures (
                    fixture_id INTEGER PRIMARY KEY, season TEXT, league_id INTEGER, status TEXT
                );
                CREATE TABLE fixture_odds (fixture_id INTEGER PRIMARY KEY, bet365_json TEXT);
                CREATE TABLE titan_corner_odds (fivedollar_id TEXT, raw_json TEXT);
                CREATE TABLE match_links (
                    match_id TEXT, season TEXT, league TEXT, espn_id TEXT,
                    api_id TEXT, duplicate_api_ids TEXT
                );
            """)
            canonical, duplicate, later_duplicate = 3_308_018_933, 2_716_010_485, 3_000_000_001
            conn.executemany(
                "INSERT INTO fixtures VALUES (?, '26/27', 4212821298, 'finished')",
                [(later_duplicate,), (canonical,), (duplicate,)],
            )
            conn.executemany(
                "INSERT INTO fixture_odds VALUES (?, ?)",
                [
                    (canonical, json.dumps({"corner_line": {
                        # 缺一侧即整阶段无效，不能把两条半报价拼成新盘。
                        "opening": {"line": 7.0, "over": 1.11, "under": None},
                        "closing": {"line": 9.75, "over": 1.84, "under": 1.97},
                    }})),
                    (duplicate, json.dumps({"corner_line": {
                        "opening": {"line": 10.0, "over": 2.0, "under": 1.8},
                        "closing": {"line": 8.0, "over": 1.91, "under": 1.81},
                    }})),
                    (later_duplicate, json.dumps({"corner_line": {
                        "opening": {"line": 8.5, "over": 1.91, "under": 1.81},
                    }})),
                ],
            )
            conn.execute(
                "INSERT INTO match_links VALUES ('ESPN-1','2026-27','西甲','1',?,?)",
                (str(canonical), f"{later_duplicate},{duplicate}"),
            )
            conn.executemany(
                "INSERT INTO titan_corner_odds VALUES (?, ?)",
                [
                    (str(canonical), json.dumps({"ah": [{
                        "bookmaker": "36*", "close_line": 1.5, "close_h": 0.85, "close_a": 1.0,
                    }]})),
                    (str(duplicate), json.dumps({"ah": [{
                        "bookmaker": "36*", "open_line": 1.0, "open_h": 0.9, "open_a": 0.9,
                    }]})),
                ],
            )
            conn.commit()
            conn.close()

            result = export_corner_overlay(database, output, "26/27", "西甲")
            self.assertEqual(result.get_column("fixture_id").unique().to_list(), [canonical])
            self.assertEqual(result.height, 4)
            totals = result.filter(pl.col("market") == "corner_line")
            self.assertEqual(sorted(totals.select("phase", "line", "raw_price_a", "raw_price_b").rows()),
                             [("close", 9.75, 1.84, 1.97), ("open", 10., 2., 1.8)])
            corner_asian = result.filter(
                (pl.col("market") == "corner_asian") & (pl.col("phase") == "open")
            ).row(0, named=True)
            corner_asian_close = result.filter(
                (pl.col("market") == "corner_asian") & (pl.col("phase") == "close")
            ).row(0, named=True)
            self.assertEqual((corner_asian["source"], corner_asian["line"]), ("titan", -1.0))
            self.assertEqual(corner_asian_close["line"], -1.5)


if __name__ == "__main__":
    unittest.main()

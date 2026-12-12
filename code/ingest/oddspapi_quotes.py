"""按最终入选角球/牌盘核对 OddsPapi 报价并合并进本地赔率表。"""
from __future__ import annotations

import json
import math
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from core.common import ROOT, load_keys
from core.team_lookup import translate_name

BASE_URL = "https://api.oddspapi.io/v4"
DEFAULT_MARKET_MAP = ROOT / "data" / "reference" / "oddspapi_corner_card_markets.json"
TARGET_MARKETS = ("corner_line", "corner_asian", "card_line", "card_asian")
BOOKMAKER_MAP = {"singbet": "singbet", "pinnacle": "pinnacle"}
LEAGUE_SLUGS = {"英超": "premier-league", "西甲": "laliga", "意甲": "serie-a", "德甲": "bundesliga", "法甲": "ligue-1"}


def _as_utc(value):
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed.astimezone(timezone.utc)


def _items(payload, key):
    value = payload.get(key, []) if isinstance(payload, dict) else payload
    if isinstance(value, dict):
        return list(value.values())
    return value if isinstance(value, list) else []


def _valid_quote(market, sides):
    if not isinstance(market, dict):
        return False
    for period in ("closing", "opening"):
        quote = market.get(period)
        try:
            line = float(quote.get("line")) if isinstance(quote, dict) else math.nan
            if (math.isfinite(line) and all(math.isfinite(float(quote.get(side))) and float(quote[side]) > 1.0
                                            for side in sides)):
                return True
        except (TypeError, ValueError):
            pass
    return False


def fetch_oddspapi_quotes_for_picks(
    shown_df: pd.DataFrame,
    db_path: Path,
    *,
    api_key: str | None = None,
    market_map_path: Path = DEFAULT_MARKET_MAP,
    min_interval: float = 0.8,
    http_get=None,
) -> dict:
    """仅为缺少皇冠/平博报价的入选角球与牌盘补充 OddsPapi 收盘盘。"""
    errors = []
    try:
        if api_key is None:
            load_keys()
            api_key = os.getenv("ODDSPAPI_API_KEY", "").strip()
        if not api_key:
            return {"fetched": 0, "updated": 0, "skipped_reason": "missing_key"}
        picks = shown_df[shown_df.get("market_key", pd.Series(index=shown_df.index, dtype=object)).isin(TARGET_MARKETS)]
        if picks.empty:
            return {"fetched": 0, "updated": 0, "skipped_reason": "no_corner_or_card_picks"}
        with Path(market_map_path).open(encoding="utf-8-sig") as stream:
            market_map = json.load(stream)
        wanted = picks[[c for c in ("fixture_id", "match_id", "market_key") if c in picks]].copy()
        wanted["fixture_id"] = wanted.get("fixture_id", wanted.get("match_id"))
        wanted = wanted.dropna(subset=["fixture_id"]).drop_duplicates(["fixture_id", "market_key"])
        target_ids = sorted({str(value) for value in wanted["fixture_id"]})
        if not target_ids:
            return {"fetched": 0, "updated": 0, "skipped_reason": "no_fixture_ids"}
        conn = sqlite3.connect(db_path)
        conn.execute("""CREATE TABLE IF NOT EXISTS fixture_odds_multi (
            fixture_id INTEGER NOT NULL, bookmaker TEXT NOT NULL, bookmaker_name TEXT,
            odds_json TEXT NOT NULL, fetched_at TEXT NOT NULL,
            PRIMARY KEY (fixture_id, bookmaker))""")
        existing = {}
        # 复合主键首列是 fixture_id；只读本次候选比赛，避免解码整张历史赔率表。
        for start in range(0, len(target_ids), 500):
            ids = target_ids[start:start + 500]
            marks = ",".join("?" for _ in ids)
            for fixture_id, bookmaker, odds in conn.execute(
                f"SELECT fixture_id, lower(bookmaker), odds_json FROM fixture_odds_multi "
                f"WHERE fixture_id IN ({marks}) AND lower(bookmaker) IN ('singbet','pinnacle')", ids
            ):
                try:
                    existing[(str(fixture_id), bookmaker)] = json.loads(odds or "{}")
                except (TypeError, ValueError) as exc:
                    errors.append(f"local odds {fixture_id}/{bookmaker}: {exc}")
                    existing[(str(fixture_id), bookmaker)] = {}
        missing_ids = set()
        for row in wanted.to_dict("records"):
            fid, market_key = str(row["fixture_id"]), row["market_key"]
            sides = ("over", "under") if market_key.endswith("line") else ("home", "away")
            if any(not _valid_quote(existing.get((fid, bm), {}).get(market_key), sides)
                   for bm in BOOKMAKER_MAP.values()):
                missing_ids.add(fid)
        if not missing_ids:
            conn.close()
            return {"fetched": 0, "updated": 0, "skipped_reason": "quotes_complete", "errors": errors}
        pick_rows = picks[picks.get("fixture_id", picks.get("match_id")).astype(str).isin(missing_ids)]
        fixture_meta = {}
        for row in pick_rows.to_dict("records"):
            fid = str(row.get("fixture_id", row.get("match_id")))
            fixture_meta.setdefault(fid, row)
        kickoff = [_as_utc(row["kickoff_utc"]) for row in fixture_meta.values() if row.get("kickoff_utc")]
        if not kickoff:
            conn.close()
            return {"fetched": 0, "updated": 0, "skipped_reason": "missing_kickoff", "errors": errors}
        from_time = (min(kickoff) - timedelta(hours=6)).isoformat(timespec="seconds").replace("+00:00", "Z")
        to_time = (max(kickoff) + timedelta(hours=6)).isoformat(timespec="seconds").replace("+00:00", "Z")
        get = http_get or requests.get
        response = get(f"{BASE_URL}/fixtures", params={"sportId": 10, "from": from_time, "to": to_time, "apiKey": api_key}, timeout=20)
        response.raise_for_status()
        fixtures_payload = response.json()
        odd_fixtures = _items(fixtures_payload, "fixtures")
        if not odd_fixtures:
            odd_fixtures = _items(fixtures_payload, "data")
        match_candidates = {}
        for fixture in odd_fixtures:
            if not isinstance(fixture, dict):
                continue
            tournament = str(fixture.get("tournamentSlug") or "").lower()
            home_raw = fixture.get("participant1Name") or ""
            away_raw = fixture.get("participant2Name") or ""
            if "srl" in tournament or "srl" in f"{home_raw} {away_raw}".lower():
                continue
            for fid, row in fixture_meta.items():
                league_slug = LEAGUE_SLUGS.get(str(row.get("league") or ""))
                if league_slug and tournament and tournament != league_slug:
                    continue
                home = translate_name(home_raw, league=row.get("league"))
                away = translate_name(away_raw, league=row.get("league"))
                if home != str(row.get("home") or row.get("home_team") or "") or away != str(row.get("away") or row.get("away_team") or ""):
                    continue
                try:
                    delta = abs((_as_utc(fixture.get("startTime") or fixture.get("start_time") or fixture.get("kickoff")) - _as_utc(row["kickoff_utc"])).total_seconds())
                except (TypeError, ValueError, KeyError):
                    continue
                if delta <= 1800:
                    odd_id = fixture.get("id") or fixture.get("fixtureId")
                    if odd_id is not None:
                        match_candidates.setdefault(fid, []).append((delta, str(odd_id), odd_id))
        matched = {}
        for fid, candidates in match_candidates.items():
            nearest_delta = min(item[0] for item in candidates)
            nearest = [item for item in candidates if item[0] == nearest_delta]
            if len(nearest) != 1:
                errors.append(f"fixture {fid}: ambiguous fixture match ({len(nearest)} equally near candidates)")
                continue
            matched[fid] = nearest[0][2]
        updated, fetched, last_request = 0, 0, 0.0
        for fid, odd_id in matched.items():
            if odd_id is None:
                continue
            if last_request:
                time.sleep(max(0.0, min_interval - (time.monotonic() - last_request)))
            last_request = time.monotonic()
            try:
                odds_response = get(f"{BASE_URL}/odds", params={"fixtureId": odd_id, "oddsFormat": "decimal", "apiKey": api_key}, timeout=20)
                odds_response.raise_for_status()
                payload = odds_response.json()
                fetched += 1
            except Exception as exc:
                errors.append(f"odds {odd_id}: {exc}")
                continue
            bm_raw = payload.get("bookmakerOdds") if isinstance(payload, dict) else {}
            # 真实 OddsPapi /v4/odds 的 bookmakerOdds 是 {slug: {markets: {mid: {outcomes: {oid: {players: {"0": ...}}}}}}}。
            if isinstance(bm_raw, dict):
                bm_entries = [(str(k).lower(), v) for k, v in bm_raw.items() if isinstance(v, dict)]
            elif isinstance(bm_raw, list):
                bm_entries = [
                    (str(v.get("bookmakerSlug") or v.get("slug") or v.get("bookmaker") or "").lower(), v)
                    for v in bm_raw if isinstance(v, dict)
                ]
            else:
                bm_entries = []
            for slug, bookmaker_data in bm_entries:
                bookmaker = BOOKMAKER_MAP.get(slug)
                if not bookmaker:
                    continue
                parsed = {}
                raw_lines = {}
                markets = bookmaker_data.get("markets") or {}
                market_items = (
                    [(str(k), v) for k, v in markets.items() if isinstance(v, dict)]
                    if isinstance(markets, dict)
                    else [(str(v.get("marketId") or v.get("id") or ""), v) for v in markets if isinstance(v, dict)]
                )
                for mid, market_data in market_items:
                    if market_data.get("marketActive") is False:
                        continue
                    mapping = market_map.get(mid)
                    if not mapping or mapping.get("market_key") not in TARGET_MARKETS:
                        continue
                    outcomes_obj = market_data.get("outcomes") or {}
                    if not isinstance(outcomes_obj, dict):
                        continue
                    quotes = {}
                    is_main = bool(market_data.get("mainLine"))
                    # 每个 outcome 的价格与 mainLine 标志位于 outcomes[oid]["players"]["0"]。
                    for oid, outcome_data in outcomes_obj.items():
                        side = mapping.get("outcomes", {}).get(str(oid))
                        if not side or not isinstance(outcome_data, dict):
                            continue
                        players = outcome_data.get("players") or {}
                        player_zero = players.get("0") if isinstance(players, dict) else None
                        if not isinstance(player_zero, dict) or player_zero.get("active") is False:
                            continue
                        try:
                            price = float(player_zero.get("price"))
                        except (TypeError, ValueError):
                            continue
                        if price > 1.0:
                            quotes[side] = price
                            if player_zero.get("mainLine"):
                                is_main = True
                    if not quotes:
                        continue
                    line = float(mapping["line"])
                    bucket = raw_lines.setdefault(mapping["market_key"], {}).setdefault(
                        line, {"line": line, "mainLine": False}
                    )
                    bucket["mainLine"] = bucket["mainLine"] or is_main
                    bucket.update(quotes)
                for market_key, line_map in raw_lines.items():
                    sides = ("over", "under") if market_key.endswith("line") else ("home", "away")
                    valid_lines = [line for line in line_map.values() if all(side in line for side in sides)]
                    if valid_lines:
                        parsed[market_key] = valid_lines
                old = existing.get((fid, bookmaker), {})
                for market_key, lines in parsed.items():
                    lines.sort(key=lambda item: item["line"])
                    sides = ("over", "under") if market_key.endswith("line") else ("home", "away")
                    main = next((item for item in lines if item["mainLine"]), None)
                    main = main or min(lines, key=lambda item: abs(item[sides[0]] - item[sides[1]]))
                    old_market = old.get(market_key) if isinstance(old.get(market_key), dict) else {}
                    old[market_key] = {**old_market, "closing": {"line": main["line"], **{side: main[side] for side in sides}},
                                       "alts": [{"line": item["line"], **{side: item[side] for side in sides}} for item in lines]}
                if parsed:
                    conn.execute("INSERT OR REPLACE INTO fixture_odds_multi VALUES (?,?,?,?,?)",
                                 (int(fid), bookmaker, bookmaker_data.get("bookmakerName") or slug,
                                  json.dumps(old, ensure_ascii=False), datetime.now(timezone.utc).isoformat()))
                    existing[(fid, bookmaker)] = old
                    updated += 1
        conn.commit()
        conn.close()
        return {"fetched": fetched, "updated": updated, "errors": errors}
    except Exception as exc:
        errors.append(str(exc))
        try:
            conn.close()
        except (NameError, sqlite3.Error):
            pass
        return {"fetched": locals().get("fetched", 0), "updated": locals().get("updated", 0), "errors": errors}

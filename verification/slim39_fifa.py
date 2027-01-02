"""Read-only Slim39 isolation gate. Independent calendar + window roster, never a guessed zero."""
from __future__ import annotations
import csv
import json
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from app.check_freshness import FIFA_CALENDAR, check_fifa_freshness
from ingest.stage_fifa_csv import stage_fifa_csv
from model.features.v2_loaders import fifa_window_features, fifa_window_row
from model.features.v2_prematch import _infer_season_norm
from model.features.v3_common import build_market_side_features


def utc(value):
    instant = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if instant.utcoffset() is None:
        raise ValueError("UTC offset required")
    return instant.astimezone(timezone.utc)


def verified(path, pin):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != pin:
        raise ValueError("content digest mismatch: " + Path(path).name)
    return data


def records(data, required):
    reader = csv.DictReader(StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    keys = reader.fieldnames or []
    if not set(required) <= set(keys) or len(keys) != len(set(keys)):
        raise ValueError("missing/duplicate CSV header")
    rows = list(reader)
    if any(None in r or any(not (r[k] or "").strip() for k in required) for r in rows):
        raise ValueError("malformed CSV row")
    return rows


class FifaSupply:
    """All digests and source times come from an independently approved AS-OF receipt."""
    def __init__(self, folder, authority_sha, cutoff):
        base = Path(folder)
        doc = json.loads(verified(base/"fifa.json", authority_sha))
        self.cutoff = utc(cutoff)
        if doc["schema"] != "m4-fifa-asof-v1":
            raise ValueError("wrong FIFA authority schema")
        for key in ("calendar", "roster", "export"):
            p, c = (utc(doc[key][k]) for k in ("published_at", "received_at"))
            if not p <= c <= self.cutoff or not str(doc[key]["source_id"]).strip():
                raise ValueError("missing or late " + key + " provenance")
        if len({doc[k]["source_id"] for k in ("calendar","roster","export")}) != 3:
            raise ValueError("calendar and roster must be independently sourced")
        calbytes = verified(base/"calendar.csv", doc["calendar"]["sha256"])
        rosterbytes = verified(base/"roster.csv", doc["roster"]["sha256"])
        self.valid = tuple(date.fromisoformat(doc["calendar"][k]) for k in ("covered_from","covered_to"))
        if not self.valid[0] <= self.cutoff.date() <= self.valid[1]:
            raise ValueError("decision outside signed calendar coverage")
        self.windows = {}
        for r in records(calbytes, ("赛季","开始日期","结束日期")):
            key = (r["赛季"], r["开始日期"], r["结束日期"])
            start,end = (date.fromisoformat(v) for v in key[1:])
            if key in self.windows or start>end:
                raise ValueError("duplicate/reversed calendar window")
            self.windows[key] = datetime.combine(end,datetime.min.time(),tzinfo=timezone.utc)
        self.roster, self.actual = {}, {}
        idcols = ("赛季","窗口开始日期","窗口结束日期","联赛","标准球队ID","球队")
        def key_team(r):
            return tuple(r[k].strip() for k in idcols[:3]), tuple(r[k].strip() for k in idcols[3:])
        for r in records(rosterbytes, idcols):
            w,team = key_team(r)
            members = self.roster.setdefault(w,set())
            if w not in self.windows or any(t[1] == team[1] or t[0::2] == team[0::2] for t in members):
                raise ValueError("invalid or ambiguous roster identity")
            members.add(team)
        if not self.roster:
            raise ValueError("empty independently sourced roster")
        # Only local files under the isolated mount. Transfer, digest, freshness and parser see identical staged bytes.
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            q=d/FIFA_CALENDAR; q.parent.mkdir(parents=True); q.write_bytes(calbytes)
            dest=d/"export.csv"
            stage_fifa_csv(str((base/"export.csv").resolve()),dest)
            export=verified(dest,doc["export"]["sha256"])
            freshness=check_fifa_freshness(d,csv_path=dest,now_utc=self.cutoff)
            if freshness["status"] != "OK":
                raise ValueError("unusable export: "+freshness["reason"])
        # Old inactive windows may lack stable IDs; they cannot count as active-window identity.
        for r in records(export, tuple(k for k in idcols if k != "标准球队ID")):
            w,team = key_team(r)
            if w not in self.windows:
                raise ValueError("unknown export window")
            if r["最晚国脚出场UTC"].strip() and utc(r["最晚国脚出场UTC"]) > utc(doc["export"]["published_at"]):
                raise ValueError("appearance after export publication")
            self.actual.setdefault(w,{})[team] = fifa_window_row(r,self.windows[w])

    def longhauls(self,season,kickoff,home,away):
        ko=utc(kickoff)
        if not (self.cutoff<ko and self.valid[0] <= ko.date() <= self.valid[1]):
            raise ValueError("fixture outside cutoff/calendar coverage")
        if season != _infer_season_norm(ko):
            raise ValueError("fixture season disagrees with kickoff")
        season_windows = {w:end for w,end in self.windows.items() if w[0]==season}
        if not season_windows:
            raise ValueError("season calendar unavailable")
        teams=(tuple(home),tuple(away))
        if any(len(t)!=3 or any(not isinstance(s,str) or not s.strip() for s in t) for t in teams) or teams[0][1]==teams[1][1]:
            raise ValueError("fixture lacks distinct official club identities")
        active=[w for w,end in season_windows.items() if timedelta(hours=12)<=ko-end<=timedelta(days=14)]
        if not active:
            return 0.0,0.0
        if len(active)!=1:
            raise ValueError("ambiguous active calendar window")
        w=active[0]; observed=self.actual.get(w,{})
        if w not in self.roster or set(observed)!=self.roster[w] or not set(teams)<=set(observed):
            raise ValueError("incomplete or incorrect active-window club roster")
        return tuple(fifa_window_features([observed[t]],ko,self.cutoff,season_window_ends=season_windows.values())[2] for t in teams)

    def check_rows(self, rows, fixtures):
        """Rows are pre-transform source features. Fixture teams are externally bound (league, stable ID, name)."""
        values={}
        for row in rows.itertuples(index=False):
            fx=fixtures[str(row.match_id)]
            if utc(fx["kickoff_utc"])!=utc(row.kickoff_utc) or utc(row.decision_at)!=self.cutoff:
                raise ValueError("FIFA fixture/time binding mismatch")
            key=str(row.match_id)
            if key not in values:
                values[key]=self.longhauls(fx["season"],fx["kickoff_utc"],fx["home"],fx["away"])
            h,a=values[key]
            if row.kind=="hcap":
                sides=("home","away")
            elif row.kind in ("total","team_total","btts"):
                sides=("over","under")
            else:
                raise ValueError("unknown market kind")
            if row.side_tag not in sides:
                raise ValueError("unknown market side")
            signs=build_market_side_features(row.kind,row.market_key,1.0 if row.side_tag==sides[0] else -1.0,{})
            if row.fifa_longhaul_dir != signs["h_sign"]*h + signs["a_sign"]*a:
                raise ValueError("wrong raw FIFA direction for fixture/market side")

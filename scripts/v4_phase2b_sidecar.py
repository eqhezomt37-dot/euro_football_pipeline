"""Phase 2B 单变量研究旁表：仅成熟历史事实，独立开发/压力签名。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import os
import re
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scripts import v4_recipes as recipes

ROOT = Path(__file__).resolve().parents[1]
MAIN = Path("D:/euro_football_pipeline")
SOURCE = MAIN / "artifacts/v4_true_t20_native_strict7_v7"
FREEZE = pd.Timestamp("2026-07-01", tz="UTC")
FEATURES = ("ct_prevxi_collision8", "cross_accuracy8", "finishgap_sot8")
MASKS = tuple("has_" + c + "_mask" for c in FEATURES)
KEY = recipes.KEY
CLOCK = ["season", "league", "kickoff_utc", "decision_at", "quote_time"]
QUERIES = KEY + CLOCK + ["mcat", "kind", "pair_id"]
SEASONS = tuple(f"{y}-{(y+1)%100:02d}" for y in range(2019, 2027))
LEAGUES = ("英超", "意甲", "德甲", "法甲", "西甲")
ZERO = ("totalCrosses", "accurateCrosses", "blockedShots", "totalTackles",
        "foulsCommitted", "totalShots", "wonCorners")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def num(value):
    try:
        x = float(value)
        return x if np.isfinite(x) and x >= 0 else np.nan
    except (TypeError, ValueError):
        return np.nan


def fields(stats):
    return {v["name"]: num(v.get("value", v.get("displayValue"))) for v in stats if v.get("name")}


def facts(summary, event):
    """保留真实0，双边七项全0占位和无唯一首发身份均不作为有效原料。"""
    teams = (summary.get("boxscore") or {}).get("teams") or []
    sides = {v.get("homeAway"): fields(v.get("statistics") or []) for v in teams}
    out = {s: dict(cross=np.nan, accur=np.nan, sot=np.nan, foul=np.nan, draw=np.nan)
           for s in ("home", "away")}
    if len(teams) != 2 or set(sides) != set(out):
        return out
    if all(d.get(k) == 0 for d in sides.values() for k in ZERO):
        return out
    ids = {c.get("homeAway"): str(c.get("id")) for c in
           ((event.get("competitions") or [{}])[0].get("competitors") or []) if c.get("id")}
    for team in teams:
        tid=(team.get("team") or {}).get("id")
        if tid and team.get("homeAway") in out:
            ids.setdefault(team["homeAway"],str(tid))
    # 2019–2025旧摘要裁掉了 event.competitors 和 boxscore.team。
    # 历史挖掘已验的赔率条目仅用于明确主客球队ID，绝不读取水价或作特征。
    for side in out:
        if side in ids:
            continue
        ids_from_odds = set()
        for odds in summary.get("odds") or []:
            if not isinstance(odds, dict):
                continue
            team = (odds.get(side+"TeamOdds") or {}).get("team") or {}
            ref = re.search(r"/teams/(\d+)(?:[/?#]|$)", str(team.get("$ref") or ""))
            tid = team.get("id") or (ref.group(1) if ref else None)
            if tid:
                ids_from_odds.add(str(tid))
        if len(ids_from_odds)==1:
            ids[side]=next(iter(ids_from_odds))
    if set(ids)!={"home","away"} or ids["home"]==ids["away"]:
        ids = {}
    rosters = summary.get("rosters") or []
    seen = {}
    for r in rosters:
        rid = str((r.get("team") or {}).get("id") or "")
        si = next((s for s, i in ids.items() if rid and rid == i), None)
        if si not in out:
            continue
        starts = [p for p in r.get("roster") or [] if p.get("starter") is True]
        pids = {(p.get("athlete") or {}).get("id") for p in starts}
        if len(starts) != 11 or len(pids) != 11 or not all(pids) or si in seen:
            seen[si] = (set(), {})
            continue
        values = [fields(p.get("stats") or []) for p in starts]
        seen[si] = (pids, {n: sum(v.get(k, np.nan) for v in values)
                           for n, k in (("foul", "foulsCommitted"), ("draw", "foulsSuffered"))})
    for si, d in sides.items():
        ca, c = d.get("accurateCrosses", np.nan), d.get("totalCrosses", np.nan)
        if ca <= c:
            out[si].update(cross=c, accur=ca)
        sot, shots = d.get("shotsOnTarget", np.nan), d.get("totalShots", np.nan)
        if sot <= shots:
            out[si]["sot"] = sot
    if len(seen) == 2 and all(v[0] for v in seen.values()) and not seen["home"][0] & seen["away"][0]:
        for si, (_, vals) in seen.items():
            out[si].update(vals)
    return out


def targets(path, role, smoke):
    receipt = json.loads((path / role / "receipt.json").read_bytes())
    file = path / role / "rows.parquet"
    require(receipt["role"] == role and receipt["schema"] == "v4_t20_replay_v3_strict7"
            and not receipt["probe"] and sha(file) == receipt["files"]["rows.parquet"], "底表未验签")
    x = pd.read_parquet(file, columns=QUERIES)
    require(len(x) == receipt["rows"] and x.match_id.dtype == np.int64
            and not x[KEY].isna().any().any() and not x.duplicated(KEY).any(), "底表强键非法")
    require(x.season.isin(SEASONS[:-1] if role == "dev" else SEASONS[-1:]).all()
            and (x.kickoff_utc-x.decision_at).eq(pd.Timedelta(minutes=20)).all()
            and x.quote_time.notna().all() and x.quote_time.le(x.decision_at).all(), "角色或T20时钟非法")
    if smoke:
        mid = x[x.league.eq("英超")].drop_duplicates("match_id").sort_values("decision_at").tail(12).match_id
        require(len(mid) > 0, "冒烟无样本")
        x = x[x.match_id.isin(mid)].copy()
    return x, receipt["files"]["rows.parquet"]


def canonical_history(fixtures, aliases):
    """只按已确证的match_links主ID/别名移除同钟同双队重复；未知冲突仍报错。"""
    indexed = fixtures.set_index("match_id",verify_integrity=True)
    removed = []
    for mid in indexed.index.intersection(list(aliases)):
        canon = aliases[mid]
        require(canon in indexed.index and canon not in aliases, "重复别名缺主ID或存在链式映射")
        require(all(indexed.at[mid,k]==indexed.at[canon,k] for k in ("ko","lid","home","away")),
                "已登记别名的球队或时钟不符")
        removed.append({"alias":int(mid),"canonical":int(canon)})
    kept=fixtures[~fixtures.match_id.isin(aliases)].copy()
    require(kept[["home","away"]].notna().all().all(),"球队键缺失")
    slots=pd.concat([kept[["ko","match_id",side]].rename(columns={side:"team"})
                    for side in ("home","away")],ignore_index=True)
    require(not slots.duplicated(["team","ko"]).any(),"未登记的同钟球队重复")
    return kept,removed


def load_history(db, query, role, smoke):
    """fixtures 唯一日/联赛/双队映射；压力季只读取已成熟比赛，不读取查询场的结果。"""
    sys.path.insert(0, str(ROOT / "code"))
    from core.common import open_readonly_db
    from core.team_lookup import load_display_names
    from model.features.match_spine import LEAGUE_BY_ID, _norm_team, _split_espn_name, _parse_duplicate_api_ids
    try:
        from orjson import loads
    except ImportError:
        from json import loads

    leagues = tuple(sorted(query.league.unique()))
    require(set(leagues) <= set(LEAGUES), "未知联赛")
    ids = [i for i, name in LEAGUE_BY_ID.items() if name in leagues]
    slots = ",".join("?" for _ in ids)
    lgslots = ",".join("?" for _ in leagues)
    cut = query.decision_at.max() - pd.Timedelta(minutes=150)
    years = range(max(2019, query.decision_at.min().year-2) if smoke else 2019, 2026+(role=="stress"))
    c = open_readonly_db(db)
    require(c.execute("PRAGMA query_only").fetchone()[0] == 1, "非只读库")
    c.execute("BEGIN")
    names = load_display_names()
    @lru_cache(None)
    def norm(n, league):
        return _norm_team(n, league, names)
    q = query[["match_id", "league", "kickoff_utc", "decision_at"]].drop_duplicates()
    require(q.match_id.is_unique, "同场多时钟")
    target_ids = q.match_id.tolist()
    meta = []
    for i in range(0, len(target_ids), 500):
        batch = target_ids[i:i+500]
        meta.extend(c.execute("SELECT fixture_id,kickoff_utc,league_id,home_id,away_id FROM fixtures WHERE fixture_id IN ("
                             + ",".join("?" for _ in batch) + ")", batch))
    d = pd.DataFrame(meta, columns=["match_id","ko","lid","home","away"])
    d["ko"] = pd.to_datetime(d.ko, utc=True)
    d["lg"] = d.lid.map(LEAGUE_BY_ID)
    q = q.merge(d, on="match_id", how="left", validate="1:1")
    require(q[["home","away"]].notna().all().all() and q.ko.eq(q.kickoff_utc).all()
            and q.lg.eq(q.league).all(), "底表与官方比赛键不符")
    qq = pd.concat([q[["match_id","league","decision_at",s]].rename(columns={s:"team"}).assign(side=s)
                    for s in ("home","away")], ignore_index=True)
    qq["team"] = qq.team.astype("int64")
    history = []
    alias_audit=[]
    started = time.monotonic()
    for idx, year in enumerate(years, 1):
        season = f"{year%100:02d}/{(year+1)%100:02d}"
        fixtures = pd.read_sql_query(
            f"""SELECT f.fixture_id match_id, f.kickoff_utc ko, f.league_id lid,
                    f.home_id home, f.away_id away, f.home_team hn, f.away_team an,
                    f.home_goals hg, f.away_goals ag, w.espn_id
                FROM fixtures f LEFT JOIN web_odds_5d w ON w.fixture_id=f.fixture_id
                WHERE f.league_id IN ({slots}) AND f.season=? AND f.status='finished'
                AND julianday(f.kickoff_utc)<=julianday(?)""", c, params=(*ids,season,cut.isoformat()))
        require(fixtures.match_id.is_unique, "官方比赛重复")
        fixtures["ko"] = pd.to_datetime(fixtures.ko, utc=True)
        fixtures = fixtures[fixtures.ko.le(cut)].copy()
        fixtures["league"] = fixtures.lid.map(LEAGUE_BY_ID)
        # 与 match_spine.py 的主ID规则一致，缩限当季联赛，禁止任意挑一条同场重复。
        aliases, links = {}, {}
        for canon,espn,dup in c.execute(
                f"SELECT api_id,espn_id,duplicate_api_ids FROM match_links WHERE season=? AND league IN ({lgslots})",
                (SEASONS[year-2019],*leagues)):
            if not str(canon).isdigit():
                continue
            canon=int(canon)
            if espn:
                links[canon]=str(espn)
            for alias in _parse_duplicate_api_ids(dup):
                require(alias.isdigit() and int(alias)!=canon,"非法比赛别名")
                key=int(alias)
                require(key not in aliases or aliases[key]==canon,"同一别名存在不同主ID")
                aliases[key]=canon
        fixtures, removed=canonical_history(fixtures,aliases)
        alias_audit.extend(dict(season=season,**x) for x in removed)
        require(not q.match_id.isin(aliases).any(),"底表竟含已登记重复比赛别名")
        bykey, candidates, context_dates = defaultdict(set), defaultdict(set), {}
        for r in fixtures.itertuples():
            key = (r.league, r.ko.date(), norm(r.hn,r.league), norm(r.an,r.league))
            bykey[key].add(r.match_id)
            if pd.notna(r.espn_id) and r.espn_id != "":
                candidates[str(r.espn_id)].add(r.match_id)
            if r.match_id in links:
                candidates[links[r.match_id]].add(r.match_id)
        # 仅取事件映射所需日期与标题，不读取压力季的其他 context 内容。
        for lg,eid,date,name in c.execute(
                f"""SELECT competition,match_id,json_extract(payload,'$.date'),json_extract(payload,'$.name')
                    FROM context_raw WHERE source='ESPN' AND kind='fixture' AND season=?
                    AND competition IN ({lgslots})""", (SEASONS[year-2019],*leagues)):
            h,a = _split_espn_name(name)
            date = pd.to_datetime(date, utc=True, errors="coerce")
            if pd.isna(date) or date > cut:
                continue
            context_dates[str(eid)] = date
            k = (lg,date.date(),norm(h,lg),norm(a,lg))
            if len(bykey[k]) == 1:
                candidates[str(eid)].update(bykey[k])
        # 新赛季 compact_event 自带两队来源ID，历史 context 缺失时走明确ID；只提成熟场的身份元数据。
        for lg,eid,date,competitors in c.execute(
                f"""SELECT league,source_id,json_extract(payload,'$.event.date'),
                  json_extract(payload,'$.event.competitions[0].competitors')
                  FROM source_raw WHERE source='ESPN' AND season=? AND league IN ({lgslots})
                  AND julianday(json_extract(payload,'$.event.date'))<=julianday(?)""",
                (season,*leagues,cut.isoformat())):
            if not competitors:
                continue
            date=pd.to_datetime(date,utc=True,errors="coerce")
            if pd.isna(date) or date>cut:
                continue
            sides={v.get("homeAway"):str(v["id"]) for v in loads(competitors) if v.get("id")}
            if set(sides)!={"home","away"}:continue
            keys=[_norm_team(None,lg,names,"ESPN",sides[si]) for si in ("home","away")]
            if not all(keys):continue
            k=(lg,date.date(),*keys)
            if len(bykey[k])==1:
                candidates[str(eid)].update(bykey[k])
        bymid = defaultdict(list)
        for eid, matches in candidates.items():
            if len(matches)==1:
                bymid[next(iter(matches))].append(eid)
        unambiguous = {v[0]: k for k,v in bymid.items() if len(v)==1}
        fbyid = fixtures.set_index("match_id")
        raw = {}
        eids = sorted(unambiguous)
        for i in range(0,len(eids),300):
            batch=eids[i:i+300]
            for lg,eid,blob in c.execute(
                    "SELECT league,source_id,payload FROM source_raw WHERE source='ESPN' AND season=? AND source_id IN ("
                    + ",".join("?" for _ in batch)+")",(season,*batch)):
                mid = unambiguous[str(eid)]
                j=fbyid.loc[mid]; p=loads(blob); e=p.get("event") or {}
                ko=pd.to_datetime(e.get("date") or context_dates.get(str(eid)),utc=True,errors="coerce")
                if lg!=j.league or pd.isna(ko) or abs(ko-j.ko)>pd.Timedelta("24h"):
                    continue
                require(mid not in raw,"ESPN映射重复")
                raw[mid]=(max(ko,j.ko),facts(p.get("summary") or {},e))
        for r in fixtures.itertuples():
            event, sides = raw.get(r.match_id,(r.ko,{}))
            ready=event+pd.Timedelta(minutes=150)
            # 窗口按官方比赛顺序；源时钟后于截点时整条历史不进入查询。
            for s,g in (("home",r.hg),("away",r.ag)):
                v=sides.get(s,{k:np.nan for k in ("cross","accur","sot","foul","draw")})
                g=num(g) if np.isfinite(v["sot"]) else np.nan
                history.append(dict(match_id=r.match_id,league=r.league,team=getattr(r,s),ready=ready,
                                    ko=r.ko,side=s,g=g,**v))
        print(f"[{time.strftime('%H:%M:%S')}] [{idx}/{len(years)}] {season} 历史供数 {len(raw)}/{len(fixtures)} 场 | 预计剩余 {int((time.monotonic()-started)*(len(years)-idx)/idx)}s",flush=True)
    c.close()
    h=pd.DataFrame(history)
    require(not h.empty and h.team.notna().all() and not h.duplicated(["match_id","side"]).any()
            and not h.duplicated(["team","ko"]).any(),"历史球队身份缺失或同场重复")
    h["team"]=h.team.astype("int64");h["match_id"]=h.match_id.astype("int64")
    h["sot"]=h.sot.where(h.g.notna())
    return h,qq,alias_audit


def merge_roll(history, query, cols, minimum, keys):
    h=history.sort_values(["ready","match_id","side"]).reset_index(drop=True)
    vals=h.groupby(keys,sort=False)[cols].rolling(8,min_periods=minimum).mean()
    vals=vals.reset_index(level=keys,drop=True).reindex(h.index)
    right=h[keys+["ready","match_id"]].rename(columns={"match_id":"history_mid"}).join(vals)
    r=pd.merge_asof(query.sort_values("decision_at"),right.sort_values("ready"),
                    by=keys,left_on="decision_at",right_on="ready",tolerance=pd.Timedelta("130D"))
    ok=r.ready.notna()
    require(r.loc[ok,"ready"].le(r.loc[ok,"decision_at"]).all()
            and r.loc[ok,"history_mid"].ne(r.loc[ok,"match_id"]).all(),"历史穿越")
    return r.set_index(["match_id","side"])


def conversion(history, query, stress):
    # 与历史挖掘一致，365日内同源进球与射正，以最近成熟事件做锚；压力固定Dev先验。
    h=history[history.ready.lt(FREEZE)].copy() if stress else history
    w=h.groupby(["league","ready"])[["g","sot"]].sum(min_count=1).reset_index()
    refs=[]
    for lg,z in w.groupby("league"):
        r=z.set_index("ready")[["g","sot"]].sort_index().rolling("365D",min_periods=15).sum()
        refs.append(r.assign(league=lg,rate=r.g/r.sot.where(r.sot>0)).reset_index())
    if not refs:
        return pd.Series(np.nan,index=query.set_index(["match_id","side"]).index)
    q=query.copy()
    q["prior_at"]=pd.Series(FREEZE,index=q.index,dtype=q.decision_at.dtype) if stress else q.decision_at
    r=pd.merge_asof(q.sort_values("prior_at"),pd.concat(refs).sort_values("ready"),by="league",
                    left_on="prior_at",right_on="ready",tolerance=pd.Timedelta("130D"))
    require((r.ready.isna()|r.ready.le(r.prior_at)).all(),"转化率时间穿越")
    return r.set_index(["match_id","side"]).rate


def fixture_values(h,q,stress=False):
    ct=merge_roll(h,q,["foul","draw"],4,["league","team"])
    cr=merge_roll(h,q,["accur","cross"],5,["team"])
    fg=merge_roll(h,q,["g","sot"],4,["team"])
    crv=cr.accur/cr.cross.where(cr.cross>0)
    fgv=fg.g-fg.sot*conversion(h,q,stress)
    f=lambda x,s: x.xs(s,level="side")
    values=pd.DataFrame({FEATURES[0]:f(ct.foul,"home")*f(ct.draw,"away")+f(ct.foul,"away")*f(ct.draw,"home"),
                         FEATURES[1]:f(crv,"home")+f(crv,"away"),
                         FEATURES[2]:f(fgv,"home")+f(fgv,"away")}).reset_index()
    return values


def row_values(rows,values):
    x=rows.merge(values,on="match_id",how="left",validate="m:1")
    # 原实验为相应市场大小盘总量，不臆造主客差。过/小方向严格镜像；无定义让盘/别市场保持空。
    for col,mask,market in zip(FEATURES,MASKS,("card","corner","goal")):
        sign=x.side_tag.map({"over":1.,"under":-1.})
        x[col]=(x[col]*sign).where(x.mcat.eq(market))
        x[col]=x[col].astype("float64")
        x[mask]=x[col].notna()
    return x[KEY+CLOCK+list(FEATURES)+list(MASKS)]


def validate_rows(x, y):
    require(len(x)==len(y) and y.match_id.dtype==np.int64 and not y.duplicated(KEY).any()
            and list(y.columns)==KEY+CLOCK+list(FEATURES)+list(MASKS),"旁表强键或列非法")
    z=x[KEY+CLOCK].merge(y,on=KEY,validate="1:1",suffixes=("_base",""))
    require(len(z)==len(x) and all(z[c].eq(z[c+"_base"]).all() for c in CLOCK),"旁表未精确对齐")
    for col,mask in zip(FEATURES,MASKS):
        require(y[mask].dtype==bool and y[col].dtype==np.float64 and not np.isinf(y[col]).any()
                and y[mask].eq(y[col].notna()).all(),"缺失掩码非法")


def receipt(root, role, source_sha):
    p=Path(root)/role/"receipt.json"
    rec=json.loads(p.read_bytes())
    require(rec["schema"]=="v4_phase2b_features_v1" and rec["role"]==role and not rec["probe"]
            and rec["source_rows_sha256"]==source_sha and rec["code_sha256"]==sha(__file__)
            and rec["parquet_sha256"]==sha(p.parent/"sidecar.parquet"),"旁表签名/角色/源码不符")
    return rec


def attach(frame,root,role,base_sha):
    rec=receipt(root,role,base_sha)
    y=pd.read_parquet(Path(root)/role/"sidecar.parquet")
    require(rec["rows"]==len(y),"旁表行数异常")
    validate_rows(frame,y)
    return frame.merge(y[KEY+list(FEATURES)+list(MASKS)],on=KEY,validate="1:1",how="left"), rec["parquet_sha256"]


def build(source,db,dest,role,smoke):
    start=time.monotonic()
    x,base_sha=targets(source,role,smoke)
    h,q,alias_audit=load_history(db,x,role,smoke)
    y=row_values(x,fixture_values(h,q,role=="stress"))
    validate_rows(x,y)
    folder=dest/role
    folder.mkdir(parents=True,exist_ok=True)
    require(not (folder/"receipt.json").exists(),"不得覆盖已签名旁表")
    p=folder/"sidecar.parquet";tmp=folder/"sidecar.parquet.tmp"
    y.to_parquet(tmp,index=False);os.replace(tmp,p)
    season_coverage={}
    for season,z in y.groupby("season"):
        all_matches=int(z.match_id.nunique())
        src=x.loc[x.season.eq(season)]
        season_coverage[season]={"fixture_total":all_matches,"rows_total":len(z)}
        for col,mask,market in zip(FEATURES,MASKS,("card","corner","goal")):
            defined=src.mcat.eq(market)&src.side_tag.isin(("over","under"))
            season_coverage[season][col]={
                "covered_fixtures":int(z.loc[z[mask],"match_id"].nunique()),
                "defined_fixtures":int(src.loc[defined,"match_id"].nunique()),
                "covered_rows":int(z[mask].sum()),"defined_rows":int(defined.sum())}
    rec=dict(schema="v4_phase2b_features_v1",role=role,probe=smoke,source_rows_sha256=base_sha,
             season_coverage=season_coverage,explicit_alias_exclusions=alias_audit,
             parquet_sha256=sha(p),code_sha256=sha(__file__),rows=len(y),matches=int(y.match_id.nunique()),
             facts_sha256=hashlib.sha256(pd.util.hash_pandas_object(h,index=False).values.tobytes()).hexdigest(),
             covered={k:int(y[k].sum()) for k in MASKS},fixture_covered={col:int(y.loc[y[col].notna(),"match_id"].nunique()) for col in FEATURES},
             min_counts=[4,5,4],history_days=130,prior_days=365,freeze=str(FREEZE),fits=0,
             kickoff_minus_decision_minutes=20,quote_lag_median_minutes=float((x.kickoff_utc-x.quote_time).dt.total_seconds().median()/60),
             quote_bjt_1900=int(x.quote_time.dt.tz_convert("Asia/Shanghai").dt.strftime("%H:%M").eq("19:00").sum()),
             seconds=round(time.monotonic()-start,2))
    t=folder/"receipt.json.tmp";t.write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding="utf-8-sig")
    os.replace(t,folder/"receipt.json")
    print(json.dumps(rec,ensure_ascii=False),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,default=SOURCE)
    p.add_argument("--db",type=Path,default=MAIN/"data/europe_football.sqlite3")
    p.add_argument("--out-root",type=Path,required=True)
    p.add_argument("--role",choices=("dev","stress","both"),default="both")
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    out=a.out_root.resolve()
    require(not out.is_relative_to(a.source.resolve()) and not out.is_relative_to(MAIN.resolve())
            and not out.is_relative_to(ROOT.resolve()),"输出不得覆盖主仓/底表/源码")
    for role in (("dev","stress") if a.role=="both" else (a.role,)):
        build(a.source,a.db,out,role,a.smoke)


if __name__=="__main__":
    main()

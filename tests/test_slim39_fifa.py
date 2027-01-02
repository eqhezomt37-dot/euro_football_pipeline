import csv
import json
from hashlib import sha256

import pandas as pd
import pytest

from app.check_freshness import FIFA_LOAD_FIELDS,FIFA_REQUIRED
from verification.slim39_fifa import FifaSupply
from verification.slim39_isolation_drill import limits

H=("L","11","甲")
A=("L","12","乙")
S="2026-27"
W=("2026-09-10","2026-09-20")
PRE=("2026-08-01","2026-08-10")
FUT=("2026-11-01","2026-11-10")
AT="2026-09-21T18:00:00Z"
KO="2026-09-21T18:20:00Z"
OK="2026-09-21T17:00:00Z"


def table(p,cols,rows):
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        dw=csv.DictWriter(f,fieldnames=cols); dw.writeheader(); dw.writerows(rows)


def make(d,change=None,stamp=None):
    calendar=[dict(zip(("赛季","开始日期","结束日期"),(S,*w))) for w in (PRE,W,FUT)]
    cols=("赛季","窗口开始日期","窗口结束日期","联赛","标准球队ID","球队")
    roster=[dict(zip(cols,(S,*w,*team))) for w in (PRE,W) for team in (H,A)]
    export=[]
    for i,r in enumerate(roster):
        row=dict.fromkeys(FIFA_REQUIRED,"");row.update(r)
        row["窗口名称"]="test";row["球队英文名"]="A" if i%2==0 else "B";row["ESPN球队ID"]=str(i%2+1)
        row.update(dict(zip(FIFA_LOAD_FIELDS,(8,4,1,2,90,50) if i%2==0 else (3,0,0,0,0,0))))
        row["最晚国脚出场UTC"]=r["窗口结束日期"]+"T12:00:00Z" if i%2==0 else ""
        export.append(row)
    if change:
        change(calendar,roster,export)
    table(d/"calendar.csv",("赛季","开始日期","结束日期"),calendar)
    table(d/"roster.csv",cols,roster)
    table(d/"export.csv",FIFA_REQUIRED,export)
    doc={"schema":"m4-fifa-asof-v1"}
    for k in ("calendar","roster","export"):
        doc[k]=dict(source_id="authority:"+k,published_at=OK,received_at=OK,sha256=sha256((d/(k+".csv")).read_bytes()).hexdigest())
    doc["calendar"].update(covered_from="2026-08-01",covered_to="2026-11-10")
    if stamp:stamp(doc)
    blob=json.dumps(doc).encode();(d/"fifa.json").write_bytes(blob)
    return sha256(blob).hexdigest()


def features(tmp_path,change=None,stamp=None):
    return FifaSupply(tmp_path,make(tmp_path,change,stamp),AT)


def test_supplied_active_window_zero_callups_and_direction(tmp_path):
    f=features(tmp_path)
    assert f.longhauls(S,KO,H,A)==(2,0)
    fx={"6000000000":dict(season=S,kickoff_utc=KO,home=H,away=A)}
    keys=[("hcap","corners_asian","home",2),("hcap","corners_asian","away",-2),
          ("total","goals","over",2),("team_total","away_goals","over",0),("team_total","home_goals","under",-2)]
    df=pd.DataFrame(keys,columns=["kind","market_key","side_tag","fifa_longhaul_dir"]).assign(match_id=6000000000,kickoff_utc=KO,decision_at=AT)
    f.check_rows(df,fx)
    with pytest.raises(ValueError,match="direction"):
        f.check_rows(df.assign(fifa_longhaul_dir=0),fx)
    with pytest.raises(ValueError,match="roster"):
        f.longhauls(S,KO,("L","12","甲"),H)


def test_calendar_proven_out_of_window(tmp_path):
    f=features(tmp_path)
    assert f.longhauls(S,"2026-10-07T12:00:00Z",H,A)==(0,0)
    with pytest.raises(ValueError,match="coverage"): f.longhauls(S,"2027-03-07T12:00:00Z",H,A)
    with pytest.raises(ValueError,match="season"): f.longhauls("2025-26",KO,H,A)


@pytest.mark.parametrize("change",[
    lambda c,r,e: e.__delitem__(slice(2,None)),                      # entire current window disappears
    lambda c,r,e:e.pop(),                                            # one active team disappears
    lambda c,r,e:r.append({**r[-1],"球队":"新升班","标准球队ID":"99"}), # completeness beyond previous-window lower bound
    lambda c,r,e:e[-1].update(标准球队ID="73"),                       # swapped stable identity
    lambda c,r,e:e[-2].update(最晚国脚出场UTC=""),                    # positive load, no observation time
    lambda c,r,e:e[-2].update(FIFA窗口跨洲出场人数="-1"),
    lambda c,r,e:c.append(dict(c[-2])),
    lambda c,r,e:r.append(dict(r[-1])),
])
def test_rejects_incomplete_and_ambiguous(tmp_path,change):
    with pytest.raises(ValueError):
        features(tmp_path,change).longhauls(S,KO,H,A)


@pytest.mark.parametrize("stamp",[
    lambda d:d["export"].update(received_at="2026-09-21T18:00:01Z"),
    lambda d:d["roster"].update(published_at="2026-09-21T17:00:01Z"),
    lambda d:d["calendar"].update(published_at="2026-09-21T10:00:00"),
    lambda d:d["roster"].update(source_id=d["export"]["source_id"]),
    lambda d:d["export"].update(sha256="0"*64)])
def test_fact_and_knowledge_clocks(tmp_path,stamp):
    with pytest.raises(ValueError):
        features(tmp_path,stamp=stamp)


def test_event_maturity_not_transit_or_calendar_age(tmp_path):
    late=lambda c,r,e:e[-2].update(最晚国脚出场UTC="2026-09-21T15:30:01Z")
    with pytest.raises(ValueError,match="成熟"):features(tmp_path,late).longhauls(S,KO,H,A)
    on=lambda c,r,e:e[-2].update(最晚国脚出场UTC="2026-09-21T15:30:00Z")
    assert features(tmp_path,on).longhauls(S,KO,H,A)==(2,0)


def test_missing_mount_and_untrusted_manifest(tmp_path):
    pin=make(tmp_path)
    with pytest.raises(ValueError,match="digest"):FifaSupply(tmp_path,"f"*64,AT)
    (tmp_path/"export.csv").unlink()
    with pytest.raises((OSError,ValueError)):FifaSupply(tmp_path,pin,AT)

def test_legacy_missing_stable_id_only_outside_active_window(tmp_path):
    ok=lambda c,r,e:e[0].update(标准球队ID="")
    assert features(tmp_path,ok).longhauls(S,KO,H,A)==(2,0)
    no=lambda c,r,e:e[2].update(标准球队ID="")
    with pytest.raises(ValueError,match="roster"): features(tmp_path,no).longhauls(S,KO,H,A)


def test_caps_follow_parent_not_just_leaf(tmp_path):
    cg=tmp_path/"cgroup";leaf=cg/"child";leaf.mkdir(parents=True)
    (leaf/"cgroup.procs").write_text("123")
    (cg/"cpu.max").write_text("200000 100000");(cg/"memory.max").write_text(str(2**31))
    (leaf/"cpu.max").write_text("max 100000");(leaf/"memory.max").write_text("max")
    assert limits(cg,leaf,8,16*2**30)==dict(effective_vcpu=2.0,effective_memory_bytes=2**31)
    (cg/"memory.max").write_text("max")
    with pytest.raises(ValueError,match="envelope"):limits(cg,leaf,8,16*2**30)
    (cg/"memory.max").write_text(str(2**31));(cg/"cpu.max").write_text("max 100000")
    with pytest.raises(ValueError,match="envelope"):limits(cg,leaf,8,16*2**30)


def test_preexisting_other_season_cannot_turn_active_window_into_zero(tmp_path):
    def add_old_calendar(calendar,roster,export):
        calendar.append({"赛季":"2025-26","开始日期":"2025-09-01","结束日期":"2025-09-11"})
    f=features(tmp_path,add_old_calendar)
    with pytest.raises(ValueError,match="season disagrees with kickoff"):
        f.longhauls("2025-26",KO,H,A)

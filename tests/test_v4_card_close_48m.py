import json
from collections import Counter
import pytest
from scripts import v4_build_card_close_train as b, v4_card_close_48m as c, v4_card_close_48m_jobs as j
from scripts import v4_build_corner_close_train as cc
class DB:
    def __init__(self,rows):self.rows=rows
    def execute(self,sql,params):
        assert "fixture_odds" in sql and " IN (" in sql
        return self.rows

def test_native_close_only_and_no_open_fallback():
    raw={"card_asian":{"closing":{"line":-.5,"home":1.85,"away":1.95},"opening":{"line":0,"home":1.9,"away":1.9}},
         "card_line":{"closing":None,"opening":{"line":4.5,"over":1.9,"under":1.9}},
         "corner_line":{"closing":{"line":9.5,"over":1.9,"under":1.9}}}
    n=Counter();q=b.read_card_sources(DB([(7,json.dumps(raw))]),None,[7],"? ",n)
    assert set(q[7])=={"card_asian"} and q[7]["card_asian"]==(None,{"line":-.5,"home":1.85,"away":1.95},"Bet365_closing","untimed_close")
    assert n["missing:card_line"]==1
    assert b.CardCloseReplay.close_markets=={"card_asian","card_line","home_card_ft","away_card_ft"}
    assert b.CardCloseReplay.persist_parent_values and not cc.CloseReplay.persist_parent_values
    assert cc.CloseReplay.native_markets==cc.NATIVE

def test_invalid_and_duplicate():
    raw={"card_asian":{"closing":{"line":.3,"home":1.9,"away":1.9}},"card_line":{"closing":{"line":4.5,"over":0,"under":1.9}}}
    assert b.read_card_sources(DB([(8,json.dumps(raw))]),None,[8],"?",Counter())[8]=={}
    with pytest.raises(ValueError):b.read_card_sources(DB([(8,"{}"),(8,"{}")]),None,[8],"?",Counter())

def test_changed_grid_only_and_balance():
    p={f"w{i}":{"shared":i%3==0,"row_cost":i+1} for i in range(28)}
    p["freeze"]={"shared":False,"row_cost":40};s=j.split(p)
    assert len(s)==5
    w=[x for xs,_ in s for x in xs]
    assert len(w)==len(set(w)) and set(w)=={w for w,z in p.items() if not z["shared"]}
    assert all(len(j.expected(k))==2 for k in w)
    assert j.split({"w":{"shared":True,"row_cost":1}})==[]

def test_env_signature_only_ignores_host():
    a={"library":"3.4.1","actual_device":"cpu","host":"abc","threads":4}
    assert c.env_sig(a)==c.env_sig(dict(a,host="xyz"))
    assert c.env_sig(a)!=c.env_sig(dict(a,library="2.0.3"))
    assert c.env_sig(a)!=c.env_sig(dict(a,threads=2))

def test_runner_reads_only_immutable_mounted_source():
    assert 'root.mkdir(parents=True,exist_ok=True)' in j.RUNNER
    assert "ccplan.zbin" in j.RUNNER and "scripts.v4_card_close_48m_jobs" in j.RUNNER
    assert "pip install" not in j.RUNNER
    assert "data/v4_true_t20_native_strict7_v7" in j.RUNNER

def test_census_rejects_smoke_and_bad_shared():
    z={"smoke":False,"strict":{"hist":"a"},"close":{"hist":"a"},"shared":True,"cells":[],"close_sha":"x","baseline":{"card":{k:{} for k in c.F}}}
    plan={f"w{i}":dict(z) for i in range(28)};plan["freeze"]=dict(z);j.validate_plan(plan)
    plan["freeze"]["smoke"]=True
    with pytest.raises(ValueError):j.validate_plan(plan)
    plan["freeze"]["smoke"]=False;plan["freeze"]["shared"]=False
    with pytest.raises(ValueError):j.validate_plan(plan)

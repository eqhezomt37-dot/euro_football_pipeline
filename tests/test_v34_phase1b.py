"""All synthetic or metadata-only: no model training and no replay of real selections."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scripts import v34_phase1b_contract as c
from scripts import v34_phase1b as app


def test_explicit_roster_not_inferred_by_intersection():
    assert len(c.WINDOWS)==len(set(c.WINDOWS))==31
    assert set(c.WINDOWS)==set(c.PENDING)|set(c.t.WINDOWS)
    assert len(c.PENDING)*len(c.t.TRAIN_GROUPS)==75 and not set(c.t.WINDOWS)&set(c.PENDING)
    assert "2023-24_2024-06" in c.WINDOWS and not any(w.startswith("2026-27") for w in c.WINDOWS)


def test_cutoff_eligibility_checks_real_row_ids_and_delay():
    t=pd.Timestamp("2025-01-01",tz="UTC")
    d=pd.DataFrame(dict(match_id=np.array([11,22],dtype="int64"),_ko=[t-pd.Timedelta(hours=4)]*2,
                       _ready=[t,t+pd.Timedelta(minutes=5)]))
    later=t+pd.Timedelta(minutes=10)
    counts=c.cutoff_counts(d,later,t)
    assert counts==dict(j_cut_rows=2,d_cut_rows=1,mature_row_xor=1,mature_fixture_xor=1)
    with pytest.raises(ValueError,match="different mature"):
        c.joint_gate(later,t,later,{"J":counts})
    equal=dict(J={"mature_row_xor":0},T={"mature_row_xor":0})
    assert c.joint_gate(later,t,later,equal)==(later,"original_j1")
    assert c.joint_gate(later,t,t+pd.Timedelta(minutes=1),equal)[0]==t
    with pytest.raises(ValueError,match="before first"):
        c.joint_gate(later,t,t-pd.Timedelta(seconds=1),equal)


def make_old(directory,w):
    directory.mkdir(parents=True)
    write=c.t.json_write
    layers={f"L{i}":{"basis":"independent_raw","max_abs_diff":0.} for i in range(1,7)}
    ident=dict(window_id=w,frozen_j1_identity={},runner_sha="x",recipe_sha="y",source_sha={})
    counts={a:1 for a in c.ARMS}
    store=lambda p,rows:pq.write_table(pa.table({"arm":list(rows)}),p)
    for g,arms in c.GROUPS.items():
        data,rec,claim=c.t.arm_paths(directory,g)
        store(data,sorted(arms)); a={s:1 for s in arms}
        if g!="D": write(claim,{"label":g,"identity":ident,"budget_cost":1,"pid":2})
        x=dict(status="PASS",label=g,rows_by_arm=a,row_count=len(a),sha256=c.t.sha_file(data),
               physical_group_fits=int(g!="D"),identity=ident)
        if g=="J": x["J1_layers"]=layers
        write(rec,x)
    p=directory/"predictions.parquet";store(p,sorted(c.ARMS))
    write(directory/"train_receipt.json",dict(status="PASS",window_id=w,rows_by_arm=counts,
        J1_layers=layers,prediction_sha256=c.t.sha_file(p),logical_train_windows_started=3,
        logical_train_windows_done=3,physical_group_fits=3,wall_seconds=1,peak_rss_mib=1))


def test_verify_individual_arm_sha_even_if_aggregate_valid(tmp_path):
    w=c.t.WINDOWS[0];p=tmp_path/w;make_old(p,w)
    assert len(c.verify_window(p,w)["group_sha256"])==4
    with (p/"D.parquet").open("ab") as f: f.write(b"corruption")
    with pytest.raises(ValueError,match="bytes"): c.verify_window(p,w)


def test_resume_ignores_no_unverified_window_and_requires_all_31(tmp_path,monkeypatch):
    old=tmp_path/"old";out=tmp_path/"new";calls=[]
    def verify(p,w,sig=None):
        calls.append((p,w,sig));return {"w":w}
    r=dict(reused={w:{"w":w} for w in c.t.WINDOWS},contract_sha256="test-only")
    monkeypatch.setattr(app,"verify_window",verify)
    one=c.PENDING[0];(out/one).mkdir(parents=True);c.t.json_write(out/one/"train_receipt.json",dict(status="PASS"))
    fs,done,pending=app.output_map(out,old,r)
    assert len(fs)==7 and done==[one] and len(pending)==24 and all((old/w,w,None) in calls for w in c.t.WINDOWS)
    with pytest.raises(ValueError,match="31 complete"):app.output_map(out,old,r,complete=True)
    interrupted=out/pending[0]; interrupted.mkdir()
    _,_,claim=c.t.arm_paths(interrupted,"J"); claim.write_text("{}",encoding="utf-8")
    with pytest.raises(ValueError,match="interrupted"):app.output_map(out,old,r)
    claim.unlink()
    for w in pending:
        (out/w).mkdir(exist_ok=True);c.t.json_write(out/w/"train_receipt.json",dict(status="PASS"))
    fs,done,pending=app.output_map(out,old,r,complete=True)
    assert len(fs)==31 and len(done)==25 and not pending
    with patch.object(app,"verify_window",side_effect=ValueError("bad SHA")):
        with pytest.raises(ValueError,match="bad SHA"):app.output_map(out,old,r,complete=True)


def test_blocked_or_edited_preflight_never_enters_worker(tmp_path):
    p=tmp_path/c.RECEIPT;r=dict(status="BLOCKED",errors=["mismatch"])
    c.t.json_write(p,{**r,"contract_sha256":c.fingerprint(r)})
    with pytest.raises(ValueError,match="no fit"):app.admitted(tmp_path)
    r["status"]="PASS";c.t.json_write(p,{**r,"contract_sha256":"not-the-digest"})
    with pytest.raises(ValueError,match="no fit"):app.admitted(tmp_path)


def test_31_window_evaluator_routes_full_ledger_and_rejects_missing_arm(tmp_path,monkeypatch):
    from scripts import v34_phase1a_evaluate as ev
    from scripts import v34_phase1a_charts as charts
    paths={w:tmp_path/w/"predictions.parquet" for w in c.WINDOWS}
    monkeypatch.setattr(app,"OUT",tmp_path)
    monkeypatch.setattr(app,"output_map",lambda *args,complete: (paths,[],[]) if complete else None)
    p=tmp_path/"d_native_selected.parquet";pd.DataFrame({"x":[]}).to_parquet(p)
    called=[]
    def native(root,ref,*,windows,out):
        assert windows==c.WINDOWS and out==tmp_path
        return dict(status="PASS",full_windows=31,full_summary={},selected_summary={},selected_windows=windows,sha256=c.t.sha_file(p))
    monkeypatch.setattr(app.native,"run",native)
    def evaluate(files,out,*args):
        assert files==[paths[w] for w in c.WINDOWS]
        out.mkdir(exist_ok=True)
        pd.DataFrame({"window_id":c.WINDOWS,"unmatched_keys":0,"max_score_gap":0}).to_csv(out/"native_j1_parity.csv",index=False)
        rows=[dict(window_id=w,arm=a,comparison="within_clock",scope="all") for w in c.WINDOWS for a in c.ARMS]
        pd.DataFrame(rows if not called else rows[:-1]).to_csv(out/"metrics.csv",index=False)
    monkeypatch.setattr(ev,"evaluate",evaluate);monkeypatch.setattr(charts,"plot",lambda ev,out,window_count:called.append(window_count))
    r={"contract_sha256":"test-only"};app.evaluate31(r)
    assert called==[31] and (tmp_path/"full_31w_evaluation"/"complete.json").is_file()
    # Certified replay is idempotent; when proving a missing-arm case start a fresh synthetic run.
    app.evaluate31(r)
    assert called==[31]
    (tmp_path/"full_31w_evaluation"/"complete.json").unlink()
    with pytest.raises(ValueError,match="incomplete 31"):app.evaluate31(r)

def test_shards_are_disjoint_complete_and_reject_accepted():
    groups=[app.selected_windows(None,f"{i}/5") for i in range(1,6)]
    assert all(len(g)==5 for g in groups)
    all_w=[w for g in groups for w in g]
    assert len(set(all_w))==25 and set(all_w)==set(c.PENDING)
    assert app.selected_windows(",".join(groups[2]),None)==groups[2]
    for args in [(c.t.SMOKE,None),(None,"0/5"),(c.PENDING[0],"1/5"),(c.PENDING[0]+","+c.PENDING[0],None)]:
        with pytest.raises(ValueError):app.selected_windows(*args)


def test_strict_expected_same_metadata_no_forged_probabilities(monkeypatch):
    from scripts import v34_phase1a_train as t
    f=pd.DataFrame({"match_id":np.array([2**33+5],dtype="int64")})
    called=[]
    monkeypatch.setattr(t,"make_rows",lambda w,a,c,v,score,raw: called.append((w,a,c,v,score,raw)) or f)
    assert t.strict_expected(t.SMOKE,(None,f)) is f
    assert called[0][:3]==(t.SMOKE,"L-TT-S",t.T20) and called[0][3] is f
    assert np.all(called[0][4]==0) and np.all(called[0][5]==0)


def test_strict_resume_never_erases_started_and_parity_required(tmp_path):
    r={"contract_sha256":"x","t_source_sha256":"y","records":{}}
    w=c.PENDING[0]
    assert app.strict_verified(w,tmp_path,r) is False
    d=tmp_path/w; d.mkdir()
    _,_,claim=c.t.arm_paths(d,"TT-S");claim.write_text("{}",encoding="utf-8")
    with pytest.raises(ValueError,match="spent TT-S"):app.strict_verified(w,tmp_path,r)
    assert claim.exists()
    with pytest.raises(ValueError,match="parity first"):app.parity_gate(r,tmp_path)


def test_two_arm_full_31w_eval_real_aggregation(tmp_path):
    from test_v34_phase1a_evaluate import fixture_book
    from scripts.v34_phase1a_evaluate import evaluate
    frames=[]
    # 每窗只合成三个比赛，真实调用同一8D入口；两个臂均保留完整双边。
    for w in c.WINDOWS:
        mon=w.split("_")[1];season=w.split("_")[0]
        arms=[]
        for a in ("L-TT-S","D-Live"):
            f=fixture_book(a,n=3)
            f["window_id"]=w;f["season"]=season
            for col in ("kickoff_utc","decision_at","sales_day"):
                f[col]=f[col].str.replace("2024-11",mon,regex=False)
            arms.append(f)
        frames.append(pd.concat(arms,ignore_index=True))
    out=tmp_path/"eval"
    evaluate(frames,out,app.read(c.t.ROOT/"model/registry/deployments/active.json"),
             arm_names=("L-TT-S","D-Live"))
    m=pd.read_csv(out/"metrics.csv")
    x=m.loc[m.comparison.eq("within_clock") & m.scope.eq("all")]
    assert len(x)==62
    assert set(zip(x.window_id,x.arm))=={(w,a) for w in c.WINDOWS for a in ("L-TT-S","D-Live")}
    q=pd.read_csv(out/"coverage.csv")
    assert len(q)==31 and q.comparison.eq("L-TT-S:D-Live").all()
    ci=app.read(out/"calendar_intervals.json")
    assert ci and all(len(row["windows"])==31 for row in ci)

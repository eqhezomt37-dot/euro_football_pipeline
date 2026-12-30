"""Bounded, one-window Dev diagnostics. No formal weights written, no pressure input."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
import json
import os
import sqlite3
import time
import numpy as np
import pandas as pd
from scripts.v4_early43f_freeze import file_sha

WINDOW="2025-26_2026-03"
KEY=["match_id","market_key","side_tag","line","is_star","price_origin"]
UNIT=np.array([-1.,-.5,0.,.5,1.])


def read_partition(folder,w):
    summary=json.loads((folder/"summary.json").read_bytes())
    p=folder/w; r=json.loads((p/"receipt.json").read_bytes())
    if file_sha(p/"receipt.json")!=summary["partitions"][w] or file_sha(p/"predictions.parquet")!=r["prediction_sha256"] or r["illegal_mass"]!=0:
        raise ValueError("partition signature disagreement")
    return pd.read_parquet(p/"predictions.parquet"),r


def card(root):
    from scripts import v4_live_devonly_oof as c
    from products.policy import select_v4_online,_FIVE_P
    from verification.live_cutover import recipe
    from products.settlement import settlement_pnl
    from threadpoolctl import threadpool_limits
    b4=c.cd.b4;rt=c.rt
    start=time.monotonic()
    raw,plan,cols,cfg,_,_=c.load()
    ti,vi=plan[WINDOW]
    anchor_tr=raw.loc[ti].loc[lambda x:x.mcat.eq("card")].copy()
    v=raw.loc[vi].loc[lambda x:x.mcat.eq("card")].copy()
    cut=c.cd.fit_boundary(anchor_tr,v,WINDOW)
    train=raw.loc[raw.mcat.eq("card")&raw._ready.lt(cut)&raw._decision.lt(cut)].copy()
    if not train.season.isin(("2022-23","2023-24","2024-25","2025-26")).all():
        raise ValueError("pressure rows")
    def prepare(x):return b4.enrich(b4.contract_quotes(x),"B04_B_5state_init_score")
    tr,va=prepare(train),prepare(v)
    base=root/"artifacts/v4_cards_catchup"
    anchor,rec=read_partition(base/"resid_xgb_31w_devonly_v2",WINDOW)
    if len(anchor_tr)!=rec["train_rows"] or pd.Timestamp(rec["cut"])!=cut or len(va)!=len(anchor):
        raise ValueError("36-month anchor input differs")
    pcols=[rt.XGB+"_"+p for p in _FIVE_P]
    old=anchor.set_index(KEY,verify_integrity=True).loc[pd.MultiIndex.from_frame(va[KEY])]
    if not np.array_equal(old.hk_odds.to_numpy(),va.hk_odds.to_numpy()) or not np.array_equal(old.unit.to_numpy(),va.unit.to_numpy()):
        raise ValueError("card quote or outcome mismatch")
    p0=old[pcols].to_numpy()
    print(f"[{time.strftime('%H:%M:%S')}] 36月原归档 {len(anchor_tr)} 行；全部成熟历史 {len(tr)} 行；开始4拟合",flush=True)
    with threadpool_limits(limits=1):
        prior,_=c.cd.smooth(tr,va,cols)
        res,inner=rt.predict_pair(tr,va,cols,cfg,prior,(rt.XGB,))
    p1=res[rt.XGB]
    mask=b4.geometry(va)[2];legal=(mask[:,None]&(1<<np.arange(5)))>0
    if p1[~legal].any() or p0[~legal].any() or not np.allclose(p1.sum(1),1,atol=1e-12):
        raise ValueError("illegal state")
    print(f"[{time.strftime('%H:%M:%S')}] 全历史头4拟合完成，开始同源策略回放",flush=True)
    pools=[]
    for w in ("2025-26_2026-01","2025-26_2026-02",WINDOW):
        d,dr=read_partition(base/"dual_31w_devonly_v2",w)
        a,ar=read_partition(base/"resid_xgb_31w_devonly_v2",w)
        if dr["identity"]["dev_sha"]!=c.DEV_SHA or ar["contract"]["dev_sha"]!=c.DEV_SHA:raise ValueError("mother pool")
        idx=pd.MultiIndex.from_frame(d.loc[d.mcat.eq("card"),KEY])
        x=a.set_index(KEY,verify_integrity=True).loc[idx]
        if not np.array_equal(x.hk_odds.to_numpy(),d.loc[d.mcat.eq("card"),"hk_odds"].to_numpy()):raise ValueError("price mismatch")
        d.loc[d.mcat.eq("card"),list(_FIVE_P)]=x[pcols].to_numpy()
        pools.append(d)
    pool=pd.concat(pools,ignore_index=True)
    pool["opportunity_key"]=pool.market_key+"|"+pool.kind+"|"+pool.side_tag+"|"+pool.line.astype(str)+"|"+pool.is_star.astype(str)
    pool["ev_unit"]=pool[list(_FIVE_P)].to_numpy()@UNIT
    parallel=pool.copy()
    flag=parallel.window_id.eq(WINDOW)&parallel.mcat.eq("card")
    pred2=va[KEY].copy();pred2[list(_FIVE_P)]=p1
    parallel.loc[flag,list(_FIVE_P)]=pred2.set_index(KEY,verify_integrity=True).loc[pd.MultiIndex.from_frame(parallel.loc[flag,KEY]),list(_FIVE_P)].to_numpy()
    parallel["ev_unit"]=parallel[list(_FIVE_P)].to_numpy()@UNIT
    contract=recipe()[1]["selection"]
    def picks(x):
        z=select_v4_online(x,include_wave_receipts=False,**contract)[0]
        return z.loc[z.window_id.eq(WINDOW)].copy()
    left,right=picks(pool),picks(parallel)
    def ident(z):return set(zip(z.match_id,z.opportunity_key))
    l,r=ident(left),ident(right)
    order=va[KEY].copy();order["a"]=p0@UNIT;order["b"]=p1@UNIT
    best=lambda k:set(zip(*(lambda r:(r.match_id,r.market_key,r.side_tag,r.line))(order.sort_values([k,"market_key","side_tag","line"],ascending=[False,True,True,True],kind="stable").drop_duplicates("match_id"))))
    m0,m1=best("a"),best("b")
    def stats(z):return dict(n=len(z),unbeaten=float(z.unit.ge(0).mean()),pure=float(z.unit.sum()),water=float(settlement_pnl(z.unit,z.hk_odds).sum()))
    print(json.dumps(dict(status="DIAGNOSTIC_DEV_ONLY",window=WINDOW,anchor_36_rows=len(anchor_tr),all_rows=len(tr),
        validation_rows=len(va),fits=4,illegal_mass=0,prob_max_abs=float(np.max(np.abs(p0-p1))),
        card_best_match_overlap=len(m0&m1),card_best_count=len(m0),picks_overlap=len(l&r),removed=len(l-r),added=len(r-l),
        fixed36=stats(left),all_history=stats(right),seconds=time.monotonic()-start),ensure_ascii=False),flush=True)


def early_ticks(root):
    from model.features.early1900_builder import _read_odds_ticks
    from scripts import v4_early_dual_devonly as e
    f=e.DATA; source=pd.read_parquet(f,columns=["match_id","kickoff_utc","season","cutoff_1900_utc"],filters=[("season","==","2025-26")])
    s=source.loc[pd.to_datetime(source.kickoff_utc,utc=True).dt.strftime("%Y-%m").eq("2026-03")].drop_duplicates("match_id")
    c=s.set_index("match_id").cutoff_1900_utc
    db=root/"data/europe_football.sqlite3"
    with closing(sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)) as conn:
        ticks=_read_odds_ticks(conn,c.index,c)
    def snapshot(cut):
        return ticks.loc[ticks.recorded_at.le(ticks.match_id.map(cut))].sort_values("recorded_at",kind="stable").drop_duplicates(["match_id","market_key"],keep="last").set_index(["match_id","market_key"])
    a,b=snapshot(c-pd.Timedelta(minutes=5)),snapshot(c)
    common=a.index.intersection(b.index);values=["src_line","src_first","src_second","src_draw"]
    diff=~(a.loc[common,values].eq(b.loc[common,values])|(a.loc[common,values].isna()&b.loc[common,values].isna())).all(axis=1)
    # 从已验签19:00 OOF重放原合同，区分被迟到账报价波及的旧单与真实18:55反事实。
    from scripts.v4_early43f_stress import tagged,evaluate
    from verification.live_cutover import early_config
    parts=[]
    for w in ("2025-26_2025-12","2025-26_2026-01","2025-26_2026-02",WINDOW):
        z,_=read_partition(e.DEST,w);parts.append(z)
    old=tagged(pd.concat(parts,ignore_index=True))
    selected=evaluate(old,early_config(),"all")
    sel=selected.loc[selected.window_id.eq(WINDOW)]
    late=b.index.difference(a.index)
    late_fixtures=set(late.get_level_values(0))
    direct_count=sum((mid,m) in late for mid,m in zip(sel.match_id,sel.market_key))
    print(json.dumps(dict(status="BLOCKED_18_55_43F_OOF_WEIGHTS_AND_REBUILD",window=WINDOW,fixtures=len(s),raw_ticks=len(ticks),
        pre1855_quote_pairs=len(a),pre1900_quote_pairs=len(b),common_pairs=len(common),quote_changed_pairs=int(diff.sum()),
        changed_fixtures=int(common[diff.to_numpy()].get_level_values(0).nunique()),
        lost_1855_pairs=len(late),late_fixture_count=len(late_fixtures),base1900_orders=len(sel),
        baseline1900_unbeaten=float(sel.unit.ge(0).mean()),baseline1900_pure=float(sel.unit.sum()),
        baseline_orders_same_fixture_as_late_quote=int(sel.match_id.isin(late_fixtures).sum()),
        baseline_orders_exact_late_market=int(direct_count),fits=0,selection_overlap=None,unbeaten_delta=None,pure_delta=None,
        reason="Provider quote history is observable, not the complete 18:55 43F input and monthly Early OOF weights. No later frozen model proxy."),ensure_ascii=False),flush=True)


if __name__=="__main__":
    a=ArgumentParser(__doc__);a.add_argument("arm",choices=("card","early"));a.add_argument("--root",type=Path,required=True)
    args=a.parse_args()
    os.environ.setdefault("V4_RESEARCH_ROOT",str(args.root))
    (card if args.arm=="card" else early_ticks)(args.root)

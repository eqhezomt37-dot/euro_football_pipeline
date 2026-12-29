"""单一全市场数学机制的冻结开发期比较。只落轻量历史统计，不产出实盘单。"""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
if __name__=="__main__":
    os.environ.setdefault("V4_RESEARCH_ROOT","D:/euro_football_pipeline")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import closing
from io import BytesIO
from multiprocessing import get_context, shared_memory
import time
from pathlib import Path

import numpy as np
import pandas as pd
from products.policy import _LiveReplay, _FIVE_P
from scripts import v4_live_policy_tighten as p
s,a=p.s,p.a

def authorized_source(source):
    if source=="old_dual":
        # 此路只读取签名旧 D；当前开发 smoke 严禁访问正在生成的新 D 目录。
        g,_=s.dev_inputs(with_card=False)
        return g,[a.D],{"old_dual_sha":a.DUAL}
    from scripts import v4_live_dual_devonly as d
    g=d.get_full();c=d.read_card_v2();matched=g.mcat.eq("card")
    a.check(d.c.agreement(g.loc[matched],c)["exact"],"不同开发母池不得比较")
    aligned=p.old.aa.align_keys(c,g.loc[matched]).reset_index(drop=True)
    g[a.X]=g[a.D]
    g.loc[matched,a.X]=aligned[a.X].to_numpy()
    for n in _FIVE_P:
        g[a.X+"_"+n]=g[n]
        g.loc[matched,a.X+"_"+n]=aligned[a.X+"_"+n].to_numpy()
    return g,[a.D,a.X],{"new_dual_sha":a.sha(d.DEST/"summary.json"),"new_card_sha":a.sha(d.c.DEST/"summary.json")}

def configs(smoke):
    # 除三项机制外保持同一冻结对照，不搜索其他维度。
    windows=[(None,None),(30,None),(60,None),(90,None),(None,150),(None,250),(None,400)]
    if smoke:windows=[(None,None),(None,150)]
    caps=[("fixed",None,[5,8,10,None]),("ratio",.20,[None]),("ratio",.30,[None])]
    if smoke:caps=[("fixed",None,[5]),("ratio",.20,[None])]
    scopes=["all","observed_only"] if not smoke else ["all"]
    return [(scope,mirror,days,n,mode,ratio,values)
            for scope in scopes for mirror in (False,True) for days,n in windows for mode,ratio,values in caps]

def key_label(arm,scope,mirror,days,n,mode,ratio,cap):
    name="新牌专头组合" if arm==a.X else "双树"
    scope="真报价" if scope=="observed_only" else "全池含推算"
    win=f"最近成熟{n}场" if n else f"最近{days}天" if days else "全部成熟历史"
    capacity=f"当波可见场次×{ratio:.0%}，至少2" if mode=="ratio" else ("不设日硬上限" if cap is None else f"每日上限{cap}")
    return f"{name} | {scope} | {'双边平均' if mirror else '原始五态'} | {win} | {capacity}"

DEFAULT_WORKERS = min(6, os.cpu_count() or 1)


def _input_fields(g):
    fields = p.INPUT + ["market_key","kind","side_tag","line","is_star","is_half","price_origin"]
    return list(dict.fromkeys(fields + [n for n in ("pair_id","pool_tag","snapshot_id","quote_bookmaker",
        "source_bookmaker","bookmaker","quote_timestamp","quote_time","quote_timing") if n in g]))


def _scan_group(g, job, stop=None):
    (arm,scope,mirror), windows, floor, q, water = job
    g = g if scope == "all" else g.loc[g.price_origin.eq("observed")]
    frame = g[_input_fields(g)].assign(ev_unit=g[arm], rowid=g.index.to_numpy(np.int64))
    for n in _FIVE_P:
        frame[n] = g[n if arm == a.D else arm+"_"+n]
    replay = _LiveReplay(frame, ev_floor=floor, water_min=water, mirror_sym=mirror)
    records, summaries = [], {}
    for days,n,mode,ratio,values in windows:
        if stop is not None and stop.is_set():
            break
        cells = [(days,q,cap) for cap in values]
        results = replay.run(cells, history_fixtures=n, cap_mode=mode, cap_ratio=ratio)
        for (_,_,cap),(selected,threshold) in results.items():
            ids = selected.rowid.to_numpy(np.int64)
            # 只有逐行次序也相同才复用统计；不能把同末阈值误当作同一选单。
            key = ids.tobytes()
            if key not in summaries:
                z = g.loc[ids]
                a.check(not z.match_id.duplicated().any(), "同场重复")
                summaries[key] = dict(main=p.stats(z),seasons=p.periods(z,s.DEV),market=p.market(z))
            records.append(dict(key=[arm,scope,mirror,days,n,mode,ratio,cap],
                name=key_label(arm,scope,mirror,days,n,mode,ratio,cap),**summaries[key],last_threshold=threshold))
    return records


def _init_worker(name, size, stop):
    global _FRAME, _STOP
    if os.name == "nt":
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    # 子进程只取进程共享内存中的精简表，不反复读主仓大表，也不把大表随任务 pickle。
    with closing(shared_memory.SharedMemory(name=name)) as region:
        _FRAME = pd.read_parquet(BytesIO(region.buf[:size]), engine="pyarrow", use_threads=False)
    _STOP = stop


def _worker_group(job):
    return _scan_group(_FRAME, job, _STOP)


def scan(g,arms,smoke,floor,q,water,*,workers=1):
    a.check(g.match_id.dtype==np.int64 and set(g.season)<=set(s.DEV) and
            g.decision_at.lt(p.template.h.CUTOFF).all() and g.label_available_at.lt(p.template.h.CUTOFF).all(),
            "只允许成熟的开发三季")
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    groups = {}
    for arm in arms:
        for scope,mirror,days,n,mode,ratio,values in configs(smoke):
            groups.setdefault((arm,scope,mirror), []).append((days,n,mode,ratio,values))
    jobs = [(key,windows,floor,q,water) for key,windows in groups.items()]
    records = [None]*len(jobs)
    count = sum(len(v[-1]) for windows in groups.values() for v in windows)
    start = last = time.monotonic()
    done = 0
    def collect(i, rows):
        nonlocal done, last
        records[i] = rows
        done += len(rows)
        now = time.monotonic()
        print(time.strftime("[%H:%M:%S]")+f" [{done}/{count}] {jobs[i][0]} 同组统计 | 本步 {now-last:.1f}s | "
              f"预计剩余 {(now-start)*(count-done)/done:.0f}s",flush=True)
        last = now
    if workers == 1 or len(jobs) <= 1:
        for i,job in enumerate(jobs):
            collect(i, _scan_group(g, job))
    else:
        # Windows spawn：只发布一次内存 Parquet，传句柄而非 DataFrame。退出释放，不生成磁盘副本。
        preds = [col for arm in arms for col in (arm, *[n if arm==a.D else arm+"_"+n for n in _FIVE_P])]
        cols = list(dict.fromkeys(_input_fields(g)+p.SLIM+preds))
        data = g[cols].to_parquet(index=True, engine="pyarrow", compression=None)
        size = len(data)
        region = shared_memory.SharedMemory(create=True,size=size)
        try:
            region.buf[:size] = data
            del data
            ctx = get_context("spawn")
            stop = ctx.Event()
            pool = ProcessPoolExecutor(max_workers=min(workers,len(jobs)),mp_context=ctx,
                                       initializer=_init_worker,initargs=(region.name,size,stop))
            try:
                futures = {pool.submit(_worker_group,job):i for i,job in enumerate(jobs)}
                for future in as_completed(futures):
                    collect(futures[future],future.result())
            except BaseException:
                stop.set()
                pool.shutdown(wait=False,cancel_futures=True)
                raise
            else:
                pool.shutdown()
        finally:
            region.close()
            region.unlink()
    # 完成顺序与产物顺序分离；仍按原 arm/scope/mirror/窗/cap 的顺序写入。
    return [row for group in records for row in group]


def save(out,g,records,identity):
    # 轻量统计，不写新旧模型归档；两池独立。
    out.mkdir(parents=True,exist_ok=False)
    den=p.source_denoms(g);main=[];annual=[];market=[];risk=[]
    f=lambda x:None if x is None else round(100*x,2)
    for r in records:
        k=r["key"];m=r["main"];ys=r["seasons"];name=r["name"];d=den[k[1]]
        n=m["n"]
        frac=lambda counts:" / ".join(f"{100*i/n:.1f}%" if n else "—" for i in counts)
        row=[name,n,round(n/d["weeks"],2),frac([ys[y]["n"] for y in s.DEV]),
             " / ".join(f"{ys[y]['pure']:+g}" for y in s.DEV),frac(m["market"]),m["odds"],f(m["unb"]),
             f(m["hit"]),m["pure"],m["dd"],m["w"],f(m["roi"]),f"{m['loss']} / {m['days']}d","未读取"]
        main.append(dict(zip(s.NEW,row)));risk.append(dict(方案=name,实水回撤=m["wdd"],最后历史分位=r["last_threshold"]))
        for y,v in ys.items():
            total=d["fixtures"].get(y,0)
            annual.append(dict(方案=name,赛季=y,有效场次=total,出单数=v["n"],出单率=(100*v["n"]/total if total else None),球角牌=str(v["market"]),
                               均水=v["odds"],不败率=f(v["unb"]),纯U=v["pure"],实水W=v["w"],ROI=f(v["roi"])))
        annual.append(dict(方案=name,赛季=s.EXP,状态="未读取"))
        for mcat,v in r["market"].items():market.append(dict(方案=name,市场=mcat,**v))
    paths={}
    for name,rows in (("main_15col.csv",main),("season_4yr.csv",annual),("market_detail.csv",market)):
        dst=out/name;pd.DataFrame(rows).to_csv(dst,index=False,encoding="utf-8-sig",float_format="%.4f");paths[name]=a.sha(dst)
    p.write_json(out/"risk.json",risk);paths["risk.json"]=a.sha(out/"risk.json")
    p.write_json(out/"summary.json",dict(identity=identity,rows=len(g),fixtures=g.match_id.nunique(),cells=len(records),
                                        pressure_rows=0,physical_fits=0,output_sha256=paths),exclusive=True)

def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--mode",choices=["smoke","full"],required=True)
    parser.add_argument("--source",choices=["old_dual","aligned_v2"],default="old_dual")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=DEFAULT_WORKERS)
    parser.add_argument("--floor",type=float,default=.02);parser.add_argument("--quantile",type=float,default=.25)
    parser.add_argument("--water",type=float,default=.60);args=parser.parse_args()
    if args.workers < 1:parser.error("--workers must be positive")
    if args.mode=="smoke" and args.source!="old_dual":parser.error("smoke只读既有旧D签名")
    a.check(not args.out.exists(),"不覆盖原研究结果")
    start=time.monotonic();print(time.strftime("[%H:%M:%S]")+" 加载冻结开发集",flush=True)
    g,arms,ids=authorized_source(args.source)
    if args.mode=="smoke":
        month=g.kickoff_utc.dt.strftime("%Y-%m").min()
        g=g.loc[g.kickoff_utc.dt.strftime("%Y-%m").eq(month)].reset_index(drop=True)
    records=scan(g,arms,args.mode=="smoke",args.floor,args.quantile,args.water,workers=args.workers)
    identity=dict(source=args.source,signatures=ids,mode=args.mode,policy_sha=a.sha(p.CODE_ROOT/"products/policy.py"),
        floor=args.floor,quantile=args.quantile,water=args.water,scope="dev_only",wall_seconds=time.monotonic()-start)
    save(args.out,g,records,identity)
if __name__=="__main__":main()

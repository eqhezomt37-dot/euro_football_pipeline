"""固定历史合同的回放。按 Dev 登记筛查和封单，压力季独立读一次，不提供任何实盘输出。"""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"

if __name__=="__main__":
    os.environ.setdefault("V4_RESEARCH_ROOT","D:/euro_football_pipeline")

import argparse
import subprocess
import hashlib
import itertools
import json
import time
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import psutil
from products.policy import select_v4_online, _batch_live_replay
from scripts import v4_cards_full_template as template, v4_live_recover_oof as recovery
s=template.s; a=s.a; old=s.old
OUT=recovery.OUT
CARD_SOURCE="signed_v1"
DUAL_SOURCE="signed_v1"
CODE_ROOT=Path(__file__).resolve().parents[1]
LEGACY_BASE="87199ba0ee568fd37c4cb508acaa089733820f8e"
ORIGINAL_FULL="5572d933d31168a87f4bfff57924d8b4b839497e996b9f75a354fbe379671222"
INPUT=["match_id","opportunity_key","kickoff_utc","decision_at","label_available_at","eligible","legal_mask","hk_odds"]
SLIM=list(dict.fromkeys(INPUT+["sales_day","season","price_origin","mcat","pure_unit","pnl_w","hit","unbeaten"]))
SEASONS=s.DEV
class Cell(NamedTuple):
    arm:str; pool:str; floor:float; q:float; days:int; cap:int; water:float
    def base(self):return self._replace(floor=.02,q=.25,days=0)
    def human(self):
        name="双树基线" if self.arm==a.D else "替换牌盘模型"
        pool="真实报价" if self.pool=="observed_only" else "全池（含推算）"
        days=f"近{self.days}天" if self.days else "全部成熟历史"
        return f"{name}（{self.arm}）| {pool} | 最低期望纯收益>{self.floor:g} | 历史前{100*(1-self.q):.0f}% | {days} | 日上限{self.cap} | 最低港水{self.water:g}"

def frozen_grid(arms):
    return [Cell(*v) for v in itertools.product(arms,("all","observed_only"),(.02,.04,.06,.08),(.25,.50,.70,.85,.90),(0,30,60,90),(3,5),(.60,.70,.76))]

def json_native(x):
    if isinstance(x,np.generic):return x.item()
    raise TypeError(str(type(x)))

def write_json(path,obj,exclusive=False):
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,suffix=".tmp",delete=False) as f:
        tmp=Path(f.name)
    try:
        with tmp.open("w",encoding="utf-8") as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False,default=json_native)
        if exclusive:os.link(tmp,path)
        else:os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)

def cache_once(path,r):
    # 两个读同一冻结格的进程同时完成时，比较科学结果；只忽略本次耗时/内存，不覆盖。
    try:write_json(path,r,exclusive=True)
    except FileExistsError:
        previous=json.loads(path.read_bytes()); fields=("key","main","season","market","observed_w","last_threshold")
        a.check(all(previous[k]==r[k] for k in fields),"同格两次科学结果不同，拒绝覆盖")

def load_dev(with_x):
    if DUAL_SOURCE=="devonly_v2":
        from scripts import v4_live_dual_devonly as d2
        data=d2.get_full()
    else:
        data,_=s.dev_inputs(with_card=False)
    a.check(data.decision_at.lt(template.h.CUTOFF).all() and data.label_available_at.lt(template.h.CUTOFF).all(),"Dev 有跨界标签")
    if with_x:
        parts=[]
        if DUAL_SOURCE=="devonly_v2":
            from scripts import v4_live_dual_devonly as d2
            a.check(CARD_SOURCE=="devonly_v2","新D不得嫁接旧C")
            parts=[d2.read_card_v2()]
            proof=d2.c.agreement(data.loc[data.mcat.eq("card")],parts[0])
            a.check(proof["exact"],"新D/C源强键、价格、时钟或结算不符")
        elif CARD_SOURCE=="devonly_v2":
            from scripts import v4_live_devonly_oof as v2
            v2.get_verified()  # 新旧母池不一致时先退出，不读压力季、不套旧签名。
            for w in v2.WINDOWS:
                parts.append(pd.read_parquet(v2.DEST/w/"predictions.parquet"))
        else:
            proofs=recovery.golden()
            missing=[w for w in proofs if not (recovery.DEST/(w+".parquet")).is_file()]
            a.check(not missing,f"缺 {len(missing)} 个签名分片，不能锁定两模型/打开压力季")
            for w,digest in proofs.items():
                f=recovery.DEST/(w+".parquet");a.check(a.sha(f)==digest,"逐窗黄金签名不一致："+w)
                parts.append(pd.read_parquet(f,columns=s.KEY+["window_id","season","decision_at","hk_odds","pure_unit",a.D,a.X]+[a.X+"_"+p for p in a.P5]))
                a.check(parts[-1].window_id.eq(w).all() and parts[-1].season.eq(w[:7]).all(),"逐窗赛季漂移")
        m=data.mcat.eq("card");v=pd.concat(parts,ignore_index=True)
        x=old.aa.align_keys(v,data[m]).reset_index()
        for col in ["pure_unit","hk_odds"]:
            a.check(np.array_equal(x[col],data.loc[m,col]),"牌历史结算或价格变动")
        a.check(np.array_equal(s.utc(x.decision_at).array.asi8,data.loc[m,"decision_at"].array.asi8)
                and (CARD_SOURCE=="devonly_v2" or np.allclose(x[a.D],data.loc[m,a.D],atol=2e-15,rtol=0)),"牌时钟或旧模型不一致")
        probs=x[[a.X+"_"+k for k in a.P5]].to_numpy()
        legal=(data.loc[m,"legal_mask"].to_numpy(np.int64)[:,None] & (1<<np.arange(5)))!=0
        old.aa.check_probs(probs,legal,x.pure_unit.to_numpy())
        a.check(np.allclose(probs@a.UNIT,x[a.X],atol=2e-15,rtol=0),"冻结牌预测与概率一阶矩不符")
        if CARD_SOURCE=="devonly_v2":
            a.check(np.array_equal(x["legal_mask"],data.loc[m,"legal_mask"]) and np.array_equal(s.utc(x.label_available_at).array.asi8,data.loc[m,"label_available_at"].array.asi8),"新版牌底表掩码或成熟时间不符")
        data[a.X]=data[a.D].copy();data.loc[m,a.X]=x[a.X].to_numpy()
    return data

def choose(frame,k):
    pool=frame if k.pool=="all" else frame.loc[frame.price_origin.eq("observed")]
    z,meta=select_v4_online(pool[INPUT].assign(ev_unit=pool[k.arm],rowid=pool.index.to_numpy(np.int64)),mode="live_wave",
        cap=k.cap,hard_cap=k.cap,ev_min=k.floor,q_quantile=k.q,history_maturity="mature_only",history_scope="expanding",
        history_days=k.days or None,history_unit="wave_fixture_best",history_ev_floor=k.floor,history_water_min=k.water,
        exec_water_min=k.water,model_id=k.arm,include_wave_receipts=False)
    sel=pool.loc[z.rowid.to_numpy(np.int64)]
    a.check(not sel.match_id.duplicated().any() and sel.groupby("sales_day").size().le(k.cap).all(),"同场重复或超日容量")
    return sel,meta["q_threshold"]

def stats(z):
    v=old.frozen.stats(z,1)
    return dict(n=len(z),unb=v["unbeaten_rate"],hit=v["nonpush_hit"],pure=v["pure_unit"],w=v["pnl_w"],
                dd=v["max_daily_dd_pure_unit"],wdd=v["max_daily_dd_pnl_w"],loss=v["longest_black"],days=v["longest_losing_days"],
                odds=float(z.hk_odds.mean()) if len(z) else None,roi=v["roi"],market=v["markets"])

def periods(z,ns):return {y:stats(z.loc[z.season.eq(y)]) for y in ns}
def market(z):return {m:stats(z.loc[z.mcat.eq(m)]) for m in s.MARKETS}
def timer(start,n,total,task,local):
    elapsed=time.monotonic()-start
    eta=f"{elapsed*(total-n)/n:.0f}s" if n else "待测"
    print(f"[{n}/{total}] {task} | 本步 {local:.1f}s | 预计剩余 {eta}",flush=True)

def init(frame,cells):
    global G,ARCH
    G,ARCH=frame,cells
    if os.name=="nt":psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)

def summarize_cell(k,sel,th,t):
    a.check(not sel.match_id.duplicated().any() and sel.groupby("sales_day").size().le(k.cap).all(),"同场重复或超日容量")
    if DUAL_SOURCE=="signed_v1" and k==k.base() and (k.arm==a.D or CARD_SOURCE=="signed_v1"):
        s.verify_selected(sel,ARCH[(k.pool,k.water,k.cap,k.arm)])
    return dict(key=list(k),main=stats(sel),season=periods(sel,SEASONS),market=market(sel),
        observed_w=float(sel.loc[sel.price_origin.eq("observed"),"pnl_w"].sum()),last_threshold=th,
        peak_mib=old.t.strict_peak_mib(psutil.Process()),seconds=time.monotonic()-t)

def one(k):
    t0=time.monotonic();sel,th=choose(G,k)
    return summarize_cell(k,sel,th,t0)

def grouped(keys):
    t0=time.monotonic()
    first=keys[0]
    a.check(all((k.arm,k.pool,k.floor,k.water)==(first.arm,first.pool,first.floor,first.water) for k in keys),"混用回放预处理")
    pool=G if first.pool=="all" else G.loc[G.price_origin.eq("observed")]
    cells=[(k.days or None,k.q,k.cap) for k in keys]
    pred=_batch_live_replay(pool[INPUT].assign(ev_unit=pool[first.arm],rowid=pool.index.to_numpy(np.int64)),
                           ev_floor=first.floor,water_min=first.water,cells=cells)
    return [summarize_cell(k,pool.loc[pred[cell][0].rowid.to_numpy(np.int64)],pred[cell][1],t0)
            for k,cell in zip(keys,cells)]

def init_worker(with_x,card_source,dual_source,archive):
    global CARD_SOURCE,DUAL_SOURCE
    CARD_SOURCE=card_source
    DUAL_SOURCE=dual_source
    frame=load_dev(with_x)
    init(frame[SLIM+[a.D]+([a.X] if with_x else [])],archive)

def reuse_legacy_d(folder,keys,gauge):
    """只收上一版完整D回执签过的原结果；不写、移除或覆盖旧运行缓存。"""
    path=recovery.OUT/"scan-d_summary.json"
    if not path.is_file():return 0
    rec=json.loads(path.read_bytes());rule=rec["rule"];payload=rule["code_sha"]
    a.check(rec["grid_cells"]==960 and rec["exposure_rows"]==0 and rec["physical_fits"]==0
            and rule["dual_sha"]==a.DUAL and rule["card_map_sha"]==recovery.REF_SHA and len(rec["record_keys_sha"])==960,
            "旧D完成回执身份错误")
    files={"v4_live_policy_tighten.py":"scripts/v4_live_policy_tighten.py","policy.py":"products/policy.py",
           "v4_cards_stress_2627.py":"scripts/v4_cards_stress_2627.py","v4_live_recover_oof.py":"scripts/v4_live_recover_oof.py",
           "v4_cards_full_template.py":"scripts/v4_cards_full_template.py"}
    a.check(set(payload)==set(files),"旧D源码签名清单不齐")
    for n,p in files.items():
        base=subprocess.check_output(["git","-c","safe.directory="+CODE_ROOT.as_posix(),"-C",str(CODE_ROOT),
                                      "show",LEGACY_BASE+":"+p])
        lf=base.replace(b"\r\n",b"\n")
        allowed={hashlib.sha256(b).hexdigest() for b in (base,lf,lf.replace(b"\n",b"\r\n"))}
        a.check(payload[n] in allowed,"旧D不是原交付版本："+n)
    old_dir=recovery.OUT/("cache_"+hashlib.sha256(json.dumps(rule,sort_keys=True).encode()).hexdigest()[:16])
    reused=0
    for k in keys:
        if k.arm!=a.D or gauge(k).exists():continue
        name=gauge(k).name;digest=rec["record_keys_sha"][name]
        r=a.signed(old_dir/name,digest)
        a.check(r["key"]==list(k),"旧D缓存键错误")
        cache_once(gauge(k),r);reused+=1
    return reused

TIERS={"high":.75,"middle":.55,"selective":.35}

def tier_choices(records):
    """三个独立下限，每档每模型最多一项；覆盖较高同一项可重复入档，压力回放只算一次。"""
    data={Cell(*r["key"]):r for r in records}; expected=set(frozen_grid([a.D,a.X]))
    a.check(len(records)==len(expected) and set(data)==expected,"开发网格未全，不能封单")
    def passes(r,b,minimum):
        x,y=r["main"],b["main"];seasons=r["season"];base=b["season"]
        return (x["n"]>0 and x["unb"] is not None and y["unb"] is not None and x["unb"]>=y["unb"]
            and x["pure"]>=y["pure"] and (x["pure"]>y["pure"] or x["unb"]>y["unb"]) and r["observed_w"]>0
            and x["dd"]<=y["dd"] and x["loss"]<=y["loss"] and x["days"]<=y["days"]
            and all(seasons[t]["pure"]>0 and seasons[t]["n"]>=minimum*base[t]["n"] for t in SEASONS))
    winners={}
    for band,minimum in TIERS.items():
        winners[band]=[]
        for arm in (a.D,a.X):
            valid=[]
            for k,r in data.items():
                if k.arm!=arm or k.pool!="observed_only" or k==k.base():continue
                km=k._replace(pool="all");b=data[k.base()]
                if passes(r,b,minimum) and passes(data[km],data[km.base()],minimum):
                    valid.append((r["main"]["unb"]-b["main"]["unb"],r["main"]["pure"]-b["main"]["pure"],
                                  r["observed_w"]-b["observed_w"],k))
            if valid:winners[band].append(sorted(valid,key=lambda v:(-v[0],-v[1],-v[2],v[3]))[0][3])
    return winners

def anchored_choices(records):
    return list(dict.fromkeys(k for keys in tier_choices(records).values() for k in keys))

def rules():
    paths=[Path(__file__),CODE_ROOT/"products/policy.py",Path(s.__file__),Path(recovery.__file__),Path(template.__file__)]
    return dict(dual_source=DUAL_SOURCE,dual_v2_sha=(a.sha(a.BASE/"dual_31w_devonly_v2/summary.json") if DUAL_SOURCE=="devonly_v2" else None),coverage_tiers=TIERS,card_source=CARD_SOURCE,card_v2_sha=(a.sha(a.BASE/"resid_xgb_31w_devonly_v2/summary.json") if CARD_SOURCE=="devonly_v2" and (a.BASE/"resid_xgb_31w_devonly_v2/summary.json").is_file() else None),code_sha={p.name:a.sha(p) for p in paths},dual_sha=a.DUAL,card_map_sha=recovery.REF_SHA,template_sha=ORIGINAL_FULL,
        seasons=list(SEASONS),floors="ev_min and history_ev_floor coupled; not independent effects",
        prior_unit="strictly mature past wave/fixture best; left day inclusive; threshold ties allowed, EV floor strict",
        rule="Both actual-only and all: unbeaten and total Unit >= matched control (one strictly better); daily Unit DD, losing streak/days no worse; observed W >0; each season Unit >0 and per-season count >= tier minimum (75%, 55%, 35%). Rank on actual-only by unbeaten gain, then Unit gain, then actual water gain, then stable key. Max one per model per independent tier, duplicate contracts replayed once. Historical exploratory, not a significance claim.")

def identity():return hashlib.sha256(json.dumps(rules(),sort_keys=True).encode()).hexdigest()[:16]

def source_denoms(g):
    out={}
    for scope in ["all","observed_only"]:
        z=g if scope=="all" else g.loc[g.price_origin.eq("observed")]
        out[scope]={"weeks":pd.to_datetime(z.sales_day).dt.to_period("W-SUN").nunique(),"fixtures":z.groupby("season").match_id.nunique().to_dict()}
    return out

def render(rows,den,*,stress=None,stress_den=None,stem="dev",legacy=None):
    main=[];year=[];markets=[];extra=[]
    pct=lambda v:round(100*v,2) if v is not None else None
    def fmt(q):return " / ".join(f"{100*n/q['n']:.1f}%" if q['n'] else "—" for n in q['market'])
    def annual(label,y,v,denom):
        return dict(方案=label,赛季=y,有效场次=denom,出单数=v["n"] if v else None,
          出单率百分比=(round(100*v["n"]/denom,2) if denom and v else None),球单数=v["market"][0] if v else None,
          角单数=v["market"][1] if v else None,牌单数=v["market"][2] if v else None,均水=v["odds"] if v else None,
          不败率=pct(v["unb"]) if v else None,纯U=v["pure"] if v else None,实水W=v["w"] if v else None,
          实际ROI=pct(v["roi"]) if v else None,状态="已核实" if v is not None else "未评估")
    for r in rows:
        k=Cell(*r["key"]);label=k.human();q=r["main"];sy=r["season"];ex=(stress or {}).get(k)
        n=q["n"];d=den[k.pool];quarters=" / ".join(f"{100*sy[y]['n']/n:.1f}%" if n else "—" for y in SEASONS)
        line=[label,n,round(n/d["weeks"],2),quarters," / ".join(f"{sy[y]['pure']:+g}" for y in SEASONS),fmt(q),q["odds"],
              pct(q["unb"]),pct(q["hit"]),q["pure"],q["dd"],q["w"],pct(q["roi"]),f"{q['loss']} / {q['days']}d",
              f"{ex['main']['n']}单 · {ex['main']['pure']:+g}U / {ex['main']['w']:+.2f}W" if ex is not None else "未评估（非锁定项或未开封）"]
        main.append(dict(zip(s.NEW,line)))
        for y in (*SEASONS,s.EXP):
            if y in SEASONS:
                detail=annual(label,y,sy[y],d["fixtures"][y])
                if r.get("signed_aggregate_only"):detail["状态"]="历史签名汇总；均水缺逐单原件"
                year.append(detail)
            else:year.append(annual(label,y,ex["main"] if ex else None,(stress_den or {}).get(k.pool,{}).get("fixtures",{}).get(y) if ex else None))
        for phase in ["开发三季",s.EXP]:
            mm=r["market"] if phase=="开发三季" else (ex["market"] if ex else {})
            for m,v in mm.items():markets.append(dict(方案=label,样本=phase,市场=m,**v))
        extra.append(dict(key=list(k),dev_water_drawdown=q["wdd"],holdout_water_drawdown=ex["main"]["wdd"] if ex else None))
    if legacy:
        label,v,vexp,zframes=legacy; b=stats(v); yrs=periods(v,SEASONS); total=len(v);weeks=pd.to_datetime(zframes[0].sales_day).dt.to_period("W-SUN").nunique()
        vexp_stats=stats(vexp) if vexp is not None else None
        line=[label,total,total/weeks," / ".join(f"{100*yrs[y]['n']/total:.1f}%" if total else "—" for y in SEASONS),
              " / ".join(f"{yrs[y]['pure']:+g}" for y in SEASONS),fmt(b),b['odds'],pct(b['unb']),pct(b['hit']),b['pure'],b['dd'],b['w'],pct(b['roi']),f"{b['loss']} / {b['days']}d",
              f"{len(vexp)}单 · {vexp_stats['pure']:+g}U / {vexp_stats['w']:+.2f}W" if vexp is not None else "未评估"]
        main.append(dict(zip(s.NEW,line)));extra.append(dict(key=label,dev_water_drawdown=b["wdd"],holdout_water_drawdown=vexp_stats["wdd"] if vexp_stats else None))
        for y in (*SEASONS,s.EXP):
            frame=zframes[0] if y in SEASONS else zframes[1]
            year.append(annual(label,y,yrs.get(y,vexp_stats),frame.loc[frame.season.eq(y)].match_id.nunique() if frame is not None else None))
        for phase,frame in [("历史已有独立窗",v),(s.EXP,vexp)]:
            if frame is not None:
                for m,st in market(frame).items():markets.append(dict(方案=label,样本=phase,市场=m,**st))
    names=["main_15col.csv","season_4yr.csv","market_detail.csv"]
    files=[];prefix="" if stem=="final" else stem+"_"
    for name,values in zip(names,[main,year,markets]):
        path=OUT/(prefix+name);pd.DataFrame(values).to_csv(path,index=False,encoding="utf-8-sig",float_format="%.4f");files.append(path)
    path=OUT/(prefix+"risk.json");write_json(path,extra);files.append(path)
    return {p.name:a.sha(p) for p in files}

def legacy_control(g,target=None):
    v,missing,_=template.load_legacy(g)
    if v is None:return None
    v["sales_day"]=(s.utc(v.decision_at)-pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
    label=f"V3.4 原生规则（独立对照，{31-len(missing)}/31 窗）"
    return label,template.native(v),template.native(target) if target is not None else None,(v,target)

def signed_card_baselines(cells):
    """只用已有归档恢复可核对字段；没有逐单明细就不给均水，不能反推算。"""
    def unpack(x):
        ratio=lambda c:None if x[c] is None else x[c]/100
        return dict(n=x[a.N],unb=ratio(a.NONLOSS),hit=ratio("去走胜率"),pure=x[a.U],w=x[a.W],dd=x[a.UDD],wdd=x[a.WDD],
                    loss=x["最长连黑单"],days=x["最长连亏日"],odds=None,roi=ratio("实际 ROI"),
                    market=s.integer_split(x[a.N],x["球 / 角 / 牌占比"]))
    out=[]
    for (pool,water,cap,arm),cell in cells.items():
        if arm!=a.X:continue
        d=unpack(cell["main"]);d["market"]=[cell["market"][m][a.N] for m in s.MARKETS]
        out.append(dict(key=list(Cell(arm,pool,.02,.25,0,cap,water)),main=d,
                season={t:unpack(cell["season"][t]) for t in SEASONS},market={m:unpack(cell["market"][m]) for m in s.MARKETS},
                signed_aggregate_only=True))
    return out

def scan(step,workers):
    lock_path=OUT/"dev_lock.json"
    if step=="scan" and lock_path.exists():
        lock=json.loads(lock_path.read_bytes())
        a.check(lock["code"]==identity() and a.sha(OUT/"scan_summary.json")==lock["scan_sha"],"已封单签名变化")
        print("同一开发封单已存在，0 重跑",flush=True);return
    smoke=step=="smoke"; arms=(a.D,) if step in ("smoke","baseline","scan-d") else (a.D,a.X)
    start=time.monotonic();timer(start,0,1,"加载开发季签名",0)
    source,arch=a.archived();cells,_=a.matrix(arch);g=load_dev(a.X in arms);den=source_denoms(g)
    keys=frozen_grid(arms) if not smoke else [Cell(a.D,"observed_only",.02,q,days,5,.60) for q,days in ((.25,0),(.9,0),(.9,30))]
    if step=="baseline":keys=[k for k in keys if k==k.base()]
    code=identity(); folder=OUT/("cache_"+code);folder.mkdir(parents=True,exist_ok=True)
    gauge=lambda k: folder/(hashlib.sha256(json.dumps(list(k)).encode()).hexdigest()+".json")
    legacy=legacy_control(g) if not smoke and DUAL_SOURCE=="signed_v1" else None
    reused=reuse_legacy_d(folder,keys,gauge) if DUAL_SOURCE=="signed_v1" else 0
    slim=g[SLIM+list(arms)]; jobs=[k for k in keys if not gauge(k).is_file()]
    init(slim,cells)
    def save(k,r):
        a.check(r["key"]==list(k),"任务键漂移");cache_once(gauge(k),r)
    buckets={}
    for k in jobs:buckets.setdefault((k.arm,k.pool,k.floor,k.water),[]).append(k)
    batches=list(buckets.values());done=0
    def accept(results):
        nonlocal done
        for r in results:
            k=Cell(*r["key"]);save(k,r);done+=1
        timer(start,done,len(jobs),results[0]["key"][0]+" 同组"+str(len(results))+"格",results[-1]["seconds"])
    if workers==1 or smoke:
        for b in batches:accept(grouped(b))
    elif jobs:
        with ProcessPoolExecutor(max_workers=workers,initializer=init_worker,
                                 initargs=(a.X in arms,CARD_SOURCE,DUAL_SOURCE,cells)) as pool:
            pending=[]
            for i,b in enumerate(batches):
                if i and i<workers:time.sleep(1)
                pending.append(pool.submit(grouped,b))
            for f in as_completed(pending):accept(f.result())
    records=[json.loads(gauge(k).read_bytes()) for k in keys]
    a.check(all(r["key"]==list(k) for k,r in zip(keys,records)),"缓存工单键不符")
    tiers=tier_choices(records) if len(arms)==2 else {}
    targets=list(dict.fromkeys(k for ks in tiers.values() for k in ks))
    tiers={name:[list(k) for k in ks] for name,ks in tiers.items()}
    slate=sorted({k for k in keys if k==k.base()}|{z for k in targets for z in (k,k._replace(pool="all"))})
    shown=records+signed_card_baselines(cells) if step=="baseline" and CARD_SOURCE=="signed_v1" else records
    paths=render(shown,den,stem=step,legacy=legacy)
    rec=dict(role="dev_only",mode=step,grid_cells=len(keys),computed_now=len(jobs),exposure_rows=0,physical_fits=0,
             reused_signed_d_cells=reused,seconds=time.monotonic()-start,worker_peak_mib=max(r["peak_mib"] for r in records),denom=den,chosen=[list(k) for k in targets],tier_choices=tiers,
             keys=[list(k) for k in slate],rule=rules(),evidence=paths,source_hash=a.sha(source),record_keys_sha={gauge(k).name:a.sha(gauge(k)) for k in keys})
    if smoke:rec["measured"]=records
    if step=="baseline":
        rec.update(rows=len(shown)+(legacy is not None),C_baseline_source="12 archived aggregate contracts, mean HK absent until signed row OOF available",
                   native_control=(legacy[0] if legacy is not None else "缺原生记录"),retry_after="恢复 31 个逐窗字节后运行 scan，再运行 stress")
    write_json(OUT/(step+"_summary.json"),rec)
    if step=="scan":
        lock=OUT/"dev_lock.json";doc={"code":code,"scan_sha":a.sha(OUT/"scan_summary.json"),"keys":rec["keys"],"tiers":tiers}
        if lock.exists():a.check(json.loads(lock.read_bytes())==doc,"不同的开发单已封，拒绝覆写")
        else:write_json(lock,doc,exclusive=True)
    print(f"已完成 {len(records)} 格，开发季留存 {len(targets)} 个比较项；本步 0 fits、0 压力季行",flush=True)

def stress():
    lock=OUT/"dev_lock.json"; seal=json.loads(lock.read_bytes());scan_path=OUT/"scan_summary.json"
    a.check(seal["code"]==identity() and a.sha(scan_path)==seal["scan_sha"],"封单或回放代码已改变")
    rec=json.loads(scan_path.read_bytes());keys=[Cell(*k) for k in seal["keys"]];folder=OUT/("cache_"+identity());records=[]
    for k,digest in rec["record_keys_sha"].items():records.append(a.signed(folder/k,digest))
    tiers=tier_choices(records);a.check(seal["tiers"]=={n:[list(k) for k in ks] for n,ks in tiers.items()},"三档封单改变")
    accepted=anchored_choices(records);base={k for k in frozen_grid((a.D,a.X)) if k==k.base()}
    a.check(set(keys)==base|{x for k in accepted for x in (k,k._replace(pool="all"))},"压力季名单不等于开发封单")
    g=load_dev(True);template_receipt=a.signed(template.OUT/"summary.json",ORIGINAL_FULL)
    for rel,digest in template_receipt["frozen_sources"].items():a.check(a.sha(template.OUT/rel)==digest,"冻结源变化")
    a.check(a.sha(s.RAW)==s.RAW_SHA,"正式源身份变化")
    if DUAL_SOURCE=="devonly_v2":
        from scripts import v4_live_dual_freeze_devonly as f2
        static=f2.static()
    else:
        static=template.h.frozen_d()
    write_json(OUT/"stress_started.json",{"dev_lock_sha":a.sha(lock),"locked_contracts":len(keys),"frozen_d_id":static["model_asset_id"]},exclusive=True)
    target,scored=template.score_stress(template.OUT,static)
    a.check(scored["card"] and scored["legacy"] and scored["illegal_mass"]==0 and set(target.season)=={s.EXP},"压力季冻结模型不全")
    joined=pd.concat([g[SLIM+[a.D,a.X]],target[SLIM+[a.D,a.X]]],ignore_index=True);out={};start=time.monotonic()
    for i,k in enumerate(keys,1):
        t=time.monotonic();sel,_=choose(joined,k);z=sel.loc[sel.season.eq(s.EXP)];out[k]={"main":stats(z),"market":market(z)}
        timer(start,i,len(keys),k.human(),time.monotonic()-t)
    paths=render(records,rec["denom"],stress=out,stress_den=source_denoms(target),stem="final",legacy=(legacy_control(g,target) if DUAL_SOURCE=="signed_v1" else None))
    write_json(OUT/"summary.json",dict(status="FROZEN_HISTORICAL_REPLAY",holdout="previously exposed historical stress, not unseen",model_fit=0,
        dev_lock_sha=a.sha(lock),heldout_contracts=len(keys),exposure_fixtures=target.match_id.nunique(),output_sha=paths,
        strict_online_snapshot=False,raw_sha=s.RAW_SHA,card_illegal_probability=0,dev_cards_bytes_checked=31),exclusive=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--step",choices=["smoke","baseline","scan-d","scan","stress"],required=True)
    p.add_argument("--workers",type=int,choices=range(1,9),default=6);p.add_argument("--card-source",choices=["signed_v1","devonly_v2"],default="devonly_v2");p.add_argument("--dual-source",choices=["signed_v1","devonly_v2"],default="signed_v1");cfg=p.parse_args()
    CARD_SOURCE=cfg.card_source
    DUAL_SOURCE=cfg.dual_source
    # 新程序不写旧后台任务目录；与旧D仅只读签名回执共享。
    OUT=a.BASE/("live_policy_tighten_aligned_v2_3tiers" if DUAL_SOURCE=="devonly_v2" else "live_policy_tighten_old_d_3tiers_"+CARD_SOURCE)
    OUT.mkdir(parents=True,exist_ok=True)
    if cfg.step=="stress":stress()
    else:scan(cfg.step,cfg.workers)

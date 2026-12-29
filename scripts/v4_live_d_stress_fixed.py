"""固定历史D对照；先锁定已指定的历史合同，再只读压力季一次。"""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
os.environ.setdefault("V4_RESEARCH_ROOT","D:/euro_football_pipeline")
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from products.policy import _batch_live_replay
from scripts import v4_live_policy_tighten as p
s,a,t=p.s,p.a,p.template
SRC=a.BASE/"live_policy_tighten_v2"
OUT=SRC/"d_live_stress_2627"
def fixed():
    choices=[(.02,.25,0,5,w) for w in (.60,.70,.76)]
    choices += [(.06,.5,90,5,w) for w in (.60,.70)]
    choices += [(.06,.7,d,5,w) for d in (60,90) for w in (.60,.70,.76)]
    choices += [(.04,.7,0,5,.76),(.08,.85,30,5,.60),(.08,.85,30,5,.70)]
    return [p.Cell(a.D,scope,*k) for scope in ("all","observed_only") for k in choices]
def dev_receipts(keys):
    source=SRC/"scan-d_summary.json";r=json.loads(source.read_bytes())
    a.check(r["mode"]=="scan-d" and r["grid_cells"]==960 and r["exposure_rows"]==0 and r["physical_fits"]==0
           and r["rule"]["dual_sha"]==a.DUAL and r["rule"]["template_sha"]==p.ORIGINAL_FULL,"开发冻结回执错误")
    # 依据原提交源码身份；旧Grid不接受新运行结果代替。
    from subprocess import check_output
    files={"v4_live_policy_tighten.py":"scripts/v4_live_policy_tighten.py","policy.py":"products/policy.py",
           "v4_cards_stress_2627.py":"scripts/v4_cards_stress_2627.py","v4_live_recover_oof.py":"scripts/v4_live_recover_oof.py",
           "v4_cards_full_template.py":"scripts/v4_cards_full_template.py"}
    rule=r["rule"]
    for name,path in files.items():
        b=check_output(["git","-c","safe.directory="+p.CODE_ROOT.as_posix(),"show","6de7e342f2c372baac259842fabe98f4b6eb6217:"+path])
        lf=b.replace(b"\r\n",b"\n")
        a.check(rule["code_sha"][name] in {hashlib.sha256(z).hexdigest() for z in (b,lf,lf.replace(b"\n",b"\r\n"))},"开发回执来源变化")
    folder=SRC/("cache_"+hashlib.sha256(json.dumps(rule,sort_keys=True).encode()).hexdigest()[:16])
    names=[hashlib.sha256(json.dumps(list(k)).encode()).hexdigest()+".json" for k in keys]
    rec=[a.signed(folder/n,r["record_keys_sha"][n]) for n in names]
    a.check(all(z["key"]==list(k) for z,k in zip(rec,keys)),"开发缓存键不符")
    return rec,r["denom"],a.sha(source)
def directions(z,k):
    q=z.loc[z.mcat.eq("card")].copy()
    q["direction"]=np.where(q.kind.isin(["hcap","handicap"]), "让牌",np.where(q.side_tag.eq("over"),"大牌","小牌"))
    out=[]
    for d in ("大牌","小牌","让牌"):
        f=q.loc[q.direction.eq(d)]
        out.append(dict(方案=k.human() if isinstance(k,p.Cell) else k,方向=d,**p.stats(f)))
    return out

def main():
    started=time.monotonic();keys=fixed();records,den,digest=dev_receipts(keys);g=p.load_dev(False)
    template=a.signed(t.OUT/"summary.json",p.ORIGINAL_FULL)
    for name,h in template["frozen_sources"].items():a.check(a.sha(t.OUT/name)==h,"冻结来源变化")
    a.check(a.sha(s.RAW)==s.RAW_SHA,"压力历史源变化")
    static=t.h.frozen_d()
    OUT.mkdir(parents=True,exist_ok=True);p.OUT=OUT
    lock={"contracts":[list(k) for k in keys],"dev_summary_sha":digest,
          "frozen_receipt_sha":p.ORIGINAL_FULL,"fixed":True,"no_selection":True}
    p.write_json(OUT/"stress_started.json",lock,exclusive=True)
    print("[1/3] 开发固定对照已签名 | 进入一次历史压力体检",flush=True)
    target,info=t.score_stress(t.OUT,static,include_card=False)
    a.check(info["legacy"] and info["illegal_mass"]==0 and set(target.season)=={s.EXP},"只读预测源不齐")
    # 老双树冻结参数，一次性量出历史对照；压力季仅描述，不改名单。
    fields=list(dict.fromkeys(p.SLIM+[a.D,"kind","side_tag"]))
    joined=pd.concat([g[fields],target[fields]],ignore_index=True)
    groups={}
    for k in keys:groups.setdefault((k.pool,k.floor,k.water),[]).append(k)
    results={};dirs=[];done=0
    for (scope,floor,water),ks in groups.items():
        f=joined if scope=="all" else joined.loc[joined.price_origin.eq("observed")]
        cs=[(k.days or None,k.q,k.cap) for k in ks]
        selected=_batch_live_replay(f[p.INPUT].assign(ev_unit=f[a.D],rowid=f.index.to_numpy(np.int64)),
                                    ev_floor=floor,water_min=water,cells=cs)
        for k,c in zip(ks,cs):
            v=f.loc[selected[c][0].rowid.to_numpy(np.int64)]
            z=v.loc[v.season.eq(s.EXP)]
            results[k]={"main":p.stats(z),"market":p.market(z)}
            dirs.extend(directions(z,k));done+=1
        p.timer(started,done,len(keys),"固定历史对照",0)
    legacy=p.legacy_control(g,target)
    a.check(legacy is not None and legacy[2] is not None,"V3.4 独立历史对照缺失")
    dirs.extend(directions(legacy[2],legacy[0]))
    hashes=p.render(records,den,stress=results,stress_den=p.source_denoms(target),stem="final",legacy=legacy)
    dp=OUT/"card_direction.csv";pd.DataFrame(dirs).to_csv(dp,index=False,encoding="utf-8-sig");hashes[dp.name]=a.sha(dp)
    rec={"kind":"fixed historical descriptive comparison","frozen_models":True,"fit_count":0,
          "strict_online_snapshot":False,"dev_summary_sha":digest,"source_sha":s.RAW_SHA,
          "dev_cells":len(keys),"stress_fixtures":target.match_id.nunique(),"stress_rows":len(target),
          "results":[dict(key=list(k),**results[k]) for k in keys],"output_sha256":hashes,
          "legacy_pressure":p.stats(legacy[2]),"wall_seconds":time.monotonic()-started}
    p.write_json(OUT/"summary.json",rec,exclusive=True);print("[3/3] 已发布只读历史结果",flush=True)
if __name__=="__main__":main()

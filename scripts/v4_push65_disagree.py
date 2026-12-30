"""31窗同源分歧试验：冻结牌头，球角双树分别镜像后取较低的期望纯单位，不生成新概率。"""
import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from products.policy import _batch_live_replay, _FIVE_P, _online_pool, mirror_five_state

CELL = (60, .70, None)
BASE = "新牌专头＋双边镜像"
MIN = "新牌不变＋球角取双树下界"
SIX = {"2023-24_2023-11", "2023-24_2024-03", "2024-25_2024-11",
       "2024-25_2025-03", "2025-26_2025-11", "2025-26_2026-03"}
U = np.array([-1., -.5, 0., .5, 1.])


def project_scores(source, fields, card_arm):
    """先复用资格/时钟，再投影各树；相同强键/源已内置于五态镜像算子。"""
    if not source.index.is_unique or source.match_id.dtype != np.int64:
        raise ValueError("索引重复或比赛键不是 int64")
    raw = source[fields].copy()
    raw["rowid"] = source.index.to_numpy(np.int64)
    raw["ev_unit"] = source[card_arm]
    for k in _FIVE_P:
        raw[k] = source[card_arm + "_" + k]
    raw = _online_pool(raw, "live_wave", mirror_sym=True)
    combined = mirror_five_state(raw)
    result = combined.loc[:, [c for c in fields if c in combined] + ["rowid"]].copy()
    result[BASE] = combined.ev_unit
    result[MIN] = result[BASE]
    pos = source.loc[raw.rowid, "mcat"].ne("card").to_numpy()
    if np.any(pos):
        part = raw.loc[pos].copy()
        src = source.loc[part.rowid]
        scores = []
        for name in ("lgbm", "xgb"):
            part["ev_unit"] = src["ev_unit_" + name].to_numpy()
            for k in _FIVE_P:
                part[k] = src[k + "_" + name].to_numpy()
            if not np.allclose(part[list(_FIVE_P)].to_numpy() @ U, part.ev_unit, atol=2e-14, rtol=0):
                raise ValueError("成员分数与五态不一致")
            scores.append(mirror_five_state(part).ev_unit.to_numpy())
        if not np.allclose(combined.loc[pos, "ev_unit"], .5*(scores[0]+scores[1]), atol=2e-14, rtol=0):
            raise ValueError("非牌基线不等于两棵树的同源概率均值")
        result.loc[pos, MIN] = np.minimum(*scores)
    return result


def choose(frame, arm, scope):
    """真报价先去推算，再独立生成历史、门限和逐波容量。标量不冒充五态。"""
    use = frame if scope == "all" else frame[frame.price_origin.eq("observed")]
    cols = ["match_id", "opportunity_key", "kickoff_utc", "decision_at", "label_available_at",
            "eligible", "legal_mask", "hk_odds", "rowid"]
    result = _batch_live_replay(use[cols].assign(ev_unit=use[arm]), ev_floor=.06, water_min=.70,
                                cells=[CELL], cap_mode="ratio", cap_ratio=.30, mirror_sym=False)
    picked, th = result[CELL]
    if picked.match_id.duplicated().any():
        raise ValueError("同场重复")
    return picked.rowid.to_numpy(np.int64), th


def main(out):
    import psutil
    from scripts import v4_live_policy_deepdive as v
    p, a, s = v.p, v.a, v.s
    start = time.monotonic()
    def log(n, msg):
        elapsed = time.monotonic() - start
        print(time.strftime("[%H:%M:%S]") + f" [{n}/6] {msg} | 已用 {elapsed:.1f}s | "
              + (f"预计剩余 {elapsed*(6-n)/n:.0f}s" if n else "预计剩余待测"), flush=True)
    log(0, "读取签名开发预测")
    g, _, signatures = v.authorized_source("aligned_v2")
    if set(g.season) != set(s.DEV) or g.window_id.nunique() != 31:
        raise ValueError("非完整开发31窗")
    f = project_scores(g, v._input_fields(g), a.X)
    den = p.source_denoms(g)
    log(1, "31窗源码/预测验签与合法镜像完成")
    raw, annual, tables, obs = [], [], [], []
    for i, (scope, arm) in enumerate((k,b) for k in ("all","observed_only") for b in (BASE,MIN)):
        ids, th = choose(f, arm, scope)
        z = g.loc[ids]
        for title, sub, source in (("31窗",z,g),("可比6窗",z[z.window_id.isin(SIX)],g[g.window_id.isin(SIX)])):
            # 六窗是31窗连续历史先做因果回放，再取对应月；不挪用未来，也不跨空档重置历史。
            ds = den[scope] if title=="31窗" else p.source_denoms(source)[scope]
            label = f"{title} | {arm}"
            m = p.stats(sub); yy = p.periods(sub,s.DEV)
            names = lambda k: " / ".join(str(yy[y][k]) for y in s.DEV)
            frac = lambda arr: " / ".join(f"{100*j/m['n']:.1f}%" for j in arr)
            raw.append(dict(cohort=title,arm=arm,pool=scope,last_threshold_31w=th,**m))
            if title=="31窗" and arm==BASE:
                gold=(1322,298.,146.1055) if scope=="all" else (1326,257.5,103.3100)
                if m["n"]!=gold[0] or (gold[1] is not None and m["pure"]!=gold[1]) or abs(m["w"]-gold[2])>.000051:
                    raise ValueError(f"基线未复现：{scope} {m}")
            if scope=="all":
                tables.append(dict(zip(s.NEW,[label,m["n"],round(m["n"]/ds["weeks"],2),
                    frac([yy[y]["n"] for y in s.DEV]),names("pure"),frac(m["market"]),m["odds"],
                    100*m["unb"],100*m["hit"],m["pure"],m["dd"],m["w"],100*m["roi"],
                    f"{m['loss']} / {m['days']}d","待AGY只读补齐"])))
            else:
                obs.append(dict(方案=label,注数=m["n"],不败率=100*m["unb"],纯U=m["pure"],
                                实水W=m["w"],实水ROI=100*m["roi"]))
            for y, ym in yy.items():
                annual.append(dict(方案=label,报价池=scope,赛季=y,有效场次=ds["fixtures"][y],**ym))
        log(i+2,f"{scope} {arm} 完成")
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("all_15",tables),("observed_6",obs),("seasons",annual)):
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.4f")
    manifest = a.BASE / "dual_31w_devonly_v2/frozen_d/manifest.json"
    m = dict(source_sha=signatures,rows=len(g),fixtures=int(g.match_id.nunique()),windows=31,
             members="goal/corner: min of individually mirrored five-state expected units; card specialist unchanged",
             scores_changed=int((f[MIN] < f[BASE]-1e-12).sum()),
             policy_sha=a.sha(p.CODE_ROOT/"products/policy.py"),eligible_cols=v._input_fields(g),
             contract=dict(ev_floor=.06,history_days=60,quantile=.70,water=.70,ratio=.30,hard_cap=None),
             results=raw, wall_seconds=time.monotonic()-start, peak_mib=p.old.t.strict_peak_mib(psutil.Process()),
             fits=0, stress_rows=0, frozen_manifest_present=manifest.is_file(),
             table_sha={k:a.sha(out/k) for k in ("all_15.csv","observed_6.csv","seasons.csv")})
    p.write_json(out/"receipt.json",m)
    log(6,"三表与签名已写入")
    print(json.dumps([x for x in raw if x["cohort"]=="31窗"],ensure_ascii=False,default=p.json_native),flush=True)


def pressure_members(h, frame, features, static):
    """权威 predict_dual 只返回均值；截取同一次调用的两组合法五态，不额外拟合/预测。"""
    from unittest.mock import patch
    import lightgbm as lgb
    import xgboost as xgb
    arrays = {"lgbm": np.zeros((len(frame), 5)), "xgb": np.zeros((len(frame), 5))}
    counts = dict.fromkeys(arrays, 0)
    which = [None]
    def marked(original, family):
        def predict(*args, **kw):
            if which[0] is not None:
                raise ValueError("冻结成员的合法投影未完成")
            result = original(*args, **kw); which[0] = family
            return result
        return predict
    restrict = h.b4._restrict
    def collect(*args, **kw):
        result = restrict(*args, **kw)
        if which[0] in arrays:
            family=which[0]; arrays[family]+=result; counts[family]+=1; which[0]=None
        return result
    with patch.object(lgb.Booster,"predict",marked(lgb.Booster.predict,"lgbm")), \
         patch.object(xgb.Booster,"predict",marked(xgb.Booster.predict,"xgb")), \
         patch.object(h.b4,"_restrict",collect):
        both = h.predict_dual(frame,features,static)
    if counts != dict.fromkeys(arrays,len(h.SLOTS)) or which[0] is not None:
        raise ValueError(f"成员预测次序/数量不符：{counts}")
    members = {name:x/len(h.SLOTS) for name,x in arrays.items()}
    if not np.allclose(both,.5*(members["lgbm"]+members["xgb"]),rtol=0,atol=1e-14):
        raise ValueError("冻结成员分组不能复原权威均值")
    return both,members


def stress_only(out):
    """已冻结的 Dev 两臂作只读历史重构。唯一输出目录中持久化已验证的诊断母表。"""
    from scripts import v4_live_policy_deepdive as v, v4_live_dual_freeze_devonly as fd
    p,s,a,t=v.p,v.s,v.a,v.p.template
    start=time.monotonic()
    def step(n,label):
        dt=time.monotonic()-start
        print(f"[{n}/5] {label} | 已用 {dt:.1f}s | 预计剩余 {dt*(5-n)/n:.0f}s",flush=True)
    rec=json.loads((out/"receipt.json").read_bytes())
    a.check(rec["windows"]==31 and len(rec["results"])==8 and rec["fits"]==0 and
            rec["contract"]==dict(ev_floor=.06,history_days=60,quantile=.7,water=.7,ratio=.3,hard_cap=None),
            "开发锁定回执缺失或策略改变")
    for file,digest in rec["table_sha"].items(): a.check(a.sha(out/file)==digest,"开发结果已改变")
    freeze=fd.manifest(); static=fd.static_from(fd.DEST,freeze)
    seal=a.signed(t.OUT/"summary.json",p.ORIGINAL_FULL)
    for file,digest in seal["frozen_sources"].items(): a.check(a.sha(t.OUT/file)==digest,"正式冻结包已改变")
    a.check(a.sha(s.RAW)==s.RAW_SHA and freeze["identity"]["dev_sha"]==fd.c.DEV_SHA,"正式源身份改变")
    info=json.loads((t.OUT/"dev.json").read_bytes())
    a.check(info["dev_sha"]==fd.c.DEV_SHA and info["source_sha"]==s.RAW_SHA and info["exposure_rows"]==0,
            "外层冻结数据身份不一致")
    f=t.input_frame("stress",t.cols_of(static),labels=False)
    a.check(set(f.season)=={s.EXP} and "unit" not in f and "label_available_at" not in f,
            "压力标签进入特征")
    # 比较的历史宽度仅60天：首个压力波与最后成熟Dev记录间隔超过60天，无开发历史可漏拼。
    a.check(f.decision_at.min()-pd.Timestamp(info["max_ready"])>pd.Timedelta(days=60),"压力回放需要拼接开发尾部")
    step(1,"开发封单、冻结模型、压力母表验签")
    f=t.f14(f,static)
    e=t.h.b4.enrich(t.h.b4.contract_quotes(f),"B04_B_5state_init_score")
    features=[x[0] for x in static["model"]["feature_schema"]]
    mask=t.h.b4.geometry(e)[2]; legal=(mask[:,None]&(1<<np.arange(5)))!=0
    both,members=pressure_members(t.h,e,features,static)
    step(2,"冻结十份双树权重同一轮单核推理")
    card_dir=t.OUT/"frozen_card"; pri,booster=t.h.load_card(card_dir,features,fd.c.DEV_SHA)
    cp=both.copy(); ix=f.mcat.eq("card").to_numpy()
    cp[ix]=t.h.predict_card(e.loc[ix],features,pri,booster)
    for mat in (both,cp,*members.values()):
        a.check(np.isfinite(mat).all() and (mat>=0).all() and not mat[~legal].any() and
                np.allclose(mat.sum(1),1.,rtol=0,atol=1e-12),"非法冻结概率")
    f["legal_mask"]=mask
    for name,pr in ((a.D,both),(a.X,cp),*members.items()):
        f[name if name in (a.D,a.X) else "ev_unit_"+name]=pr@U
        for j,k in enumerate(_FIVE_P):
            col=k if name==a.D else name+"_"+k if name==a.X else k+"_"+name
            f[col]=pr[:,j]
    f=t.attach_target_labels(f) # 冻结推理已全部结束，之后仅核算结果
    fields=list(rec["eligible_cols"])
    core=list(dict.fromkeys(fields+[c for c in t.STATIC_META if c in f]+p.SLIM+
         ["rel_round","team_played_min",a.D,a.X]+list(_FIVE_P)+
         [a.X+"_"+k for k in _FIVE_P]+["ev_unit_"+name for name in members]+[k+"_"+name for name in members for k in _FIVE_P]))
    f=f[core].copy()
    tmp=out/"stress_full.parquet.tmp"; f.to_parquet(tmp,index=False); tmp.replace(out/"stress_full.parquet")
    sha=a.sha(out/"stress_full.parquet")
    manifest=dict(role="read_only_reconstructed_counterfactual",fits=0,rows=len(f),fixtures=int(f.match_id.nunique()),
        pressure_is_selection_input=False, development_sha=fd.c.DEV_SHA, frozen_dual_sha=a.sha(fd.DEST/"manifest.json"),
        frozen_card_sha=a.sha(card_dir/"manifest.json"),raw_sha=s.RAW_SHA,parquet_sha=sha,
        selector_identity_fields=fields,dev_latest_ready=info["max_ready"],pressure_earliest_decision=str(f.decision_at.min()),
        member_projection_matches_authority=True,member_seeds=list(t.h.SLOTS))
    p.write_json(out/"stress_manifest.json",manifest)
    step(3,"完成成熟结算关联并发布只读数据供护栏共同验收")
    resolved=project_scores(f,fields,a.X)
    results=[]
    for scope in ("all","observed_only"):
        for arm in (BASE,MIN):
            ids,th=choose(resolved,arm,scope); m=p.stats(f.loc[ids])
            results.append(dict(pool=scope,arm=arm,last_threshold=th,**m))
    step(4,"四个预先锁定合同结束")
    for m in results:
        if m["arm"]==BASE:
            n,u,w=(165,17,.71) if m["pool"]=="all" else (164,14.5,-2.56)
            a.check(m["n"]==n and m["pure"]==u and abs(m["w"]-w)<=.0051,
                "与AGY四季零训练对照不一致，不对外报告实验差值："+str(m))
    p.write_json(out/"stress_receipt.json",dict(**manifest,results=results,wall_seconds=time.monotonic()-start))
    publish_stress_tables(out)
    step(5,"四季三表已写入")
    print(json.dumps(results,ensure_ascii=False,default=p.json_native),flush=True)


def publish_stress_tables(out):
    """从验签后的开发结果与压力回执出三表，不重新推理。"""
    from scripts import v4_live_policy_tighten as p
    src=json.loads((out/"receipt.json").read_bytes()); rec=json.loads((out/"stress_receipt.json").read_bytes())
    for file,digest in src["table_sha"].items(): p.a.check(p.a.sha(out/file)==digest,"开发结果已改变")
    p.a.check(p.a.sha(out/"stress_full.parquet")==rec["parquet_sha"],"压力母表已改变")
    tab=pd.read_csv(out/"all_15.csv",encoding="utf-8-sig")
    obs=pd.read_csv(out/"observed_6.csv",encoding="utf-8-sig")
    annual=pd.read_csv(out/"seasons.csv",encoding="utf-8-sig")
    full={m["arm"]:m for m in rec["results"] if m["pool"]=="all"}
    for i,name in enumerate(tab.iloc[:,0]):
        m=full[name.split(" | ")[1]]
        tab.iat[i,-1]=f"{m['n']}单 · {100*m['unb']:.2f}% · {m['pure']:+g}U / {m['w']:+.2f}W"
    for m in rec["results"]:
        title=f"只读压力季 | {m['arm']}"
        if m["pool"]=="observed_only":
            obs.loc[len(obs)]=[title,m["n"],100*m["unb"],m["pure"],m["w"],100*m["roi"]]
        annual.loc[len(annual)]=dict(方案=title,报价池=m["pool"],赛季="2026-27",有效场次=rec["fixtures"],**m)
    dest={}
    for name,t in (("all_15_with_stress.csv",tab),("observed_6_with_stress.csv",obs),("seasons_with_stress.csv",annual)):
        t.to_csv(out/name,index=False,encoding="utf-8-sig",float_format="%.4f"); dest[name]=p.a.sha(out/name)
    p.write_json(out/"tables_with_stress.json",dict(dev_receipt=p.a.sha(out/"receipt.json"),
        stress_receipt=p.a.sha(out/"stress_receipt.json"),tables=dest))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--stress-only",action="store_true")
    modes.add_argument("--publish-tables",action="store_true")
    opts=parser.parse_args()
    (publish_stress_tables if opts.publish_tables else stress_only if opts.stress_only else main)(opts.out)

"""Render 10 high-resolution research charts from frozen OOF caches and P1 receipts."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import ctypes
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[3]
ART=ROOT/"artifacts/m3_v34_h2h"
CACHE=ART/"cache";P1=ART/"p1";P0=ART/"p0";OUT=ART/"charts"
MAIN=Path(r"D:\euro_football_pipeline")
V34_E=MAIN/"artifacts/m3_mic/agent_m/dev_early_picks.csv"
V34_L=MAIN/"artifacts/m3_mic/agent_m/dev_live_picks.csv"
SEASONS=("2023-24","2024-25","2025-26")
plt.rcParams.update({"font.sans-serif":["Microsoft YaHei","SimHei","Noto Sans CJK SC","DejaVu Sans"],"axes.unicode_minus":False,"figure.facecolor":"white","axes.facecolor":"white"})


def below_normal()->None:
    if os.name=="nt":
        try:ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
        except Exception:pass


def import_p1():
    spec=importlib.util.spec_from_file_location("h2h_p1",ROOT/"research/experiments/EXP-V4-V34-H2H/s2_p1_mechanisms.py")
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def finish(d:pd.DataFrame)->pd.DataFrame:
    x=d.copy();x["match_id"]=pd.to_numeric(x.match_id,errors="raise").to_numpy(dtype=np.int64);x["kickoff_utc"]=pd.to_datetime(x.kickoff_utc,utc=True);x["sales_day"]=(x.kickoff_utc-pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d");x["pnl"]=np.where(x.unit.to_numpy(float)>0,x.unit.to_numpy(float)*x.hk_odds.to_numpy(float),x.unit.to_numpy(float));return x


def metric(d:pd.DataFrame)->dict:
    if d.empty:return {"n":0,"unb":np.nan,"unit":np.nan,"pnl":np.nan,"dd":np.nan}
    daily=d.groupby("sales_day").unit.sum().to_numpy(float);cum=np.r_[0.,np.cumsum(daily)];dd=float(np.max(np.maximum.accumulate(cum)-cum))
    return {"n":len(d),"unb":d.y_unb.mean(),"unit":d.unit.mean(),"pnl":d.pnl.mean(),"unit_total":d.unit.sum(),"pnl_total":d.pnl.sum(),"dd":dd}


def selected(mod,data):
    return {
        "v34_early":finish(pd.read_csv(V34_E)),"v34_live":finish(pd.read_csv(V34_L)),
        "v4_early_p11":finish(mod.causal_select(data["v4_early"],"ev_unit",.70,cap=3,causal_live=False)[0]),
        "v4_early_p19":finish(mod.causal_select(data["v4_early"],"ev_unit",.70,cap=5,causal_live=False)[0]),
        "v4_live_p11":finish(mod.causal_select(data["v4_live"],"ev_unit",.60,cap=3,causal_live=True)[0]),
        "v4_live_p19":finish(mod.causal_select(data["v4_live"],"ev_unit",.60,cap=5,causal_live=True)[0]),
        "v4_t20_p19":finish(mod.causal_select(data["v4_t20"],"ev_unit",.60,cap=5,causal_live=True)[0]),
    }


def style(ax,title,xlabel,ylabel):
    ax.set_title(title,fontsize=12,fontweight="bold");ax.set_xlabel(xlabel);ax.set_ylabel(ylabel);ax.grid(alpha=.22)


def save(fig,name):
    fig.text(.5,.012,"真实 OOF 实测 / 0-fit  |  Dev 31窗：2023-24..2025-26  |  90分钟结算；实水按 settlement_pnl",ha="center",fontsize=8,color="#555")
    fig.tight_layout(rect=(0,.035,1,1));fig.savefig(OUT/name,dpi=300,bbox_inches="tight");plt.close(fig)


def chart1(sel):
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    for ax,track,pairs in ((axs[0],"Early",[("V3.4 现役",sel["v34_early"]),("V4 P11 g0.70",sel["v4_early_p11"]),("V4 P19 g0.70",sel["v4_early_p19"])]),(axs[1],"Live J1",[("V3.4 现役",sel["v34_live"]),("V4 P11 g0.60",sel["v4_live_p11"]),("V4 P19 g0.60",sel["v4_live_p19"])])):
        for name,d in pairs:
            m=metric(d);ax.scatter(m["n"],m["unit"],s=70,label=f"{name} Unit");ax.scatter(m["n"],m["pnl"],s=70,marker="s",label=f"{name} 实水");ax.annotate(f"n={m['n']}",(m["n"],m["unit"]),fontsize=8)
        style(ax,f"质量—数量前沿 · {track}","已选单数","每手收益（Unit / 实水）");ax.legend(fontsize=8)
    save(fig,"01_quality_quantity_frontier.png")


def chart2(sel):
    fig,axs=plt.subplots(1,2,figsize=(12,5))
    combos=(("Early",[sel["v34_early"],sel["v4_early_p11"],sel["v4_early_p19"]],["V3.4","V4 P11","V4 P19"]),("Live",[sel["v34_live"],sel["v4_live_p11"],sel["v4_live_p19"]],["V3.4","V4 P11","V4 P19"]))
    for ax,(track,ds,names) in zip(axs,combos):
        for d,nm in zip(ds,names):
            m=metric(d);ax.scatter(m["dd"],m["unit_total"],label=f"{nm} Unit");ax.scatter(m["dd"],m["pnl_total"],marker="s",label=f"{nm} 实水");ax.annotate(nm,(m["dd"],m["unit_total"]),fontsize=8)
        style(ax,f"收益—风险 Pareto · {track}","最大累计 Unit 回撤（销售日，含 0 起点）","累计收益");ax.legend(fontsize=8)
    save(fig,"02_return_risk_pareto.png")


def chart3(sel):
    fig,axs=plt.subplots(2,2,figsize=(13,8),sharex="col")
    for col,(track,base,new) in enumerate((("Early",sel["v34_early"],sel["v4_early_p19"]),("Live J1",sel["v34_live"],sel["v4_live_p19"]))):
        for name,d,color in (("V3.4",base,"#777777"),("V4 P19",new,"#1769aa")):
            daily=d.groupby("sales_day").agg(unit=("unit","sum"),pnl=("pnl","sum")).sort_index();x=np.arange(len(daily));cu=np.r_[0.,daily.unit.cumsum().to_numpy()];cp=np.r_[0.,daily.pnl.cumsum().to_numpy()];axs[0,col].plot(np.arange(len(cu)),cu,color=color,label=name);axs[0,col].plot(np.arange(len(cp)),cp,color=color,linestyle="--",alpha=.8)
            dd=np.maximum.accumulate(cu)-cu;axs[1,col].plot(np.arange(len(dd)),dd,color=color,label=f"{name} Unit DD")
        for s in range(1,3):
            axs[0,col].axvline(len(daily)*s/3,color="#999",linestyle=":",linewidth=.8);axs[1,col].axvline(len(daily)*s/3,color="#999",linestyle=":",linewidth=.8)
        style(axs[0,col],f"累计 Unit（实线）/ 实水（虚线）· {track}","销售日序号","累计收益");style(axs[1,col],f"水下累计回撤 · {track}","销售日序号","回撤");axs[0,col].legend(fontsize=8);axs[1,col].legend(fontsize=8)
    save(fig,"03_cum_pnl_and_drawdown.png")


def chart4(data):
    fig,axs=plt.subplots(1,2,figsize=(12,5));bins=[(1,400),(401,714),(715,1000),(1001,1382),(1383,1848)]
    for ax,key,vscore,title in ((axs[0],"v34_early","v34_score_zpen","Early"),(axs[1],"v4_early","ev_unit","Early V4")):
        d=data[key].sort_values(vscore,ascending=False).reset_index(drop=True);xx=[];u=[];w=[]
        for lo,hi in bins:
            g=d.iloc[lo-1:min(hi,len(d))];xx.append(f"{lo}-{min(hi,len(d))}");u.append(g.unit.mean());w.append(g.pnl.mean())
        x=np.arange(len(xx));ax.bar(x-.18,u,.36,label="Unit/单");ax.bar(x+.18,w,.36,label="实水/单");ax.set_xticks(x,xx,rotation=25);style(ax,f"边际收益分段 · {title}","预测排序区间","每手收益");ax.legend()
    save(fig,"04_marginal_bucket_value.png")


def waterfall_values(base,new):
    keys=["match_id","market_key","side_tag","line"]
    bset=set(map(tuple,base[keys].itertuples(index=False,name=None)));nset=set(map(tuple,new[keys].itertuples(index=False,name=None)))
    bm=base.set_index("match_id",drop=False);nm=new.set_index("match_id",drop=False);same=set(base.match_id)&set(new.match_id)
    repl=[]
    for mid in same:
        bx=bm.loc[mid];nx=nm.loc[mid]
        if isinstance(bx,pd.DataFrame):bx=bx.iloc[0]
        if isinstance(nx,pd.DataFrame):nx=nx.iloc[0]
        if (bx.market_key,bx.side_tag,round(bx.line,3))!=(nx.market_key,nx.side_tag,round(nx.line,3)):repl.append((nx.unit-bx.unit,nx.pnl-bx.pnl))
    bo=base.loc[~base.match_id.isin(new.match_id)];no=new.loc[~new.match_id.isin(base.match_id)]
    return [("V3.4 基线",base.unit.sum(),base.pnl.sum()),("B 同场改选",sum(x[0] for x in repl),sum(x[1] for x in repl)),("C 仅 V3.4",-bo.unit.sum(),-bo.pnl.sum()),("D 仅 V4",no.unit.sum(),no.pnl.sum()),("V4 终点",new.unit.sum(),new.pnl.sum())]


def chart5(sel):
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for ax,track,b,n in ((axs[0],"Early",sel["v34_early"],sel["v4_early_p19"]),(axs[1],"Live J1",sel["v34_live"],sel["v4_live_p19"])):
        vals=waterfall_values(b,n);x=np.arange(len(vals));width=.36;ax.bar(x-width/2,[v[1] for v in vals],width,label="纯 Unit");ax.bar(x+width/2,[v[2] for v in vals],width,label="实水");ax.set_xticks(x,[v[0] for v in vals],rotation=20);style(ax,f"严格因果 H2H 归因 · {track}","归因项","累计贡献");ax.legend()
    save(fig,"05_h2h_attribution_waterfall.png")


def chart6():
    d=pd.read_csv(P1/"h05_cross_market_calibration.csv",encoding="utf-8-sig");d=d.loc[d.split.eq("mcat")];fig,axs=plt.subplots(1,2,figsize=(12,5))
    for ax,key,title in ((axs[0],"v4_early","Early"),(axs[1],"v4_t20","Live T-20")):
        x=d.loc[d.dataset.eq(key)]
        for market,g in x.groupby("group"):
            g=g.sort_values("pred_ev")
            if len(g):
                ax.plot(g.pred_ev,g.actual_unit,marker="o",linewidth=1.6,label=f"{market} (N={g.n.sum():,})")
                ax.scatter(g.pred_ev,g.actual_unit,s=np.clip(np.sqrt(g.n)*1.8,20,160),alpha=.7)
        ax.plot([-.15,.25],[-.15,.25],color="black",linestyle=":",label="完美校准");style(ax,f"跨市场 EV 可靠性 · {title}","预测 EV Unit","实际 Unit");ax.legend(fontsize=8)
    save(fig,"06_cross_market_ev_reliability.png")


def chart7():
    d=pd.read_csv(P1/"h06_water_buckets.csv",encoding="utf-8-sig");d=d.loc[(d.dataset.eq("v4_t20"))&(d.market.eq("all"))&(d.subset.eq("pool"))];j=json.loads((P1/"h06_g076_causal_gap_decomp.json").read_text(encoding="utf-8"));fig,axs=plt.subplots(1,2,figsize=(13,5));x=np.arange(len(d));axs[0].plot(x,d.actual_unbeaten,marker="o",label="实际不败率");axs[0].plot(x,d.actual_unit,marker="s",label="每手 Unit");axs[0].plot(x,d.hk_pnl,marker="^",label="每手实水");axs[0].set_xticks(x,d.water_bucket,rotation=35);style(axs[0],"港水与真实质量 · Live T-20","港水桶","率 / 每手收益");axs[0].legend(fontsize=8)
    o=j["oracle_gate_076"]["pnl_total"];c=j["gate_076"]["pnl_total"];axs[1].bar([0,1,2],[o,c,c-o],color=["#4c78a8","#f58518","#b279a2"]);axs[1].set_xticks([0,1,2],["Oracle g0.76","逐波因果 g0.76","因果损耗"]);style(axs[1],"高水门逐波因果损耗","策略阶段","累计实水 PnL");axs[1].text(2,c-o,f"{c-o:+.2f}w",ha="center",va="bottom")
    save(fig,"07_water_quality_and_g076_gap.png")


def chart8(data):
    d=data["v4_t20"].copy();d["ev_decile"]=pd.qcut(d.ev_unit,10,labels=False,duplicates="drop");d["dis_bin"]=d.groupby("ev_decile",group_keys=False).ev_diff_abs.transform(lambda s:pd.qcut(s,5,labels=False,duplicates="drop"));g=d.groupby("dis_bin",observed=True).agg(unit=("unit","mean"),pnl=("pnl","mean"),black=("unit",lambda x:x.eq(-1).mean()),n=("unit","size"));fig,ax=plt.subplots(figsize=(8,5));x=np.arange(len(g));ax.bar(x-.27,g.unit,.27,label="Unit/单");ax.bar(x,g.pnl,.27,label="实水/单");ax.bar(x+.27,g.black,.27,label="全黑率");ax.set_xticks(x,[f"Q{k+1}\nN={n:,}" for k,n in enumerate(g.n)]);style(ax,"控制 EV 十分位后的双模型分歧风险 · Live T-20","分歧五分位","实测值");ax.legend();save(fig,"08_dual_disagreement_risk.png")


def density_table(pool, picks,model):
    d=pool.copy();d["weekday"]=pd.to_datetime(d.sales_day).dt.dayofweek.ge(5).map({True:"周末",False:"工作日"});density=d.groupby("sales_day").match_id.nunique();d["density"]=d.sales_day.map(density);d["density_bin"]=pd.qcut(d.density,3,labels=["低","中","高"],duplicates="drop");p=picks.copy();p["weekday"]=pd.to_datetime(p.sales_day).dt.dayofweek.ge(5).map({True:"周末",False:"工作日"});density_map=d.drop_duplicates("sales_day").set_index("sales_day").density_bin;p["density_bin"]=p.sales_day.map(density_map);agg=p.groupby(["weekday","density_bin"],observed=True).agg(unit=("unit","mean"),n=("unit","size"));den=d.groupby(["weekday","density_bin"],observed=True).match_id.nunique();agg["coverage"]=agg.n/den.reindex(agg.index).replace(0,np.nan);agg["model"]=model;return agg.reset_index()


def chart9(data,sel):
    fig,axs=plt.subplots(2,2,figsize=(12,8))
    for row,(track,poolkey,b,n) in enumerate((("Early","v4_early",sel["v34_early"],sel["v4_early_p19"]),("Live J1","v4_live",sel["v34_live"],sel["v4_live_p19"]))):
        pool=data[poolkey].copy();pool["sales_day"]=(pd.to_datetime(pool.kickoff_utc,utc=True)-pd.Timedelta(hours=4)).dt.strftime("%Y-%m-%d")
        t34=density_table(pool,b,"V3.4");t4=density_table(pool,n,"V4")
        for col,metric_name in enumerate(("unit","coverage")):
            p34=t34.pivot_table(index="weekday",columns="density_bin",values=metric_name,aggfunc="mean",observed=False)
            p4=t4.pivot_table(index="weekday",columns="density_bin",values=metric_name,aggfunc="mean",observed=False)
            diff=p4.reindex_like(p34)-p34
            arr=diff.to_numpy(float);vmax=max(float(np.nanmax(np.abs(arr))),1e-3)
            im=axs[row,col].imshow(arr,aspect="auto",cmap="RdYlGn",vmin=-vmax,vmax=vmax)
            axs[row,col].set_xticks(np.arange(len(diff.columns)),diff.columns);axs[row,col].set_yticks(np.arange(len(diff.index)),diff.index)
            for i in range(arr.shape[0]):
                for j in range(arr.shape[1]):
                    if np.isfinite(arr[i,j]):axs[row,col].text(j,i,f"{arr[i,j]:+.3f}",ha="center",va="center",fontsize=9,color="black")
            style(axs[row,col],f"{track} · V4 − V3.4 {'每手 Unit 差' if metric_name=='unit' else '覆盖率差'}","赛程密度","日期类型");fig.colorbar(im,ax=axs[row,col],fraction=.046)
    save(fig,"09_density_weekday_heatmap.png")


def chart10(sel):
    products=[("V3.4 Early",sel["v34_early"]),("V4 Early P19",sel["v4_early_p19"]),("V3.4 Live J1",sel["v34_live"]),("V4 Live J1 P19",sel["v4_live_p19"]),("V4 T-20 P19",sel["v4_t20_p19"])]
    raw=[]
    for name,d in products:
        m=metric(d);raw.append([m["unb"],1/(1+m["dd"]),m["unit"],min(1,m["n"]/max(1,d.sales_day.nunique()*5)),m["pnl"]])
    a=np.asarray(raw,float);norm=(a-np.nanmin(a,axis=0))/(np.nanmax(a,axis=0)-np.nanmin(a,axis=0)+1e-9);fig,ax=plt.subplots(figsize=(12,6));x=np.arange(5);width=.15
    for i,(name,_) in enumerate(products):ax.bar(x+(i-2)*width,norm[i],width,label=name);[ax.text(x[j]+(i-2)*width,norm[i,j]+.015,f"{a[i,j]:.2f}",ha="center",fontsize=6,rotation=90) for j in range(5)]
    ax.set_xticks(x,["准确\n不败率","稳定\n1/(1+DD)","收益\nUnit/单","机会利用\n单量/容量","产品收益\n实水/单"]);ax.set_ylim(0,1.2);style(ax,"产品五维竞争力 · 非加权归一化", "评价维度（柱顶为原始数值）","归一化 0–1");ax.legend(ncol=3,fontsize=8);save(fig,"10_five_dim_product_comparison.png")


def main():
    below_normal();OUT.mkdir(parents=True,exist_ok=True)
    # 旧版 P0 summary 标记不满足 22:20 刷新要求时，所有图均从缓存和现役明细复算。
    summary_path=P0/"p0_summary.json"
    if summary_path.exists():print(f"P0 summary 修改时间：{pd.Timestamp(summary_path.stat().st_mtime,unit='s',tz='UTC')}",flush=True)
    data=import_p1().load();sel=selected(import_p1(),data);print("[1/10] 用缓存与真实选单生成前沿/瀑布指标",flush=True)
    chart1(sel);chart2(sel);chart3(sel);chart4(data);chart5(sel);print("[5/10] 前五张完成",flush=True)
    chart6();chart7();chart8(data);chart9(data,sel);chart10(sel);print("[10/10] 图表全部完成",flush=True)
    for f in sorted(OUT.glob("*.png")):print(f"{f.name}: {f.stat().st_size:,} bytes",flush=True)

if __name__=="__main__":main()

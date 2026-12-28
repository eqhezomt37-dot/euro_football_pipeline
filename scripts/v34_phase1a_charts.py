"""Phase1A真实评估完成后，按已持久化CSV产出三张临时配套图，不改数据。"""
from pathlib import Path
import argparse
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

PAIRS=["L-JJ:L-JT","L-JT:L-TT-H","L-TT-H:L-TT-S","L-TT-S:D-Live"]
LABELS=["Inference clock","Train clock","C1 fit scope","Prediction recipe"]
ARMS=["L-JJ","L-JT","L-TT-H","L-TT-S","D-Live"]

def plot(evaluation, out, *, window_count=6):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    out.mkdir(parents=True,exist_ok=True)
    rows=pd.read_csv(evaluation/"pooled_metrics.csv",encoding="utf-8-sig")
    ci=json.loads((evaluation/"calendar_intervals.json").read_text("utf-8-sig"))
    bridges=pd.read_csv(evaluation/"clock_waterfall.csv",encoding="utf-8-sig")
    records=[]
    def save(fig,name,sources):
        p=out/name
        fig.savefig(p,dpi=200,bbox_inches="tight",facecolor="white")
        plt.close(fig)
        records.append(dict(file=str(p),sources=[dict(path=str(evaluation/k),sha256=hashlib.sha256((evaluation/k).read_bytes()).hexdigest()) for k in sources]))

    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for ax,metric,unit,factor in [(axes[0],"unbeaten","pp",100),(axes[1],"pnl_w","W",1)]:
        for j,origin in enumerate(("observed","model_derived")):
            for i,comp in enumerate(PAIRS):
                lookup=[d for d in ci if d["comparison"]==comp and d["scope"]==origin+"_same" and d["metric"]==metric]
                if not lookup: continue
                v=lookup[0];p=factor*v["point_estimate"];x=i+(j-.5)*.23
                color=["#247BA0","#E6A23C"][j]
                ax.scatter(x,p,c=color,s=48,label=origin if i==0 else None,zorder=4)
                if v.get("ci_low") is not None:
                    lo,hi=v["ci_low"]*factor,v["ci_high"]*factor
                    ax.vlines(x,lo,hi,color=color,alpha=.7,lw=2)
                else:
                    ax.annotate("CI unavailable",(x,p),fontsize=7)
        ax.axhline(0,lw=1,color="#777");ax.set_xticks(range(4),LABELS,rotation=22,ha="right")
        ax.set_ylabel(("Unbeaten rate" if metric=="unbeaten" else "Settled actual water")+f" delta ({unit})")
        ax.grid(axis="y",alpha=.15);ax.legend(frameon=False,fontsize=8)
    fig.suptitle("Matched same-line equal-coverage Top 10%: candidate minus baseline")
    fig.text(.5,.005,"Separate observed and model-derived quotes. Seven-day, paired within-window block intervals. Each edge uses its own matched pool.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.055,1,.95));save(fig,"01_matched_deltas.png",["calendar_intervals.json","pooled_metrics.csv"])

    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for ax,metric in zip(axes,("pure_unit","pnl_w")):
        z=bridges.loc[(bridges["scope"]=="all")&bridges.metric.eq(metric)]
        fields=["from_j1","lost_coverage","line_settlement","price","rerank_on_common","gained_coverage","to_t20"]
        sums=z[fields].sum()
        totals=[sums.iloc[0]]
        for h in sums.iloc[1:-1]: totals.append(totals[-1]+h)
        for i,amount in enumerate(sums):
            bottom=0 if i in (0,6) else min(totals[i-1],totals[i])
            if i in (0,6):
                ax.bar(i,amount,color="#456990")
                high=amount
            else:
                ax.bar(i,abs(amount),bottom=bottom,color="#279E68" if amount>=0 else "#C44E52")
                high=max(totals[i-1],totals[i])
                ax.hlines(totals[i-1],i-.7,i-.35,color="#777",lw=.8)
            ax.annotate(f"{amount:+.2f}",(i,high),xytext=(0,5),textcoords="offset points",ha="center",fontsize=8)
        ax.set_xticks(range(7),["J1","Lost coverage","Line/settlement","Water price","Common rerank","Gain coverage","T−20"],rotation=23,ha="right")
        ax.set_ylabel("U · pure unit" if metric=="pure_unit" else "W · actual water");ax.axhline(0,color="#777",lw=.8);ax.grid(axis="y",alpha=.12)
    fig.suptitle("Same fitted J1 model: closing-proxy to T−20 exact accounting bridge")
    fig.text(.5,.005,"Order-dependent arithmetic decomposition on each clock's equal-sized Top10% book; not causal identification.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.95));save(fig,"02_inference_clock_bridge.png",["clock_waterfall.csv"])

    b=rows.loc[(rows.scope=="all")&rows.comparison.isin(["native_v34","native_d_p19_research"])].set_index("arm").reindex(ARMS)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,key,label,scale in [(axes[0],"rows","Picks",1),(axes[1],"unbeaten_rate","Unbeaten (%)",100),(axes[2],"pnl_w","Actual water (W)",1)]:
        val=b[key].to_numpy(dtype=float)*scale
        bars=ax.bar(range(len(ARMS)),val,color=["#247BA0"]*4+["#E6A23C"])
        ax.bar_label(bars,labels=[f"{v:.1f}" for v in val],padding=3,fontsize=8)
        ax.set_xticks(range(len(ARMS)),ARMS,rotation=25,ha="right")
        ax.axhline(0,color="#777",lw=.8);ax.set_ylabel(label);ax.grid(axis="y",alpha=.12)
    fig.suptitle("Native-book diagnostics: same %s months, unequal scope and strategy" % window_count)
    fig.text(.5,.005,"Blue: V3.4 historical rule. Gold: frozen V4 P19 research rule (not deployed). The bars do not isolate predictor effects.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.95));save(fig,"03_native_book_diagnostics.png",["pooled_metrics.csv"])
    (out/"chart_data_index.json").write_text(json.dumps({"source":f"final {window_count}-window actual evaluation only","charts":records},indent=2),encoding="utf-8-sig")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--evaluation",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();plot(a.evaluation,a.out)

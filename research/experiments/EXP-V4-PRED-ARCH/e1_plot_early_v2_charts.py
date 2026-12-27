"""只读最终 E1 JSON，输出三张 300 DPI 图。无结果不造示意图。"""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]


def plot(source, dest, font=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    if font:
        fm.fontManager.addfont(font)
        plt.rcParams["font.family"] = fm.FontProperties(fname=font).get_name()
    else:
        available = {f.name for f in fm.fontManager.ttflist}
        name = next((n for n in ["Microsoft YaHei","SimHei","Noto Sans CJK SC","Noto Sans CJK JP",
                                 "Source Han Sans SC","Arial Unicode MS"] if n in available), None)
        if name is None:
            raise ValueError("未找到中文字体，请用 --font 提供本机字体文件")
        plt.rcParams["font.family"] = name
    plt.rcParams["axes.unicode_minus"]=False
    s=json.loads((source/"e1_early_v2_eval_summary.json").read_bytes())
    ledger=json.loads((source/"e1_24fit_ledger.json").read_bytes())
    if ledger["successful_model_assets_saved"]!=24 or len(s["arms"])!=6:
        raise ValueError("需要完整 24 个资产与 6 臂结果")
    dest.mkdir(parents=True,exist_ok=True)
    labels=list(s["arms"])
    def draw(fig,name):
        fig.tight_layout()
        fig.savefig(dest/name,dpi=300,bbox_inches="tight")
        plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for ax,m in zip(axes.flat,["LL","RPS","ECE","rank_ic"]):
        values=[s["arms"][a]["full"][m] for a in labels]
        if m=="rank_ic":
            values=[v["all"] for v in values]
        ax.barh(labels,[np.nan if v is None else v for v in values])
        ax.set_title("全池 "+m)
    draw(fig,"E1_01_43f_vs_37f_prob_and_ic.png")
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    for a in labels:
        r=s["arms"][a]
        axes[0].scatter(a,r["fifa_active"].get("LL",np.nan))
        seasons=sorted(r["seasons"])
        axes[1].plot(seasons,[r["seasons"][v]["LL"] for v in seasons],marker="o",label=a)
    axes[0].tick_params(axis="x",rotation=45)
    axes[0].set_title("FIFA 有效活动赛程切面：五态 LL"); axes[1].set_title("各季代表窗：五态 LL")
    axes[1].legend(fontsize=8)
    draw(fig,"E1_02_fifa_active_window_and_seasons.png")
    rows=s["paired_new43_minus_new37"]
    fig,ax=plt.subplots(figsize=(10,6))
    for i,row in enumerate(rows):
        ax.hlines(i,row["ci95_low"],row["ci95_high"])
        ax.scatter(row["delta_b_minus_a"],i,color="navy")
    ax.set_yticks(range(len(rows)),[r["recipe"]+" "+r["metric"] for r in rows])
    ax.axvline(0,color="grey",linestyle=":")
    ax.set_title("43F − 37F：配对七日块 95% 区间（非同时区间）")
    ax.set_xlabel(f"实际拟合 {ledger['actual_executed_fits']}；失败 {ledger['failed_fits']}；"
                  f"已存模型 {ledger['successful_model_assets_saved']}；预算扣减 {ledger['budget_deducted_fits']}/24")
    draw(fig,"E1_03_paired_delta_forest_and_budget.png")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ROOT/"artifacts/m4_pred_arch/e1_early_v2_runs")
    parser.add_argument("--dest",type=Path,default=ROOT/"artifacts/m4_pred_arch/charts_early_v2")
    parser.add_argument("--font",type=Path)
    args=parser.parse_args(); plot(args.source,args.dest,args.font)
